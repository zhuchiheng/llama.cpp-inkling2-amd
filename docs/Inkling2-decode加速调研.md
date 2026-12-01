# Inkling 2 Mini 单请求 decode 加速：调研汇总

> 目标：**单请求 decode 最快**（本机 RX 7900 XTX 24GB / eGPU / HIP SDK 6.4 / Windows）。
> 当前基线：**136.39 tok/s**（DSpark n=5，接受率 66.2%），无投机 89.4，prefill 3266 tok/s。
>
> 本文合并了四轮调研：本机现状盘点、外部仓库扫描、代码审计、三份社区方案对比。
> 按「该做什么」组织，每条都标了代码位置或实测来源。

---

## 0. 一句话结论

**你仓库里已经内置了无损投机采样，只是默认关闭**（`common.h:354` 的 `probabilistic = false`）。
上一轮调研曾把「移植无损采样」列为 P0，实际它只是加一个参数。

真正剩下的空间：基础 kernel（比 nib 慢 58%）、深上下文注意力（比 nib 慢 184%）。

---

## 1. 立刻能做的（不改代码）

### 1.1 `--spec-draft-sampling probabilistic` ⭐ 最高优先级

**代码证据**（`common/common.h:354`）：

```cpp
bool probabilistic = false; // sample the draft and verify by rejection, instead of argmax and match
```

这是**完整实现，不是实验代码**，深度集成在 DSpark 路径里：

| 位置 | 内容 |
|---|---|
| `speculative.cpp:374, 2430` | `if (!params.probabilistic)` 独立分支 |
| `speculative.cpp:383, 2439` | `a reset reseeds the chain, which breaks probabilistic drafting` |
| `speculative.cpp:1605` | `all_outputs = ... \|\| params.probabilistic` |
| `speculative.cpp:1624` | `sample_rnn = has_rnn_context && params.probabilistic` |
| `speculative.cpp:1883` | `const bool sample = params.probabilistic && dp.result_q` |

**动作**：在现有最优命令上加一个参数，确认 `p_min` 是 0（默认就是）。

**为什么值得做**：三个独立实现都指向它——
- **nib**：`lossless rejection sampling at temperature = 0 and temperature > 0`
- **Intel**：`draft_sample_method: "probabilistic"` + `rejection_sample_method: "block"`
- **3090 配方**：exact speculative decoding

**代价**：`speculative.cpp:1605` 显示 probabilistic 会强制 `all_outputs`，意味着多算 logits。需要实测净值。

### 1.2 五种 ngram 逐个测（你只试过一种）

`speculative.cpp:84-88`：

```cpp
{"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
{"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
{"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
{"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
{"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
```

`NOTES-local.md` §J4 记录「dspark 单独最优，混合更差 117.8」，但没说是哪个 ngram。

**`ngram-mod` 的默认参数很特别**（`common.h`）：`n_match=24, n_max=64, n_min=48` —— 每轮至少投 48 个 token，明显为**代码复制场景**设计，和通用 ngram 不是一个东西。

**动作**：用代码场景（改代码、引用）逐个测，不要用通用文本。

### 1.3 一个从未测过的参数：`p_split`

`common.h:348`：

```cpp
float p_split = 0.1f; // speculative decoding split probability
```

`NOTES-local.md` 里搜不到这个参数。语义不明，需读代码搞清楚。

### 1.4 已确认在用的（不用动）

| 参数 | 位置 | 状态 |
|---|---|---|
| `--backend-sampling` | `common.h:352`，默认 `true` | 已开 |
| `INKLING2_DSPARK_DEV` | `speculative.cpp:1515`，默认开 | 已开 |
| `n_min` | `common.h:345`，默认 0 | 不设下限 |

---

## 2. 需要改代码的

### 2.1 P0：`mix_rows` 融合失效（验证批专属）

`src/models/inkling2.cpp:528-548`：

```cpp
const auto mix_rows = [&](ggml_tensor * mixed) {
    if (mix_row_cont) return mixed;                              // 旧路径：每行一个 copy
    if (n_tokens == 1 || mixed->ne[1] == 1) {
        return ggml_reshape_3d(ctx0, mixed, n_embd, n_tokens, mixed->ne[1]);
    }
    return ggml_cont(ctx0, ggml_permute(ctx0, mixed, 0, 2, 1, 3));   // permuted copy
};
```

`ggml-cuda.cu:4832-4839` 的 `match_mix` **已把这一步纳入融合**（`rows_first = true`），
`ggml-cuda.cu:6953` 传给 `ggml_cuda_op_ink2_depth_mix(..., m.rows_first)`，
`inkling2-fused.cu:330-331` 用 `st`/`sq` 直接按目标布局写。

**但融合有两个失效条件**（`inkling2-fused.cu:305-307`）：

```cpp
return n_states >= 2 && n_states <= 6 && n_q >= 1 && n_q <= 3;
```

`n_q > 3` 或 `n_states > 6` 就退回独立 PERMUTE + CONT。

**验证批（k=5/7 行）正是 `n_tokens > 1` 的场景。** 代码注释自己写了「~200 per verify batch」。

**核实方法**：在 `match_mix` 里打印 `n_q` / `n_states` 实际值；或用 tracer 对比 `n_tokens=1` 与 `n_tokens=6` 的 CONT 计数。

**修正原诊断**：`NOTES-local.md` 说「394 个 CONT 是转置，只跑到 memcpy 30%」，据此把 4-D transpose 列为首要目标。但 depth-mix 那部分**已经融合**，不产生独立 CONT。真正要看的是这里。

### 2.2 P1：`wo_ud` 量化（需先核实）

来源：`Avyukth/inkling2-mini-3090-turbo`

> `wo_ud`：`[2304,3072] × 48 visits = 680 MB read per decode step`，`1.10 ms/step`，`170 MiB` 额外显存

**但你的 tracer 里 `MUL_MAT bf16` 只有 238 us / 2.2%**，数字对不上。

**先核实**：tracer 里确认 `MUL_MAT bf16` 的实际字节数，再决定。

### 2.3 P2：shortlist head（先试 1.1 再说）

来源：`Chromadera/nib`（`src/dspark_mtp.cpp:391-461`）

3 层 DSpark drafter 带 **32,834 token shortlist head**（~687 MiB）：

1. 加载 `draft_shortlist.bin`（65536 个 uint32 排名）
2. 从 `lm_head` gather top-K 行做小投影（int8）
3. draft 时只在这上面算 logits，不跑完整 vocab

**降级理由**：先试 §1.1 的无损采样，可能已经够了。

### 2.4 P3：GaaD（grammar 作 draft）—— 真正的空白点

来源：`lmvdz/inkling-loopcd-hillclimb` 提到的 arXiv:2611.28349

> Grammar-as-a-Drafter: predicts forced JSON tokens for free

**你仓库有 `grammars/json.gbnf`，但 `speculative.cpp` 里 grammar 相关代码是零**（grep 为空）——
两者完全解耦。被 grammar 强制的 token 理论上零成本，但要改 `speculative.cpp`。

### 2.5 P4：Quest 稀疏注意力（长上下文大头）

来源：`Chromadera/nib`

> Centroid-Damped Quest Sparse Global Attention + SWA：SWA cap 1536，
> Quest（`k_mean` / `k_rad` / `α = 0.25`，最多 254 页，推荐 224 页），FWHT 旋转 KV cache。
> prefill 64K 内精确 dense FA，超 64K 用 per-token FP16 WMMA scorer。

**这与 `NOTES-local.md` 相关**：你测过「stock sparse FA 不能复用」。Quest 是另一条路——
不是稀疏 FA，是**页面打分后只读高分页**。

**收益**：nib 在 261k 上 3389.5 tok/s，你 1195（+184%）。

---

## 3. 基础 kernel：最大的隐藏空间

这是最容易被忽略的一条。

| | nib（同卡 RX 7900 XTX） | 你的仓库 |
|---|---|---|
| **非投机 tg128** | **~141** | **89.4** |
| 单流加权 decode（带 MTP） | **186.8** | 136.39 |
| prefill @2k | 3974.6 | 3266 |
| prefill @261k | **3389.5** | 1195 |

**nib 的无投机路径就比你快 58%。** 所以 136 → 186 的差距不全是投机的功劳。

### 3.1 根因：图的节点数

| | decode 图节点数 |
|---|---|
| nib（手写引擎） | **288–452** |
| 你的仓库（llama.cpp） | **12,464** |

**27–43 倍差距。** 你的 1215 次 launch 已经融合很多，但手写引擎把整个 decode 融成一两个大 kernel。

### 3.2 两个可借鉴的具体点

**① SoA 重排**（nib）

> 16-Byte-Aligned GPU SoA Repacking：mmap 加载后，在 GPU 上重排成 coalesced 布局

`NOTES-local.md` 说测过「专家连续布局」无效。但 **SoA（Structure of Arrays）不是连续布局**——
它是把同位置的字段（scale、weight）分开存，让一个 warp 读到的都是同类型数据。这可能就是差异所在。

**② 寄存器占用**（nib 0 spill / 112-140 寄存器 vs 你 0 spill / 150-165）

`NOTES-local.md` §"The expert kernel, measured for the first time" 已经测出这个差距，但没继续。
nib 的 kernel 更紧凑。

---

## 4. 已封方向（不要重试）

来自 `NOTES-local.md` §J9 和「What did not help」，均已实测：

| 方向 | 结果 |
|---|---|
| KV q4_0 双端 @65536 | 81.12 vs 84.50 tok/s |
| `INKLING2_FAR_MIN=1` | 31.17 vs 92.70（破坏 graph reuse） |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 80.24 vs 88.28（graphs 值 9%） |
| 关闭任一融合 bit | −10% ~ −24%，无冗余 |
| 专家连续布局 / rpw / F16 替 int8 | 无效 |
| `--moe-cache-mib` / `-ncmoe` | −71% ~ −72%（eGPU PCIe） |
| 混合投机（dspark+ngram） | 117.8 < 131.1 |
| MoE tile 开关 | 默认全优（96 token 正好在 26.1 TFLOPS 甜点） |
| LM head 裁剪 | `n_vocab` 校验失败，且上限 8% |
| `--reasoning-budget` | Inkling 2 无 `<think>` 标签，无效 |
| 全量合并 `hun/inkling-port` | prefill +7%，decode −15% |
| Vulkan 后端 | decode +4%，prefill −43% |
| LoopCD（对比解码） | 慢 5%，是质量优化不是速度优化 |

**关键认知**：

> 带宽和算力都不是瓶颈：decode 每 token 读 1.70 GiB，153 GB/s，实测峰值 909 GB/s；用 0.95 TFLOPS / 123。
> 时间在 MoE gather —— 每层 128 个专家取 8 个，每个从 VRAM 不同位置读，带宽再多也修不了。

这解释了为什么「读更少」（q4_0 V、更小 KV）不帮忙。

---

## 5. 量化质量（可与上面并行）

`Chromadera/nib` 的三档 NVFP4，**同一张卡**实测：

| 档位 | NVFP4 层 | 大小 | Mean KLD | Top-1 一致 | PPL |
|---|---|---|---|---|---|
| **NVFP4-Mixed** | L0-19 | 16.42 GiB | **0.0033** | 97.46% | 6.7727 |
| **NVFP4-23** | L0-22 | 14.99 GiB | 0.00483 | 97.10% | 6.7758 |
| **NVFP4-All** | L0-23 | 14.52 GiB | 0.00529 | 96.98% | 6.7791 |
| ggml-org Q8_0（参照） | 全 8-bit | 25.91 GiB | 0.0030 | 97.6% | 6.7754 |
| **unsloth UD-Q4_K_XL（你在用）** | 动态 4-bit | 16.42 GiB | **0.0107** | 98.0% | — |

**nib 的量化质量比你在用的好 3 倍**（0.0033 vs 0.0107）。

关键发现：

> 量化 `L20–22` 加 `+0.00136` Mean KLD；**量化 `L23` 只加 `+0.00046`**

**最后一层几乎无损。** 纯数据改动，可能直接提升投机接受率（草稿与目标的数值一致性）。

---

## 6. 三份社区方案对比（背景资料）

| | AMD Makdok（你的基座） | Intel Danmoreng | 3090 lulakien |
|---|---|---|---|
| 运行时 | llama.cpp b12568 | vLLM 0.33 + SYCL | vLLM 官方镜像 |
| 硬件 | RX 7900 XTX 24GB | Arc Pro B70 32GB 180W | RTX 3090 ×1/×2 |
| 权重 | GGUF Q4_K_M | EXL3 4-bit | **官方 NVFP4 原样** |
| decode（代码场景） | 110–111 | 165.9 @4K | 242 / 313 |
| 改法 | 改 C++/HIP 源码 | 编译 .so + patch | Python 只读挂载 |
| commit 数 | 8 | 40+ | ~20 |

**三家独立收敛的结论**：

1. **相对位置偏置是头号瓶颈** —— AMD 用 far mode（偏置塞进 MMA kernel），3090 用 FAR_ATTN（跳过 1024 之外的 block），Intel 用 SLM 共享 attention
2. **launch 开销** —— AMD 8100→1215，3090 把 `moe_align` 从 15 kernel × 48 访问压成 1 个，Intel 关掉 vLLM CUDA graph 自己做
3. **投机宽度必须随 batch 收缩** —— 3090 的 `SPEC_SCHED`：8 流时固定 k=7 反而输给不投机（429 vs 545）
4. **都被迫做 graph 捕获**

**一条重要的负面参照**：`ellis-x/Inkling2Mini-for-Inkling2Mini`（AI 自写引擎）花两个 session 证明
**batch=1 的 DSpark 投机不划算**：L=4 验证 32 ms vs 两次 L=1 步 31.6 ms，最好情况只是打平。

**但那是 CPU-dispatch-bound 的 Apple M5**，你是 GPU-launch-bound，结论相反。这正说明：
**投机收益取决于「验证多行 vs 生成一行」的成本比，硬件相关。**

---

## 7. 行动清单

```bash
# ── 第 0 步：加一个参数（10 分钟）──────────────────
--spec-draft-sampling probabilistic
# 确认 p_min = 0（默认）
# 验收：temp 1.0 下接受率 vs 66.2%

# ── 第 1 步：五种 ngram（半天）─────────────────────
# 用代码场景，逐个测
--spec-type ngram-mod     # 优先：n_min=48，为代码设计
--spec-type ngram-map-k4v
--spec-type ngram-cache
# 验收：哪个 > 136.39

# ── 第 2 步：p_split 语义（1 小时，读代码）──────────
# common.h:348  p_split = 0.1f
# 验收：搞清控制什么

# ── 第 3 步：mix_rows 的 n_q/n_states（半天）───────
# 在 ggml_cuda_ink2_match_mix 打印实际值
# 验收：确认验证批是否掉出融合

# ── 第 4 步：wo_ud 字节数（1 小时）─────────────────
# tracer 里看 MUL_MAT bf16 实际字节
# 验收：是否接近 680 MB/step

# ── 第 5 步：量化对比（半天）───────────────────────
# NVFP4-Mixed (L0-19 NVFP4 + L20-23 Q8_0) vs 现在的 UD-Q4_K_XL
# 验收：KLD 是否从 0.0107 降到 0.0033，接受率是否上升
```

**第 0 步最便宜，先做。**

---

## 8. 参考

**本仓库**
- `NOTES-local.md`（105 KB，全部实测记录）
- `common/common.h:344-371` — `common_params_speculative_draft` 全部参数
- `common/speculative.cpp` — 投机实现
- `src/models/inkling2.cpp` — 计算图（1089 行）
- `ggml/src/ggml-cuda/ggml-cuda.cu` — 融合匹配框架
- `ggml/src/ggml-cuda/inkling2-fused.cu` — 融合 kernel（3106 行）
- `ggml/src/ggml-cuda/cpy.cu` — 转置 kernel

**外部**
- `Chromadera/nib` — 同卡 186.8 tok/s，最直接参照
- `Avyukth/inkling2-mini-3090-turbo` — `wo_ud` 量化数据
- `TheInfamousJrod/inkling2-sm86-lossless-tuning` — Markov 融合 2.93×
- `Danmoreng/intel-b70-inkling2-mini-vllm` — 无损投机 + n-gram 第二路径
- `lulakien/inkling2-mini-3090-recipe` — 最完整的工程方法论
- `ellis-x/Inkling2Mini-for-Inkling2Mini` — 负面参照（投机不划算的量化证明）

---

*整理日期：2026-12-01。合并自四轮调研。代码位置基于 `inkling2-amd` 分支当时快照。*
