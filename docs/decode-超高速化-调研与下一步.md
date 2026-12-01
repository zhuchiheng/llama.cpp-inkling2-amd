# decode 超高速化：现状盘点与下一步调研

> 目标：**单请求 decode 最快**。
> 本文只做分析与调研，不含代码改动。所有结论标注了来源（代码位置 / `NOTES-local.md` 章节 / 外部仓库）。
>
> 基线（本机 RX 7900 XTX 24GB / eGPU / HIP SDK 6.4 / Windows）：
> **136.39 tok/s**（DSpark n=5，接受率 66.2%），无投机 89.4，prefill 3266 tok/s。

---

## 0. 结论摘要

调参这条路已经走到尽头（`NOTES-local.md` §J4/J10 有完整扫描表）。剩下的空间在 kernel 与计算图，本文按「已算出理论收益 → 实现路径清楚」排序，给出 6 个候选，并修正原笔记中一处诊断。

| 优先级 | 项目 | 预期收益 | 风险 | 依据强度 |
|---|---|---|---|---|
| **P0** | 修 `mix_rows` 的非融合路径（验证批 200+ 次 permuted copy） | 验证批 −1~2 ms/token | 低 | **代码已核实** |
| **P1** | 按 66.2% 接受率重算 A 组经济性 | 决定后续优先级 | 无 | 原分析基于 37.9% |
| **P2** | `2304×384` 小 n Q8_0 合并 | decode 数 ms | 中 | 笔记实测 50% roofline |
| **P3** | 深上下文 6 ms/token 归因 | 未知，可能 0 | 无 | 笔记明确列为未解 |
| **P4** | 4-D transpose 走 tiled kernel | prefill −13.7% 图 | 低 | **代码已核实** |
| **P5** | DFlash2 `block_size` 调优 | 未知 | 低 | 外部类比 |

**最重要的修正**：原笔记认为「394 个 CONT 是转置，只跑到 memcpy 30%」，并据此把 4-D transpose 列为最便宜目标。**核实代码后发现，其中 depth-mix 的输出 permuted copy 已经融进 kernel 了**（`ggml_cuda_op_ink2_depth_mix` 的 `rows_first` 参数），那条路径没有单独的 CONT。详见 §1。

---

## 1. P0：`mix_rows` 的非融合路径（代码已核实）

### 1.1 代码事实

`src/models/inkling2.cpp:528-548`：

```cpp
// local: a mix result [n_embd, n_q, n_tokens] laid out as [n_embd, n_tokens, n_q], so that each row j is a contiguous
// view. A single token or a single query is already in that layout (a reshape); otherwise one permuted copy, which the
// backend writes directly from the fused mix kernel, replaces one copy kernel per row (~200 per verify batch).
static const bool mix_row_cont = std::getenv("INKLING2_BATCH_OPT_OFF") != nullptr;
const auto mix_rows = [&](ggml_tensor * mixed) {
    if (mix_row_cont) {
        return mixed;                                    // ← 旧路径：每行一个 copy
    }
    if (n_tokens == 1 || mixed->ne[1] == 1) {
        return ggml_reshape_3d(ctx0, mixed, n_embd, n_tokens, mixed->ne[1]);
    }
    return ggml_cont(ctx0, ggml_permute(ctx0, mixed, 0, 2, 1, 3));   // ← permuted copy
};
```

`ggml/src/ggml-cuda/ggml-cuda.cu:4796-4898` 的 `ggml_cuda_ink2_match_mix` 里，**已经把这一步纳入融合匹配**：

```cpp
// optional permuted copy of the result (rows of a multi-token mix made contiguous)
bool rows_first = false;
if (i + n + 2 <= cgraph->n_nodes && cgraph->nodes[i + n]->op == GGML_OP_PERMUTE && ...
        ggml_get_op_params_i32(cgraph->nodes[i + n], 0) == 0 &&
        ggml_get_op_params_i32(cgraph->nodes[i + n], 1) == 2 &&
        ggml_get_op_params_i32(cgraph->nodes[i + n], 2) == 1 &&
        ggml_get_op_params_i32(cgraph->nodes[i + n], 3) == 3) {
    ops[n++] = GGML_OP_PERMUTE;
    ops[n++] = GGML_OP_CONT;
    rows_first = true;
}
```

并且 `ggml-cuda.cu:6953` 把它传给 kernel：

```cpp
ggml_cuda_op_ink2_depth_mix(*cuda_ctx, m.states, m.n_states, m.query,
                            cgraph->nodes[out], m.eps, m.scale, m.rows_first);
```

`inkling2-fused.cu:310-331` 里 kernel 用 `st`/`sq` 两个 stride 直接按目标布局写：

```cpp
const int64_t st = rows_first ? a.n_embd : (int64_t) n_q*a.n_embd;
const int64_t sq = rows_first ? n_tokens*a.n_embd : a.n_embd;
```

### 1.2 这意味着什么

**当 `n_tokens > 1 && mixed->ne[1] > 1` 时，permuted copy 是融合的，不产生独立 CONT。**

但有两个例外路径会掉出去：

1. **`ggml_cuda_ink2_depth_mix_supported(n_states, n_q)` 只接受 `n_states ∈ [2,6]` 且 `n_q ∈ [1,3]`**（`inkling2-fused.cu:305-307`）。超出范围就匹配失败，退回独立 PERMUTE + CONT。
2. **`match_mix` 要求连续一串 CONCAT**（`c->src[1] == cgraph->nodes[i+n-1]`）。只要中间有一个不是 CONCAT，整串匹配失败。

**验证批（k=5/7 行）正是 `n_tokens > 1` 的场景。** 所以：

- 如果 `n_q ≤ 3` 且 `n_states ≤ 6` → 已融合，没问题
- 否则 → **每层每次应用一个独立 permuted copy**，48 次层访问 × 若干次 = 那 ~200 次

### 1.3 下个 agent 要做的核实

```bash
# 1. 确认验证批下 n_q / n_states 的实际取值
#    mix() 的 query 来自 layer.attn_res_query，看它的 ne[1]
#    若 n_q = n_head 之类的大值（>3），融合永远不命中

# 2. 用 tracer 数 PERMUTE/CONT 在验证批图里的次数
GGML_CUDA_INK2_TRACE=1 ... -p 0 -n 64  # 看 CONT 计数

# 3. 对比 decode(L=1) 与 verify(L=6) 的 CONT 数
#    decode 走 reshape 分支（n_tokens==1），应该为 0
#    verify 若出现大量 CONT，就是这里
```

### 1.4 如果确认是这里

三条路，按代价排：

| 方案 | 做法 | 代价 |
|---|---|---|
| **扩 n_q 上限** | `depth_mix_supported` 的 `n_q<=3` 放宽，加模板实例 | 模板数 × N，编译变慢 |
| **扩 n_states** | 同理，`n_states<=6` 放宽 | 同上 |
| **换 layout** | 让 `mix()` 直接产出 `[n_embd, n_tokens, n_q]`，从源头避免 permute | 要改 `mix` 的 GEMM 输出布局，影响面大 |

**推荐先做第一条**，因为 `n_q` 是 query 的行数，通常很小。

---

## 2. P4：4-D transpose（代码已核实，但收益需重估）

### 2.1 代码事实

`ggml/src/ggml-cuda/cpy.cu:461-464`：

```cpp
const bool can_be_transposed = nb01 == (int64_t)ggml_element_size(src0) &&
    src0->ne[3] == 1 && nb02 == ne00 * ne01 * (int64_t)ggml_element_size(src0) &&
    ggml_is_contiguous(src1);
```

`cpy.cu:206-247` 的 `ggml_cpy_scalar_cuda` 在 `transposed` 分支里**已经支持 3-D 折叠**：

```cpp
GGML_ASSERT(ne == ne00*ne01*ne02);  // ne[3] is 1 assumed
int64_t ne00n, ne01n, ne02n;
if (nb00 <= nb02) {
    ne00n = ne00; ne01n = ne01; ne02n = ne02;
} else {
    ne00n = ne00; ne01n = ne01*ne02; ne02n = 1;   // ← 折叠成 2-D 大矩阵
}
```

kernel `cpy_scalar_transpose`（`cpy.cu:45-104`）用 `nmat = ne/(ne00*ne01)` 按矩阵循环：

```cpp
const int64_t nmat = ne / (ne00 * ne01);
const int64_t n = ne00 * ne01;
for (int i = 0; i < CUDA_CPY_BLOCK_NM; ++i) {
    const unsigned int imat = blockIdx.z * CUDA_CPY_BLOCK_NM + i;
    ...
}
```

**所以 tiled 转置 kernel 本身就是为多矩阵设计的**，只是被 `ne[3]==1` 挡在 4-D 之外。

### 2.2 但收益要重估

原笔记说：

> 一个 `ggml_cont(ggml_permute(...))` 搬 2,304×1,536 F32，14.2 MB 进 14.2 MB 出用 116.4 us = 243 GB/s，而 plain D2D copy 只要 35.4 us。45.6 ms / 332.3 ms 的一个图。

**需要核实这是哪一处。** `inkling2.cpp` 里 4-D permute+cont 的候选：

| 行 | 代码 | 形状 | 是否 4-D |
|---|---|---|---|
| 306 | `ggml_cont(ggml_transpose(states))` | 3-D | ❌ ne[3]=1，但 **nb00 > nb02** |
| 540 | `ggml_cont(ggml_permute(mixed,0,2,1,3))` | 4-D 输入 3-D 输出 | 已融合（见 §1） |
| 917 | `ggml_cont(ggml_permute(table,1,0,2,3))` | 4-D | ✅ |
| 951/964 | `ggml_cont(ggml_permute(kq_b,2,0,1,3))` | 4-D | ✅ |

**line 306 是最可能的那个**：`states` 是 3-D `(n_embd, n_blocks+1, n_rows)`，`transpose` 后 `nb00` 变成大值、`nb01 = sizeof(F32)`。

按 `can_be_transposed` 逐条检查：

- `nb01 == sizeof(elem)` ✓（transpose 后第 0 维是原来的第 1 维）
- `ne[3] == 1` ✓（3-D）
- `nb02 == ne00*ne01*sizeof(elem)` ✓
- `ggml_is_contiguous(src1)` ✓

**理论上应该是 TRUE。** 如果它真的走了标量路径，说明有别的条件挡住了。

### 2.3 下个 agent 要做的核实

```bash
# 在 ggml_cpy_scalar_cuda 入口打印 can_be_transposed 和 nb00/nb02
# 确认 line 306 那条实际走了哪个分支
```

如果确认走了标量路径，**第一件事是找出为什么**——可能是 `ggml_is_contiguous(src1)` 为 false，或者 `nb02` 的计算在 3-D 下不成立。

**注意**：`nb00 > nb02` 时走 `ne01n = ne01; ne02n = ne01*ne02` 折叠。这时 kernel 的 `ne00n` 是原 `ne00`（= n_blocks+1），`ne01n` 是 `ne01*ne02`（= n_embd × n_rows）。**这是一个 (n_blocks+1) × (n_embd×n_rows) 的转置**，tile 是 32×32，能铺满。

---

## 3. P1：A 组经济性重算（原分析已过时）

### 3.1 原分析的假设

`NOTES-local.md` §A4：

> 实测接受率 37.9%（真实不重复文本），1.758 token/step
>
> | 场景 | 每 step | 每 token | tps |
> |---|---|---|---|
> | 基线（不 draft） | 14.4 ms | 14.4 ms | 85.9 |
> | 现在（draft 3 行） | 30.6 ms | 17.4 ms | 57 |
> | A1+A2+A3 全修 | 23.6 ms | 13.4 ms | 74.5 |

### 3.2 为什么过时

| 参数 | 原分析（11-26） | 现在（11-29/30） |
|---|---|---|
| 接受率 | 37.9% | **66.2%** |
| draft 行数 | 3 | **5**（DSpark）/ 8（DFlash2） |
| 基线 tok/s | 85.9 | 89.4 |
| 带投机 tok/s | 57 | **136.39** |

**接受率从 37.9% 涨到 66.2%，每 step 的 token 数从 1.758 涨到约 2.96**（`1/(1-0.662)` 的近似，实测 mean accept length 2.61–4.85）。

这完全改变了 A 组三项的优先级：

- **A1（验证批注意力逐行跑）**：draft 从 3 行变 5 行，逐行成本 ×5 而不是 ×3，**价值上升**
- **A2（drafter 是 F32）**：已换 `dspark-...-Q8_0_Old.gguf`，**这项可以划掉**
- **A3（moe_gemv 2.21× vs 微基准 1.66×）**：验证批行数变了，2.21× 这个数字需要重测

### 3.3 下个 agent 要做的

用当前配置（n=5，66.2%）重跑 A1/A3 的测量，重新填这张表。**这是决定后续所有优先级的前提。**

---

## 4. P2：`2304×384` 小 n Q8_0

### 4.1 事实

`NOTES-local.md`（2026-11-30 第六次实验）：

> Dense Q8_0 已经不值得追。`2304x3072` 跑到 int8 峰值的 133%，`2304x1024` 83%，`3072x2304` 133%，**`2304x384` 只有 50%**。整组 23.8 ms / 332.3 ms。

### 4.2 为什么值得单独看

n=384 在 2304 的 hidden 下，明显是 **GQA 的 KV 投影**（8 KV head × 48 维 = 384）或类似的窄投影。

M=1536 时 n 太小，tile 铺不满 —— 这是**唯一一个「已知未达 roofline 且成因明确」的 kernel**。

### 4.3 思路

decode 侧已经有 `FUSED MUL_MAT x5 q8_0`（48 组，每组 5 个），说明框架支持把多个投影合成一次调用。

**动作**：把 q/k/v 三个 2304×384 拼成 2304×1152 一次做。需要确认：

1. 这三个投影的输入是否同一个张量（是的话直接 concat 权重）
2. `match_gate`/`match_mix` 的匹配逻辑能否扩展到这种合并

**注意**：如果它们已经在 `FUSED MUL_MAT x5` 里了，那 50% 是因为融合后仍然 n 小，需要看融合后的实际 n。

---

## 5. P3：深上下文 6 ms/token 归因

### 5.1 事实

`NOTES-local.md`：

> decode at 145k 读 **57.6 tok/s**（17.4 ms/token），64 上下文是 88（11.4 ms），**6 ms 未归因**。KV 读 2.3 GiB/token，800 GB/s 下 2.9 ms，带宽和 attention 都解释不了。

split-K 已排除：

> `GGML_CUDA_DISABLE_BANDED_MMA=1`（split 路径）对默认：decode at 145k **58.9** vs **57.6**（+2.3%，在噪声内）。

### 5.2 三次归因尝试都失败

笔记记录了三种方法都失败：

1. `llama-bench -p 145000 -n 32` → prefill 和 decode 图合并（都是 ~12,546 节点，tracer 按节点数分组）
2. `GGML_CUDA_INK2_TRACE_AT` 从不触发（`resolved` 没到打印点）
3. 缩小 `GGML_CUDA_INK2_TRACE_NODES` 到 decode 范围 → 在这个深度错过

### 5.3 建议

**先修 tracer，不要猜。** 笔记自己说了「在归因之前不要动深上下文 decode」，这个纪律是对的。

具体：在 server 的 decode 路径上加 `evt_close` 钩子（笔记说「server's decode at depth still does not reach `evt_close`」）。

---

## 6. P5：DFlash2 `block_size`

### 6.1 外部数据（`ellis-x/Inkling2Mini-for-Inkling2Mini`，s030）

那个仓库用同一族 drafter，测了 block size 与接受率：

| block size | 平均接受 | 接受率 | 每轮 token |
|---|---|---|---|
| 2 | 0.852 | 0.853 | 1.852 |
| 4 | 1.760 | 0.439 | 2.760 |
| 8 | 2.469 | 0.201 | 3.469 |

**注意 bs=2 接受率 0.853，bs=8 只有 0.201，但每轮 token 数是 1.85 vs 3.47。**

### 6.2 对本机的意义

本机 DFlash2 的 mean accept length 是 **4.85**，比那个引擎 bs=8 的 3.47 还高。说明：

- 要么本机的验证/提交实现更高效
- 要么文本不同（本机是代码/提示计数）

**问题**：DFlash2 的 `block_size=8` 是模型自带的（safetensors 里的配置），不是 llama.cpp 参数。**能不能改？**

如果能改到 4：
- 验证成本减半（4 行 vs 8 行）
- 接受率可能升到 0.44
- 每轮 2.76 token

按本机 136 tok/s 反推，**这可能是个甜点**。

### 6.3 核实方法

```bash
# 看 dspark 模型元数据里的 block_size
# tools/convert_mtp_to_dspark.py 或 gguf 的 metadata
# 以及 ggml/src/ggml-cuda/ 里 verify 路径是否硬编码 8
```

---

## 7. 已封方向（不要重试）

来自 `NOTES-local.md` §J9 和「What did not help」，已实测：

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

**重要认知**（§"What did not help"）：

> 带宽和算力都不是瓶颈：decode 每 token 读 1.70 GiB，153 GB/s，而实测峰值 909 GB/s；用 0.95 TFLOPS / 123。
> 时间在 MoE gather —— 每层 128 个专家里取 8 个，每个从 VRAM 不同位置读，带宽再多也修不了。

**这条解释了为什么「读更少」（q4_0 V、更小 KV）不帮忙。**

---

## 8. 与其他实现的关系

本机 136.39 tok/s 的横向位置：

| 实现 | 硬件 | decode 代码场景 | 备注 |
|---|---|---|---|
| **本机（本分支）** | 7900 XTX 24GB eGPU | **136.39**（DSpark n=5） | 实测 |
| 本机（DFlash2） | 同上 | **155–168** | 实测，+20% |
| AMD Makdok 分支（作者） | 7900 XTX 24GB | 110–111 | README，n=3 |
| Intel B70 | Arc Pro B70 32GB 180W | 165.9 @4K | Adaptive DSpark-7 |
| 3090 配方 | RTX 3090 ×2 | 313 | 官方 NVFP4，TP2 |
| 3090 配方 | RTX 3090 ×1 | 242 | |

**注意**：你的 DFlash2 数字（155–168）已经接近 Intel B70（165.9），而 B70 是 32GB / 180W 的卡。

**关键差异不在 kernel，在接受率**：

| | 接受率 / mean accept |
|---|---|
| 本机 DSpark | 66.2% / 2.61 |
| 本机 DFlash2 | 78.9% / **4.85** |
| Intel Adaptive-7 | ~2.2（反推） |
| 3090 | ~4.4–4.5 |

**3090 用官方 checkpoint 原样的 NVFP4（不改盘上字节），接受率最高。** 你用 GGUF Q4_K_XL（专家实际 NVFP4），DFlash2 的 4.85 已经很接近。

**推论**：如果接受率能再提，收益直接乘上去。而接受率受三个因素影响：

1. 采样温度（你现在 `--temp 1.0`，如果任务允许低温，接受率会升）
2. 量化一致性（drafter 与 target 的数值一致性）
3. draft 宽度与文本可预测性

**第 1 条值得测**：`--temp 1.0` 是模型推荐值，但如果你的实际用途允许 `temp 0.6` 或更低，接受率会显著上升。这不是「投机调参」，是「场景选择」。

---

## 9. 给下个 agent 的行动清单

按顺序，每步都有明确的验收标准：

```bash
# ── 第 1 步：核实 P0（半天）────────────────────────
# 数验证批图里的 CONT/PERMUTE 次数
GGML_CUDA_INK2_TRACE=1 llama-server ... -p 0 -n 64
# 对比 n_tokens=1（decode）与 n_tokens=6（verify）的 CONT 计数
# 验收：若 verify 的 CONT >> decode，P0 成立

# 检查 n_q / n_states 实际值
# 在 ggml_cuda_ink2_match_mix 里打印，或看 layer.attn_res_query 的 ne[1]
# 验收：若 n_q > 3 或 n_states > 6，融合不命中，就是这里

# ── 第 2 步：重算 A 组（半天）──────────────────────
# 用当前 n=5 / 66.2% 重测 A1（验证批 attention）和 A3（moe_gemv 倍数）
# 验收：给出新的每 step / 每 token 分解表

# ── 第 3 步：核实 P4（半天）────────────────────────
# 在 ggml_cpy_scalar_cuda 入口打印 can_be_transposed
# 验收：确认 line 306 走的是标量还是 tiled 分支

# ── 第 4 步：DFlash2 block_size（半天）─────────────
# 查 dspark 模型元数据的 block_size，看能否改
# 验收：能否构造 block_size=4 的 drafter

# ── 第 5 步：温度实验（1 小时）─────────────────────
# --temp 0.6 / 0.8 对比 1.0，看接受率与质量
# 验收：给出「接受率 × 质量」的权衡表
```

**第 5 步最便宜，建议先做** —— 只改一个参数，但可能直接影响 136 → 150+。

---

## 10. 参考

- 本仓库：`zhuchiheng/llama.cpp-inkling2-amd`，分支 `inkling2-amd`
  - `NOTES-local.md`（105 KB，本机全部测量记录）
  - `src/models/inkling2.cpp`（1089 行，Inkling 2 计算图）
  - `ggml/src/ggml-cuda/ggml-cuda.cu`（融合匹配框架，`match_*` 系列）
  - `ggml/src/ggml-cuda/inkling2-fused.cu`（3106 行，融合 kernel）
  - `ggml/src/ggml-cuda/cpy.cu`（转置 kernel）
- 对比材料：`docs/inkling2-mini-三仓库对比.md`（AMD / Intel / 3090 三份社区方案）
- 反面参照：`ellis-x/Inkling2Mini-for-Inkling2Mini`（AI 自写引擎，DSpark 投机被量化否决）

---

*整理日期：2026-12-01。所有代码位置基于 `inkling2-amd` 分支当时快照。*
