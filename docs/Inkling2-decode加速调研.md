# Inkling 2 Mini 单请求 decode 加速：完整调研

> **目标**：单请求 decode 最快。
> **本机基线**：RX 7900 XTX 24GB（gfx1100，eGPU over OCuLink）/ Ryzen 7 8845H / 32GB DDR5 / Windows 11 / HIP SDK 6.4。
> **当前成绩**：**136.39 tok/s**（DSpark n=5，接受率 66.2%），无投机 89.4，prefill 3266 tok/s。
>
> **2026-11-30 实测更新**：上面这行是 11 月 27 日的数据，已过期。当前默认是 **DFlash2**（`-ub 1536`），
> 计数型 prompt 上 155–168 tok/s、接受率 78.9%；prefill 在 32,768 token 上 2,897–2,910 tok/s。
> 本文 §0.0 的配置速览、§2.1 的无损采样结论、§3.2 的 CONT 归因都已被实测推翻或修正，见 §0.3。
>
> 本文合并自四轮调研：本机现状盘点、外部仓库扫描、代码审计、三份社区方案对比。
> 按主题组织，同类内容归并；所有数据、代码位置、实测记录均保留。
>
> 整理日期：2026-12-01。代码位置基于 `inkling2-amd` 分支当时快照。

---

## 目录

- [0. 结论摘要](#0-结论摘要)
- [1. 本机现状：钱花在哪](#1-本机现状钱花在哪)
- [2. 立刻能试的（不改代码）](#2-立刻能试的不改代码)（含 hot31k drafter、无损采样、n-gram）
- [3. 需要改代码的](#3-需要改代码的)
- [4. 基础 kernel 的隐藏空间](#4-基础-kernel-的隐藏空间)（含「移植 nib kernel 值不值得」「能否超越 nib」）
- [5. 接受率：跨方案的核心变量](#5-接受率跨方案的核心变量)
- [6. 量化质量](#6-量化质量)
- [7. 已封方向（不要重试）](#7-已封方向不要重试)
- [8. 外部方案全景](#8-外部方案全景)（含 **§8.4 Drafter 生态全景**）
- [9. 三份社区方案深度对比](#9-三份社区方案深度对比)
- [10. 行动清单](#10-行动清单)
- [10.7 实测：RTX A1000 6GB 新运行环境](#107-实测rtx-a1000-6gb-新运行环境2026-12-03)
  - §10.5 Arcan 实测（构建通过，跑不起来）
  - §10.6 liedwardtw/Strata 实测（本机构建通过，速度与正确性二选一）
- [11. 参考](#11-参考)

---

## 0. 结论摘要

### 0.0 当前配置速览（读本文前先看这个）

| 项 | 当前值 | 出处 |
|---|---|---|
| **投机类型** | **`--spec-type draft-dflash2`**（2026-11-30 起为默认；旧表写的 DSpark 已不是默认） | `scripts/inkling2-amd/start.bat` |
| drafter 文件 | `dflash2\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` | 同上 |
| `n_max` / `n_ubatch` | 5 / 512（65536 档）或 256（131072 档以上） | 同上 |
| `-b` / `-ub` | 8192 / **1536**（不是 2048；`-ub 1536` 在读写两侧都更快） | `NOTES-local.md` |
| 上下文 | `-c 262144`（默认档；`start.bat 65536` 可切换） | 同上 |
| 温度 | 1.0 | 同上 |
| 采样 | `--backend-sampling` | 同上 |
| 权重 | `Inkling-2-Mini-UD-Q4_K_XL-old.gguf`（arch `inkling2`；专家实际 NVFP4） | 同上 |
| **成绩** | 计数 prompt **155–168 tok/s**（接受率 78.9%、mean len 4.85）；prefill 32,768 token 上 **2,897–2,910 tok/s** | 本机实测 2026-11-30 |

**DSpark 现在是备选**：同一批 prompt 上 134–136 tok/s（接受率 66.2%），DFlash2 在三个深度档位分别 +9% / +9% / +21%。切换方式：`--spec-type draft-dspark -md dspark-...gguf`。详见 §5.1。

### 0.1 最重要的一条

**你的仓库已经内置了无损投机采样，只是默认关闭。**

`common/common.h:354`：

```cpp
bool probabilistic = false; // sample the draft and verify by rejection, instead of argmax and match
```

参数名 `--spec-draft-sampling probabilistic`。代码显示这是**完整实现，不是实验代码**（详见 §2.1）。

**但 2026-11-30 实测它是负收益，不要开**：接受率 36.3 → 51.3 %，decode 却从 82.2 掉到 41.3 tok/s（三种 prompt
合计 −48.5 %）。原因是 `speculative.cpp:1605` 的 `all_outputs` 被强制为真，每个 block 位置都要出 logits。
细节与数据见 §2.1.4。

### 0.2 总排序

**还能做的（按 2026-12-01 实测 + Strata 复盘重排）**

| 优先级 | 项目 | 预期收益 | 成本 | 依据 | 章节 |
|---|---|---|---|---|---|
| **P0** | **slot-major MoE** | 解锁 `n_max` 8，理论上限 **2×** | 3-5 天 | Strata 的 1.2× 摊薄 | §8.3e.11 第 21 项 |
| **P1** | **GQA-shared decode** | 长上下文 **+28%** | 3-5 天 | Strata 实测 | §8.3e.13.5 S1 |
| **P2** | **DPP warp reduce** | **+6%**，bit-exact | 1 天 | Strata 实测 | §8.3e.13.5 S6 |
| **P3** | **scale2 / Nib-Pack** | 待判定：KLD 3× 或只剩 9% | 1-2 天 | 需先跑 §8.3e.9 ⑨ | §8.3e.9 |
| **P4** | **自造中文/代码词表** | 未知；中文接受率只有 25.3%，空间最大 | 半天 | 脚本已给 | §2.0.4 |
| **P5** | NT 加载 + 保 Infinity Cache | 带宽最大单项 | 2-5 天 | Arcan | §8.3e.5 ① |
| **P6** | 融合 QKV + attention | launch + 局部性 | 1 周 | Arcan | §8.3e.11 #5 |
| **P7** | device-only verify | 若存在 routing 回读则很大 | 待查 | Strata 169→60 ms | §8.3e.13.5 S2 |
| **P8** | `2304×384` 小 n Q8_0 合并 | decode 数 ms | 3-5 天 | 笔记实测 50% roofline | §3.7 |
| **P9** | Quest 稀疏注意力 | 长上下文 +184% | 高 | nib 实测 | §3.6 |
| **P10** | 单体 kernel（减 node 数） | Windows 上唯一能拿回 WDDM 7-8% 的手段 | **2-4 月** | Arcan + Strata | §8.3e.11 #20 |
| **P11** | GaaD（grammar 作 draft） | 未知 | 中 | 真正空白点 | §3.5 |
| **P12** | 训练专用 drafter | 未知 | **高**（要训练） | 有人在做 | §8.4 |

**已关闭的（实测过，别再排）**

| 原优先级 | 项目 | 实测结果 | 出处 |
|---|---|---|---|
| ~~P0~~ | probabilistic 无损采样 | ❌ 接受率 +15 点，但 decode **−48.5%** | §2.1.4 |
| ~~P0~~ | hot31k 降维 drafter | ❌ `joint_proj` 形状不匹配（2816 vs 5120） | §9 第 -1 步 |
| ~~P1~~ | 五种 ngram | ⚠ 合成 +7.9%，但真实任务 `content` 恒为空 | §2.2.6 / §9 第 1 步 |
| ~~P2~~ | 修 `mix_rows` 非融合路径 | ❌ 假设不成立：verify 图 **0 次 CONT** | §9 第 5 步 |
| ~~P3~~ | 按新接受率重算 A 组 | ❌ A 组是 RustingStrata 的，本仓库无 Rust 代码 | §9 第 6 步 |
| ~~P7~~ | shortlist head | ❌ 上限 4-17%，且 `d2t` 机制已存在只缺模型 | §9 第 11 步 |
| ~~P8~~ | NVFP4 分层量化 | ✅ 已在 `NVFP4-Mixed`；只剩 `-23`/`-All` 的体积方向 | §9 第 9 步 / §8.3e.9 ⑨ |
| ~~P9~~ | 4-D transpose | ❌ 已跑满 **1,094 GB/s**（151 MB/次） | §9 第 8 步 |
| ~~P6~~ | 深上下文 6 ms/token 归因 | ✅ 已归因：**依赖链 + SFU expf，不是带宽** | §8.3e.13.2 常数三 |


### 0.3 三处对原笔记的修正

| # | 原说法 | 实测核实结果 | 详见 |
|---|---|---|---|
| 1 | 「394 个 CONT 是转置，只跑到 memcpy 30%」，据此把 4-D transpose 列为首要目标 | **部分成立**：尾图那 394 次确实是转置；但主 prefill 图里还有 **1,033 次 CONT = 142.5 ms（18.2 %）**，是相对偏置的 `kq_b` 转置（`f32[2560,128,24]`，456 GB/s），与 depth-mix 无关。depth-mix 那条路径确实已融合（`rows_first`） | §3.1 / §3.2 |
| 2 | 「无损采样需要移植」 | **已内置**，`probabilistic = false` 默认关着 —— 但**开了是负收益**，见下一行 | §2.1 |
| 3 | 「`--spec-draft-sampling probabilistic` 是 P0」 | **实测 −48.5 %**：接受率 36.3→51.3 %，decode 82.2→41.3 tok/s。`speculative.cpp:1605` 的 `all_outputs` 强制全位置出 logits，代价远超接受率收益 | §2.1.4 |
| 4 | 「ngram 更差（117.8）」，`n_min=48` | **`n_min=48` 确实是坑（−0.4 %），但 `n_min=0` 是 +7.9 %**：接受率 28.7→42.9 %，中文 +15 % | §2.2.6 |
| 5 | §0.0 说当前默认是 DSpark / `-ub 2048` / 136.39 tok/s | 已过期：默认是 **DFlash2 / `-ub 1536`**，计数 prompt 155–168 tok/s | 本表上方 |

---

## 1. 本机现状：钱花在哪

### 1.1 decode 成本模型（深度扫描）

`NOTES-local.md` §J1 的深度扫描（llama.cpp Makdok/HIP，6 个深度点，`--temp 0`，无投机）：

| 深度 | 268 | 1,528 | 4,019 | 7,744 | 9,307 | 21,211 |
|---|---|---|---|---|---|---|
| ms/token | 11.47 | 12.18 | 12.34 | 12.51 | 12.62 | 13.17 |

拟合 **`ms/token = 11.45 + 8.1e-5 × 深度`**；对照 Strata 是 `11.7 + 2.58e-4 × 深度`。

| | 固定成本（深度 0） | 每 key 注意力 | 65k 处 |
|---|---|---|---|
| llama.cpp | **11.45 ms** | **8.1e-5 ms** | 16.7 ms → 60 tps |
| Strata | 11.7 ms | **2.58e-4 ms（3.2×）** | 28.5 ms → 35 tps |

**两个关键结论**：

1. **固定成本两家几乎一样（11.45 vs 11.7）** —— 「llama.cpp 靠 launch 融合领先」的猜测被否定
2. **长上下文的差距 100% 是注意力斜率（3.2×）**，不是别的东西

### 1.2 那 11.45 ms 里 MoE 只占 25%

按 Strata 的可信剖面折算（`NOTES-local.md` §J2）：

| 组成 | 时间 | 占比 |
|---|---|---|
| **MoE 专家流**（1.72 GB） | **2.9 ms** | 25% |
| 注意力（深度 512） | 1.8 ms | 16% |
| 220 次小 `gemv_q` | 1.7 ms | 15% |
| `ink_mix` | 1.6 ms | 14% |
| `ink_ctrl_out` + `ink_route` | 1.4 ms | 12% |
| `rms_norm` + `ink_conv` | 0.8 ms | 7% |

**读专家权重只花 25%，75% 在别处。** 理论天花板（非 MoE 趋零）= 1.72 GB / 460 GB/s = 3.7 ms ≈ 270 tps，两家共同。

### 1.3 decode 逐 op 剖析（12,464 节点 = 一个 token）

`NOTES-local.md`（2026-11-29，`-p 0 -n 64`，纯 decode 图，10,589 us）：

| op | per token | each | share |
|---|---:|---:|---:|
| FUSED MUL_MAT_ID x4 nvfp4（MoE 专家） | 2,596 us | 29.5 us | **24.5 %** |
| FUSED MUL_MAT x5 q8_0 | 1,336 | 27.8 | **12.6 %** |
| MUL_MAT q8_0 | 1,154 | 23.5 | **10.9 %** |
| FUSED CONCAT x33 / x11 / x8 / x6 / x7 ... | ~2,100 | 8-27 | **~19 %** |
| FLASH_ATTN_EXT f16 kv 256（滑窗） | 478 | 10.0 | 4.5 % |
| FUSED RMS_NORM x2 | 463 | 3.0 | 4.4 % |
| MUL_MAT_ID q8_0 | 354 | 44.3 | 3.3 % |
| FUSED PAD x9 | 283 | 5.9 | 2.7 % |
| MUL_MAT bf16 | 238 | 3.7 | 2.2 % |

两个突出点：

- **布局拷贝占一个 token 的六分之一**。约 300 个 CONCAT launch（融合成 5~33 一组）为 loop message 搬运 hidden state；decode 时它们不随 batch 缩小，所以从 prefill 的 ~6.5% 涨到 decode 的 ~19%。
- **q8_0 产品合计 23.5%**（48 个 fused x5 组 + 49 个单独），比专家还多。attention 投影在里面。

注意：普通 decode 在 64 token 上下文时**不跑 far banded attention**（滑窗调用 kv 256 占主导），因为全局层还在走 dense 路径。

### 1.4 关键认知：带宽和算力都不是瓶颈

`NOTES-local.md` §"What did not help"：

> 带宽和算力都不是瓶颈：decode 每 token 读 **1.70 GiB**，**153 GB/s**，而实测峰值 **909 GB/s**；用 **0.95 TFLOPS / 123**。
> 时间在 **MoE gather** —— 每层 128 个专家里取 8 个，每个从 VRAM 不同位置读，带宽再多也修不了。

**这条解释了为什么「读更少」（q4_0 V、更小 KV）不帮忙。** 见 §7 的实测。

### 1.5 融合掩码的逐位定价

`NOTES-local.md`（`GGML_CUDA_INK2_FUSE_MASK` 是 bitmask，一位一个融合，`atoi` 解析——十进制！`0x7ffffffe` 会变 0）：

`-ub 512`，单进程，每次跑前后检查空闲显存。全开 89.5-91.1 tok/s，关一位的代价：

| bit | tg128 | delta | the pattern |
|---|---:|---:|---|
| 1 | 71.91 | **-20 %** | SQR, SUM_ROWS, SQRT, SCALE, FILL, DIV, CLAMP, MUL：normalize-and-clip 链 |
| 2 | 72.43 | **-20 %** | CONCAT x n, RMS_NORM, TRANSPOSE, CONT, REPEAT, MUL_MAT, SOFT_MAX, MUL_MAT：depth mix |
| 4 | 74.76 | -17 % | 另一个 mix/attention 变体 |
| 8 | 79.74 | -12 % | SSM_CONV, RESHAPE, ADD, SCALE：short-conv 尾巴 |
| 64 | 82.76 | -8.4 % | sconv 输入：CONCAT(past, cur) 加 state copy |
| 128 | 81.32 | -9.2 % | sconv with SET_ROWS state write |
| 16 | 84.37 | -6.6 % | SITU/GLU 链 |
| 32 | 84.25 | -6.7 % | router weight norm |
| 512 | 86.05 | -4.7 % | （带范围约束的 pattern） |
| 1024 | 86.52 | -4.2 % | 整个 short convolution |
| 256 | 90.20 | 0 | multi-window sconv SET_ROWS 变体：这里从不命中 |
| 2048 | 90.12 | 0 | G-product 步：从不命中 |
| 4096 | 89.82 | 0 | 从不命中 |
| 8192 | 90.14 | 0 | 未使用的位 |

**这杀死了 CONCAT 计划。** `mix()` 的拼接（看起来像三分之一的布局拷贝）在 bit 2 里，是第二有价值的融合：那些拷贝是一次 launch 加一个 depth attention，去掉拷贝保留 attention 什么也买不到。short-conv staging（bit 64）和它的 state write（bit 128）同理。

**decode 时昂贵的是 launch 数量**，这个分支已经合并了它知道的链；剩下的杠杆是继续合并。

### 1.6 融合控制链：它已经融合了

`NOTES-local.md`（2026-11-29）：

decode 剖析显示约 300 个 CONCAT launch 和约 19% 的 token 在布局组，所以 `control()` 链看起来是下一个融合目标：`CONCAT(cur, message, dim 1)` + `RMS_NORM` + `loop_down`，每层应用 4 个模块，每 token 288 条链。

写了一个融合 `concat+rms` kernel（`ink2_concat_rms_f32`，一 warp 一行半，strided 让每次 load 都是 coalesced warp transaction），挂在 `GGML_CUDA_INK2_FUSE_MASK` 的 bit 32768 后面。

**它让 decode 慢了 25%**：90.31 → 68.68 tok/s（`-ub 512`），一个 decode 图的 launch 数从 1,213 涨到 2,125。

原因是这条链**已经融合了**，在 `ggml_cuda_ink2_match_gate`（`ggml-cuda.cu:4909`，mask **bit 4**）：CONCAT、RMS_NORM、RESHAPE、MUL_MAT、MUL_MAT、TANH、SCALE、MUL、MUL、MUL_MAT、TANH、MUL、ADD，十二个节点一次 launch。把前两个节点拿出来会把 12 节点融合打碎成 2 节点加其余，而 mask 扫描已经定价这个融合禁用时是 **-17%**。

改动已回滚；图回到 1,213 launches 和 88.2 ± 0.5 tok/s。

> **给下一次的教训：先读匹配器，不要先读 profile。** 这个 session 两个错误前提（CONCAT「拷贝」和这个）都来自 op 直方图，它显示的是 *launches*，而每个 launch 已经覆盖一个融合组。存在的 pattern 才是融合的权威：`match_gate`（12 节点，bit 4）、`match_mix`（bit 2，depth attention）、四个 sconv 匹配器（bit 8/64/128/1024）、`match_post`（bit 1）等。

### 1.7 深上下文 prefill 剖析

145,000 token prompt，`-ub 1536`，q8_0 K + q4_0 V，一个 12,546 节点的图（532.6 ms）：

| op | per graph | each | share | 对照（64 token 上下文） |
|---|---:|---:|---:|---:|
| FLASH_ATTN_EXT_BANDED | 305.8 ms | **5,461 us** | **57.4 %** | 15.6 %（942 us） |
| MoE experts（x17 nvfp4） | 80.2 ms | 1,823 us | 15.1 % | 28.3 % |
| MUL_MAT q8_0 | 42.7 ms | 148 us | 8.0 % | 15.5 % |
| MUL_MAT f32 | 29.4 ms | 92 us | 5.5 % | 10.4 % |
| FUSED RMS_NORM x2 | 9.6 ms | 62 us | 1.8 % | 3.0 % |

prefill 读 145,265 token 在 1,632-1,815 tok/s。**深度处 banded attention 而非专家是长 prompt 的耗时所在**：一次调用从 64 token 上下文的 942 us 涨到 5,461 us。

参照：nib 在这张卡上读 261,526 token prompt 是 3,389 tok/s，所以这个分支慢约 2 倍，正好在 profile 指出的地方。

### 1.8 prompt 时间到底花在哪（逐图测量）

`NOTES-local.md`（2026-11-30 第六次实验）。此前每次长 prompt 剖析都有两个错误，现在都修了。

**trace key 隐藏了 product 的形状**：`ggml-cuda.cu:7050` 只按 weight type 键控 `MUL_MAT`，所以一个图里 288 个 dense Q8_0 投影落进一个桶，320 个 F32 落进另一个。key 现在带 `k` 和 `n`。

**一个 prompt 不止一个图，第二个从来没看过**。`-ub 1536` 下 32,768 token prompt 跑一个 12,546 节点的图（409.7 ms，1536-token 批次），然后一个 15,779 节点的图（332.3 ms，尾巴）。此前每次深度剖析都只引用第一个。**尾巴是 prompt 的 45%**，而且它和第一个完全不像：

| op | ms | share of the tail |
|---|---:|---:|
| FLASH_ATTN_EXT_BANDED q8_0, kv 32,768（16 calls） | 78.9 | 23.7 % |
| FLASH_ATTN_EXT f16, kv 2,560（160） | 59.2 | 17.8 % |
| MoE NVFP4（44） | 46.3 | 13.9 % |
| **CONT（394）** | **45.6** | **13.7 %** |
| MUL_MAT f32（320） | 28.4 | 8.5 % |
| MUL_MAT q8_0（289） | 24.5 | 7.4 % |

**394 个 CONT 是转置，只跑到 memcpy 速度的 30%。** 一个是 `ggml_cont(ggml_permute(...))` 搬 2,304 x 1,536 F32 张量（`src/models/inkling2.cpp:306`，loop controller 的相对偏置路径）：14.2 MB 进 14.2 MB 出用 116.4 us，即 **243 GB/s**，而同样的字节 plain device-to-device copy 只要 35.4 us。这条路径走标量转置 kernel（`cpy.cu:523`，32x32 tile，每趟 `CUDA_CPY_BLOCK_ROWS = 8` 行），因为 `can_be_transposed` 只接受 `ne[3] == 1` 而这个张量是 4-D，所以掉进 `oob_check` 变体。

45.6 ms / 332.3 ms 的一个图就为了一个 permutation，是迄今找到的最便宜目标——**但见 §3.2 的重估**。

**Dense Q8_0 不值得追了。** 按形状，在尾巴图里：`2304x3072`（96 calls）跑到 int8 峰值的 133%，`2304x1024`（96）83%，`3072x2304`（48）133%，`2304x384`（48）**50%**；整组 23.8 ms / 332.3 ms（7%）。超过 100% 不是 bug：GGUF 的 per-tensor FLOP 数多算了，因为每次调用只跑一个 ubatch，M = 1536 时这组落在峰值的 41-45%。

**gfx1100 的 int8 峰值是 145 TOPS，和 FP16 一样。** 用 `scripts/inkling2-amd/wmma_peak_i8.cpp`（16x16x16 i8，`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`，100,000 次依赖迭代，16 个累加器）测得：145 TOPS 对 143 TFLOPS FP16。早先读到 72 TOPS 是因为那个 benchmark 把每次调用算成 k=8 而不是 k=16。

### 1.9 专家 kernel 的编译产物（第一次测出）

`NOTES-local.md`（2026-11-30 第五次实验）。此前所有关于 `ink2_moe_f16` tile 形状的问题都是猜的，因为 ROCm 6.4 没有 `llvm-objdump --resource-usage`。现在 `GGML_CUDA_INK2_KSTATS=1` 通过 `hipFuncGetAttributes` 打印寄存器、静态共享内存和 spill 字节，在第一个专家 product 时打印一次；不设变量时惰性（已验证：默认运行零输出）。

| instance | regs | LDS | spill | threads |
|---|---:|---:|---:|---:|
| NVFP4, situ, one buffer, 96 | 150 | 32,256 B | 0 | 256 |
| NVFP4, no situ, one buffer, 96 | 151 | 32,256 B | 0 | 256 |
| NVFP4, situ, one buffer, 64 | 117 | 27,648 B | 0 | 256 |
| NVFP4, situ, two buffers, 64 | 122 | 55,296 B | 0 | 256 |
| Q8_0, situ, one buffer, 96 | 150 | 32,256 B | 0 | 256 |
| Q5_K, situ, one buffer, 96 | 164 | 32,256 B | 0 | 256 |

三点：

- **Spill 到处是零**，所以任何 tile 形状工作的前提成立
- **寄存器 150-165**，而同样想法的参考实现跑 112-140，即有恢复余量
- 96-token 形状的共享内存正好是 `(TM + TN)*LD*2 = (128 + 96)*144 = 32,256 B`，对每个 CU 64 KB 来说两个 block 能放、三个不能：更小的 tile 要降到 21,845 B 以下，这和参考实现交叉验证的结论一致，现在是来自我们自己的构建

**occupancy API 在 ROCm 上对这个不可用。** 它报每 CU 786,432 B LDS（硬件值的十二倍），并且对一个 150 寄存器 256 线程（在 65,536 寄存器的 CU 里放不下两次）的 block 返回 2 blocks。那一列保留在输出里但标记不可靠，因为在其他后端它是正确的；这里上面的 LDS 算术是权威。

**对交接材料的修正**：分支在 `2e0d58c` 而非 `8d78c8b`；它报告为 +5~+12% 的 in-place dequantization 在受控 A/B 后显示端到端慢 6-15%，已默认关闭；`pp32768` 现在读 2,910 tok/s 而非 2,380，所以和参考实现 3,968 的差距是 +36% 而非 +66%。

### 1.10 深上下文 attention kernel 在 MMA roofline 上，split-K 没有可给的

`NOTES-local.md`（2026-11-30）。上一轮的 5,461 us 是两个不同 op 的平均。`ggml-cuda.cu:7053` 只给 `FLASH_ATTN_EXT` 一个 shape key，所以每个 banded op 落进一个桶。现在 key 按 far/local 和 KV extent 分开。

**split-K 假设已被测试且不成立。** `fattn-banded.cu:1079` 只在 f32 路径上对 K 做 split；far mode 把 op 交给通用 flash attention，所以单行 decode 可能只跑约 24 个 CTA。用 `GGML_CUDA_DISABLE_BANDED_MMA=1`（split 路径）对默认：decode at 145k **58.9** 对 **57.6** tok/s（+2.3%，在运行间波动内），prefill 1,813 对 1,814。所以深度成本不是缺失的 split。

### 1.11 两个 tile 形状负结果

`NOTES-local.md`（2026-11-30 第四次实验）：48 queries per tile 和 occupancy 2 都更慢。

### 1.12 in-place 反量化的自我纠错

`NOTES-local.md`（2026-11-30 第三次实验 → 同日晚些时候的更正）：

- 第一次测：far op 上 **-8.9%**
- **更正**：受控 A/B 后它没能幸存 —— 端到端慢 6-15%，已默认关闭

这种自我纠错记录比任何优化都值钱。

### 1.13 far op 受字节限制，不受 barrier 限制

`NOTES-local.md`（2026-11-30 第二次实验）。landed：自适应 tile 宽度（`GGML_CUDA_INK2_FA_GQA3`，默认开）。

---

## 2. 立刻能试的（不改代码）

### 2.0 换个 drafter：现成的 hot31k 降维词表 ⭐ 与 2.1 并列最高优先级

**这是本轮搜索最重要的发现。**

#### 2.0.1 仓库已支持降维 draft vocab

`src/models/dflash.cpp:111-117`：

```cpp
// reduced draft vocab (optional): d2t maps draft rows to target token ids
int64_t n_vocab_draft = n_vocab;
const struct ggml_tensor * d2t_meta = ml->get_tensor_meta("d2t");
if (d2t_meta) {
    n_vocab_draft = d2t_meta->ne[0];
    d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_draft }, 0);
    LLAMA_LOG_INFO("%s: DFlash using d2t mapping (draft_vocab_size = %lld)\n", __func__, (long long) n_vocab_draft);
}
```

**而且 DSpark 路径直接吃这个参数**（`dflash.cpp:121`）：

```cpp
case VARIANT_DSPARK:   load_tensors_dspark(n_vocab_draft); break;
```

应用在 `dflash.cpp:519-531`：把 draft logits 通过 `d2t` scatter 回目标词表（其余填 `-INFINITY`）。

**这意味着：不需要改一行代码就能用降维 drafter。** 加载时会打印 `DFlash using d2t mapping (draft_vocab_size = ...)` 确认生效。

#### 2.0.2 现成的文件：`cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF`

https://huggingface.co/cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF（481 下载，2026-11-26）

**做法**：

- 用官方 `mtp.safetensors` 转 GGUF，`--outtype q8_0`
- `d2t`（I64，**31,740 条**）：draft 行 → target token id
- `output.weight` [2304 × 31,740] Q8_0：目标 LM-head 对应行的 Q8_0（原样拷贝，不重新量化）
- `markov_w2` 裁到同样行

**效果**：每个 draft 步读和排序的输出行数**少 6.3 倍**（31,740 vs 200,058）。

**实测（AMD Radeon 890M gfx1150 Strix Point APU，Vulkan，llama.cpp `244640b7f`）**：

32 个 chat prompt（tool-call JSON / code / mixed / prose 各 8），greedy，最多 256 token：

| drafter | tool calls | code | mixed | prose | 全部 32 | 时间加权 | 接受率 |
|---|---|---|---|---|---|---|---|
| full Q8_0 | +21.2 % s | +9.3 % s | +5.1 % | -14.4 % s | +4.5 % | +3.0 % | 55.4 % |
| **hot31k（这个文件）** | +21.3 % s | +12.0 % s | +6.4 % s | -11.5 % s | **+6.3 % s** | +5.1 % | 52.9 % |
| 43,029-token 变体 | +22.8 % s | +10.1 % s | +6.5 % s | -11.8 % s | +6.1 % s | +4.8 % | 52.9 % |

`s` = 5% 显著。无 draft 基线 13.8 tok/s，用这个文件后均值 14.8 tok/s。

**用法**：

```bash
llama-server -m Inkling-2-Mini-Q8_0.gguf -ngl 99 --jinja \
  -md Inkling-2-Mini-DSpark-q8_0-hot31k.gguf -ngld 99 \
  --spec-type draft-dspark --spec-draft-n-max 2
```

注意作者在**他们的硬件**上测出 `n-max 2` 最优（1-7 全扫过），并说「更快的硬件可能偏好 3」。

#### 2.0.3 但要看清楚它的 caveats

作者自己列的三条，**每条都和你相关**：

| Caveat | 原文 | 对你的影响 |
|---|---|---|
| **散文变慢** | 「Prose gets slower with any DSpark drafter on this hardware. Verifying 3 tokens costs about 1.8 times a 1-token decode here, because Vulkan's MoE mat-vec kernel dispatches once per token」 | 这是 **Vulkan 的特性**。你走 HIP，MoE kernel 已融合，验证成本比 1.8x 低得多 —— **你的散文不一定会变慢** |
| **热词表是英文 + 代码** | 「The drafter can never propose a token outside it, so other languages will accept fewer drafts and may run slower」 | 中文场景要重新选词表。他们测出 2.0% 生成 token 在集合外 |
| **一台机器、32 prompt、greedy** | 统计力有限 | 你的结果可能不同 |

**关键判断**：他们的散文变慢（-11.5%）是 **Vulkan 的 MoE kernel 每 token 派发一次**造成的。你走 HIP 且 §1.5 证明融合已做满 —— **这条 caveat 可能不适用于你**。

但反过来说，**如果他们硬件上散文都 -11.5%，你的散文场景也要实测**，别假设一定赚。

#### 2.0.4 自己造一个词表（脚本已给）

作者提供 `hotvocab-transform.py`：

```bash
GGUF_PY=/path/to/llama.cpp/gguf-py python3 hotvocab-transform.py \
  dspark-drafter-q8_0.gguf Inkling-2-Mini-Q8_0.gguf my-ids.json my-drafter.gguf
```

**他的选词方法**（可复制）：

1. 用 Inkling 的 `tokenizer.json` 统计 token 频率，语料约 19 MB：Debian 文档、Python 标准库、llama.cpp 源码与文档、本地管理脚本、JSON 文件
2. 加上英文词表（`/usr/share/dict/american-english`）里所有单 token 的词
3. 加上全部控制 token

**如果你做中文/中文代码混合场景**，应该用中文语料重新数。这是**低成本高收益**的定制点。

`hot31k-ids.json` 里有那 31,740 个 id 的完整列表，可以直接看。

#### 2.0.5 与 §3.4 shortlist head 的关系

**这是同一个思路的两个实现**：

| | nib 的 shortlist head | hot31k |
|---|---|---|
| 大小 | 32,834 token | 31,740 token |
| 实现 | 自己写 kernel gather | 上游 `d2t` 机制 |
| 可用性 | 需要移植 | **你的仓库已支持，直接用** |
| 收益 | nib 未单独报告 | +6.3%（混合 prompt） |

**所以 §3.4 的「shortlist head」可以从 P7 降级** —— 先用现成的 hot31k，如果有效再考虑自己优化。

#### 2.0.6 验收标准

```bash
# 1. 下载 hot31k
# 2. 在你的最优命令上只换 -md 指向它
# 3. 看加载日志有没有 "DFlash using d2t mapping (draft_vocab_size = 31740)"
# 4. 对比：code / 中文 / 散文 三类 prompt 各自的 tok/s 与接受率
```

**注意**：`n-max` 要重扫（作者在他们硬件上是 2 最优，你现在用 5）。降维后 draft 变便宜了，**最优宽度可能变大**。

### 2.1 `--spec-draft-sampling probabilistic` ⭐ 最高优先级

**代码证据**（`common/common.h:354`）：


```cpp
bool probabilistic = false; // sample the draft and verify by rejection, instead of argmax and match
```

这是**完整实现，不是实验代码**，深度集成在 DSpark 路径里：

| 位置 | 内容 |
|---|---|
| `speculative.cpp:374, 2430` | `if (!params.probabilistic)` 独立分支 |
| `speculative.cpp:383, 2439` | `a reset reseeds the chain, which breaks probabilistic drafting`（seed 链管理） |
| `speculative.cpp:1605` | `all_outputs = ... \|\| params.probabilistic`（影响图输出裁剪） |
| `speculative.cpp:1624` | `sample_rnn = has_rnn_context && params.probabilistic`（**DSpark recurrent head 专门支持**） |
| `speculative.cpp:1883` | `const bool sample = params.probabilistic && dp.result_q` |

**动作**：

```bash
# 在现有最优命令上加这一个参数
llama-server ... --spec-draft-sampling probabilistic
```

**配套项**（`speculative.cpp:3658-3660` 的警告信息直接给出了用法）：

```cpp
if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
    LOG_WRN("--spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic");
}
```

`p_min` 默认是 0.0（`common.h:350`），所以不会触发。但如果你之前调过，要设回 0。

**为什么值得做**：三个独立实现都指向它——

- **nib**（同卡 186.8 tok/s）：`lossless rejection sampling at temperature = 0 and temperature > 0`，配 adaptive confidence-threshold drafting（1–7 draft tokens/round）+ exact target-model verification + rollback
- **Intel**（B70 165.9）：`draft_sample_method: "probabilistic"` + `rejection_sample_method: "block"`，Speculative Sampling 的无损版本，数学上保证输出分布与目标模型一致
- **3090 配方**：exact speculative decoding

**代价**：`speculative.cpp:1605` 显示 probabilistic 会强制 `all_outputs`，意味着**多算一些 logits**。这是需要实测权衡的点。

**验收标准**：`--temp 1.0` 下接受率能否从 66.2%（当前 DSpark 配置）提升。如果提到 75%+，按算术 136 → 155+；如果能到 78.9%（DFlash2 在计数 prompt 上的水平，见 §5.1），直接到 160+。

#### 2.1.4 实测结论：接受率涨了，速度腰斩（2026-11-30）

同一台机器、同一个二进制、同一组三个 prompt（code / prose / zh，各 256 token），只加 `--spec-draft-sampling probabilistic`：

| 配置 | code | prose | zh | 接受率 | 合计 |
|---|---:|---:|---:|---:|---:|
| 基线 DFlash2 | 82.2 | 67.4 | 63.8 | 36.3 % | 213.4 |
| `probabilistic` | **41.3** | **33.7** | **34.8** | **51.3 %** | **109.8（−48.5 %）** |

接受率确实从 36.3 % 提到 51.3 %，但 decode 掉了一半。**这是 `all_outputs` 的代价，不是实现问题**：probabilistic
让 `speculative.cpp:1605` 的 `all_outputs` 恒为真，于是每个 block 位置都要算并输出 logits，验证行的成本涨了
远不止接受率补回来的部分。

**结论：这一项关掉。** 若将来要重启，前提是先把 `all_outputs` 从 probabilistic 上解耦（只对实际要验证的位置出
logits），那是改代码的活，不是加参数。

### 2.2 n-gram 投机：五种实现 + 一个重要的数据陷阱

#### 2.2.1 五种类型

`speculative.cpp:84-88`：

```cpp
{"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
{"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
{"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
{"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
{"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
```

**`NOTES-local.md` §J4 的记录**：

> 投机类型 | dspark / ngram / 混合 | **dspark 单独** | 混合更差（117.8）

**问题是：你测的是哪个 ngram？** 五种实现差异很大。

#### 2.2.2 ⚠ 一个关键的数据陷阱：`ngram-mod` 的 126.6 tok/s 不是 llama.cpp 的

`NOTES-local.md` §G6 里那段数据**属于 RustingStrata（Vulkan），不是 llama.cpp**：

> `--spec-type ngram-mod --spec-draft-n-max 8` → **126.6 tok/s**，不需要 drafter 文件。
> 但真实不重复文本上它是 80.7（对 81.2 基线，约等于无效）；DSpark 在同条件 29.3（更差）。

同一节的上下文明确是 Strata：

> **新判据**：一个被验证的行成本 ≈ **0.84 个解码 token**（llama.cpp 约 **0.2**）。
> 打平需要接受率 ≈80%，与 draft 长度无关。**差距是 4 倍的验证行成本，不是 draft 质量。**

**这是本次调研最重要的一个澄清**：

| | Strata（Vulkan） | llama.cpp（HIP） |
|---|---|---|
| 验证行成本 | **0.84 个 decode token** | **0.2 个** |
| 打平所需接受率 | ~80% | **~20%** |
| `ngram-mod` 结果 | 126.6（bench 段落）/ 80.7（真实文本） | **未测** |

**推论**：Strata 上 `ngram-mod` 「真实文本无效」是因为它的验证行贵 4 倍。**在 llama.cpp 上打平线只要 20% 接受率，`ngram-mod` 很可能有效。**

这个区别决定了 §2.2 该不该做 —— **该做，而且优先级比我之前判断的高。**

#### 2.2.3 各实现的机制（读代码）

**`ngram-mod`**（`speculative.cpp:2723-2880`）—— 最值得试的一个：

- 哈希表索引 n-gram，**4M 槽位**（`mod(n_match, 4*1024*1024)`）
- 默认 `n_match = 24`、`n_max = 64`、`n_min = 48`
- `begin()` 把整个 prompt 的 n-gram 灌进表
- `draft_one()` 用最后 `n` 个 token 查表，命中就连续往外吐
- **占用率超过 25% 会自动 reset**（`f_thold = 0.25`）
- **`n_match < 16` 会警告「质量可能差」**（引用上游 PR #19164）

关键代码：

```cpp
// 每 32 token 增量灌表
if (sinfo.i_last + 32 < cur_len) {
    for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
        mod.add(prompt.data() + i);
    }
    sinfo.i_last = cur_len - n;
}

// 连续查表往外吐
for (int i = 0; i < params.n_max; ++i) {
    const llama_token token = mod.get(result.data() + i);
    if (token == common_ngram_mod::EMPTY) {
        if (i < params.n_min) { result.clear(); return; }   // 不足 n_min 就放弃
        result.resize(n + i);
        break;
    }
    result[n + i] = token;
}
```

**`n_min = 48` 的含义**：一次要吐出至少 48 个 token 才提交，否则整轮放弃。**这是为代码复制场景设计的** —— 通用对话里很少能连续命中 48 个。

**`ngram-simple`**（`2624-2668`）—— 最简单，无状态：

```cpp
void begin(...) override { /* noop */ }
bool process(...) override { /* TODO: implement */ return true; }
void draft(...) override { *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last); }
```

**`process()` 是空实现**（TODO），说明它不从 target 的实际输出学习，只用 prompt。这是它效果差的结构性原因。

**`ngram-map-k` / `k4v`**（`2669-2722`）—— 带 key 映射，有 `begin` / `draft` / `accept` 三个钩子，比 simple 完整。

**`ngram-cache`**（`2917`）—— 缓存式，实现细节未展开。

#### 2.2.4 参数敏感性：这是最可能被忽略的地方

`ngram-mod` 的三个参数对结果影响巨大：

| 参数 | 默认 | 含义 | 调优方向 |
|---|---|---|---|
| `n_match` | **24** | 匹配窗口大小 | 小于 16 会警告质量差。代码类内容可以试 **12-16**（更易命中） |
| `n_max` | **64** | 最多投多少 | 你现在 draft 只投 5 个，这个默认值形同虚设 |
| `n_min` | **48** | 少于此就放弃整轮 | **对通用对话太苛刻**，建议降到 8-16 |

**关键洞察**：`n_min = 48` 是为「大段代码复制」设计的。你的场景如果是「改代码、引用」，可能命中；如果是「解释代码」，很少能连出 48 个。

**建议先试 `--spec-ngram-mod-n-min 8` 之类（具体参数名需查 `common/arg.cpp`）。**

#### 2.2.5 动作

```bash
# 1. 先确认 llama.cpp 上的真实基线（不是 Strata 的数字）
#    当前 136.39 是 DSpark n=5

# 2. 逐个测五种 ngram，每种都要看：
#    - 代码场景（改代码、引用）
#    - 散文场景
#    - 中文场景
--spec-type ngram-mod
--spec-type ngram-map-k4v
--spec-type ngram-cache
--spec-type ngram-simple      # 预期最差（process 是 TODO）
--spec-type ngram-map-k

# 3. 对 ngram-mod 单独扫 n_match / n_max / n_min
#    验收：哪个组合 > 136.39

# 4. 混合投机：你笔记说 117.8 更差，但那可能也是 Strata 的数据，需在 llama.cpp 上重测
```

**验收标准**：Strata 上 `ngram-mod` 真实文本 80.7 vs 基线 81.2（无效），但那是 0.84 行成本。**你在 llama.cpp 上 0.2 行成本，打平线只要 20% 接受率** —— 如果 `ngram-mod` 在代码场景能到 30%+，就是净赚。

**对照**：Intel 有 `INKLING2_VLLM_NGRAM=1` 配 `prompt_lookup_min/max: 12`，那是 12-gram。你的 `ngram-mod` 是 24-match / 64-max，粒度不同。

#### 2.2.6 实测结论：`n_min` 的默认值是个坑，改 0 后 +7.9 %（2026-11-30）

同一台机器、同一个二进制、同一组三个 prompt（code / prose / zh，各 256 token）：

| 配置 | code | prose | zh | 接受率 | 合计 |
|---|---:|---:|---:|---:|---:|
| 基线 DFlash2 | 82.2 | 67.4 | 63.8 | 36.3 % | 213.4 |
| `ngram-mod`，`n_min=48`（默认） | 73.8 | 67.3 | 71.4 | 28.7 % | 212.5（−0.4 %） |
| **`ngram-mod`，`n_min=0`** | **85.4** | **71.5** | **73.4** | **42.9 %** | **230.3（+7.9 %）** |

**默认的 `n_min=48` 是错的**：它要求先有 48 个 token 的匹配上下文才起草，短对话里几乎不触发，接受率反而比
DFlash2 低。改成 0 之后接受率 28.7 → 42.9 %，三种 prompt 全面胜出，**中文提升最大（63.8 → 73.4，+15 %）**。

命令：

```bat
--spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 8
```

优点：**不需要 drafter 模型，不占显存**。缺点：`n_max=8` 时 mean draft length 只有 2.57，比 DFlash2 的 4.85 短，
所以在**强可预测**的长文本（重复结构、代码）上 DFlash2 可能仍更强 —— 这一项要按场景选，不是无条件替换。

**待做**：在真实的计数/散文/代码长 prompt 上复核（上面三个 prompt 只有 256 token，接受率绝对值偏低，相对排序
可信）。以及扫 `n_max`（4 / 8 / 16）与 `--spec-ngram-mod-n-match`。

### 2.2b Engram —— 不是推理优化，别混

搜索时会出现 **DeepSeek Engram**（arXiv:2601.07372），容易和 n-gram 投机混淆。**两者完全不同**：

| | n-gram 投机（`ngram-mod` 等） | Engram |
|---|---|---|
| 本质 | **推理时**从 prompt 里找重复片段做 draft | **训练时**给模型注入条件记忆 |
| 需要训练 | ❌ 不需要 | ✅ **需要**（PEFT / 全参微调） |
| 改模型权重 | ❌ 不改 | ✅ 改（加 adapter 或改结构） |
| 对推理速度 | 直接提升（若接受率高） | 间接（模型更强，但 FLOPs 不变） |
| 对你的价值 | **可以立刻试** | **不适用** |

参考实现：
- 官方：`deepseek-ai/Engram`
- 非官方 PEFT：`QingGo/engram-peft`（55★，`pip install engram-peft`）

Engram 的原理（引自 engram-peft）：

> Engram decouples **static knowledge storage** from **dynamic reasoning** using a sparse retrieval mechanism, allowing models to scale their factual memory without increasing inference FLOPs.

**关键**：「不增加推理 FLOPs」是说它不拖慢推理，**不是说它能加速推理**。它是让模型记住更多事实的架构改造。

**结论：Engram 对你的「超高速 decode」目标无直接价值。** 除非你打算微调模型（那是另一个项目）。

### 2.3 `p_split` —— 从未测过的参数

`common.h:348`：

```cpp
float p_split = 0.1f; // speculative decoding split probability
```

**`NOTES-local.md` 里完全搜不到这个参数。** 默认 0.1，控制投机解码的「分裂概率」。

**待查**：语义是什么？影响什么？可能是 draft 树的形状控制。

### 2.4 `n_min`

`common.h:345`：

```cpp
int32_t n_min = 0; // minimum number of draft tokens to use for speculative decoding
```

默认 0（不设下限）。**如果发现某些轮 draft 太少，可以设一个下限。**

### 2.5 已确认在用的（不用动）

| 参数 | 位置 | 状态 |
|---|---|---|
| `--backend-sampling` | `common.h:352`，默认 `true` | 已开（`NOTES-local.md` §J8 命令里就有） |
| `INKLING2_DSPARK_DEV` | `speculative.cpp:1515`，默认开 | 已开 —— 把 target 中间特征从 device buffer 注入 drafter，避免 host 往返 |
| `--temp 1.0` | 模型推荐值 | 见 §5.5 的温度讨论 |

**注意**：`--spec-draft-sampling probabilistic` 可能会改变 `--backend-sampling` 的收益（因为采样从 argmax 变成 rejection）。

### 2.6 `INKLING2_DSPARK_ALL`

`speculative.cpp:1605`：

```cpp
const bool all_outputs = !has_rnn_context || params.probabilistic || std::getenv("INKLING2_DSPARK_ALL") != nullptr;
```

强制所有 block 位置都出 output（默认只出 1..n_draft）。**和 probabilistic 有交互** —— 开了 probabilistic 就自动开这个。

---

## 3. 需要改代码的

### 3.1 P2：`mix_rows` 的非融合路径（代码已核实）

#### 3.1.1 代码事实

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

`ggml-cuda.cu:6953` 把它传给 kernel：

```cpp
ggml_cuda_op_ink2_depth_mix(*cuda_ctx, m.states, m.n_states, m.query,
                            cgraph->nodes[out], m.eps, m.scale, m.rows_first);
```

`inkling2-fused.cu:310-331` 里 kernel 用 `st`/`sq` 两个 stride 直接按目标布局写：

```cpp
const int64_t st = rows_first ? a.n_embd : (int64_t) n_q*a.n_embd;
const int64_t sq = rows_first ? n_tokens*a.n_embd : a.n_embd;
```

#### 3.1.2 这意味着什么

**当 `n_tokens > 1 && mixed->ne[1] > 1` 时，permuted copy 是融合的，不产生独立 CONT。**

但有两个例外路径会掉出去：

1. **`ggml_cuda_ink2_depth_mix_supported(n_states, n_q)` 只接受 `n_states ∈ [2,6]` 且 `n_q ∈ [1,3]`**（`inkling2-fused.cu:305-307`）。超出范围就匹配失败，退回独立 PERMUTE + CONT。
2. **`match_mix` 要求连续一串 CONCAT**（`c->src[1] == cgraph->nodes[i+n-1]`）。只要中间有一个不是 CONCAT，整串匹配失败。

**验证批（k=5/7 行）正是 `n_tokens > 1` 的场景。** 所以：

- 如果 `n_q ≤ 3` 且 `n_states ≤ 6` → 已融合，没问题
- 否则 → **每层每次应用一个独立 permuted copy**，48 次层访问 × 若干次 = 那 ~200 次

#### 3.1.3 核实方法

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

#### 3.1.4 如果确认是这里

| 方案 | 做法 | 代价 |
|---|---|---|
| **扩 n_q 上限** | `depth_mix_supported` 的 `n_q<=3` 放宽，加模板实例 | 模板数 × N，编译变慢 |
| **扩 n_states** | 同理，`n_states<=6` 放宽 | 同上 |
| **换 layout** | 让 `mix()` 直接产出 `[n_embd, n_tokens, n_q]`，从源头避免 permute | 要改 `mix` 的 GEMM 输出布局，影响面大 |

**推荐先做第一条**，因为 `n_q` 是 query 的行数，通常很小。

### 3.2 P9：4-D transpose（代码已核实，但收益需重估）

> **2026-11-30 实测修正**：本节原先认为「depth-mix 那条路径已融合，不产生独立 CONT」，据此把 4-D transpose 的
> 优先级下调。**这只对尾图成立。** 主 prefill 图里 CONT 是第二大项：**1,033 次 = 142.5 ms，占该图 785 ms 的
> 18.2 %**，紧跟在 181.4 ms 的 `FLASH_ATTN_EXT f16 kv 2560`（480 次）之后。具体张量是相对偏置的 `kq_b-0`
> （`f32[2560,128,24]`，31.5 MB），每次 137.9 µs = **456 GB/s**，而纯 memcpy 同样字节只需 79 µs（57 %）。
> 一个图里累计搬运 **65 GB**。它的来源是 `inkling2.cpp:951/964` 的
> `ggml_cont(ggml_permute(ggml_get_rows(table, rel_pos), 2, 0, 1, 3))`，**每个 attention 调用重建一次**。
> 所以这一项应该从 P9 上调：不是「收益待估」，而是 prefill 侧已知最大的单点浪费。

#### 3.2.1 代码事实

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

常量（`cpy.cu:10-12`）：`CUDA_CPY_TILE_DIM_2D = 32`、`CUDA_CPY_BLOCK_NM = 8`、`CUDA_CPY_BLOCK_ROWS = 8`。

**所以 tiled 转置 kernel 本身就是为多矩阵设计的**，只是被 `ne[3]==1` 挡在 4-D 之外。

#### 3.2.2 但收益要重估

原笔记说（§1.8）：

> 一个 `ggml_cont(ggml_permute(...))` 搬 2,304×1,536 F32，14.2 MB 进 14.2 MB 出用 116.4 us = 243 GB/s，而 plain D2D copy 只要 35.4 us。45.6 ms / 332.3 ms 的一个图。

**需要核实这是哪一处。** `inkling2.cpp` 里 4-D permute+cont 的候选：

| 行 | 代码 | 形状 | 是否 4-D |
|---|---|---|---|
| 306 | `ggml_cont(ggml_transpose(states))` | 3-D | ❌ ne[3]=1，但 **nb00 > nb02** |
| 540 | `ggml_cont(ggml_permute(mixed,0,2,1,3))` | 4-D 输入 3-D 输出 | **已融合**（见 §3.1） |
| 917 | `ggml_cont(ggml_permute(table,1,0,2,3))` | 4-D | ✅ |
| 951/964 | `ggml_cont(ggml_permute(kq_b,2,0,1,3))` | 4-D | ✅ |

**实测答案（2026-11-30）**：主 prefill 图里那 1,033 次 CONT 是 **line 951/964 的 `kq_b`**，不是 line 306。用
`GGML_CUDA_INK2_TRACE=3 GGML_CUDA_INK2_TRACE_NODES=23139,23139 GGML_CUDA_INK2_SEQ=0,120` 打印出来的节点名是
`kq_b-0 <- (permuted):f32[2560,128,24]`，每层每次 attention 调用一次。line 306 那条也在跑，但不是大头。

**line 306 仍然值得看**：`states` 是 3-D `(n_embd, n_blocks+1, n_rows)`，`transpose` 后 `nb00` 变成大值、`nb01 = sizeof(F32)`。

按 `can_be_transposed` 逐条检查：

- `nb01 == sizeof(elem)` ✓（transpose 后第 0 维是原来的第 1 维）
- `ne[3] == 1` ✓（3-D）
- `nb02 == ne00*ne01*sizeof(elem)` ✓
- `ggml_is_contiguous(src1)` ✓

**理论上应该是 TRUE。** 如果它真的走了标量路径，说明有别的条件挡住了。

#### 3.2.3 核实方法

```bash
# 在 ggml_cpy_scalar_cuda 入口打印 can_be_transposed 和 nb00/nb02
# 确认 line 306 那条实际走了哪个分支
```

如果确认走了标量路径，**第一件事是找出为什么** —— 可能是 `ggml_is_contiguous(src1)` 为 false，或者 `nb02` 的计算在 3-D 下不成立。

**注意**：`nb00 > nb02` 时走 `ne01n = ne01; ne02n = ne01*ne02` 折叠。这时 kernel 的 `ne00n` 是原 `ne00`（= n_blocks+1），`ne01n` 是 `ne01*ne02`（= n_embd × n_rows）。**这是一个 (n_blocks+1) × (n_embd×n_rows) 的转置**，tile 是 32×32，能铺满。

### 3.3 P5：`wo_ud` 量化（需先核实）

来源：`Avyukth/inkling2-mini-3090-turbo`

> **Unquantized attention output writer (`wo_ud`)：** `inkling2_attention.py` leaves `self.wo_ud` (`[2304, 3072] × 48` logical loop visits = **`680 MB` read per decode step**) in BF16 cuBLAS (`22.9 µs`, `1.10 ms/step`) and holds `170 MiB` of extra static VRAM.

**但你的 tracer 里 `MUL_MAT bf16` 只有 238 us / 2.2%**（§1.3），数字对不上。

**如果 `wo_ud` 占 680 MB，量化它能把 1.70 GiB 降到 ~1.36 GiB。** 虽然 §1.4 说带宽不是瓶颈（153 vs 909 GB/s 峰值），但 **MoE gather 是随机读**，`wo_ud` 是连续读 —— 两者叠加时的实际带宽利用率可能不同。

**先核实**：tracer 里确认 `MUL_MAT bf16` 的实际字节数，再决定。3090 的数字是 TP1 单卡，你是单卡，但形状可能不同。

**3090-turbo 的另两个优化（你的对应）**：

| 优化 | 内容 | 你的对应 |
|---|---|---|
| `w8_gemm.py` split-K 消除 | `ceil(N/64) < 164` 时 stock 强制 `SPLIT_K=2..4`，每个 `qkvr` 投影（48×/步）多一次 `_reduce`（`536 GB/s`，`24.4 µs`） | 你的 `q8_0` 23.5% 里有类似问题 |
| `MAXSEQS=4 → 8` | 并发上限（`c=8` 突发排队，`1,232 ms` 平均 / `1,983 ms` 尾部 TTFT） | 你单请求，不适用 |

### 3.4 P7：shortlist head

来源：`Chromadera/nib`（同卡 186.8 tok/s）

3 层 DSpark drafter 带 **32,834 token shortlist head**（~687 MiB VRAM）。

实现（`src/dspark_mtp.cpp:391-461`）：

1. 加载 `draft_shortlist.bin`（**65536 个 uint32 排名**）
2. 从 `lm_head` 里 gather 出 top-K 行，做成一个小的 `short_head_`（int8 量化）
3. draft 时只在这个 shortlist 上算 logits，不跑完整的 vocab 投影

```cpp
short_K_ = (int)list.size();
const int rows = short_K_ + MAX_CTX_ROWS;
short_head_.rows = rows;
launch_dspark_gather_q8(w.lm_head, short_ids_, short_K_, short_head_.qs, short_head_.d, 0, short_map_, stream_);
```

**为什么这能提接受率**：draft 的 logits 只在「最可能被生成的 32k token」上算，避免了全 vocab（201K）的噪声。nib 还有 `debug_shortlist_check()` 验证 shortlist 行确实是 lm_head 的对应行（`src/dspark_mtp.cpp:820-856`，打印 `max |d|`）。

**移植到 llama.cpp 的路径**：

- llama.cpp 的 drafter 已经走 `llama_model`，可以加一个 `draft_shortlist` 张量
- 关键在 `llama-speculative` 的采样阶段：把 draft logits 限制到 shortlist
- **这是纯数据 + 采样逻辑改动，不碰 kernel**

**`NOTES-local.md` §A2 的对应线索**：drafter 是 F32 1212 MiB，要换 Q8_0（3 层 × 3 个 9216×2304 矩阵 = 764 MB，每 step 全读一遍）。nib 的 shortlist 是**更进一步** —— 不只是量化，是**减少 draft 的输出维度**。

**降级理由**：先试 §2.1 的无损采样，可能已经够了。

### 3.5 P11：GaaD（grammar 作 draft）—— 真正的空白点

来源：`lmvdz/inkling-loopcd-hillclimb` 提到的 arXiv:2611.28349

> **GaaD** | Grammar-as-a-Drafter: predicts forced JSON tokens for free

**你仓库已经有 grammar 支持**（`grammars/` 目录 9 个文件：`arithmetic.gbnf`、`c.gbnf`、`chess.gbnf`、`english.gbnf`、`japanese.gbnf`、`json.gbnf`、`json_arr.gbnf`、`list.gbnf`、`README.md`）。

但 `speculative.cpp` 里**完全没有 grammar 相关代码**（grep 结果为空）—— 说明 **grammar 和投机目前是解耦的，没有联动**。

**这是真正的空白点**：把 grammar 约束的 token 直接作为 draft，理论上零成本。但需要改 `speculative.cpp`，工作量中等。

### 3.6 P10：Quest 稀疏注意力（长上下文大头）

来源：`Chromadera/nib`

> **262k Centroid-Damped Quest Sparse Global Attention + SWA**: Sliding-window attention (`1536` cap) paired with native NoPE-basis centroid-damped Quest (`k_mean`, `k_rad`, α = 0.25, up to 254 pages; recommended `--sparse-pages 224`) on global attention layers and FWHT-rotated `Q8_0` / `Q4_1` KV cache. Prefill runs **exact dense FA** up to 64K tokens and an exact per-token FP16 WMMA scorer (`>= 224` pages) beyond 64K.

关键参数：

- **SWA cap = 1536**（滑窗）
- **Quest**：`k_mean` / `k_rad` / `α = 0.25`，最多 254 页，推荐 224 页
- **FWHT 旋转**的 KV cache
- prefill 在 64K 内用**精确 dense FA**，超过 64K 用**精确 per-token FP16 WMMA scorer**

**这与 `NOTES-local.md` 直接相关**：

> §"How far back dense attention still reads, and what it means for sparsity"（2026-11-29）
> §"The stock sparse flash attention cannot be reused for this model"（2026-11-29）

你测过「dense attention 能回溯多远」，结论是 stock sparse FA 不能复用。**Quest 是另一条路** —— 它不是稀疏 FA，是**页面级打分后只读高分页**。

**移植难度高**：需要在 ggml 里实现 page-level 的 KV 选择 + scorer kernel。但**收益明确**：nib 在 261k 上 3,389.5 tok/s，你 1,195（+184%）。

**nib 的长上下文验证**：256k noisy needle recall（`--sparse-pages 224`）在 251,659 noisy token 下 3/3 精确命中（3%、48%、91% 深度），152.4 tok/s MTP decode。

### 3.7 P4：`2304×384` 小 n Q8_0

#### 3.7.1 事实

`NOTES-local.md`（2026-11-30 第六次实验，§1.8 已引）：

> Dense Q8_0 已经不值得追。`2304x3072` 跑到 int8 峰值的 133%，`2304x1024` 83%，`3072x2304` 133%，**`2304x384` 只有 50%**。整组 23.8 ms / 332.3 ms。

#### 3.7.2 为什么值得单独看

n=384 在 2304 的 hidden 下，明显是 **GQA 的 KV 投影**（8 KV head × 48 维 = 384）或类似的窄投影。

M=1536 时 n 太小，tile 铺不满 —— 这是**唯一一个「已知未达 roofline 且成因明确」的 kernel**。

#### 3.7.3 思路

decode 侧已经有 `FUSED MUL_MAT x5 q8_0`（48 组，每组 5 个，§1.3），说明框架支持把多个投影合成一次调用。

**动作**：把 q/k/v 三个 2304×384 拼成 2304×1152 一次做。需要确认：

1. 这三个投影的输入是否同一个张量（是的话直接 concat 权重）
2. `match_gate`/`match_mix` 的匹配逻辑能否扩展到这种合并

**注意**：如果它们已经在 `FUSED MUL_MAT x5` 里了，那 50% 是因为融合后仍然 n 小，需要看融合后的实际 n。

### 3.8 P6：深上下文 6 ms/token 归因

#### 3.8.1 事实

`NOTES-local.md`：

> decode at 145k 读 **57.6 tok/s**（17.4 ms/token），64 上下文是 88（11.4 ms），**6 ms 未归因**。KV 读 2.3 GiB/token，800 GB/s 下 2.9 ms，带宽和 attention 都解释不了。

split-K 已排除（§1.10）：

> `GGML_CUDA_DISABLE_BANDED_MMA=1`（split 路径）对默认：decode at 145k **58.9** vs **57.6**（+2.3%，在噪声内）。

#### 3.8.2 三次归因尝试都失败

`NOTES-local.md` 记录了三种方法都失败：

1. `llama-bench -p 145000 -n 32` → prefill 和 decode 图合并（都是 ~12,546 节点，tracer 按节点数分组）
2. `GGML_CUDA_INK2_TRACE_AT` 从不触发（`resolved` 没到打印点）
3. 缩小 `GGML_CUDA_INK2_TRACE_NODES` 到 decode 范围 → 在这个深度错过

#### 3.8.3 建议

**先修 tracer，不要猜。** 笔记自己说了「在归因之前不要动深上下文 decode」，这个纪律是对的。

具体：在 server 的 decode 路径上加 `evt_close` 钩子（笔记说「server's decode at depth still does not reach `evt_close`」）。

### 3.9 P?: DFlash2 `block_size`

#### 3.9.1 外部数据（`ellis-x/Inkling2Mini-for-Inkling2Mini`，s030）

那个仓库用同一族 drafter，测了 block size 与接受率：

| block size | 平均接受 | 接受率 | 每轮 token |
|---|---|---|---|
| 2 | 0.852 | 0.853 | 1.852 |
| 4 | 1.760 | 0.439 | 2.760 |
| 8 | 2.469 | 0.201 | 3.469 |

**注意 bs=2 接受率 0.853，bs=8 只有 0.201，但每轮 token 数是 1.85 vs 3.47。**

#### 3.9.2 对本机的意义

本机 DFlash2 的 mean accept length 是 **4.85**，比那个引擎 bs=8 的 3.47 还高。说明：

- 要么本机的验证/提交实现更高效
- 要么文本不同（本机是代码/提示计数）

**问题**：DFlash2 的 `block_size=8` 是模型自带的（safetensors 里的配置），不是 llama.cpp 参数。**能不能改？**

如果能改到 4：

- 验证成本减半（4 行 vs 8 行）
- 接受率可能升到 0.44
- 每轮 2.76 token

按本机 136 tok/s 反推，**这可能是个甜点**。

#### 3.9.3 核实方法

```bash
# 看 dspark 模型元数据里的 block_size
# tools/convert_mtp_to_dspark.py 或 gguf 的 metadata
# 以及 ggml/src/ggml-cuda/ 里 verify 路径是否硬编码 8
```

### 3.10 P?: Markov 融合

来源：`TheInfamousJrod/inkling2-sm86-lossless-tuning`（4×3090 NVLink，327.9 tok/s）

核心是 **`VLLM_MARKOV_FUSED=1`（2.93×）**。

Markov 是 DSpark drafter 的一部分（Intel 那边叫 `INKLING2_NATIVE_MARKOV`，commit `1724665`：`Fuse DSpark Markov RNN, Top-K, Gumbel-Max in SYCL`）。

**你的对应**：你的 DSpark drafter 走 llama.cpp 的实现，**可能没有融合 Markov RNN**。如果 Markov 部分有 2.93× 的空间，值得看。

**移植难度**：需要读 llama.cpp 的 dspark 实现，确认 Markov 是否已融合。

**注意**：`speculative.cpp:1491` 有 `has_rnn_context = llama_model_meta_val_str(model_dft, "dflash.dspark.markov_rank", ...)` —— 说明 Markov 相关的东西是存在的，需要确认是否融合。

### 3.11 A 组经济性重算（原分析已过时）

#### 3.11.1 原分析的假设

`NOTES-local.md` §A4：

> 实测接受率 37.9%（真实不重复文本），1.758 token/step
>
> | 场景 | 每 step | 每 token | tps |
> |---|---|---|---|
> | 基线（不 draft） | 14.4 ms | 14.4 ms | 85.9 |
> | 现在（draft 3 行） | 30.6 ms | 17.4 ms | 57 |
> | A1+A2+A3 全修 | 23.6 ms | 13.4 ms | 74.5 |
>
> **结论：修完 A 组，通用写作仍是净亏（74.5 < 85.9）。价值只在重复性输出场景（改代码、引用、结构化数据）——那正是 draft 的正当用途，能从 57 拉到 ~127。**

A 组三项（`NOTES-local.md`）：

**A1. 验证批注意力逐行跑（最大单项，+0.75 ms/token）**

**A2. Drafter 是 F32（+2.07 ms/token）**

> 当前转出来的 `dspark-Inkling-2-Mini-F32.gguf` 是 1212 MiB。3 层 × 3 个 9216×2304 矩阵 = 764 MB，每 step 全读一遍。官方文档用的是 `Q8_0` 版本。
> 修法：给 `tools/convert_mtp_to_dspark.py` 加 Q8_0 输出（742 MB → 421 MB）。纯数据改动，无引擎风险。预估省 ~1 ms/step。

**A3. moe_gemv 在模型里是 2.21×/step，微基准只要 1.66×**

> 微基准 `tests/moe_batch.rs` 证明 3 行互不重复专家时 gu 是 1.66×、dn 是 1.63×，带宽从 48% 升到 86% 峰值。模型里却是 2.21×。
> 来源猜测（未验证）：`max_dup = k/xg = 3` 会选到 `MAX_NM=4` 特化管线；相关路由下 24 个 slot 里约 1/3 命中 `s_dup` 直接 return，但工作组网格照发；`load_tables()` + 2 次 barrier 每工作组都付一遍。
> 修法：先确认是哪一个。若确为 `MAX_NM` 特化，考虑在 host 侧把同一专家的 slot 折叠（现在是设备端折叠）。

#### 3.11.2 为什么过时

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

#### 3.11.3 动作

用当前配置（n=5，66.2%）重跑 A1/A3 的测量，重新填这张表。**这是决定后续所有优先级的前提。**

### 3.12 B 组：prefill 的 3 倍差距（背景）

`NOTES-local.md` §B（2026-11-26）：

**B0. prefill 是算力受限，不是带宽受限**

> 每 token 每 layer-run 的专家 FLOPs = 8 × [(2304×2304) + (2304×1152)] × 2 = 127.4 MFLOP；48 layer-run → 6.11 GFLOP/token。pp 2048 → 12.52 TFLOP，专家权重只需读 13.7 GB（一次遍历）。

**B0b. 「Vulkan 后端拖累」的假设已被证伪**

**B0c. prefill 随长度的衰减被此前的口径放大了**

**B1. Banded flash attention（主因）**

**B2. 专家 GEMM：根因是 tile 太小，不是反量化，也不是占用率**

**B3. 每 token launch 8100 → 1215**

**tile 曲线（Strata Vulkan，NVFP4 专家 GEMM，FP16 峰值 61 TFLOPS）**：

| 每 tile 位置 | 固定网格 128 tiles | busy 网格 256 tiles |
|---|---|---|
| 8 | 6.5 TFLOPS（11%） | 7.8（13%） |
| 16 | 14.9（24%） | 15.0（25%） |
| **32** | **26.5（43%）** | **24.8（41%）** |
| 48 | 17.5（29%）← 坑 | — |
| 64 | 22.1（36%） | — |
| 96 | 26.1（43%） | — |
| **128** | **29.3（48%）** | — |

**32 和 128 是甜点，48–64 是坑。** llama.cpp 的 96 token tile 正好落在 26.1 TFLOPS 上 —— **它已经坐在甜点上**，这是它三个 tile 开关全扫后默认最优的原因。

复跑：`cargo test --release --test prefill_tile_curve -- --ignored --nocapture`

---

## 4. 基础 kernel 的隐藏空间

这是最容易被忽略的一条。

### 4.0 先回答：移植 nib 的手写 kernel 值不值得？

**不值得整体移植。** 理由五条：

#### 4.0.0 nib 是「零框架」—— 完全从零写的，不是改 llama.cpp

**先澄清一个常见误解**：nib 和 llama.cpp 没有代码关系。

README 第 7 行：

> **native, zero-framework C++17 / AMD RDNA3 & RDNA4 HIP inference engine** ... **built from scratch**

| 项 | nib | llama.cpp |
|---|---|---|
| 框架依赖 | **零**（"zero-framework"） | ggml |
| 代码组织 | `engine.cpp`(184KB) + `server.cpp`(205KB) + 18 个 `.hip` | 通用框架 + 模型图 |
| 权重加载 | 自己 mmap + GPU 重排成 SoA | ggml tensor 系统 |
| KV cache | 自己实现（Quest page 分区） | ggml cache |
| 调度 | 自己实现（multi-slot） | llama-server |
| HTTP 服务 | 自己写（"Zero-dependency C++ HTTP/SSE server"） | httplib |
| Web UI | 内嵌 SPA | 无 |
| 上游关系 | **无**（个人项目） | ggml-org |

**命令行长得像，但底层完全无关**：

```bash
# nib
./build/nib serve -m ... --mtp ... --slots 4

# llama.cpp
llama-server -m ... -md ... -np 4
```

**这解释了它为什么快**：

- 288-452 个 kernel 是**为这一个模型手写的**，没有通用性开销
- 静态 HIP graph 把整个 decode 串起来
- 可以为 Inkling 2 的 48 次层访问做专门优化（ggml 要考虑所有模型）

**代价**：只支持 Inkling 2 Mini、只支持 RDNA3/RDNA4、**只在 Linux 上**（详见 §4.0.0b）。

#### 4.0.0b nib 的 OS 支持 + Windows 移植可行性评估

**官方 Prerequisites 明写**（README §Building）：

> - **Linux x86_64** with AMD ROCm (`hipcc`, `amdhip64`, `llvm-objcopy`, `clang-offload-bundler`, `llvm-readobj`)

**代码里没有任何 Windows 分支**（11 个宿主源文件，`_WIN32` 判断全部 0 处）。

##### 精确的 POSIX 依赖清单（逐文件扫描 `src/`）

| 文件 | 大小 | mmap | socket | 其他 POSIX |
|---|---|---|---|---|
| `server.cpp` | 205 KB | — | **5 处** | `arpa/inet.h`, `netinet/in.h`, `netinet/tcp.h`, `poll.h`, `signal.h`, `unistd.h` |
| `engine.cpp` | 184 KB | — | — | **无** |
| `main.cpp` | 95 KB | — | — | 仅 `sys/stat.h`（跨平台） |
| `gguf_loader.cpp` | 59 KB | **4 处** | — | `sys/mman.h`, `unistd.h` |
| `dspark_mtp.cpp` | 48 KB | 2 处 | — | `readlink("/proc/self/exe")` |
| `dflash2_mtp.cpp` | 42 KB | 2 处 | — | `sys/mman.h`, `unistd.h` |
| `vision_encoder.cpp` | 36 KB | 2 处 | — | `dlopen` |
| `engine.hpp` / `server.hpp` / `vision_encoder.hpp` / `bpe_tokenizer.hpp` | — | — | — | **无** |

**18 个 `.hip` kernel 文件（约 1.5 MB）不含任何 POSIX 依赖** —— 它们只调 HIP runtime API，Windows 版 HIP SDK 完全一样。

##### 具体需要改的 API（全部位置）

| POSIX API | 位置 | Windows 对应 | 难度 |
|---|---|---|---|
| `mmap` / `munmap` | `gguf_loader.cpp:632, 641, 1260, 1339`；`dspark_mtp.cpp:152, 160`；`dflash2_mtp.cpp:210, 218`；`vision_encoder.cpp:227, 234` | `CreateFileMapping` + `MapViewOfFile` | **低**（10 处，模式完全一样） |
| `readlink("/proc/self/exe")` | `dspark_mtp.cpp:402` | `GetModuleFileNameW` | **极低**（1 处） |
| socket 族 | `server.cpp`：`send:402`、`poll:417`、`recv:422/448/485/496/506`、`setsockopt:1584`、`close` 20+ 处 | `winsock2`（WSAStartup、`closesocket`、`SOCKET` 而非 int、`WSAPoll` 而非 poll） | **中**（约 30 处，但是标准套路） |
| `dlopen` | `vision_encoder.cpp:629` | `LoadLibraryA` | **低**（可能只在可选路径） |
| `usleep` / `sleep` | 未发现 | — | — |

##### 工作量评估

**核心结论：这个移植比我原先估计的小得多。**

| 项 | 判断 |
|---|---|
| 需要改的文件 | **4 个**（`server.cpp`、`gguf_loader.cpp`、`dspark_mtp.cpp`、`dflash2_mtp.cpp`、`vision_encoder.cpp` = 5 个） |
| 需要改的调用点 | **约 45 处**（socket 30 + mmap 10 + readlink 1 + dlopen 1 + 杂项） |
| kernel 层改动 | **0**（`.hip` 无 POSIX 依赖） |
| 核心引擎 `engine.cpp` | **0 改动**（184 KB，无 POSIX） |
| 估算工作量 | **2-4 天**（socket 层占一半） |

**为什么比我之前说的乐观**：

- `engine.cpp`（最大的核心引擎，184 KB）**完全可移植**
- 全部 18 个 `.hip` kernel **完全可移植**
- 只剩 I/O 层：文件映射 + socket + 一个 `readlink`

##### 但有三个真实风险

**① Windows 版 HIP SDK 是否支持所有 kernel 特性**

nib 用了 Wave32、`v_dot4_i32_i8`、`v_dot2_f32_f16`、WMMA、以及 `__builtin_amdgcn_wmma_*` 内建。这些是**编译器内建**，HIP SDK 的 clang 应该有，但**Windows 版是否完全一致需要实测**。

参照：本机 `NOTES-local.md` 显示 llama.cpp 的 HIP 路径在 Windows + HIP SDK 6.4 上跑得通（`far mode`、融合 kernel 都在用），说明 Windows HIP 支持这套内建。但 nib 还用了 `scripts/spill_audit.sh` 依赖的 `llvm-readobj` / `llvm-objcopy`。

**② `spill_audit.sh` 依赖的 LLVM 工具**

nib 用 `llvm-objdump --resource-usage`、`llvm-readobj` 检查寄存器占用。**Windows 版 HIP SDK 是否带这些工具、输出格式是否一致**，需要验证。（`NOTES-local.md` §1.9 提到「ROCm 6.4 没有 `llvm-objdump --resource-usage`」，所以 nib 可能用了别的路径。）

**③ 本机是 eGPU（OCuLink）**

这是**独立于移植**的风险。nib 在原生 Linux + 直连 PCIe x16 上测。你的 eGPU 走 OCuLink（PCIe 4.0 x4），**带宽只有 1/4**。

看 `NOTES-local.md` §J5：

> `--moe-cache-mib` 是灾难：−71% ~ −72%。**原因**：全驻留走 VRAM（500 GB/s），一旦专家在 CPU 就要过 PCIe（~20 GB/s），而我们是 **eGPU**，PCIe 更差。

**这意味着**：如果 nib 的移植版有任何 host↔device 往返（drafter 的 norm/rope、KV 传输），在 eGPU 上会被放大。

##### 结论：可行，但先做一个最小验证

**建议的验证顺序**（不要一上来就全改）：

```bash
# 阶段 1（半天）：验证 Windows HIP 能编译 nib 的 kernel
#   只编译 .hip 文件，不链接宿主代码
#   验收：spill_audit 或至少 0 error

# 阶段 2（1 天）：移植 gguf_loader.cpp（mmap → CreateFileMapping）
#   + 写一个最小 main：加载权重、打印 VRAM 占用
#   验收：能加载 NVFP4 GGUF，VRAM 数字与 Linux 报告一致

# 阶段 3（1-2 天）：移植 engine.cpp 的调用链
#   engine.cpp 本身不用改，但它的输入（权重、配置）要走通
#   验收：nib bench 能跑出 tok/s

# 阶段 4（1 天）：移植 server.cpp（socket 层）
#   验收：OpenAI API 能响应

# 阶段 5：eGPU 性能验证
#   验收：能否接近 186.8（预期打折，OCuLink 带宽是 x16 的 1/4）
```

**阶段 1 和 2 只要一天半，就能判断这条路值不值得走完。**

##### 与「改 llama.cpp」的对比

| | 移植 nib | 优化 llama.cpp |
|---|---|---|
| 工作量 | 2-4 天（到能跑）+ 未知（性能调优） | 持续数月 |
| 上限 | 186.8（Linux 实测） | 未知，可能 160-180 |
| 风险 | HIP 工具链、eGPU、无人维护 | 收益不确定 |
| 可维护性 | **差**（你要自己维护一个 fork） | 好（跟上游） |
| 能跑现有模型 | 只 Inkling 2 Mini | 全部 |

**如果目标就是「这张卡上跑 Inkling 2 Mini 最快」**，移植 nib 是**更短的路径**。

**如果还要跑别的模型、要跟上游、要长期维护**，llama.cpp 更合适。

##### 附：WSL2 路线（作为对照）

| | 原生 Linux | 原生 Windows（移植） | WSL2 |
|---|---|---|---|
| 上下文 | 262,848 | 262,848（理论） | **196,608**（WDDM 限制） |
| 显存 | 完整 | 完整 | WDDM 有额外开销 |
| eGPU | 支持 | **未知** | **未知** |
| 工作量 | 0 | 2-4 天 | 0（但要装 ROCm in WSL） |

本机是 **Windows + eGPU over OCuLink**，eGPU 在 WSL2 下的 ROCm 支持情况需要实测。


#### 4.0.1 规模对不上

nib 的 kernel 层是 18 个 `.hip` 文件，约 **1.5 MB** HIP 代码：

| 文件 | 大小 |
|---|---|
| `kernels_core.hip` | 159 KB |
| `kernels_sparse_global.hip` | 126 KB |
| `kernels_step7i_fused.hip` | 121 KB |
| `kernels_decode_fused.hip` | 106 KB |
| `kernels_fa_relbias.hip` | 98 KB |
| `kernels_fa_decode_v2/v3/v4.hip` | 237 KB |
| `kernels_step7h/7j.hip` | 156 KB |
| `kernels_moe_v3.hip` + `moe_iq` | 146 KB |
| `kernels_wmma_prefill.hip` | 62 KB |
| `kernels_verify_batch.hip` | 58 KB |
| `kernels_dspark/dflash2_mtp.hip` | 101 KB |
| `kernels_gemv_soa.hip` | 54 KB |
| `kernels_wmma_fp8_rdna4.hip` | 41 KB |

外加 `engine.cpp`（184 KB）和 `server.cpp`（205 KB）—— **它是零框架的**，内存管理、KV cache、调度、张量布局全自己写。

#### 4.0.2 收益来源不是单个 kernel（最关键）

nib 非投机 141 vs 你 89.4（+58%），差距来自**整个执行栈的结构**，不是某个 kernel 快 58%。

**⚠ 先修正一个容易搞错的对比**（我上一版文档写错了）：

| 数字 | 含义 | 出处 |
|---|---|---|
| **12,464** | llama.cpp 一个 decode 图的**节点数** | `NOTES-local.md` §"The decode profile" |
| **1,213** | llama.cpp 一个 decode 图的**launch 数** | `NOTES-local.md` §"Fusing the control chain" |
| **288–452** | nib 的 **kernel 数**（每个 kernel 一个 launch） | nib README |

**这两个数不能直接比。** `12,464` 节点被融合成 `1,213` 次 launch —— **融合比是 10.3:1**。

正确的对比是 **launch 数**：

| | launch 数 |
|---|---|
| nib | **288–452** |
| 你的 llama.cpp | **1,213** |

**差距是 2.7–4.2 倍，不是 27–43 倍。** 这个数量级完全不同 —— 意味着「继续融合」的空间还有，但远没有我之前写的那么绝望。

（nib 的 288-452 是 README 里 "nodes" 的措辞，但它作为手写引擎，一个 node 就是一个 kernel launch，所以可以直接比。）

**为什么还是差 2.7-4.2 倍**：llama.cpp 每个融合组仍是一次 dispatch，而 nib 把整个 decode 的多个阶段串进静态 HIP graph，host 侧几乎零开销。

**单独移植一个 MoE kernel 进 ggml，它照样要经过 ggml 的 graph 调度 —— launch 数一个都不会少。**


#### 4.0.3 kernel 假设了完全不同的数据结构

nib 的 16-byte aligned SoA 重排（§4.3）、它的张量布局、它的 KV 组织，都是为 nib 自己的 engine 设计的。kernel 签名里全是它自己的结构体。

拿过来要么重写（那就不是移植），要么把 nib 的内存布局搬进 ggml（那是重写 ggml）。

#### 4.0.4 平台不匹配

nib 是 Linux：`/proc/self/exe`、`readlink`、`mmap`、`sys/mman.h`。本机是 **Windows + eGPU**。这是额外一层障碍。

#### 4.0.5 维护成本

nib 是 54 星的个人项目，没有上游。你的 fork 要跟 llama.cpp 上游走。手写 kernel 会让你**永远无法 merge 上游**——而 §9.5.4 已经证明，上游合并的正是同一套 `GGML_CUDA_INK2_*` 融合。

#### 4.0.6 值得借鉴的三点（学思路，不搬代码）

| 借鉴点 | 说明 | 详见 |
|---|---|---|
| **SoA 重排** | 不是「连续布局」。SoA 把**同一位置的字段**（scale、weight）分开存，让一个 warp 读到的都是同类型数据。这可能是你测「连续布局无效」而 nib 有效的原因 | §4.3 |
| **寄存器占用** | 你的专家 kernel 已是 0 spill，但寄存器 150–165，nib 是 112–140。差 10–25 个意味着 occupancy 空间。只读它的 kernel 学怎么压，不用搬代码 | §4.4 |
| **WGP 感知的共驻留守卫** | 跨 48/42/35/32/30/16-WGP GPU 都安全。你现在单卡用不上，换卡时有用 | §4.5 |

#### 4.0.7 更划算的路径

| 顺序 | 做什么 | 成本 | 预期 |
|---|---|---|---|
| 1 | `--spec-draft-sampling probabilistic` | **10 分钟** | 未知，可能 136→155 |
| 2 | 五种 ngram + 温度实验 | 1 天 | 未知 |
| 3 | shortlist head（算法层，可移植） | 2–3 天 | 接受率 + draft 提速 |
| 4 | NVFP4 分层量化（纯数据） | 半天 | 质量 ×3 |
| 5 | SoA 重排实验 | 1–2 周 | 未知 |
| — | **移植 nib 的 kernel** | **数月** | **拿不到 58%** |

**第 1 步只要 10 分钟。** 在花几个月移植 kernel 之前，先花 10 分钟试那个参数。

如果 1–4 步把 136 提到 170+，那 kernel 工作的紧迫性就基本消失了。

#### 4.0.8 两个目标别混

nib 证明了**这张卡能跑 186.8**，但那是**另一个引擎**。

- 如果你要的是「nib 那么快」→ 换引擎（或等 nib 支持 Windows）
- 如果你要的是「我的 llama.cpp fork 更快」→ 走 §10 那 12 步，**不是搬 kernel**

### 4.1 nib 同卡对比

`Chromadera/nib`（54★，原生 C++17/HIP，无框架依赖，支持 RDNA3 `gfx1100`-`gfx1103` 和 RDNA4 `gfx1200`/`gfx1201`）。

**RX 7900 XTX，与你的卡完全相同**：

| 项 | nib | 你的仓库 | 差距 |
|---|---|---|---|
| 单流加权 decode | **186.8** | 136.39 | **+37%** |
| 单流 code | **191.2** | — | — |
| 单流 json | **223.8** | — | — |
| 单流 file_edit | **213.1** | — | — |
| 单流 math | **206.0** | — | — |
| 单流 summarization | **188.0** | — | — |
| 单流 reasoning | **175.3** | — | — |
| 单流 chat | **158.5** | — | — |
| 单流 prose | **137.9** | — | — |
| TTFT p50 / update p99 | 69.0 / 23.2 ms | — | — |
| 8 流合计 | 268.0 | — | — |
| 4 流合计 | 223.9（58.4/流） | — | — |
| prefill @2k | 3,974.6 | 3266 | +22% |
| prefill @8k | 4,234.8 | — | — |
| prefill @16k | 4,127.6 | — | — |
| prefill @32k | 3,968.4 | — | — |
| prefill @64k | 3,645.3 | ~2550 | +43% |
| prefill @128k | 3,500.8 | — | — |
| prefill @261k | **3,389.5** | 1195 | **+184%** |
| 非 MTP `tg128` | ~141 → 134 | 89.4 | +58% |

**注意最后一行**：nib 的**无投机** decode 是 ~141 tok/s，你是 89.4。这说明它的**基础 kernel 就比你快 58%**，不只是投机的功劳。

**nib 的配置**：`--slots 8 -c 262848 --kv-type q8_0 --sparse-pages 224`，lossless DSpark MTP + Vision 加载，23.08 GiB 总 VRAM。

### 4.2 根因：launch 数（不是节点数）

**先澄清两个数字的区别**（§4.0.2 详述）：

| 数字 | 是什么 |
|---|---|
| **12,464** | llama.cpp 一个 decode 图的**节点数** |
| **1,213** | 同一张图融合后的**launch 数**（融合比 10.3:1） |

**正确的对比**：

| | launch 数 |
|---|---|
| nib（单 token decode） | **288–452** |
| nib（batched MTP verify，m=2..8） | 698–1208 |
| 你的仓库（llama.cpp） | **1,213** |

**差距 2.7–4.2 倍。**

原因：nib 把整个 decode 的多个阶段串进**静态 HIP graph**，host 侧几乎零开销；llama.cpp 每个融合组仍是一次 dispatch。

**你的 1,213 次 launch 已经融合了很多**（§1.5 的逐位定价证明每个融合都值 4-20%，关掉任一位损失 4-24%），但和 nib 比仍有 2.7-4.2 倍差距。

**这部分解释了你为什么 89.4 vs nib 141** —— 但不是全部，§4.3/§4.4 的 SoA 和寄存器也贡献。

### 4.3 SoA 重排

nib：

> **16-Byte-Aligned GPU SoA Repacking (Dynamic NVFP4, Q8_0, and ISTA-DASLab GSQ-RCO)**: Loads `NVFP4-Mixed` (`L0..19` NVFP4), `NVFP4-23` (`L0..22` NVFP4), `NVFP4-All` (`L0..23` NVFP4), or ISTA-DASLab GSQ-RCO GGUFs (`IQ3_S`, `IQ3_XXS`, `Q2_K_XL`, `IQ2_S` — supporting `IQ2_S`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) directly via `mmap` and repacks weights on GPU into coalesced layouts.

**这与 `NOTES-local.md` 对应**：§"C 组结论" 里提到「专家布局」，你测过「专家连续布局」无效。

**但 nib 做的是 SoA（Structure of Arrays）**，不是简单的连续布局。区别在于：

- 连续布局：把同层专家放一起
- **SoA 重排**：把同一位置的字段（scale、weight）分开存，让一个 warp 读到的都是同类型数据

**这可能是你测「连续布局无效」但 nib 有效的原因。**

### 4.4 零 spill 与寄存器

nib：

> **0 register spills / 0 hollow stubs** verified via `scripts/spill_audit.sh`
> Multi-arch fatbin builds (`gfx1100;gfx1101;gfx1200;gfx1201`) pass `./scripts/spill_audit.sh` with **0 spills / 0 private bytes / 0 stubs across all 24 kernel objects** on both **ROCm 7.2.4 / AMD clang 22** and **HIP 7.16 / AMD clang 24**.

你的 `NOTES-local.md` §1.9：

> **Spill is zero everywhere** ... **Registers are 150 to 165** where the reference implementation of the same idea runs 112 to 140

**nib 做到了 0 spill，而你已经是 0 spill 但寄存器 150-165（比参考多 10-25 个）。** 这说明 nib 的 kernel 更紧凑，有恢复余量。

### 4.5 nib 的其他技术点

**WGP 感知的共驻留守卫**：

> **Custom RDNA3 & RDNA4 HIP Kernels** (`gfx1100`–`gfx1103`, `gfx1200`, `gfx1201`): Hand-written Wave32 kernels (`v_dot4_i32_i8`, `v_dot2_f32_f16`, native RDNA3 256-bit and RDNA4 128-bit FP16 WMMA prefill with `--ubatch 1024`, pipelined `TM=32/64/128` FP16 IQ MoE + bit-exact packed FP16 IQ dequant, 8-warp `<128,128,4,2>` dense Q8 WMMA, plus **RDNA4 native FP8 WMMA prefill** via `--fp8-prefill --ubatch 1024` on `gfx1200`/`gfx1201`, fused RMSNorm+QKV, fused MoE gate/up/down, zero-extra-scratch split-K FlashAttention with relative bias and sinks, and arch-native L0/L1 cache coherence) with **WGP-aware co-residency guards** (safe across 48/42/35/32/30/16-WGP GPUs)

**RDNA3 `--ubatch 1024` prefill 提升（bit-exact ub=512 对等，261,120 深度 100% top-1 匹配）**：

| 量化 | d=0 | 131K | 261K |
|---|---|---|---|
| `NVFP4-Mixed` | 4,702 → 5,246（+11.6%） | 3,506 → 3,796（+8.3%） | 3,350 → 3,452（+3.0%） |
| `NVFP4-23` | 4,836 → 5,499（+13.7%，峰值 5,537） | 3,617 → 3,983（+10.1%） | 3,354 → 3,603（+7.4%） |
| `GSQ-RCO IQ3_S` | 3,578 → 5,206（**+45.5%**） | 2,858 → 3,812（**+33.4%**） | 2,672 → 3,492（**+30.7%**） |
| `GSQ-RCO IQ2_S` | 3,677 → 5,372（**+46.1%**） | 2,885 → 3,868（**+34.1%**） | 2,688 → 3,521（**+31.0%**） |

**Multi-Slot 连续批处理**：

> **Multi-Slot Continuous Batching (`--slots 1..8`)**: Zero-copy Global KV + Quest page partitioning (`65,536` tokens/slot at 4 slots, `32,768` tokens/slot at 8 slots, full `262,848` context on slot 0 when solo), per-slot SWA rings + short-conv histories + prefix KV caches, chunked prefill interleaving, and automatic switch between solo MTP and batched multi-slot HIP Graphs. Prefix caches cover **multimodal** prompts too: image segments are keyed by a 128-bit content hash.

**Full-Graph Static HIP Graphs**：

> Single-token decode (**288–452 nodes**), batched MTP verification (`m=2..8`, **698–1208 nodes**), DSpark & DFlash 2 draft/commit steps, and per-slot-combination multi-stream decode (`B=2..8`) execute with near-zero CPU launch overhead.

**Vision 单 arena 别名工作区**：

> **Native Vision Encoder (Aliased Single-Arena Workspace)**: 23-layer ViT (`mmproj-Inkling-2-Mini-Q8_0.gguf`) ... Non-overlapping ViT activation buffers are packed into a single 256-byte-aligned transient workspace (`~132 MiB` at `1080p`, `~416 MiB` max at `4K`/`2560×2560` — `-56%` peak scratch, bit-identical) that is freed immediately after each encode.

**tight-VRAM 感知**：

> **16–20 GB Tight-VRAM Awareness (`--cpu-embd` & `< 22 GiB` Auto-Defaults)**: ... `--cpu-embd` places `token_embd.weight` (`469.3 MiB`) in GPU-mapped pinned host RAM (`lm_head` stays in VRAM) at `< 0.8%` plain decode cost

### 4.6 其他同卡/近似参照

**`BenoitRanque/inkling2-loom-rx7900xtx`**（同卡，AMD Loom）：

| context | short | 2k | 37k | 60k |
|---|---|---|---|---|
| adaptive drafting (default) | 158 | **217** | 151 | 131 |
| drafting off | 148 | 140 | 119 | 107 |

prefill：1-18k prompt 4.7-5.3k tok/s。greedy，单流，`hrx-loom 0.2.0`，Fedora，卡不接显示器。

**2k 处 217 tok/s**，比你高 59%。但：

- 需要 Linux x86-64（glibc >= 2.39，in-kernel `amdgpu`）、Python >= 3.12、~19 GB 磁盘，**不需要 ROCm SDK**
- 只有 64k 上下文（vision 被砍掉）
- `hrx-loom 0.2.0` 是 Python 包

**关键数据**：它的 `drafting off` 是 148 tok/s（short），说明 **Loom 的基础 decode 比你快 65%**（148 vs 89.4）。这再次说明你的**非投机路径**有空间。

**`SaloQT/rdna4-amd-infer`**（RDNA4 16GB，不适用但数据点有意思）：

RX 9070 XT（`gfx1201`），221.3 tok/s decode，5,396 tok/s prefill（24.1K prompt）。315 个 `gfx1201` 专用 kernel（218 Inkling + 81 Saluki + 16 vision），基于 `hanw/amd.c`。

> 4.5-6.7x faster than stock llama.cpp on Inkling-2-Mini `IQ3_XXS`: 102 vs 23 tok/s plain decode, 221 vs 33 tok/s with DSpark, 5,396 vs 983 tok/s cold prefill

**stock llama.cpp 只有 23 tok/s？** 这是 RDNA4 上未经优化的 baseline。你的 89.4 说明 Makdok 分支已经做了很多。

长上下文：256K 填充 + DSpark，261K 时 107.5 tok/s。Image input 零额外 VRAM（RDNA4 WMMA vision 29-76 ms）。

### 4.7 能不能超越 nib？—— 按指标拆开回答

**先纠正一个前提**：§4.0.2 说过，我上一版把节点数当 launch 数，得出了错误的「27-43 倍」。「差距巨大」这个印象要修正为 **2.7-4.2 倍 launch 数差距**。

#### 4.7.1 逐指标判断

| 指标 | nib | 你现在 | 能超越吗 | 理由 |
|---|---|---|---|---|
| **单流 decode（加权）** | 186.8 | 136.39 | **可能，但要多项叠加** | 见下面算术 |
| **单流 code** | 191.2 | ~136（同配置） | 可能 | 同上 |
| **单流 prose** | 137.9 | 88.9（DSpark 2k） | **较可能** | nib 的 prose 也不高，你已有 111.6（DFlash2） |
| **非投机 decode** | ~141 | 89.4 | **很难** | 差 58%，要靠 kernel 层追上 |
| **prefill @2k** | 3,974.6 | 3,266 | **可能** | 差 22%，`-ub` 调优 + 融合 |
| **prefill @261k** | 3,389.5 | 1,195 | **很难** | 差 184%，需要 Quest 级稀疏注意力 |
| **8 流合计** | 268.0 | 未测 | 未知 | 你单请求优化，没测并发 |
| **262k 上下文** | 支持 | 支持 | 平手 | 都能跑 |

#### 4.7.2 单流 decode 的算术

**你现在**：136.39（DSpark n=5，接受率 66.2%，step 约 21.9 ms）

**如果只加确定性收益**：

| 项 | 预期 | 依据 | 累计 |
|---|---|---|---|
| 基线 | — | — | 136.39 |
| `--spec-draft-sampling probabilistic` | ? | 三实现指向 | ? |
| hot31k 降维 drafter | +6.3% | 他人实测 | ~145 |
| ngram-mod（若接受率 >20%） | ? | 打平线 20% | ? |

**乐观估计**：145-165。**距离 186.8 还差 15-25%。**

**要跨过这个差距，必须动 kernel**：

| 差距来源 | 可追的部分 | 难度 |
|---|---|---|
| launch 数 1,213 vs 288-452 | 继续融合（§1.5 已证明每位值 4-24%） | 中 |
| SoA 重排（§4.3） | 未测 | 中 |
| 寄存器 150-165 → 112-140（§4.4） | 可追 10-25 个 | 中 |
| 静态 HIP graph 全串 | llama.cpp 已有 `GGML_CUDA_INK2_*` graph | 已做部分 |

#### 4.7.3 三个现实约束

**① nib 也在跑同样的 DSpark**

nib 的 186.8 **已经包含** lossless DSpark MTP。所以「你加无损采样」不是追平它的手段 —— 它已经有。

**② nib 的 141 非投机是硬指标**

这个数字不依赖投机，纯粹是 kernel + 调度。你 89.4 要追到 141，需要 **+58% 的基础性能**。这是最难的部分。

**③ 上游合并是双向的**

`ggml-org/llama.cpp` 已合并 `0e4e925e8`（Inkling 2 fusions），正是你这套 `GGML_CUDA_INK2_*`。**继续融合的收益会被上游共享，nib 也能受益**（如果它跟进）。

#### 4.7.4 分场景结论

| 如果你的目标是… | 答案 |
|---|---|
| **在代码场景超过 191.2** | **难**。需要 +40%，且 nib 的 DSpark 已经很成熟 |
| **在散文场景超过 137.9** | **有可能**。DFlash2 已到 111.6，加 hot31k/ngram 可能过线 |
| **在非投机场景超过 141** | **很难**。差 58%，纯 kernel 战 |
| **在长上下文 prefill 超过 3389** | **极难**。差 184%，需要 Quest 稀疏注意力 |
| **综合加权超过 186.8** | **可能，但需要 3-6 个月 kernel 工作 + 多个 P0/P1 都成功** |

#### 4.7.5 更现实的问题

**值得问的不是「能不能超越 nib」，而是「值不值」。**

- nib 是 **Linux** 的，你是 **Windows + eGPU**
- nib 是**单一引擎**，你是**要跟 llama.cpp 上游**
- nib 的 186.8 是**它自己的最优配置**，你的 136.39 也是

**如果目标只是「跑得更快」**：换 nib（或等它支持 Windows）比改 kernel 快得多。

**如果目标是「我的 fork 更强」**：按 §10 那 12 步走，先拿确定收益，再决定要不要投入 kernel 工作。

**一个校准**：你现在的 136.39 已经**超过** Makdok 作者自己的 110-111（+23%），也**接近** Intel B70 的 165.9（那是 32GB / 180W 的卡）。这已经是不错的位置。

---

## 5. 接受率：跨方案的核心变量

### 5.1 本机的两个 drafter（DSpark 是默认，DFlash2 是可选）

> **先说清状态**：当前最优配置用 **DSpark**（`--spec-type draft-dspark`）。
> DFlash2 已实现（四项改动都在），但**没有设为默认**，需要显式切换。
> 下面的对比是「同一条件下两者的成绩」，不代表你现在的配置。

`NOTES-local.md`（2026-11-29）的 headline 表：

| setup | tok/s | acceptance | mean accept length |
|---|---:|---:|---:|
| no drafter | 88-93 | - | - |
| DSpark drafter | 134-136 | 66.8 % | 2.61 |
| **DFlash2 drafter** | **155-168** | **78.9 %** | **4.85** |

DFlash2 在这张卡上比 DSpark 好约 +20%。**但注意：这两个数字都是计数 prompt（1200 token，thinking off）**，短答案和代码更低。

**日常场景要看下面那张三档表**：散文总结 prompt 下 DFlash2 是 111.6（2k）/ 94.7（30k），不是 155–168。

**DFlash2 vs DSpark，三个上下文档位**（条件完全一致：同模型、同卡、`--spec-draft-n-max 5`、散文总结 prompt、`cache_prompt: false`、`max_tokens 400`、无 vision encoder、单槽。**这是唯一能公平对比两者的footing**；本文件更早的数字取自不同深度和 draft 数，不能和这些混用）：

**Context 65536（F16 KV，`--spec-draft-n-ubatch 512`）**

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 88.9 | **111.6** | **+25.5 %** |
| ~30k | 88.5 | **94.7** | **+7.0 %** |

**Context 131072（`-ctk q8_0 -ctv q8_0`，`--spec-draft-n-ubatch 256`）**

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 87.3 | **109.4** | **+25.3 %** |
| ~30k | **91.4** | 88.3 | -3.4 % |
| ~100k | 59.0 | **77.5** | **+31.4 %** |

**Context 262144（`-ctk q8_0 -ctv q4_0`，`--spec-draft-n-ubatch 256`，`INKLING2_DRAFT_KV_WINDOW=32768 INKLING2_FAR_Q8_HEADS=2`）**

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 91.6 | **95.4** | +4.1 % |
| ~30k | 81.2 | **91.1** | **+12.2 %** |
| ~170k | 47.1 | **60.8** | **+29.1 %** |

DFlash2 赢 9 个格中的 8 个。唯一的输（131072 在 ~30k，-3.4%）在单次运行波动内。

**反直觉的部分：增益在深处最大，不是浅处。** 我预期 DFlash2 的 `block_size=8`（每验证步 7 个 draft）在深处会受损，因为每次验证步要重读长 KV。它做的相反 —— DSpark 退化更快。

不要重复我早先的错误：拿 DSpark 在 231k 深度 `n-max 3`（75.87 tok/s）对比 DFlash2 在 171k `n-max 5`（68.1）然后得出 DFlash2 更慢；深度和 draft 数都不同。

prefill 不受 drafter 影响：同深度内 1% 以内（30k：DSpark 2550，DFlash2 2549 tok/s）。

**DFlash2 support：四个改动，每个都必需**（`NOTES-local.md` §"DFlash2 support: four changes, each one required"）—— 详见原文。

### 5.2 跨方案的接受率对比

| | 接受率 / mean accept |
|---|---|
| 本机 DSpark | 66.2% / 2.61 |
| 本机 DFlash2 | 78.9% / **4.85** |
| Intel Adaptive-7 | ~2.2（反推） |
| 3090 配方（代码） | ~4.4–4.5 |
| 3090 配方（技术散文） | ~2.4 |
| 3090 配方（故事） | ~1.75 |

**3090 用官方 checkpoint 原样的 NVFP4（不改盘上字节），接受率最高。** 你用 GGUF Q4_K_XL（专家实际 NVFP4），DFlash2 的 4.85 已经很接近。

### 5.3 为什么 Intel 和 3090 的单步成本接近但吞吐差 2 倍

Intel 的 13.5 ms 和 3090 双卡的 13.7–14.2 ms **几乎相等**，但 3090 吞吐是 Intel 的近 2 倍（313 vs 166）。差别不在 kernel 效率，在**草稿命中率**。

同一个 DSpark 模型，接受率差一倍，原因有三条（README 都没直说）：

1. **采样温度**：3090 是 temp 0 + reasoning "low"；Intel 是 T=0.6。低温天然命中率高。
2. **量化一致性**：3090 用官方 checkpoint 原样的 NVFP4（不改盘上字节）；Intel 用 EXL3 社区量化。草稿模型和主模型的数值越一致，接受率越高。
3. **Intel 的自适应在拖后腿**：它自己的 A/B 就写了 —— 固定宽度反而从 124.3 → 125.3 tok/s。阈值 0.75 主动收缩草稿，是拿吞吐换别的。

**这条推论最重要：想提高 tok/s，先看接受率，不要先看 kernel。**

### 5.4 200 tok/s 是怎么来的（以 Intel 为例）

**关键认知**：batch=1 的 decode 是显存带宽瓶颈，不是算力瓶颈。每生成一个 token 都要把激活的专家权重从显存完整读一遍。所以只有两条路 —— 每 token 少读字节，或者一次读权重产出多个 token。

200 tok/s 走第二条。

用 Intel 自己的数字反推：

- 普通 decode @2K：70.8 tok/s → 单步 **14.1 ms**
- Adaptive DSpark-7 @4K：165.9 tok/s → 每 token **6.0 ms**

若验证 k 个候选完全免费，8 个候选应接近 8 倍；实测只有 **2.34 倍**。所以真实机制是两个因素叠加：

1. 验证 k 个候选的成本 ≈ `1 + α(k-1)`，α 小但不为零（EXL3 反量化要处理 k 行，attention 要处理 k 个 query）
2. 平均接受长度只有约 2.2，因为阈值 0.75 会主动收缩

**倍率随上下文变高**（这点反直觉）：

| 上下文 | DSpark | 普通 | 倍率 |
|---|---|---|---|
| 4K | 165.9 | 70.8（@2K） | 2.34x |
| 64K | 134.4 | 60.3 | 2.23x |
| 256K | 115.7 | 43.6 | **2.65x** |

长上下文下普通 decode 的 attention 开销被摊薄了，投机解码反而更划算。

**完整配方，按贡献拆**：

| 来源 | 性质 | 能否移植到其他硬件 |
|---|---|---|
| Adaptive DSpark-7 + 无损采样（probabilistic + block） | 算法 | ✅ 主要收益 |
| n-gram 投机（代码复制场景） | 算法 | ✅ 完全可移植 |
| EXL3 4-bit + MCG 反量化 | 量化格式 | ❌ Intel 生态专属 |
| XMX DPAS / ESIMD / SLM 共享 | kernel | ❌ 架构相关 |
| 230W 功耗墙 | 硬件 | ❌ |
| 6144 chunked prefill | 调参 | ✅ |
| reasoning budget kernel | agent 优化 | ✅ 思路可借鉴 |

**关于 199.9 这个数字**：README 自己写明是 **230W** + **expanding a synthetic zero matrix**（接受率接近 100%）的最好情况。真实编码负载 180W 下是 165.9（4K）到 115.7（256K）。"更新 64 条 API 路由"这类真实 agent 负载是 166.7 tok/s。

### 5.5 接受率受什么影响

1. **采样温度**（你现在 `--temp 1.0`，如果任务允许低温，接受率会升）
2. **量化一致性**（drafter 与 target 的数值一致性）
3. **draft 宽度与文本可预测性**

**第 1 条值得测**：`--temp 1.0` 是模型推荐值，但如果你的实际用途允许 `temp 0.6` 或更低，接受率会显著上升。这不是「投机调参」，是「场景选择」。

**注意**：如果试了 §2.1 的无损采样，温度的影响可能变小（无损采样在任意温度下都成立）。

### 5.6 一条重要的负面参照

`ellis-x/Inkling2Mini-for-Inkling2Mini`（AI 自写引擎）花两个 session（s029 + s030）证明 **batch=1 的 DSpark 投机不划算**：

**L 行验证成本**（编译图，真实权重）：

| L | s029 | s030 优化后 |
|---|---|---|
| 1 | 15.8 ms | 15.1 ms |
| 2 | 29.7 ms | 23.3 ms |
| 4 | 36.3 ms | 32.2 ms |
| 8 | 49.4 ms | 43.5 ms |

**每行边际成本约 5.6 ms**，来自「47 次访问 × 每行一次融合 attention 调用」—— L=4 时约 188 次融合调用。

**接受率实测**（64 token 探针）：

| block size | 平均接受 | 接受率 |
|---|---|---|
| 2 | 0.852 | 0.853 |
| 4 | 1.760 | 0.439 |
| 8 | 2.469 | 0.201 |

**算术**：

- bs=4：2.760 token/轮 ÷ (32+12+5) ms = **56 tok/s** —— 与扁平引擎 57.5 打平
- bs=8：3.469 ÷ 55.5 ms = 62 tok/s（零 commit），加 10–20 ms commit → **50 tok/s，低于打平线**

**结论原文**：「Recorded: speculation with this drafter does not pay on this engine.」gap 是**结构性**的（L 行验证 vs 1 行 + 草稿的成本比），不是接线 bug。

**为什么和你相反**：那是 **CPU-dispatch-bound 的 Apple M5**（17.4 ms/步的 CPU enqueue 是瓶颈），你是 **GPU-launch-bound**。

**这正说明：投机收益取决于「验证多行 vs 生成一行」的成本比，硬件相关。**

**精度：L=4 只有 85.4% 位相同**

`dev/exact_lrows.py` 测了 125 个块 × 4 行 = 500 个位置：

- argmax 一致率 **427/500 = 85.4%**（块 0–24 是 99.0%，块 75–124 降到 71–84%）
- logit 最大绝对差 17.45（块 0 只有 0.7，块 120 约 16）

原因不是 attention（每行结构与 L=1 相同），而是**其余所有 M=4 的 matmul**（q/k/v/o/gate/sink/rel 投影、heads-prepare、MoE gate_up/down、lm_head、conv 状态更新）都带 bf16 低位差异，经过 48 次层访问累积。

> 没有便宜的办法让 L=4 位相同于 L=1 链；唯一位相同的设计就是 4 次顺序 L=1 步（即默认循环）。

---

## 6. 量化质量

### 6.1 nib 的三档 NVFP4（同卡实测）

WikiText-2，`40 × 512`，10,200 scored tokens，对比 `ggml-org` `Q8_0` 参考 logits：

| 档位 | NVFP4 / Q8_0 MoE | 磁盘大小 | Mean KLD | Top-1 一致 | PPL |
|---|---|---|---|---|---|
| **NVFP4-Mixed** | `L0–19` / `L20–23` | 17.63 GB（16.42 GiB） | **0.0033**（3-way: 0.00347） | **97.46%** | 6.7696（nib: 6.7727） |
| **NVFP4-23** | `L0–22` / `L23` | 16.10 GB（14.99 GiB） | **0.00483** | **97.10%** | 6.7758 |
| **NVFP4-All** | `L0–23` / 无 | 15.59 GB（14.52 GiB） | **0.00529** | **96.98%** | 6.7791 |
| `ggml-org` `IQ4_NL` | standard 4-bit | 17.63 GB（16.42 GiB） | 0.0095 | 95.5% | — |
| **`unsloth` `UD-Q4_K_XL`（你在用）** | dynamic 4-bit | 17.63 GB（16.42 GiB） | **0.0107** | 98.0% | — |
| `ggml-org` `Q8_0`（ref） | all 8-bit | 27.82 GB（25.91 GiB） | 0.0030 | 97.6% | 6.7754 |

**nib 的量化质量比你在用的好 3 倍**（0.0033 vs 0.0107）。

### 6.2 关键发现：L23 几乎无损

> Linear layer slope: Quantizing `L20–22` adds `+0.00136` Mean KLD (`+0.00095` KLD/GiB); quantizing `L23` adds only **`+0.00046`** Mean KLD (`+0.00097` KLD/GiB), making `NVFP4-All` an easy win on 16 GB cards (`3–4×` more context and working Vision).

**最后一层（L23）量化几乎无损。** 而你笔记 §J3 说「LM head 裁剪失败（n_vocab 校验）」，但**这里说的是 L23 这一层**，不是 LM head。

### 6.3 完整 KLD 分布

- **`NVFP4-Mixed`**（本地 XTX / 3-way 对照）：Mean `0.003289 ± 0.000086`（`0.003470 ± 0.000166` 3-way）· Median `0.001262`（`0.001255`）· p95 `0.012395`（`0.012520`）· p99 `0.032347`（`0.032821`）· Log-PPL Corr **`99.86%`** · RMS Δp `1.416%`（`1.521%`）
- **`NVFP4-23`**（`-1.43 GiB` vs Mixed）：Mean `0.004832 ± 0.000159` · Median `0.001933` · p90 `0.010844` · p95 `0.018106` · p99 `0.043524` · Log-PPL Corr **`99.84%`** · ΔPPL `+0.0097 ± 0.0095` · RMS Δp `1.757%`
- **`NVFP4-All`**（`-1.90 GiB` vs Mixed）：Mean `0.005289 ± 0.000161` · Median `0.002264` · p90 `0.011927` · p95 `0.019255` · p99 `0.046761` · Log-PPL Corr **`99.83%`** · ΔPPL `+0.0131 ± 0.0098` · RMS Δp `1.803%`

**注意**：`BF16`（52.2 GB）是 Thinking Machines 原生 `NVFP4 (L0..19) + MXFP8 (L20..23)` 的上采样，`Q8_0` 相对它是 0.0030 KLD。跨仓库数字仅作参考（`ggml-org` 对 `BF16` 测；这个 pack 和 Unsloth 对 8-bit 参考测；Unsloth 在独立 held-out 集上评）。

### 6.4 移植路径

纯数据改动。你用的是 `Inkling-2-Mini-UD-Q4_K_XL-mainline.gguf`（专家实际 NVFP4），nib 的 `NVFP4-Mixed` 是 **L0-19 NVFP4 + L20-23 Q8_0**。

**这可能直接提升投机接受率**（草稿与目标的数值一致性）。

### 6.5 其他量化参照

**nib 的 GSQ-RCO（ISTA-DASLab）**：`IQ3_S`、`IQ3_XXS`、`Q2_K_XL`、`IQ2_S`，8.36–10.64 GiB 文件，8.36–10.49 GiB 权重在 VRAM。用于 16 GB 卡。

**你的 `NOTES-local.md` §E：不对称 KV 量化**（2026-11-26 合并后已支持，未实测）。

---

## 7. 已封方向（不要重试）

### 7.1 实测否决清单

来自 `NOTES-local.md` §J9、「What did not help」、§J3、§J5、§J6、§J7：

| 方向 | 结果 | 出处 |
|---|---|---|
| KV q4_0 双端 @65536 | 81.12 vs 84.50 tok/s —— **读更少反而慢** | §"What did not help" |
| `INKLING2_FAR_MIN=1`（单 token 用 banded attention） | 31.17 vs 92.70 tok/s —— 破坏 graph reuse | 同上 |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 80.24 vs 88.28 tok/s —— graphs 值 9% | 同上 |
| 关闭任一融合 bit | −10% ~ −24%，**无冗余** | §1.5 |
| 专家连续布局 / rpw / F16 替 int8 | 无效 | §J9 |
| `--moe-cache-mib` / `-ncmoe` | **−71% ~ −72%**（eGPU PCIe） | §J5 |
| 混合投机（dspark+ngram） | 117.8 < 131.1 | §J4 |
| MoE tile 开关 | 默认全优（96 token 正好在 26.1 TFLOPS 甜点） | §J4 / §3.12 |
| LM head 裁剪 | `n_vocab` 一致性校验失败，且上限只有 492 MB = **8%** | §J3 |
| `--reasoning-budget` | Inkling 2 无 `<think>` 标签，**完全无效** | §J6 |
| 全量合并 `hun/inkling-port` | prefill +7%，**decode −15%** | §J7 |
| Vulkan 后端 | decode +4%，**prefill −43%** | §"Upstream state" |
| LoopCD（对比解码） | **慢 5%**，是质量优化不是速度优化 | §7.2 |
| in-place dequantization | 受控 A/B 后**慢 6-15%**，已默认关闭 | §1.12 |
| 48 queries per tile / occupancy 2 | 都更慢 | §1.11 |
| Full-attention BLOCK_M=64 | 0.84x | 3090 的否决记录 |
| tail pipeline 3 段 | -2% | 同上 |
| DSpark k=4 单流 | 227 vs 245 tok/s（k=7） | 同上 |
| `KV_MARGIN_MB=256` | 能启动但长 prefill OOM | 同上 |
| `MAXSEQS=2` for 262K profile | 更多 KV 但 torch cap 更低，warm-up 时 OOM | 同上 |
| Prefill attention tile sweep for far path | 全更慢或超 99 KB 共享内存限制 | 同上 |
| `--max-num-batched-tokens 4096` at TP2 | 262K 时启动 KV 检查失败 | 同上 |
| `draft_lm_head_quantization` | vLLM 只允许 DeepSeek drafter | 同上 |
| `expandable_segments` | 单卡 fit 的碎片更糟 | 同上 |
| Sequence-parallel prefill path | 需要 NVLink symmetric memory | 同上 |

### 7.2 LoopCD 详解

`lmvdz/inkling-loopcd-hillclimb`：

> **LoopCD** | Contrastive decoding across passes: subtracts pass 1 from the final pass ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185))

**这是质量优化，不是速度优化。** 原理：模型有 R 次循环（你的模型是 48 次层访问），LoopCD 用第 1 遍的输出做对比，修正最后一遍。

README 自己的数据：

> With LoopCD guidance on, v12 runs at **514.1** tok/s（vs v12 无 LoopCD 的 540.9）

**开 LoopCD 反而慢 5%。**

**结论：不适用「超高速 decode」目标。** 但如果将来要做质量调优，这是个方向。

### 7.3 `--moe-cache-mib` 是灾难（详细）

`NOTES-local.md` §J5：

```
projected to use 17267 MiB vs. 24397 MiB free   → 余量 7130 MiB（29%）
```

| 配置 | decode |
|---|---|
| **全驻留（默认）** | **88.0 tok/s** |
| `-ncmoe 4 --moe-cache-mib 4096` | 25.6（**−71%**） |
| `-ncmoe 8 --moe-cache-mib auto` | 24.4（**−72%**） |

**原因**：全驻留走 VRAM（500 GB/s），一旦专家在 CPU 就要过 PCIe（~20 GB/s），而我们是 **eGPU**，PCIe 更差。

这解释了和 `ops864`（RTX 3070 8 GB，15→28 tok/s）的根本差异：**他是显存不够被迫用 cache，我们显存够，全驻留本来就是最优。**

7 GB 余量应该留给 **KV cache（更大的 `-c`）**，不是专家缓存。

### 7.4 `ops864` 的三个 patch 对 Inkling 2 的适用性

来源：`ops864/inkling2-mini-8gb`（RTX 3070 8 GB，15.1 → 28–36 tok/s）。三个 patch 均未合入上游。

| patch | 内容 | 对我们 |
|---|---|---|
| `0001` scheduler：循环层 host 权重按 split 复制 | `-ub≥32` 时 compute buffer 涨 3 GB | 24 GB 有富余，**影响小** |
| `0002` MoE cache：循环专家只存一次（上游 #32744，open） | 缓存按「层+pass」作 key，存 3 份 | 我们全驻留不开 cache，**不适用** |
| `0003` reasoning budget：每次回复一个预算（上游 #32836） | 每次新 `<think>` 重置预算 | **前提错误，不适用** |

**0003 的真相**：Inkling 2 **不用 `<think>` 标签**，它的思考由 chat template 的 `reasoning_effort` 参数控制（0.0–0.99）。

实测：`reasoning_effort: none` → 438 token **自然结束**；`high` → 512 撞上限。

所以 `--reasoning-budget` 对它**完全无效**（没有标签可匹配），正确旋钮是 `reasoning_effort`。

我实现过 `INKLING2_REASONING_ONCE`（对 `<think>` 类模型是真修 bug），**已按要求回滚**。

### 7.5 上游状态（写作时）

`NOTES-local.md` §"Upstream state at the time of writing"：

- `Makdok/llama.cpp-inkling2-amd`，分支 `inkling2-amd`：最后推送 2026-11-24，没有超出这里的提交
- `ggml-org/llama.cpp`：合并了 Inkling 2 fusions（`0e4e925e8`，2026-11-26）、converter 的 NVFP4 pass-through（`4c7344447`）、Inkling 的 DFlash2（`55d482814`）。fusions 是这个分支有的同一套 `GGML_CUDA_INK2_*`；NVFP4 那个是 converter-only，这个模型已经是 NVFP4
- `vengeful180-dot/llama.cpp`，分支 `inkling2-vulkan`：7900 XT 上 Vulkan 后端 108.9 tok/s。这里同模型实测：pp512 1904 vs HIP 3343 tok/s，tg64 89.57 vs 86.00。Vulkan 路径 decode 赢 4% 但 prefill 输 43%；它的 DSpark drafter 跑 38-48 tok/s，比普通解码还慢

### 7.6 仓库调查：没有可用的「换算法」捷径

`NOTES-local.md` §J7：

| 候选 | 能用吗 | 速度收益 |
|---|---|---|
| 上游 #33062 nvfp4 pass-through | 能 | **0**（是转换工具，+159/−20，无性能数字；价值在保真：官方权重本就是 NVFP4 原生） |
| `ericflo/inkling-2-mini-loom`（AMD Loom，3–6× 于 llama.cpp） | **不能**（Linux + `/dev/kfd` only） | 拿不到 |
| `hun/inkling-port`（Strata HIP + 专家池） | 已验证：搬到我们树后 **prefill +7%、decode −15%** | **负**，不做全量合并 |
| `ops864` 三个 patch | 见 §7.4 | 对我们 ~0 |

### 7.7 其他仓库快速排除

| 仓库 | 结论 |
|---|---|
| `lmvdz/inkling-loopcd-hillclimb` | Blackwell/NVIDIA，LoopCD 是质量优化（慢 5%）。**GaaD 值得关注**（§3.5） |
| `ruambo/Strata-gfx906` | gfx906/MI50 老卡（v0.2.23 / engine 0.1.70，ROCm 7.14），42-48 tok/s。不适用 |
| `li0xffff7/ninfer-inkling2-kvmem-5070` | RTX 5070 12GB + 512K KVMem + n-gram。N 卡，不适用 |
| `pegainfer-project/kern-inkling-2mini` | SM120 kernel 库（inkling2_loop + DSpark）。N 卡，不适用 |
| `zapabob/inkling2-cuda-engine` | sm_120a Blackwell（.strata v1.1）。不适用 |
| `spk-c/ninfer-all-rtx4090` | SM89。不适用 |
| `synchopate/llama-modchip` | 1447★ 但是 **CPU 推理**（"Zero-GPU"，AVX-512 Fusion & RouteCrack 2.0）。路线不同 |
| `turbo-tan/tqllm` | 160★，CUDA/Metal，TurboQuant，exact speculative decoding。**无 ROCm** |
| `benmaster82/Pithos` | Liquid AI LFM2/LFM2.5，不是 Inkling |
| `marfrit/arcint` | Intel Arc Pro B70/B60。不适用 |
| `Avyukth/inkling2-mini-3090-turbo` | 基于 lulakien 配方（`@ 75761b0e`），`wo_ud` 量化数据有用（§3.3） |
| `TheInfamousJrod/inkling2-sm86-lossless-tuning` | 4×3090 NVLink，`VLLM_MARKOV_FUSED=1`（2.93×）有用（§3.10） |
| `lmvdz/inkling-loopcd-hillclimb` | 见 §7.2 |

**唯一还有实质价值的是 nib**（§4）和 GaaD 思路（§3.5）。

---

## 8. 外部方案全景

### 8.1 检索方法与结果

检索时间：2026-12-01。GitHub Search API（关键词 `inkling2` / `inkling-2-mini` / `inkling 2 mini`），按更新时间排序。

| 关键词 | 命中总数 |
|---|---|
| `inkling2` | 114 |
| `inkling-2-mini` | 471 |
| `inkling 2 mini` | 465 |

去重后约 100+ 相关仓库，逐个看了描述和 README。

### 8.2 可移植性矩阵

| 方案 | 硬件 | decode | 可移植性 | 价值 |
|---|---|---|---|---|
| **nib** 的 lossless DSpark + shortlist head | 同卡 | **186.8** | ⭐⭐⭐ 算法可移植 | **最高** |
| **nib** 的 Quest 稀疏注意力 | 同卡 | 长上下文 152.4 | ⭐⭐ 需重写 kernel | 高（深上下文） |
| **nib** 的 NVFP4 分层量化 | 同卡 | 同等 | ⭐⭐⭐ 纯数据 | 中（质量） |
| **nib** 的 SoA 重排 / 零 spill | 同卡 | — | ⭐⭐ 思路可借鉴 | 中（基础 kernel） |
| **3090-turbo** 的 `wo_ud` 量化 | N 卡 | +1.10 ms/step | ⭐⭐⭐ 思路可搬 | 中 |
| **sm86-lossless** 的 `VLLM_MARKOV_FUSED` | N 卡 | 2.93× | ⭐⭐ 需重写 | 中 |
| **GaaD**（grammar 作 draft） | 任意 | — | ⭐⭐ 要改代码 | 中（空白点） |
| **rdna4-amd-infer** | RDNA4 16GB | 221 | ⭐ 不适用 | 低 |
| **loom-rx7900xtx** | 同卡 | 217@2k | ⭐ 需 Linux | 低 |
| **llama-modchip** | CPU | — | ⭐ 路线不同 | 低 |

**一句话**：nib 证明了这张卡能跑 186.8，你的 136.39 有 **37% 的空间**，主要差在**投机解码的实现质量**和**基础 kernel 效率**。

### 8.3 nib 的完整配置与验证

**测试条件**（BetterBench `0.6.1`，corpus `v1.0`，`--greedy`，cold nonce prefix cache）：

```
--slots 8 -c 262848 --kv-type q8_0 --sparse-pages 224
```

lossless DSpark MTP + Vision 加载，**23.08 GiB 总 app VRAM**。

**gbench 验证**（`google-deepmind/gbench` `v0.5.0.post1`，8h 12m 连续 soak）：

- 2,289 requests
- 30.97M prompt tokens
- 2.80M completion tokens
- **0 HTTP/engine errors，0 empty replies**
- 21.50 GiB 启动 → 22.45 GiB 高分辨率多模态峰值 VRAM

**多 GPU 实机汇总**：

| GPU | Arch / VRAM | 量化 & 配置 | 非 MTP `tg128` | BetterBench 单流 | 峰值合计 | prefill |
|---|---|---|---|---|---|---|
| **RX 7900 XTX** | `gfx1100` · 24 GB | `NVFP4-Mixed` · `s8 -c 262848 q8_0` + MTP | `~141 → 134` | **`186.8`** | **`268.0`**（`c=8`） | `4,235 → 3,390`（`261K`） |
| **RX 7900 XT** | `gfx1100` · 20 GB | **`NVFP4-23`** · `s8 -c 262848 q4_1` + MTP | `124.5 → 116.3`（`256K`） | **`163.2`** | **`206.4`**（`c=8`） | `4,577 → 3,215`（`204K`） |
| **RX 9070 XT** | `gfx1201` · 16 GB | **`GSQ-RCO`**（`IQ2_S`–`IQ3_S`）· `s1` `106K–262K` **`q8_0`** + DSpark/DFlash 2 | `95.3–97.7` | **`134.6–140.5`** | — | **`5,290 → 4,351–4,829`**（FP8） |
| **RX 9070 XT** | `gfx1201` · 16 GB | **`NVFP4-All`** · `s1 -c 73728` / `s4 -c 49152 q4_0` | `95.5 → 93.4`（`72.7K`） | **`98.0`**（无 MTP） | **`163.8`**（`c=4`） | **`5,981 → 5,781`** |
| **RX 7800 XT** | `gfx1101` · 16 GB | **`NVFP4-All`** · `s1 -c 69632` / `s8 -c 12288` | `97.9 → 93.1` | **`97.9`** | **`174.8`**（`c=8`） | `3,251 → 2,452` |
| **RX 9060 XT** | `gfx1200` · 16 GB | **`NVFP4-All`** · `s1 -c 73728` / `s4 -c 49152 q4_0` | `55.8 → 53.7` | **`56.1`** | **`93.9`**（`c=4`） | `2,852 → 2,243` |

**并发扫描**（`--slots 8`，`32k/slot` 并发 · `262k` 单跑）：

| 并发 | 完成 | 合计（tok/s） | 单流中位（tok/s） | TTFT p50（ms） | 执行路径 |
|--:|--:|--:|--:|--:|---|
| `c = 1` | 32/32 | **172.7** | **185.8** | **71.6** | 单跑快路径：静态 HIP Graph + DSpark MTP（最多 262k ctx） |
| `c = 2` | 32/32 | **168.5** | **87.1** | **87.1** | 2-slot 静态 HIP Graph（1× weight stream） |
| `c = 4` | 32/32 | **223.9** | **58.4** | **104.7** | 4-slot 静态 HIP Graph（1× weight stream） |
| `c = 8` | 32/32 | **268.0** | **36.0** | **138.2** | 8-slot 静态 HIP Graph（1× weight stream） |

**nib 的架构清单**（供参考）：

- **自定义 RDNA3/RDNA4 HIP kernel**：手写 Wave32（`v_dot4_i32_i8`、`v_dot2_f32_f16`），原生 RDNA3 256-bit / RDNA4 128-bit FP16 WMMA prefill（`--ubatch 1024`），pipelined `TM=32/64/128` FP16 IQ MoE + bit-exact packed FP16 IQ dequant，8-warp `<128,128,4,2>` dense Q8 WMMA，RDNA4 原生 FP8 WMMA prefill（`--fp8-prefill --ubatch 1024`），融合 RMSNorm+QKV，融合 MoE gate/up/down，零额外 scratch 的 split-K FlashAttention（带 relative bias 和 sinks），arch-native L0/L1 cache coherence
- **WGP 感知共驻留守卫**：跨 48/42/35/32/30/16-WGP GPU 安全
- **零 spill 验证**：`scripts/spill_audit.sh`
- **16 字节对齐 GPU SoA 重排**
- **Full-Graph 静态 HIP Graph**
- **Multi-Slot 连续批处理**（`--slots 1..8`）
- **262k Centroid-Damped Quest + SWA**
- **Lossless DSpark & DFlash 2 MTP**（任意温度）
- **原生 Vision Encoder**（别名单 arena 工作区）
- **16–20 GB tight-VRAM 感知**
- **内置 OpenAI 兼容 HTTP server + Web UI**

**nib 的 drafter 详情**：

- `--mtp models/mtp.safetensors`：3 层 **DSpark** drafter，带 32,834-token shortlist head，`~687 MiB` VRAM
- `--mtp models/dflash2`：5 层 **DFlash 2** 并行 block drafter，带 dynamic 2-tap convolutions、bidirectional SWA-2048、Candidate Path Selector，`~549 MiB` VRAM

**nib 支持两种 drafter，但官方推荐配置按显存分**：

| GPU | 推荐 drafter | 显存 |
|---|---|---|
| 24–48 GB（7900 XTX ← 本机同款） | `mtp.safetensors`（**DSpark**） | 687 MiB |
| 20 GB（7900 XT） | `mtp.safetensors`（**DSpark**） | 687 MiB |
| 16 GB RDNA4（9070 XT） | `models/dflash2`（**DFlash2**） | **549 MiB** |

**为什么大卡用 DSpark —— 有一手实测（Issue #17）**

`vlidu` 在同款 RX 7900 XTX 上做了严格 A/B（**只改 `--mtp`**，其余完全相同，BetterBench 0.6.1，3 warmup + 20 passes）：

| 指标 | 结果 |
|---|---|
| **Decode** | 「没有有意义的差别」。DFlash2 单次 +1.6%，但 **DSpark 自己两次运行就差 1.2 tok/s**，在噪声内 |
| **Prefill** | DFlash2 **一致地慢 3-4%**（2K 到 64K 每个深度），二次 DFlash2 运行复现；DSpark 复现自己的数字到 0.2% 内 |
| **VRAM** | DFlash2 省 **0.14 GiB**（0.54 vs 0.68 GiB）。24GB 卡上空闲从 2.13 → 2.27 GiB |
| **并发（c=2..8）** | 相等（噪声内） |

原文结论：

> On a 24 GB card where VRAM is not the constraint, DSpark looks like the better default here. The VRAM saving of DFlash 2 is probably more relevant on the 16 GB cards.

**作者（Chromadera）的补充回复**：

> Dflash is already supported in release 0.4.0
> **also Dspark retains more lossless ability than dflash.**

**⚠ 这与 `NOTES-local.md` 的实测矛盾**

| context | DSpark | DFlash2 | 出处 |
|---|---|---|---|
| 65536 @2k | 88.9 | **111.6** | `NOTES-local.md` |
| 65536 @30k | 88.5 | **94.7** | 同上 |
| 131072 @100k | 59.0 | **77.5** | 同上 |
| 262144 @170k | 47.1 | **60.8** | 同上 |

**两边矛盾的三个可能原因**：

1. **框架不同**：Issue #17 是 nib 引擎，你在 llama.cpp。两边的 drafter 集成方式不同（nib 的 DSpark 带 shortlist head，你的不一定）
2. **配置不同**：Issue #17 是 `--slots 2 -c 200000`，你的是 `-np 1 -c 32768`
3. **测量口径**：Issue #17 用 BetterBench（8 类别加权），你的笔记用散文总结 prompt

**结论**：nib 上的结论**不能直接套到 llama.cpp**。但在 nib 上「DSpark 略优」，说明 DFlash2 的优势不是普适的 —— 它在你的 llama.cpp 上赢 8/9 格是**那个特定条件**下的结果。

**对你的建议**：继续用你实测更快的那个（DFlash2），但**也测一下 Issue #17 的配置**（`-np 2 -c 200000`）看结论是否翻转。

- 从 safetensors header 自动检测格式
- 两者都用 adaptive confidence-threshold drafting（1–7 draft tokens/round）、精确 target 验证 + 回滚、**任意温度下的无损拒绝采样**

### 8.3b nib 的 PR / Issue 全景（2026-12-01）

**18 个条目：7 个 PR（3 已合并）+ 11 个 issue。** 全部与性能/兼容性相关，没有 Windows 相关。

#### PR（7 个）

| # | 状态 | 标题 | 作者 |
|---|---|---|---|
| 20 | **open** | Rebalance prefill WMMA fragment grids, free the fragment-loop barriers | MacArrow |
| 18 | **open** | sparse: raise the context cap to the officially supported 1M tokens, size page-select by de... | messerli-wallace |
| 16 | merged | Fix intermittent decode deadlock in `wo_c_fused_kernel` on gfx1100 | vnassar |
| 15 | **open** | server: honour `tool_choice` and `response_format` | Mushmuch |
| 13 | merged | Cap RelBias unroll to clear gfx1100 VGPR spills in sparse-global FA prefill | MacArrow |
| 9 | closed | gfx1201 (RDNA4): tensor-core tile, CU-aware grid sizing, and measured R9700 results | messerli-wallace |
| 4 | merged | perf: Extend prefix KV cache to multimodal prompts | igoraguiar |

**三个 open PR 都值得关注**：

- **#20**：prefill WMMA fragment grid 重平衡 + 释放 fragment-loop barrier → 可能提 prefill
- **#18**：上下文上限提到 **1M**（当前 262,848）
- **#15**：server 支持 `tool_choice` 和 `response_format`（OpenAI 兼容性）

#### Issue（11 个）

| # | 状态 | 标题 | 评论 |
|---|---|---|---|
| 19 | closed | sparse-meta q4 aborts the server once prompt exceeds `sparse_pages × 64` tokens (gfx1100) | 2 |
| 17 | closed | **Nib 0.4.0 on RX 7900 XTX (24 GB): DSpark vs DFlash 2** | 3 |
| 14 | **open** | Support for Strix Halo (gfx1151) | 4 |
| 12 | **open** | [Feature Request] Support for gfx1103 (780M) | 5 |
| 11 | closed | model: often getting stuck in reasoning loops | 2 |
| 10 | closed | Intermittent decode hang with a queued request | 1 |
| 8 | closed | RDNA4 (gfx1201) hardware report: 3,400 tok/s prefill at 230K on 32 GB R9700 | 2 |
| 7 | closed | Question regarding quants | 1 |
| 6 | closed | `spill_audit.sh` fails on ROCm 7.2.1 (VGPR spills in prefill WMMA attention) | **9** |
| 5 | closed | RX7900XT actual numbers on real hardware | 6 |
| 1 | closed | bench segfault (sparse 224) / hang (sparse 0), serve dies without `--mtp` | 5 |

#### 从这些 PR/Issue 能学到的

**① Issue #6（9 条评论，最有料）—— 工具链版本敏感**

用户在 ROCm 7.2.1 上 `spill_audit.sh` 失败（VGPR spill），但**模型能加载能服务**。作者在 ROCm 7.2.4 上 back-to-back 对比验证后修了。

**教训**：nib 的「零 spill」是**特定工具链下的结果**。ROCm 版本差一点，寄存器分配就变。

**② Issue #14 / #12 —— 加 GPU 支持很简单**

用户 `mandrav` 说 Strix Halo（gfx1151）支持「只需在 `CMakeLists.txt` 的 `_NIB_SUPPORTED_TARGETS` 加 `gfx1151`」。而且他已经在跑：

```
[InklingEngine] Ready! max_ctx=262144 slots=1 kv=q8_0 sparse_pages=0
total_vram=19.18 GiB (weights=14.44 GiB, kv+scratch=4.75 GiB)
```

**教训**：架构门控是**白名单**，加一行就能试。这对你移植到 Windows 有参考价值 —— 门控逻辑在 `CMakeLists.txt`，不在 kernel 里。

**③ Issue #19 —— q4 KV + sparse 的组合有 bug**

`sparse-meta q4` 在 prompt 超过 `sparse_pages × 64` token 时 abort。

**教训**：用大上下文时避开 `q4_0` KV + sparse 的组合。

**④ Issue #11 —— 模型自己的问题，不是引擎的**

「often getting stuck in reasoning loops」。这是 Inkling 2 Mini 的已知行为（`NOTES-local.md` §"Thinking is never fully off" 也记录了）。

#### 一个观察：没有 Windows 相关条目

18 个条目里，**零个提到 Windows 移植**。唯一的 Windows 字样是 Issue #1 里的「Linux (not Windows)」和 README 的 WSL2 提示。

**说明**：社区里没人尝试过原生 Windows 移植。你要做的话是**第一个**。

### 8.3c PR #18 详解：把上下文上限从 256K 提到 1M

**这是最值得读的一个 PR** —— 它不是加个常量，而是一次教科书级的编译器约束规避。

| 项 | 值 |
|---|---|
| 状态 | **open**（未合并） |
| 作者 | `messerli-wallace` |
| 规模 | +3,472 / −667，**24 个文件** |
| 硬件验证 | Radeon AI PRO R9700（gfx1201，RDNA4），32 GB |

#### 8.3c.1 表面问题：一个被当成能力上限的常量

`include/sparse_global.h`：

```c
constexpr int SPARSE_PAGE_SIZE  = 64;
constexpr int SPARSE_MAX_PAGES  = 262144 / SPARSE_PAGE_SIZE;   // 4096
```

`src/engine.cpp` 把它当成能力上限，拒绝任何超过它的 `-c`：

```
InklingEngine: --sparse-pages supports max_ctx <= 263680
(requested 917504 = 14336 pages > 4096 scored + 24 recent)
```

**表面上是改一行常量**：

```c
constexpr int SPARSE_MAX_PAGES = 1048576 / SPARSE_PAGE_SIZE;   // 16384
```

#### 8.3c.2 真正的问题：VGPR 溢出

PR 描述说得很清楚：「为什么这不是一行常量改动」。

fused page-score + Top-K kernel 把候选 key 放在 `uint32_t key[SLOTS]` **VGPR 数组**里，其中 `SLOTS = pages / 256`。

**16384 页 → 64 slots/线程**，实测：

| | 4096 页 | 16384 页（只改常量） |
|---|---:|---:|
| `select_v2` / `v3` / `v4` VGPR | 91 / 56 / 50–56 | ~93 |
| **SGPR spill** | **0** | **35–36** |

**溢出直接让 wave occupancy 减半，`spill_audit.sh` 失败。**

（注意：这里的「SGPR spill」不是 VGPR —— 是标量寄存器。原因是 `#pragma unroll` 展开 64 次后，编译器要管理更多标量常量。）

#### 8.3c.3 解法：三档模式，按配置深度选

| 配置页数 | 上下文 | 模式 | 性质 |
|---|---|---|---|
| ≤ 4096 | ≤ 262,144 | **register，16 slots** | **与 `main` 字节相同** |
| ≤ 8192 | ≤ 524,288 | **register，32 slots** | 2× keys/线程，仍无溢出 |
| ≤ 16384 | **1M** | **re-read** | 无 key 数组；每轮 radix pass 重算 key |

**re-read 模式的巧妙之处**：

- 它**不用** key 数组，每次 radix pass 重新从 `scores` 读
- 成本由**轮数**决定，不是深度：16384 页时，每 decode step 六轮遍历约 **4.2 MB** scores（L2 常驻）
- 作者证明了这个数组在 re-read 模式下**必然无用**：`<16,true>` 和 `<32,true>` 生成**完全相同的指令流**（v2/mrows/v3/v4 分别为 1408/528/1334/1317–1355 条指令）—— 所以一个实例化能覆盖任意深度

**另一种说法**：`sparse_block_topk` 本来就是这个形状（每轮重读），PR 只是把它的扫描上界从「cap 推导的 slot 数」改成 `ceil(n_cand/256)`。

#### 8.3c.4 顺带的改动（都在同一个 PR）

| 项 | 内容 |
|---|---|
| **共享 scratch 扩到 4.25 MiB** | `page_scores` 8×8×16384×4 B，**一个实例服务所有层和所有 slot** |
| **`max_pages` 公式去重** | 原来三处重复，折叠成 `sparse_pages_for_ctx()` |
| **启动日志报一次模式** | `[sparse] select slots: re-read for 16384 page(s) (cap 16384 pages / 1048576 tokens)` |
| **Host 侧测试** | 钉住模式边界和覆盖不变量 |

#### 8.3c.5 验证有多严

这部分的工程素养值得学：

| 检查 | 结果 |
|---|---|
| 六个目标一次编译 | `gfx1100;1101;1102;1103;1200;1201` **pass** |
| `spill_audit.sh`（gfx1201） | **0 spills**，含 re-read 模式 |
| **16-slot 路径 vs main** | **字节相同**（指令编码+操作数逐 kernel）：`select_v2` 3198 条、`select_v3` 3117 条、8 个 `select_v4` 模式 3106–3141 条 |
| **模式等价性** | 61,035-token prompt，greedy 512 token：**register-32 和 re-read 输出字节相同**（1656 B） |
| **1M 上下文实测** | **949,713-token prompt，needle 在 ~page 14,097：找到**；prefill 4,145 tok/s；**decode 102.8 tok/s at depth**（短上下文 111.8）；28.70/31.72 GiB 用掉 |
| 4 并发 | 4/4 各自回显自己的 marker，无跨 slot 污染；46–47 tok/s 各，186 总 |

**最值得学的一条**：「16-slot 路径与 `main` 字节相同」—— 这意味着**改动零回归**。不是「测了没坏」，是「证明没变」。

#### 8.3c.6 作者自己的诚实说明

> On quality, I agree the model loses track well before 1M — a smaller window with compaction is the better default for agentic use. This PR is about making the ceiling *reachable and affordable* for the callers who want it, not about claiming the model is sharp at 1M.

> Worth noting the mechanism does hold: a code planted at ~page 14,097 of a 949,713-token prompt was still retrieved.

**即**：模型本身在 1M 之前就糊涂了，这个 PR 只是让**上限可达且可负担**，不声称模型在 1M 上还锐利。

#### 8.3c.7 这个 PR 里还有 6 个独立 commit

作者明说「只要容量改动的话，取最后四个 `sparse:` commit，其余丢掉」：

| commit | 内容 | 效果 |
|---|---|---|
| `c63efa4` | fp8 MoE staging 重调 | gfx12 上 prompt 时间 −3.4%；**非字节相同**（cos-sim 门控） |
| `6ae3ab6` | dflash2 per-layer attention + rope theta | 读 `config.json`；无 config 时**字节相同**；启用 `…DFlash2-Global-L13` drafter |
| `7d7be3b` | mtp: per-slot drafter KV 环 | +40.20 MiB/slot，仅当 `--mtp` 且 `--slots > 1` |
| `57d0b58` | mtp: prefill priming | 默认开（`NIB_DF2_PRIME=0` 关）；**slots ≥ 1 时 decode +4.7%** |
| `66d346e`…`21ece32` | 批量多 slot 投机 | `NIB_MTP_BATCH=1` 门控，**默认关**；实测并发 4 时是**负收益**（4×4=112、4×2=130 vs 200 tok/s） |

**注意最后一条** —— 作者实测自己的优化在并发 4 时更差（112/130 vs 200），还是如实写出来并默认关闭。**这种诚实度比 PR 本身更值得学。**

**刻意没包含的**：2.5/3.5 bpw 专家格式（要新 GGUF 类型+重量化器）、fused draft-body/selector kernel + FP8 drafter 权重（实测打平：`draft_ms` 7.57→7.45）、16 行验证预算（只对 ≥4 行 × ≥4 slot 有用，而那条路更慢）。

#### 8.3c.8 对 llama.cpp 的启示

**这个 PR 的技术思路可以直接借**：

| nib 的做法 | llama.cpp 对应 |
|---|---|
| VGPR key 数组 → re-read 模式 | llama.cpp 的 banded FA 也有寄存器压力（`NOTES-local.md` §1.9 记录寄存器 150-165 vs 参考 112-140） |
| 三档模式按深度选 | 类似的「按上下文长度选 kernel 实例」 |
| 字节相同验证 | `NOTES-local.md` 的 identity probe / drift measure 是同类做法 |
| 共享 scratch 一个实例 | ggml 的 compute buffer 也是共享的 |

**最直接的可借鉴点**：`NOTES-local.md` §1.9 测出你的专家 kernel 寄存器 150-165，而参考实现 112-140。**这个 PR 展示了「寄存器超了就换算法形状」的完整范式** —— 不是硬压寄存器，而是换一个不需要那么多寄存器的实现。

### 8.3d Fork 里的黑马：`y0uq/Nibble`

nib 有 7 个 fork。**`y0uq/Nibble` 是唯一一个跑在上游前面的**（2026-12-01 01:10 推送）。

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/y0uq/Nibble` |
| 与上游关系 | fork of `Chromadera/nib`，**main 分支** |
| 领先上游 | **2 个 commit** |
| 验证硬件 | **RX 9060 XT（gfx1200, RDNA4, 16GB）** |

#### 8.3d.1 多了什么

上游最新是 `1b74907e`（v0.4.1，`--sparse-meta q4` 空指针修复）。Nibble 在它之上加了两个 commit：

| commit | 内容 | 规模 |
|---|---|---|
| `e499c16d` | **Add per-attention KV formats and embedded chat templates** | **+47,058 / −112** |
| `e70fb43f` | Merge upstream sparse attention fix（把上游 `1b74907e` 合进来） | +316 / −61 |

#### 8.3d.2 核心贡献一：混合 KV 格式（per-attention KV formats）

**现在的 nib 只能全局一个 `--kv-type`。** Nibble 加了两个细分参数：

```
--kv-type-global    # 全局 attention 层
--kv-type-swa       # 滑动窗口层
```

**为什么这有用**：Inkling 2 Mini 是**混合注意力**（全局层 + SWA-1536 滑窗层）。全局层要长上下文（Q8_0 保质量），SWA 层只有 1536 token（Q4_1 够用）。

**实测（`results/REPORT.md`，gfx1200，262,144 上下文）**：

| KV 格式 | 最小空闲 VRAM | PP 32K | TG512 32K | PP 128K | TG512 128K |
|---|---:|---:|---:|---:|---:|
| 基线 Q8_0 / Q8_0 | 0.943 GiB | 2097.62 | 49.85 | 1683.36 | 39.18 |
| **候选 Q4_1 / Q8_0** | **2.692 GiB** | 2078.87 | **51.44** | 1689.22 | **43.89** |

**关键收益**：

- **空闲显存 0.943 → 2.692 GiB（+185%）**
- **128K 处 decode 39.18 → 43.89 tok/s（+12%）**
- prefill 几乎不变（−0.9% ~ +0.3%）

**质量验证（很严）**：

| 检查 | 结果 |
|---|---|
| 深度 64/512/1024/1536/2049 的 token 对比（FP32 oracle） | 与均匀 Q8_0 **top-1 全 5 档一致**，mean KL **0.0739 nats** |
| 与均匀 Q4_1 对比 | 5 档中 4 档一致（唯一不一致在深度 64） |
| Teacher-forced PPL（2,040 token） | Q8_0 1.1037 / Q4_1 1.0913 / **混合 1.0915** |
| 遗留 flag 兼容 | uniform 模式下与上游**字节相同** |
| 256,847 token 的 needle | **`JADE-OTTER-6187` 找到** |

**注意 PPL 那行**：混合（1.0915）比 Q8_0（1.1037）**还低** —— 因为 Q4_1 部分在这个测试集上恰好更好，不是混合的功劳。作者如实列出了全部四组数字，没有挑好看的。

#### 8.3d.3 核心贡献二：内嵌 chat template（jinja）

**移植了 llama.cpp 的完整 jinja 模板引擎**：

| 文件 | 行数 |
|---|---|
| `third_party/llama-jinja/`（整套） | 约 47 KB |
| `vendor/nlohmann/json.hpp` | **26,367 行** |
| `src/unicode-data.cpp` | **11,019 行** |
| `common/jinja/{lexer,parser,runtime,value,string}` | 约 5,900 行 |

来源标注：llama.cpp 的 `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d` 版本，附 upstream 和 nlohmann 的许可证。

**用法**：`serve --embedded-chat-template`（**opt-in**），启动时编译 GGUF 里的模板，每次请求一个渲染上下文。**原生渲染器仍是默认。**

**验证**：9 个集成 fixture 全部匹配参考文本和 ID，覆盖普通文本、带 reasoning、developer 归一化、Unicode 和字面 marker、tool 声明、不同 tool call/result、字符串和对象参数、zero effort。

**实测**：Pi 用两种渲染器都完成了流式 tool 往返，各读到 `fixture.txt` 返回 `COBALT-WREN-94731`。

#### 8.3d.4 为什么这算「超越」

**不是性能超越**（README 的 186.8 没变），而是**能力超越**：

| 维度 | 上游 nib | Nibble |
|---|---|---|
| KV 格式 | 全局单一 | **全局/SWA 分开配** |
| 显存利用 | 固定 | **省 1.75 GiB** 或换 12% decode |
| chat 模板 | 自写渲染器 | **可选用 llama.cpp 的 jinja**（完全兼容） |
| 上游修复 | — | 已合并 |

#### 8.3d.5 值得学的两点

**① 报告的诚实度**

`results/REPORT.md` 有几处主动声明「不算数」：

> GPU utilization was high during these comparisons, so treat those speeds as **observations under concurrent external GPU activity**.
> One concurrent answer differed from its isolated replay while the other matched. Requests use temperature 1, so **this replay comparison is nondeterministic and does not establish slot contamination**.
> A desktop-target claim is **not made** because KDE presence was not recorded during the run.

**这种「主动排除自己不利结论」的写法比数字本身有价值。**

**② 混合 KV 这个思路可以直接用**

llama.cpp 已经有 `-ctk` / `-ctv`（K/V 分开），但**没有「全局层 vs SWA 层分开」**。

你的 `NOTES-local.md` §E 提过「不对称 KV 量化（2026-11-26 合并后已支持，未实测）」。**Nibble 证明了这条路值 12% 的深上下文 decode + 1.75 GiB 显存。**

**如果 llama.cpp 支持按层类型设 KV 类型，你在 262K 场景可能拿到类似收益。**

### 8.3e 为 Inkling 2 量身定制的引擎全景（2026-12-01 搜索）

**`nib` 不是孤例。** 至少 **17 个**从零写的专用引擎，覆盖 NVIDIA / AMD / Apple / Intel 四个平台。

#### 8.3e.1 全景表（按平台分）

| 仓库 | 星 | 平台 | 成绩 | 备注 |
|---|---:|---|---|---|
| **`Azcar15/Arcan`** | 6 | **AMD RDNA3 + Windows 11** | **158.9 tok/s（无投机）** | ⭐ **与本机同平台** |
| `Chromadera/nib` | 55 | AMD RDNA3/RDNA4 Linux | 186.8（含 DSpark） | 本文主体 |
| `tensorfish/squid5090` | **277** | NVIDIA 5090 | — | 星最多 |
| `satellitedown/inkling-2-mini-abliterated-ingine` | 101 | NVIDIA 5090 | — | squid5090 的上游 |
| `Eriskii/erisinky` | 63 | Apple Metal | — | Rust |
| `Megla123/Scream-P100` | 32 | 2× Tesla P100 | 97 tok/s 写 / 1,030 读 | `ink2` 引擎 |
| `itstxl/arcangel` | 23 | Intel Arc SYCL | — | |
| `ltrgoddard/gall` | 11 | Apple Metal | — | |
| `ManyGlue0/InklingEngine` | 5 | RTX 3090 | **172 tok/s，2.6× llama.cpp** | Rust + CUDA |
| `habituallyidle/kuroshio` | 1 | RTX 5090 | — | Blackwell 专用 kernel |
| `jqnfxa/inkling-rs` | 2 | NVIDIA CUDA | — | Rust，via kernite |
| `Wshhgugugu/inkling-tp` | 1 | 2× T4 | — | 手写 CUDA |
| `theaiman567/inkling-engine` | 1 | C++17/CUDA/AVX2 | — | VRAM→RAM→SSD 三层 |
| `Elgoghel/inkling-engine` | 0 | Blackwell sm_120a | — | CUDA graph + PDL |
| `blaesus/inkling395` | 0 | AMD Strix Halo | — | Vulkan |
| `harsha-gouru/inkling-vulkan` | 1 | RDNA4 Vulkan | — | 连续批处理 |
| `lzsnolimit/ink4060ti` | 0 | RTX 4060 Ti 16GB | — | |
| `Solenopsisbot/squid-arcweld` | 0 | macOS Metal + Zig | — | |
| **`liedwardtw/Strata`** | 1 | **AMD RDNA3 + Win11 原生 HIP** | **265（DSpark）/ 112 AR** | ⭐ **与本机完全同平台**（XTX 24GB / HIP 6.4），见 §8.3e.13 |

**还有一个 NVIDIA 的 Windows 原生**：`simon-ami/squid4070`（0★，Ada sm_89，**Linux + native Windows x64**，139.7 tok/s @16K，可加载 DSpark drafter）。

> **2026-12-02 补**：表里原先只把 `Arcan` 标成「与本机同平台」，但 Arcan 其实是 **7900 XT 20GB + ROCm 6.2**，而 `Strata` 才是 **7900 XTX 24GB + Win11 原生 HIP + HIP SDK 6.4**，与你的环境逐项一致。所以本节的「同平台」主角应该是 **Strata**（§8.3e.13），Arcan 是「近似平台」（§8.3e.2-8 + §10.5 实测）。

#### 8.3e.2 ⭐ `Azcar15/Arcan` —— 和你**几乎相同**的平台

> **平台修正（2026-12-02）**：Arcan 是 **7900 XT 20 GB + ROCm 6.2**，不是你的 XTX 24 GB + HIP 6.4。真正逐项一致的是 `Strata`（§8.3e.13）。Arcan 仍值得看——它是**零框架 + Windows + RDNA3** 这条路线里数字最高的（158.9 无投机），但兼容性有坑（§10.5 实测）。

**这是本轮搜索最重要的发现之一。** 它是 **Windows 11 + ROCm 6.2 + RDNA3 gfx1100** 的零框架引擎，和 nib 同类，但**跑在 Windows 上**。

| 项 | 值 |
|---|---|
| GPU | RX 7900 XT 20 GB（**你是 XTX 24 GB**） |
| OS | **Windows 11 + ROCm 6.2**（`amdhip64_6.dll`） |
| 构建 | VS2022 + `build-inkling.cmd` |
| 依赖 | **零** llama.cpp / ggml / PyTorch / rocBLAS |
| 量化 | NVFP4 / IQ4_NL / Q5_K / Q8_0 / BF16 / 混合 |

**实测（NVFP4-All，kv=q4，`SYS_TDR=0`，零投机解码）**：

| 上下文 | Prefill（q4） | **Decode（无投机）** |
|---|---:|---:|
| 16 | 462.3 tok/s | **158.94** |
| 2,048 | **6,369.6** | **153.17** |
| 4,096 | **6,615.9** | 149.71 |
| 32,768 | 5,672.6 | **141.81** |
| 65,536 | 4,996.2 | 133.72 |
| 131,072 | — | **120.32–121.89** |
| 262,144 | — | **101.13–101.87（100% 常驻）** |
| 524,288 | — | **76.32（100% 常驻，20GB）** |
| 1,048,576 | — | 48.90（KV4 环，需 24GB+ **← 你的卡**） |

**⚠ 这个数字要仔细看**：

| | 无投机 | 含投机 |
|---|---:|---:|
| **Arcan（Windows, 7900 XT）** | **158.94** | — |
| **本机 llama.cpp（Windows, 7900 XTX）** | 89.4 | **136.39** |

**Arcan 不开投机就 158.94，比你开投机还快 16%。** 它比你无投机快 78%。

**这不是投机能解释的差距** —— 是**基础引擎的效率差**。

**它的 256k 逐阶段剖析（10 ns 硬件时钟）**：

| 阶段 | 时间 | 占比 | 带宽 |
|---|---:|---:|---|
| `Q4FAR8`（8× 全局 KV4 扫描 + merge） | 3.21–3.26 ms | 32.5% | **772 GB/s（101% 裸显存，靠 L3）** |
| `LOOP24`（24× 融合循环尾） | 1.86–1.87 ms | 18.8% | |
| `PLAIN24`（24× 融合非循环尾） | 1.70–1.72 ms | 17.2% | |
| `LOCAL40`（40× 融合 QKV + SWA-1024） | 1.51 ms | 15.2% | qkv 754 GB/s |
| `LM Head + Argmax`（200,058） | 0.64 ms | 6.4% | 761 GB/s（99.6%） |
| `Global QKV + Near8` | 0.33 ms | 3.3% | |
| `PrepPass` | 0.05 ms | 0.5% | |
| Graph dispatch + WDDM sync + embed0 | ~0.55 ms | 5.6% | |
| **总计（256k token，6.17 GB 流量）** | **9.85–9.89 ms** | 100% | **626.6 GB/s（82.0%）** |

**关键洞察**：它把 82% 的裸 GDDR6 带宽用满了。你 `NOTES-local.md` §1.4 说「decode 每 token 读 1.70 GiB，**153 GB/s**」—— **也就是 17% 的带宽利用率**。

**这解释了 89.4 vs 158.94 的全部差距。**

**质量验证**：`32k` vs 未改参考实现：`kv=q4` **cos=0.9999901，32/32 精确 token**；`kv=q8` **cos=0.9999991，32/32 精确**。

**⚠ 一个警告**：README 开头写「**Vibecoded with Gemini and a human in the loop**」。它自称 AI 生成 + 人工干预。虽然有 parity 验证，但**代码质量未经第三方审查**。

#### 8.3e.3 血统关系（fork 链）

```
satellitedown/inkling-2-mini-abliterated-ingine  (101★, RTX 5090, CUDA)
  ├── tensorfish/squid5090  (277★, RTX 5090, Zig + CUDA)
  │     └── simon-ami/squid4070  (Ada sm_89, Linux + native Windows x64)
  └── (kernel 设计被 squid5090 引用)
```

**`AtomicBot-ai/atomic-engine`** 提供了 prompt-lookup 投机的思路。

#### 8.3e.4 对你的三个直接含义

**① 你的 Windows 移植问题已经有答案**

上一轮我评估「把 nib 移植到 Windows 要 2-4 天」。**但 `Arcan` 已经在那儿了** —— Windows 11 + RDNA3，零框架，158.94 tok/s。

**你不需要移植 nib。** 你可以直接试 Arcan。

**注意**：它是 7900 XT（20GB），你是 XTX（24GB）。它的 README 明确说 **1M 上下文需要 24GB+（如 XTX）**，所以你有余量。

**② 你的 89.4 无投机不是「已经榨干」**

`NOTES-local.md` §J4 结论是「所有旋钮都已试尽」。但 Arcan 证明**同一张卡的无投机可以到 158.94**。

**差距不在旋钮，在带宽利用率**：你 153 GB/s（17%），它 626.6 GB/s（82%）。

**你笔记 §J2 说「读专家权重只花 25%，75% 在别处」—— Arcan 的剖析证实了这点，但它的「别处」是高效的（Q4FAR8 跑到 101% 裸显存），你的「别处」是低效的。**

**③ 一个必须交叉验证的点**

Arcan 是「Vibecoded」，As 是 6 星。**它的 158.94 需要在你机器上复现才能信。**

建议：**先跑 Arcan，用同一个 prompt 对比你的 136.39**。如果复现，那说明 llama.cpp 这条路的天花板确实在 136 附近；如果不复现，说明 Arcan 的数据有问题。

**这是最快、最便宜的验证** —— 不需要改任何代码。

#### 8.3e.5 Arcan 的带宽技术分解（82% 是怎么做到的）

Arcan 的 256k 剖析（10 ns 硬件时钟）：

| 阶段 | 时间 | 占比 | 带宽 |
|---|---:|---:|---|
| `Q4FAR8`（8× 全局 KV4 扫描 + merge） | 3.21–3.26 ms | 32.5% | 内层扫描 **772 GB/s（101% 裸显存，靠 L3）** |
| `LOOP24`（24× 融合循环尾） | 1.86–1.87 ms | 18.8% | |
| `PLAIN24`（24× 融合非循环尾） | 1.70–1.72 ms | 17.2% | |
| `LOCAL40`（40× 融合 QKV + SWA-1024） | 1.51 ms | 15.2% | `qkv` 1.19 ms（**754 GB/s**） |
| `LM Head + Argmax`（200,058） | 0.64 ms | 6.4% | **761 GB/s（99.6%）** |
| `Global QKV + Near8` | 0.33 ms | 3.3% | |
| `PrepPass` | 0.05 ms | 0.5% | |
| Graph dispatch + WDDM sync + embed0 | ~0.55 ms | 5.6% | |
| **总计（6.17 GB 流量）** | **9.85–9.89 ms** | 100% | **626.6 GB/s（82.0%）** |

**七项技术叠加**：

##### ① 非临时加载 + 保护 Infinity Cache（最关键）

README 原文：

> 128B-coalesced **non-temporal** scale loads into double-buffered LDS (**preserving the 80 MB Infinity Cache for weights**)

**做法**：量化 scale 用 NT 加载（绕过 L2），**故意不让它们占缓存**，把 80 MB Infinity Cache 全留给权重。

**为什么关键**：模型有 **48 次层访问**，会反复读同样的权重。权重留在 L3，第二次访问就是 L3 命中而不是 DRAM。

**这也解释了那个 >100% 的数字**：`Q4FAR8` 内层扫描 **772 GB/s = 101% 裸显存** —— 101% 不是错误，是 L3 承担了一部分流量。

##### ② 双缓冲 LDS

算当前 tile 时预取下一个，隐藏延迟。

##### ③ 256-token 动态 work-stealing tile

页对齐，任务动态分配，避免 CTA 间负载不均。

##### ④ 常驻 168-block 协作尾（persistent kernel）

> Persistent 168-block cooperative tails fuse **`W_o → post-conv → depth_read → Q8 loop controllers → Q8 router → Gate/Up → SiTU → Down → next-layer depth_read`**

**7 个阶段一个常驻 kernel**，跑 24 次。省掉 launch 开销，中间结果不落显存。

##### ⑤ 融合 QKV + attention

> `fused_qkv_global_near_q4_decode`（**126-block**）和 local 的 **84-block** kernel

**刚写进 KV 的数据还在寄存器/LDS 里时，attention 就读它。** 不用绕一圈显存。

##### ⑥ 零拷贝 + GPU 侧 argmax

> zero-copy `hipHostMallocMapped` step input + **on-GPU 200k-vocab argmax** readout（no per-step `graph_input` kernel launch or D2H `hipMemcpyAsync`）

**每步不把 200k 词表的 logits 传回主机**，GPU 上算完 argmax 只传一个 int。

##### ⑦ 按上下文自适应 split

`INKLING_Q4_FAR_SPLITS`：**21**（≤64k）、**42**（≤128k）、**36**（>128k）。按深度换切分数量。

##### 哪些能搬到 llama.cpp

| 技术 | 可移植 | 难度 |
|---|---|---|
| **NT 加载 + 保 Infinity Cache** | ✅ **最有价值** | 中（改 kernel load 修饰符） |
| 融合 QKV + attention | ✅ | 中（加 `match_*`） |
| GPU 侧 argmax（不传 logits） | ✅ | 低（`--backend-sampling` 已有部分） |
| 双缓冲 LDS | ✅ | 中 |
| 动态 work-stealing tile | ✅ | 中 |
| 常驻 7 阶段融合尾 | ❌ 与 ggml 图调度冲突 | 高 |

**最值得研究的是第一条** —— `NOTES-local.md` §1.3 列了 `MUL_MAT bf16` 238 us、`q8_0` 23.5%，但**没有一项提到缓存行为**。

**Arcan 说明：在 RDNA3 上「读多少」和「读得多快」是两件事，中间隔着 80 MB Infinity Cache。**

#### 8.3e.6 迭代状态：**没有在快速迭代**

| 项 | Arcan | 对照 nib |
|---|---|---|
| **提交数** | **2** | 40+ |
| 创建 | 2026-11-25 | — |
| 最后推送 | **2026-11-29**（2 天前） | 2026-12-01（当天） |
| **Issue / PR** | **0 / 0** | 11 / 7 |
| Fork | **0** | 7 |
| Star | 6 | 55 |
| 分支 | 只有 `main` | 多分支 |
| 订阅者 | 1（大概就作者） | — |

**两个 commit 都是巨型 dump**：

| commit | 日期 | 规模 |
|---|---|---|
| `6046da44` 首次发布 | 11-25 | **+24,957 行**，31 文件 |
| `46cdfb99` v0.2.0 | 11-29 | **+19,765 / −3,375**，17 文件 |

**之后 2 天零活动、零 issue、零 fork。**

**含义**：

| | |
|---|---|
| **好消息** | 代码只有 371 KB，全自包含，出问题能自己查 |
| **坏消息** | 崩了没人修；没有社区验证；2 个 commit 意味着**没经过迭代打磨** |
| **配合「Vibecoded with Gemini」** | AI 生成 + 人工，**无第三方审查** |

**对比 nib**：40+ commit、18 个 issue/PR、7 个 fork，社区在报 bug、提 PR（#16 修死锁、#13 修 spill、#18 加 1M）。**nib 是活的，Arcan 是快照。**

**所以怎么用**：

| 用途 | 建议 |
|---|---|
| 想知道「这张卡上限在哪」 | ✅ 可以 |
| 想验证 llama.cpp 是否还有空间 | ✅ 可以 |
| 日常跑推理 | ⚠️ 先跑够久，看会不会崩 |
| 依赖它做长期方案 | ❌ 不建议 |

#### 8.3e.7 KV 量化对比：同一个改动，两边结论相反

##### Arcan 的 KV 量化结构

`kernels/inkling_decode.h:47`：

```c
enum inkling_kv_type {
    INKLING_KV_Q8 = 0,
    INKLING_KV_Q4 = 1,
};
```

**只有两档，但按层类型分开用**：

| 层类型 | 数量 | KV 格式 | 开关 | 默认 |
|---|---|---|---|---|
| **全局 attention** | 8 层 | **Q4 或 Q8**（页式，2048 token/页） | `--kv-type` / `INKLING_KV_TYPE` | q8 |
| **局部 SWA**（window=1024） | 40 层 | **Q8 或 FP16** | `INKLING_LOCAL_Q8` | **1（Q8）** |

**所以不是「能不能开」—— 默认就开着**，连 SWA 层都量化了。

##### Q4 的具体格式（从源码算）

`inkling_decode.hip.cpp:5111-5114`：

```c
constexpr int kv_q4_page_tokens = 2048;
constexpr size_t kv_q4_page_bytes = kv_q4_sc_offset + kv_heads * 2048 * 4 * sizeof(__half);
static_assert(kv_q4_page_bytes == 1179648u && (kv_q4_page_bytes % 4096) == 0);
```

- **4 bit/element，32 元素一块，每块一个 FP16 scale**（对称、无 zero-point，类似 `q4_0`）
- 2048 token 一页 = **1,179,648 字节**（K 或 V 单侧）
- 折算：**8 个全局层合计约 9 KB/token**

**Q8** 同结构：**8 个全局层合计约 17 KB/token**。

**这个数和 `NOTES-local.md` 对上**：

> the 8 global layer applications keep a full F16 cache of **32.8 KB per token**，2 GiB per 65536 tokens（**q8_0: 17.4 KB per token**）

**Arcan Q8 = 17.0 KB/token，你 q8_0 = 17.4 KB/token。基本一致。Q4 就是它的一半。**

##### ⚠ 核心矛盾：q4 KV 在你那儿更慢，在 Arcan 那儿更快

**`NOTES-local.md` 的实测**：

> | KV q4_0 for both K and V at 65536 | **81.12 vs 84.50 tok/s -- reading less is slower** |

**Arcan 的实测**（同一张卡系列、同一模型）：

| 上下文 | Decode q4 | Decode q8 | q4 优势 |
|---|---:|---:|---:|
| 16 | 158.94 | 158.60 | ~0 |
| 32k | **141.81** | 134.78 | **+5%** |
| 64k | **133.72** | 121.58 | **+10%** |
| 128k | **120.32–121.89** | 102.30 | **+19%** |

**上下文越长，q4 优势越大（最多 +19%）。**

##### 为什么结论相反

**因为两者的带宽利用率差 5 倍。**

| | 带宽利用率 | 减 KV 字节的后果 |
|---|---:|---|
| **本机 llama.cpp** | **153 / 909 = 17%** | 不在带宽瓶颈上，**减了也没用**，多一次解压反而亏 |
| **Arcan** | **626.6 / 764.1 = 82%** | 就在带宽墙上，**每省一个字节都是净赚** |

`NOTES-local.md` §1.4 自己解释了本机的情况：

> 时间在 **MoE gather** —— 每层 128 个专家取 8 个，每个从 VRAM 不同位置读

**本机是随机读延迟问题，不是带宽饱和问题。** 所以「读更少」不帮忙。

**Arcan 已经把 MoE 读到 100% 裸显存了**（`Q4FAR8` 772 GB/s = 101%，靠 L3），所以它到了「字节数决定速度」的状态，q4 才有意义。

##### 质量：Arcan 的 q4 几乎无损

> **Parity（32k 对比未改参考实现）**：`kv=q4` **`cos=0.9999901`，`32/32` 精确 token**；`kv=q8` `cos=0.9999991`，`32/32` 精确

**q4 在 32k 上下文 32 个 token 全部精确匹配。** 比预期好 —— 可能因为对称 Q4 + FP16 scale，且只用在全局层。

##### 对本机的三点借鉴

「开 KV 量化」这件事本机已经做了（`-ctk q8_0 -ctv q8_0` / `-ctk q8_0 -ctv q4_0`）。**值得借鉴的是结构**：

| 点 | Arcan | 本机 |
|---|---|---|
| **按层类型分别量化** | 全局 Q4 + 本地 Q8 | 全部统一（SWA 缓存小，影响不大） |
| **K/V 同档** | 一个 `--kv-type` 管 K 和 V | K/V 分开（更灵活） |
| **页式分配** | 2048 token/页，页对齐 | ggml 的 KV 分块 |

**但真正的结论是**：**把带宽利用率从 17% 提到 80%+，比在 17% 上调 KV 量化有价值得多。**

#### 8.3e.8 Arcan 用的什么模型 + 一个必须知道的兼容性问题

##### 主力模型

`Inkling-2-Mini-NVFP4-All.gguf`

| 项 | 值 |
|---|---|
| 大小 | **14.52 GiB**（15,589,536,192 B） |
| SHA-256 | `f661c5b22e4a295fee14ebd0147e7c3a1593a94c7757f6bf7a3029d07ef5636f` |
| MoE 格式 | L0–23 **全 NVFP4** |
| 其他 | Q8_0 的 attention / embedding / LM head |
| KLD vs Q8_0 | **0.00529** |
| Top-1 一致 | 96.98% |

**来源：`degenmeowster/Inkling-2-Mini-Nib-Pack`**（2,781 下载，2026-11-26）——**就是 nib 用的那个包**。

##### ⚠ 关键：llama.cpp 加载不了这些模型

Pack 的兼容性说明：

> All three GGUFs use `GGML_TYPE_NVFP4` (40) with companion `F32` `scale2` tensors (`blk.{i}.ffn_*_exps.scale`) designed for **Nib**'s custom AMD RDNA3/RDNA4 HIP kernels. **Standard upstream llama.cpp does not consume the companion `scale2` tensors out of the box.**

**这意味着「在 llama.cpp 上复现 Arcan 的 158.94」这件事做不了** —— 模型都加载不对。

##### Arcan 测的 5 个量化

| 变体 | 大小 | MoE 格式 | 来源 | 可用性 |
|---|---:|---|---|---|
| **NVFP4-All** | 14.52 GiB | 全 NVFP4 | Nib-Pack | 仅 nib / Arcan |
| NVFP4-23 | 14.99 GiB | L0-22 NVFP4 + L23 Q8_0 | Nib-Pack | 仅 nib / Arcan |
| **UD-Q4_K_M** | 15.47 GiB | NVFP4+Q5_K / NVFP4+Q8_0 | **Unsloth** | llama.cpp ✓ |
| NVFP4（= Mixed） | 16.42 GiB | L0-19 NVFP4 + L20-23 Q8_0 | Nib-Pack | 仅 nib / Arcan |
| IQ4_NL | 16.42 GiB | IQ4_NL + Q8_0 | **ggml-org** | llama.cpp ✓ |

##### 修正上一轮的口径：差距要拆成两部分

§8.3e.4 直接比了「Arcan 158.94 vs 本机 89.4」，但**两者用的模型不同**：

| | 模型 | 非投机 decode |
|---|---:|---:|
| Arcan | 14.52 GiB（NVFP4-All） | **158.94 tok/s**（6.29 ms） |
| 本机 | 16.42 GiB（UD-Q4_K_XL） | **89.4 tok/s**（11.19 ms） |

**拆解**：

```
总差距      = 11.19 / 6.29 = 1.78×（快 78%）
模型大小    = 16.42 / 14.52 = 1.13×（Arcan 少读 13%）
内核效率    = 1.78 / 1.13 = 1.58×（快 58%）
```

**所以 78% 里约 13% 来自更小的模型，58% 来自 kernel 效率。**

**kernel 仍是主因，但不是全部。** 上一轮没做这个区分，这里修正。

##### 最干净的交叉验证方法

想在自己的 llama.cpp 上验证 kernel 差距，**要用两边都能加载的模型**：

**用 `ggml-org` 的 `IQ4_NL`（16.42 GiB）** —— Arcan 测过它 **150.68 tok/s 非投机**，llama.cpp 也能加载。同一模型、同一张卡，比 89.4 vs 150.68 才是纯 kernel 差距。

##### 质量上的一个反直觉事实

| 模型 | 大小 | KLD vs Q8_0 |
|---|---:|---:|
| Nib-Pack NVFP4-All | 14.52 GiB | **0.00529** |
| Nib-Pack NVFP4-Mixed | 16.42 GiB | 0.0033 |
| ggml-org IQ4_NL | 16.42 GiB | 0.0095 |
| **本机 UD-Q4_K_XL** | **16.42 GiB** | **0.0107** |

**同样 16.42 GiB，Nib-Pack 的 KLD 比 UD-Q4_K_XL 低 3 倍。** 代价是只能用 nib / Arcan 加载。

#### 8.3e.9 Nib-Pack 和标准 GGUF 的差别：只多一个张量

> 本节 ①-⑦ 讲**技术差异**（差在哪、怎么在 llama.cpp 上支持），⑧ 讲**作者动机与三档取舍**（为什么造它、你该选哪档、值不值）。

##### 标准部分（完全一致）

**`GGML_TYPE_NVFP4 = 40` 在本仓库就是标准类型**（`ggml/include/ggml.h:259`）：

```c
GGML_TYPE_NVFP4 = 40, // NVFP4 (4 blocks, E4M3 scale)
```

**块结构也和 nib 完全一样**（`ggml/src/ggml-common.h:236-242`）：

```c
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16  // sub-block size for per-group scales
typedef struct {
    uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; // UE4M3 scales (4 bytes, one per 16-element sub-block)
    uint8_t qs[QK_NVFP4/2];           // packed 4-bit E2M1 values (32 bytes)
} block_nvfp4;                        // 36 B / 64 weights
```

nib 的 loader 注释（`src/repack_soa.hip:13`）：

```
//   NVFP4: block_nvfp4 { uint8_t d[4]; uint8_t qs[32]; } (36 B / 64 weights)
```

**逐字节相同。**

##### 唯一区别：多两个 F32 张量

nib 的 loader（`src/gguf_loader.cpp:999-1029`）额外要求：

```cpp
const TensorInfo & tgu_s = require(tensors, p + "ffn_gate_up_exps.scale");
const TensorInfo & tdn_s = require(tensors, p + "ffn_down_exps.scale");
// 形状检查：[N_EXPERT] = [128]
hipMemcpyAsync(L.gate_up_nvfp4.scale2, tgu_s.data, N_EXPERT * sizeof(float), ...);
```

**所以每层多两个张量**：

| 张量名 | 类型 | 形状 | 含义 |
|---|---|---|---|
| `blk.{i}.ffn_gate_up_exps.scale` | F32 | `[128]` | 每个专家一个二级缩放 |
| `blk.{i}.ffn_down_exps.scale` | F32 | `[128]` | 同上 |

##### 反量化公式（两级缩放）

`src/repack_soa.hip:351`：

```cpp
const float w_raw_scale = ue4m3_to_f32(rb[s]) * s2;
```

完整形式：

```
w = ue4m3_to_f32(block_scale) × scale2[expert] × e2m1_value(q)
      └── 每 16 权重一个 ──┘   └── 每专家一个 ──┘
```

`ue4m3_to_f32` 的约定（`repack_soa.hip:242-260`）：

```cpp
// Mirrors ggml_ue4m3_to_fp32: returns raw * 0.5f for the NVFP4 convention.
```

##### 为什么加 scale2

MoE 有 128 个专家，**每个专家的权重幅度可能差几倍**。块级 UE4M3 只有约 ±224 的动态范围（×0.5 约定后）—— 如果某个专家整体幅度很小，4-bit 码值用不满，精度浪费。

**专家级 scale2 先把整体幅度归一化掉**，让块级 4-bit 能用满。

##### 三个格式的对照

| | 标准 `Q4_0` | 标准 `NVFP4`(40) | **Nib-Pack NVFP4** |
|---|---|---|---|
| 块大小 | 32 权重 | 64 权重 | 64 权重 |
| 每块字节 | 18 B | 36 B | 36 B |
| 每权重 | 0.5625 B | 0.5625 B | 0.5625 B |
| scale 类型 | FP16 × 1 | **UE4M3 × 4** | UE4M3 × 4 |
| scale 粒度 | 32 权重 | **16 权重** | 16 权重 |
| **第二级 scale** | ❌ | ❌ | **✅ 每专家 FP32** |
| llama.cpp 兼容 | ✅ | ✅ | **❌** |

**注意**：NVFP4 和 Q4_0 的**每权重字节数完全一样**（0.5625 B）。NVFP4 的优势不在更小，而在 **scale 更细（16 vs 32）+ 更好的动态范围（UE4M3 vs FP16 的指数宽）**。

##### ⚠ 在 llama.cpp 上加载会发生什么

| 步骤 | 结果 |
|---|---|
| 读 `ffn_gate_up_exps.weight`（type 40） | ✅ 能读 |
| 读 `ffn_gate_up_exps.scale`（F32 `[128]`） | ⚠️ llama.cpp 不认识这个额外张量 —— 忽略或当普通 F32 加载 |
| 反量化 | ❌ **少了 `× scale2[expert]` 这一项** |
| 后果 | **每个专家的权重整体偏一个常数因子** |

**这不是「质量略降」，而是输出错误。**（未实测，但从公式看是必然的。）

**所以 Nib-Pack 的三个 GGUF 在本仓库里不可用** —— 想用要么 nib、要么 Arcan，要么自己给 llama.cpp 加 scale2 支持。

##### 让 llama.cpp 支持 Nib-Pack：比预想的简单

**原以为要改 NVFP4 反量化内核。查完代码后发现不用** —— llama.cpp 已经有「每专家一个 F32 scale」的完整机制。

###### ① 数学前提：scale2 可以提到 dot product 外面

NVFP4 的反量化是 `w = ue4m3(d) × e2m1(q)`（`vecdotq.cuh:334-365`）：

```cpp
const float d = ggml_cuda_ue4m3_to_fp32(bq4->d[is]) * __low2float(bq8->ds);
sum += d * float(sumi);
```

**加了 scale2 之后**：`w = ue4m3(d) × scale2[expert] × e2m1(q)`。

因为 `scale2` 对**同一个专家的所有权重都是同一个常数**，可以精确地提到求和外面：

```
Σ (w_i × scale2 × x_i) = scale2 × Σ (w_i × x_i)
```

**所以不需要动任何反量化 kernel** —— 在专家的**输出**上乘一次就行。

###### ② 代码里已经有这个机制

`ggml/src/ggml-cuda/ggml-cuda.cu:2538`：

```cpp
// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat,
        const ggml_tensor * getrows, const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    ...
    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || ...
            || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||      // ← 元素数 == 专家数
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }
    return scale;
}
```

**逐条对上 Nib-Pack 的 scale2**：

| 检查项 | 要求 | Nib-Pack scale2 |
|---|---|---|
| 权重类型 | `NVFP4` 或 `F8_E4M3` | ✅ NVFP4 |
| scale 类型 | `F32` | ✅ F32 |
| 连续 | `ggml_is_contiguous` | ✅ 一维 |
| 元素数 | `== src[0]->ne[2]` | ✅ `[128]` = 专家数 |

**而且这个机制要的图模式**（`RESHAPE → REPEAT → GET_ROWS(ids) → MUL`）正是能表达「每个专家乘自己的 scale」。

`ggml-cuda.cu:2564` 的 `ggml_cuda_mul_mat_q_fusion_matches` 已经把它和 MoE 的 GLU 融合一起处理。

###### ③ 三步改动

**先给结论：整条路只剩「建图」这一步，kernel 全部已就绪。**

| # | 改什么 | 文件 | 难度 |
|---|---|---|---|
| **1** | GGUF 加载时把 `blk.{i}.ffn_{gate_up,down}_exps.scale` 声明成模型张量 | `src/llama-model.cpp` / `src/llama-arch.cpp` | **低** |
| **2** | Inkling 2 的 MoE 图里，`MUL_MAT_ID` 之后加 `reshape → repeat → get_rows(ids) → mul` | `src/models/inkling2.cpp` | **低** |
| **3** | ~~确认定制 kernel 是否兼容~~ | — | ✅ **已实现，见下** |

###### ④ 第 3 步的核实结果：定制 kernel 已经支持

原本担心 Inkling 的 `ink2_moe_f16` 会绕过通用融合。**查了代码，它已经内建支持。**

`ggml/src/ggml-cuda/inkling2-fused.cu`：

```cpp
bool ggml_cuda_ink2_moe_f16_supported(const int device, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst, const ggml_tensor * x_scale, const bool situ) {
    ...
    if (x_scale && (x_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_scale) ||
                    ggml_nelements(x_scale) != n_experts)) {
        return false;
    }
    return true;
}
```

**`x_scale` 就是 per-expert scale，条件正好是 `F32 + 连续 + nelements == n_experts`。**

而 `ggml-cuda.cu:5155` 的匹配器注释直接写明：

```cpp
// MUL_MAT_ID(gate_up) [RESHAPE, REPEAT, GET_ROWS, MUL (per-expert scale)], VIEW(gate),
// then the SITU pattern on the two halves of that projection
```

`ggml_cuda_ink2_match_moe_situ`（`ggml-cuda.cu:5156-5182`）里：

```cpp
const ggml_tensor * gu      = mm;
const ggml_tensor * x_scale = nullptr;
int j = i + 1;
if (i + 5 < cgraph->n_nodes && nd[1]->op == GGML_OP_RESHAPE && nd[2]->op == GGML_OP_REPEAT &&
        nd[3]->op == GGML_OP_GET_ROWS && nd[4]->op == GGML_OP_MUL) {
    x_scale = ggml_cuda_get_mul_mat_id_scale(nd[1], nd[2], nd[3], nd[4], mm);
```

**而且 `ggml_cuda_ink2_match_moe_down` 也有 `x_scale`** —— down 投影同样支持。

**所以整条链是通的**：

```
图里建 4 个节点（RESHAPE/REPEAT/GET_ROWS/MUL）
  → match_moe_situ / match_moe_down 识别并折叠
  → ink2_moe_f16 收到 x_scale
  → kernel 内部对每个专家的输出乘 scale2
```

**唯一要做的是「图里把这 4 个节点建出来」** —— 因为现有模型（UD-Q4_K_XL 等）没有 per-expert scale，所以现在不会建。

**工作量修正：1-2 天，不是 3-5 天。**

###### ⑤ 为什么这条路值得走

| 理由 | 数据 |
|---|---|
| **质量好 3 倍** | Nib-Pack `NVFP4-Mixed` KLD **0.0033** vs 你现在 `UD-Q4_K_XL` **0.0107** |
| **模型更小** | `NVFP4-All` **14.52 GiB** vs 你 16.42 GiB（少读 13%） |
| **kernel 已就绪** | `ink2_moe_f16` 的 `x_scale` 参数已存在，匹配器已写 |
| **数学精确** | scale2 提出去是恒等变换，不引入误差 |
| **验证有参照** | nib 的 `verify_nvfp4_repack`（`repack_soa.hip:314`）可做 bit-exact 对照 |

###### ⑥ 验收方法

```bash
# 1. 加载 Nib-Pack 的 NVFP4-All，确认没有 "unknown tensor" 报错
# 2. 同一个 prompt，对比新老格式的输出 token（应完全一致或极接近）
# 3. 用 llama-perplexity 对比 KLD
#    验收：接近 nib 报告的 0.00529（NVFP4-All）或 0.0033（Mixed）
# 4. 测 decode 速度
#    验收：同尺寸下比 UD-Q4_K_XL 快（因为少读 13%）
```

###### ⑦ 一个更省事的替代方案

**如果只想验证质量提升，不想改代码**：用 `ggml-org` 的 `IQ4_NL`（16.42 GiB，KLD 0.0095）替代你现在的 `UD-Q4_K_XL`（16.42 GiB，KLD 0.0107）。

- 同尺寸，KLD 略好
- **llama.cpp 直接能加载**
- 且 Arcan 测过它 **150.68 tok/s 非投机**，可以直接对比你的 89.4

**这是零改动、一天内能做完的验证**，能先回答「kernel 差距到底有多大」，再决定要不要投入 scale2 的 1-2 天。

##### ⑧ 官方为什么专门造一个 pack 变种（动机 + 三档取舍）

前面讲的是「差在哪」。这里补一个容易漏掉的问题：**标准 GGUF 已经有一堆（ggml-org / unsloth），为什么还要单独做一个 pack？**

###### 先说清一件事：没有独立设计文档

查了三处源头：

| 位置 | 内容 |
|---|---|
| nib `docs/` | **只有**各 GPU 报告（`rx7900xtx/`、`rx7900xt/`、`rx9070xt/`、`rx7800xt/`、`rx9060xt/`）+ `GBENCH_EVAL.md` + BetterBench 数据 + logo。**没有 pack/format 规范文档**（`docs/NIB_PACK_FORMAT.md` 不存在，404） |
| nib `README.md` | 「Weights Setup」小节末尾的 *“Why three NVFP4 tiers + GSQ-RCO?”* 段落 |
| HF model card | 开头的 *“Which Quant Should I Download?”* 段落（由 `degenmeowster` 撰写） |

**所以动机是「顺带解释」而不是「正式设计文档」。** 下面四条是按这两处原文 + 尺寸/KLD 数据整理出来的。

###### 理由一：模型本来是混合精度，通用 GGUF 全都在浪费

Thinking Machines 原始发布就不是单一精度：

| 部分 | 原生精度 |
|---|---|
| `L0..19` MoE 专家 | **NVFP4** |
| `L20..23` MoE 专家 | **MXFP8** |
| attn / embd / LM head / loop controller / norm | BF16 |

上游 `ggml-org` 的 Q8_0 把 `L0..19` **上采样成 8-bit** → 25.91 GiB，**凭空多 9.5 GiB，质量零收益**（README 原话：`+9.5 GiB bloat for zero quality gain`）。

Nib-Pack 不做这一步，直接按原生网格装 —— `NVFP4-Mixed` 就是 16.42 GiB。

###### 理由二（对你最关键）：上游 llama.cpp 根本消费不了它

这不是「顺手优化」，而是**硬理由**。Nib-Pack 用标准 `GGML_TYPE_NVFP4(40)`，但配了伴生 F32 `scale2` 张量。HF card 原文：

> All three GGUFs use `GGML_TYPE_NVFP4 (40)` with companion F32 `scale2` tensors … **Standard upstream llama.cpp does not consume the companion `scale2` tensors out of the box.**

**所以它不能用 ggml-org / unsloth 的现成文件顶替** —— 想要这个精度，就必须专门做一个 pack，并让引擎认 `scale2`。nib 的 kernel 就是按这个布局写的（详见本节 ①-⑦）。

###### 理由三：显存分档是真实需求，不是凑数

三档共用**同一套** Q8_0/F32 的 attn、embd、LM head、loop controller，**只改最后 4 层 MoE 专家转不转 NVFP4**：

| 档 | MoE 布局 | 磁盘（GiB） | KLD | Same Top-1 | 目标卡 |
|---|---|---:|---:|---:|---|
| **NVFP4-Mixed** | `L0-19` NVFP4 / `L20-23` Q8_0 | **16.42** | **0.0033** | 97.46% | 24-48 GB（XTX / R9700 / W7900 / W7800） |
| **NVFP4-23** | `L0-22` NVFP4 / `L23` Q8_0 | 14.99 | 0.00483 | 97.10% | 20 GB（7900 XT：解锁 262k + MTP + 4K Vision + slots 8） |
| **NVFP4-All** | `L0-23` 全 NVFP4 | 14.52 | 0.00529 | 96.98% | 16 GB（9070 XT / 7800 XT / 9060 XT） |

**为什么必须有 -All 档**：16 GB 卡上 Mixed 根本塞不进「262k ctx + MTP + Vision」，只能靠削 MoE 换空间。

**关键结论：三档在同一个 GPU 上速度差异只有 ±1.4%**（HF card 原文）。所以降档纯粹是「拿一点 KLD 换 1.4-1.9 GiB 显存」，**没有速度代价** —— 这让选档变成一个纯粹的显存预算问题，不用在速度和质量之间纠结。

###### 理由四：顺手拿到「同尺寸质量更优」

这条原本大概是副产品，但对你很有用：

| 量化 | 大小 | KLD（vs 8-bit 参照） |
|---|---:|---:|
| **Nib-Pack `NVFP4-All`** | **14.52 GiB** | **0.00529** |
| Nib-Pack `NVFP4-23` | 14.99 GiB | 0.00483 |
| Nib-Pack `NVFP4-Mixed` | 16.42 GiB | **0.0033** |
| `ggml-org` `IQ4_NL` | 16.42 GiB | 0.0095 |
| **`unsloth` `UD-Q4_K_XL`（你现在用的）** | **16.42 GiB** | **0.0107** |
| `ggml-org` `Q8_0`（参照） | 25.91 GiB | 0.0030 |

`NVFP4-All` 比同尺寸通用 4-bit **小 1.90 GiB 且 KLD 低近一半**。这不是量化技巧的功劳，是「别把原生 NVFP4 上采样再压回去」的功劳。

> 交叉对比注意：`ggml-org` 的 KLD 是对 BF16 算的，本 pack 和 unsloth 是对 8-bit 参照算的，unsloth 还用了独立 held-out 集。所以跨行不能直接相减，只能看量级。

###### 对你的两条结论

**结论一：`NVFP4-Mixed` 就是你现在这套的「正解版」。**

你跑的是 `UD-Q4_K_XL`，16.42 GiB / KLD **0.0107**；`NVFP4-Mixed` 同样 16.42 GiB / KLD **0.0033** —— **同尺寸好 3.2 倍**。

**这修正了 §8.3e.11 A 组第 1 项的价值判断**：它不只是「模型小 13% 省带宽」，而是**质量与速度同时收益的唯一一项**。原先把 A1 当纯粹的带宽项，低估了。

> ⚠ **但这条的前提在 2026-12-01 被打掉一半**：你现有的文件**类型布局已经和 `Mixed` 一致**（L0-19 NVFP4 + L20-23 Q8_0），所以 KLD 差 3 倍的来源只能是 `scale2` 的有无。先跑 ⑨ 的判定命令，再决定 A1 的工期。

**结论二：你 24 GB 该选 `Mixed`，但 `-23` 值得作为备选。**

- 你现在 `-c 32768`，全吃下后推算能到 ~150k（§8.3e.11）
- `Mixed` 16.42 GiB 装 262k `q8_0` KV + MTP + Vision 在 XTX 上是官方验证配置（22.18-23.08 GiB）
- 若要极限上下文（nib 用满 262,848），`-23` 省 1.43 GiB ≈ 多换 ~15-20k KV 空间，代价是 KLD 0.0033→0.00483

**结论三：`scale2` 是所有选项的前置条件，但接口已经就位。**

我原先以为要「从零加一条量化路径」，核实后发现 `ggml_cuda_get_mul_mat_id_scale`（`ggml-cuda.cu:2538`）和 `ggml_cuda_ink2_match_moe_situ`（`ggml-cuda.cu:5156-5182`）**已经支持 per-expert F32 scale 并会传给融合 kernel**，条件只是 `F32 + 连续 + nelements == n_experts`。

也就是说**座位已经有了，缺的只是 loader 把 `scale2` 读进来、图里把 4 个节点建出来**（本节 ③ 的三步改动，1-2 天）。

**结论四：先花一天验证，再决定要不要投 1-2 天。**

§8.3e.9 ⑦ 的方案（换 `IQ4_NL`，零改动）能先回答「kernel 差距有多大」；但它 KLD 0.0095 只比你现在好 1 档，**回答不了「scale2 值不值」**。所以两件事要分开做：

| 目的 | 做法 | 成本 |
|---|---|---|
| 摸 kernel 差距 | 换 `IQ4_NL`（llama.cpp 直接能装） | 半天 |
| 摸 scale2 价值 | 改 loader + 建图（本节 ③） | 1-2 天 |
| 摸 `-23` vs `Mixed` | 两个都下，各跑一次 decode + KLD | 半天（+14 GB 下载） |

##### ⑨ 修正：「我们已经在 KLD 0.0033 一侧」这个推断缺一步（2026-12-02）

上面结论一推出「`Mixed` 是你这套的正解版」，理由是「同尺寸 16.42 GiB，KLD 好 3.2 倍」。

**但 2026-12-01 的实测把这条的前提打掉了。** 逐张量数 `Inkling-2-Mini-UD-Q4_K_XL-old.gguf` 的类型：

| 层 | 专家张量类型 |
|---|---|
| 0–19（20 层） | **NVFP4** |
| 20–23（4 层） | **Q8_0** |
| 全模型合计 | NVFP4 40 张、Q8_0 154 张、F32 508 张、BF16 32 张 |

**这正是 `NVFP4-Mixed` 的定义**（`L0–19` NVFP4 + `L20–23` Q8_0，16.42 GiB）。于是文档第 9 步得出：

> 所以「KLD 0.0107 → 0.0033」是**换到 NVFP4-Mixed 前后**的对比，我们已经在 0.0033 那一侧。

**这个推理有一个漏洞：类型布局相同 ≠ 数值相同。**

`unsloth` 的 `UD-Q4_K_XL` 和 `Nib-Pack` 的 `NVFP4-Mixed`：

| | 布局 | 尺寸 | KLD |
|---|---|---|---:|
| `Nib-Pack` `NVFP4-Mixed` | L0-19 NVFP4 / L20-23 Q8_0 | 16.42 GiB | **0.0033** |
| `unsloth` `UD-Q4_K_XL` | L0-19 NVFP4 / L20-23 Q8_0 | 16.42 GiB | **0.0107** |

**同一个布局、同一个尺寸，KLD 差 3.2 倍。** 既然布局和尺寸都解释不了，差异只能来自**张量本身**。而两者的唯一结构性差异就是本节 ①-⑦ 反复讲的那个：**`scale2`（per-expert F32 `ffn_gate_up_exps.scale` / `ffn_down_exps.scale`）在不在**。

所以更可能的结论是：**你现在的文件类型像 `Mixed`，但少了 `scale2`，KLD 大概率还在 0.0107 那一侧。**

###### 一条命令可以定案

`scale2` 是 GGUF 里的普通张量，读头部就能看到，不需要加载权重：

```bash
python 11_tmp/_inkling2_compare/check_gguf_scale2.py <path-to-UD-Q4_K_XL-old.gguf>
```

脚本只读 GGUF 的 metadata + 张量信息表（纯标准库，不需要 `gguf` 包，16 GiB 文件也是秒级），输出类型直方图、所有名字含 `.scale` 的张量、每层专家类型，最后判定有没有 `*exps.scale`。

###### 两种结果对应两种行动

| 判定 | 含义 | A1 项怎么办 |
|---|---|---|
| **缺 `*exps.scale`** | 类型像 `Mixed` 但没有二级缩放 → KLD 仍在 0.0107 侧 | **仍值得做（1-2 天）**：这是唯一「质量 + 速度同时收益」的项，KLD 0.0107→0.0033 会通过接受率传导到 `L` |
| **有 `*exps.scale`** | 已经是完整的 `Mixed` 等价物 | **降级**：A1 只剩「换 `-All` 档省 1.90 GiB 权重读取」，是纯带宽项，约 9% |

**这个判定会改变 A 组的排序**，所以在没跑这条命令之前，不要按「A1 有 3 倍质量收益」去排工期。

###### 一个附带的间接线索

`Nib-Pack` 的 HF card 明确写过：

> Standard upstream llama.cpp does not consume the companion `scale2` tensors out of the box.

而 `unsloth` 的 GGUF 是给上游 llama.cpp 产出的。如果 `unsloth` 也带 `scale2` 而不被消费，那 llama.cpp 用户早就会抱怨输出错误——但没听说过这类报告。所以**先验判断偏向「缺 `scale2`」**，但仍需实测确认。

#### 8.3e.10 那 78% 差距怎么拿：三块拆解与可拿性

§8.3e.8 把 1.78× 拆成「模型 13% + kernel 58%」，但**没把 kernel 那 58% 拆开**。这里用两边的 profile 对齐。

##### 你的 10,589 us（`NOTES-local.md` §1.3）

| 类别 | 时间 | 占比 |
|---|---:|---:|
| **主计算** | | |
| MoE 专家（nvfp4 ×4） | 2,596 us | 24.5% |
| FUSED MUL_MAT ×5 q8_0 | 1,336 us | 12.6% |
| MUL_MAT q8_0 | 1,154 us | 10.9% |
| Attention 本体（FA） | 478 us | 4.5% |
| MUL_MAT_ID q8_0 | 354 us | 3.3% |
| MUL_MAT bf16 | 238 us | 2.2% |
| *小计* | **6,156 us** | **58.1%** |
| **其他** | | |
| 布局拷贝（CONCAT 组） | ~2,100 us | ~19.8% |
| RMS/norm | 463 us | 4.4% |
| PAD ×9 | 283 us | 2.7% |
| 未列 | ~1,587 us | ~15.0% |
| *小计* | **~4,433 us** | **41.9%** |

##### Arcan 的 6.29 ms（按 256k 剖析推算到短上下文）

| 阶段 | 时间 | 说明 |
|---|---:|---|
| `LOOP24` | 1.86 ms | W_o + ffn + loop ctrl + router + Gate/Up + Down |
| `PLAIN24` | 1.70 ms | 同上（非循环层） |
| `LOCAL40` | 1.51 ms | QKV + SWA attention |
| `LM Head + Argmax` | 0.64 ms | |
| `Global QKV + Near8` | 0.33 ms | |
| *主计算小计* | **6.04 ms** | |
| `PrepPass` | 0.05 ms | |
| dispatch gaps + WDDM + embed0 | 0.55 ms | **唯一的结构性开销** |
| *其他小计* | **0.60 ms** | |
| 推算合计 | ~6.64 ms | 实报 6.29 |

##### 关键对比：非主计算的占比

| | 主计算 | **其他** |
|---|---:|---:|
| **本机 llama.cpp** | 6,156 us（**58.1%**） | **~4,433 us（41.9%）** |
| **Arcan** | 6.04 ms（**90.5%**） | **0.60 ms（9.5%）** |

**本机 token 里有 41.9% 不在主计算上；Arcan 只有 9.5%。**

**⚠ 但这 41.9% 不是纯开销**：`NOTES-local.md` §1.6 明确说 CONCAT 组里包含 depth attention 的真实计算，且拆不出来（试过 `concat+rms` 反而慢 25%）。所以这个分类是**近似的**，不是可回收量。

##### 三块拆解与可拿性

| 块 | 倍数 | 具体内容 | 代价 |
|---|---:|---|---|
| **① 模型更小** | **1.13×** | 换 Nib-Pack：14.52 GiB vs 16.42 GiB | **低**（需 scale2，1-2 天） |
| **② 结构开销** | **~1.35×** | 把 41.9% 的「其他」压到 Arcan 的 9.5% | **很高**（数月） |
| **③ kernel 效率** | **~1.16×** | NT 加载 + 保 Infinity Cache + SoA + 寄存器 | **中-高**（数周） |

**验算**：`1.13 × 1.35 × 1.16 = 1.77 ≈ 1.78` ✓

##### ⚠ 重要区分：没有「架构上做不到」，只有「代价」

**这里必须说清一个容易误读的点**：② 不是 ggml 的架构限制，是**工作量**。

ggml **允许**加新的 `GGML_OP_*`，也允许一个自定义 op 内部做任意事情 —— 包括跨阶段、带 grid sync 的单体 kernel。技术上没有任何东西阻止你把 `LOOP24` 那种 kernel 塞进 llama.cpp。

**真正的成本是这四项固定开销**（每做一次都要付）：

| 成本项 | 说明 |
|---|---|
| **1. 匹配器** | 写一个 `match_*` 认出这段图模式（你的 fork 已有 `match_gate` / `match_mix` / 四个 sconv matcher 可参考） |
| **2. kernel** | 覆盖所有形状（不同 batch / 上下文长度 / 量化类型） |
| **3. 双处一致** | `graph_optimize and compute ask the same question`（见 `ggml_cuda_ink2_moe_f16_supported` 的注释） |
| **4. bit-exact 验证** | 每个新融合都要证明数值不变 |

**所以准确的说法是**：

| 错误说法 | 正确说法 |
|---|---|
| 「ggml 做不到单体 kernel」 | **能做到，但要付上面四项成本** |
| 「拿不到 35%」 | **能拿，只是性价比下降** |
| 「架构限制」 | **工程成本 + 维护成本** |

##### 但有两项是**真的**非技术约束

| 约束 | 性质 |
|---|---|
| **上游跟踪** | 一旦替换掉足够多的图路径，就无法 merge `ggml-org/llama.cpp` 的更新 —— 而 §9.5.4 证明上游合并的正是同一套 `GGML_CUDA_INK2_*` 融合 |
| **边际收益递减**（已实测） | `NOTES-local.md` §1.6：`concat+rms` 融合让 decode **慢 25%** —— 把 12 节点融合打碎成 2 节点 + 其余。**这不是「做不到」，是「做了更差」** |

**第二条是纯技术结论，但它是「收益为负」，不是「不可能」。**

##### ② 具体要做什么（如果真要做）

把 decode 路径从「每 op 一次执行」换成「整段一个常驻 kernel」：

- 写一个覆盖 7 个阶段、24 次迭代、内部 grid sync 的 kernel
- 新加一个 `GGML_OP_INK2_TAIL` 之类的 op
- 写匹配器识别那 7 个阶段
- 改图构造，让中间张量以节点形式存在（匹配器才能看见）
- bit-exact 验证

**工作量：2-4 个月**（不是「不可能」）。

**收益：理论 1.35×，实测未知**（考虑到 §1.6 的递减，可能只有 1.15-1.25×）。

##### ③ 部分能拿的部分

| 技术 | 预期 | 难度 | 依据 |
|---|---|---|---|
| **NT 加载 + 保 Infinity Cache** | 未知，可能 5-10% | 中（改 kernel load 修饰符） | §8.3e.5 ① |
| SoA 重排 | 未知 | 中 | §4.3 |
| 寄存器 150-165 → 112-140 | 未知 | 中（§1.9 已测出差距） | §1.9 |

**这三项都是「改现有 kernel」，不是「重建框架」** —— 可做，但收益要先测。

##### 现实目标

| 阶段 | 累计 tok/s | 说明 |
|---|---:|---|
| 现在 | **89.4** | |
| + ① 模型（1.13×） | **101** | 1-2 天，确定 |
| + ③ kernel（乐观 +15%） | **116** | 数周，未验证 |
| + ② 结构（部分，如 §3.1 mix_rows） | **~125** | 数周-数月 |
| **Arcan 同等条件** | **~142** | 6.29 ms × 1.13（模型对齐后） |

**所以：按「可接受的成本」算能到 ~125，是 Arcan 的 88%。剩下 12% 不是拿不到，是**要多花 2-4 个月**。**

**78% 里 55-60% 是低成本的，剩下 20% 要付「自己写单体 kernel」的代价 —— 不是架构不允许。**

##### 一句话总结

**直觉对，但位置要挪**：

- 不是「launch 开销」让你慢（那只有 ~10%，§8.3e.11）
- 是「**约一半时间不在主计算上**」让你慢
- 而这部分在 ggml 里**已经被融合到接近极限** —— 再往下**能做的，只是代价高**

**模型（13%）+ kernel 调优（16%）是低成本的；结构（35%）是能拿的，但要 2-4 个月。**

#### 8.3e.11 可吸收项全清单：21 项，0 项受架构限制

前面 §8.3e.10 的「三块」只覆盖了成本侧。**完整清单有 21 项，全部技术上可吸收，没有一项受架构限制。**

> **2026-12-01 实测后本清单已大改**：第 15/16/18 项被实测否决或降级，新增第 21 项（slot-major MoE）。下面每项都带了实测状态列，**先看状态列再排工期**。

##### A. 加载/格式层（3 项）

| # | 项 | 来源 | 影响 | 工作量 |
|---|---|---|---|---|
| 1 | **Nib-Pack `scale2`**（per-expert F32） | nib pack | 模型更小 + **KLD 3×** | 1-2 天 |
| 2 | **SoA 重排**专家权重 | **nib** | 带宽 | 2-4 天 |
| 3 | 混合 KV（全局 Q4 / 本地 Q8） | **Nibble / Arcan** | 长上下文显存 | 2-3 天 |

> **A1 是唯一「质量与速度同时收益」的项**（§8.3e.9 ⑧）。同尺寸 16.42 GiB 下 KLD **0.0107 → 0.0033**，同时可选 `-All` 档再省 1.90 GiB 权重读取。原本按纯带宽项估它只值 9%，实际它还会通过**提高接受率**间接放大 `L`（§8.3e.11 的 `L` 敏感度最高）。
>
> 三档均可选，**速度差 ±1.4%（官方数据）**，所以选档只看显存预算：24 GB XTX → `Mixed`（262k + MTP + Vision 已验证）；要极限上下文 → `-23`（省 1.43 GiB）。

##### B. kernel 层（7 项）

| # | 项 | 来源 | 影响 | 工作量 |
|---|---|---|---|---|
| 4 | **NT 加载 + 保 Infinity Cache** | **Arcan** | 带宽（最大单项） | 2-5 天 |
| 5 | **融合 QKV + attention**（126/84 block） | **Arcan** | launch + 缓存局部性 | 1 周 |
| 6 | **寄存器 150-165 → 112-140** | **nib** | occupancy | 1-2 周（反复） |
| 7 | 双缓冲 LDS | Arcan | 延迟隐藏 | 2-3 天 |
| 8 | 页对齐 + 动态 work-stealing tile | Arcan | 负载均衡 | 3-5 天 |
| 9 | split-K skinny GEMM（小 n 投影） | 3090-turbo | `2304×384` 的 50% roofline | 3-5 天 |
| 10 | WGP 感知共驻留守卫 | **nib** | 稳定性 | 2-3 天 |

##### C. 运行时/调度层（4 项）

| # | 项 | 来源 | 影响 | 工作量 |
|---|---|---|---|---|
| 11 | **零拷贝 host-mapped step input** | Arcan | 省每次 D2H | 1-2 天 |
| 12 | **GPU 侧 argmax**（不传 logits） | Arcan | 省 200k×4B/step | 1-2 天 |
| 13 | 按上下文自适应 split（21/42/36） | Arcan | 长上下文 | 1 天 |
| 14 | **`SPEC_SCHED` 按 batch 定投机宽度** | 3090 | 并发时不亏 | 1-2 天 |

##### D. 草稿层（6 项）

| # | 项 | 来源 | 影响 | 工作量 | 实测状态（2026-12-01） |
|---|---|---|---|---|---|
| 15 | **hot31k 降维 drafter** | cubiculum | `T_draft` −25% | 30 分钟 | ❌ **不可用**：`joint_proj` 期望 2816×768，文件是 5120×768（DSV4 backbone 布局） |
| 16 | probabilistic 无损采样 | nib/Intel/3090 | `L` | 10 分钟 | ❌ **负收益 −48.5%**：接受率 36.3→51.3%，但 `all_outputs` 强制全位置出 logits |
| 17 | **DFlash2 drafter** | incoai | `L` | 半天 | ✅ **已是默认**（`-ub 1536`），计数 prompt 155-168 tok/s、accept 78.9% |
| 18 | 五种 ngram + 参数 | llama.cpp | `T_draft`/`L` | 半天 | ⚠ **合成 +7.9%，真实任务输出为空**：`ngram-mod` + `n_min=0` 在 `bench_spec.py` 的 256-token 上有效，但真实任务（思考模式）`content` 恒为空 |
| 19 | 自适应阈值（Intel 的 0.75 思路） | Intel | `L` | 2-3 天 | — 未做。DFlash2 无 confidence head（`dspark.cpp:259`），缺信号 |
| 21 | **slot-major MoE**（新增） | **Strata** | **让 `n_max` 右移** | 3-5 天 | 待做。见下方说明 |

##### 第 21 项为什么重要：`n_max` 最优值是 3，而这不是模型的上限

2026-12-01 扫完 `n_max` 1-6（`INK_TEMP=0.6`，三个 prompt 各 256 token）：

| n_max | 合计 tok/s | 接受率 |
|---:|---:|---:|
| 1 | 251.0 | 57.4% |
| 2 | 271.9 | 55.9% |
| **3** | **280.0** | 50.4% |
| 4 | 275.4 | 42.2% |
| 5（旧默认） | 256.5 | 42.5% |
| 6 | 245.1 | 30.9% |

**吞吐在 3 处见顶，之后单调下降。** 而 `Strata` 在同一族的 drafter（block size 也是 8）上，最优值是 **8**。

同一个模型、同一个 block size，为什么最优点差 2.7 倍？Strata 的 LIMITS 里有一句话解释了：

> the expert sidecars are read **per routed row**, so **8 rows buy only a 1.2× discount**

这句话他们当局限讲，但反过来读是：**他们做到了「9 行只贵 1.2×」**，所以加宽草稿几乎免费。而你的曲线（3→6 单调掉）说明你的 verify 成本随 `n_max` **接近线性增长**。

差额就在 **slot-major MoE + `MV_NW=6`**：把同一 step 的 9 行按 slot 排布，让它们共享**一次**专家权重读，而不是每行各读一遍。

**推论：第 21 项不是「L2 局部性小优化」，而是「加宽投机的前置条件」。** 现在 8 不行，不是因为 8 不好，是因为 verify 太贵。

###### 但要先满足一个前提：单 token 接受率

加宽的收益是 `1 + n_max × p`。按你的真实任务数据：

| 场景 | 单 token 接受率 | `n_max=3` 产出 | `n_max=8` 产出（假设 verify 不涨价） | 倍数 |
|---|---:|---:|---:|---:|
| code | 53% | 2.59 | 5.24 | 2.0× |
| prose | 37.6% | 2.13 | 4.01 | 1.9× |
| 中文 | 25.3% | 1.76 | 3.02 | 1.7× |

所以只要 verify 真能做到次线性，第 21 项在**所有场景**都有约 2× 的理论空间。这个上限比清单里任何一项都高——但成立条件有两个：**slot-major MoE 真的做到 1.2× 摊薄**（要实测），**且 `n_max=8` 时不撑爆显存/scratch**（Strata 在 640K 时已经撞到了这个）。

##### E. 单体 kernel（1 项）—— 代价最高但**并非不可能**

| # | 项 | 来源 | 影响 | 工作量 |
|---|---|---|---|---|
| 20 | `LOOP24` / `PLAIN24` 单体常驻 kernel（7 阶段 × 24 次，内部 grid sync） | **Arcan** | 那 35% 的结构开销 | **2-4 个月** |

**做法**：新增一个 `GGML_OP_INK2_TAIL`、写匹配器认那 7 个阶段、改图构造让中间张量成为节点、bit-exact 验证。

**ggml 允许自定义 op** —— 技术上没有障碍。

##### 真正的约束只有两条（都不是架构）

| 约束 | 性质 |
|---|---|
| **上游跟踪** | 替换足够多图路径后无法 merge `ggml-org` 的更新 |
| **边际收益递减**（已实测） | §1.6：`concat+rms` 融合让 decode **慢 25%** —— 是「做了更差」，不是「做不到」 |

**第 20 项的风险不是「能不能」，是「做完可能只有 1.15-1.25× 而不是 1.35×」。**

##### 排序建议（按 2026-12-01 实测重排）

| 序 | 项 | 成本 | 预期 | 状态 |
|---|---|---|---|---|
| 1 | **`temp 0.6` + `n_max=3`** | **10 分钟** | 合成 +20.5% / +9.2%；真实任务 code 96.4、prose 79.2、中文 67.2 | ✅ 已做 |
| ~~2~~ | ~~probabilistic 采样（16）~~ | — | ❌ **−48.5%** | 已否决 |
| ~~3~~ | ~~hot31k drafter（15）~~ | — | ❌ 形状不匹配 | 已否决 |
| 4 | ngram（18） | 半天 | ⚠ 仅短输出有效，真实任务输出为空 | 半否决 |
| 5 | **slot-major MoE（21）** | 3-5 天 | **解锁 `n_max` 8，理论上限 2×** | **待做** |
| 6 | scale2 / Nib-Pack（1） | 1-2 天 | **待 §8.3e.9 ⑨ 判定**，可能是 3× 质量或只剩 9% 带宽 | 待判定 |
| 7 | 零拷贝 + GPU argmax（11/12） | 2-4 天 | 小但确定 | — |
| 8 | NT + Infinity Cache（4） | 2-5 天 | 带宽，最大单项 | — |
| 9 | 融合 QKV+attention（5） | 1 周 | launch + 局部性 | — |
| 10 | 寄存器调优（6） | 1-2 周 | occupancy | — |
| … | 单体 kernel（20） | 2-4 个月 | 最后再做，且要先测边际收益 | — |

**前 2 项已经做完，加起来 10 分钟。** 原本排在首位的两项（probabilistic、hot31k）已实测否决，这就是为什么这份清单必须带状态列——**没实测过的「10 分钟高收益」项，很可能一个都拿不到。**

> **另有一批新项来自 `Strata`，不在本表的 21 项编号内**，见 §8.3e.13（GQA-shared decode / device-only verify / `INT4_DENSE_MULTI` / int4 KV / INT4 head sidecar / DPP warp reduce）。那些是外部引擎的实测项，与本表互补而非重复。

**一个提醒（2026-12-01 更新）**：现在 `L` 已经是 **4.85**（accept 78.9%），远高于本文早先假设的 2.61/3.4。所以「靠草稿层再拉 `L`」的空间，比下面资源画像表假设的小得多——**那张表的基线是 136.39，而你现在 155-168，绝对数要整体上移看。**

真正还没动过的两大块是 **第 21 项（slot-major MoE，解锁 `n_max`）** 和 **kernel 层（B 组 7 项）**，其余都是小项。

##### 全吃下后的资源画像（推算）

**⚠ 以下都是推算，误差很大**，尤其 tok/s —— 它强烈依赖 `L` 能升到多少。

**用 `tok/s = (1+L)/(T_draft + T_verify)` 推**（⚠ **原表基于 2026-11-27 的旧基线**：`L=2.61`、`T_draft≈4.0 ms`、`T_verify≈22.5 ms` → 136.39。当前基线已是 **`L=4.85`、155-168 tok/s**，所以下表整体偏保守，读的时候把每一格往上抬约 15-20%）：

| 情景 | L | T_draft | T_verify | **tok/s** |
|---|---:|---:|---:|---:|
| **现在** | 2.61 | 4.0 | 22.5 | **136** |
| **只做草稿层**（15-19，1 天） | 3.2 | 3.0 | 22.5 | **165** |
| + 模型（1，1-2 天） | 3.4 | 3.0 | 20.7 | **186** |
| + kernel（4-10，3-6 周） | 3.4 | 3.0 | 18.0 | **210** |
| + 单体 kernel（20，2-4 月） | 3.4 | 2.5 | 15.5 | **244** |

**保守版**（`L` 只到 3.0、kernel 收益打对折）：157 → 167 → 182 → **202**

**区间 165–245，最可能 180–210。**

**最大不确定性是 `L`** —— 从 2.61 到 3.4 这一项就贡献 +20% 以上，而它取决于三个无法预判的东西：

1. probabilistic 采样在本场景能提多少
2. 换 Nib-Pack 后（KLD 0.0107 → 0.0033）接受率能升多少
3. 温度能否降

##### 显存：净**减少**约 2 GiB

| # | 项 | VRAM 变化 |
|---|---|---:|
| 1 | **模型 UD-Q4_K_XL → NVFP4-All** | **−1.90 GiB**（选 `-23` 则 −1.43；`Mixed` 同尺寸 ±0 但 KLD 3× 优） |
| 15 | **hot31k 降维 drafter** | **−约 0.17 GiB**（421 → ~250 MiB） |
| 17 | DFlash2（若改用） | −0.14 GiB（687 → 549 MiB） |
| 2 | SoA 重排 | ≈0（同字节，换布局；加载期需临时 staging） |
| 4-8 | NT / 融合 / 寄存器 / LDS / tile | 0 或微减（LDS 在片上） |
| 9 | split-K GEMM | +少量 partial buffer |
| 11 | 零拷贝 host-mapped | −device staging（转去 host） |
| 18 | ngram-mod 表 | +32-64 MB（在 **host**，不占显存） |
| 20 | 单体 kernel | −中间 buffer，+scratch，净零到小减 |

**净：−2.0 ~ −2.2 GiB**

**副作用值得注意**：现在 `-c 32768` 约用 18.9 GiB，余 ~5 GiB。**多出 2 GiB 后，在 q8_0（17.4 KB/token）下可多开约 12 万 token**：

```
-c 32768  →  可开到 ~150k
```

**所以这 21 项不只是提速，还换上下文空间。**

##### 内存：+50 到 100 MB

| 项 | RAM 变化 |
|---|---:|
| ngram-mod 表（4M 槽） | **+32-64 MB** |
| 零拷贝 pinned host buffer | +几 KB |
| SoA 加载期 staging | 临时 ~100 MB（加载后释放） |
| GPU argmax | −（不再需要 host logits buffer） |
| 模型文件 mmap | 不变（14.52 GiB 走 page cache，不计 RSS） |

**稳态 RSS：+50 到 100 MB。**

##### CPU：基本持平，略降

graph 捕获后 CPU 每步占比已经很小（§8.3e.12 ①）。

| 项 | CPU 影响 |
|---|---|
| GPU 侧 argmax（12） | **−**（省 200k float 的 D2H + host argmax） |
| 零拷贝 step input（11） | **−**（省一次 memcpy） |
| 更少 launch（20） | **−** |
| **probabilistic 采样（16）** | **+**（拒绝采样在 host） |
| **ngram 哈希查找（18）** | **+**（每轮几次查表） |

**净：持平到略降。**

**但有一条要单独说**：`probabilistic` 会强制 `all_outputs`（§2.1）→ **多算 logits**，那是 **GPU 侧 +**，不是 CPU。

##### 一个必须提的硬限制：单体 kernel 的 block 数

第 20 项需要 **grid sync**，要求整个 grid 能驻留在一波里。

**Arcan 用 168 blocks 就是 96 CU 的驻留上限。** 本机也是 96 CU，同样约束。

**含义**：单体 kernel 的 block 数卡死在 ~168-192，**不能靠加 block 扩容** —— 它靠「每 block 干更多活」，不是「更多 block」。

##### 汇总

| | 现在 | 全吃下 | 变化 |
|---|---:|---:|---|
| **tok/s** | 136 | **180-210**（乐观 245） | +32% ~ +54% |
| **显存** | ~18.9 GiB | **~16.8 GiB** | **−2.1 GiB** |
| **可用上下文** | 32,768 | **~150k** | +4.6× |
| **稳态 RAM** | — | +50-100 MB | 略增 |
| **CPU** | — | 持平略降 | — |

**最划算的路径**：前 5 项（草稿层 4 项 + 模型）**2-3 天** → **165-186**，同时显存 −2 GiB。

##### 推算的误差来源

| 不确定项 | 影响 |
|---|---|
| **`T_verify` 里带宽占比**（假设 60%） | 若实际 40%，模型+kernel 收益砍半 |
| **`L` 的实际上限** | ±15% 吞吐 |
| **`T_draft` 现值**（估 4 ms） | 影响 hot31k 的收益 |
| **§1.6 的边际递减是否重现** | 可能让 kernel 项大打折扣 |

**前三项半天能测出来** —— 换一个东西，跑有投机/无投机两次，看比值。

#### 8.3e.12 框架损耗的另一面：三类拆分与 10% 量级

「llama.cpp 摆脱不了通用框架的损耗」这个判断要拆成三类看，量级差很多。

##### ① CPU 派发开销 —— 已被 graph 吃掉

`NOTES-local.md` §1.5：`GGML_CUDA_DISABLE_GRAPHS=1` → 80.24 vs 88.28 tok/s（**graphs 值 9%**）。开 graph 后 CPU 基本不参与。

##### ② GPU 侧 launch gap —— 真实，但只占 ~10%

| | 每 token launch 数 |
|---|---:|
| **本机 llama.cpp** | **1,213** |
| nib | 288–452 |
| **Arcan** | **约 7–10**（7 个阶段 + 内部 grid sync） |

**Arcan 自己的开销**（256k）：dispatch gaps + WDDM + embed0 = **0.55 ms = 5.6%**。它只有 7 次 launch 还有 0.55 ms，说明这主要是 WDDM/驱动同步，不是 launch。

**本机估算**：1,213 × 每次 1–2 μs ≈ **1.2–2.4 ms**，占 11.19 ms 的 **11–21%**。

**但有一个反证**（`NOTES-local.md` §J10）：`-b 8192 -ub 2048` 只从 134.87 → 136.39（**+1.1%**）。**如果 launch gap 真占 11–21%，加大 batch 应该远不止 +1.1%。**

**所以实际占比更接近 10%，不是 20%。**

##### ③ 每 kernel 的带宽效率 —— 与框架无关

本机：153 GB/s（**17%** of 909）。Arcan：626.6 GB/s（**82%** of 764.1）。

**这是 kernel 质量，不是框架损耗。**

##### 一个反证据：固定成本已持平

`NOTES-local.md` §J1：

> **固定成本两家几乎一样（11.45 vs 11.7 ms）** —— 「llama.cpp 靠 launch 融合领先」的猜测被否定

那是 llama.cpp vs Strata（自建引擎）在深度 0 的对比。**如果框架损耗是决定性的，llama.cpp 的固定成本不该和自建引擎持平。**

##### 结论

| 说法 | 评估 |
|---|---|
| 「摆脱不了通用框架的损耗」 | **对** —— 但量级约 10%，不是 2 倍 |
| 「所以 llama.cpp 追不上」 | **不对** —— 剩下 60–80% 在 kernel 效率，可以逐 kernel 追 |
| 「最终有天花板」 | **对** —— 天花板约 **Arcan 的 0.85–0.9 倍**，不是 0.5 倍 |

**框架的代价不只是「每次跑的损耗」，更是「每次融合都要写 matcher + 图适配 + bit-exact 验证」的开发成本。** Arcan 的图是手写的，不需要「识别」。

### 8.4 Drafter 生态全景（2026-12-01 搜索）

HuggingFace 上已有**几十个** Inkling 2 Mini drafter 变体。按格式和可用性分类。

#### 8.4.1 上游原始 drafter

| 仓库 | 说明 | 下载 |
|---|---|---|
| **`incoai/Inkling-2-Mini-DFlash2`** | **DFlash2 官方原始**（safetensors） | 12,940 |
| `thinkingmachines/Inkling-2-Mini` 的 `mtp.safetensors` | **DSpark 官方原始**（随模型发布） | — |

**`incoai/splash`** 是 DFlash2 的作者（3,096★ 的 Apple Silicon 引擎）。

#### 8.4.2 GGUF 格式（可直接进 llama.cpp）⭐ 最相关

| 仓库 | 变体 | 说明 | 下载 |
|---|---|---|---|
| **`maternion/Inkling-2-Mini-DFlash2-GGUF`** | BF16 / Q4_K_M / Q5_K_M / Q6_K / Q8_0 | **DFlash2 五档量化**，`NOTES-local.md` 提到的就是这份 | **5,451** |
| `ufrik/Inkling-2-Mini-Dflash2-GGUF` | 同上（疑似镜像） | | 1,631 |
| `na0x2c6/Inkling-2-Mini-DFlash2-GGUF` | — | | 1,208 |
| `ethanwtodd/Inkling-2-Mini-DFlash2-Q8_0-GGUF` | Q8_0 单档 | | 485 |
| `gufo-org/Inkling-2-Mini-DFlash2-GGUF` | — | | 471 |
| **`cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF`** | Q8_0，**降维 31,740 词表** | **§2.0 的主角** | 481 |
| `Ninnix96/Inkling-2-Mini-DSpark-GGUF` | Q8_0，333M | 全词表 DSpark | 1,246 |
| `z-uo/Inkling-2-Mini-GGUF-DSpark` | Q2_K / Q3_K / Q4_K_M | 低比特 DSpark | 407 |
| `magnitudedev/Inkling-2-Mini-DFlash2-GGUF` | — | | 154 |

**注意**：`NOTES-local.md` 用的是 `dspark-Inkling-2-Mini-Q8_0_Old.gguf`（421 MB），**那是旧的**。现在有：
- 全词表 Q8_0（Ninnix96，333M）
- 降维 Q8_0（cubiculum hot31k）
- DFlash2 五档（maternion）

#### 8.4.3 训练/蒸馏的 drafter（实验性）

| 仓库 | 说明 | 下载 |
|---|---|---|
| **`shaunparimoo/inkling2-lilicorr-coding`** | **LiLiCorr**：DFlash + 2 层 correlator，**专门为 coding 训练**。6 个 Colab notebook，完整训练流水线，A/B/C 三组对照（AR / DSpark / LiLiCorr） | 0★ |
| `minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter` | 2DSD + varloop 实验 | 6 |
| `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` | 同上 | 333 |
| `minseo25/2dsd-inkling-2-mini-varloop-dflash-drafter` | 同上 | 6 |
| `archmag3/Inkling-2-Mini-DSpark-drafter-selfdistill` | 自蒸馏 | 0 |
| `Siddartha10/Inkling-2-Mini-AngelSpec-DSpark` | AngelSpec 变体 | 208 |
| `rafax/spec-dec-train`（GitHub） | DSpark drafter 蒸馏实验（MLX） | — |

**`shaunparimoo/inkling2-lilicorr-coding` 值得细看**：它是唯一**有完整训练方法论**的。

锁定参数：
- `dflash_block_size = 8`（k=7），与 DSpark 严格 1:1 对齐
- 训练数据：`nvidia/OpenCodeReasoning-2`（python + cpp split，CC-BY-4.0，从 TACO/APPS/CodeContests/CodeForces 水化，按 problem ID 去重）
- 数值契约：FP32 **soft-cap-before-mask**，`lm_head(h).float()` → `30.0 * tanh(x / 30.0)` → `x[..., 200058:] = -inf`
- 硬件：CPU High-RAM 做数据 + RTX PRO 6000 Blackwell 做服务/trace + H100 做训练
- 里程碑：Gate 2（25K traces × 2 epochs，~39.8h GPU）后决定是否做 Gate 3（100K traces）

**对你**：训练需要 H100 级别资源，**不建议自己训**。但如果他们放出权重，可以试。

#### 8.4.4 其他格式

| 仓库 | 格式 | 说明 |
|---|---|---|
| `Maxrio/Inkling-2-Mini-DFlash2-FP8` | FP8 | 88 下载 |
| `r0b0tlab/Inkling-2-Mini-DFlash2-EXL3-4.00bpw-SAGE-REXL3` | EXL3 4bpw | 44 |
| `urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound` | W4A16 | 60 |
| `voodooquant/Inkling-2-Mini-DSpark-INT8-PTQR` | INT8 PTQR | 53 |
| `cambash23/Inkling-2-Mini-DFlash2-Global-L13` | 变体 | 315 |
| `inference-optimization/thinkingmachines-Inkling-speculator.dflash` | 原生 | 87 |

**EXL3/W4A16/INT8 这些格式 llama.cpp 不吃**，只有 GGUF 能用。

#### 8.4.5 MTPLX（Apple Silicon 专用，2873★）

`youssofal/MTPLX`：https://github.com/youssofal/MTPLX

> The fastest way to run Inkling 2 Mini, Qwen 3.8 and Ternary Bonsai 2 27B on a Mac: Inkling 2 Mini at up to 128...

MTP-head speculative decoding，手写 Metal kernel，声称 128.8 tok/s。**仅 Apple Silicon**，对你无直接价值，但它的 MTP head 思路可参考。

HF 上有多个 MTPLX 权重：`Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed`（2,711 下载）、`Optimized-Quality`（2,785）、`Bare-Speed`（1,953）。

#### 8.4.6 结论：你现在该用哪个

| 场景 | 推荐 | 理由 |
|---|---|---|
| **先试最省事的** | `cubiculum/...-hot31k-GGUF` | 仓库已支持 `d2t`，只换 `-md`，+6.3% |
| 要全词表（多语言） | `Ninnix96/...-DSpark-GGUF`（333M） | 全 200K 词表，不牺牲覆盖 |
| **切 DFlash2** | `maternion/...-DFlash2-GGUF` 的 Q8_0 | 你笔记里那个 155–168 用的就是它 |
| DFlash2 省显存 | 同上，Q4_K_M / Q5_K_M | 五档可选 |
| 中文/代码专用 | **自造**（§2.0.4 的脚本） | 用中文语料重数 token 频率 |

**不要用**：EXL3 / FP8 / W4A16 / INT8 格式（llama.cpp 不支持）、MTPLX（Apple only）、LiLiCorr（需自己训练）。

---

#### 8.3e.13 `Strata`（RX 7900 XTX · Windows 原生 HIP）：同平台复盘与三个常数

前面 §8.3e.2-8 评的是 `Arcan`（Windows 但 ROCm 6.2 / 7900 XT），§8.3e.9 评的是 `nib`（Linux）。**这一节是唯一一个「Win11 + gfx1100 + 7900 XTX 24GB + 原生 HIP」全部与你一致的第三方实现**，而且它把**失败的部分**也完整记录了——那比成功数字更有用。

来源：论坛帖 [lcz.me/topic/3378](https://lcz.me/topic/3378/)、仓库 [liedwardtw/Strata](https://github.com/liedwardtw/Strata)（commit `afed622e`）、`docs/XTX-7900XTX-{OPTIMIZATIONS,LIMITS,DSPARK}.md`。

##### 8.3e.13.1 它是什么，性能到哪

| 项 | 内容 |
|---|---|
| 引擎 | **Strata ik2 fork**（底座 `Niko1221/Strata` PR #6506，NVIDIA 3090 上 120-124 tok/s），移植到 HIP |
| 模型 | `UD-Q4_K_XL` 16.42 GiB —— **和你同一个文件**（NVFP4 L0-19 + Q8_0 L20-23） |
| AR（无投机） | **112 tok/s @64 token** / 89 @8K / 62 @48K / 96 @393K（带 lossy window） |
| DSpark | **265 tok/s** @table-long gen64（accept **7.7/8**）/ 243-247 @gen256 / 217 @code-long |
| 640K 上下文 | KV int4 **5.36 GiB**，全部常驻，**0 专家 miss**，AR 23 tok/s（论坛）/ 68.88（README） |
| prefill | **2,954 tok/s @16,384**（chunk 7168 + INT4 KV）；旧数 3,053 是 FP16 KV + chunk 9216 |
| **它自己的 llama.cpp V3 基线** | **44.5 tok/s decode / 539 tok/s prefill** |

**最后一行是关键校准**：他们的 llama.cpp 是 44.5，你的 89.4（无投机）/ 155-168（DFlash2）。**你的基线已经是他们的 2 倍**，所以「Strata 101 vs 44.5 = 2.3×」这类倍数不能套到你身上——对你只快 25%（AR 口径）。

##### 8.3e.13.2 三个量化常数（这是本节最值钱的部分）

###### 常数一：Windows WDDM graph replay ≈ **1.9 µs / node**

他们原话：

> Root cause: gfx1100 HIP graph replay is **host-driven per-node (~1.9 µs/node × ~1016 nodes ≈ 1.95 ms/step)**; there is no env flag to disable it. Merging graphs, host-thread submit, and flat fork/join graphs were all tried and were **slower or non-exact**.

合并 graph、host 线程提交、flat fork-join 全部试过，都不行。理论零开销天花板他们给的是 ~202 tok/s（推导没写，我不采信这个绝对值）。

**套到你的数上**（你文档 §第 12 步已数出 decode 图 **1,277 launches**）：

| | launches | × 1.9 µs | step 时间 | **占比** |
|---|---:|---:|---:|---:|
| Strata | 1,016 | 1.93 ms | ~29.1 ms | **6.6%** |
| **你**（n_max=3 / 168 tok/s / mean 4.85） | **1,277** | **2.43 ms** | ~29-35 ms | **7-8%** |

**两边落在同一区间（6.6-8.4%），这不是巧合，是平台常数。**

> ⚠ **这条同时否掉了一个常见的过度解读**：不要拿「1,277 vs nib 288-452」去乘出 22% 的差距。WDDM 是**固定**开销，你靠投机把 step 拉长之后它自动摊薄——按旧的 136.39（step 26.5 ms）算确实到 21.8%，但你现在的 step 是 29-35 ms，只剩 7-8%。**§8.3e.12 原本写的「~10% 量级」反而更接近真相，不用上调。**

###### 常数二：attention 里有 **3.34 ms 完全不依赖上下文**

48K prompt 的 profile：`attn` 5.444 ms/token；2K prompt：`attn` 3.336 ms。差值 2.1 ms 才随上下文增长。

> That 3.34 ms is **not GPU work**. It is the launch cost of 48 layer visits × ~16 kernels × ~4 µs, and the CUDA graph removes it.

验证方式很干净：64-token prompt 下 **112 tok/s（graph on）vs 82 tok/s（graph off）**，差 3.2 ms，正好等于 profile 里那个固定部分。

**对你的意义**：这和你文档 §第 12 步数出的「CONCAT 全家 202 次 = 16%」是同一个现象的两个侧面——**每层有多少个独立 op，就是多少份固定成本**。区别是 Strata 用「48 × 16 × 4 µs」把总量算出来了，而你的 1,277 launches 里 CONCAT 占 202。

###### 常数三：**带宽地板**

他们算了「如果带宽是唯一限制」的上下界：

| 上下文 | 带宽地板 | 实测 | 差 |
|---|---:|---:|---:|
| 256K | ~200 tok/s | 43 | 4.6× |
| 640K | ~118 tok/s | 23 | 5.1× |

结论是：**深上下文离带宽地板差 4-5 倍，瓶颈不在带宽。** 六个独立分析（带宽物理、attention kernel、专家 kernel、dequant ALU、graph replay、上游调研）一致指向：

> serial online-softmax with SFU `expf` (6 expf/key, 25 ops:byte), INT4 dequant/rotate ALU, and the **48-visit RAW dependency chain**.

**这补上了你文档里「深上下文 6 ms/token 归因」那个悬空的问号**：深上下文是**依赖链**，不是带宽。而浅上下文（<32K）才是带宽主导（你 17%、Arcan 82%）。两者不矛盾，是不同深度区间的不同瓶颈。

> ⚠ 但他们的带宽数字**内部不自洽**，别直接引用：论坛帖 TL;DR 写「HBM 只 13-38%」，LIMITS 又写「有效带宽 1.8-43 GB/s（0.2-4.5%）」。而且按它自己的速度反推（101 tok/s × 1.7-2.7 GB/token = 172-273 GB/s = 18-28%）也对不上 0.2-4.5%。**只有「带宽地板」那组推导可以用，绝对值不要采。**

##### 8.3e.13.3 它验证了你文档里的哪些判断

| 你文档的判断 | Strata 的独立证据 |
|---|---|
| §8.3e.12「框架损耗 ~10% 量级」 | WDDM 1,277 node × 1.9 µs = 2.43 ms / 29-35 ms = **7-8%**，同一区间 ✓ |
| §3.2「4-D transpose 是 prefill 侧已知最大单点浪费」 | 他们也撞到 attention 前的布局重排，只是量化在 1,094 GB/s（已跑满，与我们结论一致） |
| §第 12 步「每层 op 类别数是差距来源」 | 他们算出 48 × 16 kernels，且明说「nib 作为零框架引擎没有 ggml 通用图，能压到每层 6-9 个」 |
| 「gfx1100 没有 fp8」 | 他们明写 `gfx1100 WMMA supports f16/bf16/int8/int4 but **not** fp8` |
| 投机的价值在短上下文 | 他们 256K accept 塌到 1.96/8，投机**输给 AR** |

##### 8.3e.13.4 它推翻了你文档里的哪些判断

**① 我上一轮给的「`n_max` 扫到 8」是错的** —— 这是我自己要认的。

你已扫完 1-6，最优 **3**（280.0），5 是 256.5，6 是 245.1。Strata 那边最优 **8**。同一个 block size=8 的 drafter 族，最优点差 2.7 倍。原因见 §8.3e.11 第 21 项（slot-major MoE）——**这不是配置差异，是 verify 成本结构的差异**。

**② 「我们已经在 KLD 0.0033 一侧」缺一步** —— 见 §8.3e.9 ⑨。你数出的类型布局（L0-19 NVFP4 + L20-23 Q8_0 + 16.42 GiB）和 `Nib-Pack NVFP4-Mixed` **完全一样**，但两者 KLD 报 0.0107 和 0.0033。**布局解释不了 3 倍差，`scale2` 才能**。已在 §8.3e.9 ⑨ 给了判定脚本。

**③ 「单体 kernel 只值 1.15-1.25×」可能低估**

§8.3e.11 第 20 项（2-4 个月）我给的预期是 1.15-1.25×、风险是「做完可能不划算」。Strata 的 `LIMITS` 提供了另一面：他们把 1,016 node 的 graph 做到 1.93 ms/step 之后，**明确说这已经无法用任何 flag 或 graph 技巧消掉**，只能靠「减少 node 数」。也就是说：

> 在 Windows 上，**减 node 数是唯一能拿回那 6.6-8% 的手段**，而单体 kernel 正是减 node 数的终极形态。

顺带：他们的双流并发卡在 **147.9 tok/s**（1.94× overlap、0 token 差异），上限就是因为 graph node 数随 batch 线性增长。这条对你「将来要不要做并发」有直接参考。

##### 8.3e.13.5 六项可吸收的新东西（不在 21 项编号内）

这些是 Strata 在 gfx1100 上实测有效的项，本文档之前**没有**：

| # | 项 | 实测效果 | 对你的适用性 |
|---|---|---|---|
| S1 | **GQA-shared decode**：每个 K/V head 走一次，R=3 个 Q head 共享 | **256K 31.84 → 41.14 tok/s（+28%）** | 高。你的 FA 若是每 Q head 独立读 K/V，这项直接可用；浅上下文收益小 |
| S2 | **device-only verify** | 默认 T=8 verify 走通用 `forward()`，**每步 48 次 D2H routing sync ≈ 169 ms** → 60 ms | 中高。你 1,277 launch 图里如果有 routing 回读，这是同类问题 |
| S3 | **`INT4_DENSE_MULTI`**：verify 时每行 dense 权重只读一次 | verify **57.0 → 41.5 ms/step（−27%）**，46.6→54.7 tok/s。**非 bit-exact**（64-token 时 token 46 首次分歧） | 中。这是一个「用一点数值一致性换 27%」的显式权衡 |
| S4 | **int4 KV** | **1,056 B/token/visit**，比 fp8 省一半；@256K 实测 fp8 42.2 / int8 46.5 / **int4 47.6** | 中。注意他们同时证明 **FP16 KV 比 INT4 KV 慢 10%**（5.540 vs 6.121 ms），因为 decode attention 是延迟受限、不是字节受限 |
| S5 | **INT4 output head sidecar** | 避免 **~60 ms/token 的 PCIe head 读** | 中。只有你的 `lm_head` 在 host 上才相关；若已在 VRAM 则无收益 |
| S6 | **DPP warp reduce**：5 步 `__shfl_xor_sync` → `permlanex16 + update_dpp` | **+6% @256K**，bit-exact | 高。纯替换，无风险 |

> 一个跨项的硬件事实：**`gfx1100` 的 WMMA 支持 f16/bf16/int8/int4，但没有 fp8。** 所以他们走 int4 而不是 fp8——这解释了为什么 FP8 系方案（vllm-radiance 的 W4A8 等）在 RDNA3 上根本不可用。

##### 8.3e.13.6 它已经证伪的 11 项（省你重复踩）

因为平台一致，这份清单的迁移性很高：

| 项 | 结果 |
|---|---|
| **单 token 专家 GEMV 用 WMMA/tensor core** | 关闭。**N=1 时 tensor core 浪费 15/16 列**。反过来：draft（N=8）用 WMMA 是赚的（10→5.8 ms） |
| **`EXP2` 近似（快 4.9%）** | **84% prompt 翻转**。2.38e-7 的数值差被 48 次 visit 放大 |
| **`BATCH_GRAPH_EXACT`（快 5.3×）** | token 1-3 就分歧，丢弃 |
| **attention 4 键 ILP 并行** | **更慢**（78.93 vs 80.48）。寄存器压力打爆 occupancy |
| **masked expert GEMM（批量路径）** | 17 token **−25%**，但 7,168 token **+160%**（tile 形状错配） |
| **`chunk > 10,240`** | expert cache thrash：11,264 → 1,010 tok/s |
| **`chunk > 16,384`** | 崩溃：20,480 → 768 tok/s |
| **`IK2_FA_SPLIT`** | **−1.3%**（不是正收益） |
| **FP16 KV @131K** | prefill **261 tok/s**（vs 2,804）——多 5 GiB 把专家挤出显存 |
| **`IK2_AR_KSTEP`（persistent graph）** | 单流无效果（106.48 vs 106.90）。双流也卡在 147.9 |
| **Lucebox Fast 模型「思考减半 2.01×」** | **未重现**。8 题思考量相同或更长，答案都对 |

**最值得记住的两条**：①「量化 KV 在延迟受限时提速，不是因为省字节」（FP16 读两倍字节却只慢 10%）；②「tensor core 对 N=1 是浪费，对 N=8 是刚需」——这正好对应你 decode 与 verify 两个阶段该用不同 kernel。

##### 8.3e.13.7 数字可信度：论坛帖与 README 对不上

必须打折，不然会误判：

| 项 | 论坛帖 | GitHub README |
|---|---|---|
| AR @640K | 23.1 tok/s | **68.88** |
| AR @256K | 43.3 | **141.8** |
| active 参数 | 3.4B | **5.4B** |
| DSpark | 主打 265 tok/s | **「not part of this final single-stream deliverable」，且 launcher 里 `--draft off`** |

而且 README 的 `128k = 46.6 < 256k = 141.8` **非单调，不可能同时成立**。

他们自己也承认：run-to-run noise 是 **±12%（prefill）/ ±20%（decode @48K）**，「single samples at that depth mean nothing」「only interleaved paired runs do」；还修过一个「conversation park 的复制落在 decode 计时器内」的 bug（修前报 64、修后 89 tok/s）。

**所以本节的用法是**：**方法论和失败清单可信，绝对数字按量级参考，不要拿出去做基准对比。**

##### 8.3e.13.8 它自己撞到的墙（也就是你的墙）

| 墙 | 含义 |
|---|---|
| **WDDM per-node replay 无法关闭** | 6.6-8% 的固定税，只能靠减 node 数 |
| **深上下文投机必塌** | 256K accept 1.96/8 → 34 tok/s，**输给 AR**。根因：专家按 routed row 读，8-9 行只买到 1.2× 摊薄；breakeven 需要 accept ≈ 7/8 |
| **1M 上下文不可行** | 需要 host tiering，prefill 变成 PCIe 受限（分钟级），decode 外推 10-15 tok/s |
| **扩展性天花板** | 双流 147.9（1.94×）后无法再上；K-step persistent graph 无增益 |
| **非 bit-exact 的提速都活不下来** | 所有「大提速 + 小输出变化」的杠杆，过质量检查后全灭 |

最后一条对你尤其重要：他们**每一轮提速都要过 greedy token 流逐 token 对比**，19 题 §质量门 + 4 题多步推理 flip rate。你文档里已经建立了同样的纪律（`temp 0.6` 也做了质量核对），**这条要继续保持**。

##### 8.3e.13.9 结论

1. **可拿的东西不多，但方向清楚**：S1（GQA-shared，+28% 长上下文）、S6（DPP，+6%）是低风险；S2/S3/S5 要看你当前实现的具体形态。
2. **它的三个常数直接修正了我们的推算**：WDDM 7-8%（不是 22%）、attention 固定成本 3.34 ms（对照你的 CONCAT 16%）、带宽地板（深上下文是依赖链）。
3. **它证明了「减 node 数」在 Windows 上是唯一能拿固定开销的手段**，这抬高了 §8.3e.11 第 20 项（单体 kernel）的性价比，但同时他们也没做成——2-4 个月的估计仍然成立。
4. **不要学它的数字，要学它的流程**：env-gated + A/B token 流 + 失败项也记录。你已经在这么做（§9 的 14 步实测表），可以继续。

##### 8.3e.13.10 后续：本机实测（2026-12-02，HEAD `9246dd6`）

上面这一节基于论坛帖和 commit `afed622e` 的**静态阅读**。之后我在本机把这个仓库完整跑了一遍，
结论是**它能构建、能启动，但速度与正确输出不能同时拿到**。详细记录见 **§10.6**，这里只列要点：

| 项 | 结果 |
|---|---|
| 本机构建 | 通过，但要修 3 处（`HIPBLAS_V2` 宏、ROCm 6.4 的 `amdgcn` 路径、`mt.exe` 不在 PATH） |
| 模型 | 它要 `inkling2`（48 层展开），我们有；Arcan 要的 `inkling2_loop` 反而用不了 |
| INT4 sidecar | 全部转出（专家 13 GB / dense 547 MB / tokenizer pack） |
| decode | `IK2_INT4_DENSE=1` 时 110.8 tok/s 但**输出乱码**；`=0` 时输出正确但只有 16.1 tok/s |
| 根因 | `wo`（K=3072，内核 nw=12）的 int4 路径数值错误；**作者未改动的原版代码同样乱码** |
| 顺带修的 bug | `mv1c` 丢了 `MvAlt`，滑动层融合的 `wqkvrg` 把 q 的输入喂给 k/v 行 |

所以 §8.3e.13.1 表格里的 112 tok/s 等数字，在本机**无法在输出正确的前提下复现**。
这不否定这一节的分析价值（三个常数、可吸收项、证伪清单都是读代码和文档得出的，与能否运行无关），
但「它已经能跑到 112」这个前提要打个折扣。

---

## 9. 三份社区方案深度对比

> 三个独立仓库，同一个模型（Thinking Machines Inkling 2 Mini，26.4B MoE，128 专家取 8，24 层存储但 6–17 层跑三遍 = **48 次 layer application**），三条完全不同的工程路线。
>
> **三家硬件、功耗、量化格式、测量口径都不同，横向数字不能直接比大小**，详见 §9.6。

### 9.1 三个仓库

| 仓库 | 地址 | 一句话定位 |
|---|---|---|
| **AMD / llama.cpp**（你的基座） | https://github.com/Makdok/llama.cpp-inkling2-amd | 把 llama.cpp 在 RDNA3 上的 kernel 与计算图重写一遍 |
| **Intel / vLLM + SYCL** | https://github.com/Danmoreng/intel-b70-inkling2-mini-vllm | 在 vLLM 上叠三层改造（框架层 + Python patch + SYCL kernel），冲 200 tok/s |
| **NVIDIA / 3090 配方** | https://github.com/lulakien/inkling2-mini-3090-recipe | Python 只读挂载覆盖官方镜像，官方权重原样跑，配完整测试套件 |

三者均非上游项目，都是社区实验性分支/配方，各自只在一两张卡上验证过。

### 9.2 AMD — Makdok/llama.cpp-inkling2-amd

**基座**：Unsloth 的 llama.cpp 发布版 `b12568-mix-8eebad4`（上游 b12568 + Unsloth 为 Inkling 2 合并的 PR）。不是上游 llama.cpp。

**规模**：分支只有 **8 个 commit**，几乎全是 kernel 工作：

```
255dc78  ggml : far mode of FLASH_ATTN_EXT_BANDED on the HIP WMMA kernel
4c4f621  llama : Inkling 2 attention through the far banded op, device-built masks
4508a9b  ggml-cuda : fused kernels for the small-op patterns of Inkling 2
250ca7f  speculative : cheaper DSpark drafting for Inkling 2
73e0d6b  llama, server : several Inkling 2 conversations at once (llama-server slots)
5da3964  ggml-backend : staged input uploads on ROCm, no GPU wait before a CPU split
5ca79e3  ggml-alloc : headroom on device compute buffers
f105a11  server : optional prompt-cache save when a slot would lose a long tail
```

**核心问题诊断**（README 自己写的两条）：

1. **相对位置偏置打废了 flash-attention**。Inkling 2 给每个 head 的 attention logits 加了一个相对位置偏置，Unsloth 发布版把它实现成 dense per-head mask，这直接把 WMMA flash-attention kernel 踢出可用范围 —— 32k 深度下读 2048 token 只有 **500 tok/s**。
2. **解码被 kernel launch 绑死**。每生成一个 token 约 **8100 次**小 kernel launch，深度 0 时只有 **46.8 tok/s**。

**解法**：

- **far mode**：把相对偏置放进常规 MMA/WMMA flash-attention kernel 内部求值（`FLASH_ATTN_EXT_BANDED` 的 "far" 模式），而不是在外面套 mask。配套做了：滑窗缓存按旋转环读、完全被 mask 的 K/V block 直接跳过、位置连续缓存的 causal mask 在 kernel 内算（不要 mask 张量）、q8_0 K/V 走 F16 副本、24 个 query head 对 8 个 KV head 用 3 head 一 tile（而非 4 带一个 padding 列）、branchless NVFP4 scale decode
- **融合**：8100 → 约 **1215 次** launch/token。K 和 V 卷积、三个 loop gate 各一次 launch；router 的 top-k 与权重归一化合成一个 kernel
- **量化**：GGUF Q4_K_M（社区量化），KV 默认 F16，长上下文降到 `-ctk q8_0 -ctv q4_0`
- **DSpark drafter**：固定 `--spec-draft-n-max 3`，实测 3 在短上下文最优、长 prompt 后和 2 差不多
- **多槽**：`-np N`，3 个以上 slot 生成时不再草稿（`INKLING2_SPEC_MULTI_NMAX` 默认 `0,3`）

**实测（RX 7900 XTX 24GB，gfx1100）**：

| 场景 | prompt 读取 | 生成 | VRAM 峰值 |
|---|---|---|---|
| ctx 65536，drafter，52,804 token prompt | 3048–3050 tok/s | 110–111 tok/s | 19.05 + 0.25 GB |
| ctx 131072，q8_0 KV，同上 prompt | 2886–2901 tok/s | 114–117 tok/s | 19.58 + 0.25 GB |
| ctx 262144，q8_0 K + q4_0 V，249,584 token | 1195 tok/s | 70 tok/s | 20.28 + 0.23 GB |
| 4 会话并发（约 10k token 各） | — | 171–179 tok/s 合计 | 19.44 + 0.19 GB |

对比 Unsloth 发布版（ctx 32768，无 drafter）：读取 829 → 2998–3154 tok/s（**3.6–3.8x**），生成 42 → 92 tok/s（**2.2x**）。

**限制**：GPU 代码路径只在 RDNA3.0（gfx1100–1103）上启用，其他卡跑原版 kernel。只在 gfx1100 上构建和测过。Linux 未测试（作者在 Windows + HIP SDK 7.2 上测的）。

### 9.3 Intel — Danmoreng/intel-b70-inkling2-mini-vllm

**基座**：vLLM 0.33.0 + PyTorch 2.15.0+xpu，原生 SYCL kernel。可选 vLLM 0.34。

**规模**：**40+ 个 commit，分三层**：

```
框架层   M5A/M5B: SLM 共享 FP8 KV tile（PagedXmx）、精确 FP16 draft_global_xmx
         ee5804c: 最多 4 个请求跨 XMX decode 与 adaptive DSpark 批处理
         c6d834a: Arc B70 上的 FP8 paged 验证加速
kernel层 M3D:     原生 SYCL 12-bit 直方图 dspark_topk256
         c9ed999: 四到八行的 EXL3 验证加速
         9e63585: DSpark 稠密层的 group-32 INT8 XMX DPAS
         1724665: 把 DSpark Markov RNN / Top-K / Gumbel-Max 融进 SYCL
         f85e062: o_proj 与 QKV 用流式 ESIMD XMX INT8 DPAS
算法层   573ab09: 可选的 GPU n-gram profile（复制代码场景）
         c6d834a: DSpark head 的可选请求级词表
```

**关键技术点**：

- **量化**：EXL3 4-bit（trellis）专家 + BF16 稠密权重。与 GGUF 是完全不同的量化家族
- **KV**：FP8 E4M3 共享池，`--kv-cache-memory-bytes 4311744512`
- **Adaptive DSpark-7**：`INKLING2_DRAFT_MAX=7`，配 `INKLING2_ADAPTIVE_THRESHOLD=0.75` —— 置信度不到 0.75 就不猜满
- **无损投机**：`draft_sample_method: "probabilistic"` + `rejection_sample_method: "block"`，Speculative Sampling 的无损版本，数学上保证输出分布与目标模型一致
- **n-gram 投机第二路径**：`INKLING2_VLLM_NGRAM=1`，`prompt_lookup_min/max: 12`，直接在 prompt 里查 12-gram 匹配，不做神经草稿

**⚠ 反直觉发现：Intel 把 vLLM 的招牌功能关掉了**

`serve-vllm-exl3.sh` 里默认：

```bash
--enforce-eager                            # 关掉 vLLM 的 CUDA graph 捕获
prefix_args=(--no-enable-prefix-caching)   # 默认关掉前缀缓存
```

只有设 `INKLING2_RING_PREFIX=1` 才换回 `--enable-prefix-caching --no-async-scheduling`，并打自己写的补丁 `vllm-single-slot-ring-prefix.patch`。

这说明两件事：

1. **"用 vLLM"不等于白拿性能**。vLLM 的 CUDA graph 和 paged prefix cache 在这个 MoE + 循环层模型上不合用，作者退回 eager 模式，自己用 `INKLING2_DECODE_GRAPH` + `SYCL_UR_USE_LEVEL_ZERO_V2` 做 graph 捕获
2. **最终也做出了和 llama.cpp 同构的 ring buffer**（单槽 ring prefix）。这跟 AMD 的"滑窗缓存按旋转环读"是同一个设计，两个作者独立收敛

**实测（Arc Pro B70 32GB，180W，除非注明）**：

| 上下文 | Adaptive DSpark-7（T=0.6，1024 token） | 普通 decode（T=0.6，256 token） |
|---|---|---|
| 4K | 165.9 tok/s | 70.8（@2K） |
| 8K | 161.1 | 69.2 |
| 64K | 134.4 | 60.3 |
| 128K | 122.1 | 53.1 |
| 256K | 115.7 | 43.6 |

prefill：2K 3566 tok/s，64K 2997，256K 2141。热前缀命中首 token 8–153 ms。

**并发（180W，4K 代码评审负载，只在所有请求都在解码时计）**：

| 活跃请求 | 29 Nov DSpark B7 合计 | 单请求 | 23 Nov 基线（DSpark B7） |
|---|---|---|---|
| 1 | 95.8 | 95.8 | 82.8 |
| 2 | 115.0 | 57.5 | 94.6 |
| 3 | 118.1 | 39.4 | 101.8 |
| 4 | 116.6 | 29.1 | 106.3 |

29 Nov 的优化让纯并发 DSpark decode 提升：1 请求 +15.7%（82.8 → 95.8）、2 请求 +21.6%、3 请求 +16.0%、4 请求 +9.7%。

**关于 199.9 tok/s**：这是 **230W** 下、**expanding a synthetic zero matrix**（接受率接近 100%）的最好情况。真实编码负载在 180W 下是 165.9（4K）到 115.7（256K）。"更新 64 条 API 路由"这类真实 agent 负载是 166.7 tok/s。

**限制**：硬编码 `/lab` 路径；`serve-vllm-exl3.sh` 里有个 `deadline=$(TZ=Europe/Berlin date -d 'today 22:44')`，超过当天 22:44 就拒绝启动 —— 作者实验机的时间片限制，本地复现要去掉。

### 9.4 NVIDIA — lulakien/inkling2-mini-3090-recipe

**基座**：官方 `vllm/vllm-openai:inkling-2-mini` 镜像（vLLM 0.1.dev25855+g7cb5dae22，PyTorch 2.14.0+cu130，Triton 3.8.0，Python 3.14）。官方镜像只支持 Hopper/Blackwell，这个仓库用只读挂载的 Python 文件覆盖让它跑在 sm_86 上。

**规模**：约 **20 个 commit**，30 个文件只读挂载，**镜像内一个字节不改，不重编译**。

**最独特的一点：官方 checkpoint 原样，不改盘上字节**

| 部件 | checkpoint 里是什么 | 这个配方怎么服务 |
|---|---|---|
| MoE 专家 | NVFP4（4-bit，Thinking Machines 出厂状态） | 同样 NVFP4 字节，kernel 直接读，数学在 bf16 + fp32 累加（W4A16） |
| attention qkv / LM head / Markov head / DSpark drafter 层 | bf16 | 默认加载时转 int8 逐通道（省显存带宽），`W8=` 恢复 bf16 |
| 其他（wo_ud、short conv、loop mixing、norm、embedding） | bf16 | bf16 |
| 激活 | — | bf16，fp32 累加 |
| KV 缓存 | — | 默认 bf16；FP8 E4M3 只用于单卡 262k 和双卡 1m |

质量门（1140 题 MMLU，57 科目 × 20，letter logits）：**911/1140 = 79.9%**，int8 层保持 bf16 是 908，模型卡报 79.47%。

**sm_86 移植的关键坑：三个 kernel 静默失败**

`_moe_C` 的 align kernel 是 sm_100 专用，在 Ampere 上**不报错**，错误码 209 留在 cudart 里，routing table 没写 → MoE 输出是垃圾，然后下一个 torch 算子背锅。作者写了逐算子检查 `cudaGetLastError` 的调试工具才抓到，一共三个（moe_align、fused embedding、conv_mix）。

**性能手段**（每步 20 ms → 14.0 ms，TP2）：

| 手段 | 效果 |
|---|---|
| `moe_align` 合成一个 Triton kernel | 原来 15 个 kernel × 48 次访问 ≈ 2 ms/token |
| host-memory all-reduce / all-gather | GeForce 无 P2P，NCCL 本来就走主机；自写 kernel 走 mapped pinned host memory，256KB 内 12 μs vs NCCL 31 μs，**位相同**，每步约 100 次 |
| split-K skinny GEMM | loop controller 的 bmm 和动态 sconv taps 在 2–16 行时 cuBLAS 选 6-CTA kernel（28/13 μs → 6/4 μs） |
| int8 逐通道权重（W8） | decode 约 +8%，省显存；MMLU 911 vs 908 |
| DSpark k=7 | 代码场景 2–3x |

**DSpark 接受率（这是全文最关键的数据）**：代码约 **4.4–4.5** tokens/step，技术散文约 **2.4**，故事约 **1.75**。

**投机宽度随 batch 收缩**（`SPEC_SCHED`，默认 `[[1,1,7],[2,2,4],[3,4,2],[5,256,1]]`）：

> 固定 k=7 时，8 流每步验证 64 个 token，**反而输给完全不投机**（429 vs 545 tok/s）。加了这个调度后 8 流约 575 tok/s，单流不变。

| 流数 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| SPEC_SCHED | 196 | 250 | 359 | 426 | 493 | **580** |
| 固定 k=7 | 167 | 227 | — | 296 | — | 429 |
| 无投机 | 127 | 205 | — | 349 | — | 545 |

**单卡 24GB 跑 262K —— 最硬的一段工程**

权重占 16.5 GiB，起点只有 3.7K token。关键发现是 vLLM 的 KV planner 的坑：

> 模型有 **12 个** sliding-window / short-conv 缓存，每个都按 `window - 1 + in_flight_tokens` 预留。async scheduling（深度 2）下 in-flight 是 2 × max_num_batched_tokens，64K 时每个请求预留 **2.36 GiB** —— 比 64K 全注意力本身的 2.25 GiB 还多。

解法：

1. `--no-async-scheduling` 砍半（A/B 无损：decode 243 vs 242 tok/s，16K prefill 5.28K vs 5.29K）
2. `SCONV_TAIL=1`（源自 HyperInkling）：conv kernel 只读每步尾巴的 taps，缓存只留尾巴，前面全映射到 null block
3. 软件 FP8 E4M3 KV（sm_86 无 FP8 指令，`e4m3.py` 手写编解码，对 `torch.float8_e4m3fn` **位精确**：解码全 256 码、编码 10M 随机值 + 所有边界和 tie case）
4. 输入 embedding 放 pinned host memory（+0.86 GiB KV，代价约 1% decode / 2.5% prefill）
5. prompt-logprob warm-up 改 64 行块（原来 1024 行 × 201K vocab fp32 = 0.78 GiB）

结果：3.7K → **262,755 token KV 池**（单卡），双卡 1,325,310。

**实测**：

| | 双卡 262K | 单卡 128K | 单卡 262K（FP8 KV） |
|---|---|---|---|
| decode 代码 / 说明 / 故事 | **313 / 166 / 126** | 242 / 130 / 97 | 254 / 126 / 101 |
| decode step（k=7） | 13.7–14.2 ms | 17.8–18.6 ms | 18.4–19.0 ms |
| prefill 2K / 16K / 64K | 7480 / 7140 / 6280 | 5800 / 5280 / 4360 | 5420 / 4640 / 3370 |
| prefill 近满上下文 | 4270（254K 用 59 s） | 3580（127K 用 35 s） | 1650（254K 用 154 s） |
| 2 / 4 / 8 流合计 | 250 / 426 / 580 | 211 / 317 / — | 190 / 248 / 251 |
| MMLU | 911/1140 | 912/1140 | 911/1140 |
| 功耗 / 温度 / 峰值 VRAM | 277 W / 72 C / 21.0 GB 每卡 | 278 W / 67 C / 23.4 GB | 276 W / 68 C / 23.7 GB |

**限制**：

- **死绑一个镜像 digest**。每个 overlay 替换的是那个确切构建（vLLM g7cb5dae22）的整个文件，换 tag 就得重做补丁。这一点 AMD 的源码编译反而更稳
- **gpu-unlock 是第三方改卡**。GeForce Ampere 的 BF16/FP16 张量核 FP32 累加只有半速，Zagitta 的内核模块在启动时解除。作者承认同机 Qwen 配方 prefill +37%，本次 prefill 数字依赖它。**decode 不受影响**（带宽瓶颈）。坑：GPU reset 后解锁静默失效但模块还加载着（实测一次 64 而非 91 TFLOPS，prefill 低 22%）
- **否决了自适应投机**：`Adaptive DSpark verify: needs varlen-graph overlays; break-even at batch 1 and temp-0 output not reproducible.` —— 在 3090 上打平甚至负收益，且 temp-0 不可复现。这与 Intel 报的 +15.7% 直接冲突（机制不完全相同，但是明确的警告信号）
- 单卡 profile 要求显卡不接显示器（要占满整卡）

### 9.5 三家独立收敛的结论

三个作者互不相干，撞上了同一批墙。这是全文最有价值的部分。

#### 9.5.1 相对位置偏置是头号瓶颈

| 仓库 | 诊断 | 解法 |
|---|---|---|
| AMD | 偏置被做成 dense per-head mask，把 WMMA flash-attention 踢出可用范围；32k 深度读 2048 token 只有 500 tok/s | far mode：把偏置放进 MMA/WMMA kernel 内部求值 |
| 3090 | 485K 深度时 full-attention prefill kernel 占 **71%** GPU 时间（每层每次 93.5 ms，约 64 TFLOPS）；偏置只回溯 1024 个 key，但 kernel 对每个 key block 都跑偏置加载和距离 mask | FAR_ATTN：先跑一段只覆盖偏置范围之外的 block（无偏置、无 mask），再跑剩下的；同一 kernel，无二次 merge |
| Intel | （未明说根因） | SLM 共享 XMX attention + FP32 gate 融进 parallel merge |

**同一个根因，三种解法。** 3090 那句「**偏置只回溯 1024 个 key**」是解开这个结的钥匙 —— 这是 Inkling 2 上最值钱的一条信息。

注意 FAR_ATTN 是 opt-in 且**非位相同**（fp32 rounding 级差异，max relative 1.4e-4），关掉时与原 kernel 位相同。AMD 的 far mode 没有报告数值差异。

3090 的原文细节：

> **Far-block fast path** (`FAR_ATTN=1`, opt-in, `attention_sm90.py`): at 485K depth the full-attention prefill kernel was 71% of GPU time (93.5 ms per layer visit, ~64 TFLOPS). The relative bias only reaches 1,024 keys back, but the kernel ran the bias load and distance masks on every key block. A first loop now covers the blocks wholly before every row's bias extent (no bias, no masks), then the unchanged loop runs the rest; same splits and online softmax, no second kernel or merge. x1.25-1.27 bf16 (= FA2 on the same shape), x1.13-1.15 FP8 (bound by the software E4M3 decode); 500K cold 167 -> ~145 s (4 runs, 144-146 s). Output differs from the shipped kernel at fp32 rounding level (max relative 1.4e-4); with the switch off the kernel is bit-identical to the shipped one.

#### 9.5.2 launch 开销是共同瓶颈

| 仓库 | 数字 |
|---|---|
| AMD | 8100 → 约 1215 次 launch/token |
| 3090 | `moe_align` 从「15 个 kernel × 48 次访问，约 2 ms/token」压成 1 个 Triton kernel |
| Intel | 关掉 vLLM CUDA graph（`--enforce-eager`），自己用 SYCL graph 捕获 |

48 次访问来自模型结构：24 层存储，其中 6–17 层跑三遍 = 48 次 layer application。**这是 MoE + 循环层架构的必然代价，不是谁写错了。**

#### 9.5.3 投机宽度必须随 batch 收缩

| 仓库 | 机制 |
|---|---|
| 3090 | `SPEC_SCHED` 按 batch 定宽：1 流 k=7，2 流 k=4，3–4 流 k=2，5+ 流 k=1 |
| Intel | `INKLING2_ADAPTIVE_THRESHOLD=0.75` 按请求置信度收缩 |
| AMD | `INKLING2_SPEC_MULTI_NMAX` 默认 `0,3` —— 3 个以上 slot 生成时干脆不草稿 |

3090 的表述最直接：**固定 k=7 在 8 流时反而输给完全不投机（429 vs 545 tok/s）**。AMD 和 Intel 都没敢明说这句话。

#### 9.5.4 都被迫做了 graph 捕获

- AMD：`-DGGML_HIP_GRAPHS=ON`
- Intel：`INKLING2_DECODE_GRAPH=1` + `SYCL_UR_USE_LEVEL_ZERO_V2`
- 3090：保留 vLLM 的 CUDA graph，但 `max_cudagraph_capture_size` 限制在 16–64 token

**"用 vLLM 还是 llama.cpp"不是分水岭，graph 捕获是共同必需品。**

### 9.6 横向对比

#### 9.6.1 架构与改法

| | AMD / llama.cpp | Intel / vLLM+SYCL | 3090 / 配方 |
|---|---|---|---|
| 运行时 | llama.cpp b12568-mix | vLLM 0.33 / 0.34 + PyTorch 2.15+xpu | vLLM 官方 inkling-2-mini 镜像 |
| 硬件 | RX 7900 XTX 24GB (gfx1100) | Arc Pro B70 32GB | RTX 3090 ×1 或 ×2 (sm_86) |
| 功耗 | 未报告 | 180W（峰值测试 230W） | 280W cap（stock 350W） |
| 权重 | GGUF Q4_K_M（社区量化） | EXL3 4-bit（社区量化） | **官方 checkpoint 原样 NVFP4** |
| KV | F16 / q8_0 / q8_0+q4_0 | FP8 E4M3 | bf16 / FP8 E4M3（软件转换） |
| 改法 | 改 C++/HIP 源码，编译（约 8 分钟） | 编译 .so + patch vLLM Python | **30 个文件只读挂载，不重编译** |
| commit 数 | 8 | 40+ | 约 20 |
| 最大上下文 | 262,144 | 262,144 | 单卡 262,144 / 双卡 1,048,576 |
| 多卡 | 未涉及 | 未涉及 | TP2 |

#### 9.6.2 性能（注意口径不同，不可直接比大小）

| | AMD 1×7900XTX | Intel 1×B70 @180W | 3090 1× | 3090 2× |
|---|---|---|---|---|
| decode 代码场景 | ~110 | 165.9 (@4K) | 242 | **313** |
| decode step | ~21 ms | ~13.5 ms | 17.8–18.6 ms | 13.7–14.2 ms |
| 反推接受 token/step | ~2.4 (k=3) | ~2.2 (k≤7) | ~4.5 | ~4.5 |
| prefill @2K | — | 3566 | 5800 | 7480 |
| prefill @64K | 3048 | 2997 | 4360 | 6280 |
| 8 流合计 | — | 116.6（4 流） | — | 580 |
| MMLU | 未报告 | 未报告 | 911/1140 | 911/1140 |

**为什么不能直接比**：

1. 硬件代际不同（RDNA3 / Xe-HPG / Ampere）、显存不同（24/32/24 GB）、功耗不同
2. 测试口径不同：AMD 报 `llama-server` 端到端；Intel 区分 engine prefill 与 decode，且并发只统计「所有请求都在解码」的时段；3090 是 temp 0 + reasoning "low"，Intel 是 T=0.6
3. 负载内容不同：3090 的 4.5 token/step 来自代码文本；Intel 的 2.2 含自适应收缩
4. 3090 开着 gpu-unlock（第三方改卡提升张量核速率），prefill 数字依赖它

#### 9.6.3 你在这张表上的位置

| 实现 | 硬件 | decode | 条件 | 备注 |
|---|---|---|---|---|
| **本机（当前最优配置）** | 7900 XTX 24GB eGPU | **136.39** | DSpark n=5，`-b 8192 -ub 2048`，22,676 token 深度 | **这是你实际在跑的**（J10） |
| 本机（DFlash2，计数 prompt） | 同上 | 155–168 | 1200 token 计数 prompt，thinking off，接受率 78.9% / 4.85 | 已实现但**不是默认** |
| 本机（DFlash2，散文 2k） | 同上 | 111.6 | 散文总结 prompt，n-max 5，单槽 | 日常场景 |
| 本机（DFlash2，散文 30k） | 同上 | 94.7 | 同上 | 日常场景 |
| 本机（DSpark，散文 2k） | 同上 | 88.9 | 同上 | 对照 |
| 本机（无投机） | 同上 | 89.4 | `tg128` | |
| AMD Makdok 分支（作者） | 7900 XTX 24GB | 110–111 | n=3，52,804 token prompt | README |
| Intel B70 | Arc Pro B70 32GB 180W | 165.9 | @4K，Adaptive DSpark-7，T=0.6 | |
| 3090 配方 | RTX 3090 ×2 | 313 | 代码场景，k=7 | 官方 NVFP4，TP2 |
| 3090 配方 | RTX 3090 ×1 | 242 | 同上 | |
| **nib** | 7900 XTX 24GB | **186.8** | BetterBench 加权，`--slots 8 -c 262848 --kv-type q8_0 --sparse-pages 224` | 手写 HIP |
| **nib** | 7900 XTX 24GB | **191.2** | `code` 类别 | |
| **nib** | 7900 XTX 24GB | ~141 | 非 MTP `tg128` | 基础 kernel 对比 |
| **loom** | 7900 XTX 24GB | 217 | @2k，adaptive drafting，64k 上限 | Linux only |

**⚠ 关于 DFlash2 的 155–168**：那是 **counting prompt（1200 token，thinking off）** 的成绩，不是通用场景。

日常散文场景下 DFlash2 是 **111.6（2k）/ 94.7（30k）**（§5.1 三档表），比 DSpark 的 88.9 / 88.5 好，但远不是 155。

**当前最优配置仍用 DSpark**（`--spec-type draft-dspark`，J10 的 136.39），DFlash2 是**已实现但未设为默认**的选项。

如果要切 DFlash2，需要用 `maternion/Inkling-2-Mini-DFlash2-GGUF` 的 drafter，且 `NOTES-local.md` §"DFlash2 support: four changes, each one required" 记录的四项改动都必须保留（缺任何一项会加载失败或静默不草稿）。

#### 9.6.4 优劣与适用场景

| | 优势 | 代价 | 适合谁 |
|---|---|---|---|
| **AMD** | 8 个 commit，每个都是可读的优化点；far mode 思路最彻底（真把偏置做进 kernel 而非绕过）；源码编译不绑镜像 | 只支持 RDNA3.0；Linux 未测；没有测试套件；社区量化 | 想改 kernel、学原理的人 |
| **Intel** | 性能最高（真实负载 165.9）；40+ commit 覆盖框架+kernel+算法三层；无损投机；n-gram 第二路径；有完整 benchmark 脚本 | 硬编码 `/lab` 路径；22:44 时间片限制；EXL3 生态锁死；关掉了 vLLM 招牌功能 | 想理解 serving 框架层能榨出多少 |
| **3090** | 官方权重原样；不重编译，门槛最低；单卡 262K；双卡 1M；11 个测试脚本 + raw JSON + bit-exactness 对照 + 「试过并否决」清单；可复现性最好 | 死绑镜像 digest；依赖第三方改卡；三个 kernel 静默失败；否决了自适应投机 | 想立刻跑起来、要可复现的人 |

#### 9.6.5 工程严谨度

| | 测试 | 原始数据 | 位精确对照 | 否决记录 |
|---|---|---|---|---|
| AMD | 部分（`test-backend-ops` case） | 无 | 有提及（"bit-identical"） | 无 |
| Intel | 20+ 脚本（`scripts/`） | 部分（benchmark archive） | 有提及 | 无 |
| 3090 | 11 个测试脚本 + `run_suite.sh` | **每次运行都有 raw JSON** | **35/35、72/72、E4M3 全 256 码** | **12 条「试过并否决」** |
| **nib** | `nib_kernel_test` 9/9 PASS + BetterBench | `docs/betterbench_*.json` | `scripts/spill_audit.sh` 0 spills | 部分 |

3090 的 `docs/NOTES.md` §7「Tried and rejected」一节价值极高，里面 12 条否决记录（Full-attention BLOCK_M=64 是 0.84x、tail pipeline 3 段 -2%、DSpark k=4 单流 227 vs 245、`KV_MARGIN_MB=256` 能启动但长 prefill OOM 等）省下的时间比任何优化都多。

#### 9.6.6 可直接拿走的结论

1. **相对位置偏置只回溯 1024 个 key** —— Inkling 2 上最值钱的一条。AMD 和 3090 各自独立发现，做法不同（一个做进 kernel，一个跳过 block）但都有效
2. **投机宽度必须随 batch 收缩**，固定宽度在多流下会输给完全不投机。3090 给了完整数据表
3. **vLLM 的 sliding-window / short-conv 预留是隐藏的内存杀手**：12 个缓存 × in-flight 预留，64K 时每请求 2.36 GiB，比 64K 全注意力本身还多。llama.cpp 没这个问题 —— 这是「用 vLLM」的真实成本，Intel 那边也为此关掉了 prefix caching 和 CUDA graph
4. **提高 tok/s 先看接受率**。单步成本三家都在 13–21 ms 量级，吞吐差 2 倍来自接受率 2 倍
5. **量化的数值一致性影响投机接受率**。官方权重（3090）> EXL3（Intel）> GGUF（AMD）这条链上，接受率 4.5 > 2.2 ≈ 2.4，值得单独验证

---

## 10. 行动清单

按「成本 × 收益」排序，每步都有明确的验收标准。

> **2026-12-01 实测进度**：下面 14 步里 7 步已经有结论，逐条标在各自的小节里。汇总：
>
> | 步 | 状态 | 结论 |
> |---|---|---|
> | -1 hot31k drafter | ❌ 不可用 | `joint_proj` 期望 2816×768，文件是 5120×768；两种 DSpark 变体形状不同，不是配置问题 |
> | 0 probabilistic | ❌ 负收益 | 接受率 36.3→51.3%，但 decode **−48.5%**（`all_outputs` 强制全位置出 logits） |
> | 1 ngram | ✅ 有收益 | `ngram-mod` + `n_min=0` 合计 **+7.9%**（默认 `n_min=48` 是 −0.4%），中文 +15% |
> | 4 probabilistic 成本 | = 第 0 步 | 同上 |
> | 5 mix_rows 核实 | ❌ 假设不成立 | decode 图 1 次 CONT / 1,277 launches；verify 图 **0 次** / 1,216 launches |
> | 7 wo_ud 字节数 | 已测，非问题 | 126 ms 是 per-op tracer 的底噪，不是模型行为 |
> | 8 4-D transpose | ❌ 已跑满带宽 | 151 MB/次、**1,094 GB/s**，没有余量 |
>
| 3 `p_split` 语义 | ✅ 已读代码 | **死参数**：只在 `n_parallel > 1` 的独立示例里生效，`llama-server` 不读 |
| 10 block_size | ❌ 不可配置 | DSpark 路径 `dspark.cpp:86` 硬编码 `!= 8` 抛异常；DFlash2 代码不限制但文件是按 8 训的 |
| 2 温度 | ✅ 有收益，随深度衰减 | 短 prompt **+20.5%**；全深度复测 65536 +12~15%、131072 +2~10%、262144 淹没在噪声里 |
| 6 重算 A 组 | ❌ 不适用 | A 组是 RustingStrata（Rust/Vulkan）的分析，本仓库没有任何 Rust 代码 |
| 12 理解 nib 141 | ✅ 已量化差距 | 我们 **1,277 launches** vs nib **288–452**（差 2.8–4.4 倍）；CONCAT 全家 202 次占 16% |
| 9 量化对比 | ✅ 已在该配方 | 我们**就是** NVFP4-Mixed（L0–19 NVFP4 + L20–23 Q8_0，16.42 GiB），没有可换的 |
| 11 shortlist head | ❌ 不建议做 | 上限 4–17%，且 `d2t` 机制已存在、只缺兼容的 drafter 导出 |
>
> **14 步全部有结论。** 过程中新增的可执行项：`n_max=3` 比 5 快 +9.2%（见第 11 步）。
>
> ### 这些最优参数能否自适应（2026-12-01 追加）
>
> 逐个看，只有两个天然是自适应的，一个**理论上可以但缺信号**，其余三个不该自适应。
>
> | 参数 | 最优值 | 能否自适应 | 理由 |
> |---|---|---|---|
> | 温度 | 0.6 | **不该** | 温度是语义选择（创意 vs 精确），不是性能旋钮；把它自动化等于替用户决定输出风格 |
> | `n_max` | 3 | **理论上可以，但缺信号** | 见下 |
> | `-ub` | 1536 | **不该** | 影响显存占用与 prefill 吞吐，是部署决策；自动改会让显存预算不可预测 |
> | ngram `n_min` | 0 | **已经自适应** | `n_min` 是下限，实际草稿长度随匹配长度变化 |
> | far tile 宽度 | 按深度 | **已经自适应** | `fattn.cu:273` 按 `n_kv >= 16384 && Q->ne[1] >= 1024` 切换 |
> | far 反量化 | 按类型/深度 | **已经自适应** | 按缓存类型与 `n_kv` 门控 |
>
> **为什么 `n_max` 缺信号**：
> 1. **DFlash2 没有 confidence head。** `dspark.cpp:259-260` 写着「confidence head is optional」，而我们的
>    DFlash2 drafter 元数据里只有 `selector_rank` / `selector_top_k`，没有 `conf_proj`。
>    DSpark 可以用 `--spec-draft-p-min` 做置信度截断（`speculative.cpp:3643`），**DFlash2 不在那个列表里**。
> 2. **没有逐轮的接受率反馈。** server 只在请求结束时打印一次聚合值
>    （`draft acceptance = 0.287 (231 accepted / 804 generated)`），进程内没有滚动窗口。
> 3. **但 prompt 之间的差异是真实的、可观的**：`n_max=3` 下 code 44.9% / prose 58.3% / 中文 49.5%，
>    跨度 13.4 个百分点；`n_max=5` 下跨度 8.5 个百分点。差异足够大，值得按场景切换——
>    只是**判据在请求开始前拿不到**（要等一批草稿跑完才知道这一篇好不好猜）。
>
> **能做的近似**：请求内前 N 轮用固定的 3，统计滚动接受率，若持续 > 55% 则放宽到 5、若 < 40% 收紧到 2。
> 这需要改 `speculative.cpp`（`n_max` 是 `impl` 的成员，`speculative.cpp:1382/1598` 直接读），约 100 行，
> 而且收益上限有限：`n_max` 从 5 到 3 只值 9.2%，自适应再好也就在 2–5 之间找，天花板大约 +3~5%。
> **判断：不值得做**，除非先把 code 场景单独设 5 这种「按场景静态切换」用起来。
>
> ### `-ub` 与温度的交叉：没有交叉效应（2026-12-01 追加）
>
> 262144 档、~30k prompt、temp 0.6、n_max 3：
>
> | `-ub` | prefill tok/s | 写入 tok/s | 组内极差 |
> |---:|---:|---:|---:|
> | 1024 | **2,861**（2,860 / 2,861） | 85.3 | 8.5% |
> | 1536 | 2,635（2,621 / 2,648） | **97.5** | 4.8% |
>
> **prefill 偏好 1024（+8.6%，两次复现到 0.04%），写入偏好 1536（+14.3%）。** 温度从 1.0 换到 0.6
> 没有改变这个格局，所以两者无交叉：1536 仍是均衡档，1024 仍是「一次性长文档」档。
> 与 README 里那张表的原结论一致（那里 1024 的 prefill 是 2,710、1536 是 2,525）。
>
> ### 真实任务验证：合成 prompt 的排序不能直接外推（2026-12-01 追加）
>
> 五个贴近实际使用的任务（262144 档、temp 0.6、n_max 3）：
>
> | 任务 | decode tok/s | 接受率 | 输出 token |
> |---|---:|---:|---:|
> | 1 代码生成 | 95.9 | 52.9% | 908 |
> | 2 代码解释 | **96.4** | **54.2%** | 487 |
> | 3 散文 | 79.2 | 37.6% | 447 |
> | 4 中文 | **67.2** | **25.3%** | 367 |
> | 5 长文摘要（441 token prompt） | 77.0 | 34.8% | 225 |
>
> **与之前用合成 prompt 扫出来的排序差别很大**：合成 prompt 上 code 44.9% / prose 58.3% / 中文 49.5%，
> 真实任务上变成 code **53-54%**、prose **37.6%**、中文 **25.3%**。代码任务比合成时更好，散文和中文差得多，
> **中文是最弱项（25.3%）**——这恰好解释了为什么 ngram 在中文上提升最大（§第 1 步 +15%）：DFlash2 在中文上本来就弱。
>
> **`n_max=5` 在真实任务上全面更差**（同一组任务、同一配置，只改 `INK_NMAX`）：
> 95.9→91.9 / 96.4→96.2 / 79.2→71.2 / 67.2→66.4 / 77.0→77.7，**平均 −3.0%**。
> 这推翻了「代码场景用 5」的建议——真实代码任务上 3 也更好。
> 原因可能是合成 prompt 只有 256 token 输出，而真实任务是 200-900 token，长输出里后期接受率会下降，
> 加宽草稿只是加重验证负担。
>
> **方法结论**：这一轮所有参数排序都应该以真实任务为准，合成 prompt 只适合做快速的 A/B 初筛。
>
> #### 同一组真实任务上 `INK_SPEC=ngram` 不可用（2026-12-01 追加）
>
> 合成 prompt 上 ngram 是 +7.9%，所以拿它跑同一组真实任务，结果**输出为空**：
>
> | 任务 | decode | 报告的接受率 | 输出 token | content 长度 |
> |---|---:|---:|---:|---:|
> | 1 代码生成 | 80.2 | 100.0% | 2048 | **0** |
> | 2 代码解释 | 78.9 | 100.0% | 2048 | **0** |
> | 3 散文 | 80.2 | 100.0% | 2048 | **0** |
> | 4 中文 | 79.1 | 100.0% | 2048 | **0** |
> | 5 长文摘要 | 74.2 | 100.0% | 2048 | **0** |
>
> 五个任务全部 `finish_reason: length`、`content` 与 `reasoning_content` 都为空。server 日志显示
> `n_gen = 1832`、`draft acceptance = 1.00000 (1800/1800)`、`mean len = 9.00`——它确实生成了近 2000 个 token，
> 但这些 token 没有变成可解析的内容。`accept 100%` 也说明 ngram 的统计口径与 DFlash2 不同（没有真 drafter，
> 接受率恒为 1）。
>
> **判断：`INK_SPEC=ngram` 在思考模式下产生退化输出，不能用于真实任务。** 之前那个 +7.9% 是在
> `bench_spec.py` 的 256-token 短输出上测的，那里没有触发这个问题。要启用 ngram 需要先查清它与
> `reasoning_effort: none` / `--no-reasoning-preserve` 的交互——这是一条独立的问题，不是参数选择。
> `start.bat` 里 `INK_SPEC=ngram` 的说明应当降级为「仅短输出场景实测有效」。
>
> **是不是温度 0.6 造成的？不是。** 三组对照，同一 prompt（三段话讲雨影）、`max_tokens` 600：
>
> | 配置 | finish_reason | content | reasoning |
> |---|---|---:|---:|
> | **DFlash2 + temp 1.0** | **stop** | **1,551 字符** | 788 字符 |
> | ngram + temp 1.0 | length | 17 字符 | 0 |
> | ngram + temp 0.6 | length | 0 字符 | 0 |
>
> DFlash2 在 temp 1.0 下完全正常（1,551 字符、正常结束），所以**问题在 ngram，不在温度**。
> 温度只是把它从「17 字符」推到「0 字符」，是加重而不是成因。ngram 与思考模式的交互才是根因，
> 与 §第 2 步的温度实验无关。
> 另外 §0.0 的配置速览也已过期：默认是 DFlash2 / `-ub 1536`，不是 DSpark / `-ub 2048`。

### 第 -1 步：换 hot31k drafter（30 分钟）⭐ 最省事

```bash
# 下载 https://huggingface.co/cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF
# 只改 -md 指向它，其余不动
# 看日志有没有 "DFlash using d2t mapping (draft_vocab_size = 31740)"
# 验收：code / 中文 / 散文 三类各自 tok/s 与接受率 vs 现在的 136.39
# 注意：n-max 要重扫（降维后 draft 变便宜，最优宽度可能变大）
```

> **2026-12-01 实测：不可用。** 文件能从 hf-mirror 下（415 MiB，28 秒），但加载失败：
> `check_tensor_dims: tensor 'joint_proj.weight' has wrong shape; expected 2816, 768, got 5120, 768`。
> `load_tensors_dspark`（`dspark.cpp:123`）建 `{n_embd + 2*rank, 3*rank}` = 2,816×768，
> `load_tensors_layers_dsv4`（`dspark.cpp:223`）建 `{2*rank + 2*n_embd, 3*rank}` = 5,120×768 —— 文件是后者。
> 也就是说这个 drafter 按 DeepSeek-V4 backbone 的布局训练，本分支把 `VARIANT_DSPARK` 路由到前者
> （`dflash.cpp:121`）。要么重新导出，要么加一条接受 dsv4 形状的路径，不是改参数能解决的。

详见 §2.0。

### 第 0 步：加一个参数（10 分钟）⭐ 先做这个

```bash
# 在现有最优命令上加：
--spec-draft-sampling probabilistic
# 确认 p_min = 0（默认就是）
# 验收：temp 1.0 下接受率 vs 66.2%
```

> **2026-12-01 实测：负收益，不要开。** 三种 prompt（code / prose / 中文，各 256 token）：
> 接受率 36.3 → **51.3%**，但 decode 82.2/67.4/63.8 → 41.3/33.7/34.8 tok/s，合计 **−48.5%**。
> 原因是 `speculative.cpp:1605` 的 `all_outputs` 被 probabilistic 强制为真，每个 block 位置都要出 logits。
> 要重启这项，前提是先把 `all_outputs` 解耦，那是改代码。

如果提到 75%+，按算术 136 → 155+。

### 第 1 步：五种 ngram（半天）

```bash
# 用代码场景，逐个测
--spec-type ngram-mod        # 优先：n_min=48，为代码设计
--spec-type ngram-map-k4v
--spec-type ngram-cache
--spec-type ngram-simple
--spec-type ngram-map-k
# 验收：哪个在代码场景下 > 136.39
```

> **2026-12-01 实测：`ngram-mod` 有收益，但默认的 `n_min` 是坑。** 同样三种 prompt：
> `n_min=48`（默认）合计 212.5 vs 基线 213.4（**−0.4%**，接受率 28.7%）；
> `n_min=0` 合计 **230.3（+7.9%）**，接受率 42.9%，中文 63.8 → 73.4（**+15%**）。
> 命令：`--spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 8`。
> 优点是不需要 drafter、不占显存；缺点是 mean draft 2.57（DFlash2 是 4.85），长可预测文本上 DFlash2 仍更强。
> 已进 `start.bat` 的 `INK_SPEC=ngram`。

### 第 2 步：温度实验（1 小时）

```bash
# --temp 0.6 / 0.8 对比 1.0，看接受率与质量
# 验收：给出「接受率 × 质量」的权衡表
```

> **2026-12-01 实测：temp 0.6 是这一轮最大的单项收益，且质量没有退化。** 三种 prompt（code / prose / 中文，各 256 token）：
>
> | 温度 | code | prose | 中文 | 合计 | 接受率 |
> |---|---:|---:|---:|---:|---:|
> | 1.0（当前默认） | 82.2 | 67.4 | 63.8 | 213.4 | 36.3% |
> | 0.8 | 86.8 | 76.7 | 68.8 | 232.3（+8.9%） | 38.9% |
> | **0.6** | **102.0** | **82.9** | **72.3** | **257.2（+20.5%）** | **52.1%** |
>
> 质量核对（同一 prompt，散文任务，`finish_reason: stop`，两个温度都答对）：
> temp 1.0 → 88.5 tok/s / 接受率 38.8% / 思考 916 字符；temp 0.6 → **113.3 tok/s（+28%）** / 55.8% / 思考 1,044 字符。
> **思考长度没有变短**，所以不是「退化成近似 argmax 换接受率」的假收益；两个回答的内容都准确，0.6 的措辞更直接。
>
> 注意接受率不是随温度平滑单调（0.8 只涨 2.6 点、0.6 涨 15.8 点），0.6 处像是跨过了一个分界。
> 建议：把 `start.bat` 的默认 `--temp` 从 1.0 改成 0.6，同时保留环境变量可覆盖。
>
> **全深度复测（2026-12-01）：收益随深度衰减，短 prompt 的 +20.5% 不能外推。** 用 `bench_table.py` 扫三档上下文，
> 每格 3 次重复（`INK_UB=1536`，DFlash2）：
>
> | 档位/深度 | temp 1.0 | temp 0.6 | 变化 | 组内极差 |
> |---|---:|---:|---:|---:|
> | 65536 ~2k | 88.4 | 102.1 | **+15.5%** | 28.0% |
> | 65536 ~30k | 87.5 | 98.4 | **+12.5%** | 23.8% |
> | 131072 ~2k | 92.3 | 94.1 | +2.0% | 16.8% |
> | 131072 ~30k | 80.8 | 88.6 | **+9.7%** | 19.1% |
> | 262144 ~30k | 92.3 | 81.8 | **−11.4%** | 17.0% |
> | 262144 ~170k | 54.9 | 61.4 | **+11.8%** | 12.3% |
>
> 6 格里 5 格为正、1 格为负。那个负格子（262144 ~30k）是噪声不是效应：temp 0.6 的 rep2 读到 90.3 tok/s，
> 与 temp 1.0 的三次（89.4 / 92.9 / 94.7）同区间，而 rep1/rep3 掉到 76.5 / 78.7，组内极差 17%。
> 但整体幅度确实从 65536 的 +12~15% 衰减到 131072 的 +2~10%，到 262144 已经淹没在噪声里。
> 所以 0.6 仍作默认（期望值为正），但不要期待长上下文上还有 20%。

### 第 3 步：`p_split` 语义（1 小时，读代码）

```bash
# common.h:348  p_split = 0.1f  "speculative decoding split probability"
# NOTES-local.md 里完全没提过这个参数
# 验收：搞清它控制什么，能否调
```

> **2026-12-01 读代码：死参数，调不了也不用调。** 全仓库只有两处碰它：`common/arg.cpp:4282` 解析、
> `examples/speculative/speculative.cpp:72` 读一次。而那一处的用法是
> `if (n_seq_cur < n_seq_dft && cur_p->data[f].p > p_draft_split)`（`:546`），其中 `n_seq_dft = params.n_parallel`。
> 我们跑 `-np 1`，所以 `n_seq_dft = 1`，条件恒假。**它的语义是「分裂一条草稿分支的概率阈值」，只在多路并行草稿树
> （`n_parallel > 1`）时生效**，而且只在 `examples/speculative` 那个独立示例里，`llama-server` 根本不读它。
> 单请求场景下它是纯粹的死参数。

### 第 4 步：probabilistic 的成本（半天）

```bash
# speculative.cpp:1605 显示 probabilistic 会强制 all_outputs
# 意味着多算 logits
# 验收：给出「接受率提升 vs 多算 logits」的净值
```

### 第 5 步：核实 `mix_rows`（半天）

```bash
# 数验证批图里的 CONT/PERMUTE 次数
GGML_CUDA_INK2_TRACE=1 llama-server ... -p 0 -n 64
# 对比 n_tokens=1（decode）与 n_tokens=6（verify）的 CONT 计数
# 验收：若 verify 的 CONT >> decode，§3.1 成立

> **2026-12-01 实测：假设不成立。** `GGML_CUDA_INK2_TRACE=1` 数出来：decode 图（`-p 0 -n 32`）1,277 launches /
> **1 次 CONT**；verify 图（server + DFlash2，接受率 72%、mean len 4.60）1,216 launches / **0 次 CONT**。
> verify 比 decode 还少。decode 那 1 次是 `mix_rows` 对单 token 的正常拷贝（`inkling2.cpp:545`）。
> 另外 verify 图的 launch 数比 decode 步还少，这正是投机解码在这里能赚的原因。
> 方法提醒：server 自己不会打印 `TRACE=1` 的直方图（那是 exit handler），`TRACE_AT` 只对 `=3` 生效；
> 用 `TRACE=1` + `TRACE_AT=3` 才打得出。

# 检查 n_q / n_states 实际值
# 在 ggml_cuda_ink2_match_mix 里打印，或看 layer.attn_res_query 的 ne[1]
# 验收：若 n_q > 3 或 n_states > 6，融合不命中，就是这里
```

### 第 6 步：重算 A 组（半天）

```bash
# 用当前 n=5 / 66.2% 重测 A1（验证批 attention）和 A3（moe_gemv 倍数）
# 验收：给出新的每 step / 每 token 分解表
```

> **2026-12-01 读代码：这一步不适用于 llama.cpp 路线。** A 组的对象是 RustingStrata（Rust + Vulkan）：
> A1 引用 `src/inkling2/forward/device.rs:1137`、A3 引用 `src/vulkan/shaders/ink_moe_gemv.comp`，
> 而本仓库里 `find . -name "*.rs"` 为空，没有任何 Rust 代码。那份分析属于 Strata 路线，重算它不会改变 llama.cpp 的任何东西。
> llama.cpp 侧对应的度量已经在 §1.3（decode 逐 op）与 §1.8（prefill 逐图）里做过了。

### 第 7 步：`wo_ud` 字节数（1 小时）

```bash
# tracer 里看 MUL_MAT bf16 的实际字节数
# 确认是不是 3090-turbo 说的 680 MB/step
# 验收：给出 wo_ud 占每步读取总量的百分比
```

### 第 8 步：核实 4-D transpose（半天）

```bash
# 在 ggml_cpy_scalar_cuda 入口打印 can_be_transposed
# 验收：确认 line 306 走的是标量还是 tiled 分支

> **2026-12-01 实测：已跑满带宽，不是目标。** `GGML_CUDA_INK2_CPY_DBG=1` 显示主 prefill 图里那 1,033 次 CONT 是
> `ne 1025 12 1536`、`nb02 = nb01*24` 的跨步视图，搬 18,432 行 × 4,100 字节 = **151 MB/次**，
> 138 µs 即 **1,094 GB/s**，已在卡的流式带宽之上。它走的是 `cudaMemcpy2DAsync`（`cpy.cu:499`），不是标量内核。
> 一条按行向量化的替代实现（每线程 16 字节）困惑度逐位一致但**端到端零变化**，已回退。
```

### 第 9 步：量化对比（半天）

```bash
# 用 nib 的 NVFP4-Mixed (L0-19 NVFP4 + L20-23 Q8_0)
# 对比现在的 UD-Q4_K_XL，看 KLD 和接受率
# 验收：KLD 是否从 0.0107 降到 0.0033
```

> **2026-12-01 查元数据：我们已经在用 NVFP4-Mixed，这一步没有可换的东西。**
> 逐张量数 `Inkling-2-Mini-UD-Q4_K_XL-old.gguf` 的专家类型：
>
> | 层 | 专家张量类型 |
> |---|---|
> | 0–19（20 层） | **NVFP4** |
> | 20–23（4 层） | **Q8_0** |
> | 全模型合计 | NVFP4 40 张、Q8_0 154 张、F32 508 张、BF16 32 张 |
>
> 这正是 §8 表里 `NVFP4-Mixed` 的定义（`L0–19` NVFP4 + `L20–23` Q8_0，17.63 GB / 16.42 GiB），
> 而我们的文件是 16.42 GiB。所以文档说的「KLD 0.0107 → 0.0033」是**换到 NVFP4-Mixed 前后**的对比，
> 我们已经在 0.0033 那一侧。要再降 KLD 得换别的配方（`NVFP4-23` / `NVFP4-All` / GSQ-RCO），
> 那些是**质量换体积**的方向，不是速度方向，与本文的 decode 目标无关。

### 第 10 步：DFlash2 block_size（半天）

```bash
# 查 dspark 模型元数据的 block_size，看能否改
# 验收：能否构造 block_size=4 的 drafter
```

> **2026-12-01 读代码 + 查元数据：不能。** 两条路都堵：
> 1. **DSpark 路径硬编码 8**：`dspark.cpp:86` 的 `if (hparams.dflash_block_size != 8 || ...)` 直接抛
>    `invalid Inkling2 DSpark metadata`。要支持别的值得改这个断言，还要确认 `dspark_mask_embd`
>    （`{n_embd, block_size-1}`）之后的所有地方都跟着变。
> 2. **DFlash2 代码不限制，但文件是 8 训练的**：`dflash2.cpp:9` 只要求 `block_size > 0`，我们的 drafter
>    （`dflash.block_size = 8`、`selector_rank = 256`、`selector_top_k = 16`）是按 8 训的。
>    block_size 是训练时的属性，不是推理时的旋钮——要 4 就得重新训练一个 drafter。
> 结论：这条不是配置问题，是训练成本问题。

### 第 11 步：shortlist head（2-3 天）

```bash
# 给 drafter 加 32k shortlist，draft logits 只在这上面算
# 验收：draft 每轮成本是否下降，接受率是否上升
```

> **2026-12-01 可行性评估：收益上限太低，不建议做。** 两个理由。
>
> **一、draft 侧的计算不是瓶颈。** 用 `--spec-draft-n-max` 从 5 降到 3（草稿工作量约 −40%）测三种 prompt：
>
> | n_max | code | prose | 中文 | 合计 | 接受率 |
> |---|---:|---:|---:|---:|---:|
> | 5 | 90.1 | 79.4 | 87.0 | 256.5 | 42.5% |
> | 3 | 85.4 | 102.5 | 92.1 | **280.0（+9.2%）** | 50.4% |
>
> 工作量降 40%，时间只变 9%，说明 decode 时间里有**大量与草稿数无关的固定开销**（每 token 的主模型前向）。
> shortlist head 只缩 draft 的 logits 那一小段，碰不到固定开销，也碰不到验证批。
> 即便 draft logits 占到 decode 的 20%（乐观），把它缩到 1/6 也只省 16.7%；若实际占 5%（更可能），只省 4.2%。
>
> **二、机制已经存在，缺的是模型。** `dflash.cpp:111-117` 已经支持 `d2t` 降维 drafter
> （`n_vocab_draft = d2t_meta->ne[0]`，日志会打 `DFlash using d2t mapping`），shortlist head 想解决的问题
> 就是它。缺的只是一个形状兼容的降维 drafter——而 hot31k 那个不兼容（见第 -1 步）。
> 所以这条路的正确形态不是「写 2–3 天代码」，而是「等一个兼容的 d2t drafter 导出」。
>
> **顺带一个可立即采用的发现：`n_max` 的最优值不是 5。** 完整扫 1–6（`INK_TEMP=0.6`，三种 prompt 各 256 token）：
>
> | n_max | code | prose | 中文 | 合计 | 接受率 |
> |---:|---:|---:|---:|---:|---:|
> | 1 | 78.4 | 85.9 | 86.7 | 251.0 | 57.4% |
> | 2 | 92.0 | 91.4 | 88.5 | 271.9 | 55.9% |
> | **3** | 85.4 | **102.5** | **92.1** | **280.0** | 50.4% |
> | 4 | 85.1 | 101.2 | 89.1 | 275.4 | 42.2% |
> | 5（当前默认） | 90.1 | 79.4 | 87.0 | 256.5 | 42.5% |
> | 6 | 73.5 | 95.0 | 76.6 | 245.1 | 30.9% |
>
> 接受率随 `n_max` 单调下降（草稿越长越难全中，57.4% → 30.9%），但吞吐在 **3 处见顶**（280.0），
> 比当前的 5 高 **+9.2%**。只有 code 场景偏好 5（90.1 vs 85.4），其余两档都是 3 明显更好。
> 这与「draft 侧不是瓶颈」一致：加长草稿主要是在增加验证成本，而不是提高有效产出。

### 第 12 步：理解 nib 的非投机 141（持续）

```bash
# 对比 nib 的 288-452 launch vs 你的 1,213 launch（不是 12,464 节点）
# 找哪些 op 还能融合
# 参考 §4.3 SoA 重排、§4.4 零 spill
```

> **2026-12-01 实测：我们的 decode 图是 1,277 launches，nib 是 288–452，差 2.8–4.4 倍。**
> `GGML_CUDA_INK2_TRACE=1 llama-bench -p 0 -n 32` 数出来的构成，按「每层一次」归类：
>
> | op | 次数 | 折算每层 |
> |---|---:|---:|
> | FUSED CONCAT x6 / x7 / x10 | 88 + 62 + 52 = **202** | 4.2 |
> | FUSED RMS_NORM x2 | 154 | 3.2 |
> | GET_ROWS | 49 | 1.0 |
> | MUL_MAT q8_0 k3072 n2304 | 48 | 1.0 |
> | MUL_MAT f32 k2304 n128（router） | 48 | 1.0 |
> | FUSED SIGMOID x8 / x2、FUSED SCALE x9、FUSED PAD x9、FUSED MUL x8 | 各 48 | 5.0 |
>
> **CONCAT 全家 202 次占 16%，是最大的单一类别**；它们已经各自融合到 6–10 个节点，但「每层 4.2 个融合组」
> 这个结构本身还在。nib 作为零框架自建引擎没有 ggml 的通用图，能把每层压到 6–9 个 kernel（48×6–9 = 288–432）。
> 所以差距不在「某个 op 没融合」，而在「每层有多少个独立的 op 类别」——要追平需要跨类别合并（比如把
> CONCAT + RMS_NORM + router 这条链做成一个 kernel），不是继续加融合位。
> 注：这条路的收益与 §4.6 的「非投机 89.4 → 141 需要 +58%」是同一件事，不是新发现。

---

## 10.5 Arcan 实测（2026-12-01）：构建通过，跑不起来，且它要的模型与我们不同

`Azcar15/Arcan` 是一个**零框架的原生 HIP 引擎**（C++ + 纯 Python 驱动，不用 llama.cpp / ggml / PyTorch / rocBLAS），
自称在 **RX 7900 XT 20 GB / Windows / ROCm 6.2** 上做到 **无投机 158.9 tok/s**、256k 上下文 101 tok/s、
prefill 4k **6,616 tok/s**。数字比我们高得多，所以实测了一遍。

### 构建：成功，但要绕两个坑

| 问题 | 现象 | 处理 |
|---|---|---|
| Visual Studio 路径 | `scripts/build-inkling.cmd` 只找 `Program Files` 下的 VS 2022，本机的在 `Program Files (x86)\Microsoft Visual Studio\18\BuildTools` | 显式 `set VCVARS=<path>\vcvars64.bat` |
| **ROCm 6.4 汇编器拒绝 `glc dlc`** | `kernels/inkling_wmma.hip.hpp:326` 的 `global_load_b32 %0, %1, %2 glc dlc` 报 `invalid operand for instruction`，4 处 | 这是 6.2 → 6.4 的语法收紧。试过 `%0, %1 glc dlc`、`%0, %1, %2 glc`、`%0, %1, off glc` 全部不合法 |

最终用 `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)` 替代，**语义上是对的**（这两处读的是
跨 block 同步屏障 `mega_bar` / `done_ctrl`，需要绕过 L1 的可见性保证，acquire 语义给的就是这个）。构建通过，
三个 DLL 正常产出（`inkling_decode.dll` 15 MB、`inkling_experts.dll` 3.4 MB、`inkling_loop_controls.dll` 865 KB）。

### 模型格式：它要 `inkling2_loop`，我们的 `inkling2` 不行

`scripts/run_inkling.py:294` 硬性检查 `general.architecture == "inkling2_loop"`，并且假设：

| 项 | Arcan 要求 | 我们的 `UD-Q4_K_XL-old.gguf` |
|---|---:|---:|
| `block_count` | **24** | **48** |
| `sliding_window_pattern` | `[T,T,T,T,T,F] * 4`（24 项） | `[T,T,T,T,T,F] * 8`（48 项） |
| `loop.start` / `loop.end` / `loop.count` | 6 / 18 / 3 | 6 / 18 / 3 ✅ |
| 其余（n_embd 2304、128 专家、top-8、head 24/8、key/value 128 等） | — | 全部一致 ✅ |

**结论：这是同一个模型的两个导出。** 我们是 48 层**展开**的（24 物理层 × 3 遍循环被物理展开），
Arcan 要 24 层**折叠**的。所有循环参数完全一致，只有层数是 3 倍关系。

### 下载的两个 loop 模型

用 `aria2c -x16 -s16 -k4M`（hf-mirror 上约 58 MB/s，16.42 GiB 约 5 分钟）：

| 文件 | 大小 | 结果 |
|---|---:|---|
| `Inkling-2-Mini-IQ4_NL.gguf`（austindixson） | 14.08 GiB | ❌ **dense 权重也是 IQ4_NL**（177 个张量），而 Arcan 的 `tensor_q8_or_bf16` 只接受 Q8_0(8) / BF16(30) |
| `Inkling-2-Mini-Prime-NVFP4-Q8_0.gguf`（km6slf） | 16.42 GiB | ✅ **架构与张量类型全部通过** |

### 卡住的地方：`repack_q8` 读空指针

```
OSError: exception: access violation reading 0x0000000000000000
  at check(repack_q8(staging, ptr, r, c, device.stream), "repacking Q8 projection")
```

**已排除**：
1. **显存不足** —— 加了预算打印：`resident 16.41 GiB, cache 0.14, scratch 0.13, staging 0.02, free 23.83 GiB`，余量充足
2. **repack 特有** —— 用 `INKLING_NO_REPACK=1` 跳过 repack 后，崩溃点**后移到 `inkling_session_create_ex`**，同样空指针
3. **我改的那两个 load 函数** —— 换成 acquire 语义后仍然崩

所以是 `inkling_decode.dll` 内部某处读空指针，与移植改动无关。

### 判断：不值得继续

**三条理由**：

1. **它要换模型。** 我们的 `UD-Q4_K_XL-old.gguf`（`inkling2`，48 层）用不了；要跑 Arcan 得用
   `Inkling-2-Mini-Prime-NVFP4-Q8_0.gguf`（`inkling2_loop`，24 层）。而那个模型是 **Q8_0 dense**，比我们的
   NVFP4-Mixed 大，质量与速度的权衡要重做一遍。
2. **它没有投机解码。** README 明写「zero speculative decoding / MTP」，那 158.9 tok/s 是**纯基础性能**。
   我们靠 DFlash2 拿到的 1.3–1.5× 它没有；要对比就得拿它的 158.9 对我们的**无投机** 89–96。
3. **它的环境不同。** ROCm **6.2**（我们 6.4）、**7900 XT 20 GB**（我们 7900 XTX 24 GB）、原生驱动。
   在 6.4 上已经证明需要改源码才能编译，运行时还有未解决的空指针。

**如果将来要再试**，最短路径是：装 ROCm 6.2 → 用它原始（未打补丁）的源码构建 → 用 `inkling2_loop` 模型。
不要试图在 6.4 上修它。

### 保留的东西

- `/d/software/arcan`（21 MB，已构建，含我的两处补丁）
- `/d/software/llama_cpp/model/inkling2/loop/` 下两个 loop 模型（共 30.5 GiB）—— **已于 2026-12-02 删除**，
  见 §10.6 末尾的清理记录

---

## 10.6 liedwardtw/Strata 实测（2026-12-02）：本机构建通过，110 tok/s 与正确输出不能同时拿到

`liedwardtw/Strata`（HEAD `9246dd6`，2026-11-29）是 §10.5 Arcan 之外**第二个专门针对 RX 7900 XTX +
Windows 原生 HIP 做的 Inkling-2 引擎**。它基于 `Niko1221/Strata` 的 `ik2` 后端（PR #6506，原本是 NVIDIA
3090 上 120-124 tok/s 的引擎），移植到 gfx1100 并做了一整套 RDNA3 优化。公开数字很猛：

| 场景 | 它宣称 |
|---|---:|
| AR decode @ 4k | 102 |
| AR decode @ 256k | **141.8** |
| AR decode @ 640k | 68.88 |
| Prefill @ 16k | **3021** |
| DSpark（结构化 prompt） | 243-265 |
| llama.cpp V3 基线（同卡） | 44.5 decode / 539 prefill |

因为它和我们是**同一块卡、同一个模型、同一个 Windows HIP**，值得完整实测。

### 10.6.1 构建：三个阻断，都能解

仓库自带的 `scripts/build-windows-hip.ps1` 在本机直接失败。三个问题按出现顺序：

| # | 问题 | 现象 | 处理 |
|---|---|---|---|
| 1 | `hipBLAS` 6.4 的 API 分裂 | `hipblasGemmEx` 的 9 个调用点报 `no known conversion from 'hipDataType' to 'hipblasDatatype_t'` | 引擎的 `engine/include/strata/hip_compat/cublas_v2.h` 漏了 `#define HIPBLAS_V2`。hipBLAS 2.x 在一个头文件里放两套 API，只有定义了 V2 宏才暴露 `hipDataType` 版。补上即可（同仓库 `engine/include/strata/platform/hip_compat/cublas_v2.h` 早就这么做了） |
| 2 | `HIP_DEVICE_LIB_PATH` 路径不对 | 构建脚本写 `<sdk>\lib\llvm\amdgcn\bitcode`，ROCm 6.4 的实际位置是 `<sdk>\amdgcn\bitcode` | 自己的 cmake 调用里改路径 |
| 3 | `mt.exe` 不在 PATH | 链接期 `lld-link: error: unable to find mt.exe in PATH` | 在 `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64`，vcvars 不会加它，手动加进 PATH |

另外脚本本身有两个坑：`-RocmSdk 'C:\Program Files\AMD\ROCm\6.4'` 带空格会被 PowerShell 当成多个位置参数
（必须写进 `.ps1` 包装脚本，不能用 `-File` 直接传）；脚本只 `Select-Object -Last 5` 显示 cmake 输出，真错误会被吞掉。

**解决后构建成功**：`strata-ik2.exe` 7.2 MB（Release 正常大小，Debug 会是 30 MB），`--version` 打印
`strata-inkling 0.1.64`。

### 10.6.2 模型：它要 `inkling2`（48 层展开），不是 `inkling2_loop`

这一点和 Arcan **正好相反**，也是这次能真正跑起来的原因：

| 项 | Arcan 要 | Strata fork 要 | 我们的 `UD-Q4_K_XL-old.gguf` |
|---|---|---|---|
| `general.architecture` | `inkling2_loop` | **`inkling2`** | OK `inkling2` |
| `block_count` | 24 | **48** | OK 48 |
| `loop.count` / `start` / `end` | 3 / 6 / 18 | 3 / 6 / 18 | OK 一致 |

引擎的 `model_family_from_arch()`（`engine/include/strata/artifact/model_family.hpp:27`）只认
`"inkling2"`，元数据前缀硬编码为 `"inkling2."`（`ik2_engine.cu:5896`）。

**顺带确认了同一模型的两个导出**：`UD-Q4_K_XL-mainline.gguf` 是 `inkling2_loop`（24 层折叠，前缀
`inkling2_loop.`），`UD-Q4_K_XL-old.gguf` 是 `inkling2`（48 层展开，前缀 `inkling2.`）。抽了 5 个张量
（`blk.0.ffn_gate_up_exps.weight`、`blk.0.attn_q.weight`、`output.weight`、`token_embd.weight`、
`blk.23.ffn_down_exps.weight`）做 SHA256，**字节完全一致**，只有元数据和层数描述不同。

### 10.6.3 INT4 sidecar：转换工具可用，但要修两处

它不用 GGUF 原始量化格式，而是**离线转成 rotated-int4 sidecar**（Hadamard H256 旋转 + per-128 scale，
布局是 WMMA iu4 能直接吃的 `Wp`/`Wh`/`WS` 三段）。`tools/int4/` 下有 4 个转换脚本。

| 脚本 | 用途 | 本机问题 |
|---|---|---|
| `nvfp4_to_int4.py` | L0-19 的 NVFP4 专家 -> int4 | OK 直接可用。128 专家 x 20 层 x 2 role，约 17 分钟 |
| `q8_to_int4_l20.py` | L20-23 的 Q8_0 专家 -> int4 | 路径写死在文件顶部（`SRC`/`OUT`），要 import 后覆盖模块变量 |
| `q8_dense_to_int4.py` | dense 投影 + 输出头 -> int4 | 读 `inkling2.` 前缀，所以**必须喂 `old.gguf`**（喂 mainline 会 `int() argument must be ... not 'NoneType'`） |
| `validate_int4_dense.py` | 校验 | OK 可用 |

**产物格式坑**：`nvfp4_to_int4.py` 写 `.npy`，`q8_dense_to_int4.py` 写裸 `.bin`，而引擎只读裸 `.bin`
（`ik2_engine.cu` 的 `rd()` 用 `pread`）。专家那批需要额外 `np.load().tofile()` 转一次。

最终产物：

| 目录 | 大小 | 内容 |
|---|---:|---|
| `int4-bin/` | 13 GB | 144 个文件（24 层 x 2 role x Wp/Wh/WS） |
| `int4-dense-bin/` | 547 MB | 168 个 dense + 3 个 head |
| `ik2pack/tokenizer/` | 9.5 MB | 用 `terminal/tools/strata_tokenizer.py` 从 GGUF 生成，往返校验 16/16 通过 |

### 10.6.4 实测：110 tok/s 与正确输出，只能二选一

native serve 能起（`/health` 报 `loaded: true`、`max_context` 正确），OpenAI API 可调。但**输出和速度
不能同时正常**：

| 配置 | decode（4k ctx, 31 token） | 输出 |
|---|---:|---|
| `IK2_INT4_DENSE=1` | **110.8 tok/s** | NO 空内容 / 重复 token（`finish_reason: length`） |
| `IK2_INT4_DENSE=0` | 16.1 tok/s | OK 正确（Paris / 4 / 绝对零度都对） |

**这不是我的改动造成的**：`git stash` 掉全部改动、编译作者原版代码，`dense=1` 同样乱码。

### 10.6.5 定位过程：`wo`（attn_output）是坏的，且只在 nw=12

用 `IK2_IDR_ONLY` 环境变量逐个角色 bisect（我给 `attach` 加的一行）：

| 只挂这个角色 | 结果 |
|---|---|
| `wqrg` | OK 正常 |
| `wk` | OK 正常 |
| `wo` | NO 乱码 |

`wo` 的形状是 `[C=2304][HD=3072]`，即 K=3072 -> 内核的 `nw = K/256 = 12`；其他角色 K=2304 -> `nw=9`。
**只有 nw=12 那条实例化路径是坏的**（`int4_dense_rot` 的 `IDR_LAUNCH(12, 0)`，`ik2_kernels.cu:9876`）。

已排除的原因：

1. **sidecar 尺寸**：`Wp` 3,538,944 / `Wh` 110,592 / `WS` 9,216 字节，与引擎公式逐一吻合
2. **转换数值**：`validate_int4_dense.py` 报 L00_wo 重建误差 2.704%、端到端 12.449%、`WS max diff = 0`
3. **CUDA 错误**：`cudaDeviceSynchronize()` 返回 `no error`
4. **共享内存越界**：nw=12 时 `lq[12*256]=3072` 字节 + `ld[96]` 个 `float2` = 768 字节，`quant_rot8` 最大写
   `lq[3071]`、`ld[95]`，正好不越界
5. **ALT 分支**：`wo` 走 `mv1c`，`alt=false`，进的是 `IDR_LAUNCH(12, 0)`

**未查完**：内核数值本身（需要 dump GPU 输出与 Q8 参考逐元素比对）。

### 10.6.6 另一个坑：`IK2_INT4_DENSE=0` 会连带关掉专家 int4

这是引擎的耦合缺陷。`ik2_engine.cu:7217` 的常驻判定是 `if (g_int4_experts && g_int4_dense)`，所以关掉
dense sidecar 会同时让**专家 int4 的常驻路径失效**，CLI 里 `resident:` 那行直接消失，decode 从 110 掉到 16。

也就是说这两个开关在作者代码里不独立。想「只用专家 int4 + 用 Q8 dense」是做不到的，除非改引擎。

### 10.6.7 顺带修掉的真 bug：`mv1c` 丢了 ALT

`mv1c()`（`ik2_engine.cu:1000`）不接收 `MvAlt` 参数，直接传给 `int4_dense_rot` / `mv_q8p_conv` 的是空
`MvAlt{}`（`n=0` -> `alt=false`）。而滑动层的 `wqkvrg` 是 **q|k|v|r|gate 五段融合**，k 和 v 的行必须吃
各自的输入（`W.xk` / `W.xv`），不能全用 `W.xq`。同函数上方 `else if (m.i4Wp)` 分支（`ik2_engine.cu:3576`）
是正确的、带 ALT 的版本，说明作者知道这件事，只是 `mv1c` 这条路漏了。

已修：给 `mv1c` 加 `a0`/`a1` 默认参数并透传；`mv_q8p_rms_alt` 那处同样漏了，一并补上（虽然当前
`rms_alt` 恒为 false，是死代码，但保持一致性）。

### 10.6.8 值得借鉴的四点（与我们的 llama.cpp 路线正交）

它的数字拿不到，但**技术选择**比数字更有价值：

1. **INT4 KV + per-(token, KV-head) fp16 scale**，1056 B/token/visit。RDNA3 没有 FP8 WMMA，int4 是唯一
   既省带宽又能硬件反量化的选择。它自己的对比表：fp8 42.2 / int8 46.5 / **int4 47.6** tok/s @ 256k。
   我们目前是 q8_0 K + q4_0 V，V 已经是 4 bit，K 还有一半空间。
2. **GQA 共用 K/V 读取**：一个 K/V head 走查一次，供 R=3 个 Q head 使用（`attn_split_int_gqa_kernel`，
   grid `(Hkv, P)`）。256k decode 31.84 -> 41.14 tok/s（**+28%**）。我们 fork 里的 3-head WMMA 是另一条路。
3. **rotated INT4 权重**：Hadamard H256 旋转把权重的离群值摊平，per-128 scale 后 int4 的精度接近 int8。
   这是它能把 16.42 GiB 模型塞进 24 GB 还留 5.36 GiB 给 640k KV 的原因。
4. **它的 LIMITS 文档很诚实**：明确写「HBM 只用了 13-38%（1.8-43 GB/s），瓶颈不是带宽」，而是
   serial online-softmax 的 SFU `expf`、int4 dequant ALU、48 次 visit 的 RAW 串行依赖。这和我们在
   §4 里对 nib / moe_gemv 的结论**方向一致**。

### 10.6.9 判断：不值得继续追这条线

四条理由：

1. **速度和正确性二选一**，且作者原版代码就是这样，不是移植问题。要修得先定位 nw=12 的数值 bug，
   工作量未知。
2. **它的 DSpark 被作者自己否掉了**。`docs/XTX-7900XTX-HANDOVER.md` §8.1：640k 上下文下 DSpark
   12.65 tok/s vs 纯 AR 38.54，prose 只接受 2-3/8，作者把两个 launcher 里的开关都删了。所以它宣称的
   243-265 tok/s 只在**结构化 prompt**（table/code，接受 7.5-7.7/8）成立，长上下文完全不能用。
3. **它的 141.8 tok/s 是 256k 上下文、短 prompt、无思考**（`reasoning_effort: "none"`）。同一份 README
   的表格里 640k 只有 68.88，128k 只有 46.6，512k 只有 18.8 - 这些数字**互相矛盾**（128k 比 256k 慢
   一半），作者自己加了 "Honest note" 解释是 context-size effect，但曲线非单调，可信度存疑。
4. **它是 Rust/Vulkan 之外的另一套引擎**，学到的优化要移植回 llama.cpp 才有用，而 llama.cpp 的 HIP
   后端结构完全不同（ggml 的 op 图 vs 手写 kernel 调度）。

### 10.6.10 保留的东西

| 路径 | 大小 | 说明 |
|---|---:|---|
| `/d/software/strata-lied` | 约 2.5 GB + 13.5 GB sidecar | 已构建，含我的 3 处修复（未提交） |
| `/d/software/strata-lied/int4-bin/` | 13 GB | 专家 sidecar，可删 |
| `/d/software/strata-lied/int4-dense-bin/` | 547 MB | dense sidecar，可删 |
| `/d/software/strata-lied/ik2pack/` | 9.5 MB | tokenizer pack，可删 |

我的改动（`git diff`，未提交）：

- `engine/include/strata/hip_compat/cublas_v2.h`：补 `HIPBLAS_V2`（**构建必需**）
- `engine/src/ik2/ik2_engine.cu`：`mv1c` 的 ALT 透传、`mv_q8p_rms_alt` 的 ALT 透传（真 bug 修复）、
  `IK2_IDR_ONLY` 调试开关（bisect 用）

### 10.6.11 与 Arcan 的对比小结

| | Arcan | Strata fork |
|---|---|---|
| 目标卡 | 7900 XT 20 GB / ROCm **6.2** | 7900 XTX 24 GB / ROCm **6.4** |
| 架构要求 | `inkling2_loop`（24 层折叠） | `inkling2`（48 层展开）OK 我们有 |
| 本机构建 | 通过（需改 4 处 `glc dlc` 汇编） | 通过（需修 3 处） |
| 本机能跑 | NO `repack_q8` 空指针 | OK 能跑 |
| 本机速度 | - | 110.8（但输出坏）/ 16.1（输出对） |
| 宣称最好 | 158.9 无投机 | 141.8 @ 256k |
| 投机解码 | 无 | 有（但作者否掉） |

**结论**：两个都是「宣称远超我们、实测拿不到」的案例，原因不同 - Arcan 是模型格式 + 运行时崩溃，
Strata fork 是数值 bug + 开关耦合。**两条线都不值得继续投入**，我们的 DFlash2 路线（136-168 tok/s，
真实任务验证过质量）仍然是本机最优解。

## 10.7 实测：RTX A1000 6GB 新运行环境（2026-12-03）

这一节记录一台**全新的、此前文档里没有的硬件**上跑通并调优的完整结果：6 GB 笔记本显卡上把 Inkling-2-Mini 做到 **27.5 tok/s decode、64K 上下文**，并且常识题验证通过。与前面各节的 24 GB / 48 GB 环境不是一回事，数字不可直接互推。

### 10.7.1 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX A1000 6GB Laptop（GA107） |
| 显存 | 6144 MiB，实测空闲 6001–6010 MiB（桌面仅占 ~140 MiB） |
| 显存带宽 | 128-bit GDDR6 @ 5501 MHz → 理论 **176 GB/s** |
| PCIe | Gen4 **x8**（`link.width.max` = 16，空载会降到 Gen1 x8，属正常省电） |
| CPU / RAM | i7-13700H，14 核 20 线程 / 63.7 GiB |
| 系统 | Windows 原生（非 WSL），MSVC 19.44 + **CUDA 12.9**（`E:\software\cuda-nvcc-129`） |

### 10.7.2 栈：Tintero 只是服务层，引擎仍是 Strata 0.1.71

这一点最容易搞错，先钉死：

- `serve/server.py --engine` 的取值 `mock / tintero / maya / strata` 里，**`maya` 和 `strata` 只是旧名别名**，源码 `serve/server.py:6181` 直接改写：
  ```python
  if a.engine in ("maya", "strata"):
      a.engine = "tintero"
  ```
  `maya.py` 是 `runpy` 跑 `tintero.py`，CMake 里也只有 `add_executable(tintero ...)` 一个引擎目标。所以「换成 Maya 那套引擎」在运行时并不存在。
- 真正决定跑哪个引擎二进制的是配置里的 **`exe`** 字段。
- 本次实测用的是：**Tintero 的 Python 服务层 + Strata 的引擎 `strata-inkling` 0.1.71**。Tintero 层提供 OpenAI/SSE 接口、分词器导出、config 格式；引擎负责推理。两者协议同源，可以直接对接。

这样做的原因是 10.7.3。

### 10.7.3 为什么不用 Tintero 自带引擎（`build/tintero.exe`）

Tintero 的 `src/ik2` 引擎权重内核只实现 7 种量化（`src/ik2/ik2_kernels.cuh:483`）：

```
kQ8_0=8, kQ5_K=13, kQ6_K=14, kIQ3_XXS=18, kIQ4_NL=20, kIQ4_XS=23, kNVFP4=40
```

且 **`decode_value()` 没有兜底**——不认识的类型直接 `return 0.0f`；`load_mat()` 里先被 `block_values()` 挡下并 `die("<tensor>: type <T> not read here")`。

所以能不能加载某个 GGUF，取决于它的张量类型构成，与「绑定哪个模型」无关（配置层面确实可以塞任意 GGUF）。实测三个候选：

| 模型 | 大小 | 类型构成 | Tintero 引擎 |
|---|---:|---|---|
| `unsloth/…-UD-Q4_K_XL` | 16.42 GiB | F32 + **Q8_0** + BF16 + **NVFP4** | **可加载** |
| `unsloth/…-UD-Q2_K_XL` | 8.51 GiB | 混入 Q4_K / IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / Q2_0 / MXFP4 | 不可 |
| `drofn/…-8GB-64K`（本次采用） | 6.17 GiB | Q4_K / IQ1_S / IQ2_XXS / Q2_0 / IQ4_XS / BF16 / F32 | 不可 |

`docs/INKLING2-MINI.md` 写的「Only `UD-Q4_K_XL` works」即源于此：那个文件名叫 Q4_K，实际**专家是 NVFP4**（layers 0–19），稠密是 Q8_0，恰好全落在支持集合里。

16.42 GiB 放在 6 GB 卡上是显存的 2.7 倍，只能走三层存储，所以本次不用 Tintero 引擎。

### 10.7.4 顺带封掉的方向：ik_llama 的 IQ1_KT（2.08 bpw）

`ji-farthing/Inkling-2-Mini-ik-llama-GGUF` 的 `IQ1_KT`（6.79 GB，KLD 0.1817）在标准 llama.cpp 系里**读不了**，不是慢，是类型不存在：

- 该 GGUF 头部实际类型：`145 = GGML_TYPE_IQ2_KS`（token_embd）、`158 = GGML_TYPE_IQ1_KT`（专家栈），另有 Q8_0 / Q5_K / BF16 / F32
- llamAmpere 的 `GGML_TYPE_COUNT = 157`：145 在其枚举里是空洞（142=PQ2_0、143=PTQ1_0 之后直接跳到 155），158 **超出范围**
- 触发点：`ggml/src/ggml.c:2272` `GGML_ASSERT(type >= 0 && type < GGML_TYPE_COUNT)`（`GGML_ASSERT` 不受 NDEBUG 影响，Release 也会中止）
- 即使移植，也要同时补 IQ1_KT 和 IQ2_KS 两套，不只是加一个 dequant kernel

结论：2 bpw 这个档位在标准 GGUF 里应改用等效的 `IQ1_S` / `IQ2_XXS` 组合，而不是 ik 私有类型。

### 10.7.5 采用方案

**模型**：`drofn/Inkling-2-Mini-8GB-GGUF` → `Inkling-2-Mini-8GB-64K.gguf`

- 6,623,451,456 B = 6.17 GiB ≈ **2.0 bpw**
- sha256 `71c997858e90a1c015df7090cae4c43a60c2afa5eb1eb74f301fa5982bf2ec47`（已校验通过）
- 张量类型：`F32×518, Q4_K×144, IQ1_S×21, Q2_0×24, BF16×32, IQ2_XXS×3, IQ4_XS×2`
- 结构：24 层，其中 **20 层滑动窗口 1024**，4 层全局注意力；128 专家取 8；`visits=48`

**投机头**：`thinkingmachines/Inkling-2-Mini` → `mtp.safetensors`（606.3 MiB）

**启动配置**（`conf-strata-best.json`）：

```json
{
  "backend": "cuda",
  "exe": "E:/software/Strata/build/cuda/src/inkling2/strata-inkling",
  "cwd": "E:/software/Strata/build/cuda/src/inkling2",
  "args": ["--model", ".../Inkling-2-Mini-8GB-64K.gguf",
           "--max-context", "65536", "--chunk", "1024", "--kv-dtype", "fp8",
           "--dspark", ".../mtp.safetensors", "--draft", "on", "--draft-cost", "20.0"],
  "env": {"STRATA_INK_DRAFTER": "dspark"},
  "tokenizer": "ik2/tokenizer",
  "model_name": "inkling-2-mini"
}
```

启动：`python serve/server.py --engine tintero --config conf-strata-best.json --host 127.0.0.1 --port 8092`

引擎装载后的放置（日志原文）：

```
[InkTier]   adaptive expert tier: pool 1.51 GiB, 756 x 1.78 MB + 128 x 2.12 MB slots
[InkHybrid] host expert arena 5.61 GB pinned
[InkCUDA]   trunk=1.89 GB, experts=884 GPU0 / 2188 host
[InkCUDA]   runner+KV took 1216 MiB, DSpark took 76 MiB, 411 MiB free
```

冷专家代价（引擎自测）：拷贝上卡 **59–68 ms/token**，CPU 原地算 84–157 ms/token。884/3072 专家在卡上，这是全部剩余瓶颈的来源。

### 10.7.6 实测：KV 类型

引擎 0.1.71 的 `--kv-dtype` 只有 `f16 / fp8 / q8_0`（无 fp4）。

| KV | decode 中位数（8K） | runner+KV |
|---|---:|---:|
| f16 | 21.48 | 1446 MiB |
| **fp8** | **23.07** | 1152 MiB |

fp8 省下 294 MiB，速度 **+7%** 且方差显著收窄（23.08 / 23.07 / 23.06）。

### 10.7.7 实测：上下文几乎免费

| 上下文 | decode 中位数 | runner+KV | 说明 |
|---|---:|---:|---|
| 8K | 23.07 | 1152 MiB | |
| 64K | 22.80 | 1386 MiB | |
| 256K | 22.75 | 1386 MiB | 与 64K 完全相同 |

**原因**：24 层里 20 层是 SWA(1024)，只有 4 层全局注意力吃满上下文，KV 近似与上下文长度解耦。所以 6 GB 卡上 64K 甚至 256K 都不会付出速度代价。

真实长提示（不只是预留）：

| 提示长度 | TTFT | prefill | decode |
|---|---:|---:|---:|
| 3,316 tokens | 13.30 s | 249.3 tok/s | 19.70 tok/s |
| 13,183 tokens | 42.25 s | 312.0 tok/s | **20.45 tok/s** |

深度 13K 时 decode 仍有 20.4，prefill 约 300。

### 10.7.8 实测：投机（本节最重要的标定）

**坑一：`STRATA_INK_DRAFTER` 不设，投机静默关闭。**
`ep_dual_gpu.cu:889`：
```cpp
has_dspark_ = opts.enable_dspark && ink2::dormant_dspark_allowed() && dspark_cfg_.present;
```
而 `dormant_dspark_allowed()`（`ink_backend.h:21`）**只认 `STRATA_INK_DRAFTER=dspark`**。没设它时，无论 `--dspark` 指向 `dspark-*_Old.gguf` 还是 `mtp.safetensors`，都只有 `drafter=dspark drafting=off`、`DSpark took 0 MiB`，**且不打布局告警**，极难察觉。

设上之后：`DSpark took 76 MiB`、`drafter=dspark drafting=dspark`。

**坑二：DFlash2 在 <24 GiB 的卡上被源码拒绝。** 换成 `STRATA_INK_DRAFTER=dflash2` + 官方 `incoai/Inkling-2-Mini-DFlash2/model.safetensors`（944.1 MiB）后，引擎原文：
```
[InkDFlash2] not enough GPU memory for the DFlash 2 context rings
[InkDFlash2] this run has no drafter (DFlash 2 is the only drafter and it is not used here:
             no sidecar file, 2..15 slots on a card below 24 GiB, or it could not start;
             STRATA_INK_DRAFTER=dspark selects the dormant DSpark)
```
即使把专家压到 586 个、腾出 1419 MiB 空闲仍报不足。`ep_dual_gpu.cu:889` 的注释「DFlash 2 is the only drafter: no embedded DSpark」含义即：CUDA 上正规投机只有 DFlash2，DSpark 是给装不下 DFlash2 的机器的降级残路。**6 GB 正好落在这个降级区。**

**坑三（也是最值钱的一条）：`--draft-cost` 的默认值 4.2 在这种机器上方向是反的。**

`--draft-cost R` 的语义是「一次验证步里 MoE 部分占的成本权重」，默认 4.2 是按**专家全部驻留显存**的机器标定的。我们每验证一个草稿 token 都要多拉一遍冷专家过 PCIe，真实成本远高于 4.2，引擎据此误判「多猜很便宜」，于是一路灌草稿、大量被拒，全是白付的搬运费。

标定结果（code prompt，n=128）：

| `--draft-cost` | decode 中位数 | 草稿/token | 接受率 |
|---|---:|---:|---:|
| 0.5 | 14.83 | 3.20 | 21.0% |
| 2.0 | 19.12 | 2.19 | 31.1% |
| 2.0 + `--draft-adapt` | 18.21 | 2.11 | 29.0% |
| **4.2（引擎默认）** | **20.80** | 1.70 | 37.8% |
| 8.0 | 24.59 | 1.31 | 47.0% |
| 12.0 | 25.76 | 1.19 | 52.6% |
| **20.0** | **26.41–26.69** | 1.13 | **55.9%** |
| 40.0 | 26.37 | 1.09 | 57.9% |

两个要点：

1. **默认值下投机比不开更慢**：20.80 vs 不开投机的 22.27。
2. 单调趋势是「窗口越窄越好」：接受率 21% → 38% → 58%，草稿数 3.20 → 1.09。20–40 之间进入平台。

**其它投机开关全部无效**（同配置，第三轮）：

| 变体 | decode |
|---|---:|
| cost=20（基准） | 26.69 |
| `--draft-beam 1` | 26.68 |
| `--draft-beam 2` | 26.39 |
| `--draft-plain 1.0` | 24.16 |
| `--draft-beam 1` + `--draft-plain 1.0` | 23.98 |
| `STRATA_INK_SPEC=adapt` | 26.26 |

`--draft-beam` 无效是合理的：窗口只有 1.13 个草稿，beam 树没有分支可展开。`--draft-plain` 会退化成接近普通解码。自适应治理器也没能超过手工标定。**窗口被压到 1.13 就是冷专家成本的直接产物。**

### 10.7.9 最终成绩

```
--max-context 65536 --chunk 1024 --kv-dtype fp8 --draft on --draft-cost 20.0
env STRATA_INK_DRAFTER=dspark
```

| 指标 | 值 |
|---|---|
| decode 中位数（散文） | **27.49 tok/s**（25.29 / 27.49 / 27.71） |
| decode 中位数（代码） | 26.40 tok/s |
| 预热后 TTFT | 189–208 ms（冷启 ~1.0 s） |
| 显存 | 4,885 / 6,144 MiB（剩 1,117） |
| 常识题门禁 | 法国首都 PASS、2+2=4 PASS |

**门禁纪律**：任何速度数字都在两道常识题通过之后才记录（法国首都、2+2），避免高 tok/s 的乱码输出被当成成果。

增益拆解：

| 阶段 | decode | 变化 |
|---|---:|---:|
| 起点（Strata SQ-10 专用格式） | 12.4 | — |
| 换 2 bpw GGUF + Tintero 服务层 | 23.07 | **+86%** |
| KV 改 fp8 | ~23 | 持平（纯腾显存） |
| 上下文 8K → 64K / 256K | 22.80 / 22.75 | 免费 |
| 开 DSpark（默认 cost=4.2） | 20.80 | **反降** |
| **DSpark + `--draft-cost 20`** | **26.4–27.5** | 比不开投机 +19~23% |

### 10.7.10 踩坑清单（都真实发生过）

1. **残留 llama-server 进程占满显存**：一张 6 GB 卡上 `memory.used = 5979 MiB / free = 23 MiB`，导致后续所有 `--n-cpu-moe` 预算算出负数、加载失败。根因是先前的测试进程没退。教训：每次实验前先 `nvidia-smi --query-compute-apps=pid,process_name,used_memory`，别信上一次的「free」。
2. **`STRATA_INK_DRAFTER` 不设 → 投机静默关闭**（见 10.7.8 坑一）。
3. **`--draft on` 接受模式字符串**，不是宽度；`--draft 4` 会把 `"4"` 当成模式名（`!= "off"` 所以仍启用，但语义不对）。
4. **aria2c 在此代理下不可用**：mingw 的 TLS 反复报 `SSL/TLS handshake failure: 80092013`（Schannel 吊销检查脱机），加 `--check-certificate=false` 后能跑但只有 ~0.5 MB/s 且会整体退出。**改用 Python + 8–12 线程分块下载**，同样链路到 1.5–3.0 MB/s，快 6 倍。
5. **断点续传可直接复用 aria2 控制文件**：`.aria2` 头部的 bitfield（版本 1，MSB-first，`piece_len`/`total_len` 大端）能解析出已完成分片，本次据此只补了 2039/6317 个 1 MiB 分片（1.99 GiB），省下 4.18 GiB，最终 sha256 校验通过，反证解析正确。
6. **`curl` 经此代理全返回 000**：Git Bash 的 curl 是 Schannel 后端；同一代理用 Python `urllib` 走 HTTPS 全部 200（GitHub API 0.3 s）。诊断网络时不要用 curl 下结论。
7. **`nvidia-smi` 空闲时会把 PCIe 降到 Gen1**：必须在负载下采样，否则会误判链路故障（实测负载下是 Gen4 x8）。

### 10.7.11 复现步骤

```bash
# 1. 模型（6.17 GiB，sha256 见 10.7.5）+ 投机头（606.3 MiB）
#    下载用 Python 多线程，不要用 aria2c
# 2. Tintero 源码（提供 serve/ 服务层与分词器工具）
git clone https://github.com/zhuchiheng/tintero
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=<CUDA>/bin/nvcc.exe -DCUDAToolkit_ROOT=<CUDA> \
      -DCMAKE_CUDA_ARCHITECTURES=86-real
# 3. 分词器（需要 pip install gguf）
python tools/strata_tokenizer.py --gguf <model.gguf> --out ik2 \
  --chat-template tools/ik2/chat_template.jinja
# 4. 按 10.7.5 的 conf-strata-best.json 启动，端口 8092
```

**CUDA 13.1 不是硬要求**：源码里仅一处 `CUDART_VERSION >= 13000`，是给新版 `cudaMemPrefetchAsync`/`cudaMemAdvise` 的 `cudaMemLocation` 参数做的兼容 shim（`src/ik2/ik2_engine_internal.cuh:25`），CUDA 12.9 直接走旧签名，实测编译通过、`sm_86` 正常运行。

### 10.7.12 深度实测：300K 上下文、KV 增长率与撞墙点

`--max-context` 只是**预留上限**，KV 按需分页，所以「能配置」不等于「能填满」。两者要分开看。

**短提示（预留状态）**

| 上下文 | decode 中位数 | runner+KV | DSpark |
|---|---:|---:|---:|
| 8K | 23.07 | 1152 MiB | — |
| 64K | 22.80 | 1386 MiB | — |
| 256K | 22.75 | 1386 MiB | — |
| **300K（307200）** | **26.42（峰值 27.93）** | 1216 MiB | 76 MiB |

300K 与 64K 的装载占用几乎相同——24 层里 20 层是 SWA(1024)，只有 4 层全局注意力吃满上下文，KV 近似与上下文长度解耦。

**真实填充（同配置 `--draft-cost 20`）**

| 提示长度 | TTFT | prefill | decode | 草稿接受 |
|---|---:|---:|---:|---:|
| 3,316 tokens | 13.30 s | 249.3 tok/s | 19.70 tok/s | — |
| 13,183 tokens | 42.25 s | 312.0 tok/s | 20.45 tok/s | — |
| 52,605 tokens | 202.4 s | 259.9 tok/s | **15.36 tok/s** | 66/48 = 72.7% |

深度是**要付代价的**：13K 时 20.45，52.6K 掉到 15.36（−25%）。注意一个反直觉现象：深度增加时**投机接受率反而升高**（52.6K 时 72.7%，浅上下文只有 55.9%），但单 token 的 KV 读取成本上升更快，净效果仍是 decode 下降。

**KV 增长率与撞墙点（本节最实用的两个数）**

52,605 tokens 的提示使显存从 4,885 → 5,077 MiB，即约 **192 MiB / 52.6K tokens ≈ 3.7 KiB/token**。

```
剩余可用 925 MiB ÷ 3.7 KiB/token ≈ 250K tokens
```

所以：

- **300K 能配置、能启动、短提示不掉速**，但真往 250K 以上填会在显存上撞墙；
- 要硬跑到 300K，必须压 `--vram-experts-gb` 把专家赶回主机内存，代价是 decode 进一步下降；
- **实际建议档位**：64K 稳定最优；128K 约需 470 MiB KV，还剩 925 MiB，放得下；300K 只适合「短提示 + 偶尔塞长文档」且长度控制在 200K 以内。

**质量边界**：该模型文件是 `drofn` 的 `8GB-64K` 变体，作者按 **64K 上下文**做量化与质量验证（KLD 0.1303 / top-1 88.6%）。开到 300K 虽然架构支持（元数据 `context_length = 1048576`），已超出该量化的验证范围，质量无保证。

### 10.7.13 一键启停脚本（固化本次配置）

目录 `E:\software\tintero-src\`：

| 文件 | 作用 |
|---|---|
| `start.bat` | 按固化参数启动服务并阻塞到 HTTP API 可用 |
| `stop.bat` | 按端口停止服务并清理残留引擎进程 |
| `conf-strata-300k.json` | 被 `start.bat` 引用的引擎配置 |
| `logs\server.log` | 服务端日志 |

**固化的参数**

| 项 | 值 |
|---|---|
| 上下文 | 307200（300K） |
| KV | fp8 |
| chunk | 1024 |
| 投机 | DSpark，`--draft-cost 20` |
| 端口 | 8092 |
| 引擎 | `strata-inkling` 0.1.71（Tintero 服务层驱动） |

**`start.bat` 把两个隐式条件写死了**（两者都不设时是静默失败，不报错）：

1. `PATH` 加入 `E:\software\cuda-nvcc-129\Library\bin`——否则引擎缺 `cudart64_12.dll` / `cublas64_12.dll`，报 `cannot open shared object file: ?`；
2. `STRATA_INK_DRAFTER=dspark`——不设则投机静默关闭（`drafter=dspark drafting=off`、`DSpark took 0 MiB`），且不打任何告警。

行为：端口被占用直接拒绝（避免叠加启动抢显存）→ 最小化窗口启动、输出重定向到 `logs\server.log` → 轮询 `GET /v1/models` 直到 200（上限 200 s），失败则自动输出日志最后 20 行 → 成功打印 READY 地址与一条现成 curl 示例。

**`stop.bat`**：按端口找 PID 并 `taskkill /T /F`，**并额外清理残留的 `strata-inkling.exe`**（它会一直占着显存，不清会导致下次启动失败），最后复核端口确实释放。

实测：

```
[start] READY  http://127.0.0.1:8092/v1          （脚本返回 rc=0，约 30 s）
       常识题 PASS ×2 | decode 24.75 / 27.16 / 27.44（中位数 27.16）
       上下文 307200 status=loaded | 显存 4,885 / 6,144 MiB
[stop] stopped. VRAM released.                    （释放后回到 6,001 MiB）
```

注：在 Git Bash 里用 `cmd //c start.bat | tail` 会卡住，原因是 `start` 新建窗口继承了管道句柄；正常双击或在 cmd.exe 中运行不受影响。另 `stop.bat` 内部等待用 `ping -n 3 127.0.0.1` 而非 `timeout /t`，避免 PATH 里的 GNU `timeout` 抢占同名命令。

### 10.7.14 边界与未验证

- **DFlash2 在此卡上不可用**（<24 GiB 门槛 + context rings 装不下），本文所有投机数字都来自降级的 DSpark。这也是与 7900 XTX（24 GB，DFlash2 实测 +57%~+103%、短上下文可达 ~300 tok/s）不可比的根本原因。
- **未验证**：`AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF` 的 IQ2_XXS 版（4.09 GiB，专家剪枝到 56/128）。理论上 4 GB 可让全部专家驻留 6 GB 显存、彻底消掉 PCIe 冷专家搬运，预期 40–60 tok/s；但它是剪枝改过的模型，质量与原始模型不同，不能算同一件事，故未作为正式结论。
- **未验证**：`--chunk` 从 1024 继续加大对 prefill 的收益；`--vram-experts-gb` 下压换取更大窗口的组合（当前 1.13 草稿/token 已接近「每步猜 1 个」的极限）。
- 引擎 0.1.71 的 `--kv-dtype` 无 fp4，若换支持 `fp4-global` 的引擎版本，KV 还能再省约一半，可换取更多专家上卡。


### 10.7.15 剪枝模型 MAPLE 实测（**RTX A1000 6GB · CUDA 后端**）

> **本节所有数字的唯一环境**：NVIDIA RTX A1000 6GB Laptop（GA107，6144 MiB，176 GB/s）、
> **CUDA 12.9 后端**（`E:\software\cuda-nvcc-129`）、原生 Windows、MSVC 19.44、PCIe Gen4 x8。
> **不含任何 HIP / ROCm 数据**，与 §10.6 的 RX 7900 XTX（HIP，gfx1100）数字不可互推；
> 也与 §10.7 前面各节的 Strata 引擎结果分属两条不同后端路径，横向比较时必须带上前提。

#### 模型

MAPLE = Mass-Aware Pruning of Looped MoEs，把 128 个专家剪枝后再做 sub-5GB 量化，源自 `AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF`。

| 变体 | 大小 | 专家保留 | sha256（前 8 位） | 作者定位 |
|---|---:|---:|---|---|
| `…-56exp-Blended-IQ2_XXS` | 4.09 GiB | 56/128（43.8%） | `23de0737` | 长上下文陪跑 |
| `…-64exp-Work-IQ2_XXS` | 4.51 GiB | 64/128（50%） | `4101ed40` | 旗舰，HumanEval 78.0% |

两者都**不是原模型的同布局重打包**：层 0–19 各多一组 `ffn_*_exps.scale`（每专家一个 F32 缩放，原模型没有），且各层专家量化类型混用（`IQ1_S` / `IQ2_S` / `Q2_0` / `NVFP4`）。这两点是后面 Strata 崩溃的直接原因。

#### 引擎一：Strata 0.1.71（CUDA）——不可用

- **加载正常**：`trunk=1.24 GB, experts=769 GPU / 575 host`，无报错。
- **启动阶段段错误**（`rc=139`）：崩在冷专家的双路对比探测，日志停在 `[InkCUDA] memory: ...` 之后，无任何错误输出。
- 加 `STRATA_INK_EXACT=0`（或 `1`）跳过探测可以正常 `READY`，但**首个推理请求即崩**：

```
[inkling-cuda] WARN cold_store expert key=1344 ptr=0000000000000000 ok_io=1 slot=-1
```

合法 key 范围 0–1343（56×24），**1344 越界**，随后 `0xC0000005` 访问违例。

- 定位：模型触发了引擎的**5 类专家分级**（2.05 GiB 分级池，`336+392+224+168+224 = 1344` 个 key）；未剪枝的 drofn 模型只有 2 类，走的是正常路径。`cold_store` 在 5 类布局下越界。
- `--max-context 2048`、`--vram-reserve-mib 64` 都无法改变 `769 GPU / 575 host` 的放置（`--vram-experts-gb` 在 inkling2 引擎里是空实现），绕不过该路径。
- **结论：引擎缺陷**，与剪枝模型多出来的 `.scale` 张量 / 5 类分级的组合不兼容，不是配置问题。

#### 引擎二：llamAmpere（llama.cpp CUDA fork）——正常

MAPLE 本来就是为 llama.cpp 做的（作者用 `b12774` 测），llamAmpere 恰好支持它用到的全部类型：`Q2_0=42`、`IQ2_S=22`、`IQ1_S=19`、`NVFP4=40`、`MXFP4=39`。

启动参数（全驻留，16K 上下文）：

```
-c 16384 -ngl 99 -fa on -t 10 -b 2048 -ub 512 --cache-type-k turbo3 --cache-type-v q8_0
```

| 变体 | decode 中位数 | 峰值 | prefill | 显存占用 |
|---|---:|---:|---:|---:|
| 56exp | 29.18 | 29.28 | 99.89 | 5,983 / 6,144 MiB |
| **64exp** | **30.07** | 30.15 | 94.04 | 5,969 / 6,144 MiB |

两个变体的常识题门禁（法国首都 → 巴黎、2+2 → 4）**均 PASS**，输出干净。

**64exp 全面优于 56exp**：更快（30.07 vs 29.18）、质量更好（作者标 78.0% HumanEval）、只大 0.42 GiB。

#### 三方案对照（全部 **A1000 / CUDA 后端**）

| 方案 | decode | prefill | 上下文 | 专家保留 | 显存 |
|---|---:|---:|---|---:|---:|
| llamAmpere + MAPLE-64exp | **30.07** | 94 | 16K | 64/128 | 5,969 |
| llamAmpere + MAPLE-56exp | 29.18 | 100 | 16K | 56/128 | 5,983 |
| Strata + drofn 2bpw + DSpark | 27.16–27.49 | 260–312 | **300K** | 128/128 | 4,885 |
| llamAmpere + ATX 3.7bpw（早期，仅 4 层上卡） | 13.9 | 4–6 | — | 128/128 | — |

解读：

- **全驻留的收益是真实的**：13.9 → 29～30，翻倍多。这与 MAPLE 作者的结论一致（他们在 RTX 4050 上报 tg128 = 35.83）。
- **但也就到 30 这个量级**。作者测试卡是 RTX 4050 6GB（192 GB/s），我们是 176 GB/s，按比例折 32.8，实测 30.07，差距合理。
- 剪枝模型换来的不是「更多速度」，而是**「能把模型塞进 6 GB」**——它把显存需求从 2.7 倍降到 0.75 倍。

#### 取舍

| 场景 | 推荐 |
|---|---|
| 短问答 / 代码，追求单 token 速度 | **MAPLE-64exp + llamAmpere**（30.07 tok/s，16K） |
| 长文档、长上下文、prompt 处理要快 | **Strata + drofn 2bpw + DSpark**（27.4 tok/s @ 300K，prefill 300） |
| 要原模型保真度 | drofn 未剪枝 2bpw（128/128 专家） |

MAPLE 的 prefill 只有 ~94 tok/s，是 Strata 那套（260–312）的三分之一，塞长文档时代价明显；上下文也封顶 16K（剩 33 MiB，再往上 OOM）。

**质量边界**：64exp 保留 50% 专家，作者标 HumanEval 78.0%，教师模型 89–92.7%。它是可用的降级替代，**不等价于原模型**。

#### 下载可靠性（本次实测，值得记）

- 经此代理，**单连接只有 0.27–0.56 MB/s**；8 线程 × 4 MiB 分块约 3 MB/s；**14 线程可达 ~8 MB/s**。
- 长连接会**僵死**：进程存活但网卡 RX 掉到 0.01 MB/s，此时新建连接仍然正常（GitHub 0.4 s、hf-mirror 0.9 s），杀掉重连即可恢复。
- 因此大文件下载器必须**按分片持久化进度**（本次 1156 个 4 MiB 分片 + JSON 状态文件），否则一次僵死就得从头再来。4.51 GiB 最终 574 秒下完。

### 10.7.16 多模态（视觉）实测：300K 上下文与读图无法兼得（**RTX A1000 6GB · CUDA 后端**）

> **实验环境（本节所有数字仅此一套）**
>
> | 层 | 配置 |
> |---|---|
> | GPU | NVIDIA RTX A1000 6GB Laptop（GA107），6144 MiB，128-bit GDDR6 @5501 MHz = **176 GB/s**，**PCIe Gen4 x8**（max x16） |
> | 后端 | **CUDA 12.9**（`E:\software\cuda-nvcc-129`），原生 Windows，**非 HIP / 非 WSL** |
> | 工具链 | MSVC 19.44（`E:\software\VSBuildTools`）+ CMake/Ninja；CUDA 架构 `sm_86` |
> | CPU / RAM | Intel i7-13700H，14 核 20 线程 / 63.7 GiB |
> | 推理引擎 | Strata `strata-inkling` **0.1.71**（engine-only 检出，无 Python 层） |
> | 服务层 | Tintero **v0.3.0**（`zhuchiheng/tintero` fork），Python 3.12.4 |
> | 文本模型 | `drofn/…-8GB-64K.gguf`（6.17 GiB，≈2.0 bpw，未剪枝 128 专家） |
> | 投机 | `mtp.safetensors`（DSpark，`--draft-cost 20`） |
> | 视觉权重来源 | `thinkingmachines/Inkling-2-Mini`（HF 单分片 18.6 GiB） |

#### 结论先行

**在同一进程内同时拿到 300K 上下文与可用的读图能力，用当前这套引擎做不到。** 拆成三层看：

| 环节 | 结果 | 证据 |
|---|---|---|
| 视觉包被引擎接受 | ✅ | `information images=1 vision_reader=cpu`，`READY 307200` |
| 图片预处理尺寸 | ✅ | 640×640 → `IMG 0 16 16 256`（cell = patch20 × merge2 = 40，640/40=16） |
| 图片数据进入引擎 | ✅ | 自写外壳用 `GEN … image=<path>` 送进去，协议通 |
| **视觉 embedding 是否有效** | ❌ | **纯红图被读成「重复的乌尔都文字」** |
| GPU 读图路径 | ❌ | 与 CPU 结果逐字相同，实为回退 |
| 编码速度 | ❌ | 55 s / 256 token，132 s / 520 token（≈0.2 s/token） |

#### 一、引擎的 `--vision` 不吃 llama.cpp 的 mmproj

直接给 mmproj GGUF 会失败：

```
[inkling2-vision] disabled: Invalid .strata magic (expected STRATA\x00\x01)
```

源码注释承认这是已知情形（`engine/src/inkling2/ink_manifest.h:518`）：

> `#6643 / #6597: "Invalid .strata magic" came from handing a GGUF to that reader`

真正的判据在 `engine/src/inkling2/ink_vision.h:101 vision_probe()`：它接受**目录 / `.safetensors` / `model.safetensors.index.json`**，读同目录 `config.json` 的 `vision_config`，只取 `model.visual.*` 前缀张量，并硬性要求这些键存在：

```
model.visual.backbone.embeddings.patch_embedding.weight
model.visual.backbone.embeddings.position_embedding
model.visual.backbone.embeddings.class_embedding
model.visual.backbone.embeddings.cls_position_embedding
model.visual.backbone.ln_pre.weight
model.visual.proj_in.weight
model.visual.proj_out.weight
```

即 **HF 风格的视觉塔 safetensors**，不是 GGUF。

#### 二、607 MiB 视觉包是用 HTTP Range 抠出来的（可复现）

视觉塔 422 个张量全部埋在 `model-00001-of-00001.safetensors`（18.6 GiB）里。实测这些张量的偏移**完全连续**：

```
偏移 3,218,914,464 .. 3,855,426,720 = 607.03 MiB，全部 BF16
```

于是没有下整个 18.6 GiB，而是：

1. 取该区间（12 线程 × 4 MiB 分块，42 秒，约 14 MB/s）
2. 重写 safetensors 头（`dtype`/`shape`/`data_offsets` 全部减去区间起点，头按 8 字节对齐）
3. 同目录放从 HF 取的 `config.json`（`vision_config`：`hidden_size=1024`、`num_hidden_layers=23`、`num_attention_heads=16`、`native_patch_size=20`、`adapter_merge_size=2`、`projection_hidden_dim=4096`、`text_hidden_size=2304`、`posemb_grid_size=32`、`temporal_patch_size=2`）

产物：`E:\software\models\inkling2-vision\model.safetensors`（607.1 MiB，422 张量）+ `config.json`。
引擎随后正常接受，并打印：

```
[inkling2-vision] picture reader: CPU - pictures are read on the CPU, as you asked (--vision cpu);
                  the card keeps all its memory for the model
INFO … images=1 image_pad=200054 … vision_reader=cpu
READY 307200 stop hold holdb
```

**关键收益**：CPU 读图不占显存（引擎原话 "the card keeps all its memory for the model"），所以 300K 的 KV 预算一点没被动。

#### 三、Tintero 服务层与 Strata 引擎的协议不兼容

- Tintero 服务层在有外置编码器时，发的是 **`GENI <max_new> … <embeddings>`**（`serve/server.py:1679`），即自己编码好把向量塞进去——那是给 Tintero/Maya 引擎设计的。
- Strata 引擎只认 **`GEN <max_new> [k=v …] <ids>`**，图片通过键值 `image=<url 编码路径>` 传入（`engine/src/inkling2/ink_serve.h:369`），由引擎**自己读文件、自己编码**（`cpu_vit.encode`）。

所以正确的 Tintero 配置会得到：

```
{"error":{"type":"invalid_request_error","message":"unknown command"}}
```

查遍服务层，**没有任何"传图片路径"的分支**，只有 GENI。这条路在当前组合下无法打通。

#### 四、自写外壳 `serve_ik2.py`

为绕开协议不兼容，写了一个约 300 行的极简 OpenAI 兼容层，直接驱动 Strata 引擎协议：

- 复用 Tintero 的真分词器 `tools/strata_tokenizer.py::Tokenizer.from_dir`（不要用 `serve/` 里测试用的假分词器 `InkTok`）与 `serve/frontend.py::ChatTemplate`
- 消息里的图片部分（`image_url` data URI / http(s) / 本地路径）落成本地临时文件，按渲染顺序收集，编码进 `image=<pct>` 键
- 模板把图片渲染成 `<|content_image|><|unused_200054|>`，分词后得到 1 个 `200054`（引擎的 `image_pad`），引擎自行展开成 `grid_h × grid_w` 个占位
- 输出侧过滤特殊 token 再解码，避免把 `<|message_model|>` 之类控制符吐给客户端
- 接口：`POST /v1/chat/completions`（stream / 非 stream）、`GET /v1/models`、`GET /health`

启动：`python serve_ik2.py --config conf-ik2-vision-300k.json --port 8097`

文本实测正常（两道常识题均 PASS：法国首都→巴黎、2+2→4），`/v1/models` 返回 `context_length=307200`、`input_modalities=["text","image"]`。

#### 五、视觉输出无效的三重判定

**判定一：纯色图。** 640×640 纯红与纯蓝，问"这张图是什么颜色"：

```
red : "The user has sent an image with repeated text 「ٹہہہہہہہ…」"
blue: "The user has provided an image that appears to be a repeated pattern of the word「ہیلتھ」"
```

连单色都读不出来 → 不是内容复杂导致，是 embedding 无效。

**判定二：GPU 与 CPU 结果逐字相同。** 把 `--vision-reader gpu`（显存 16K 上下文时余 1513 MiB，够 1.3 GiB 编码器）换上，输出与 CPU 完全一致、耗时也一致（51.8/55.6 s vs 55.9/55.1 s）→ GPU 路径实为回退到 CPU。

**判定三：与 llama.cpp 的 mtmd 对比。** 同一份 mmproj、同样 CPU、8 线程，llama.cpp 的 mtmd 编码 1024×768 只要 **15.5 秒**，且视觉正确。引擎内置 ViT 慢 8.5 倍且结果错误 → 是引擎实现问题，不是模型或数据问题。

#### 六、现实的取舍（全部在本机、CUDA 后端）

| 需求 | 方案 | 代价 |
|---|---|---|
| **300K 上下文** | Strata 引擎 + drofn 2bpw + DSpark | **无可用视觉**，decode 27.5 tok/s |
| **可用视觉** | llamAmpere（llama.cpp CUDA fork，原生 `tools/mtmd` + 认识 `inkling2_loop`）`--mmproj` | 上下文必须降到能容下模型 + 0.32 GiB mmproj；MAPLE-64exp 大约 8K |
| 两者兼得 | 等 Strata 引擎修好视觉实现，或换 24 GB 卡 | — |

补充实测量级：视觉编码成本约 **0.2 秒/视觉 token**（256 token ≈ 55 s，520 token ≈ 132 s），即使 embedding 修好，CPU 读图在这种卡上也只适合"偶尔读一张图"。

#### 七、产物与踩坑

产物：

| 路径 | 说明 |
|---|---|
| `E:\software\tintero-src\serve_ik2.py` | OpenAI 兼容外壳（Strata 协议 + 图片路径） |
| `E:\software\tintero-src\conf-ik2-vision-300k.json` | 300K + CPU 视觉 |
| `E:\software\tintero-src\conf-ik2-vision-gpu.json` | 16K + GPU 视觉（实为 CPU 回退） |
| `E:\software\models\inkling2-vision\` | 607.1 MiB 视觉包 + config.json |
| `E:\software\tintero-src\build-vision-ampere\` | 视觉编码器（需用 llamAmpere 源码树编译） |

踩坑：

1. **视觉编码器必须用 llamAmpere 的源码树编译**。stock llama.cpp `b12590` 不认识 `inkling2_loop`，`tintero-vision --model <INK GGUF>` 直接报 `unknown model architecture`。`-DLLAMA_DIR=E:/software/llamAmpere` 才通过。
2. **`git clone` 在此代理下会僵死**（卡在 88 KB 不动）；改用 `codeload.github.com` 的 tar.gz（37.4 MiB，6 秒）。
3. **Windows Python 的 `/tmp` 不是 Git Bash 的 `/tmp`**：Python 写到 `C:\tmp`，Bash 找 `/tmp` 会落空，需显式用 `C:\tmp` / `/c/tmp`。
4. **`serve_ik2.py` 把引擎 stderr 接到了 DEVNULL**（本节的疏漏）：所以"GPU 读图回退到 CPU"那句 `[inkling2-vision] the GPU reader could not read this picture …` 没被记录下来，只能靠输出与耗时完全相同来反推。后续若要继续排查，应把 stderr 落盘。
5. 引擎在 5 类专家/`.scale` 布局的剪枝模型上会崩（见 §10.7.15），与本节的视觉问题相互独立。

### 10.7.17 引擎升级与 Tintero 引擎在 6 GB 上的实测上限（**RTX A1000 6GB · CUDA 后端**）

> **环境**：RTX A1000 6GB Laptop（GA107，6144 MiB，176 GB/s，PCIe Gen4 x8）、**CUDA 12.9**、原生 Windows、MSVC 19.44、i7-13700H / 63.7 GiB。
> 模型 `drofn/…-8GB-64K.gguf`（6.17 GiB，≈2.0 bpw，128 专家）+ `mtp.safetensors`（DSpark）。
> **不含 HIP 数据**；与 §10.6 的 RX 7900 XTX 不可互推。

#### 一、300K 下投机到底有没有在跑（先破一个假设）

ik_llama.cpp PR #3070 描述 DSpark/DFlash 在大上下文下**静默失效**（`failed to initialize DFlash K/V scheduler`，因为 K/V 更新图按整段上下文预留，`-c 524288` 要约 25 GB 计算缓冲）。怀疑我们 6 GB + 300K 同样触发。

**实测否定**：

```
drafter: dspark | drafting: dspark
drafts 95 offered / 65 accepted = 68.4%   decode 24.8 tok/s
DSpark took 76 MiB
```

300K 配置下投机照常工作，没有任何 DFlash 调度器报错。**该故障属于另一套实现（走 DFlash K/V 调度器），我们的引擎是纯 DSpark，不适用。** 300K 的 25 tok/s 已经是带投机的数字，起点没有可捡的 20%。

#### 二、引擎升级：Strata 0.1.71 → 0.1.73（已采用）

v0.2.25 发布（2026-12-03T21:58Z），引擎 0.1.73 提供 Windows CUDA 12 包：

```
strata-inkling-0.1.73-windows-x86_64-cuda-cuda12.tar.gz   611 MiB
BUILD.json → version 0.1.73, cuda 12.9, archs "60;61;70;75;80;86;89;120"
```

安装：解压到 `E:\software\strata-0.1.73`（自带 `cublas64_12.dll` / `cudart64_12.dll` 等），配置 `exe`/`cwd` 指向它即可，旧版留在 `E:\software\Strata\build` 作回滚。

实测（300K + DSpark + `--draft-cost 20`）：

| | 0.1.71 | **0.1.73** |
|---|---:|---:|
| decode 中位数 | 25.24–27.49 | **27.73**（峰值 27.81） |
| 常识题双门禁 | PASS | PASS |
| 投机 | dspark | dspark（141/80 = 56.7%） |

发布说明里对本机有意义的几点：Inkling 2 Mini 在所有卡上默认 128K 起步（我们显式传 307200，保持 300K）；对话溢出到磁盘而非重 prefill；PR #7648 部分恢复检查点（重存 4.06 GB → 427 MB）。

**升级风险记录**：issue #7762 报 0.2.25 在 Strix Halo 128 GB 上启动即 OOM kill（0.2.19 正常）；issue #7327 报 `--vision-reader gpu` 会被 `strata serve` 静默丢弃（`--info` 无 `vision_reader` 字段 → `fit_vision_reader()` 删参数），视觉问题见 §10.7.16，本版仍未修。

#### 三、把上游合进 fork（zhuchiheng/tintero）的实际价值

合并结果：`9c5d7f92`，与上游 **ahead 12 / behind 0**，零冲突，17 文件 +935/−251，合并后 Windows 编译 `BUILD_EXIT=0`。

上游这批只有两个 PR：

| PR | 内容 | 对 gfx1100 / 24 GB 的影响 |
|---|---|---|
| **#67** 12 GB GPU-served 专家缓存（decayed-LFU 热集、旁路流拷贝、staging ring、2048 chunk） | `ik2_served_*` 三文件，**零 HIP 分支** | **零收益**：`ik2_main.cu:1668` 有硬守卫 `die("IK2_GPU_SERVED requires CUDA")`；且 24 GB 全驻留时这套缓存不参与 |
| **#68** CUDA 启动时专家 host 映射失败恢复 | CUDA API（`cudaGetErrorString` / `cudaHostGetDevicePointer`） | **零收益**（CUDA 专属） |

合并中只新增 2 行 HIP 相关代码，都是**主动排除 HIP**：`can_use_mmap()` 在 HIP 下 `return false`（行为等同旧版），测试桩整个 `#ifndef STRATA_USE_HIP`。CMake 新增目标被 `if(CMAKE_SYSTEM_NAME STREQUAL "Linux")` 包住。**判断：对 XTX 无功能伤害，也无收益。**

顺带纠正一处流程坑：该 fork 的 `main` **被 rebase 过**，本地旧 HEAD 不是新 `origin/main` 的祖先，`git merge --ff-only origin/main` 会失败（`Not possible to fast-forward`）。同步上游必须先把本地重置到 `origin/main` 再合，否则会把 fork 自己的提交排除在外。

#### 四、Tintero 引擎在 6 GB 上能跑什么模型（两道硬门）

Tintero 引擎（`src/ik2`）只读 GGUF，不读 `.strata`（`src/ik2` 中 `.strata` 零命中；`.strata` 是 Strata 引擎的 `ModelSourceKind::Strata` 原生格式）。对 Inkling-2-Mini，模型要过**两道**门：

**门一 类型白名单**（`ik2_kernels.cuh:483`）：`Q8_0 / Q5_K / Q6_K / IQ3_XXS / IQ4_NL / IQ4_XS / NVFP4`，`decode_value()` 无兜底（未知类型 `return 0.0f`）。

**门二 块对齐**（`ik2_main.cu:1823`）：`c.F % block_values(type) == 0`，其中专家中间维 `F = 1152`。

| 类型 | 块大小 | `1152 % 块` | 可用 |
|---|---:|---:|:--:|
| Q8_0 / IQ4_NL | 32 | 0 | ✅ |
| NVFP4 | 64 | 0 | ✅ |
| Q5_K / Q6_K / IQ3_XXS / IQ4_XS | 256 | **128** | ❌ |

所以实际可加载最小是 **16.42 GiB**（`ggml-org` 的 `IQ4_NL` / `NVFP4`，或 `unsloth` 的 `UD-Q4_K_XL`）。11.71 GiB 的 `AtomicChat/AD-IQ3_XXS` 正是死在门二：

```
tintero: blk.0.ffn_gate_up_exps.weight: a row is not whole IQ3_XXS blocks
```

#### 五、实测：16.42 GiB IQ4_NL + served 专家缓存 = **7.04 tok/s**

配置（#67 的目标形态）：

```
--model Inkling-2-Mini-IQ4_NL.gguf --max-context 4096 --chunk 256
env IK2_KV=fp4-global  IK2_GPU_SERVED=1  IK2_HOST=pinned  IK2_BATCH_PREFILL=1
```

| 指标 | 值 |
|---|---|
| decode 中位数 | **7.04 tok/s**（6.98 / 7.04 / 7.04） |
| 上下文 | 4096（再大装不下） |
| 显存 | 4,255 / 6,144 MiB |
| 常识题门禁 | 法国首都 PASS、2+2=4 PASS |

**根因（引擎自己的诊断）**：

```
experts in pinned memory: 14.7 GiB
dense weights in VRAM: GPU 0: 3.4 GiB of 6.0 free      ← IQ4_NL 的 Q8_0 稠密权重
VRAM: 3.46 GiB free before work buffers, 2.93 GiB after
      1.00 GiB headroom, 1.93 GiB for experts           ← 只剩这些给专家缓存
expert cache, GPU 0: 0 slots ... (0.0 GiB)
```

6 GB 上稠密权重先吃掉 3.4 GiB，再扣工作缓冲与 1 GiB 预留，专家缓存只能拿到 **1.93 GiB ≈ 400 槽（3072 个专家的 13%）**，其余 87% 全靠 PCIe 从 pinned RAM 搬（每专家 4.9 MiB）。

几个可复现的边界：
- `--max-context 16384 --chunk 2048` → `--cache-gb cannot hold the per-visit expert reserves`（预留需 `8 × 48 × 4.9 MiB ≈ 1.84 GiB`，可用仅 1.13 GiB）
- 压到 `--max-context 4096 --chunk 256` 才把可用预算提到 **1.93 GiB**，刚好过线并 `READY 4096`
- 显式 `--cache-gb 4.5` 无效，被实际显存夹住，仍 7.04 tok/s

#### 六、结论对照（全部 A1000 / CUDA）

| 方案 | decode | 上下文 | 模型 | 显存 |
|---|---:|---|---:|---:|
| **Strata 0.1.73 + 2bpw + DSpark** | **26.62–27.73** | **300K** | 6.17 GiB | 4,883 MiB |
| Tintero 引擎 + IQ4_NL + served 缓存 | 7.04 | 4.1K | 16.42 GiB | 4,255 MiB |
| llamAmpere + MAPLE-64exp（备选） | 30.07 | 16K | 4.51 GiB | 5,969 MiB |

**Tintero 引擎这条在本机是"能跑但没意义"**：慢 4 倍、上下文小 75 倍。这不否定 #67 本身——它在 12 GB 卡上是 15.7 → 28.8 tok/s；问题纯粹是 6 GB 的显存结构（稠密 3.4 GiB + 预留）不给专家缓存留空间。

#### 七、磁盘清理结果

模型目录从 39.9 GiB 降到 **11.3 GiB**（累计释放约 45 GiB，含 E 盘其他清理），只保留三套 fastest 资产：

| 文件 | 大小 | 用途 |
|---|---:|---|
| `drofn/Inkling-2-Mini-8GB-64K.gguf` | 6.17 GiB | 主力：Strata + DSpark，27 tok/s @ 300K |
| `drofn/mtp.safetensors` | 0.59 GiB | DSpark 投机头 |
| `maple/…MAPLE-64exp-Work…` | 4.51 GiB | 备选：llamAmpere，30.07 tok/s @ 16K |

删除项及理由：`SQ-10.strata`（3.2 bpw 高保真但仅 12.4 tok/s，专家只上卡 524/3072）、`MAPLE-56exp`（被 64exp 全面压制）、`AD-IQ3_XXS`（门二不过）、三个 `dspark-*`/`mmproj`（引擎静默忽略）、两个 DFlash2（本卡 <24 GiB 被拒）、IQ4_NL（本节证否）。

#### 八、下载可靠性补充（16.42 GiB 实测）

- `hf-mirror.com` 单连接 0.27–0.67 MB/s；**24–32 线程可达 6–17 MB/s**，16.42 GiB 首轮 10624 s 完成 93%，补洞 89 s 收尾
- **不能同时跑两个下载进程**：它们会互相覆盖同一个 `.state.json`，进度看起来会倒退（实测 775 → 400）。Git Bash 的 `pkill -f` **杀不掉 Windows 的 python 进程**，必须 `taskkill /PID`
- 多次重启 + 双进程写入后，`sha256` 仍与 HF 一致（`cbdf3fa9…1af4`）——按偏移写入是安全的，坏的是进度记录
- 单分片 60 次重试仍可能失败（实测 868/869），必须按"已完成分片数 < 总数"判断是否需要补跑

## 11. 参考

### 11.1 本仓库

| 文件 | 内容 |
|---|---|
| `NOTES-local.md` | 105 KB，本机全部测量记录 |
| `common/common.h:344-371` | `common_params_speculative_draft` 全部参数 |
| `common/speculative.cpp` | 投机实现（163 KB） |
| `src/models/inkling2.cpp` | Inkling 2 计算图（1089 行） |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 融合匹配框架（`match_*` 系列） |
| `ggml/src/ggml-cuda/inkling2-fused.cu` | 融合 kernel（3106 行） |
| `ggml/src/ggml-cuda/cpy.cu` | 转置 kernel |
| `grammars/` | 9 个 gbnf（grammar 与投机目前解耦） |
| `scripts/inkling2-amd/` | `start.bat`、`stop.bat`、`wmma_peak_i8.cpp` |
| `tests/moe_batch.rs` | moe_gemv 微基准 |

### 11.2 关键代码位置速查

| 主题 | 位置 |
|---|---|
| `probabilistic` 参数 | `common.h:354` |
| `probabilistic` 分支 | `speculative.cpp:374, 2430` |
| seed 链 | `speculative.cpp:383, 2439` |
| `all_outputs` | `speculative.cpp:1605` |
| `sample_rnn` | `speculative.cpp:1624` |
| `p_min` 交互警告 | `speculative.cpp:3658-3660` |
| 五种 ngram | `speculative.cpp:84-88` |
| `p_split` | `common.h:348` |
| `n_min` | `common.h:345` |
| `backend_sampling` | `common.h:352` |
| `INKLING2_DSPARK_DEV` | `speculative.cpp:1515` |
| `match_mix` | `ggml-cuda.cu:4796-4898` |
| `rows_first` 传递 | `ggml-cuda.cu:6953` |
| `depth_mix_supported` | `inkling2-fused.cu:305-307` |
| `rows_first` stride | `inkling2-fused.cu:330-331` |
| `mix_rows` | `inkling2.cpp:528-548` |
| `can_be_transposed` | `cpy.cu:461-464` |
| 3-D 折叠 | `cpy.cu:206-247` |
| `cpy_scalar_transpose` | `cpy.cu:45-104` |
| `match_gate`（12 节点，bit 4） | `ggml-cuda.cu:4909` |
| trace key（MUL_MAT） | `ggml-cuda.cu:7050-7053` |
| `fattn-banded.cu` split | `fattn-banded.cu:1079` |
| 相对偏置路径 | `inkling2.cpp:306` |
| mix permute | `inkling2.cpp:540` |
| `table` permute | `inkling2.cpp:917` |
| `kq_b` permute | `inkling2.cpp:951, 964` |

### 11.3 外部仓库

**同卡 / 高价值**

- **`Chromadera/nib`**：https://github.com/Chromadera/nib（54★，同卡 186.8 tok/s）
  - `src/dspark_mtp.cpp`（47 KB）：shortlist head、无损采样、safetensors 解析
  - `src/kernels_sparse_global.hip`（126 KB）：Quest 稀疏注意力
  - `src/kernels_core.hip`（159 KB）：核心 kernel
  - `src/kernels_step7i_fused.hip`（121 KB）：融合步
  - `src/kernels_decode_fused.hip`（106 KB）：decode 融合
  - `src/kernels_fa_relbias.hip`（98 KB）：相对偏置 FA
  - `src/kernels_moe_v3.hip`（74 KB）：MoE
  - `src/kernels_gemv_soa.hip`（50 KB）：SoA GEMV
  - `docs/rx7900xtx/`：同卡完整报告
  - `scripts/spill_audit.sh`：零 spill 验证

- **`BenoitRanque/inkling2-loom-rx7900xtx`**：https://github.com/BenoitRanque/inkling2-loom-rx7900xtx（同卡 Loom 217@2k，需 Linux）

**思路可搬**

- **`Avyukth/inkling2-mini-3090-turbo`**：https://github.com/Avyukth/inkling2-mini-3090-turbo（`wo_ud` 量化数据）
- **`TheInfamousJrod/inkling2-sm86-lossless-tuning`**：https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning（Markov 融合 2.93×）

**三份社区方案**

- **`Makdok/llama.cpp-inkling2-amd`**：https://github.com/Makdok/llama.cpp-inkling2-amd（你的基座）
- **`Danmoreng/intel-b70-inkling2-mini-vllm`**：https://github.com/Danmoreng/intel-b70-inkling2-mini-vllm（无损投机 + n-gram 第二路径）
- **`lulakien/inkling2-mini-3090-recipe`**：https://github.com/lulakien/inkling2-mini-3090-recipe（最完整的工程方法论）

**负面参照**

- **`ellis-x/Inkling2Mini-for-Inkling2Mini`**：https://github.com/ellis-x/Inkling2Mini-for-Inkling2Mini（AI 自写引擎，DSpark 投机被量化否决；35 个分支 s000-s033）
- **`lmvdz/inkling-loopcd-hillclimb`**：https://github.com/lmvdz/inkling-loopcd-hillclimb（LoopCD 慢 5%；GaaD 思路）

**不适用**

- `SaloQT/rdna4-amd-infer`：https://github.com/SaloQT/rdna4-amd-infer（RDNA4 221 tok/s）
- `ruambo/Strata-gfx906`、`li0xffff7/ninfer-inkling2-kvmem-5070`、`pegainfer-project/kern-inkling-2mini`、`zapabob/inkling2-cuda-engine`、`spk-c/ninfer-all-rtx4090`、`synchopate/llama-modchip`、`turbo-tan/tqllm`、`benmaster82/Pithos`、`marfrit/arcint`

### 11.4 论文

- LoopCD：arXiv:2610.02185（对比解码，跨 pass）
- GaaD：arXiv:2611.28349（Grammar-as-a-Drafter）
- 2-bit SRFT KV-cache compression：arXiv:2611.29092（32 GB Mac 长上下文，17.09 tok/s @ 256K，不适用）

---

*整理日期：2026-12-01。合并自四轮调研，数据无删减。代码位置基于 `inkling2-amd` 分支当时快照。*
