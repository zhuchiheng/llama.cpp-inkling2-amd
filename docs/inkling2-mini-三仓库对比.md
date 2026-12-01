# Inkling 2 Mini 三份社区优化方案对比

> 三个独立仓库，同一个模型（Thinking Machines Inkling 2 Mini，26.4B MoE，128 专家取 8，24 层存储但 6–17 层跑三遍 = 48 次 layer application），三条完全不同的工程路线。
>
> 本文所有数字与结论均来自各仓库的 README、提交历史、启动脚本与工程笔记，标注了出处。**三家硬件、功耗、量化格式、测量口径都不同，横向数字不能直接比大小**，详见 §5。

---

## 1. 三个仓库

| 仓库 | 地址 | 一句话定位 |
|---|---|---|
| **AMD / llama.cpp** | https://github.com/Makdok/llama.cpp-inkling2-amd | 把 llama.cpp 在 RDNA3 上的 kernel 与计算图重写一遍 |
| **Intel / vLLM + SYCL** | https://github.com/Danmoreng/intel-b70-inkling2-mini-vllm | 在 vLLM 上叠三层改造（框架层 + Python patch + SYCL kernel），冲 200 tok/s |
| **NVIDIA / 3090 配方** | https://github.com/lulakien/inkling2-mini-3090-recipe | Python 只读挂载覆盖官方镜像，官方权重原样跑，配完整测试套件 |

三者均非上游项目，都是社区实验性分支/配方，各自只在一两张卡上验证过。

---

## 2. 各自解读

### 2.1 AMD — Makdok/llama.cpp-inkling2-amd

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

1. **相对位置偏置打废了 flash-attention**。Inkling 2 给每个 head 的 attention logits 加了一个相对位置偏置，Unsloth 发布版把它实现成 dense per-head mask，这直接把 WMMA flash-attention kernel 踢出可用范围 —— 32k 深度下读 2048 token 只有 500 tok/s。
2. **解码被 kernel launch 绑死**。每生成一个 token 约 **8100 次**小 kernel launch，深度 0 时只有 46.8 tok/s。

**解法**：

- **far mode**：把相对偏置放进常规 MMA/WMMA flash-attention kernel 内部求值（`FLASH_ATTN_EXT_BANDED` 的 "far" 模式），而不是在外面套 mask。配套做了：滑窗缓存按旋转环读、完全被 mask 的 K/V block 直接跳过、位置连续缓存的 causal mask 在 kernel 内算（不要 mask 张量）、q8_0 K/V 走 F16 副本、24 个 query head 对 8 个 KV head 用 3 head 一 tile（而非 4 带一个 padding 列）。
- **融合**：8100 → 约 **1215 次** launch/token。K 和 V 卷积、三个 loop gate 各一次 launch；router 的 top-k 与权重归一化合成一个 kernel。
- **量化**：GGUF Q4_K_M（社区量化），KV 默认 F16，长上下文降到 `-ctk q8_0 -ctv q4_0`。
- **DSpark drafter**：固定 `--spec-draft-n-max 3`，实测 3 在短上下文最优、长 prompt 后和 2 差不多。
- **多槽**：`-np N`，3 个以上 slot 生成时不再草稿（`INKLING2_SPEC_MULTI_NMAX` 默认 `0,3`）。

**实测（RX 7900 XTX 24GB，gfx1100）**：

| 场景 | prompt 读取 | 生成 | VRAM 峰值 |
|---|---|---|---|
| ctx 65536，drafter，52,804 token prompt | 3048–3050 tok/s | 110–111 tok/s | 19.05 + 0.25 GB |
| ctx 131072，q8_0 KV，同上 prompt | 2886–2901 tok/s | 114–117 tok/s | 19.58 + 0.25 GB |
| ctx 262144，q8_0 K + q4_0 V，249,584 token | 1195 tok/s | 70 tok/s | 20.28 + 0.23 GB |
| 4 会话并发（约 10k token 各） | — | 171–179 tok/s 合计 | 19.44 + 0.19 GB |

对比 Unsloth 发布版（ctx 32768，无 drafter）：读取 829 → 2998–3154 tok/s（3.6–3.8x），生成 42 → 92 tok/s（2.2x）。

**限制**：GPU 代码路径只在 RDNA3.0（gfx1100–1103）上启用，其他卡跑原版 kernel。只在 gfx1100 上构建和测过。Linux 未测试（作者在 Windows + HIP SDK 7.2 上测的）。

---

### 2.2 Intel — Danmoreng/intel-b70-inkling2-mini-vllm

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

- **量化**：EXL3 4-bit（trellis）专家 + BF16 稠密权重。与 GGUF 是完全不同的量化家族。
- **KV**：FP8 E4M3 共享池，`--kv-cache-memory-bytes 4311744512`。
- **Adaptive DSpark-7**：`INKLING2_DRAFT_MAX=7`，配 `INKLING2_ADAPTIVE_THRESHOLD=0.75` —— 置信度不到 0.75 就不猜满。
- **无损投机**：`draft_sample_method: "probabilistic"` + `rejection_sample_method: "block"`，Speculative Sampling 的无损版本，数学上保证输出分布与目标模型一致。
- **n-gram 投机第二路径**：`INKLING2_VLLM_NGRAM=1`，`prompt_lookup_min/max: 12`，直接在 prompt 里查 12-gram 匹配，不做神经草稿。

**⚠ 反直觉发现：Intel 把 vLLM 的招牌功能关掉了**

`serve-vllm-exl3.sh` 里默认：

```bash
--enforce-eager                            # 关掉 vLLM 的 CUDA graph 捕获
prefix_args=(--no-enable-prefix-caching)   # 默认关掉前缀缓存
```

只有设 `INKLING2_RING_PREFIX=1` 才换回 `--enable-prefix-caching --no-async-scheduling`，并打自己写的补丁 `vllm-single-slot-ring-prefix.patch`。

这说明两件事：

1. "用 vLLM"不等于白拿性能。vLLM 的 CUDA graph 和 paged prefix cache 在这个 MoE + 循环层模型上不合用，作者退回 eager 模式，自己用 `INKLING2_DECODE_GRAPH` + `SYCL_UR_USE_LEVEL_ZERO_V2` 做 graph 捕获。
2. 最终也做出了和 llama.cpp 同构的 ring buffer（单槽 ring prefix）。这跟 AMD 的"滑窗缓存按旋转环读"是同一个设计，两个作者独立收敛。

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

**关于 199.9 tok/s**：这是 **230W** 下、**expanding a synthetic zero matrix**（合成零矩阵，接受率接近 100%）的最好情况。真实编码负载在 180W 下是 165.9（4K）到 115.7（256K）。"更新 64 条 API 路由"这类真实 agent 负载是 166.7 tok/s。

**限制**：硬编码 `/lab` 路径；`serve-vllm-exl3.sh` 里有个 `deadline=$(TZ=Europe/Berlin date -d 'today 22:44')`，超过当天 22:44 就拒绝启动 —— 作者实验机的时间片限制，本地复现要去掉。

---

### 2.3 NVIDIA — lulakien/inkling2-mini-3090-recipe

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

- **死绑一个镜像 digest**。每个 overlay 替换的是那个确切构建（vLLM g7cb5dae22）的整个文件，换 tag 就得重做补丁。这一点 AMD 的源码编译反而更稳。
- **gpu-unlock 是第三方改卡**。GeForce Ampere 的 BF16/FP16 张量核 FP32 累加只有半速，Zagitta 的内核模块在启动时解除。作者承认同机 Qwen 配方 prefill +37%，本次 prefill 数字依赖它。**decode 不受影响**（带宽瓶颈）。坑：GPU reset 后解锁静默失效但模块还加载着（实测一次 64 而非 91 TFLOPS，prefill 低 22%）。
- **否决了自适应投机**：`Adaptive DSpark verify: needs varlen-graph overlays; break-even at batch 1 and temp-0 output not reproducible.` —— 在 3090 上打平甚至负收益，且 temp-0 不可复现。这与 Intel 报的 +15.7% 直接冲突（机制不完全相同，但是明确的警告信号）。
- 单卡 profile 要求显卡不接显示器（要占满整卡）。

---

## 3. 三家独立收敛的结论

三个作者互不相干，撞上了同一批墙。这是全文最有价值的部分。

### 3.1 相对位置偏置是头号瓶颈

| 仓库 | 诊断 | 解法 |
|---|---|---|
| AMD | 偏置被做成 dense per-head mask，把 WMMA flash-attention 踢出可用范围；32k 深度读 2048 token 只有 500 tok/s | far mode：把偏置放进 MMA/WMMA kernel 内部求值 |
| 3090 | 485K 深度时 full-attention prefill kernel 占 **71%** GPU 时间（每层每次 93.5 ms，约 64 TFLOPS）；偏置只回溯 1024 个 key，但 kernel 对每个 key block 都跑偏置加载和距离 mask | FAR_ATTN：先跑一段只覆盖偏置范围之外的 block（无偏置、无 mask），再跑剩下的；同一 kernel，无二次 merge |
| Intel | （未明说根因） | SLM 共享 XMX attention + FP32 gate 融进 parallel merge |

**同一个根因，三种解法。** 3090 那句「偏置只回溯 1024 个 key」是解开这个结的钥匙 —— 这是 Inkling 2 上最值钱的一条信息。

注意 FAR_ATTN 是 opt-in 且**非位相同**（fp32 rounding 级差异，max relative 1.4e-4），关掉时与原 kernel 位相同。AMD 的 far mode 没有报告数值差异。

### 3.2 launch 开销是共同瓶颈

| 仓库 | 数字 |
|---|---|
| AMD | 8100 → 约 1215 次 launch/token |
| 3090 | `moe_align` 从「15 个 kernel × 48 次访问，约 2 ms/token」压成 1 个 Triton kernel |
| Intel | 关掉 vLLM CUDA graph（`--enforce-eager`），自己用 SYCL graph 捕获 |

48 次访问来自模型结构：24 层存储，其中 6–17 层跑三遍 = 48 次 layer application。**这是 MoE + 循环层架构的必然代价，不是谁写错了。**

### 3.3 投机宽度必须随 batch 收缩

| 仓库 | 机制 |
|---|---|
| 3090 | `SPEC_SCHED` 按 batch 定宽：1 流 k=7，2 流 k=4，3–4 流 k=2，5+ 流 k=1 |
| Intel | `INKLING2_ADAPTIVE_THRESHOLD=0.75` 按请求置信度收缩 |
| AMD | `INKLING2_SPEC_MULTI_NMAX` 默认 `0,3` —— 3 个以上 slot 生成时干脆不草稿 |

3090 的表述最直接：**固定 k=7 在 8 流时反而输给完全不投机（429 vs 545 tok/s）**。AMD 和 Intel 都没敢明说这句话。

### 3.4 都被迫做了 graph 捕获

- AMD：`-DGGML_HIP_GRAPHS=ON`
- Intel：`INKLING2_DECODE_GRAPH=1` + `SYCL_UR_USE_LEVEL_ZERO_V2`
- 3090：保留 vLLM 的 CUDA graph，但 `max_cudagraph_capture_size` 限制在 16–64 token

**"用 vLLM 还是 llama.cpp"不是分水岭，graph 捕获是共同必需品。**

---

## 4. 200 tok/s 是怎么来的（以 Intel 为例）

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

**关于 199.9 这个数字**：README 自己写明是 230W + 合成零矩阵（接受率接近 100%）的最好情况。真实编码负载 180W 下是 165.9（4K）到 115.7（256K）。

---

## 5. 横向对比

### 5.1 架构与改法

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

### 5.2 性能（**注意口径不同，不可直接比大小**）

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

1. 硬件代际不同（RDNA3 / Xe-HPG / Ampere）、显存不同（24/32/24 GB）、功耗不同。
2. 测试口径不同：AMD 报 `llama-server` 端到端；Intel 区分 engine prefill 与 decode，且并发只统计「所有请求都在解码」的时段；3090 是 temp 0 + reasoning "low"，Intel 是 T=0.6。
3. 负载内容不同：3090 的 4.5 token/step 来自代码文本；Intel 的 2.2 含自适应收缩。
4. 3090 开着 gpu-unlock（第三方改卡提升张量核速率），prefill 数字依赖它。

### 5.3 一个反直觉的结论：单步成本接近，差距全在接受率

Intel 的 13.5 ms 和 3090 双卡的 13.7–14.2 ms **几乎相等**，但 3090 吞吐是 Intel 的近 2 倍（313 vs 166）。差别不在 kernel 效率，在**草稿命中率**。

同一个 DSpark 模型，接受率差一倍，原因有三条（README 都没直说）：

1. **采样温度**：3090 是 temp 0 + reasoning "low"；Intel 是 T=0.6。低温天然命中率高。
2. **量化一致性**：3090 用官方 checkpoint 原样的 NVFP4（不改盘上字节）；Intel 用 EXL3 社区量化。草稿模型和主模型的数值越一致，接受率越高。
3. **Intel 的自适应在拖后腿**：它自己的 A/B 就写了 —— 固定宽度反而从 124.3 → 125.3 tok/s。阈值 0.75 主动收缩草稿，是拿吞吐换别的。

**这条推论最重要：想提高 tok/s，先看接受率，不要先看 kernel。**

### 5.4 优劣与适用场景

| | 优势 | 代价 | 适合谁 |
|---|---|---|---|
| **AMD** | 8 个 commit，每个都是可读的优化点；far mode 思路最彻底（真把偏置做进 kernel 而非绕过）；源码编译不绑镜像 | 只支持 RDNA3.0；Linux 未测；没有测试套件；社区量化 | 想改 kernel、学原理的人 |
| **Intel** | 性能最高（真实负载 165.9）；40+ commit 覆盖框架+kernel+算法三层；无损投机；n-gram 第二路径；有完整 benchmark 脚本 | 硬编码 `/lab` 路径；22:44 时间片限制；EXL3 生态锁死；关掉了 vLLM 招牌功能 | 想理解 serving 框架层能榨出多少 |
| **3090** | 官方权重原样；不重编译，门槛最低；单卡 262K；双卡 1M；11 个测试脚本 + raw JSON + bit-exactness 对照 + 「试过并否决」清单；可复现性最好 | 死绑镜像 digest；依赖第三方改卡；三个 kernel 静默失败；否决了自适应投机 | 想立刻跑起来、要可复现的人 |

### 5.5 工程严谨度

| | 测试 | 原始数据 | 位精确对照 | 否决记录 |
|---|---|---|---|---|
| AMD | 部分（`test-backend-ops` case） | 无 | 有提及（"bit-identical"） | 无 |
| Intel | 20+ 脚本（`scripts/`） | 部分（benchmark archive） | 有提及 | 无 |
| 3090 | 11 个测试脚本 + `run_suite.sh` | **每次运行都有 raw JSON** | **35/35、72/72、E4M3 全 256 码** | **12 条「试过并否决」** |

3090 的 `docs/NOTES.md` §7「Tried and rejected」一节价值极高，里面 12 条否决记录（Full-attention BLOCK_M=64 是 0.84x、tail pipeline 3 段 -2%、DSpark k=4 单流 227 vs 245、`KV_MARGIN_MB=256` 能启动但长 prefill OOM 等）省下的时间比任何优化都多。

---

## 6. 可直接拿走的结论

1. **相对位置偏置只回溯 1024 个 key** —— Inkling 2 上最值钱的一条。AMD 和 3090 各自独立发现，做法不同（一个做进 kernel，一个跳过 block）但都有效。
2. **投机宽度必须随 batch 收缩**，固定宽度在多流下会输给完全不投机。3090 给了完整数据表。
3. **vLLM 的 sliding-window / short-conv 预留是隐藏的内存杀手**：12 个缓存 × in-flight 预留，64K 时每请求 2.36 GiB，比 64K 全注意力本身还多。llama.cpp 没这个问题 —— 这是「用 vLLM」的真实成本，Intel 那边也为此关掉了 prefix caching 和 CUDA graph。
4. **提高 tok/s 先看接受率**。单步成本三家都在 13–21 ms 量级，吞吐差 2 倍来自接受率 2 倍。
5. **量化的数值一致性影响投机接受率**。官方权重（3090）> EXL3（Intel）> GGUF（AMD）这条链上，接受率 4.5 > 2.2 ≈ 2.4，值得单独验证。

---

## 7. 参考来源

- AMD：README、`ggml/src/ggml-cuda/` 文件树、`inkling2-amd` 分支 8 个 commit
- Intel：README、`scripts/serve-coding-agent.sh`、`scripts/serve-vllm-exl3.sh`、`main` 分支 40+ commit
- 3090：README、`docs/NOTES.md`、`launch/serve.sh`、`patches/diffs/` 30 个 diff、`main` 分支约 20 commit

本文整理日期：2026-12-01。三仓库均在持续更新，数字以各仓库当时快照为准。
