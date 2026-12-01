> **本机实测配置（zhuchiheng）** —— 下面这段是本机（Windows 11 + Radeon RX 7900 XTX 外接、HIP SDK 6.4）
> 在 2026-11-29 的实测结论，其余部分为上游原文。源码改动见本文末尾「DFlash2 支持」一节。
>
> ## 硬件与构建
>
> | 项 | 值 |
> |---|---|
> | 机型 | Lenovo 21LF |
> | CPU | AMD Ryzen 7 8845H（8 核 16 线程，带 Radeon 780M 核显） |
> | 内存 | 32 GB DDR5-7500（4 × 8 GB Hynix；系统可见 28 GB，余下被 780M 核显占用） |
> | GPU | AMD Radeon RX 7900 XTX 24 GB（gfx1100，RDNA3），eGPU 走 OCuLink |
> | 系统 | Windows 11 家庭中文版（Build 26200） |
> | 驱动 | Adrenalin 32.0.23033.1002 |
> | HIP SDK | 6.4（上游按 7.2 测的） |
>
> ```bat
> set GPU_TARGETS=gfx1100
> scripts\inkling2-amd\build-hip.cmd build-hip
> ```
>
> 约 9 分钟，产物在 `build-hip\bin`。
>
> ## 用的文件（复现请严格对齐）
>
> | 用途 | 文件 | 字节 | gguf arch | 来源 |
> |---|---|---|---|---|
> | 模型 | `Inkling-2-Mini-UD-Q4_K_XL-old.gguf` | 17,629,759,456 | `inkling2` | `unsloth/Inkling-2-Mini-GGUF` 的 `Old_Support/` |
> | drafter（推荐） | `dflash2\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` | 537,695,136 | `dflash` | `maternion/Inkling-2-Mini-DFlash2-GGUF` |
> | drafter（对照） | `dspark-Inkling-2-Mini-Q8_0_Old.gguf` | 402,278,560 | `dflash` | `unsloth/Inkling-2-Mini-GGUF` 的 `Old_Support/` |
> | 视觉（可选） | `mmproj-Inkling-2-Mini-Q8_0.gguf` | 345,910,944 | `clip` | `ggml-org/Inkling-2-Mini-GGUF` |
>
> **文件名里的 `-old` 不能省**：本分支只认 `inkling2` 老布局，上游 2026-11-21 合并的 `inkling2_loop` 会报
> `unknown model architecture`。
>
> 主模型虽然叫 `UD-Q4_K_XL`，实际内容是混合量化：NVFP4 10.68 GiB（前 20 层专家）+ Q8_0 5.59 GiB（后 4 层及
> attention/embd）+ F32 0.14 GiB。后 4 层保 Q8_0 是 Unsloth 的 UD 策略，这决定了 `few-row MMQ WMMA` 那类
> 只支持 Q4_K/Q5_K/Q6_K/IQ4_NL 的上游优化在本模型上用不上。
>
> ## 算力基线（`llama-bench`，无 drafter）
>
> ```bat
> build-hip\bin\llama-bench.exe -m <model> -dev ROCm0 -ngl 99 -fa 1 -p 512,2048 -n 128 -r 2
> ```
>
> pp512 **3308.55** / pp2048 **3289.28** / tg128 **92.53** tok/s（`llama-bench` 默认 ubatch）。
> 加 `-ub 1536` 后同一命令读到 pp8192 **3802**、`-ub 1024` 读到 **3833**，见下面的 `-ub` 一节。
>
> ## 三种 drafter 的对比（counting 场景，最好情况）
>
> 单 slot，counting prompt（1200 token，thinking off），32k 上下文 F16 KV。
>
> | drafter | **writing** | 接受率 | mean len |
> |---|---|---|---|
> | **DFlash2** | **155.5 / 158.6 / 168.1**（三次） | **78.9%** | **4.85** |
> | DSpark | 134.0 | 66.8% | 2.61 |
> | 无 drafter | 88–93 | — | — |
>
> counting 是最理想的情况（数字序列高度可预测）。换成散文体摘要，接受率掉到 40–56%，速度见下面的完整对比。
>
> ## 完整对比：DFlash2 vs DSpark，三档上下文 × 多个深度（2026-11-29 重测）
>
> 这张表第一版每格只跑一次、采样用 `temperature 0.1`。后来实测发现那种口径的极差能到 20%（比要测的差异还大），
> 所以整表重测：**greedy 采样**（`temperature 0`、`top_k 1`）、**逐字节相同的 prompt**、**每格 3 次**。
>
> 所有数字条件一致：同一模型、同一张卡、`--spec-draft-n-max 5`、散文体摘要 prompt、`max_tokens 400`、
> 不加载视觉编码器、单 slot；第一次跑 `cache_prompt: false`，后两次用 prompt cache（只影响 prefill，不影响 decode）。
> 「极差」列是 3 次的 (最大−最小)/均值。
>
> ### 65536 上下文（F16 KV，`--spec-draft-n-ubatch 512`）
>
> | 深度（prompt token） | DSpark | DFlash2 | 提升 | 极差 D / F |
> |---|---:|---:|---:|---:|
> | 1739 | 109.8 | **150.1** | **+36.7%** | 4.9% / 5.9% |
> | 25675 | 100.2 | **114.3** | **+14.1%** | 5.0% / 1.0% |
>
> ### 131072 上下文（`-ctk q8_0 -ctv q8_0`，`--spec-draft-n-ubatch 256`）
>
> | 深度（prompt token） | DSpark | DFlash2 | 提升 | 极差 D / F |
> |---|---:|---:|---:|---:|
> | 1739 | 105.0 | **128.3** | **+22.2%** | 7.4% / 15.3% |
> | 25675 | 99.9 | **105.5** | +5.6% | 2.5% / 22.5% |
> | 85471 | 99.3 | **105.8** | +6.5% | 16.1% / 16.3% |
>
> ### 262144 上下文（`-ctk q8_0 -ctv q4_0`，`--spec-draft-n-ubatch 256`，
> `INKLING2_DRAFT_KV_WINDOW=32768 INKLING2_FAR_Q8_HEADS=2`）
>
> | 深度（prompt token） | DSpark | DFlash2 | 提升 | 极差 D / F |
> |---|---:|---:|---:|---:|
> | 1739 | 97.9 | **106.8** | +9.1% | 9.6% / 21.6% |
> | 25675 | 103.0 | **112.2** | +8.9% | 22.0% / 7.2% |
> | 145267 | 67.3 | **81.2** | **+20.7%** | 5.2% / 9.2% |
>
> **读法**（和第一版结论不同的地方要特别注意）：
>
> 1. **DFlash2 赢下全部 8 格**，第一版里唯一反超的 131072/~30k（当时 −3.4%）没有复现，这次是 +5.6%。
> 2. 优势**在浅上下文最大**（+36.7%），深上下文仍然可观（262144/145k 是 +20.7%），但 131072 的两个深点只有
>    +5.6% 和 +6.5%——第一版"深上下文优势最大、DSpark 在深 KV 掉得更快"的说法只对 262144 那一档成立。
> 3. 131072 那三格的极差到 15–22%，所以 +5.6% 和 +6.5% 这两个**处在噪声范围内**，只能说"没有证据表明 DSpark 更好"，
>    不能说"DFlash2 明显更快"。所有 +14% 以上的格子都远超噪声。
> 4. 绝对速度比第一版表高（greedy 下接受率更高、没有采样开销），所以**不要拿第一版的绝对值去和别的机器或别的
>    采样参数比**；要比就比同一列。
>
> 深上下文本身很慢（145k 深度 81.2 tok/s），这是长上下文的固有代价，与 drafter 无关。
>
> ### prefill 不受 drafter 影响
>
> 同一深度下两种 drafter 的 prefill 差 <1%（如 30k 深度：DSpark 2550 / DFlash2 2549 tok/s）。
> prefill 只跟上下文长度和 KV 类型有关（~2k 那一列是全新进程的第一个请求，含 HIP 内核预热，热身后的重复请求会更高）：
>
> | 上下文档 | ~2k | ~30k | 深（100k+） |
> |---|---:|---:|---:|
> | 65536 | 2493 | 2582 | — |
> | 131072 | 2435 | 2550 | 2081（100k） |
> | 262144 | 2351 | 2485 | 1670（170k） |
>
> ## 三档上下文的完整启动参数
>
> `start.bat` 已按上下文自动选择，下面是它实际展开的命令行，便于手工复现：
>
> ```bat
> :: 65536 档（最快，F16 KV）
> llama-server -m <model> -dev ROCm0 -ngl 99 -fa 1 -c 65536 -np 1 -b 8192 -ub 1536 ^
>   --jinja --no-reasoning-preserve -md <dflash2> -ngld 99 --spec-type draft-dflash2 ^
>   --spec-draft-n-max 5 --spec-draft-n-ubatch 512 --mmproj <mmproj> ^
>   --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --host 127.0.0.1 --port 8080
>
> :: 131072 档：加 KV 量化，ubatch 降 256
>   -ctk q8_0 -ctv q8_0 --spec-draft-n-ubatch 256
>
> :: 262144 档：KV 不对称，并设两个环境变量
>   -ctk q8_0 -ctv q4_0 --spec-draft-n-ubatch 256
>   set INKLING2_DRAFT_KV_WINDOW=32768
>   set INKLING2_FAR_Q8_HEADS=2
> ```
>
> 各档实测显存（专用）与 needle 命中：
>
> | 上下文 | KV | 显存 | 最深测试 | 该深度 decode | needle |
> |---|---|---:|---:|---:|---|
> | 65536 | F16 | 19.1 GB | 51355 | 97.1 | 命中 |
> | 131072 | q8_0+q8_0 | 21.2 GB | 102615 | 87.3 | 命中 |
> | 262144 | q8_0+q4_0 | 22.3 GB | 170947 | 68.1 | 命中 |
>
> **`--spec-draft-n-ubatch` 从 131072 起必须是 256**：用 512 时 drafter 自己的缓存把 buffer 挤进共享内存，
> prompt 读取从 ~2900 掉到 ~77 tok/s，且**完全不报错**。这是本机踩过最深的坑，症状像「编译坏了」。
>
> ## `-ub` 是 prompt 读取的总开关（2026-11-29 实测）
>
> 本分支自 11-26 起用 `-b 8192 -ub 2048`，当初只比较过**写入**（136.39 对 134.87），prefill 从来不在那个比较里，
> 而 ubatch 恰恰只影响 prefill。重测（`-b 8192`，llama-bench 无 drafter，RX 7900 XTX）：
>
> | `-ub` | pp8192 | pp65536 |
> |---|---:|---:|
> | 512 | 3252 | — |
> | 1024 | **3833** | **3015** |
> | 1536 | 3802 | 2599 |
> | 2048（旧默认） | 2974 | 2378 |
> | 4096 | 3005 | — |
>
> 走真实 server（262144 档 + DFlash2 + 视觉编码器，固定 25675 token 散文 prompt，每次 3 轮）：
>
> | 档 | `-ub` | prefill | 写入 |
> |---|---|---:|---:|
> | 65536 F16 | 2048 | 2423 | 108.4 |
> | 65536 F16 | **1536** | **2711** | 105.0 |
> | 262144 q8_0 K + q4_0 V | 2048 | 2350 | 111.5 |
> | 262144 q8_0 K + q4_0 V | **1536** | **2525** | **122.2** |
> | 262144 q8_0 K + q4_0 V | 1024 | 2710 | 96.0 |
>
> 写入那一列的两个值在独立的两轮里完全复现（同一个接受率、同一个生成长度），不是采样噪声。结论：**`-ub 1536` 两边都赢**，
> 已是 `start.bat` 默认（`set INK_UB=1024` 走一次性长文档档，prefill 再快 7%、写入慢 14%）。2048 与 4096 两侧都更慢。
>
> 用新默认实测（262144 + 视觉 + DFlash2，25675 token）：**prefill 2614、写入 131.5 tok/s、接受率 57.5%**，
> 旧的 2048 是同 prompt 2350 / 111.5。
> 深档（145,267 token，同为 `-ub 2048`）prefill **1704 → 1846**（+8.3%）：far 注意力的 tile 宽度改成按深度自适应
> （`n_kv ≥ 16384` 且单批 ≥ 1024 token 时每个 tile 装 32 个 query，短环仍用 16）。decode 不受影响，该路径的 query 数
> 远小于 1024，不会走宽 tile。做法与数据见 `NOTES-local.md`「The deep-context attention kernel is at the MMA roofline」。
> far 注意力「直接读 q8_0 K / q4_0 V 反量化」这条路径**默认关闭**（`GGML_CUDA_INK2_FA_DEQ=1` 才开）：单看该算子快 8.9%，
> 但每个 tile 多出 8 倍的载入指令，端到端 pp145000 反而慢 6~15%、pp32768 慢 24%（两个顺序都复现）。原因与数据见
> `NOTES-local.md` 的「Correction」一节；代码保留给功耗特性不同的机器。
>
> ## 视觉（可选，约 0.33 GB）
>
> `--mmproj <mmproj>` 即可。三张合成图实测（thinking off）：
>
> | 图 | 问题 | 回答 |
> |---|---|---|
> | 纯红 256×256 | 什么颜色？ | `Red` |
> | 红/绿/蓝三等分 | 从左到右描述 | `Red, green, blue.` |
> | 白底黑圆 | 形状和颜色？ | `The shape is a circle, and it is black.` |
>
> 顺序也答对，说明不是只报主色。`start.bat` 默认加载，`set INK_NO_VISION=1` 可关闭并省下 0.33 GB。
>
> ## DFlash2 支持：本仓库的四处改动
>
> 上游的 DFlash2 移植（llama.cpp PR #33073）没有覆盖 Inkling 的 drafter。四处改动缺一不可：
>
> | 改动 | 文件 | 缺失后果 |
> |---|---|---|
> | 加载 `token_embd_norm` | `models/dflash2.cpp` | `wrong number of tensors; expected 82, got 81`，加载失败 |
> | **应用** `token_embd_norm`（`build_layers`） | `models/dflash.cpp` | 能加载，但接受率 0.1%、速度 30 tok/s |
> | logits 裁到目标真实词表后再 `ggml_top_k` | `models/dflash2.cpp` | `failed to add token 200565`，服务中止 |
> | selector 分数 softcap（而非最终 logits） | `models/dflash.cpp`、`models/dflash2.cpp`、`llama-arch.*`、`llama-hparams.h` | 接受率 0.1% |
>
> 两个必须注意的点：
>
> - `token_embd_norm` 必须在 `load_tensors_dflash2()` 里创建，不能在 `load_tensors_inkling2()`（那是 DSpark 路径），
>   否则**主模型**会报 82 vs 81。
> - **加载了不等于用了**。只加载不应用时，实测 136.53 tok/s，看起来像「DFlash2 没用」，实际 drafter 一直在
>   用未归一化的 embedding 空转。`maternion` 的模型卡专门警告过这点。
>
> 词表裁剪不只对 Inkling 有意义：任何 lm head 被 padding 到比目标词表更宽的 drafter 都会踩。
> Inkling 把 200058 补到 201024。
>
> ## 一键启动 / 一键关闭
>
> ```bat
> scripts\inkling2-amd\start.bat                  :: 默认 ctx 262144，端口 8080
> scripts\inkling2-amd\start.bat 65536 8081       :: 换上下文和端口
> scripts\inkling2-amd\stop.bat                   :: 关闭
> ```
>
> `start.bat` 会先校验二进制、模型、drafter、mmproj 是否存在，用 `--list-devices` 确认 `ROCm0` 确实是 7900 XTX
> （外接卡掉线时 `ROCm0` 会变成 780M 核显），检查端口占用，再轮询 `/health` 直到就绪。
> 日志在 `run\llama-server.err.log`。可用 `INK_MODEL` / `INK_DRAFT` / `INK_MMPROJ` / `INK_CTX` / `INK_PORT` /
> `INK_NO_VISION` 覆盖默认值。
>
> **注意 `start.bat` 目前固定用 DFlash2**（`--spec-type draft-dflash2` 写死）。要跑 DSpark 对照，用上面的
> 完整命令行手工启动并改 `--spec-type draft-dspark` + `-md <dspark>`。
>
> ## 本机踩过的坑
>
> 1. **必须 `-dev ROCm0`**。这台机器的 Ryzen 780M 核显也被枚举成第二个设备，不钉死会把层摊到核显上。
> 2. **别用 Vulkan 后端**。同一份代码编 Vulkan 版只有 **13.0 tok/s**（比 HIP 慢 7 倍），
>    因为 banded flash attention 和 NVFP4 WMMA 只在 HIP/CUDA 路径上。用 `scripts\inkling2-amd\build-hip.cmd`。
> 3. **只认老架构名 `inkling2` 的 GGUF**。`inkling2_loop` 会报 `unknown model architecture`。
> 4. **外接卡掉线**。Windows 报 Code 45（`CM_PROB_PHANTOM`）时显卡从总线消失，重新插拔扩展坞即可；
>    重插后设备枚举顺序可能变，用 `--list-devices` 确认再跑。
> 5. **`writing` 与接受率强相关**，只报 tok/s 会被误读，引用时请连接受率一起写。
> 6. **思考关不干净**。`reasoning_effort: none` 仍会思考，`max_tokens` 给 200 时思考吃光预算、`content`
>    返回空字符串（正文在 `reasoning_content`）。短问答至少给 1000 token。
> 7. **批处理脚本的坑**（改 `start.bat` 前必读）：`rem` 行里的 `&` 和 `>` 会被执行；`if (...)` 块内
>    `echo (文字)` 的括号会提前闭合块；嵌套 `if defined X if not exist Y (` 会吞掉后续所有行；
>    `sed -i 's/$/\r/'` 对已是 CRLF 的文件会变成 CR-CR-LF。
> 8. **`GGML_CUDA_INK2_FA_Q8GQA_V4=0` 会崩，别设它**。2026-11-29 在 262144 档 + DFlash2 上实测：prompt 读完（25,675
>    token / 2,709 tok/s）后，第一个验证步抛出 `got exception: invalid vector subscript`（HTTP 500），每次请求都崩。
>    **单行 decode 不会触发**，所以用 `llama-bench -n 128` 测这个开关会得到 90.00 对 86.84 的"更好"数字——
>    llama-bench 不起 drafter，压根不构造验证批。而这个开关的文档定义恰恰就是"2 到 8 行的验证批走向量核"。
>    默认值是 `1`（本页所有测量都用默认），在回退路径修好前别动。
> 9. **别用减量来提速**。KV 从 F16 换 q4_0（读得更少）实测更慢（81.12 vs 84.50 tok/s）。带宽和算力都不是
>    瓶颈：decode 每 token 读 1.70 GiB，实测带宽 153 GB/s（卡峰值 909），算力 0.95 TFLOPS（峰值 123）。
>    时间花在 MoE 的稀疏 gather 上——每层从 128 个专家里挑 8 个，各自从显存不同位置读。

---

# Inkling 2 Mini on AMD Radeon (ROCm/HIP): the branch's design, with this machine's numbers

Branch `inkling2-amd`. The sections below explain how the branch works and what each switch does. **Every performance
number in them is this machine's measurement** -- Radeon RX 7900 XTX 24 GB over OCuLink, Ryzen 7 8845H, 32 GB RAM,
Windows 11 Home build 26200, HIP SDK 6.4 -- using the files listed in the Chinese section above
(`Inkling-2-Mini-UD-Q4_K_XL-old.gguf` + the DFlash2 drafter). The upstream branch was tuned with a different file
(`h6-lbf16`) and the DSpark drafter; where a figure here differs from what upstream published, this machine's figure
is the one that applies to the files above.

Headline, this machine, context 65536, prose summary prompt:

| setup | writing (1739 / 25675 prompt) | acceptance |
|---|---:|---:|
| DFlash2 drafter | **150.1 / 114.3** | 59.1 % / 44.8 % |
| DSpark drafter | 109.8 / 100.2 | 41.0 % / 40.4 % |
| no drafter | 88-93 | - |

Taken greedily (`temperature 0`, `top_k 1`), three runs per cell; see "Writing by context and depth" below for the
spread and for why the greedy figures sit above the earlier `temperature 0.1` ones.

On a counting prompt (1200 tokens, highly predictable) DFlash2 reaches **155-168 tok/s** at 32k context with an F16 KV
cache. That is the best case, not the everyday one; the three-tier table in the Chinese section has the full picture.

> **This is not upstream llama.cpp.** This branch is the Unsloth llama.cpp release
> [b12568-mix-8eebad4](https://github.com/unslothai/llama.cpp/releases/tag/b12568-mix-8eebad4) (upstream b12568 plus the
> pull requests Unsloth merged for Inkling 2), with changes that make
> [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) fast on AMD GPUs under ROCm/HIP. It is
> experimental: it was tuned and measured on one GPU model, the Radeon RX 7900 XTX (RDNA3, gfx1100, 24 GB), and its GPU
> code paths only switch on for RDNA3.0 GPUs (gfx1100-gfx1103); every other GPU runs the stock kernels of the release
> (see "Which AMD GPUs"). It is not affiliated with ggml-org, Unsloth or Thinking Machines.
> The upstream README follows after the horizontal line at the end of this section.

## What it is

Inkling 2 Mini (Thinking Machines, 26.4B parameters, mixture of experts with 128 experts and 8 per token, 24 stored layers
of which layers 6-17 run three times with shared weights: 48 layer applications per token) ran in llama.cpp only with
Unsloth's merged release when this work started (2026-11-20). Built for HIP, that release is slow on RDNA3 for two
reasons:

1. Inkling 2 adds a relative-position bias per head to the attention logits. The release builds it as a dense per-head
   mask, which also takes the WMMA flash-attention kernel out of play: reading 2048 tokens at a depth of 32k runs at
   500 tok/s (llama-bench, `-ub 512`, measured on RX 7900 XTX).
2. Decoding is bound by kernel launches: about 8100 small kernels per generated token, 46.8 tok/s at depth 0.

The branch, on top of the import of the release archive:

| commit | content |
|---|---|
| 2 ports (author Daniel Han) | unslothai/llama.cpp#385 (dense bias chunked over query rows) and #386 (banded flash attention for the bias), open pull requests that are not in the release |
| ggml far mode | the relative bias evaluated inside the regular MMA/WMMA flash-attention kernel ("far" mode of `FLASH_ATTN_EXT_BANDED`), wrapped sliding-window caches read as rotated rings, fully masked K/V blocks skipped, the causal mask of a position-contiguous cache applied inside the kernel (no mask tensor), q8_0 K/V read through an F16 copy, tiles of 3 query heads for the 24 query heads over 8 K/V heads (instead of 4 with a padding column), branchless NVFP4 scale decode; for 2-8 query rows over a q8_0 cache, a kernel that serves the 3 query heads of a K/V head in one block, also with several K/V streams and with a q4_0 V beside the q8_0 K |
| llama reading path | the Inkling 2 graph on the far op (its relative-bias table as one flat product, the global cache without a mask tensor, a q8_0 global cache in groups of K/V heads with the sliding-window cache kept F16, also with a q4_0 V), KQ masks built on the device, follow-up prompts kept on the far path, sliding-window rings kept in one rotation after rejected drafts and restores, restored sliding-window states put back in the cells they were saved from (a restored conversation continues exactly like the kept one), host fills of the relative positions and of the first mask row without per-cell lookups, a graph order that lets the backend fuse; options, off by default: the drafter's full-attention cache as a window, the last layer application on the last rows only |
| ggml-cuda fusions | fused kernels for the small-op patterns of the Inkling 2 graph (also for steps of several sequences), Q8_0 mat-vec on F32 activations, grouped Q8_0 products (also over other activations of the same shape), NVFP4 MoE mat-vec tile and grid order, per layer application the row ops after the projections, the K and V convolutions and the three loop gates in one launch each, the router's top-k with the weight normalisation in one kernel: about 1215 launches per generated token instead of 8100; the loop controllers of prompt batches in three WMMA kernels; the depth mix and the short convolution with their loads held in registers (bit-identical); a relative-bias kernel for decode batches with one thread per key and token; expert products of prompt batches on FP16 WMMA instead of int8 MMQ (NVFP4 in tiles of 96 tokens, and Q8_0 / Q5_K from 256 tokens), with the SITU activation of the gate_up projection written by that kernel in FP16 and the down projection of the same experts in the same call (bit-identical), and small tiles spread over its 8 warps; an optional 2-int NVFP4 expert mat-vec for verify batches (off by default, other rounding); one kernel that uploads the staged inputs of a split |
| drafter | DSpark drafter: head computed only for the drafted positions and partly precomputed at start-up, drafted tokens picked on the device (no logits read back), target features injected from the device, compute buffer sized to its real outputs; one wait for the sampled outputs of a decode instead of one per getter |
| several slots | decode and verify steps of several conversations in one ubatch while prompts are read alone (on the far path), with the compute buffer reserved for that; no drafts while 3 or more slots generate; the drafter injections of every slot in one decode |
| scheduler input uploads | the small inputs of each split staged in pinned memory and uploaded on the GPU stream (one kernel per split) instead of one synchronous copy each; no GPU wait before a CPU split that follows a GPU split (the drafter's); a video-memory diagnostic |
| compute-buffer headroom | device compute buffers get a margin when they are (re)allocated, so that the small growths of later requests do not reallocate them (with ROCm on Windows a reallocation keeps the old block and can push the process into shared memory); allocator diagnostics |
| server prompt cache | an option, off by default (`INKLING2_CACHE_TAIL`), that also saves a slot to the RAM prompt cache when the next prompt would drop a long tail of it: for conversations that share a long prefix and take turns on one slot |
| tooling | test-backend-ops cases, batched generation and the rollback depth in llama-bench |
| docs | this section, `scripts/inkling2-amd` (build, check, and a gateway that loads the server on the first request), `.gitignore` |

## Which AMD GPUs

The GPU code paths of this branch are gated by one test, `ggml_cuda_ink2_arch_ok` (in
`ggml/src/ggml-cuda/inkling2-fused.cuh`): true on RDNA3.0 GPUs (gfx1100, gfx1101, gfx1102, gfx1103), false on every
other GPU and in CUDA builds, which then run the stock code of the release. Only gfx1100 was built and measured. The
staged input uploads of the scheduler are host code and are used on every ROCm device; only their batched upload kernel
is gated to RDNA3.0. The compute-buffer headroom, the two sliding-window cache changes, the host fills of the first mask
row and of large windows, the single wait for sampled outputs, the draft cap of the server and its prompt-cache option
are host code for every backend (table).

| change | where it runs | elsewhere |
|---|---|---|
| far mode (bias inside the flash-attention kernel, rotated rings, skip of masked K/V blocks, the bias table as one flat product, the causal mask of the global cache computed in the kernel, a q8_0 global cache read through an F16 copy), 3-head flash-attention tiles for a GQA ratio of 3 (any model with that ratio and head size 128), single-row tile kernel for decode, fused small-op kernels, relative-bias kernel of decode batches, Q8_0 mat-vec on F32 activations and grouped Q8_0 products (any model with Q8_0 weights), NVFP4 MoE mat-vec with 4 rows per block in slot-fast grid order, expert products of prompt batches on FP16 WMMA (any model with NVFP4 experts, or Q8_0 / Q5_K experts in batches of 256 tokens or more), the top-k router kernel with the weight normalisation and a rank selection (a router of 128 experts with sigmoid scores and a selection bias) | RDNA3.0 (gfx110x) | stock kernels. `GGML_CUDA_INK2_ANY_AMD=1` also enables them on the other AMD GPUs (RDNA3.5, RDNA4, RDNA1/2, GCN, CDNA): untested, the fused kernels assume 32-lane warps |
| quantized KV cache with 1 to 8 query rows (decode, verify batches) on the vector kernel, which reads it in place; for 2 to 8 rows over a q8_0 cache with head size 128 and a GQA ratio of 3, a kernel that serves the 3 query heads of a K/V head, also with several K/V streams and with a q4_0 V (any model with such a cache) | RDNA3.0 (gfx110x) | the stock choice (tile kernel with an F16 copy of the cache for some shapes) |
| shape of the stock Q8_0 mat-vec for one column | RDNA3.0 (mat-vec table `RDNA3_0`) | stock |
| branchless decode of the NVFP4 scales (same values) | RDNA3 and RDNA3.5 device code (gfx11) | stock |
| Inkling 2 attention without the far mode | ROCm devices: the dense path (the generic banded kernel of #386 was slower there); NVIDIA: the tensor-core banded kernel of #386; other backends: the path of the ports | |
| Inkling 2 graph changes (device-built masks, graph order), follow-up prompts on the far path, restore order of checkpoints, restored sliding-window states put back at position mod ring size, relative positions written in place on the host, several sequences per ubatch only for short steps and the compute-buffer reserve for it, the optional last layer on the last rows | every backend, Inkling 2 only (the restore placement also for its DSpark drafter) | |
| DSpark drafter changes, drafter injections of several slots in one decode, the optional window of the drafter's full-attention cache (`INKLING2_DRAFT_KV_WINDOW`) | every backend; the injections and the window for any drafter of the dflash architecture; target features from the device only when the first GPU is a CUDA or ROCm device; the device-side wait for the target batch only on ROCm | host copies and the host wait of the release |
| one wait for the sampled outputs of a decode instead of one per getter | every backend, every model | |
| no drafts while 3 or more slots generate (`INKLING2_SPEC_MULTI_NMAX`, default `0,3`) | llama-server, every model served with a drafter | |
| KQ mask fill of a standard sliding window of more than 4096 cells (same values) | every backend, every model with such a window (not with ALiBi) | |
| staged input uploads of the scheduler, no GPU wait before a CPU split after a GPU split | ROCm devices: one upload kernel per split on RDNA3.0, one asynchronous copy per input on the other AMD GPUs (untested there) | the synchronous copies and the wait of the release |
| headroom on device compute buffers when they are (re)allocated | every backend with device memory, every model | |
| sliding-window cache kept F16 when the KV cache is quantized; the head of a sliding-window cache after a tail removal and no restart at cell 0 there | every backend, every model with a sliding-window cache | |
| first KQ mask row of a sequence filled from the cell positions only when every used cell belongs to that sequence (same values) | every backend, every model whose KQ mask is filled on the host (not with ALiBi or M-RoPE) | |
| `INKLING2_CACHE_TAIL` (off by default): prompt-cache save and lookup when a slot would lose at least n tokens | llama-server, every backend and model, only when set | |

A build only contains kernels for the targets given at build time (`GPU_TARGETS`): build for your GPU. On an RDNA3.0
GPU other than gfx1100 run the verification below before anything else.

## Requirements

- An AMD GPU supported by ROCm/HIP with enough memory: the recommended setting below (16.42 GB file, DFlash2 drafter, 65536
  context) peaked at 19.1 GB dedicated, so a 24 GB GPU is the practical minimum to
  keep everything on the GPU (see "Context, ubatch and VRAM"). The speed-ups need an RDNA3.0 GPU (RX 7900 XTX / XT / GRE, RX 7800 XT, RX 7700 XT,
  RX 7600, Radeon PRO W7000, the Radeon 780M/760M integrated GPUs); others run at the speed of the release.
- The HIP SDK for Windows or ROCm on Linux. This machine used HIP SDK 6.4 on Windows (upstream measured with 7.2); Linux was not tested with this branch.
- CMake and Ninja; on Windows the Visual Studio C++ build tools.
- Flash attention (`-fa 1`) and an F16 or BF16 KV cache (the default) for the fast path, or a q8_0 cache (`-ctk q8_0
  -ctv q8_0`) for long contexts (see "Context 131072"), or q8_0 K with q4_0 V (`-ctk q8_0 -ctv q4_0`, see "Contexts
  196608 and 262144"); other quantized KV caches fall back to the dense bias.

## Build

Windows (HIP SDK installed, `HIP_PATH` set by its installer), from the root of this repository:

```bat
set GPU_TARGETS=gfx1100
scripts\inkling2-amd\build-hip.cmd [build-dir]
```

Variables of the script: `GPU_TARGETS` (default gfx1100; a list such as `gfx1100;gfx1101` works), `VCVARS` (path of
`vcvars64.bat`; found with `vswhere` when unset), `INK_CMAKE` (extra configure options, e.g. `-DLLAMA_BUILD_TESTS=ON`),
`INK_TARGETS` (default `llama-server llama-bench llama-perplexity llama-cli llama-quantize`; add `test-backend-ops`
with the tests option). The build directory defaults to `build-hip` and the binaries land in `<build-dir>\bin`. The
configure step runs once per build directory. Options: `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON
-DGGML_NATIVE=ON`, the HIP SDK's clang as C and C++ compiler. `GGML_NATIVE=ON` tunes the CPU code for the build
machine: turn it off for binaries meant for other machines. With the default targets and one GPU target a full build
took about 8 minutes.

Linux (ROCm; not tested with this branch, same options except the Windows-only ones):

```sh
GPU_TARGETS=gfx1100     # your GPU: rocminfo | grep -m1 -o 'gfx[0-9a-f]*'
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$(hipconfig -l)/clang" -DGGML_HIP=ON -DGPU_TARGETS="$GPU_TARGETS" \
  -DGGML_HIP_GRAPHS=ON -DLLAMA_CURL=OFF
cmake --build build-hip --target llama-server llama-bench llama-perplexity llama-cli llama-quantize -j "$(nproc)"
```

## Run

```sh
MODEL=<path to Inkling-2-Mini-UD-Q4_K_XL-old.gguf, see "Files" below>
DRAFT=<path to dflash2/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf, see "Files" below>
MMPROJ=<path to mmproj-Inkling-2-Mini-Q8_0.gguf, or drop --mmproj for text only>
llama-server -m "$MODEL" -ngl 99 -fa 1 -c 65536 -np 1 -b 8192 -ub 1536 --jinja --no-reasoning-preserve \
  -md "$DRAFT" -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-n-ubatch 512 \
  --mmproj "$MMPROJ" \
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":"none"}' --host 127.0.0.1 --port 8080
```

Stop it with Ctrl+C. In the Windows command prompt, end the lines with `^` instead of `\`, use `%MODEL%` and write the
JSON as `"{\"reasoning_effort\":\"none\"}"`.

- Files: unsloth/Inkling-2-Mini-GGUF now carries newer files for mainline llama.cpp under the first names (checked
  2026-11-23); they were not tested with this branch, which is built on the release b12568-mix-8eebad4. The model
  measured here is in that repository as `Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`
  (17 629 759 456 bytes; rename it to `.gguf`). The DFlash2 drafter is `maternion/Inkling-2-Mini-DFlash2-GGUF`'s
  `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` (537 695 136 bytes); the older DSpark drafter
  `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (402 278 560 bytes) still works with `--spec-type draft-dspark`.
- `-ub 1536` is what this machine was measured with. It is the one knob that moves prompt reading: a 25,675-token prompt
  reads at 2,525 tok/s against 2,350 at `-ub 2048`, and llama-bench reads pp8192 3,802 against 2,974. Writing is the same
  or better (122.6 against 112.0 tok/s at the 262144 tier, 105.0 against 108.4 at 65536). `-ub 1024` reads faster still
  (pp8192 3,833, the 25k prompt at 2,710) and writes 14 % slower: use it for one-shot long documents. 2048 and 4096 are
  slower on both sides. The drafter ubatch follows the context: 512 at 65536, **256 from 131072 up** (see "Context,
  ubatch and VRAM" for why).
- `--backend-sampling` samples on the GPU: about 4 % faster writing with the drafter (four alternating A/B pairs on RX
  7900 XTX). The server turns it off by itself for requests with a grammar (tool calls), which then sample on the CPU.
- `--spec-draft-n-max 5` is what was measured here. Upstream found 3 best at short context with the DSpark drafter; with
  DFlash2 on this machine 5 wins.
- Sampling as recommended for the model (temperature 1.0, top-p 1.0, top-k 0, min-p 0). `reasoning_effort` takes none,
  minimal, low, medium, high or xhigh, or a number from 0 to 0.99. **`none` does not switch thinking off entirely** --
  budget at least 1000 `max_tokens` for a short answer or the reasoning will consume the whole allowance and `content`
  comes back empty.
- For a context of 131072 tokens see "Context 131072" (three options change), for 196608 and 262144 "Contexts 196608
  and 262144", for several conversations at once "Several slots", for image input "Images", and for a server that is
  loaded by the first request and stopped when idle "Load on first request".


## Context, ubatch and VRAM

Measured on this machine's RX 7900 XTX (24 GB) with the files listed in the Chinese section
(`Inkling-2-Mini-UD-Q4_K_XL-old.gguf`, 16.42 GB) and the DFlash2 drafter:

- weights: 16.42 GB file (NVFP4 10.68 GiB + Q8_0 5.59 GiB + F32 0.14 GiB); the DFlash2 drafter 0.51 GB.
- KV cache: the 8 global layer applications keep a full F16 cache of 32.8 KB per token, 2 GiB per 65536 tokens (q8_0:
  17.4 KB per token, 1.06 GiB per 65536 tokens); the sliding-window cache stays small (1024-token window plus one
  ubatch) and F16.
- the whole server process, measured peaks (dedicated, no spill):

| context | KV | `--spec-draft-n-ubatch` | VRAM | deepest prompt tested | decode there | needle |
|---|---|---:|---:|---:|---:|---|
| 65536 | F16 | 512 | **19.1 GB** | 51355 | 97.1 | hit |
| 131072 | q8_0 + q8_0 | 256 | **21.2 GB** | 102615 | 87.3 | hit |
| 262144 | q8_0 + q4_0 | 256 | **22.3 GB** | 170947 | 68.1 | hit |

Memory becomes resident when it is first used: judge by the peak over a real workload, not by the figure at load.

`--spec-draft-n-ubatch` must be 256 from 131072 up. At 512 the drafter's own cache pushes the buffers past the card and
Windows moves them to shared memory **with no error**: prompt reading fell from ~2900 to **76.9 tok/s**, a 33x
slowdown that looks like a broken build. Watch `\GPU Process Memory(pid_*)\Shared Usage` when the speed drops. Leave
room for the display and other programs. GPUs with 16 or 20 GB cannot keep these settings on the GPU; partial offload
(`-ngl` below 99) was not measured.

## Context 131072

With the K/V cache of the 8 global layer applications in q8_0 and a drafter ubatch of 256, 131072 tokens fit on a 24 GB
card with the drafter and the vision encoder. The command line of "Run" with `-c 131072`, `-ctk q8_0 -ctv q8_0` and
`--spec-draft-n-ubatch 256`:

```sh
llama-server -m "$MODEL" -ngl 99 -fa 1 -c 131072 -np 1 -b 8192 -ub 1536 --jinja --no-reasoning-preserve \
  -ctk q8_0 -ctv q8_0 -md "$DRAFT" -ngld 99 --spec-type draft-dflash2 \
  --spec-draft-n-max 5 --spec-draft-n-ubatch 256 --mmproj "$MMPROJ" \
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":"none"}' --host 127.0.0.1 --port 8080
```

- Memory: the global cache takes 2.1 GiB at 131072 instead of 4 GiB in F16; the sliding-window cache and the drafter's
  cache stay F16. The far kernel reads the q8_0 cache through an F16 copy of 4 of the 8 K/V heads at a time (256 MiB at
  131072, `INKLING2_FAR_Q8_HEADS`). A drafter ubatch of 256 halves the drafter's compute buffer (about 0.15 GB less).
- Measured on this machine, prose summary prompt, DFlash2: prefill 2393 tok/s at a 25675-token prompt, 2075 at 85471
  (a 1739-token prompt reads slower, 1252, because the first request of a fresh process also warms the kernels);
  decode 128.3 / 105.5 / 105.8 tok/s at those depths. Same prompt and depths with DSpark: 105.0 / 99.9 /
  99.3. DFlash2 wins all three (+22 %, +5.6 %, +6.5 %), but the last two sit inside the 15-22 % spread of those cells --
  read them as "DSpark is not better", not as a measured gain. Peak VRAM 21.2 GB dedicated with the vision encoder
  loaded, no spill.
- Quality: not re-measured here. Upstream reports perplexity 6.2667 for the q8_0 cache against 6.2608 for F16
  (+0.09 %) and a KL divergence of 0.0022, below the 0.0029 the same F16 cache gives through the dense attention path.
- Margin: measured with about 3 GB of the card held by other programs (display included). With more held elsewhere,
  watch the shared GPU memory of the process: if it moves by about 0.5 GB and writing collapses, set
  `INKLING2_FAR_Q8_HEADS=2` (128 MiB less, a 125k-token prompt reads about 15 % slower) or use `-ub 512`.

## Contexts 196608 and 262144

Two options, off by default, shrink the caches further: a 4-bit V for the 8 global layer applications (`-ctv q4_0` with
`-ctk q8_0`) and a window for the drafter's full-attention cache (`INKLING2_DRAFT_KV_WINDOW=32768`: the drafter keeps
the last 32768 positions instead of the whole context; the target checks every drafted token, so only the acceptance of
the drafts can change). At 262144 the far op also reads 2 K/V heads per group (`INKLING2_FAR_Q8_HEADS=2`):

```sh
INKLING2_DRAFT_KV_WINDOW=32768 INKLING2_FAR_Q8_HEADS=2 \
llama-server -m "$MODEL" -ngl 99 -fa 1 -c 262144 -np 1 -b 8192 -ub 1536 --jinja --no-reasoning-preserve \
  -ctk q8_0 -ctv q4_0 -md "$DRAFT" -ngld 99 --spec-type draft-dflash2 \
  --spec-draft-n-max 5 --spec-draft-n-ubatch 256 --mmproj "$MMPROJ" \
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":"none"}' --host 127.0.0.1 --port 8080
```

For 196608: `-c 196608` and only `INKLING2_DRAFT_KV_WINDOW=32768` (4 heads per group, the default). In the Windows command
prompt set the two variables first (`set INKLING2_DRAFT_KV_WINDOW=32768`).

- Measured on this machine, prose summary prompt, DFlash2: prefill 2388 tok/s at a 25675-token prompt, 1846 at 145267
  (that cell was re-measured on 2026-11-30 with the adaptive far-attention tile width and read 1704 before it, see
  NOTES-local.md; this card drifts by up to 25 % between runs at that depth, so read single pairs with care),
  1234 at 1739 -- the
  first request of a fresh process warms the kernels;
  decode 106.8 / 112.2 / **81.2** tok/s at
  those depths. Same prompt and depths with DSpark: 97.9 /
  103.0 / 67.3. DFlash2 wins all three here (+9 %, +9 %, **+21 %**). The 1739-token cell has a 22 % spread, so the +9 %
  there is weak; the deep cell is the solid one. Peak VRAM 22.3 GB dedicated with the vision encoder loaded, no spill. A
  170947-token prompt still answered a needle placed mid-text correctly.
- Near the memory limit of the card: with 4 K/V heads per group, 262144 sits about 0.26 GB higher and every drafter step
  takes about 6 ms more, while the shared memory of the process does not move (no visible spill). 2 heads per group
  remove that for a slower reading (-7 % at 52.8k, -15 % at 125k, -22 % at 250k). With more of the card used by other
  programs, take 196608, or 262144 without the drafter.
- Quality: not re-measured here. Upstream reports that against an F16 cache the 4-bit V adds 0.0003 to 0.001 of mean KL
  divergence over a q8_0 V, about what changing the attention kernel on the same F16 cache gives. The drafter window
  costs acceptance when the prompt is a little longer than the window and almost nothing far past it: leave it off at
  65536 and 131072.

## Several slots

One slot is what this machine was measured with; the numbers on this page are single-slot. Multiple slots change the
memory arithmetic, not the per-token speed of a single conversation:

- `-np N` splits the context into N cells of `-c / N` each. At 131072 with `-np 4` that is 4 x 32768 cells.
- The KV cache of the 8 global layer applications is per cell, so N slots cost N times the cache.
- Decode and verify steps of several conversations share one ubatch, so total throughput rises while each
  conversation slows. Upstream measured 171-179 tok/s in total for 4 conversations of about 10k tokens against about
  110 tok/s for one; that figure was taken with the DSpark drafter on `h6-lbf16`, so treat it as the shape of the curve
  rather than a number for this file.
- `--cache-ram` (the RAM prompt cache) plus `INKLING2_CACHE_TAIL=2048` lets conversations that take turns on one slot
  keep their prefix in system RAM instead of re-reading it.

Not measured on this machine: anything with `-np` above 1.

## Images

Inkling 2 Mini reads images through a vision projector. This machine uses
`mmproj-Inkling-2-Mini-Q8_0.gguf` from `ggml-org/Inkling-2-Mini-GGUF` (345 910 944 bytes, 0.33 GB). Add
`--mmproj <that file>` to a command line above. `start.bat` loads it by default; `set INK_NO_VISION=1` starts without it
and frees the 0.33 GB.

Measured on this machine, DFlash2 drafter, context 65536 and 131072:

- The encoder sits on the GPU: at 131072 the server takes 21.2 GB dedicated with it loaded, no spill. The three
  synthetic test images (solid red, red/green/blue thirds, black circle on white) were read correctly, including the
  left-to-right order of the colours -- see the Chinese section for the exact answers.
- Not measured here: the cost per image size, the `--no-mmproj-offload` variant, and the compute-buffer growth a large
  image causes. Upstream measured, with its own projector file: about 1 s for a 640x400 image and 15 s for a 1920x1080
  screenshot with the encoder in system RAM, and a one-time buffer growth of roughly 1.2 GB when a large image arrives
  (the server then stays at the higher figure until restarted). Leave about 1.2 GB of the card free if you send large
  screenshots. `--image-max-tokens` was reported to produce empty answers on dense screenshots, so no cap is
  recommended.

## Load on first request

`scripts/inkling2-amd/wake-gateway.py` (Python 3.9 or later, standard library only) keeps one port open while no model
is loaded. The first POST request starts llama-server with the command line given after `--`, later requests are
forwarded, and after `--idle-minutes` without a request the server is stopped, which frees the card:

```sh
python scripts/inkling2-amd/wake-gateway.py --listen 127.0.0.1:8080 --backend-port 8081 --idle-minutes 15 \
  --model-id inkling-2-mini -- \
  llama-server -m "$MODEL" -ngl 99 -fa 1 -c 131072 -np 1 -b 2048 -ub 1024 --jinja -ctk q8_0 -ctv q8_0 \
  -md "$DRAFT" -ngld 99 --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 256 \
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":"high"}' --host 127.0.0.1 --port 8081
```

Clients use the port of the gateway (8080 here). Environment switches set for the gateway reach the server.

- Streamed requests get the 200 status and the SSE headers at once and an SSE comment every 10 s while the model loads
  or the request waits for the slot, so that clients and relays in between keep the connection; when the client leaves,
  the request is cancelled on the server. Requests that are not streamed wait without a keep-alive.
- `GET /v1/models` and `GET /health` are answered by the gateway while no model is loaded (they do not load it);
  `GET /__wake_status` gives the state as JSON. The output of the server goes to `--server-log`.
- Only a server that the gateway started is stopped; one that already answers on the backend port is used and left
  running. The server ends with the gateway (on Windows also when the gateway is killed). To keep the gateway after the
  terminal session that started it ends, start it from a service or a logon task.
- Tested on Windows with RX 7900 XTX (2026-11-23), the command line above plus the projector options of "Images" and
  `--cache-ram 16384`: the first streamed request answered after 16 s (model load 13 s, files in the file cache of the
  system), a request without stream and an image request went through, the server was stopped after one idle minute
  (`--idle-minutes 1`; the check runs every 30 s) and the next request loaded it again in 15 s. Not tested on Linux.

## Environment switches

Everything below is off or at its fast default when unset. The switches of the first table restore the previous
behaviour of one change, for A/B tests and bisection.

| switch | default | when set |
|---|---|---|
| `GGML_CUDA_INK2_ANY_AMD=1` | off | the GPU paths of this branch on every AMD GPU, not only RDNA3.0 (untested) |
| `GGML_CUDA_INK2_FORCE_STOCK=1` | off | the stock paths on RDNA3.0 too (what other GPUs get) |
| `INKLING2_FAR=0` | on | no far mode: back to the banded or dense path of the ports |
| `INKLING2_SWA_ROT=0` | on | a wrapped sliding-window cache falls back to the dense bias |
| `INKLING2_BANDED=0` | on | the chunked dense path even where the banded op is supported |
| `INKLING2_KQ_BIAS_LOG2=n` | 23 / 29 | budget of the dense bias per attention call, 2^n elements (16..32); 23 where the far op runs, 29 elsewhere |
| `INKLING2_FAR_MIN=n` | 64 | far mode for ubatches from n tokens; lower values break the graph reuse of the verify batches and are slower |
| `INKLING2_MASK_DEV=0` | on | KQ masks filled on the host |
| `INKLING2_FAR_MASK_COPY=1` | off | one copy of the mask per far call |
| `INKLING2_FAR_CAUSAL=0` | on | the global cache in far mode gets its causal mask as a tensor again (built on the device and scanned) instead of the kernel applying it from the positions |
| `INKLING2_MASK_CLAMP_COPY=1` | off | the device-built mask is clamped into a copy (one more [n_kv, n_ubatch] tensor in the compute buffer) |
| `INKLING2_RELPOS_FAST=0` | on | the relative positions of a ubatch filled per cell and token through a temporary vector, then copied, instead of written in place into the host input from one pass over the cell positions (same values; about 0.6 ms more host time per 4-token verify batch at 125k cells) |
| `INKLING2_MASK_FAST=0` | on | the first KQ mask row of a sequence reads the sequence set of every cell even when every used cell carries that sequence (same values; about 0.1 ms more per 4-token verify batch at 125k cells); every model whose KQ mask is filled on the host |
| `INKLING2_MASK_WIN_IDX=0` | on | the KQ mask fill of a standard sliding window of more than 4096 cells (the drafter window below) records every cell of the window for the other rows of a sequence, instead of only the cells near the batch positions and near the window edge (same values; with the drafter window about 1 ms more per drafting step at 52.8k); every model with such a window |
| `INKLING2_FAR_Q8=0` | on | a q8_0 cache falls back to the dense bias instead of the far op |
| `INKLING2_FAR_Q8_HEADS=n` | 4 | K/V heads per far op with a q8_0 cache; each op reads its heads through an F16 copy (4 of 8: two ops, a 256 MiB copy at 131072; 2: 128 MiB less, about 15 % slower on a 125k-token prompt; 8: one op with a 512 MiB copy at 131072, which in an earlier revision left the process at the edge of the card's memory and made writing collapse) |
| `INKLING2_SWA_KV_F16=0` | on | with a quantized KV cache the sliding-window cache is quantized too (by default it stays F16, read in place by the far op); every model with a sliding-window cache |
| `INKLING2_SWA_HEAD_FIX=0` | on | a sliding-window cache puts the next token in the lowest freed cell after a tail removal, and can restart at cell 0 after a restore (the holes this leaves in the ring send follow-up prompts to the dense fallback); every model with a sliding-window cache |
| `GGML_ALLOC_HEADROOM_MIB=n` | 64 / quarter | extra MiB for a device compute buffer when it is (re)allocated; default 64 for buffers of 160 MiB or more, a quarter of the size below (at least 4); `=0`: none, as upstream. A device compute buffer that still grows after its first allocation is reported with a warning |
| `INKLING2_REL_SUB=1` | off | the sinks subtracted from the bias table by a separate op |
| `INKLING2_REL_FLAT=0` | on | the bias table of the far op multiplied in the form broadcast over the tokens (on ROCm one small GEMM per token, about 3x slower) |
| `INKLING2_BATCH_OPT_OFF=1` | off | previous graph layout (mix rows copied one by one, one zero-sink tensor per call, convolutions not reordered) |
| `INKLING2_RESTORE_ORDER=0` | on | the cells of a sliding-window sequence restored from a checkpoint keep their saved order (the ring then no longer reads as one rotation) |
| `INKLING2_RESTORE_MOD=0` | on | a sliding-window sequence restored from the RAM prompt cache, a slot file or a checkpoint goes back from the first free cell instead of position p to cell p mod size, where the kept sequence holds it: the same values in other cells, so every later token rounds differently from the kept sequence and at temperature 1 the text can differ; Inkling 2 and its DSpark drafter |
| `GGML_CUDA_INK2_NO_FUSE=1` | off | no fused kernel of this branch |
| `GGML_CUDA_INK2_FUSE_MASK=bits` | all | fused kinds: 1 L2 clip, 2 depth mix, 4 loop gate, 8 short-conv tail, 16 SITU activation, 32 MoE weight normalisation, 64 short-conv input and state store, 128 relative-bias chain, 256 short-conv rollback store, 512 dynamic conv, 1024 full short conv, 2048 gate tail, 4096 first maximum of a row (the drafter's token pick), 8192 SITU activation written by the FP16 expert kernel of prompt batches, 16384 the down projection of the same experts in that call (needs 8192) |
| `GGML_CUDA_INK2_CLIP_SCALED=0` | on | the multiplication by the clip weight stays a separate kernel |
| `GGML_CUDA_INK2_GATE_MT=0` | on | the first version of the loop-gate kernels |
| `GGML_CUDA_INK2_GATE_N=0` | on | the q, k and v loop gates of a looped visit in three launches of each gate kernel instead of one (same results bit for bit) |
| `GGML_CUDA_INK2_GATE_PP=0` | on | the loop controllers of prompt batches (more than 16 tokens) as generic BF16 products plus the fused tail instead of three WMMA kernels (the fused kernels keep two products in F32: rounding level) |
| `GGML_CUDA_INK2_POST=0` | on | the row ops after the projections of a layer application (q, r and k clips, v RMS norm, the products by the log-scaled positions, the K/V stores) one launch each instead of one launch in all (batches of up to 16 tokens; same results bit for bit) |
| `GGML_CUDA_INK2_SCONV_PAIR=0` | on | the K and V short convolutions of a layer in two launches instead of one (same results bit for bit) |
| `GGML_CUDA_INK2_ROUTER=0` | on | the MoE router's top-k and its weight normalisation in two launches instead of one (same results bit for bit) |
| `GGML_CUDA_INK2_TOPK_RANK=0` | on | the router's top-k by rounds of warp argmax (upstream's kernel) instead of one rank per expert (128 experts, sigmoid scores and a selection bias; same ids and weights) |
| `GGML_CUDA_INK2_MULTISEQ=0` | on | the fused short-convolution and relative-bias kernels only for steps of one sequence: steps of several slots run the generic ops (about 3090 instead of 1680 launches per step with 4 slots) |
| `GGML_CUDA_INK2_MIX_REG=0` | on | the depth mix with its element loop (one memory latency per element, each state read twice) instead of the elements of a thread held in registers (n_embd 2304; same results bit for bit) |
| `GGML_CUDA_INK2_SCONV_REG=0` | on | the short convolution with its tap loop instead of unrolled taps (3 past rows; same results bit for bit) |
| `GGML_CUDA_INK2_Q8_GROUP=0` | on | no grouping of the Q8_0 products that share their activations |
| `GGML_CUDA_INK2_Q8_GROUP_MULTI=0` | on | Q8_0 product groups only over the same activations, not also over other activations of the same shape computed before the group (same results bit for bit) |
| `GGML_CUDA_INK2_MMV_F32=0` | on | the stock Q8_0 mat-vec (activations quantized to q8_1 first) |
| `GGML_CUDA_INK2_Q8_NR`, `GGML_CUDA_INK2_Q8_WPB` | tuned | rows per warp and warps per block of that kernel, comma lists per column count (tuning) |
| `GGML_CUDA_INK2_MOE_RPB=n` | 4 | rows per block of the NVFP4 MoE mat-vec: 1, 2, 4 or 8 (upstream: 2) |
| `GGML_CUDA_INK2_MOE_SLOTFAST=0` | on | row-fast grid order of the NVFP4 MoE mat-vec (one pass over the weight rows per expert slot) instead of slot-fast |
| `GGML_CUDA_INK2_RELBIAS_KT=0` | on | the element-wise relative-bias kernel of decode / verify batches (one thread per value) instead of one thread per key and token |
| `GGML_CUDA_INK2_MOE_F16=n` | 32 | NVFP4 expert products (`MUL_MAT_ID`) of n tokens or more on FP16 WMMA, fewer tokens on MMQ; `=0`: always MMQ (int8 products on q8_1 activations) |
| `GGML_CUDA_INK2_MOE_F16_Q=n` | 256 | Q8_0 and Q5_K expert products (the last 4 layers of the UD files) of n tokens or more on the same FP16 kernel; `=0`: always MMQ |
| `GGML_CUDA_INK2_KSTATS=1` | off | one line per expert-kernel instance with its registers, static shared memory and spill bytes (RDNA3; printed once on the first expert product). The 96-token shape needs 32,256 B of shared memory against 64 KB per CU, so two blocks fit and three do not; a shape below 21,845 B is what a smaller tile would have to reach. The blocks per CU that the same line prints comes from the occupancy API and is wrong on this ROCm (it reports 786,432 B of LDS per CU) |
| `GGML_CUDA_INK2_MOE_LDS1=0` | on | two shared-memory buffers in the NVFP4 FP16 expert kernel instead of one (one buffer: twice the blocks per compute unit) |
| `INK_SPEC=ngram` (start.bat) | DFlash2 | no drafter: `--spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 8`. Its default `n_min` of 48 drafts almost nothing and measures -0.4 %, while 0 measures **+7.9 %** over three short prompts (code 82.2 -> 85.4, prose 67.4 -> 71.5, Chinese 63.8 -> 73.4, acceptance 36.3 -> 42.9 %). Mean draft 2.57 against 4.85 for DFlash2, so keep DFlash2 for long predictable text. `--spec-draft-sampling probabilistic` is **not** an option: acceptance 36.3 -> 51.3 % but decode -48.5 %, because `speculative.cpp:1605` forces `all_outputs` |
| `GGML_CUDA_INK2_MOE_TN96=0` | on | tiles of 64 tokens instead of 96 in the NVFP4 FP16 expert kernel with one shared-memory buffer (96 tokens: 31.5 KB, still two blocks per compute unit, one tile instead of two for an expert with 65 to 96 tokens; same results bit for bit) |
| `INK_TEMP` (start.bat) | 0.6 | the sampling temperature. 0.6 measures +20.5 % decode on short prompts against the 1.0 the model card recommends, and the reasoning length does not shrink (916 against 1,044 characters on a prose task) so it is not an argmax shortcut. Across tiers the gain fades with depth: 65536 +12 to +15 %, 131072 +2 to +10 %, and at 262144 the 12 to 17 % spread of three repeats is wider than the difference. `INK_TEMP=1.0` restores the card value |
| `GGML_CUDA_INK2_MOE_Q_TN96=0` | on | the Q8_0 and Q5_K expert products of the FP16 expert kernel (the last 4 layers of the UD files) in tiles of 64 tokens with two shared-memory buffers instead of 96 tokens with one (same perplexity and answers) |
| `INK_NMAX` (start.bat) | 3 | `--spec-draft-n-max`, the draft width. Swept 1-6: acceptance falls monotonically (57.4 % at 1 to 30.9 % at 6) while throughput peaks at 3, **+9.2 %** over the 5 that stood before, because a longer draft mostly adds verify work. A code prompt prefers 5 (90.1 against 85.4 tok/s); prose and Chinese prefer 3 by a wide margin (102.5 against 79.4, 92.1 against 87.0) |
| `GGML_CUDA_INK2_MOE_SMALLN=0` | on | a tile of up to half the tile width (32 or 48 tokens) of the FP16 expert kernel runs on 4 of its 8 warps, as before, instead of all 8 |
| `GGML_CUDA_INK2_MOE_FFN=0` | on | the expert gate_up projection with its SITU activation and the down projection of prompt batches as two calls (the activation written in F32, then converted to FP16 by the down call, and a second expert sort) instead of one call that keeps the activation in FP16 (same results bit for bit; about 1 % faster prompt reading); same as `GGML_CUDA_INK2_FUSE_MASK` without 16384 |
| `GGML_CUDA_INK2_FA_TILE1=0` | on | a single query row with a per-head mask goes back to the vector kernel |
| `GGML_CUDA_INK2_FA_QVEC=0` | on | a quantized cache with up to 8 query rows gets the stock kernel choice again (the tile kernel copies the whole K/V view to F16 at every call) instead of the vector kernel |
| `GGML_CUDA_INK2_FA_Q8GQA=0` | on | verify batches (2 to 8 rows) over a q8_0 cache on the stock vector kernel (one block per query head) instead of the kernel shared by the 3 query heads of a K/V head |
| `GGML_CUDA_INK2_FA_Q8GQA_MS=0` | on | with several K/V streams (several slots) the q8_0 decode and verify rows go to the vector kernel instead of the 3-head q8_0 kernel |
| `GGML_CUDA_INK2_FA_Q8GQA_V4=0` | on | verify batches over a q8_0 K with a q4_0 V go to the vector kernel instead of the 3-head kernel |
| `GGML_CUDA_INK2_FA_LIVE=0` | on | no skip of the fully masked K/V blocks (`=2`: host check of the block bits, debug, needs `GGML_CUDA_DISABLE_GRAPHS=1`) |
| `GGML_CUDA_INK2_FA_GQA3=n` | 32, wide only at depth | queries per tile of the 3-head flash-attention tiles: 32 for prompt batches of 1024 tokens or more against a prefix of 16384 keys or more, 16 otherwise (the 2,560-cell sliding-window ring), which is worth 4.6 % of prompt reading at 65536 tokens and 7.7 % at 145000; `=16` forces the narrow tile everywhere, `=0` back to 4 heads per tile with a padding column |
| `GGML_CUDA_DISABLE_BANDED_MMA=1` | off | (from #386, NVIDIA) no tensor-core banded kernel |
| `GGML_CUDA_INK2_FA_DEQ=1` | off | the far op reads the q8_0 K and the q4_0 V of the cache in place instead of through an F16 copy of the whole cache (RDNA3, head size 128, GQA ratio 3, 32k keys or more): that op is 8.9 % faster but prompt reading drops 6 to 15 % at 145,000 and 24 % at 32,768, because the extra load instructions cost the rest of the graph more than the saved bytes, see NOTES-local.md. Kept for other power envelopes |
| `INKLING2_DSPARK_HEADC=0` | on | no precomputed drafter head: one product with the output matrix per drafted position |
| `INKLING2_DSPARK_DEV=0` | on | drafter features through host copies |
| `INKLING2_DSPARK_DEVSEL=0` | on | the drafting graph builds the logits of the drafted positions again and the host samples them (same drafts, slower) |
| `GGML_SCHED_ASYNC_INPUTS=n` | 1 | `=0`: one synchronous copy per input, as in the release; `=3`: one asynchronous copy per staged input instead of the batched upload kernel; `=2`: the staged uploads on any GPU backend with asynchronous copies, not only ROCm (untested) |
| `GGML_SCHED_CPU_SPLIT_WAIT=1` | off | the scheduler waits for the GPU again before a CPU split that follows a GPU split |
| `INKLING2_INJECT_DEVWAIT=0` | on | the drafter waits for the target batch on the host |
| `INKLING2_DSPARK_ALL=1` | off | every position of a draft block is an output |
| `INKLING2_DSPARK_ALL_ROWS=1` | off | logits for every row of large drafter ubatches |
| `INKLING2_DRAFT_RESERVE_ALL=1` | off | drafter compute buffer reserved for n_batch outputs |
| `INKLING2_SAMPLED_SYNC=0` | on | one synchronization per sampling getter (tokens, probabilities, logits, candidates) instead of one per decode outputs; every model |
| `INKLING2_MULTI_RESERVE=0` | on | with several slots (separate K/V streams), the equal split of the release (prompts of several slots in one dense ubatch) and a compute buffer reserved for that dense path (0.7-0.8 GiB more with 2 or 4 slots) |
| `INKLING2_INJECT_BATCH=0` | on | one drafter injection per slot when every slot of a step brings one row, instead of one decode for all of them |
| `INKLING2_SPEC_MULTI_NMAX=k[,n]` | 0,3 | each slot drafts at most k tokens while at least n slots (at least 2) generate; `=-1`: no cap, as in the release. Default: no drafts while 3 or more slots generate (4 slots with the drafter: 152 tok/s in all instead of 121); llama-server, every model with a drafter |

Build-time flags (`-DCMAKE_CXX_FLAGS=-D...`, not needed normally): `GGML_CUDA_INK2_UE4M3_LDEXP` (previous ldexpf
decode of the NVFP4 scales), `INK2_Q8_NWARPS` and `INK2_Q8_RPB` (shape of the stock Q8_0 mat-vec for one column, default
2 warps and 1 row), `INK2_MMVF8_BYTES` and `INK2_MMVF8_WARPS` (shape of the F32-activation Q8_0 kernel, default 16 bytes
per lane and 1 warp), `GGML_CUDA_INK2_FA_NO_SCHED` (no scheduling barriers in the 3-head flash-attention tiles; the
barriers keep the fragment loads next to their WMMA and reduce register spills), `GGML_CUDA_INK2_FA_RDNA_48` and
`GGML_CUDA_INK2_FA_RDNA_96` (configs of the 3-head tiles of 16 and 32 queries, default `96,2,64,64,64,64,1,true` and
`192,1,64,64,64,64,1,true`: threads, occupancy, nbatch_fa, nbatch_K2, nbatch_V2, nbatch_combine, nstages_target,
Q_in_reg), `GGML_CUDA_INK2_FA_RDNA_32` and `GGML_CUDA_INK2_FA_RDNA_64` (same format, override the RDNA configs of the
32- and 64-column tiles of head size 128; unset by default: tuning only), `GGML_CUDA_INK2_COST_TOOLS` (compiles in the
timing-only switches of the last table, which give wrong results, the timing-only build flag `GGML_CUDA_INK2_FA_NO_NEAR`
(no near-band relative bias in the far tiles, wrong results), and the head-mask WMMA experiment
`GGML_HIP_FATTN_WMMA_HEADMASK=n`, which can hang the GPU).

Benchmark aids: `INKLING2_N_RS_SEQ=n` (read by llama-bench only) sets the recurrent rollback depth; with `=3`, llama-bench
builds the graph that llama-server uses for the target model with a drafter of n-max 3. `LLAMA_BENCH_GEN_BATCH=B` makes
llama-bench generate in steps of B tokens, all with logits, like verify batches.

Options, off by default (not used for the measurements of this section):

| switch | when set |
|---|---|
| `INKLING2_CACHE_TAIL=n` | llama-server with `--cache-ram`: a slot is also saved to the RAM prompt cache, and the next prompt looked up there, when that prompt would drop at least n tokens of the slot (otherwise only when it keeps less than half of them). Conversations that share a long system prompt and take turns on one slot keep more than half of each other's tokens, so without it each switch reads the other conversation's tail again: two conversations of a 20k-token shared prompt and about 3.4k tokens of their own, `=2048`: 15-17 tokens read per switch instead of 3361-3753 (0.28-0.33 s with the save and the restore, instead of 1.35-1.53 s). Off by default because a client that drops the reasoning of the previous turn loses more than n tokens at every turn and would then pay a save (about 0.2-0.5 s) per turn. Every model |
| `INKLING2_DRAFT_KV_WINDOW=n` | the full-attention layer of a dflash-architecture drafter (the DSpark drafter) keeps a ring of the last n positions plus one ubatch, with the standard sliding-window rule, instead of the whole context, when the context is longer (n = 32768 at 262144: 129 MiB instead of 1 GiB). The target verifies every drafted token, so only the acceptance changes: about 8 % slower writing on a 52.8k prompt, about 1 % on 125k; meant for contexts of 196608 and more (see "Contexts 196608 and 262144") |
| `INKLING2_LAST_ROWS=n` | n >= 16, 256 recommended: when nothing reads the final features of every token (no drafter) and the outputs are the last rows of a one-sequence prompt batch of more than n tokens, the last layer application computes only its last n rows after storing the K/V of every token; other kernel shapes for those rows, so results change at rounding level; never applies with the drafter |
| `GGML_CUDA_INK2_MOE_VDR2=1` | RDNA3.0: the NVFP4 expert mat-vec of 2 to 8 tokens (verify batches) with 2 ints per thread and step instead of 4; about 0.4 ms less per 4-token verify batch, but the partial sums are grouped differently (decode-path perplexity 6.1857 against 6.1776 with 4 ints) |

Measurement switches, off (correct results, kept for A/B tests; neither paid off on RX 7900 XTX): `GGML_CUDA_INK2_Q8_BLAS=n`
sends the dense Q8_0 products of n columns or more to dequantization + hipBLAS instead of MMQ (faster for some shapes,
slower for others, FP16 accumulation: perplexity +0.1 %); `GGML_CUDA_INK2_BLAS_F32OUT=1` asks F32 output and accumulation
for the F16 / BF16 hipBLAS products (5-6x slower).

<details>
<summary>Diagnostics only (print to stderr; some synchronize the GPU after every node)</summary>

| switch | what it does |
|---|---|
| `GGML_CUDA_INK2_VERIFY=1` | runs every fused pattern with the generic ops too and prints the largest normalized error per kind at exit (with `GGML_CUDA_DISABLE_GRAPHS=1`; used by check.ps1); a comparison with a NaN shows as `max nmse nan, NaN in n comparisons` |
| `GGML_CUDA_INK2_VERIFY_POISON=1` | with the self-check: test of the check itself, the host copy of the first fused output of each kind gets a NaN and every kind must then report `max nmse nan` |
| `GGML_CUDA_INK2_VERIFY_EVERY=n` | with the self-check: also print the running result every n comparisons, with the count of multi-sequence ones (a server that is stopped runs no exit handler) |
| `GGML_CUDA_INK2_CMP=mix,sconv,moe,ffn,post,sconv2,router,gaten` | with `GGML_CUDA_DISABLE_GRAPHS=1`: the kernels named (register depth mix, unrolled short convolution, 96-token expert tiles, expert gate_up and down projection in one call, row ops after the projections in one launch, K and V convolutions in one launch, top-k with the weight normalisation, three loop gates in one launch) also run their previous form into scratch memory and the two outputs are compared bit for bit on the host; a count every 500 calls and at each call with differences (expected: 0 differing values) |
| `GGML_CUDA_INK2_MOE_HIST=1` | with `GGML_CUDA_DISABLE_GRAPHS=1`: tokens per expert of the FP16 expert calls and the tiles that widths of 32, 64, 96 and 128 tokens would run (one line every 44 calls) |
| `GGML_CUDA_INK2_TRACE=1` or `=2` | histogram of the launches of the last large graph, `=2` with a time per launch (synchronizes every node; used by check.ps1) |
| `GGML_CUDA_INK2_TRACE=3`, `GGML_CUDA_INK2_TRACE_SPIN_US=us` | with `GGML_CUDA_DISABLE_GRAPHS=1`: a one-thread kernel writes the GPU clock before every launch of the traced graphs, averaged per graph size and printed at exit; a spin kernel of `TRACE_SPIN_US` microseconds (default 40000) holds the GPU while the host queues the graph. Meaningful for decode graphs; in prompt graphs host time dominates the deltas |
| `GGML_CUDA_INK2_SEQ=start,count` | with the trace: the launches of a node range of the second large graph |
| `GGML_CUDA_INK2_TRACE_NODES=min,max` | with the trace: the graphs it looks at, by node count (default 5000 and up, the target model's graphs; a window of a few hundred nodes selects the drafter's drafting graph) |
| `GGML_CUDA_INK2_TRACE_AT=n` | with the trace: also print the histogram (with `=3` the averages) of the n-th traced graph while running (a server that is killed runs no exit handler) |
| `GGML_INK2_VIDMEM=1` | Windows: the video memory of the process as the OS accounts it (dedicated and shared usage with their budgets, from DXGI) at every device allocation of 1 MiB or more and whenever the usage moved by 2 MiB |
| `GGML_CUDA_INK2_TIMELINE=1` | one line per device interaction (graph launch and end, stream and event waits, copies, batched uploads) and per host stage of a ubatch, microsecond clock; no added synchronization, but the buffered writes add about 0.3-2 ms per decoding step, and lines still in the buffer are lost when the process is killed |
| `GGML_CUDA_INK2_DEBUG=1` or `=2` | matcher logs; `=2` also counts fused launches |
| `GGML_CUDA_INK2_RAW=start,count`, `GGML_CUDA_INK2_DUMP=start,count` | with the debug logs: the nodes of a range, all of them or the real ops with the fused patterns |
| `GGML_CUDA_INK2_TIME=1` or `=2`, `GGML_CUDA_INK2_TIME_MIN=n` | host enqueue time and GPU tail of large graphs (needs `GGML_CUDA_DISABLE_GRAPHS=1`) |
| `GGML_CUDA_INK2_RELBIAS_LOG=1` | shapes of the fused relative-bias calls |
| `GGML_CUDA_POOL_LOG=1` | every new buffer of the CUDA memory pool |
| `GGML_CUDA_MEM_TRACE=1` | nodes after which the free device memory drops (synchronizes every node) |
| `GGML_SCHED_TIME=1` | split, wait and allocation time of the scheduler |
| `GGML_ALLOC_TOP=MiB`, `GGML_ALLOC_GROWTH=1` | large tensors of a reserved graph; growth of a compute buffer after its first allocation (without it, device compute buffers still get a one-line warning per growth) |
| `INKLING2_MASK_TIME=1` | host time of the KQ mask fills |
| `INKLING2_RING_LOG=1` | why a ubatch cannot read the sliding-window ring as a rotated ring (cell runs) |
| `INKLING2_HOST_TIME=1` | host stages of each ubatch and of the drafter injections |
| `INKLING2_STEP_LOG=1` | one line per decoding step (costs about 15 % by itself) |
| `INKLING2_INJECT_TIME=1` | time of the drafter injection (serializes the two contexts) |
| `INKLING2_DRAFT_LOG=1` | the drafted tokens of every step |
| `GGML_CUDA_INK2_SKIP_KIND=bits` | builds with `GGML_CUDA_INK2_COST_TOOLS` only; wrong output, timing only: the fused kernels of these kinds are not run |
| `GGML_CUDA_INK2_SKIP_OP="KEY;KEY"` | same build only; wrong output: single nodes with these trace keys are not run |
| `GGML_CUDA_INK2_SKIP_MMVQ=type` | same build only; wrong output: mat-vec products of that weight type are not run |
| `INKLING2_NOBIAS=1` | same build only; wrong output: the relative bias is dropped |
| `INKLING2_SKIP_INJECT=1` | same build only; worse drafts: the drafter does not read the prompt |

</details>

## Verify

Run this first on any GPU, and always under a time limit: a kernel variant that is not compiled for the device prints
"no device code" and then hangs at 0 % GPU (rebuild with the right `GPU_TARGETS`).

Windows: `scripts/inkling2-amd/check.ps1` does all of it with a time guard (paths are parameters; `-Bin` defaults to
`build-hip\bin` of this repository):

```powershell
.\scripts\inkling2-amd\check.ps1 -Model $env:INKLING_MODEL
.\scripts\inkling2-amd\check.ps1 -Model $env:INKLING_MODEL -Env @{INKLING2_N_RS_SEQ='3'}
```

Linux or by hand, the same steps (`MODEL` and `BIN` set by you):

```sh
export GGML_CUDA_DISABLE_GRAPHS=1
GGML_CUDA_INK2_VERIFY=1 timeout 300 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 256 -n 24 -r 1
GGML_CUDA_INK2_VERIFY=1 LLAMA_BENCH_GEN_BATCH=4 timeout 300 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 0 -n 16 -d 64 -r 1
GGML_CUDA_INK2_TRACE=1 timeout 300 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 0 -n 8 -r 1
unset GGML_CUDA_DISABLE_GRAPHS
for f in 1 ""; do GGML_CUDA_INK2_NO_FUSE=$f timeout 600 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 2048 -n 128 -b 2048 -ub 512 -r 2; done
```

1. Self-check: every fused pattern is computed with the generic ops and with the fused kernel on the real model data.
   Expected (measured on RX 7900 XTX): one `ink2 verify <kind>` line per kind at exit with a max nmse of 0 or below
   1e-11. `sconv_full` and `sconv_in` report their patterns as not comparable: their output overwrites one of their inputs
   by design. With
   the h6-lbf16 file the loop gate of the 4-token batches shows about 5e-5, because the generic reference rounds its
   activations to BF16, and `moe_ffn` (expert gate_up, activation and down projection in one call) about 2e-10, because
   its reference takes the activation of the generic SITU op, which rounds differently (`GGML_CUDA_INK2_CMP=ffn`
   compares it with the two separate calls bit for bit); `gate_pp` (loop controllers of prompt batches) about 5e-5 too,
   because the fused kernels keep two products in F32 that the generic path rounds to BF16. A larger error means a fused kernel is wrong on that GPU: run with `GGML_CUDA_INK2_NO_FUSE=1`
   and report it. No `ink2 verify` line at all means the GPU paths are off (not an RDNA3.0 GPU).
2. Trace: about 1215 launches per generated token.
3. Speed with and without the fusions of this branch (llama-bench, pp2048 and tg128, `-ub 512`).

test-backend-ops (build with `-DLLAMA_BUILD_TESTS=ON`, run it under a time limit too): `test-backend-ops -b ROCm0 -o
FLASH_ATTN_EXT_BANDED` checks the far mode against the CPU (padding, rotations, sliding windows; on gfx1100 two random
cases with 33 792 keys sit at the 1e-3 NMSE threshold), `-o MUL_MAT` and `-o MUL_MAT_ID` cover the Q8_0 and NVFP4
mat-vec kernels and the FP16 expert kernel for NVFP4, Q8_0 and Q5_K experts (`GGML_CUDA_INK2_MOE_F16=1` and
`GGML_CUDA_INK2_MOE_F16_Q=1` take it from one token on), `-o FLASH_ATTN_EXT` includes 1 to 8 query rows over a q8_0
cache with 24 query heads over 8 K/V heads (the vector kernel and the 3-head q8_0 kernel).

Perplexity A/B on the same text (`llama-perplexity -f <text> -c 2048 --chunks 4 -ngl 99 -fa 1 -b 2048 -ub 512`) against
the stock paths (`GGML_CUDA_INK2_FORCE_STOCK=1`): expect differences of 0.1 to 0.3 % without a direction (the kernels
round differently), not more.

## Measurements

All numbers on this page were measured on this machine: Radeon RX 7900 XTX 24 GB over OCuLink, Ryzen 7 8845H,
32 GB DDR5-7500, Windows 11 Home build 26200, HIP SDK 6.4, built with `scripts/inkling2-amd/build-hip.cmd`. The file is
`Inkling-2-Mini-UD-Q4_K_XL-old.gguf` (16.42 GB) with the DFlash2 drafter unless a line says otherwise. `llama-server`,
one slot, thinking off (`--chat-template-kwargs '{"reasoning_effort":"none"}'`), `cache_prompt: false`.

### Reading (prefill) by context and depth

| context tier | ~2k | ~30k | deep |
|---|---:|---:|---:|
| 65536 (F16 KV) | 2493 | 2582 | - |
| 131072 (q8_0 + q8_0) | 2435 | 2550 | 2081 (100k) |
| 262144 (q8_0 + q4_0) | 2351 | 2485 | 1670 (170k) |

Prefill does not depend on the drafter: at the same depth the two drafters differ by under 1 %.

### Writing (decode) by context and depth, DFlash2 against DSpark

Re-measured on 2026-11-29. The first version of this table ran each cell once at `temperature 0.1`; that sampling puts
the spread of three identical runs at up to 20 %, larger than the effect being measured. This pass uses greedy sampling
(`temperature 0`, `top_k 1`), a byte-identical prompt, and three runs per cell. Prose summary prompt, `max_tokens 400`,
`--spec-draft-n-max 5` for both drafters, no vision encoder, one slot; the first run with `cache_prompt: false`, the
repeats off the prompt cache (prefill only, the decode is unaffected). "spread" is (max - min) / mean over the three runs.

| context | prompt tokens | DSpark | DFlash2 | delta | spread D / F |
|---|---:|---:|---:|---:|---:|
| 65536 | 1739 | 109.8 | **150.1** | +36.7 % | 4.9 / 5.9 % |
| 65536 | 25675 | 100.2 | **114.3** | +14.1 % | 5.0 / 1.0 % |
| 131072 | 1739 | 105.0 | **128.3** | +22.2 % | 7.4 / 15.3 % |
| 131072 | 25675 | 99.9 | **105.5** | +5.6 % | 2.5 / 22.5 % |
| 131072 | 85471 | 99.3 | **105.8** | +6.5 % | 16.1 / 16.3 % |
| 262144 | 1739 | 97.9 | **106.8** | +9.1 % | 9.6 / 21.6 % |
| 262144 | 25675 | 103.0 | **112.2** | +8.9 % | 22.0 / 7.2 % |
| 262144 | 145267 | 67.3 | **81.2** | +20.7 % | 5.2 / 9.2 % |

DFlash2 wins all eight cells. Two corrections to the first version: the one cell DSpark won (131072 at ~30k, then
-3.4 %) does not reproduce, it is +5.6 % here; and the gain is largest at shallow depth (+36.7 %), not at depth. The deep
column is still wide at 262144 (+20.7 %), but the two deep cells at 131072 are +5.6 % and +6.5 % while their spread is
15-22 %: treat those two as "no evidence that DSpark is better", not as a measured gain. Everything above +14 % is well
outside the spread.

The absolute figures are higher than the first version because greedy sampling accepts more drafts and pays no sampling
cost. Compare down a column, not across tables.

### The best case, and why it is not the everyday number

A counting prompt (1200 tokens of `1, 2, 3, ...`) is almost perfectly predictable, so the drafter's acceptance climbs to
78-83 % and writing reaches **155-168 tok/s** at 32k context with an F16 cache. Real prose lands at 40-56 % acceptance
and 88-112 tok/s. Quote the counting number only with that caveat.

### Baseline without a drafter

`llama-bench`, no drafter, default ubatch: pp512 **3308.55** / pp2048 **3289.28** / tg128 **92.53** tok/s.
With `-ub 1536` the same binary reads pp8192 **3802**, and **3833** at `-ub 1024`; see the `-ub` section above.

### How these numbers were taken, and what it costs to trust them

Decode speed varies with the text a model happens to write. Single runs at `temperature 0.1` with a slightly
different prompt each time spread 19.8 % on one unchanged configuration (79.3 / 93.6 / 97.2), which is wider than
most of the effects worth chasing. The numbers above that carry a delta were taken with greedy decoding
(`temperature 0`, `top_k 1`), a byte-identical prompt and three repetitions, which brings the spread to 3.8 %.

An adaptive draft width was built on that weaker method, appeared to give +8.5 %, and was withdrawn once measured
properly: it is **12.4 % slower** (95.9 against 109.5 at 65536 with an F16 cache). DFlash2 drafts a whole block per
pass, so narrowing the window does not make the pass proportionally cheaper. `--spec-draft-n-max 5` stays fixed.
### Not re-measured here

Perplexity and KL divergence of the quantized KV caches. Upstream reports, for the q8_0 cache against F16, perplexity
6.2667 against 6.2608 (+0.09 %) and a KL divergence of 0.0022, below the 0.0029 the same F16 cache gives through the
dense attention path. The 4-bit V adds 0.0003 to 0.001 of mean KL over a q8_0 V. Those were taken with a different file
(`h6-lbf16`) on the same GPU model; treat them as indicative, not as a measurement of the file above.

### What did not help

Measured here, not guessed:

| change | result |
|---|---|
| KV q4_0 for both K and V at 65536 | 81.12 vs 84.50 tok/s -- reading less is slower |
| `INKLING2_FAR_MIN=1` (banded attention for single tokens) | 31.17 vs 92.70 tok/s -- breaks graph reuse |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 80.24 vs 88.28 tok/s -- graphs are worth 9 % |
| turning off any single fusion bit | -10 % to -24 % each; none is redundant |

Bandwidth and compute are not the limit: decode reads 1.70 GiB per token at 153 GB/s against a measured 909 GB/s peak
(a small HIP read benchmark on this card), and uses 0.95 TFLOPS of 123. The time is in the MoE gather -- 8 of 128
experts per layer, each read from a different place in VRAM. That is why reading *less* does not help.


## Limitations

- Built and measured on one GPU model (RX 7900 XTX, gfx1100) under Windows 11 with HIP SDK 6.4. Every other GPU runs the
  stock kernels of the release (the staged input uploads of the scheduler run on every ROCm device and were measured on
  gfx1100 only); the other RDNA3.0 chips (gfx1101-gfx1103) take the same paths as gfx1100 but were not measured;
  `GGML_CUDA_INK2_ANY_AMD=1` on other AMD GPUs, Linux, and CUDA, MUSA, Vulkan, Metal or SYCL builds of this branch were
  not tested.
- One file only: `Inkling-2-Mini-UD-Q4_K_XL-old.gguf` (NVFP4 + Q8_0). The upstream figures were taken with
  `h6-lbf16`-based files, so the absolute tok/s differ even on the same card. Nothing here was measured with the
  newer `inkling2_loop` layout, which this branch cannot load.
- Quality: not re-measured here. Upstream checked perplexity, the self-check and three smoke questions, and the q8_0
  cache by KL divergence against F16; paths that round differently move perplexity by 0.1 to 0.3 %. No task benchmark
  compares this branch with the release. What *was* checked here: three common-sense questions and three synthetic
  images, all correct.
- Contexts 65536, 131072 and 262144 were measured; 131072 with the q8_0 cache of the global layers, 262144 with q8_0 K
  and q4_0 V plus the drafter window. The deepest prompts read in full were 102 615 tokens at 131072 and 170 947 at
  262144, both with a needle placed mid-text that was answered correctly. 262144 with the drafter fits only with about
  3 GB of the card or less used elsewhere.
- Several slots (`-np` above 1) and the per-image costs were **not** measured on this machine; the sections above say
  so where it applies.
- The diagnostics listed above are still in the code (off by default, read once at start-up); the switches that give
  wrong results are compiled out unless `GGML_CUDA_INK2_COST_TOOLS` is defined.
- **`GGML_CUDA_INK2_FA_Q8GQA_V4=0` throws on the verify path; do not set it.** Measured 2026-11-29 on the 262144 tier
  with the DFlash2 drafter: the prompt is read in full (25,675 tokens at 2,709 tok/s) and the first verify step then
  fails with `got exception: invalid vector subscript` (HTTP 500) on every request. A single-row decode does not trip
  it, which is why a `llama-bench -n 128` run of the same switch reports 90.00 against 86.84 tok/s and looks harmless:
  `llama-bench` runs no drafter, so it never builds a verify batch. The switch is documented for exactly the path that
  breaks (2 to 8 rows over a q8_0 K with a q4_0 V). Its default is `1`, which is what every measurement here used;
  leave it alone until the fallback is fixed.

## Attribution and license

llama.cpp: MIT, the ggml-org/llama.cpp authors (see LICENSE and AUTHORS). The release tree: Unsloth, with the pull
requests listed in the import commit. #385 and #386: Daniel Han (Unsloth). Inkling 2 Mini: Thinking Machines, Apache-2.0.
GGUF files and the DSpark drafter: Unsloth. The changes of this branch are under the MIT license of the project.

Acknowledgement: several ideas come from the Strata project (MIT, https://github.com/Niko1221/Strata): kernels for
several sequences that index the sequence of each row, kernel grouping per layer application, fused loop controllers, no
drafts under load, a windowed drafter cache and a 4-bit V cache; they were reimplemented here, no code was copied.

The changes of this branch were written with AI assistance (Anthropic's Claude models, in Claude Code) and measured on
one Radeon RX 7900 XTX.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
