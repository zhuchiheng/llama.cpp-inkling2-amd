# Qwen4-35B-A3B + DFlash2 投机解码在 RX 7900 XTX 上的实测（400K 上下文）

本目录是本机（Windows + Vulkan）跑 Qwen4-35B-A3B 的一份可复现记录：把 Qwen4 专用的
DFlash2 drafter 接到 llama.cpp 上，同时保住 400K 上下文。

- 结论：**409600 上下文，decode 约 131 tok/s**；同配置不开投机的基线是 95。
- 上游基线：`ggml-org/llama.cpp` `7a7142b`（build 177）。
- 分支 `qwen4-dflash2` 只比上游多一个 commit（把 layer input 从 `hc_stream_mean` 换成
  `attn_mix.cur`），其余全部是默认行为。
- **草稿宽度只能用 4**，原因见「已知问题」，那里有完整的排除记录。

## 为什么会有这个补丁

Qwen4-35B-A3B 的 DFlash drafter（RadixArk/Qwen4-35B-A3B-Dflash2）是在**送进 attention 的
混合输入** `attn_mix.cur` 上训练的，而 llama.cpp 给 DFlash drafter 的层输入是超连接残差流的
**均值** `hc_stream_mean`（那是 48 层 Qwen3.8-Flash-Next 的 DFlash1 drafter 的口径）。口径不对，
接受率上不去。

upstream 的修法来自 [winjw7/llama.cpp eba0494f](https://github.com/winjw7/llama.cpp/commit/eba0494f349858e208317b8e845ff036d936f3f0)：
`LLM_TYPE_35B_A3B` 型号改为 tap `attn_mix.cur`，其它型号保持原样。同一 commit 还修了
`conversion/qwen4exp.py` 里 `set_vocab` 的 `super()` 写法（这只影响自己转换模型，用现成 GGUF 用不到）。

实测接受率：**31–39% → 55–66%**。tintero 在自己的文档里给的是 35.5% → 60.1%，一致。

## 本机环境

| 项 | 值 |
|---|---|
| 机器 | ThinkBook 14+ 2024 锐龙版（LENOVO 21LF），Ryzen 7 8845H，32 GB LPDDR5X-7500 |
| GPU | Radeon RX 7900 XTX 24 GB，走 OCuLink x4 eGPU |
| 系统 | Windows 11 |
| 后端 | Vulkan（`-dev Vulkan1`），不是 ROCm/HIP |
| 模型 | `Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf`（28.87 GiB，`-lzm auto` 把 10.7 GiB 的 n-gram/PLE 表留在磁盘） |
| 视觉 | `mmproj-Qwen4-35B-A3B-BF16.gguf` |

## 构建

用 `RelWithDebInfo`：性能与 Release 相同，但会生成 PDB，出问题能抓着栈看（这份记录的崩溃调查
就是靠它排除了一大半方向）。

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d <repo>
cmake -S . -B build-dflash2 -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo ^
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-dflash2 --target llama-server -j 8
```

单独开 `build-dflash2` 而不是复用已有构建目录：一边跑着服务时 `llama-server.exe` 被锁，链接会失败。
注意换 `CMAKE_BUILD_TYPE` 时必须清空构建目录，否则 ninja 会复用旧目标文件，等于没换。

## drafter

| 项 | 值 |
|---|---|
| 文件 | `dflash2-Qwen4-35B-A3B-Q8_0.gguf`（431,124,512 字节，411 MiB） |
| 来源 | <https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF>（转换自 <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>，395M 参数） |
| 元数据 | `general.architecture = dflash`，`block_size = 8`，`selector_top_k = 16` |

用 Q8_0，不用 BF16：tintero 的实测里 BF16 更慢，还更容易爆显存。

## 运行

```bat
qwen4-dflash2\start-qwen4-dflash2.bat          :: 默认 409600 上下文，端口 8091，草稿宽度 4
qwen4-dflash2\stop-qwen4-dflash2.bat 8091      :: 只杀监听该端口的进程，不碰其它 llama-server
```

等价的完整命令：

```bat
llama-server.exe -m <model>.gguf --mmproj <mmproj>.gguf --alias qwen4-35b-a3b ^
  -c 409600 -ngl 99 -ncmoe 0 -fa on -ctk q8_0 -ctv q4_0 ^
  -lm none -lzm auto --cache-ram 0 --ctx-checkpoints 1 -dev Vulkan1 ^
  --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q8_0.gguf ^
  --spec-draft-n-max 4 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 ^
  --host 127.0.0.1 --port 8091 -np 1 --jinja --metrics
```

`-lm none` 在这台机器上是最关键的一个参数（默认 mmap 会让大模型慢三倍）。`-lzm auto` 把 PLE 表
留在磁盘，否则装不下。

三个看起来无关、实际都是必需的参数：

| 参数 | 作用 |
|---|---|
| `--spec-draft-type-k q4_0 --spec-draft-type-v q4_0` | drafter 的 KV 默认是 f16。不量化时运行几十个请求后 dedicated 会从 23.9 GB 漂移到 23.19 GB、shared 涨到 2.01 GB（溢出），decode 掉到 15 tok/s。量化后稳定在 23.86 + 0.40 |
| `--cache-ram 0` | 不预留 8 GB 的 prompt 状态缓存，把内存让给 engram 表的页缓存 |
| `--ctx-checkpoints 1` | 上下文检查点每个 81.5 MiB，长会话下会累积 |

## 实测（greedy，单 slot，都跳过第一个冷请求）

| 配置 | 上下文 | 短上下文 decode | 140K 深度 decode | 108K prompt prefill | dedicated VRAM |
|---|---:|---:|---:|---:|---:|
| 无 drafter，q8_0 K + q4_0 V | 409600 | 91.4 / 94.6 / 97.3（中位 95） | 62.7 | 740 tok/s | ~23.4 GB |
| **drafter 宽度 4，q8_0 K + q4_0 V** | **409600** | 129.2 / 135.8 / 125.8 / 130.7 / 131.2（中位 131） | 85.5 | 739 tok/s | **23.78 GB** |
| drafter 宽度 4，q8_0 K + q8_0 V | 229376 | 125.1 / 127.6 / 144.1 / 137.0 | 未测 | 未测 | 23.24 GB |
| 无 drafter，q8_0 K + q8_0 V | 262144 | 96.8 / 97.5 / 99.7 | 未测 | 未测 | 22.67 GB |
| drafter 宽度 4，q8_0 K + q8_0 V | 262144 | 22.5（掉到系统内存） | — | — | 23.65 GB |

要点：

- **V 缓存必须 q4_0 才能上 400K**。drafter 本体加它 5 层 F32 layer-input 缓冲约 1.1 GB；再多
  150K token 的 q8_0 V 又要约 1.1 GB，两样一起就过 24 GB。q8_0 V 在 256K + drafter 时 dedicated
  只有 23.65 GB、shared 也只涨到 0.36 GB，但 decode 掉到 22 tok/s —— WDDM 在搬页面，计数器看不出来。
- **投机只帮 decode，不拖 prefill**：108K prompt 的 prefill 是 739 vs 740 tok/s。
- 深上下文的**绝对值波动很大**：同一个 93K 提示，投机 58.1 / 无投机 59.3；而更早的 140K 提示曾测到
  85.5。所以同类比较必须在同一时段内做 A/B，别拿几小时前的绝对数对照。
- 第一个请求永远是冷的（实测 31–46 tok/s），别拿它当结论。
- 在**某一份**碰巧稳定的二进制上量的宽度扫描（仅供对照，不要照抄这个配置）：
  宽度 5 中位 137、宽度 6 中位 132、宽度 7 中位 127；接受率分别是 50–60% / 45–51% / 41–47%。
  也就是说宽度 5 最多只快 5%，而它会崩——不值得。
- **上面 131 tok/s 是浅上下文（2K 左右）的数字**。深上下文见下面两节。

## 深上下文（93K）实测：两个陷阱，一个修复

同一条 93,423 token 的 prompt，`-c 409600 -ctk q8_0 -ctv q4_0`，greedy，跑 128 个 token。

**修复后（draft KV 量化 + 内存卫生参数）的真实数字：**

| 请求 | prefill | decode | 草稿接受率 |
|---|---:|---:|---:|
| #1（页缓存冷） | 1359 tok/s | 64.7 | 43% |
| #2 | 936 | 91.9 | 70% |
| #3 | 936 | **109.8** | 88% |

### 陷阱一：显存漂移

drafter 的 KV 默认 f16。连续请求后进程的显存从 **23.94 GB dedicated + 0.40 shared** 漂移到
**23.19 + 2.01 GB**——溢出到系统内存，decode 掉到 **15 tok/s**（此时接受率仍高达 88%，所以看接受率
是发现不了的）。加 `--spec-draft-type-k q4_0 --spec-draft-type-v q4_0` 后稳定在 23.86 + 0.40。

**排查方法**：`Get-Counter '\GPU Process Memory(*)\Shared Usage'` 看 shared 是否超过 ~0.5 GB。

### 陷阱二：页缓存决定一切（本机最大噪声源）

同一配置、同一 prompt，prefill 会在 **333–404**（冷）和 **936–2020**（热）之间跳，decode 跟着在
**45** 和 **110** 之间跳。根因是内存：权重 28.87 GB + engram 表 10.7 GB = 39.6 GB，而机器只有
27.8 GB 可用，engram 永远无法全量缓存，每次请求都要从磁盘补一部分。

所以我早期记录的「93K 投机 58.1 vs 无投机 59.3，投机收益消失」是**冷缓存期的测量，结论不成立**——
正确说法是：本机 93K 深度的 decode 在 45–110 之间摆动，取决于当时 engram 有多少落在页缓存里。

### 测量协议（必须遵守）

1. 启动后先跑**一次预热**（丢弃结果）
2. 再连续跑 **5 次取中位**
3. 比较两个配置时必须看 **prefill 数字是否同一量级**（它是最好的"缓存冷热"指示器）；prefill 差 3 倍
   说明根本不在同一状态，数字不可比

### 不要在生产配置里加 `--log-file` + `-lv 4`

调查期间为了看采样参数加过这两个参数，结果是**同一个 93K 请求从 58.1 掉到 10.2 tok/s（5.7 倍）**。
它们只适合短时间诊断，任何性能数字都必须在去掉这两个参数之后量。

### 关于温度

dsh 的 provider/model 配置里没有 temperature 字段，也就是它**不发温度**，llama.cpp 用服务端默认值
（`--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05`）。实测把服务端默认降到 `--temp 0.3` 并不会提高
接受率（93K 深度：0.3 时 32.9%，0.8 时 34.6%，greedy 45–48%），所以最终**没有采用温度覆盖**，
保持默认。

## engram/PLE 表无法搬出磁盘（两条硬证据）

engram（`per_layer_token_embd.weight`，约 10.7 GB）是这台机器性能摆动的根源，但两条搬迁路径都被堵死：

| 目标 | 结果 |
|---|---|
| 显存（`-ot per_layer_token_embd.weight=Vulkan1`） | **失败**：`failed to allocate Vulkan1 buffer of size 11520258048`。即使把其它权重全放 CPU（`-ncmoe 39 -c 131072`）也一样失败。`vulkaninfo` 显示驱动 `maxMemoryAllocationSize = 0x80000000`（**2 GB**），而 engram 要一次分配 11.52 GB |
| 系统内存（`-ot ...=CPU -lzm off`） | 需要 10.7 GB 常驻，系统只剩 **10.6 GB**，差一点 |

所以在这台机器上它只能留在磁盘（`-lzm auto`）。要真正稳定，只有三条路：换更小量化、把上下文降到
131072 腾页缓存、或换 64 GB 内存的机器。

## sparse（QSA 稀疏注意力）在 40K 上的实测

Qwen4 只有 10 层是 full-attention，每层每 token 真正 attend 约 2048 个位置。Vulkan 后端有这条路径，
门槛是量化 KV 时上下文 ≥ 32.8K。同一份 39,261 token prompt、各 3 次：

| 配置 | prefill | decode | 接受率 |
|---|---:|---:|---:|
| sparse 开（默认） | **1972–2023 tok/s** | **120.6 / 131.6 / 131.6** | 88% |
| `GGML_VK_FA_SPARSE_DISABLE=1` | 966–967 | 86.1 / 90.5 / 90.5 | 84–88% |

**decode +45%、prefill +109%**，所以这个开关**必须保持默认开启**。93K 上的对比被页缓存噪声淹没，
无法定论。

## 已引入的上游修复：PR #33710

`#31037` 之后 qwen4exp 的 `HC_POST_GATE` 融合失效（上游 issue #33711），Vulkan 每层多两次 dispatch。
本仓库带上了 PR #33710 的补丁（3 文件 +54/−8）。作者在 R9700 走 Thunderbolt eGPU 的环境测得浅上下文
+3.1%、**长深度 +12.5%~17.3%**（80.7 → 93.4 tok/s）。

**在本机没能验证**：本机噪声幅度（2 倍）远大于该收益（1.12 倍），冷/热缓存下两个构建都落在同一区间。
所以它是作为**正确性修复**引入的，不声称本地提速。

## 已知问题：草稿宽度 ≥5 会段错误（隐性内存问题）

现象：宽度 5 或 6，第一个请求就段错误；宽度 7 在第 3 个请求崩；宽度 4 从没崩过。

| 二进制 | 宽度 4 | 宽度 5 | 宽度 6 | 宽度 7 |
|---:|---|---|---|---|
| Release（`/O2`） | 稳定（6 请求） | 首请求崩 | 首请求崩 | 第 3 请求崩 |
| RelWithDebInfo + 崩溃处理器 | 稳定 | 稳定（11 请求） | 稳定（6 请求） | 稳定（6 请求） |
| RelWithDebInfo（干净重编） | 稳定（5 请求，400K） | 首请求崩 | 未测 | 未测 |

**同一份源码、同一套 CMake 选项，只因为多链了一个 dbghelp / 多了 `/Zi`，行为就不同** —— 这说明不是
确定性越界，而是布局相关的隐性内存破坏。所以即使某份二进制上宽度 5 能跑，也不要拿去当生产配置。

崩溃调查已经排除的方向（都是实测，不是推测）：

- **不是**草稿 token 越界：`[probe] drafted: 40 1910 25 353 1910`，全在 `n_vocab=248320` 内。
- **不是**图构建或内存分配：`[ubatch] n_tokens=6` → `graph ready` → `inputs set` 三行都打印了。
- **崩在 Vulkan 执行阶段**：`inputs set` 之后、`graph_compute returned` 之前就是最后一行；
  同一次请求里 drafter 自己的 6-token 批（nodes=692）正常返回 0。
- **不是**融合算子：`resolve()` 会把 `fused_dsv4_hc_pre` 重新置 true，所以第一次探针无效；
  改到 `build_hc_mix` 里强制走非融合分支后，照样崩。
- **不是**中间张量非连续：输出前先 `ggml_cont` 复制一份，照样崩。
- **不是**校验层能看见的越界：开 `GGML_VULKAN_VALIDATE=ON` + `VK_LAYER_KHRONOS_validation`，
  全程没有任何内存类 VUID，服务照崩。
- 最后一个被调度的节点：`hc_mixed-3 DSV4_HC_PRE` → `indexer_k_raw-3 MUL_MAT`（Vulkan 异步批执行，
  真实越界可能来自更早的算子）。

下一步要真正定位，需要能抓栈的调试器（本机只有 `llvm-symbolizer`/`llvm-pdbutil`，没有 `cdb`/`gdb`），
或者用 `GGML_VULKAN_CHECK_RESULTS=ON` 逐算子比对 CPU 参考值。

## 质量抽查

- 常见问题：法国首都（Paris）、2+2=4、绝对零度 -273.15°C、一行 Python lambda，全部正确。
- 108K 长文埋针（`7391-KX`），**10% 深度和 75% 深度都准确取回**，q4_0 V 没看出检索退化。
- 投机解码的输出和非投机贪心**不是逐字一致**（同一个 prompt 三个跑法是 766/781/801 字符的三段
  正确讲解）。未打补丁的投机同样和基线不一致，所以这是 verify 批量化让贪心平票翻转，不是补丁
  引起的降智。

## 视觉

`--mmproj` 已加载，`/props` 自报 `vision: true`。注意 llama.cpp 的 `stb_image` 不支持 WebP，
WebP 会被转交给 ffmpeg/ffprobe 子进程解码，所以 `ffmpeg`/`ffprobe` 必须在 PATH 里，否则那张图
直接让整个请求失败（`Failed to load image or audio file`）。PNG/JPEG 走 stb，不需要 ffmpeg。