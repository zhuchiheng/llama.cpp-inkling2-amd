# Qwen4-35B-A3B + DFlash2 投机解码在 RX 7900 XTX 上的实测（400K 上下文）

本目录是本机（Windows + Vulkan）跑 Qwen4-35B-A3B 的一份可复现记录：把 Qwen4 专用的
DFlash2 drafter 接到 llama.cpp 上，同时保住 400K 上下文。

- 结论：**409600 上下文，decode 130 tok/s，140K 深度处 85.5 tok/s**；同配置不开投机的基线是 95 / 62.7。
- 上游基线：`ggml-org/llama.cpp` `7a7142b`（build 177）。
- 分支 `qwen4-dflash2` 只比上游多一个 commit（把 layer input 从 `hc_stream_mean` 换成
  `attn_mix.cur`），其余全部是默认行为。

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

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d <repo>
cmake -S . -B build-dflash2 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-dflash2 --target llama-server llama-cli llama-bench -j 8
```

单独开 `build-dflash2` 而不是复用已有构建目录：一边跑着服务时 `llama-server.exe` 被锁，链接会失败。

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
  -lm none -lzm auto -dev Vulkan1 ^
  --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q8_0.gguf ^
  --spec-draft-n-max 4 --host 127.0.0.1 --port 8091 -np 1 --jinja --metrics
```

`-lm none` 在这台机器上是最关键的一个参数（默认 mmap 会让大模型慢三倍）。`-lzm auto` 把 PLE 表
留在磁盘，否则装不下。

## 实测（greedy，单 slot，每次请求前后都热过）

| 配置 | 上下文 | 短上下文 decode | 140K 深度 decode | 108K prompt prefill | dedicated VRAM |
|---|---:|---:|---:|---:|---:|
| 无 drafter，q8_0 K + q4_0 V | 409600 | 91.4 / 94.6 / 97.3（中位 95） | 62.7 | 740 tok/s | ~23.4 GB |
| **drafter 宽度 4，q8_0 K + q4_0 V** | **409600** | **124.8 / 130.1 / 138.1（中位 130）** | **85.5** | 739 tok/s | **23.78 GB** |
| drafter 宽度 4，q8_0 K + q8_0 V | 229376 | 125.1 / 127.6 / 144.1 / 137.0 | 未测 | 未测 | 23.24 GB |
| 无 drafter，q8_0 K + q8_0 V | 262144 | 96.8 / 97.5 / 99.7 | 未测 | 未测 | 22.67 GB |
| drafter 宽度 4，q8_0 K + q8_0 V | 262144 | 22.5（崩到系统内存） | — | — | 23.65 GB |

要点：

- **V 缓存必须 q4_0 才能上 400K**。drafter 本体加它 5 层 F32 layer-input 缓冲约 1.1 GB；再多
  150K token 的 q8_0 V 又要约 1.1 GB，两样一起就过 24 GB。q8_0 V 在 256K + drafter 时 dedicated
  只有 23.65 GB、shared 也只涨到 0.36 GB，但 decode 掉到 22 tok/s —— WDDM 在搬页面，计数器看不出来。
- **投机只帮 decode，不拖 prefill**：108K prompt 的 prefill 是 739 vs 740 tok/s。
- 第一个请求永远是冷的（实测 31–46 tok/s），别拿它当结论。

## 已知问题：草稿宽度只能到 4

| 宽度 | 打了补丁 | 未打补丁 |
|---:|---|---|
| 4 | 稳定（连跑 6 个请求） | 稳定 |
| 5 | **第一个请求即段错误** | 稳定（100.5 / 123.4 / 117.0 / 135.2） |
| 6 | **第一个请求即段错误** | 未测 |
| 7 | **第三个请求段错误**（崩前 122.8 / 125.3） | 稳定（94.6 / 102.4 / 98.2 / 119.1 / 120.9） |

已经排除的两个猜测：

- 不是「把 Vulkan 融合算子（`fused_dsv4_hc_pre`）的输出当 layer input」：强制关掉融合，
  宽度 5 照样崩。
- 不是「中间张量非连续」：输出前先 `ggml_cont` 复制一份，照样崩。

已确认：未打补丁时宽度 5/7 稳定，所以**这个补丁是触发点**；只有 verify 批 ≥6（即宽度 ≥5）才崩；
崩溃固定在 `launch_slot_` 之后，没有任何断言输出。目前没抓到栈（本机无 cdb/gdb，procdump
拿到的是加载期那个正常的 `runtime_error`）。

**但这个 bug 不挡路**：宽度 4 本来就是实测最快的（131–144），宽度 7 只有 122–125。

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
