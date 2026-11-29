# Local notes: Inkling 2 Mini on an RX 7900 XTX

Measurements and traps from running this branch on one Windows machine: RX 7900 XTX 24 GB (gfx1100, eGPU over
OCuLink), Ryzen 7 5800X3D, 96 GB RAM, HIP SDK 6.4. Written 2026-11-29. Every number below is measured on this box
unless a line says otherwise.

## The headline

| setup | tok/s | acceptance | mean accept length |
|---|---:|---:|---:|
| no drafter | 88-93 | - | - |
| DSpark drafter | 134-136 | 66.8 % | 2.61 |
| **DFlash2 drafter** | **155-168** | **78.9 %** | **4.85** |

DFlash2 is worth about +20 % over DSpark on this card. Both numbers are counting prompts (1200 tokens, thinking off);
short answers and code sit lower.

## DFlash2 support: four changes, each one required

The upstream DFlash2 port (llama.cpp PR #33073) does not cover the Inkling draft. Four things are needed and none of
them is optional -- dropping any one of them either fails to load or silently drafts nothing.

| change | file | what happens without it |
|---|---|---|
| load `tok_norm` | `models/dflash2.cpp` | `done_getting_tensors: wrong number of tensors; expected 82, got 81` |
| **apply** `tok_norm` in `build_layers` | `models/dflash.cpp` | loads, then accepts 0.1 % of drafts and runs at 30 tok/s |
| cut the logits to the target vocabulary before `ggml_top_k` | `models/dflash2.cpp` | `get_sub_batch: failed to add token 200565` and the server aborts |
| selector softcap after the candidate correction | `models/dflash.cpp`, `models/dflash2.cpp`, `llama-arch.*`, `llama-hparams.h` | accepts 0.1 % of drafts |

Two traps worth naming:

- The `tok_norm` tensor must be created in `load_tensors_dflash2()`, not `load_tensors_inkling2()`. The latter is the
  DSpark path; creating it there makes the *target* model fail with 82 vs 81.
- `tok_norm` being loaded is not the same as `tok_norm` being used. The first attempt only loaded it, measured
  136.53 tok/s and looked like "DFlash2 gives nothing". It was drafting from unnormalized embeddings the whole time.
  The README of `maternion/Inkling-2-Mini-DFlash2-GGUF` warns about exactly this.

The logits cut is not Inkling-specific in principle: any draft whose lm head is padded to a wider vocabulary than the
target will emit ids the batch rejects. Inkling pads 200058 to 201024.

## Context and KV cache: three tiers

The KV cache must follow the context. All three tiers below start and answer on this card next to the vision encoder.

| context | KV | `--spec-draft-n-ubatch` | extra env | VRAM (dedicated) |
|---|---|---|---:|---:|
| 65536 | F16 (default) | 512 | - | 19.1 GB |
| 131072 | `-ctk q8_0 -ctv q8_0` | **256** | - | 21.2 GB |
| 262144 | `-ctk q8_0 -ctv q4_0` | **256** | `INKLING2_DRAFT_KV_WINDOW=32768` `INKLING2_FAR_Q8_HEADS=2` | 22.3 GB |

`--spec-draft-n-ubatch 256` is required from 131072 up. At 512 the drafter's own cache pushes the buffers past the
card and Windows moves them to shared memory with no error: reading a prompt fell from ~2900 to **76.9 tok/s**, a
33x slowdown that looks like a bad build rather than an overflow. Watch `\GPU Process Memory(pid_*)\Shared Usage` when
the speed drops.

The asymmetric pair at 262144 is what makes the second doubling fit: q8_0 K with q4_0 V costs 1.1 GB more than the
symmetric q8_0 pair at 131072 while doubling the context.

Measured depth curves (needle in the middle of filler text, `cache_prompt: false`, thinking off):

| tier | prompt tokens | prefill tok/s | decode tok/s | needle |
|---|---:|---:|---:|---|
| 65536 | 1767 | 1472 | 112.8 | hit |
| 65536 | 25703 | 2438 | 94.1 | hit |
| 65536 | 51355 | 2330 | 97.1 | hit |
| 131072 | 1767 | 1220 | 104.2 | hit |
| 131072 | 25703 | 3085 | 91.5 | hit |
| 131072 | 102615 | 2320 | 87.3 | hit |
| 262144 | 1767 | 1304 | 107.7 | hit |
| 262144 | 25703 | 2942 | 109.4 | hit |
| 262144 | 170947 | 1512 | 68.1 | hit |

Every needle was found, including the 170947-token one. Decode falls to 68 tok/s at that depth, prefill to 1512.

## Vision

`mmproj-Inkling-2-Mini-Q8_0.gguf` (329.9 MB, from `ggml-org/Inkling-2-Mini-GGUF`) loads next to the target and costs
about 0.33 GB. Three synthetic images, thinking off:

| image | question | answer |
|---|---|---|
| solid red 256x256 | what color? | `Red` |
| red/green/blue thirds | describe left to right | `Red, green, blue.` |
| black circle on white | shape and color? | `The shape is a circle, and it is black.` |

The order in the second answer is right, so the encoder is not just reporting a dominant color.

## Thinking is never fully off

`--chat-template-kwargs "{\"reasoning_effort\":\"none\"}"` reduces the reasoning but does not remove it. With
`max_tokens` 200 the model spent all 200 tokens thinking and returned an empty `content` with the text in
`reasoning_content`. Budget at least 1000 tokens for a short factual answer, more for anything open-ended. The model
card says the same: the lowest effort still reasons a little.

`--no-reasoning-preserve` is worth adding: without it each turn re-reads the previous turn's thinking and the draft
acceptance drops.

## Batch script traps (Windows)

`scripts/inkling2-amd/start.bat` lost two hours to these. They are all in the batch language, not in llama.cpp:

- **`&` and `>` inside a `rem` line are executed.** `rem set A=... & set B=...` runs `set B=...`; `rem 1> holds ...`
  becomes a redirection. Rewrite the comment.
- **`(` inside an `echo` inside an `if (...)` block closes the block.** `echo (from huggingface.co/...)` ended the
  block early, so the following `exit /b 1` ran unconditionally and the script died with no output at all.
- **A nested `if defined X if not exist "%Y%" (` block swallows the rest of the file.** Use labels instead.
- **Variables set inside one `if (...)` block are not visible to other lines of the same block.** Use single-line
  `if ... set ... & set ...` or restructure.
- **`sed -i 's/$/\r/'` on a file that already has CRLF turns it into CR-CR-LF.** Convert with Python instead:
  `d.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')`.

## Running it

```
scripts\inkling2-amd\start.bat              context 65536, port 8080
scripts\inkling2-amd\start.bat 262144       another context
scripts\inkling2-amd\start.bat 131072 8081  another context and port
```

The script picks the KV pair and the drafter ubatch from the context, loads the DFlash2 drafter and the vision encoder,
and refuses to start if any of the three files is missing. `set INK_NO_VISION=1` starts without the encoder and frees
about 0.33 GB. `set INK_MODEL`, `INK_DRAFT`, `INK_MMPROJ` point at other files.

Files it expects:

| role | file | size |
|---|---|---:|
| target | `Inkling-2-Mini-UD-Q4_K_XL-old.gguf` | 16.42 GB |
| drafter | `dflash2\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` | 512.8 MB |
| vision | `mmproj-Inkling-2-Mini-Q8_0.gguf` | 329.9 MB |

The `-old` suffix matters: this branch reads the `inkling2` layout, not the newer `inkling2_loop` one that upstream
merged on 2026-11-21.

## What did not help

Measured, not guessed. Each of these looked promising and did nothing or worse.

| change | result |
|---|---|
| KV q4_0 for both K and V at 65536 | 81.12 vs 84.50 tok/s -- reading less is slower |
| `INKLING2_FAR_MIN=1` (banded attention for single tokens) | 31.17 vs 92.70 tok/s -- breaks graph reuse |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 80.24 vs 88.28 tok/s -- graphs are worth 9 % |
| turning off any single fusion bit | -10 % to -24 % each; none is redundant |

Bandwidth and compute are not the limit: decode reads 1.70 GiB per token at 153 GB/s against a measured 909 GB/s peak,
and uses 0.95 TFLOPS of 123. The time is in the MoE gather -- 8 of 128 experts per layer, each read from a different
place in VRAM, which no amount of bandwidth fixes. That is why reading *less* (q4_0 V, smaller KV) does not help.

## Upstream state at the time of writing

- `Makdok/llama.cpp-inkling2-amd`, branch `inkling2-amd`: last push 2026-11-24, no commits beyond what is here.
- `ggml-org/llama.cpp`: merged Inkling 2 fusions (`0e4e925e8`, 2026-11-26), NVFP4 pass-through for the converter
  (`4c7344447`), DFlash2 for Inkling (`55d482814`). The fusions are the same set this branch has as
  `GGML_CUDA_INK2_*`; the NVFP4 one is converter-only and this model already is NVFP4.
- `vengeful180-dot/llama.cpp`, branch `inkling2-vulkan`: 108.9 tok/s on a 7900 XT with a Vulkan backend. Measured here
  on the same model: pp512 1904 vs 3343 tok/s for HIP, tg64 89.57 vs 86.00. The Vulkan path wins decode by 4 % and
  loses prefill by 43 %; its DSpark drafter runs at 38-48 tok/s, slower than plain decoding, so it has no equivalent
  of the 136 or 160 above.
