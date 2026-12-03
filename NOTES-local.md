<!-- 2026-11-29: DFlash2 section added on top; everything below is the earlier record, kept as-is. -->

# Local notes: Inkling 2 Mini on an RX 7900 XTX

Measurements and traps from running this branch on one Windows machine: RX 7900 XTX 24 GB (gfx1100, eGPU over
OCuLink), Ryzen 7 8845H (8C/16T, Radeon 780M iGPU), 32 GB DDR5-7500 (28 GB visible to Windows), Windows 11 Home
(Chinese, build 26200), HIP SDK 6.4. Written 2026-11-29. Every number below is measured on this box
unless a line says otherwise.

## The headline

| setup | tok/s | acceptance | mean accept length |
|---|---:|---:|---:|
| no drafter | 88-93 | - | - |
| DSpark drafter | 134-136 | 66.8 % | 2.61 |
| **DFlash2 drafter** | **155-168** | **78.9 %** | **4.85** |

DFlash2 is worth about +20 % over DSpark on this card. Both numbers are counting prompts (1200 tokens, thinking off);
short answers and code sit lower. The section "DFlash2 against DSpark, three context tiers" below has the same
comparison on prose at nine depths, which is the number to quote for everyday use.

## DFlash2 against DSpark, three context tiers

Conditions identical in every cell: same model, same card, `--spec-draft-n-max 5`, a prose summary prompt,
`cache_prompt: false`, `max_tokens 400`, no vision encoder, one slot. This is the only footing on which the two
drafters can be compared. Earlier numbers in this file were taken at different depths and draft counts and must not
be mixed with these.

### Context 65536 (F16 KV, `--spec-draft-n-ubatch 512`)

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 88.9 | **111.6** | **+25.5 %** |
| ~30k | 88.5 | **94.7** | **+7.0 %** |

### Context 131072 (`-ctk q8_0 -ctv q8_0`, `--spec-draft-n-ubatch 256`)

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 87.3 | **109.4** | **+25.3 %** |
| ~30k | **91.4** | 88.3 | -3.4 % |
| ~100k | 59.0 | **77.5** | **+31.4 %** |

### Context 262144 (`-ctk q8_0 -ctv q4_0`, `--spec-draft-n-ubatch 256`, `INKLING2_DRAFT_KV_WINDOW=32768 INKLING2_FAR_Q8_HEADS=2`)

| depth | DSpark | DFlash2 | delta |
|---|---:|---:|---:|
| ~2k | 91.6 | **95.4** | +4.1 % |
| ~30k | 81.2 | **91.1** | **+12.2 %** |
| ~170k | 47.1 | **60.8** | **+29.1 %** |

DFlash2 wins 8 of 9 cells. The one loss (131072 at ~30k, -3.4 %) is inside the single-run spread.

**The counter-intuitive part: the gain is largest deep, not shallow.** I expected DFlash2's `block_size=8` (seven
drafts per verify step) to suffer at depth, where every verify step re-reads a long KV. It does the opposite -- DSpark
degrades faster. Do not repeat my earlier mistake of comparing DSpark at 231k depth with `n-max 3` (75.87 tok/s)
against DFlash2 at 171k with `n-max 5` (68.1) and concluding DFlash2 is slower; the depths and the draft counts
differed.

Prefill is unaffected by the drafter: within 1 % at the same depth (30k: DSpark 2550, DFlash2 2549 tok/s). It depends
only on context length and KV type:

| context tier | ~2k | ~30k | deep |
|---|---:|---:|---:|
| 65536 | 2493 | 2582 | - |
| 131072 | 2435 | 2550 | 2081 (100k) |
| 262144 | 2351 | 2485 | 1670 (170k) |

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

## Adaptive draft width: tried, reverted

A fixed `--spec-draft-n-max` looked wasteful: it spends a whole verify window even when the acceptance cannot pay
for it. A per-sequence controller was written and merged (01f72a8), then measured properly and reverted (c746933).

**The measurement lesson first, because it invalidated earlier conclusions.** The early numbers were single runs with
`temperature 0.1` and a different prompt per repetition. Repeating them showed a spread of 19.8 % on one fixed
configuration (79.3 / 93.6 / 97.2) -- far larger than any effect being chased. Controlling the content (greedy
`temperature 0`, byte-identical prompt, three repetitions) brought the spread down to 3.8 %. Every number below uses
that method; anything measured before it should be read as indicative only.

| setup (65536, F16 KV, greedy, one fixed 30k prompt) | three runs | mean | spread |
|---|---|---:|---:|
| fixed n-max 5 | 107.0 / 110.2 / 111.2 | **109.5** | 3.8 % |
| adaptive, cap 7 | 99.2 / 92.6 / 95.9 | **95.9** | 6.8 % |

**Adaptive is 12.4 % slower**, not faster. The trace shows why: the width walks from 7 down to 2 in 28 steps because
the accept length never reaches 0.85 x width. But DFlash2 drafts a whole block per pass, so a narrower window is not
proportionally cheaper -- fewer accepted tokens is all that is left.

An earlier pair of single runs (121.1 adaptive against 111.6 fixed) suggested +8.5 %; both sat inside the 19.8 %
noise and are withdrawn.

**Conclusion: keep the fixed `--spec-draft-n-max 5`.** For DFlash2 the block is the unit of work.

### Does adaptive help DSpark? No (2026-11-29)

The controller was moved into the dflash base class so both drafters could be asked, not argued about:
`INKLING2_ADAPT_WIDTH=1`, widths 2..`--spec-draft-n-max`. DSpark's block is `block_size` rows whatever the width, so a
narrower window only shrinks the target's verify step; the head still runs its full block.

| 65536, F16 KV, greedy, one fixed prompt | fixed n-max 5 | adaptive | delta |
|---|---:|---:|---:|
| prompt 1739 | **109.8** | 97.2 | -11.5 % |
| prompt 25675 | **100.2** | 99.6 | -0.6 % |

The controller settles at the same widths as it did on DFlash2 (5 -> 4 -> 3 -> 2 -> 3, 33 moves over six runs) and the
acceptance per window rises (41.0 -> 47.4 %), yet decoding is slower: fewer drafts is all that is left. DSpark over
the 4-bit V cache was not measured -- that is the case where DFlash2 lost most (-10 %), and two losses of this shape do
not need a third.

Porting it also exposed a bug in the first version: with a narrowed width the DSpark block marked rows 1..n_draft as
outputs while the draft loop still walked to `n_max`, so `llama_get_logits_ith` hit `batch.logits[5] != true` and the
server died on `GGML_ASSERT(logits != nullptr)`. The block keeps its head at `n_max` rows now and only the returned
draft count narrows.

**Conclusion: adaptive is not a lever on either drafter. Reverted again, the code is not in the tree. The fixed
`--spec-draft-n-max 5` stays.**

### The DFlash2 against DSpark table, re-measured (2026-11-29)

The README table was one run per cell at `temperature 0.1`. Re-measured with greedy sampling, a byte-identical prompt
and three runs per cell, no vision encoder, one slot (`results.json` of the run: 16 cells):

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

What the re-measurement changed:

- The single cell DSpark won (131072 at ~30k, then -3.4 %) does not reproduce; it is +5.6 % here.
- The advantage is largest at shallow depth (+36.7 %), not at depth. The old reading ("deep context gains most because
  DSpark degrades faster in a deep KV") holds only for 262144: the two deep cells at 131072 are +5.6 % and +6.5 %,
  inside their own 15-22 % spread.
- Absolute numbers are higher than the first table: greedy sampling accepts more drafts and pays no sampling cost. Read
  down a column, never across tables.
- The spread is not sampling noise alone: with greedy the generated length still differs between runs (EOS lands at a
  different token), and the decode average covers the whole generation.
## The target ubatch is the prompt-reading knob (2026-11-29)

The branch had stood on `-b 8192 -ub 2048` since 2026-11-26, chosen from a writing comparison alone: 136.39 tok/s
against 134.87 for `-ub 1024`, with three drafts for the latter. Prompt reading was never part of that comparison,
and it is where the ubatch actually pays.

llama-bench, no drafter, `-b 8192`, RX 7900 XTX:

| `-ub` | pp8192 | pp65536 |
|---|---:|---:|
| 512 | 3,252 | - |
| 1024 | **3,833** | **3,015** |
| 1536 | 3,802 | 2,599 |
| 2048 | 2,974 | 2,378 |
| 4096 | 3,005 | - |

Through the server, DFlash2 with the vision encoder, one fixed 25,675-token prose prompt, three runs:

| tier | `-ub` | prefill | writing |
|---|---|---:|---:|
| 65536 F16 | 2048 | 2,423 | 108.4 |
| 65536 F16 | 1536 | **2,711** | 105.0 |
| 262144 q8_0 K + q4_0 V | 2048 | 2,350 | 111.5 |
| 262144 q8_0 K + q4_0 V | **1536** | 2,525 | **122.2** |
| 262144 q8_0 K + q4_0 V | 1024 | 2,710 | 96.0 |

The writing column is reproducible per value across independent rounds (the same accept rate and generation length
come back), so the differences are not sampling noise, even though they come from the graph reshaping rather than
from anything the ubatch promises. `-ub 1536` is now the default in `start.bat` (`INK_UB` overrides it); `-ub 1024`
is the one-shot long-document setting.

**Why this mattered more than the kernel work it replaced.** A prefill comparison against nib (`Chromadera/nib`, a
native RDNA3 Inkling 2 engine) put this branch at 0.73-0.77x of its prompt reading across 8k-64k. The ubatch alone
takes that to 0.83x without touching a kernel. The remaining kernel-level ideas were checked and closed: nib's
merged gate+up needs `ffn_gate_up_exps`, which this GGUF already has, so `MUL_MAT_ID` already runs once for gate and
up (`src/llama-graph.cpp:2733`); the experts are indexed by ids rather than gathered into a `[n_tokens*8, n_embd]`
copy, and the top-k/sort runs on device. What is left of nib's advantage is tile shape, LDS swizzling and register
discipline inside MMQ/MMID, which is a rewrite, not a patch.

## q4_0 V at 131072: it works, it is just slower (2026-11-29)

The adaptive-width notes (the reverted 01f72a8) recorded that `-ctk q8_0 -ctv q4_0` at context 131072 "starts but
never answers (health 503, 14.49 GB resident)". That does not reproduce on the current tree: the server loads the
131072 tier with q4_0 V in 27 s, reports health 200, and answers an 85,471-token prompt. Both docs are clean of the
claim, so the stale line is gone; what is worth keeping is the measurement it hid.

llama-bench, `-fa 1 -ub 1536`, no drafter, one binary, 32,768-token prompt:

| KV | pp32768 | tg128 |
|---|---:|---:|
| q8_0 K + **q8_0 V** | 2,793 | **92.29** |
| q8_0 K + q4_0 V | 2,758 | 86.84 |
| q8_0 K + q4_0 V, `GGML_CUDA_INK2_FA_Q8GQA_V4=0` | 2,775 | 90.00 |

So the halved V costs 5.9 % of writing, and the Q8-GQA V4 variant (`fattn.cu:1278`, `ggml_cuda_ink2_fattn_q8_gqa_v`)
gives back 3.6 % of that when it is switched off and the vector kernel takes the q4_0 V instead. The 262144 tier is
forced onto q4_0 V by VRAM, not by speed, so `GGML_CUDA_INK2_FA_Q8GQA_V4=0` is the one knob to try there.

**`V4=0` is broken on the verify path: it throws, it does not just run slower.** Confirmed at the 262144 tier with
DFlash2 on 2026-11-29, after the prompt has been read and the first verify step runs:

```
E slot iterate: id 0 | task 0 | got exception: invalid vector subscript
{"error":{"code":500,"message":"got exception: invalid vector subscript"}}
```

That is why the 32,768-token llama-bench number above looked good: llama-bench runs no drafter, so it only exercises
single-row decode. The switch is documented as "verify batches over a q8_0 K with a q4_0 V go to the vector kernel",
and that is exactly the path that goes out of bounds. **Keep `V4` at its default.** The `=0` number is kept here only
as a record of what the vector kernel would give on single rows, not as a configuration to run.

The rest of the run is useful: with the default kernel, 262144 tier, `-ub 1536`, one 25,675-token prompt reads at
2,507 tok/s and writes 119.0 tok/s (3 runs, range 11.4 %), and a 145,267-token prompt reads at 1,650 tok/s and
writes 88.1 (range 6.2 %, accept 53.8-58.0 %). The 145k writing figure is 8.5 % above the 81.2 recorded at `-ub 2048`.

That 3x spread on one configuration is worth remembering on its own: at the 262144 tier a few hundred MB held by the
desktop moves writing between 63 and 134 tok/s.

## q4_0 K: never tried before, and it loses 25 % of prefill (2026-12-02)

Every KV record above holds K at q8_0. q4_0 was only ever used for V, and `-ctk q4_0` had no entry anywhere in this
file. Measured it, because halving K as well is the obvious last bandwidth lever and it costs nothing to try.

llama-bench, one binary, `-fa 1 -ub 1536 -p 4096 -n 128`, no drafter, two runs each, interleaved and repeated in the
opposite order (the eGPU drifts 6-25 % between processes, so only paired runs resolve anything):

| KV | pp4096 | tg128 |
|---|---:|---:|
| q8_0 K + q4_0 V | **3,831 / 3,794** | **89.16 / 85.81** |
| q4_0 K + q4_0 V | 2,882 / 2,877 | 88.70 / 86.38 |

Prefill falls **25 %** (3,831 to 2,882, repeatable to 0.2 % within a run) and decode does not move: 89.16 against
88.70 in one pairing, 85.81 against 86.38 in the other, both inside the process-to-process spread.

So halving K buys nothing where it was supposed to help and costs a quarter of the prompt read. The reason is the
same asymmetry the V result showed in the other direction: prefill is K-bound (every prompt token's K is written and
then read back by the attention), while decode at 128 tokens reads one K row per head per layer and that is a small
share of the token's bytes. The smaller K therefore only pays on the side where it is not the bottleneck.

`start.bat` keeps `-ctk q8_0` at every tier. The three-tier table above (`CTX<=65536` F16, `>65536` q8_0/q8_0,
`>131072` q8_0/q4_0) stands as it is; there is no fourth tier worth adding.

## How far back dense attention still reads, and what it means for sparsity (2026-11-29)

The sparse-attention plan (read only 224 pages of 64 positions) needed one number first: does the model already lose
information beyond some distance? If it did, sparsifying past that distance would be free. It does not.

A single needle ("the maintenance vault code is 7412-QX") placed at several distances before the question, greedy,
`reasoning_effort: none`, one prompt length per tier so only the needle moves:

| tier | prompt_n | needle distance back | 2k | 34k | 81k | 141k |
|---|---:|---|---|---|---|---|
| 131072, q8_0 K/V | 68,385 | 2k / 14k / 34k / 64k | hit | hit | hit | hit |
| 262144, q8_0 K + q4_0 V | 149,565 | 2k / 34k / 81k / 141k | hit | hit | hit | hit |

**Dense retrieval covers the whole context at 150k, so there is no free sparsity regime.** Any page selection is a
quality trade, which is what nib's own MRCR numbers show from the other direction (8 needles at 128K-256K: 37 %).
The plan to sparsify "only beyond what the model can use anyway" has no interval to act on.

Two side readings worth keeping: the 262144 tier answers a 141k-back needle with q4_0 V, so the halved V does not
cost retrieval; and a 150k-token prompt reads at 2,185-3,042 tok/s through the server with `-ub 1536`, no spill
(prefill does degrade with depth: 3,042 early in the prompt, 2,185 at 60 %).

Probes: `D:\software\llama_cppench_reach.py` (131072 tier) and `bench_reach256.py` (262144 tier).

## The fork's per-op tracer cannot attribute prefill; the sink GEMM proved it (2026-11-29)

The branch ships a device-side per-op timer: `GGML_CUDA_INK2_TRACE=1` counts launches per graph, `=3` (with
`GGML_CUDA_DISABLE_GRAPHS=1`) writes the GPU wall clock before every launch and prints microseconds per op. On one
prefill graph (12,338 nodes, 405 ms) it reported 64 `MUL_MAT bf16` at 1,778 us each: **28 % of prefill** for the
per-layer sink projection, a [2304, 24] GEMM that computes 170 MFLOP per call, i.e. 0.096 TFLOPS.

It is an artifact of the tracing mode, not a cost. Priced end to end with graphs enabled, by replacing that
projection with a zero fill behind `INKLING2_SINK_MEASURE` and reading pp8192 twice on the same binary:

| | pp8192 |
|---|---:|
| as shipped | 3,858.41 +- 14.32 |
| sink projection replaced by zeros | 3,857.06 +- 7.15 |

**No measurable difference.** With graphs disabled every launch pays its own host cost (allocation, rocBLAS set-up,
synchronization) and the tracer charges it to the op; with graphs enabled that cost is paid once per graph. Any
graphs-off figure for a small op is therefore unusable, and this one was 28 % of a profile that does not exist in
the path we run. The measurement switch was reverted; nothing else changed.

What this means for kernel work: **there is no per-op attribution on the graph path**, so tile and LDS tuning would
be blind. The way forward, if that work is wanted, is to make the tracer stamp inside HIP graphs (its stamps are
stream-ordered kernels, so the machinery is close), or to price each change with a full pp/tg A/B and nothing else.
The one graph-on ablation that is cheap stays useful: replace a host-built tensor with a constant and re-read pp.

## The per-op tracer now works inside HIP graphs, and the real prefill profile (2026-11-29)

`GGML_CUDA_INK2_TRACE=3` used to require `GGML_CUDA_DISABLE_GRAPHS=1`, which made every launch pay its own host cost
and charged that cost to the op. The stamps are stream-ordered kernels, so a capture bakes them into the graph and
each replay re-runs them; only the readback had to move. `ggml-cuda.cu` now splits the old per-graph close into
`evt_ensure` (allocates before any capture, since a capture may not allocate), `evt_close` (readback and bookkeeping)
and `evt_flush` (called after `cudaGraphLaunch`); inside a capture `evt_tick` skips the readback and the spin kernel,
which would otherwise be captured and hold the GPU for 40 ms on every replay.

Profile of one prefill graph with graphs on (pp8192, `-ub 1536`, 12,338 nodes, 289.2 ms per graph, 21 graphs traced):

| op | per graph | us each | share | graphs-off figure |
|---|---:|---:|---:|---:|
| FUSED MUL_MAT_ID x17 nvfp4 (MoE) | 81,708 | 1,857 | **28.3 %** | 23.5 % |
| FLASH_ATTN_EXT_BANDED | 45,239 | 942 | **15.6 %** | 9.4 % |
| MUL_MAT q8_0 | 44,757 | 155 | 15.5 % | 12.2 % |
| MUL_MAT f32 | 30,221 | 105 | 10.4 % | 7.6 % |
| MUL_MAT bf16 | 15,931 | 249 | 5.5 % | 28.1 % (artifact) |
| FUSED RMS_NORM x2 | 8,546 | 55 | 3.0 % | 1.8 % |
| FUSED MUL_MAT_ID x11 q8_0 | 8,311 | 2,078 | 2.9 % | 2.4 % |
| FUSED MUL x8 | 7,281 | 152 | 2.5 % | 2.1 % |
| CONT | 5,775 | 12,127 | 2.0 % | 3.6 % |
| CONCAT (all variants) | ~19,000 | - | ~6.5 % | ~5.5 % |

Two corrections to the graphs-off profile: `MUL_MAT bf16` falls from 28.1 % to 5.5 % (1,778 to 249 us each), and the
large ops gain share because the small ones are no longer inflated. The MoE expert matmul is the top item, the banded
flash attention second, and the 288 small f32 matmuls a surprising third at 10.4 %.

No regression from the change: with `GGML_CUDA_INK2_TRACE` unset, tg128 reads 87.87 +- 0.20 after the patch and
87.15 +- 1.88 with the patch stashed (same binary, back to back); pp8192 3,828 against 3,858. Decode reads 87-88 now
against 92 earlier in the day on the same binary, which is the machine (hours of heavy runs, desktop VRAM), not the
line of code: a `GGML_CUDA_INK2_TRACE` read and an early return per graph launch at most.

## The 288 small f32 products, priced (2026-11-29)

The graph-on profile puts `MUL_MAT f32` at 10.4 % of prefill (288 launches, 105 us each, 30.2 ms of a 289 ms graph).
`GGML_CUDA_INK2_SEQ` dumps every node, so the group splits exactly:

| kind | calls | shape | FLOPs each | written each |
|---|---:|---|---:|---:|
| rel-bias product `attn_rel_bias x Rcur` | 48 | [17,1025] x [17,12288] | 428 MFLOP | **50 MB** |
| router `ffn_gate_inp` | 48 | [2304,128] x [2304,512] | 302 MFLOP | 0.26 MB |
| `loop_{v,attn,mlp}_down` | 72 | [4608,64] x [4608,512] | 302 MFLOP | 0.13 MB |
| `loop_{k,v,mlp}_forget`, `loop_k_down` | 120 | [64,2304] x [64,512] | 151 MFLOP | 4.7 MB |

Roughly 75 GFLOP in 30.2 ms, i.e. **2.5 TFLOPS, 2 % of the card**. Every kind costs ~105 us per call: no outlier, the
whole group is the skinny-GEMM path (K or N of 17, 64 or 128).

The idea of removing the 48 tables by routing prefill through the far path was **wrong**: the far path builds the same
product itself (`rel_far = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur)`,
`src/models/inkling2.cpp:809`). A diagnostic added to `use_far` printed nothing at 1536-token ubatches, so the far path
is already what runs during prefill; the table is its input, not a fallback. What the far path saves is the full
`n_kv x n_tokens x n_head` mask, not this product.

What is left to win here: a K=17 product whose result is 50 MB is write-bound, so folding it into the far kernel
(17 multiplies per output element instead of a 50 MB round trip) would recover about 5 ms of the 289 ms graph, 1.7 %.
Fusing the 104 loop controllers or the 48 routers at 2.5 TFLOPS is another few percent. Neither is the 28 % the MoE
matmul holds or the 15.6 % of the banded attention.

## The stock sparse flash attention cannot be reused for this model (2026-11-29)

The fork ships a sparse flash attention ("finite mask entries as a sparse K/V set", `ggml_flash_attn_ext_set_n_kv_max`,
`ggml/include/ggml.h:2302`, with `ggml_top_k_mask` building such a mask), and it reads only the selected K/V rows, so it
looked like the cheap way to run a page selection. Two things rule it out, and both were checked rather than assumed:

1. **It is compiled for four shapes only** (`ggml/src/ggml-cuda/fattn-mma-f16.cuh:2107`): DKQ/DV 512/512 with
   ncols1 1 and ncols2 8, 576/512 with 1/16, 256/256 with 1/8 and 256/256 with 8/8. Inkling 2 uses head size 128
   (`use_far` accepts only 64 or 128), so `ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse` is false and the kernel
   would take the `NO_DEVICE_CODE` branch: no code to run.
2. **This model does not use that op at all.** The far mode of its attention is `GGML_OP_FLASH_ATTN_EXT_BANDED`
   (`ggml/src/ggml-cuda/fattn-banded.cu`, 1,147 lines), a kernel of this branch with no sparse or KV-index support.

So a page selection here is not "write a selector and pass a mask": it is a selector (about 150 lines) plus sparse
support inside the banded kernel plus the page buffer and the graph wiring, roughly 400 to 500 lines, and the 64-key
MMA tiles of that kernel (`fattn_banded_mma_bk = 64`) happen to match the 64-position pages, so the row base is what
changes rather than the loop structure. That is a medium project, not the cheap one this file first recorded.

The conclusion on sparse attention itself does not change: the reach measurement (a needle 141k tokens back inside a
150k prompt is still answered) shows there is no range where the model cannot see, so every page budget trades recall
for speed.

## The decode profile: where the 11 ms of a token go (2026-11-29)

The same tracer, on a pure decode run (`-p 0 -n 64`, so no prefill graph mixes in): one graph of 12,464 nodes is one
token, **10,589 us**, and it splits as follows. The decode path needed one more fix first: with graphs on it re-captures
every token (the positions change), so the flush also had to be added to the update branch, not only to the replay one.

| op | per token | each | share |
|---|---:|---:|---:|
| FUSED MUL_MAT_ID x4 nvfp4 (MoE experts) | 2,596 us | 29.5 us | **24.5 %** |
| FUSED MUL_MAT x5 q8_0 | 1,336 | 27.8 | **12.6 %** |
| MUL_MAT q8_0 | 1,154 | 23.5 | **10.9 %** |
| FUSED CONCAT x33 / x11 / x8 / x6 / x7 ... | ~2,100 | 8-27 | **~19 %** |
| FLASH_ATTN_EXT f16 kv 256 (sliding window) | 478 | 10.0 | 4.5 % |
| FUSED RMS_NORM x2 | 463 | 3.0 | 4.4 % |
| MUL_MAT_ID q8_0 | 354 | 44.3 | 3.3 % |
| FUSED PAD x9 | 283 | 5.9 | 2.7 % |
| MUL_MAT bf16 | 238 | 3.7 | 2.2 % |

Two things stand out that prefill did not show:

- **The layout copies are a sixth of a token.** About 300 CONCAT launches (fused into groups of 5 to 33) copy the hidden
  state around for the loop messages; at decode they do not shrink with the batch, so they go from ~6.5 % of prefill to
  ~19 % of decode. That is the cheapest large item to attack: the inputs are views of one tensor, so a kernel that reads
  the four columns in place instead of concatenating them removes the copies.
- **q8_0 products are 23.5 % together** (the 48 fused x5 groups and the 49 single ones), more than the experts. The
  attention projections live there.

MoE experts stay the single largest item at 24.5 %. Note also that a plain decode does not run the far banded
attention in this measurement (the sliding-window calls at kv 256 dominate): at 64 tokens of context the global layers
still take the dense path, so a deep-context decode profile is a separate run.

## Every fusion of this branch earns its 4-20 % at decode, and the CONCAT idea is dead (2026-11-29)

`GGML_CUDA_INK2_FUSE_MASK` is a bitmask, one bit per fusion, parsed with `atoi`: a value like `0x7ffffffe` becomes 0
and turns everything off (that first scan measured "no fusion at all" fifteen times, 85.75 to ~38 tok/s, and the
generic path then spilled into shared GPU memory). Decimal only. With `-ub 512`, one process at a time and the free
memory checked around every run, tg128 with all fusions on is 89.5-91.1 tok/s and one bit off costs:

| bit | tg128 | delta | the pattern |
|---|---:|---:|---|
| 1 | 71.91 | **-20 %** | SQR, SUM_ROWS, SQRT, SCALE, FILL, DIV, CLAMP, MUL: the normalize-and-clip chain |
| 2 | 72.43 | **-20 %** | CONCAT x n, RMS_NORM, TRANSPOSE, CONT, REPEAT, MUL_MAT, SOFT_MAX, MUL_MAT: the depth mix |
| 4 | 74.76 | -17 % | another mix/attention variant |
| 8 | 79.74 | -12 % | SSM_CONV, RESHAPE, ADD, SCALE: the short-conv tail |
| 64 | 82.76 | -8.4 % | sconv input: CONCAT(past, cur) plus the state copy |
| 128 | 81.32 | -9.2 % | sconv with a SET_ROWS state write |
| 16 | 84.37 | -6.6 % | the SITU/GLU chain |
| 32 | 84.25 | -6.7 % | the router weight norm |
| 512 | 86.05 | -4.7 % | (pattern with a range constraint) |
| 1024 | 86.52 | -4.2 % | the whole short convolution |
| 256 | 90.20 | 0 | the multi-window sconv SET_ROWS variant: never taken here |
| 2048 | 90.12 | 0 | the G-product step: never taken here |
| 4096 | 89.82 | 0 | never taken here |
| 8192 | 90.14 | 0 | unused bit |

**This kills the CONCAT plan.** The `mix()` concatenation that looked like a third of the decode layout copies is
inside bit 2, which is the second most valuable fusion in the build: those copies are one launch with a depth
attention, and removing the copy while keeping the attention would buy nothing. The same holds for the short-conv
staging (bit 64) and its state write (bit 128). What is expensive at decode is the *number of launches*, and this
branch already merges the chains it knows; the remaining lever is merging further (the 10.6 ms token leaves 24.5 % to
the expert matmuls and 23.5 % to the q8_0 products, both real kernels, not copies).

Three bits are inert in this configuration (256, 2048, 4096): harmless, and a reminder that the mask is not a list of
work that pays.

## Fusing the control chain: it was already fused (2026-11-29)

The decode profile put ~300 CONCAT launches and ~19 % of a token in the layout group, so the `control()` chain looked
like the next fusion: `CONCAT(cur, message, dim 1)` + `RMS_NORM` + `loop_down`, 4 modules per layer application, 288
chains per token. A fused `concat+rms` kernel was written (`ink2_concat_rms_f32`, one warp per row and half, strided
so every load is a coalesced warp transaction), matched behind bit 32768 of `GGML_CUDA_INK2_FUSE_MASK`.

It made decode **25 % slower**: 90.31 to 68.68 tok/s at `-ub 512`, and the launch count of one decode graph went from
1,213 to 2,125. The reason is that the chain is already fused, in `ggml_cuda_ink2_match_gate` (`ggml-cuda.cu:4909`,
mask **bit 4**): CONCAT, RMS_NORM, RESHAPE, MUL_MAT, MUL_MAT, TANH, SCALE, MUL, MUL_MAT, TANH, MUL, ADD, twelve nodes
in one launch. Taking the first two nodes out of it splinters a 12-node fusion into a 2-node one plus the rest, and
the mask scan already priced that fusion at **-17 %** when it is disabled. The change was reverted; the graph is back
to 1,213 launches and 88.2 +- 0.5 tok/s.

**Lesson for the next attempt: read the matchers first, not the profile.** Both wrong premises of this session (the
CONCAT "copies" and this one) came from the op histogram, which shows *launches*, and every launch already covers a
fused group. The patterns that exist are the authority on what is fused: `match_gate` (12 nodes, bit 4), `match_mix`
(bit 2, the depth attention), the four sconv matchers (bits 8/64/128/1024), `match_post` (bit 1) and the rest.

What is left of decode after all of this is compute, not glue: 24.5 % expert matmuls and 23.5 % q8_0 products.

## Deep context: attention owns prefill, and the decode surprise is unaccounted for (2026-11-29)

Profile of a 145,000-token prompt, `-ub 1536`, q8_0 K with q4_0 V, one graph of 12,546 nodes (532.6 ms), graphs on:

| op | per graph | each | share | at 64 tokens of context |
|---|---:|---:|---:|---:|
| FLASH_ATTN_EXT_BANDED | 305.8 ms | **5,461 us** | **57.4 %** | 15.6 % (942 us) |
| MoE experts (x17 nvfp4) | 80.2 ms | 1,823 us | 15.1 % | 28.3 % |
| MUL_MAT q8_0 | 42.7 ms | 148 us | 8.0 % | 15.5 % |
| MUL_MAT f32 | 29.4 ms | 92 us | 5.5 % | 10.4 % |
| FUSED RMS_NORM x2 | 9.6 ms | 62 us | 1.8 % | 3.0 % |

Prefill reads 145,265 tokens at 1,632-1,815 tok/s. **At depth the banded attention, not the experts, is what a long
prompt spends its time on**: one call goes from 942 us at 64 tokens of context to 5,461 us here. Reference point: nib
reads a 261,526-token prompt at 3,389 tok/s on this card, so this branch is about 2x behind exactly where the profile
says the time is.

**Deep decode was not profiled.** Three attempts failed: `llama-bench -p 145000 -n 32` merges the prefill and the
decode graphs (both ~12,546 nodes, and the tracer groups by node count), `GGML_CUDA_INK2_TRACE_AT` never fires
because `resolved` stays below the print point, and narrowing `GGML_CUDA_INK2_TRACE_NODES` to the decode range misses
it at this depth. The server's decode at depth still does not reach `evt_close`, so one more hook is needed before
this question can be answered. What is measured: decode at 145k reads **57.6 tok/s** without a drafter (17.4 ms a
token) against ~88 tok/s (11.4 ms) at 64 tokens of context, i.e. **6 ms a token unaccounted for** - the KV read at
this depth is about 2.3 GiB a token, which is 2.9 ms at the card's 800 GB/s, so neither bandwidth nor (see below)
attention explains it on its own.

**The split-K hypothesis was tested and does not hold.** `fattn-banded.cu:1079` splits over K only on the f32 path;
the far mode hands the op to the generic flash attention instead, so a single-row decode might run on ~24 CTAs. With
`GGML_CUDA_DISABLE_BANDED_MMA=1` (split path) against the default: decode at 145k **58.9** against **57.6** tok/s
(+2.3 %, inside the run-to-run spread) and prefill 1,813 against 1,814. So the depth cost is not the missing split.

### Where the next round should start

1. **The deep-context attention kernel**, for prefill: 57.4 % of a long prompt and about 2x behind nib, which the
   profile localises to one op. This is the largest confirmed gap left in the branch.
2. **One more tracer hook** for the server decode at depth, so the unexplained 6 ms a token can be attributed instead
   of guessed. Nothing else about deep decode should be attempted before that.
3. Then, unchanged from before: the MoE expert kernel (24.5 % of a short-context token) and the q8_0 products
   (23.5 %).
4. Closed for good, do not reopen: sparse page attention (no free recall range), `GGML_CUDA_INK2_FA_Q8GQA_V4=0`
   (throws), the CONCAT copies and larger-granularity fusion (already fused at 12-33 nodes), the sink projection
   (worth 0.03 %).

## The deep-context attention kernel is at the MMA roofline, and split-K has nothing to give (2026-11-30)

The 5,461 us of the last round was an average over two different ops. `ggml-cuda.cu:7053` gave a shape key to
`FLASH_ATTN_EXT` only, so every banded op fell into one bucket. With the key split by far/local and by KV extent a
32,768-token prefill graph resolves into 48 layers: each of the 40 sliding-window layers runs one op on the ring
(2,560 cells once the prompt passes it, 1,202 us a call) and the 8 full layers (`sliding_window_pattern`, every 6th of 48) run one far op over the whole
prefix. The far op is linear in the KV extent, so at depth it is the whole story:

| n_kv | far op, ncols1 = 16 | far op, ncols1 = 32 |
|---:|---:|---:|
| 19,456 | 6,077 us | 5,231 us |
| 24,064 | 7,486 us | 6,403 us |
| 30,720 | 9,762 us | 8,178 us |
| 65,024 | - | 17,369 us |

**The peak is not what AMD's 122.8 TFLOPS says.** A microbenchmark of back-to-back 16x16x16 f16 WMMA (the same
`__builtin_amdgcn_wmma_*_w32` the kernel uses, `scripts/inkling2-amd/wmma_peak.cpp`) reads **143 TFLOPS with an f32 accumulator** and **144 TFLOPS with an f16
one**: on gfx1100 an f32 accumulator costs nothing. Against that the far op runs at 59 TFLOPS as it was (41 %) and 71
TFLOPS with the wide tile (49 %), so there is headroom, just not where the last round looked.

**Split-K is not the answer.** `should_use_stream_k` (`fattn-common.cuh:1364`) already gets 768 output tiles against 96
resident CTAs at 100 % tile efficiency, so stream-K stays off and no SM idles; the wide tile keeps the same 8 waves at
384 tiles and 48 CTAs. The earlier `GGML_CUDA_DISABLE_BANDED_MMA=1` A/B agrees from the other side (deep decode 58.9
against 57.6 tok/s, prefill 1,813 against 1,814).

**What the two tile widths say about where the time goes.** Fitting t = a + b/ncols1 to the 30,720-key row gives
a = 6.6 ms and b = 3.2 ms: two thirds of the op is a compute floor of 88 TFLOPS (61 % of peak) that the tile width
cannot move, one third is the K/V load per query tile. That is why the wider tile wins 16 % and why going wider again
would win only 6.5 % (ncols1 = 48, a new template instantiation plus an RDNA_144 config).

**The one big lever left is pipelining, and RDNA has none.** `nstages` is `cp_async_available(cc) && ncols2 >= 2 ?
target : 0` (`fattn-mma-f16.cuh:417`), and every RDNA target in the table is 1 (`:193-196`, and 1 for the two local GQA3
configs at `:161-162`). With `nstages <= 1` there is no `async_kv_preload` (`:2469`) and no `rotate` (`:2250`), so a CTA
waits on every K/V block before it computes it and concurrent CTAs do not rotate their start to share blocks in L2.
gfx11 has no cp.async, so this needs a hand-written double buffer rather than a flag, and it targets the 6.6 ms compute
floor rather than the loads.

### Landed: adaptive tile width (`GGML_CUDA_INK2_FA_GQA3`, default on)

The wide tile halves the K/V loads per query and pays on a long prefix, but costs on the 2,560-cell ring, so the dispatch
(`fattn.cu:264-281`) takes 32 queries per tile only when `Q->ne[1] >= 1024 && n_kv >= 16384`. Interleaved repeats of
`-p 65536` read **2,473 and 2,480 tok/s with 16 queries against 2,583 and 2,597 with 32: +4.6 %** (spread 0.6 %). At
145,000 tokens it reads 1,863 and 1,857 against 1,887 / 2,007 / 2,008, i.e. **+7.7 %** once the first wide run
after a model reload is dropped (two later runs agree to 0.04 %, so a run that follows a reload has to be thrown
away). That is the +7.9 % the far op table predicts: the deep end gains more than the short one. Numerics: perplexity of a 16,384-token chunk reads **3.0069 +/- 0.06365 either way**; the tile width only decides
which query rows share a CTA, not the accumulation order.

**Decode is untouched, by construction and by measurement.** A single-token step and the 6-token verify batch of the
drafter both fail `Q->ne[1] >= 1024`, so they take the same `case<128,128,16,3>` instantiation as before. Two
interleaved repeats of `-n 64` read 85.24 and 85.85 against 84.72 and 84.45 tok/s: the second run of each pair is
1 % lower, which is the order of the pair, not the tile. Decode also varies up to 5 % between processes (one sample
here read 92.17), so do not read a decode difference from fewer than four interleaved runs.

**Two measurement hazards found this round.** `GGML_CUDA_INK2_TRACE=3` at `-p 145000` produced a graph whose stamps all
read 0 us next to a reported 24,750 tok/s, i.e. it measured nothing, so deep profiles still need another hook. And
llama-bench repeats inside one process are stable to 0.6 %, while runs that reload the model differ by more than 10 %,
so any A/B here has to be interleaved in one process.

### The far op is bound by bytes, not by barriers (2026-11-30, second experiment)

The plan for this round was a hand-written K/V double buffer, because `nstages` is 1 or 0 on RDNA and a CTA waits on
every K/V block. A cheaper probe falsified the premise first: the same deep profile with `nbatch_fa` 128 instead of 64
(compile-time config, `INK_CMAKE=-DGGML_CUDA_INK2_FA_RDNA_96:STRING=192,1,128,64,64,64,1,true` in a separate build
directory) leaves the far op where it was:

| n_kv | nbatch_fa = 64 | nbatch_fa = 128 |
|---:|---:|---:|
| 26,112 | 6,957 us | 6,959 us |
| 29,184 | 7,772 us | 7,789 us |
| 30,720 | 8,178 us | 8,213 us |

`pp32768` reads 2,684 against 2,678 tok/s. Halving the number of K blocks (four `__syncthreads` each) and doubling the
size of every load phase changes nothing, so the single-stage pipeline is not what holds the op back: the loads already
stream, and the two thirds compute floor of the fit above is MMA with its own overhead.

That leaves the bytes themselves. The kernel reads F16 copies of a q8_0 K and a q4_0 V, because `launch_fattn` converts
the whole cache on every call (`fattn-common.cuh:1150-1212`), so one far op at 30,720 keys moves 5.9 GB. Reading the
quantized cache in place would move 2.4 GB (2.45x), and drop the conversion (145 MB per call, plus about 0.5 GB of VRAM
at 145k). Between the 6.6 ms compute floor and a pure-bytes 3.4 ms, in-kernel dequantization is what is left for this
op; the split-buffer and prefetch variants are not.

### In place dequantization: -8.9 % on the far op, and what the 8.9 % says (2026-11-30, third experiment)

> Superseded in part: the end to end numbers below are the fast arm of a 25 % spread, see the Correction near the end of
> this file. The op level measurement and the two negative conclusions (bytes are not the limit, a second instantiation
> costs 6.7 %) stand.

The far op reads F16 copies of a q8_0 K and a q4_0 V because `launch_fattn` converts the whole cache on every call
(`fattn-common.cuh:1150-1212`), so it moved 5.9 GB per op at 30,720 keys where the quantized cache is 2.4 GB. The copy is
now skipped for the far op: `flash_attn_ext_f16_load_tile_deq` has one thread turn one 32-value block into the same F16
tile the loader above produces, so the LDS layout, the `ldmatrix` reads and the MMA are untouched and the arithmetic
mirrors the convert kernels (q8_0 scales in F16, q4_0 in F32). It is gated on RDNA3, the two GQA-3 configs, a q8_0 K with
a q4_0 V and the packed row layout of the cache; `GGML_CUDA_INK2_FA_DEQ=0` turns it off.

| | F16 copy | in place |
|---|---:|---:|
| far op, 30,720 keys | 8,407 us | **7,662 us (-8.9 %)** |
| pp32768 | 2,665 tok/s | **2,705 (+1.5 %)** |
| pp145000 | 2,009 tok/s | **2,113 (+5.5 %)** |
| pp145000, second pair | 1,891 tok/s | **2,123 (+12.3 %)** |
| pp145000, default env (no variable set) | 1,891 to 2,009 | **2,125** |

Perplexity is unchanged (3.0069 +/- 0.06365 either way, and 3.0102 for a q8_0 V), as expected from mirroring the convert
kernels. The default path also survived a smoke test without any `GGML_CUDA_INK2_FA_*`
variable set once the diagnostic print stopped dereferencing a null `getenv`, which the earlier runs had missed because
they always set the variable: that run reads 2,125 tok/s, so the path is on by default and costs nothing when the
types do not match. Two things to keep in mind when reading the table: the baseline of that benchmark drifts by 6 % between runs
(1,891 to 2,009 for the same binary) while the in-place path reproduced to 0.5 %, so the gain is somewhere between +5 %
and +12 % rather than a single number, and the cache layout matters: `nb[1]` is 1,088 B for this cache, i.e. eight 136 B
rows per key block (`nb[2] == ggml_row_size`), which is what the first attempt of the day got wrong and why it measured
nothing.

**The 2.45x fewer bytes bought 8.9 %.** With the block-size sweep that is the second independent signal that the far op is
neither bandwidth bound nor barrier bound: what is left is the MMA issue rate plus the softmax and the relative bias per
key. The remaining lever inside this kernel is the tile shape (ncols1 = 48, about -6.5 % by the fit), not the memory
path.

**A second instantiation of the tile loader costs 6.7 %.** With a q8_0 V dequantized in place too (a two way branch at
the V load), pp145000 fell from 2,113 to 1,971 against an unchanged 2,009 baseline, so a q8_0 V keeps the F16 copy
(`deq_kv` bit 1 is unused). Worth remembering before adding a third variant of anything in that loop.

**The VRAM that the copies held is not freed.** They live in the op's extra data, which
`ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:917`) sizes from `need_f16_K`/`need_f16_V`, both true for the MMA
kernel, and a graph allocates before any launch: one layer's F16 K and V copies are `n_kv*n_head_kv*D*2` bytes each, 594 MB
at 145k and 1.07 GB at 262144, and they are still reserved. Shrinking that needs the same decision on both sides, and the
decision currently depends on the dispatch (the in-place path needs a single chunk along D, i.e. the GQA-3 configs), so
this change saves bytes on the bus but not VRAM yet.

### Correction: the in-place dequantization does not survive a controlled A/B (2026-11-30, evening)

The three runs above (2,113 / 2,123 / 2,125 tok/s against 1,891 / 2,003 / 2,009 for the F16 copy) looked like +5 to
+12 %. They are not. A controlled A/B of one binary, both orders, reads

| order | DEQ=0 | DEQ=1 |
|---|---:|---:|
| 0 then 1 | 1,997 | 1,877 |
| 1 then 0 | 1,998 | 1,703 |

so the in-place path is **6 to 15 % slower end to end at 145,000 tokens**. The tell: `DEQ=0` reproduces to 0.1 % (1,997 /
1,998 / 1,997) while `DEQ=1` spread over 25 % across the day (1,703 to 2,123), so the earlier "win" was the fast arm of
that spread. At 32,768 tokens it is worse too: 2,880 / 2,882 against 2,242 / 2,166, about -24 %, reproduced in both
orders.

At the op level it is still faster, and that is what makes the result useful: in one traced pair the far op went 8,407 ->
7,662 us while `FUSED RMS_NORM x2` went 784 -> 909 us and `CONT` 2,703 -> 3,384 us in the same pair. The in-place path
issues eight times more load instructions per tile (sixteen two-byte loads per 32-value block against two 16-byte loads),
so it raises load-unit and power pressure and the rest of the graph pays for it. On a card behind an OCuLink link that
trade loses.

The default is therefore **off**: `GGML_CUDA_INK2_FA_DEQ=1` turns the path back on, `=2` also prints which op took it.
The code stays, because the far op itself is 8.9 % faster and a machine with a different power envelope may collect that
without losing it elsewhere, and because the depth gate (`n_kv >= 32768`) and the `ncols == 96` gate are now in place for
whoever tries again. Measured with no variable set: the path is inert and prompt reading is unchanged (a run reads 2,911
against 2,910 at 32,768 tokens).

**Lesson for the next measurement.** At this depth the run-to-run spread of one setting (25 %) is larger than any effect
measured today. Every A/B here needs both orders and a repeated pair, and the arm that reproduces is worth more than the
mean: the stable arm of this pair was the *baseline*, which is what eventually caught the false positive.

### Two more tile-shape negatives: 48 queries per tile and occupancy 2 (2026-11-30, fourth experiment)

The fit above says the per-tile part of the far op is a third of it, so a third step of the tile width (48 queries per
tile, 144 columns, 288 threads, `GGML_CUDA_INK2_FA_RDNA_144 = 288,1,64,64,64,64,1,true`) should have bought another
6.5 %. It does not: two pairs in both orders read **2,837 and 2,846 with 48 queries against 2,941 and 2,943 with 32**
(-3.4 %), and the far op at 30,720 keys goes from 7,396 to 10,487 us. The 144-column config needs a 39 KB combine buffer
against 26 KB, which is the most likely reason, but it was not investigated further: the step is removed again and the
dispatch keeps 16 and 32 (the comment at `fattn.cu:266` records the measurement).

Occupancy 2 for the 96-column config (`192,2,...` instead of `192,1,...`, i.e. `__launch_bounds__` allowing two CTAs per
CU) is **2,169 and 2,279 against 2,944 and 2,943 tok/s, about -25 %**: the register cap that comes with the hint costs far
more than the extra resident CTA can win, and the figures reproduce (0.05 % between the two runs that reverted it). So
that config stays at one block per CU.

Both numbers were taken with the in-place dequantization on, `-p 32768 -ub 1536`, q8_0 K with q4_0 V.

## The expert kernel, measured for the first time (2026-11-30, fifth experiment)

Every tile-shape question about `ink2_moe_f16` has been guessed until now, because `llvm-objdump --resource-usage` does not
exist in ROCm 6.4 and nothing in the branch reported what the compiler produced. `GGML_CUDA_INK2_KSTATS=1` now prints
registers, static shared memory and spill bytes per instance through `hipFuncGetAttributes`, once, on the first expert
product; with no variable set it is inert (checked: zero lines on a default run).

| instance | regs | LDS | spill | threads |
|---|---:|---:|---:|---:|
| NVFP4, situ, one buffer, 96 | 150 | 32,256 B | 0 | 256 |
| NVFP4, no situ, one buffer, 96 | 151 | 32,256 B | 0 | 256 |
| NVFP4, situ, one buffer, 64 | 117 | 27,648 B | 0 | 256 |
| NVFP4, situ, two buffers, 64 | 122 | 55,296 B | 0 | 256 |
| Q8_0, situ, one buffer, 96 | 150 | 32,256 B | 0 | 256 |
| Q5_K, situ, one buffer, 96 | 164 | 32,256 B | 0 | 256 |

Three things follow. **Spill is zero everywhere**, so the precondition for any tile-shape work holds. **Registers are 150
to 165** where the reference implementation of the same idea runs 112 to 140, i.e. there is headroom to recover. And the
shared memory of the 96-token shape is exactly `(TM + TN)*LD*2 = (128 + 96)*144 = 32,256 B`, so against 64 KB per CU two
blocks fit and three do not: a shape below 21,845 B is what a smaller tile would have to reach, which is the same
conclusion the cross-check with the reference implementation reached, now from our own build.

**The occupancy API is not usable for this on ROCm.** It reports 786,432 B of LDS per CU, twelve times the hardware, and it
returns 2 blocks for a block whose 150 registers and 256 threads cannot fit twice in the 65,536 registers of a CU. The
column stays in the output, marked unreliable, because on other backends it is the right number; here the LDS arithmetic
above is the authority.

**Corrections to the handover this came from**, so the next reader does not inherit them: the branch is at `2e0d58c`, not
`8d78c8b`, and the in-place dequantization it reports as +5 to +12 % is off by default after a controlled A/B showed it 6
to 15 % slower end to end; and `pp32768` now reads 2,910 tok/s, not 2,380, so the distance to the 3,968 of the reference
implementation is +36 %, not +66 %.

## Where the prompt time actually goes, measured per graph (2026-11-30, sixth experiment)

Two things went wrong in every earlier profile of a long prompt, and both are fixed now.

**The trace key hid the shape of a product.** `ggml-cuda.cu:7050` keyed `MUL_MAT` by weight type only, so the 288 dense
Q8_0 projections of a graph landed in one bucket and the 320 F32 ones in another. The key now carries `k` and `n`, which
is what turned the numbers below into something actionable.

**A prompt is more than one graph, and the second one was never looked at.** With `-ub 1536` a 32,768-token prompt runs
a 12,546-node graph (409.7 ms, the 1536-token batches) and then a 15,779-node graph (332.3 ms, the tail). Every earlier
profile of this depth quoted only the first. The tail is 45 % of the prompt and it looks nothing like the first:

| op | ms | share of the tail |
|---|---:|---:|
| FLASH_ATTN_EXT_BANDED q8_0, kv 32,768 (16 calls) | 78.9 | 23.7 % |
| FLASH_ATTN_EXT f16, kv 2,560 (160) | 59.2 | 17.8 % |
| MoE NVFP4 (44) | 46.3 | 13.9 % |
| **CONT (394)** | **45.6** | **13.7 %** |
| MUL_MAT f32 (320) | 28.4 | 8.5 % |
| MUL_MAT q8_0 (289) | 24.5 | 7.4 % |

**The 394 CONT are transposes, and they run at 30 % of memcpy speed.** One is `ggml_cont(ggml_permute(...))` of a
2,304 x 1,536 F32 tensor (`src/models/inkling2.cpp:306`, the relative-bias path of the loop controller): 14.2 MB in and
14.2 MB out in 116.4 us, i.e. 243 GB/s against the 800 GB/s a plain device-to-device copy reaches, 35.4 us for the same
bytes. That path takes the scalar transposing kernel (`cpy.cu:523`, a 32x32 tile with `CUDA_CPY_BLOCK_ROWS = 8` rows per
pass) because `can_be_transposed` only accepts `ne[3] == 1` and this tensor is 4-D, so it falls through to the
`oob_check` variant. 45.6 ms of a 332.3 ms graph for a permutation is the single cheapest target found so far: either
extend `can_be_transposed` to the 4-D case or run it on the tiled kernel.

**Dense Q8_0 is not worth chasing any more.** Per shape, in the tail graph: `2304x3072` (96 calls) runs at 133 % of the
int8 peak, `2304x1024` (96) at 83 %, `3072x2304` (48) at 133 %, `2304x384` (48) at 50 %; the whole group is 23.8 ms of
332.3 (7 %). The utilisation above 100 % is not a bug: the per-tensor FLOP count of the GGUF over-counts because only
one ubatch runs per call, and at M = 1536 the group lands at 41 to 45 % of peak, which matches the earlier estimate. So
the 34 % of the weights that are Q8_0 are already near the roofline and the "dense Q8_0 is the bigger pool" idea from
the handover is wrong for this branch.

**The int8 peak of gfx1100 is 145 TOPS, the same as its FP16 rate.** Measured with
`scripts/inkling2-amd/wmma_peak_i8.cpp` (16x16x16 i8, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, 100,000 dependent
iterations, 16 accumulators): 145 TOPS against 143 TFLOPS for FP16. An earlier reading of 72 TOPS was this benchmark
counting each call as k = 8 instead of k = 16, and it made the dense group look like 200 % of peak, which is what
eventually caught the error.

## Speculation: one win, one loss, measured on three prompts (2026-11-30, seventh experiment)

Three short prompts (code, prose, Chinese, 256 tokens each), the same binary, one knob at a time, decode tok/s and the
draft acceptance rate:

| configuration | code | prose | zh | accepted | total |
|---|---:|---:|---:|---:|---:|
| DFlash2, the default | 82.2 | 67.4 | 63.8 | 36.3 % | 213.4 |
| `--spec-draft-sampling probabilistic` | 41.3 | 33.7 | 34.8 | 51.3 % | **-48.5 %** |
| `ngram-mod`, `n_min = 48` (its default) | 73.8 | 67.3 | 71.4 | 28.7 % | -0.4 % |
| `ngram-mod`, `n_min = 0` | **85.4** | **71.5** | **73.4** | **42.9 %** | **+7.9 %** |

**Lossless sampling is a loss here.** The acceptance rate does rise, 36.3 to 51.3 %, but decode halves: the cause is in
the code that was cited as its advantage, `speculative.cpp:1605`, where `all_outputs` is forced true by
`params.probabilistic`, so every block position has to compute and emit logits and the verify row costs far more than
the acceptance buys back. It would need `all_outputs` decoupled from probabilistic before it can be reconsidered.

**The n-gram default is a trap and `n_min = 0` is a real win.** `n_min = 48` waits for 48 tokens of matching context
before drafting, which almost never happens in a short exchange, so it drafts less than DFlash2 and ends at -0.4 %.
With `n_min = 0` the acceptance rate goes 28.7 to 42.9 % and every one of the three prompts improves, Chinese the most
(63.8 to 73.4, +15 %). It needs no drafter model and no VRAM. The catch is the draft length: mean 2.57 against 4.85 for
DFlash2, so on long predictable text (repeated structure, code) the model-based drafter should still win; the choice is
per workload, which is why `start.bat` keeps DFlash2 as the default and offers `INK_SPEC=ngram`.

Both branches of `start.bat` were smoke-tested: the DFlash2 line serves (health 200) and the ngram line serves without
loading a drafter at all.

### The 1,033 CONT copies are already at peak bandwidth, and the earlier 456 GB/s was my arithmetic (2026-12-01)

The main prefill graph of a 32,768-token prompt spends 142.7 ms, 18.2 % of itself, in 1,033 `CONT` calls of 138.1 us
each. They looked like the largest single waste left, on the strength of a 456 GB/s figure. That figure was wrong.

`GGML_CUDA_INK2_CPY_DBG=1` (`f5f5a41`) shows the shape: `ne 1025 12 1536` with `nb01 = 4100` and `nb02 = 98400`, i.e. a
view of `[1025, 24, 1536]` taking the first 12 of 24 rows. **The copy moves 18,432 rows of 4,100 bytes, so 75.6 MB in
and 75.6 MB out, 151 MB per call.** 151 MB in 138.1 us is **1,094 GB/s**, which is at or above the card's measured
streaming rate, not at 57 % of it. The 456 GB/s came from counting the tensor once instead of counting read plus write of
the right row count.

So the copies are not a target, and the two attempts to speed them up were wasted work: a row-vectorised kernel
(`cpy_scalar_rows`, one thread per 16 bytes of a row, `GGML_CUDA_INK2_CPY_ROWS=0` to disable) verified bit-exact by
perplexity (3.2735 either way) and measured **no change at all**, in the op (138.97 against 138.10 us) or end to end
(2,883 / 2,898 against 2,903 / 2,898 tok/s at 32,768). Both are reverted.

Two things worth keeping. The copies go through `cudaMemcpy2DAsync` (`cpy.cu:499`), not the scalar kernel, because
`ggml_cuda_cpy_as_memcpy_2d` accepts the shape: the contiguous prefix stops at `d = 2` and `ne[3] == 1`. That is why
three separate diagnostics inside `ggml_cpy_scalar_cuda` printed nothing. And the lesson is the same one that caught the
dequantization false positive: check the arithmetic of a rate before believing it, because a rate built on the wrong
byte count invents a target that does not exist.

## The per-op tracer was off by one, and that is why it lied (2026-12-01)

Every profile of a prompt graph in this file so far was taken with `GGML_CUDA_INK2_TRACE=3`, and every one of them
carried an impossible number: `FUSED RMS_NORM x2` at 6.8 ms a call when the traffic of a 2,304 x 1,536 norm is 35 us,
`MUL_MAT bf16 k2304 n24` at 4,510 us a call at 0.04 TFLOPS, `FUSED CONCAT x10` at 62 ms a call. The tell was that the
impossible number moved between runs: the same 12,546-node graph put 5 ms a call on `MUL_MAT bf16` in one run and on
`FUSED RMS_NORM x2` in the next.

**The cause is an off-by-one in the key, not the stamps.** `ggml_cuda_ink2_trace_tick` stamps slot `n` before the op is
dispatched, and the delta from stamp `n` to stamp `n+1` is that op's GPU time. But the key was written to slot `n-1`,
from `trace_state().cur`, which still held the *previous* op: the dispatch order was `trace_tick` (stamp) then `trace`
(set the key), so the key always trailed one op behind the time it was attached to. Whichever op happened to be slow
therefore had its cost filed under its predecessor, and which predecessor depended on where the long delta landed.

The fix is two lines and both halves are needed: `ggml_cuda_ink2_trace` now runs before `ggml_cuda_ink2_trace_tick`, and
the tick writes `keys[n_used] = cur` (its own slot) instead of `keys[n_used - 1]`. Measured on the same graph three
times, `FUSED RMS_NORM x2` now reads **150.8 / 151.3 / 150.6 us** per call where it read 105 / 5,341 / 163 before.

**The second half of the bug was the last delta.** `GGML_CUDA_INK2_TRACE_STAMP=1` prints the spread of the deltas and
names the launch that owns the largest one. On the same graph the largest delta was 844 ms, on `FUSED RMS_NORM x2`, at
`k 2266 of 2267`: the *last* op of the graph. Its delta runs from its own stamp to the stamp that `evt_close` adds before
reading the buffer back, so it was measuring the `cudaMemcpy` and the `cudaStreamSynchronize`, not GPU work, and it was
filed under whichever op happened to be last. That single entry is what made the same graph read 663 / 1,227 / 406 ms.

Both ends are now counted apart (`first and last launch` in the header line). The same graph, three runs:
`FUSED SIGMOID x8` 2,673.76 / 2,669.56 / 2,669.51 us, `FLASH_ATTN_EXT_BANDED f16 kv 2560 far` 1,211.33 / 1,187.42 us,
`MUL_MAT q8_0 k2304 n3072` 372.10 / 369.78 us, and the second run of one graph reproduces `MUL_MAT_ID` to 0.06 %.

**What is left**: the first graph of a process still shows a stall of a few hundred milliseconds near its start
(`MUL_MAT bf16` at 6,137 us a call in run 1 against a normal 250 us), which is warm-up and not a property of the op. So a
profile should still be taken from a graph after the first, which `GGML_CUDA_INK2_TRACE_GRAPH=n` now makes easy.

## What a prompt graph really costs, measured with a tracer that reproduces (2026-12-01)

With the tracer fixed (the two commits before this one) a 32,768-token prompt graph reads, on its second run so that the
warm-up is gone, 752 ms and 5,538 launches:

| op | calls | total | each | share |
|---|---:|---:|---:|---:|
| FLASH_ATTN_EXT f16 kv 2560 plain | 480 | 183.5 ms | 382.4 us | 24.4 % |
| CONT | 1,033 | 145.2 ms | 140.5 us | 19.3 % |
| FUSED SIGMOID x8 | 48 | 125.9 ms | 2,623.8 us | 16.7 % |
| FLASH_ATTN_EXT_BANDED q8_0 kv 9728 far | 16 | 49.1 ms | 3,071.1 us | 6.5 % |
| MUL_MAT q8_0 k2304 n3072 | 96 | 34.8 ms | 362.3 us | 4.6 % |
| MUL_MAT f32 k4608 n64 | 96 | 20.0 ms | 208.5 us | 2.7 % |

**The sliding-window layers are the top item and they are not on the stock kernel.** The 480 calls of `kv 2560` are the
40 sliding-window layers over 12 ubatches, and they run the banded op with the far bias; `fattn-banded.cu:1077` hands a
far op with a WMMA-capable shape to `ggml_cuda_flash_attn_ext`, which is why the launch appears under a plain
`FLASH_ATTN_EXT` key. Two earlier readings of this file got that wrong in opposite directions, which is why the trace key
now says `plain` for an op that really is a plain op and the dispatch note sits next to it.

Per key and per query the two attention paths are close: 382.4 us over 2,560 keys is 0.149 us a key, 3,071.1 us over
9,728 keys is 0.316 us a key, and the far path carries a 1,025-row bias table the ring does not. There is no large
inefficiency visible here; the ring is 40 layers of 1,536 queries against 2,560 keys, which is simply a lot of attention.

**CONT is 19.3 % and is not waste** (see the earlier section: 151 MB per call at 1,094 GB/s).

**`FUSED SIGMOID x8` at 2,631.8 us a call, 48 calls, 126.3 ms** is the one item in this table nobody had looked at. It
is the MoE router's weight normalisation: `ffn_moe_logits [128, 1536]` in, `ffn_moe_weights_scaled [1, 8, 1536]` out,
eight nodes (sigmoid, reshape, sum_rows, clamp or scale_bias, div, reshape, scale). With `GGML_CUDA_INK2_ROUTER=0` the
same 126.4 ms shows up under `FUSED SUM_ROWS x4`, and the launch count rises by exactly 48, so the fusion is real and
the 126 ms is the group's own cost rather than a misattribution.

It is still the strangest number in the table: 20,000 elements through eight element-wise nodes, and the router matmul
that produces its input (`MUL_MAT f32 k2304 n128`) takes 118.5 us where this takes 2,631.8.

The kernel is `ink2_topk_rank_cuda<128>` (`topk-moe.cu:389`), and its shape is confirmed at run time by
`INKLING2_TOPK_DBG=1`: `n_rows 1536 grid 192 block 128 8 used 8`, exactly what the code implies.

**That kernel in isolation takes 27 us, not 2,681.** `scripts/inkling2-amd/topk_cost.cpp` reproduces it byte for byte
(same grid, same block, same rank loop, real random logits so the `ids` scatter is exercised) and reads 26.9 us a
launch. So 98 % of the 2,681 us that the trace attributes to this key is not that kernel.

The numbers that pin it down: `GGML_CUDA_INK2_TRACE_GRAPH=2` reports `128,695 us / 2,681.15 each` for 48 calls, while
`GGML_CUDA_INK2_TRACE_STAMP=1` on the same graph reports a **median delta of 41.6 us** and a largest of 3,076 us. Both
are consistent: 48 slow deltas among 2,263 do not move the median. So every one of the 48 router launches carries a
delta of about 2.7 ms, and the kernel inside it accounts for 27 us.

**Ruled out so far**: the kernel itself (27 us measured), `expf` (a microbenchmark puts the sigmoid at 0.8 us per 1,000
threads, and the fast path only saves 32 % of a sub-millisecond figure), PDL (`ggml_cuda_pdl_sync` compiles to nothing
outside Hopper), the fusion (`GGML_CUDA_INK2_ROUTER=0` leaves the 126 ms in place and adds exactly 48 launches), and
host queueing (a pp8192 graph shows the same 2,681 us as a pp32768 one).

**Settled: it is GPU idle, not the kernel.** Two events around the launch inside `ggml_cuda_op_topk_moe`
(`INKLING2_TOPK_EVT=1`, reverted) read 115.1 / 23.6 / 48.1 / 20.5 / 159.1 us on consecutive calls, the same order as
the 27 us of the standalone benchmark. The kernel is cheap; the 2,681 us that the trace books against its launch is
waiting.

That makes this item a property of the tracer, not of the model: a delta can only see that a launch took 2.7 ms, not
whether the time was spent running or waiting, and on this runtime a wait inside the gap is indistinguishable from work.
So the honest reading of the profile is that **the table ranks launches, not work**, and the two entries that survive a
cross-check are the ones where a standalone measurement agreed: `CONT` (its bytes and its rate match) and the
attention ops (their per-key cost is in line). `FUSED SIGMOID x8` does not survive it.

**Narrowed again, and this is where the tools run out.** An event pair per launch (`GGML_CUDA_INK2_EVT_OP=1`, no
synchronize in the hot path) also reads 2,752 us for this launch, so the time is real GPU-observed time and not a stamp
artefact. But the work inside it is not: an event pair around `ggml_cuda_op_topk_moe` itself reads 101 / 106 / 59 / 106 /
90 us, and the fallback path of that function never runs. The host side between the two launch events was the other
candidate: `ggml_cuda_try_fuse` averages **4.2 us** over 33,834 calls (`INKLING2_FUSE_TIME=1`, reverted) with a single
33 ms outlier at the first CONCAT, so the matcher is not it either.

So about 2.6 ms per router launch sits between two events, in a launch that costs 100 us, with no host function and no
kernel accounting for it. That is the point where a stream-level tracer stops being able to answer the question: the
gap is either GPU idle that an event pair still reports (because both events are stream-ordered and the second one waits
for a queue slot) or an artefact of `cudaEventRecord` on this runtime, which the numbers hint at: the event mode makes
the whole graph read 434 ms against 363 ms for the stamp mode, 71 ms of overhead over 2,266 events.

**The event pair is not free on this runtime, and that is the last piece.** `scripts/inkling2-amd/evt_floor.cpp` records
events with nothing between them: an empty pair reads **9.2 us mean and 471 us worst**, and 1,000 events recorded back
to back average **61.4 us between consecutive events**. A graph with 2,266 launches therefore carries about 138 ms of
event overhead, which is the size of the anomaly that started this investigation, and it explains why the event-timed
graph reads 434 ms against 363 ms for the stamp mode.

So both instruments have a floor that is comparable to the thing being measured: the stamp kernel costs 0.9 us but is
stream-ordered and so absorbs GPU idle, the event pair isolates GPU time but costs 61 us and jitters by hundreds of
microseconds. Neither can resolve a 2.6 ms entry on a 100 us launch.

**Practical consequence**: treat the per-op table as a ranking of launches, not of work, and stop on any entry whose
standalone measurement disagrees. For this model the entries that survived are the attention ops and CONT. The router's
126 ms does not survive: its kernel is 100 us, its host side is 4.2 us, and the two instruments disagree with each other
by exactly their own floors. What it would take to settle it is a GPU-level profiler, and this machine does not have
one: the HIP SDK for Windows ships compilers and libraries only, no rocprof or roctracer (`/c/Program Files/AMD/ROCm/6.4`
has neither in `bin` nor in `lib`).

## The hot31k drafter does not load on this branch (2026-12-01, eighth experiment)

`cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF` is the one item of the research document's action list that had not been
measured: a DSpark drafter with a 31,740-entry draft vocabulary (`d2t`), reported by others as +6.3 % on a mixed prompt
set. It downloads from hf-mirror in 28 s (415 MiB) and then fails to load:

```
check_tensor_dims: tensor 'joint_proj.weight' has wrong shape; expected 2816, 768, got 5120, 768, 1, 1
```

**The two DSpark variants do not share the joint projection shape.** `load_tensors_dspark` (`dspark.cpp:123`) builds
`{n_embd + 2*rank, 3*rank}` = 2,816 x 768 for `n_embd` 2,304 and `rank` 256, and that is what the loader demands;
`load_tensors_layers_dsv4` (`dspark.cpp:223`) builds `{2*rank + 2*n_embd, 3*rank}` = 5,120 x 768, which is what the file
contains. So this drafter was trained against the DeepSeek-V4 backbone layout, and this branch routes
`VARIANT_DSPARK` to the other one (`dflash.cpp:121`).

**Consequence**: the hot31k route is closed for this branch without either a re-export of the drafter against the Inkling
layout or a code path that accepts the dsv4 shape. That is not a config change, so the P0 item of the research document
is not available here. The file has been deleted; re-download with

```
curl -L -o hot31k.gguf https://hf-mirror.com/cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF/resolve/main/Inkling-2-Mini-DSpark-q8_0-hot31k.gguf
```

if a compatible export appears.

## The verify batch does not build extra transposes (2026-12-01, ninth experiment)

The research document's step 5 suspects `mix_rows` of falling back to a non-fused path in a verify batch, building one
transposed copy of the depth-mix output per query row (`src/models/inkling2.cpp:540`, `ggml_cont(ggml_permute(...))`), and
asks for the `CONT` count of a decode graph against a verify graph.

Measured, with `GGML_CUDA_INK2_TRACE=1`:

| graph | launches | CONT |
|---|---:|---:|
| decode, n_tokens = 1 (`llama-bench -p 0 -n 32`) | 1,277 | **1** |
| verify, n_tokens = 1 + drafts (`llama-server` with DFlash2, acceptance 72 %, mean len 4.60) | 1,216 | **0** |

**The verify graph has fewer, not more.** The decode step's single `CONT` is the one `mix_rows` does make for a single
token (`inkling2.cpp:545`, `n_tokens == 1 ? v : ggml_cont(ctx0, v)`), and the verify path does not repeat it per row. So
the step-5 hypothesis does not hold and there is nothing to fix there.

Two side observations from the same runs. The verify graph has 1,216 launches against 1,277 for a decode step, i.e. a
verify step of 6 tokens is *cheaper in launches* than one token, which is what makes speculative decoding pay here. And
the verify graph's attention is `FLASH_ATTN_EXT f16 kv 256 plain`, 48 calls: at this context the cache is 256 cells, so
the ring is trivial and the banded kernel is not involved.

**Method note**: a server never prints the `GGML_CUDA_INK2_TRACE=1` histogram on its own (it is an exit handler and the
server is killed), and `GGML_CUDA_INK2_TRACE_AT` only fires for the `=3` path. What works is `GGML_CUDA_INK2_TRACE=1`
together with `GGML_CUDA_INK2_TRACE_AT=3`: the trace prints when the fourth graph starts, which a server reaches.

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

---

# Inkling 2 Mini on this machine: what was measured, and what is closed

Everything here was measured on one machine (Windows, Ryzen 7 8845H, **Radeon RX 7900 XTX over eGPU**, HIP SDK 6.4),
2026-11-26/27, unless a line says otherwise. Both engines were run against the same weights where the file format
allowed it; where it did not, the line says so.

This is not part of the branch's code. It is the record of one long measurement session, kept next to the scripts it
produced (`scripts/inkling2-amd/start.bat`, `stop.bat`), so the next person does not re-run the same twenty dead ends.

**The headline: 136.39 tok/s, and every knob is now measured.** Section J4 is the evidence that there is nothing left
to tune; section J9 lists what is left if you are willing to change kernels instead of flags.

---

# RustingStrata 待办（2026-11-26，基于 f72957f 实测）

模型：`Inkling-2-Mini-UD-Q4_K_XL-mainline.gguf`（专家张量实际是 **NVFP4**，不是 Q4_K）
机器：RX 7900 XTX / 24 GB / Vulkan（AMD proprietary 26.3.1 LLPC）
Strata 基线：prefill 1059 tok/s，decode 85.9 tok/s（pp 512 / tg 128，ctx 4096）

**2026-11-26 已合并 `origin/main`（v1.3.7-40，71 提交）并重测**（备份分支 `backup/pre-merge-20261126` = f72957f）：

| 指标 | 合并前 f72957f | 合并后 03d81cb | 差 |
|---|---|---|---|
| prefill pp512 | 1059 | **1107.4** | +4.6% |
| prefill pp2048 | — | **933.7** | 随长度退化 |
| decode tg128 | 85.9 | **86.0** | +0.1% |

同长度对照 llama.cpp（HIP，`llama-bench`）：pp512 **3300.6**、pp2048 **3289.3**（平的）。
→ 差距：pp512 **2.98×**，pp2048 **3.52×**；**Strata 的 prefill 随长度衰减而 llama.cpp 不衰减**。

注意：eGPU 重插拔后 Vulkan 设备顺序变了，现在 `--device 0` = 7900 XTX、`--device 1` = 780M 核显；
用 `vulkaninfo --summary` 或 bench 的首行日志确认，别想当然。

---

## 0. 参照基线：llama.cpp（Makdok 分支）

**这是本机唯一能跑 100+ tok/s 的引擎，所有优化以后都跟这一份比。**

- 源码：`D:\software\makdok-llama`（分支 `inkling2-amd`，HEAD `64d6de3`，**未做任何改动**）
- 二进制：`build-hip\bin`（HIP SDK 6.4 自建，`scripts\inkling2-amd\build-hip.cmd`，约 9 分钟）
- 模型：`Inkling-2-Mini-UD-Q4_K_XL-old.gguf`（老架构名 `inkling2`；新架构名 `inkling2_loop` 的文件它不认）
- Drafter：`dspark-Inkling-2-Mini-Q8_0_Old.gguf`（402,278,560 B，arch `dflash`）
- 辅助脚本与长 prompt：`D:\software\makdok-bench\`

### 0.1 无 drafter（`llama-bench`，与 Strata bench 同口径）

```bat
build-hip\bin\llama-bench.exe -m <old.gguf> -dev ROCm0 -ngl 99 -fa 1 -p 512 -n 128 -r 2
```
pp512 = **3308.55** tok/s，tg128 = **92.53** tok/s

### 0.2 带 drafter（`llama-server`，本机实测四档）

server 口径：单 slot，源码 prompt 读一遍后生成 300 token，`--spec-type draft-dspark --spec-draft-n-max 3`

| ctx | KV | prompt token | reading | **writing** | 接受率 | token/step |
|---|---|---|---|---|---|---|
| 32768 | f16 | 5,281 | 2314.2 | **119.09** | 58.5% | 2.74 |
| 65536 | f16 | 56,058 | 2746.0 | **131.27** | 92.0% | 3.74 |
| 131072 | q8 | 129,804 | 2061.5 | **93.98** | 69.1% | 3.07 |
| 262144 | q8 K / q4 V | 231,011 | 1234.2 | **75.87** | 81.9% | 3.44 |

各档命令行：
```bat
:: 32768 / 65536：f16 KV
llama-server -m <old.gguf> -dev ROCm0 -ngl 99 -fa 1 -c 65536 -np 1 -b 2048 -ub 1024 --jinja ^
  -md <drafter.gguf> -ngld 99 --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 ^
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --host 127.0.0.1 --port 8084

:: 131072：加 -ctk q8_0 -ctv q8_0，ubatch 256
:: 262144：加 -ctk q8_0 -ctv q4_0，并设 INKLING2_DRAFT_KV_WINDOW=32768 INKLING2_FAR_Q8_HEADS=2
```

writing 数随接受率大幅波动（92% → 131 t/s，58.5% → 119 t/s），比较时必须同时报接受率。
一句话概括：**同一份权重、同一块卡，Strata 85.9 vs llama.cpp 92.5（差 8%），但 prefill 1059 vs 3308.6（差 3.12 倍）。**

---

## A. 投机解码验证批的浪费

### A1. 验证批注意力逐行跑（最大单项，+0.75 ms/token）

`src/inkling2/forward/device.rs:1137` 在 `verify_mode` 下是 `for t in 0..nt { be.ink_attn(...) }`，
每个验证行都把同一份 KV 从头读一遍，零摊销。

证据：`ink_attn` 调用数 nt=1 时 47 次/token，nt=3 时 **144 次/step**（= 3 × 48）。
副作用：每行独立做 KV 裁剪，`ink_clip` 每 token 成本被抬到 3.4 倍。

修法：`src/vulkan/shaders/ink_attn.comp`（59 行）加一个行维度，一次扫 KV 算多行 logits/value
（每行自己的 ring 起始、自己的 mask）；`ink_attn_merge` 相应按行出结果。
预估省 ~3.2 ms/step。注意 swa 层每行环形偏移不同，全注意力层每行前缀长度差 1。

### A2. Drafter 是 F32（+2.07 ms/token）

当前转出来的 `dspark-Inkling-2-Mini-F32.gguf` 是 1212 MiB。3 层 × 3 个 9216×2304 矩阵 = 764 MB，
每 step 全读一遍。官方文档用的是 `Q8_0` 版本。

修法：给 `tools/convert_mtp_to_dspark.py` 加 Q8_0 输出（742 MB → 421 MB）。纯数据改动，无引擎风险。
预估省 ~1 ms/step。

### A3. moe_gemv 在模型里是 2.21×/step，微基准只要 1.66×

微基准 `tests/moe_batch.rs` 证明 3 行互不重复专家时 gu 是 1.66×、dn 是 1.63×，带宽从 48% 升到 86% 峰值。
模型里却是 2.21×。

来源猜测（未验证）：`max_dup = k/xg = 3` 会选到 `MAX_NM=4` 特化管线；相关路由下 24 个 slot 里约 1/3
命中 `s_dup` 直接 return，但工作组网格照发；`load_tables()` + 2 次 barrier 每工作组都付一遍。

修法：先确认是哪一个。若确为 `MAX_NM` 特化，考虑在 host 侧把同一专家的 slot 折叠（现在是设备端折叠）。

### A4. 天花板（重要，决定优先级）

实测接受率 37.9%（真实不重复文本），1.758 token/step：

| 场景 | 每 step | 每 token | tps |
|---|---|---|---|
| 基线（不 draft） | 14.4 ms | 14.4 ms | 85.9 |
| 现在（draft 3 行） | 30.6 ms | 17.4 ms | 57 |
| A1+A2+A3 全修 | 23.6 ms | 13.4 ms | 74.5 |
| 全修 + 接受率 100%（重复性输出） | 23.6 ms | 7.9 ms | 127 |

**结论：修完 A 组，通用写作仍是净亏（74.5 < 85.9）。价值只在重复性输出场景（改代码、引用、结构化数据）
——那正是 draft 的正当用途，能从 57 拉到 ~127。**

---

## B. Prefill 的 3 倍差距（与内容无关，收益确定）

### B0. 关键定性：prefill 是**算力受限**，不是带宽受限（2026-11-26 实测）

每 token 每 layer-run 的专家 FLOPs = 8 × [(2304×2304) + (2304×1152)] × 2 = 127.4 MFLOP；48 layer-run → 6.11 GFLOP/token。
pp 2048 → 12.52 TFLOP，专家权重只需读 13.7 GB（一次遍历）。

| | 时间 | 折算 |
|---|---|---|
| Strata 专家 GEMM 本身 | **2.24 s** | **5.6 TFLOPS**（7900XTX FP16 峰值约 61 TFLOPS 的 9%） |
| llama.cpp 整段 pp2048 | **0.62 s**（3289 tok/s） | ≥20 TFLOPS 等效 |

→ **llama.cpp 跑完整个 2048-token prefill 的时间，比 Strata 只跑专家 GEMM 还短 3.6 倍。**
带宽完全不是瓶颈（13.7 GB / 0.62 s = 22 GB/s）。差距是 GEMM 效率，不是访存。

### B0b. 「Vulkan 后端拖累」的假设已被证伪（2026-11-26 实测）

给 Makdok 分支另编了 Vulkan 版（构建目录 `build-vk`，2026-11-29 删除，重编要走 CMake 的 `-DGGML_VULKAN=ON`），
同卡同权重：

| 引擎 / 后端 | prefill pp512 | prefill pp2048 | decode |
|---|---|---|---|
| llama.cpp **HIP** | **3300.6** | **3289.3** | 92.5 |
| Strata **Vulkan** | 1107.4 | 912.9 | 86.0 |
| llama.cpp **Vulkan** | 121.9 | 122.1 | 13.0 |

**llama.cpp 自己的 Vulkan 比自家 HIP 慢 27 倍，比 Strata 的 Vulkan 慢 9 倍。**
所以「Vulkan 这个 API 有 3 倍劣势」不成立——Strata 的 Vulkan 实现反而远好于 llama.cpp 的 Vulkan。
差距是 llama.cpp 在 HIP 上有 banded FA 和 NVFP4 WMMA，而它的 Vulkan 路径（#32898 未合）是通用慢路径。
结论：Strata 的 3 倍差距是**内核质量**差距，可达。

### B0c. prefill 随长度的衰减被此前的口径放大了

统一 `--reps 1` 扫同一轮：

| pp | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| Strata prefill | 930.9 | **983.0** | 962.4 | 912.9 | 877.5 |

512→4096 只掉 **11%**（不是之前说的 16%，那是两次不同 reps 的运行混比造成的）。llama.cpp 同区间基本持平。
衰减存在但不是主要矛盾；主要矛盾是各长度上都差 ~3.4 倍。


**合并上游后的最新定位（2026-11-26，pp 2048 剖面，`STRATA_VK_PROF=1`）**：

| kernel | 占比 | 每调用 |
|---|---|---|
| `gemmi_s_16`（int8 coop 专家 GEMM） | **37.2%** | 433.5 µs |
| `gemmi_16`（同上，非 s 变体） | **25.4%** | 1185.0 µs |
| `ink_attn_prefill` | 24.9% | 2316.8 µs |
| `ink_ctrl_gate` / `ink_ctrl_out` | 6.8% | — |
| 其余 | ~5.7% | — |

→ **专家 GEMM 62.6%，prefill 注意力 24.9%。** 所以「#101 说的 chunk attention 分数还在 host 上算」是过期的
（`docs/BENCHMARKS.md` 自己写着 "Prefill attention is on the GPU since"），主攻方向应是 **B2 专家 GEMM**。

已排除的 knob：`STRATA_VK_NO_COOP_I8=1`（退回 DP4A）pp2048 只有 583.1 tok/s，比现有 int8 coop 的 933.7 慢 1.6 倍
→ 现有 coop 路径是对的，不能退回。

算术边界：只把专家 GEMM 做到 3 倍 → prefill ≈ 1605 tok/s（仍差 llama.cpp 约 2 倍）；所以 GEMM 和注意力两块都要动。

| | Strata | Makdok llama.cpp（同卡） |
|---|---|---|
| prefill | 1059 tok/s | 2998–3154 tok/s |
| decode | 85.9 | 92（无 draft）/ 110–117（DSpark） |

**2026-11-26 在本机复现（同一份权重 UD-Q4_K_XL，同卡，llama.cpp 由 `D:\software\makdok-llama` 自建）**：

| 指标 | Strata | llama.cpp | 差 |
|---|---|---|---|
| prefill pp512（llama-bench） | 1059 | **3308.6** | **3.12×** |
| decode 无 drafter | 85.9 | **92.5** | 1.08× |
| decode + DSpark，5k prompt | 51.2 | **119.1** | — |
| 接受率 / 每 step | 37.9% / 1.758 | 58.5% / **2.74** | — |
| decode @231k depth（ctx 262144, q8 K/q4 V） | 未测 | **75.9**（13.18 ms/token） | — |

关键推论：llama.cpp 在 **58.5% 接受率、2.74 token/step** 下仍然 +33%；
Strata 接受率更高、1.758 token/step 却 −40%。说明差距全在验证批效率，不在 draft 质量。
按 A 组的账修完后 2.74 token/step 对应约 116 tok/s，与 llama.cpp 实测位置吻合。

来源（对方 README 自述，已核实）：

### B1. Banded flash attention（主因）

Inkling 2 每头有一个 relative-position bias，原版当成 dense 每头张量来算。对方改成
`FLASH_ATTN_EXT_BANDED` 的 far 模式 + HIP WMMA 内核（`f9f34363` / `255dc789` / `4c4f6215`）。
本仓库对应物是 `src/vulkan/shaders/ink_attn_prefill.comp` 和 `src/inkling2/forward/device.rs` 的 prefill 层。

### B2. 专家 GEMM：根因是 **tile 太小**，不是反量化，也不是占用率

**三次假设、两次被自己证伪，最终定位（2026-11-26）**

**第一次（占用率）**：`gemmi_16` 用 40960 B 共享内存 → 每 CU 只能驻留 1 个工作组（12.5% 占用率）。
做成单缓冲变体（`gemmi_16_nb` 22528 B → 2 个；`gemmi_s_16_nb` 12544 B → 3 个，驱动实测值），
输出逐字节一致，但 prefill 只涨 **+5~10%**（pp2048: 913.3 → 1005.9）。
→ **占用率不是瓶颈。**

**第二次（反量化）**：怀疑 NVFP4→int8 的反量化链。把同一份专家权重量化成 F16（**3.56 倍字节**）走现有
float GEMM，在**固定 128 个工作组**（每专家一个 tile）、只变 tile 内位置数的条件下对比：

| 每 tile 位置数 | NVFP4（int8） | F16 | F16/int8 |
|---|---|---|---|
| 8 | **4.85 TFLOPS** | 4.89 | 1.01× |
| 16 | 12.53 | 14.21 | 1.13× |
| 32 | **27.69** | 25.42 | 0.92× |
| 64 | 21.84 | 20.67 | 0.95× |
| 96 | 25.90 | 26.18 | 1.01× |
| 128 | 29.08 | 29.72 | 1.02× |
| 256 | 56.15 | 57.46 | 1.02× |

两个结论：
1. **F16 ≈ int8（0.92–1.13×），反量化根本不是成本。NVFP4→F16 融合内核不值得写，option 1 作废。**
2. tile 位置数只在 **<32 时才有影响**（8 位置 4.85 → 32 位置 27.69，5.7 倍），≥32 就平了。
   内核本身在真实 tile 尺寸下能跑 22–29 TFLOPS，相对 FP16 峰值 61 TFLOPS 是 1/3 —— **不算差**。

**⚠️ 一个必须记住的坑**：这个基准第一次跑时我用了 `ne.min(8)` = 只有 8 个工作组，得出的
「吞吐与 tile 位置数成正比、8 位置 2.72 → 128 位置 21.24 TFLOPS」是**并行度**造成的假象，不是 tile 大小。
固定工作组数后曲线完全不同（8→32 才是陡升段）。**任何 GEMM 基准都必须固定网格，只变想测的那一维。**

**第三次（tile 大小 → 改 `--chunk`）**：`--chunk` 256 / 1024 / 4096 / 8192 在 pp4096 上是
857.9 / 868.7 / 848.3 / 873.5 tok/s —— **噪声内的差别**。原因查清了：`--chunk` 根本不是 tile 尺寸的控制器。

**根因链（已闭合并已兑现，2026-11-26）**

加了个 `STRATA_TILE_HIST=1` 的直方图（`device.rs` 的 `by_e` 分组处，env 门控），打真实 tile 分布：

```
tile hist: nt=256 k=8 tiles=100 | <=8 32~45  <=16 17~25  <=32 16~30  <=64 7~16  <=96 3~6  <=128 1~4
```

→ **平均每个 tile 只有 20.5 个位置**，约 75% ≤32，**约 40% ≤8**；`nt=256` 且**与 `--chunk` 无关**。

上限来自 `src/inkling2/forward/device.rs:47` 的 `pf_tokens()`：
**`STRATA_DS_PF_TOKENS`，单卡默认 256**（双卡 512，上限 2048）。

**✅ 已实测兑现**（pp 2048，`--reps 1`，同一轮）：

| 配置 | prefill | 相对默认 |
|---|---|---|
| 默认（PF=256） | 899.6 | — |
| PF=512 | 1126.9 | +25% |
| PF=1024 | 1252.0 | +39% |
| PF=2048 | 1351.0 | +50% |
| PF=1024 + `STRATA_VK_GEMM_NB` | 1392.4 | +55% |
| **PF=2048 + NB** | **1464.3** | **+63%** |

pp 4096：879.3 → 1144.0（PF=1024）→ 1189.4（PF=2048）。
**对 llama.cpp（3289 @ pp2048）的差距从 3.4× 缩到 2.25×。**

**✅ 默认值已改（2026-11-26）**：`pf_tokens()` 默认 256 → **1024**（`STRATA_DS_PF_TOKENS` 仍可覆盖，上限 2048）。
三档实测（`--reps 2`，同轮）：

| pp | 旧默认 256 | **新默认 1024** | prefill 增益 | decode（256 → 1024） |
|---|---|---|---|---|
| 512 | 1065.9 | **1290.4** | +21% | 84.4 → 83.6 |
| 2048 | 932.5 | **1283.2** | +38% | 82.2 → 82.3 |
| 4096 | 862.8 | **1165.4** | +35% | 78.4 → 76.5 |

**decode 无损**（±2% 噪声内）。对 llama.cpp 的差距：pp512 **3.10× → 2.56×**，pp2048 **3.53× → 2.56×**。
选 1024 而不是 2048 的原因：2048 在 pp4096 档 decode 从 61.1 掉到 57.2（prefill scratch 到 393 MB）；
1024 只花 197 MB 且 decode 无损，要更猛可以设 `STRATA_DS_PF_TOKENS=2048`。

数值验证：PF=256 / 1024 / 2048 / +NB 各生成 40 token，输出 **682 字节逐字节一致**（去时间戳后）。

`cargo test --release --lib`：156 通过，2 失败，**两个都是本机既有问题，与本次改动无关**：
- `sensenova_loop_mhc_cpu_matches_gpu`：`attn_prefill_64` 的 specialization 是**空列表**，需要 55808 B，
  本卡上限 49152 —— 空特化意味着我的改动影响不到它，是 AMD 设备的既有容量问题。
- `standalone_external_draft_model_spec_step_matches_greedy`：Windows `ERROR_USER_MAPPED_FILE`（打开已 mmap 的文件），平台问题。

注意：PF=2048 时 pp4096 的 decode 从 61.1 掉到 57.2（pp2048 档 66.9 → 68.0 正常），
可能是 prefill scratch 变大带来的副作用，默认值可以取 1024 作为折中（+39%，decode 无损）。

**目前的确定结论**：模型里专家的有效算力约 5.6 TFLOPS，而同一个内核在隔离环境下（tile≥32）能跑 22–29 TFLOPS，
差 4–5 倍。**低效不在 GEMM 内核本身，在于模型怎么驱动它**（实际产生什么 tile、启动多少次、之间的 barrier）。
下一步应该先**把模型里真实的 tile 尺寸分布打出来**（在 `by_e` 那段加一个 cnt 直方图），而不是继续猜。

已排除：`STRATA_VK_NO_COOP_I8=1`（退回 DP4A，pp2048 仅 583 tok/s，慢 1.6 倍）。

**根因已找到：共享内存把占用率锁死在 12.5%（2026-11-26）**

`src/vulkan/spv_smem.rs` 自带的断言给出精确值：

| kernel | 共享内存 | 48 KB 上限下每 CU 可驻留 | 占用率（256 线程/2048） |
|---|---|---|---|
| `gemmi_16`（BM=128 tile） | **40,960 B** | **1** | **12.5%** |
| `gemmi_s_16`（BM=32 tile） | 20,992 B | 2 | 25% |

`gemmi_16` 的 40 KB 构成（全部双缓冲）：xq 20 KB + wq 10 KB + 尺度/掩码 10 KB。
设备上限 49,152 B，只够放 1 个工作组，且**几乎没有余量**。

实测每行成本：`gemmi_16` = 1185 µs / 128 行 = **9.3 µs/行**；`gemmi_s_16` = 433 µs / 32 行 = **13.5 µs/行**。
→ 大 tile 每行反而更便宜，因为它把 NVFP4→int8 的反量化摊到 128 行（小 tile 只摊 32 行）。
所以不能靠改用小 tile 提占用率，**必须保住 128 行摊销的同时把共享内存压到 ≤24 KB 让 2 个工作组驻留**。

注意：这不是一个开关。现在 `gemmi.glsl` 是「把第 kb+1 步存进另一个缓冲，同时算第 kb 步，每步一次 barrier」，
改成单缓冲必须同时改 barrier 方案，否则会读到脏数据。属于 shader 级改动。

预估：占用率 1→2 个工作组若能让 GEMM 吞吐翻倍，专家 GEMM 2.24 s → 1.12 s，
prefill 913 → 约 **1330 tok/s**（1.46×）。若到 3-4 个工作组更好。

对照 llama.cpp 的做法：NVFP4 直接反量化成 **FP16 走 WMMA、按 96 token 分块**，省掉 int8 打包这一层。
两条路（压共享内存 vs 换 FP16 WMMA）可以分别试。

对方：NVFP4 按 96 token 分块、Q8_0/Q5_K 从 256 token 起走 FP16 WMMA，而不是 int8 MMQ；
gate_up 的 SiTU 和同专家 down_proj 在同一个 kernel 里出。
本仓库对应物：`prefill` 的 tile 列表 + `gemm_fs` / `gemmi_16` / `gemmi_s_16`（profiler 显示 prefill 里
`gemmi_s_16` 占 43%、`gemmi_16` 占 28%，合计 71%，是 prefill 的绝对大头）。

### B3. 每 token launch 8100 → 1215

Strata 实测约 1500 次 dispatch/token，这条已经接近，不是主要差距。

---

## C. 已排除的方向（留作结论，别重复做）

- **专家连续布局**：`tests/moe_layout.rs` 实测三种布局。相邻 ids 相对分散 ids 是 −0.8% ~ +2.3%（噪声内）；
  dtod gather 成连续 23.9 MB 再算 **−35%**。原因是每个工作组本来就在读连续 10.4 KB，同一时刻 GPU 只在
  一个专家的 3 MB 区域里顺读，8 个区域相邻与否对 HBM 无影响。上限 0。
- **rpw 调参**：dn 只有 768 个工作组（1 波），扫 rpw=1/2/3/6/12 全部落在噪声内，默认 3 最好。
- **单行 moe_gemv 带宽**：已经 51–58% 峰值（459–521 GB/s），不是 shader 能再抠的地方。
  「129 GB/s / HBM 14%」是整 token 平均（1.72 GB 专家权重 / 11.63 ms），不是 kernel 带宽。

---

## D. 长上下文（2026-11-26 实测：没有 bug，是二次项）

f16 KV，`--ctx` 足够，`--tg 4`：

| n（prefill 长度） | 实测耗时 | 速率 tok/s | 每翻倍耗时比 |
|---|---|---|---|
| 8,192 | 10.3 s | 795 | — |
| 16,384 | 23.3 s | 703 | 2.26 |
| 32,768 | 57.4 s | 571 | 2.46 |
| 65,536 | 183.2 s | 358 | **3.19** |

拟合 `T(n) = 0.830 ms/千token · n + 2.991e-8 · n²`（渐近线性速率 1205 tok/s）：

| n | 预测耗时 | 其中二次项（prefill 注意力）占比 |
|---|---|---|
| 131,072 | 10.4 min | 83% |
| **262,144** | **约 38 min** | **90%** |

→ 之前那次 262144 + `--kv q8` 跑 35 分钟没完，**不是 bug**：q8 的 prefill 还要再慢约 35%，总时长约 48 min。
对比 llama.cpp HIP 的 231,011 token prefill = **187 s**。所以长 prompt 的差距不是 3 倍，而是 **10–20 倍**，
主因是 prefill 注意力（二次项），不是 GEMM。

**已撤回的说法**：曾观察到 `--kv q8` 在 depth 16384 时 decode 掉到 2.2 tok/s（比 f16 的 48.6 慢 22 倍），
后续 4 次复跑（ctx 20480/32768、depth 14336/16384/17408）全部正常（46–50 tok/s），**不可复现，不作结论**。

quantized KV 的可复现代价只有 prefill：同深度下 q8 比 f16 慢约 35–40%（8192: 542 vs 797；16384: 439 vs 703），
decode 在 depth ≤ 16384 时与 f16 持平（46–54 vs 47–58）。

| 深度 | decode（f16） |
|---|---|
| 128 | 86.0 |
| 4096 | 79.5 |
| 8192 | 52.2 |
| 16384 | 48.6 |
| 32768 | 44.7 |
| 65536 | 35.0 |

## E. 不对称 KV 量化（2026-11-26 合并后已支持，未实测）

PR #84 已合入 `origin/main`（我们今天合并的那批），现在有：

```
--kv f16|q8|q4|q2|turbo4|turbo4-3|turbo4-2|turbo3|turbo2|turbo3-2
--k  f16|q8|q4|q2|turbo4|turbo3|turbo2        ← K 单独指定
--v  f16|q8|q4|q2|turbo4|turbo3|turbo2        ← V 单独指定
```

`turbo4-3` = K turbo4 + V turbo3。后端里 `kv_k_mode` / `kv_v_mode` 已是两个独立字段。

**Vulkan 明确拒绝 turbo**（`src/vulkan/mod.rs:375`："--kv turbo* is not ready on Vulkan yet;
use the CUDA backend or --kv q8/q4"）。所以本机（只有 Vulkan）能用的只有非 turbo 组合，例如
`--k q8 --v q4`。

**待做（零代码、纯测量）**：
1. `--k q8 --v q4` 在本机 Vulkan 上是否可用、长上下文 decode 提升多少（llama.cpp 用它跑 262144）。
2. 仓库新增了 `tests/vulkan_split_kv.rs`，可以直接跑。
3. 256k 长上下文 decode 实测（此前被中止，见 D 组）。

参考：Makdok 的 llama.cpp 用 `-ctk q8_0 -ctv q4_0` + 滑窗层保 F16 跑 262144，质量 ppl 6.2667 vs F16 6.2608。

---

## F. 复现命令

```bash
# 基线
rustingstrata.exe bench --gpu --backend vulkan --model <模型> --pp 512 --tg 128 --reps 2

# 专家布局（C 组结论）
STRATA_MODEL=<模型> cargo test --release --test moe_layout -- --ignored --nocapture

# 多行 moe_gemv 行数缩放（A3）
STRATA_MODEL=<模型> cargo test --release --test moe_batch -- --ignored --nocapture

# 逐 kernel 剖面（decode 要看 GRAPH，否则计数覆盖不到图内）
STRATA_VK_PROF=1 STRATA_VK_PROF_GRAPH=1 STRATA_VK_PROF_EVERY=8 rustingstrata.exe bench ...

# 投机测速
rustingstrata.exe bench ... --draft-model dspark-Inkling-2-Mini-F32.gguf --spec-draft-n-max 2
```

---

## G. 2026-11-26 晚间更新（v1.4.1 合并后）

### G1. `pf_tokens` 的结论被推翻并修正

原来记的「pf_tokens 256→1024 得 +21~38%」只对短 prompt 成立。实测 chunk 1024 vs 256（Vulkan，f16 KV）：

| pp | chunk 1024 | chunk 256 |
|---|---|---|
| 8,192 | **971.3** | 799.3 |
| 16,384 | 701.9 | 706.8（平） |
| 32,768 | 440.6 | **568.0** |
| 65,536 | 223.3 | **404.6** |

原因：chunk 的 prefill 注意力成本 = chunk × 位置。交叉点 ~16384。
**已修**：`forward.rs` 改成按位置自适应（<16384 用 1024，之后 256），提交 `ab25f01`。
自适应后：512→1296.5、2048→1281.4、8192→979.1、32768→568.9、65536→402.8。

### G2. 投机的判据换成「验证行成本」

v1.4.1 的 Vulkan 已有 BATCHED split-K（`gemmi_s`/`gemmi_s2`）；真正剩下的是 drafter 体积。
把 `convert_mtp_to_dspark.py` 加 `STRATA_DSPARK_Q8=1` 转出 Q8_0（322.2 MiB vs F32 1212.7 MiB），提交 `329ec3e`。

| 场景 | decode | 接受率 |
|---|---|---|
| 不开投机 | 84.3 | — |
| Q8 drafter, max=4 | **90.7** | 95.3% |
| Q8 drafter, max=8 | **91.8** | 91.7% |
| Q8 drafter, max=8，2048 token 不重复文本 | **29.3** | 21.2% |

**新判据**：一个被验证的行成本 ≈ **0.84 个解码 token**（llama.cpp 约 **0.2**）。
打平需要接受率 ≈80%，与 draft 长度无关。**差距是 4 倍的验证行成本，不是 draft 质量。**

### G3. v1.4.1 删掉了逐 kernel 剖面

`STRATA_VK_PROF` 的汇总只剩 `Drop for Inner`，`bench` 不析构拿不到；用 `generate` 也只记录到 3 次调用。
**上游的可用性回归**，报 issue 时值得带上。

### G4. B1（banded FA）的量级

由 pp 16384/32768/65536 的耗时（23.6 / 57.6 / 183.2 s）拟合，注意力约占 55–60%（64k）、约 82%（262k）。
262144 估计 25–35 分钟，llama.cpp 231k 是 187 s。**差距约 10 倍，是剩余最大的单项。**

### G5. 自适应 chunk 是**权宜**，不是修好（2026-11-26 追加）

llama.cpp 自己的实测方向和我们相反（Makdok README，52k–250k token 的 prompt）：
`-ub 1024` 比 512 快约 20%，`-ub 2048` 也不掉。**所以「长 prompt 必须用小 chunk」不是通用规律。**

算术上也说不通：整个 prompt 的注意力对数是 Σ c×p ≈ n²/2，**与 chunk 无关**；c 只影响效率。

已排除的两个假设（chunk=1024，pp 32768）：
- **ATTN_BUDGET 切片**：默认 439.6 vs 关闭 439.4 → 无关
- **显存压力**：ctx 32768 / 49152 / 65536 → 438.2 / 439.1 / 439.4 → 无关
- **并行度不足**：shader 的 `grid.x = ceil(t/BQ)`（`attn_prefill_64.comp:43`），chunk 越大块数越多 → 也排除

**结论：原因未知。** 现在的自适应 chunk 让长上下文 +80%（223 → 403 @65536），但它掩盖了一个未解释的 Strata 低效点。
llama.cpp 证明大 chunk 在长位置可以不掉——**找到这个原因比重写注意力内核更划算**，因为找到了就能全程用 1024，
两头的收益一起吃。下一个会话应该先查这个，而不是先动 banded FA。

### G6. 投机步的成本模型（2026-11-26 实测，v1.4.1 + Q8 drafter）

扫 draft 长度（bench 内置段落，reps 3）：

| max | decode | 接受率 | token/step | step ms |
|---|---|---|---|---|
| 1 | 57.2 | 100% | 2.00 | 35.0 |
| 2 | 71.4 | 100% | 3.00 | 42.0 |
| 4 | 89.2 | 95.3% | 4.81 | 53.9 |
| 8 | **101.6** | 91.7% | 8.34 | 82.1 |

拟合 **step ≈ 21.8 ms 固定 + 6.6 ms/行**。每行 6.6 ms = 单 token 12.2 ms 的 **0.54**，
**等于隔离微基准的 0.55** → 每行成本没问题，问题全在固定开销。

**固定开销的主体是 DSpark drafter 自己的前向**：同样接受率下，`--spec-type ngram-mod`（无 drafter）
93.2% → **126.6 tok/s**，比 DSpark 的 101.6 快 25%，差 **15.3 ms/step**。
drafter 权重 Q8 只 322 MB（带宽下限 0.65 ms）→ 23 倍偏差。

原因：`dspark.rs:312` 的 `draft()` 每层调约 4 次 host matvec（`matvec_rows_sets`/`matvec_rows`），
3 层 ≈ **12 次 host↔device 往返/step**；而且 norm/rope 是 host 代码（`rms_norm_w` / `ops::rope_neox`），
每次往返都要把 8×2304 f32 的激活下载回来再上传。1.3 ms × 12 ≈ 15.6 ms，与实测吻合。

**三条修法**（按工作量）：
1. 把 drafter 的 norm/rope/markov 也搬上 GPU，整段录成一个 graph → 12 次往返变 1 次。
   预期 drafter 15.3 → ~2 ms，DSpark 101.6 → **~120**。工作量：中高（4-8 h）。
2. 只把 norm/rope 上 GPU、matvec 之间不再回 host → 往返次数不变但每次数据量小。
   收益有限，因为往返的固定成本（submit+fence）才是主项。
3. 强制 drafter 走 host（不让它的 Mat 上 GPU）+ 并行 AVX2 matvec：191 MFLOP/step，
   16 线程估计 4-6 ms。需要加开关。**最便宜的验证路径**（1 h）。

**当前 Strata 的最优 decode（bench 内置段落，接受率 93%）**：
`--spec-type ngram-mod --spec-draft-n-max 8` → **126.6 tok/s**，不需要 drafter 文件。
但真实不重复文本上它是 80.7（对 81.2 基线，约等于无效）；DSpark 在同条件 29.3（更差）。
**投机的收益完全取决于接受率，而接受率取决于输出是否与上下文重合。**

### G7. B 路第一步：decode 的 ~220 次 `gemv_q` 是什么（代码定位，2026-11-26）

`gemvq2` 在 Vulkan 上是**真融合**的（`mod.rs:1346`，一次 `gemv_q` 覆盖两矩阵的行，条件：同 ty、同 cols、非 float_x）。
所以每个 layer-run 的启动是：

| # | 调用 | 输入 | 启动数 |
|---|---|---|---|
| 1 | `gemvq2(wq, gate)` | `inp(0)` | 1 |
| 2 | `gemvq(rel)` | `inp(0)` | 1 |
| 3 | `gemvq(sink)` | `inp(0)` | 1 |
| 4 | `gemvq2(wk, wv)` | `inp(0)` 或 `inp(1)/inp(2)` | 1 |
| 5 | `gemvq(wo)` | `att` | 1 |
| 6 | `gemvq(gate_inp)` | `hn` | 1 |

= 每 layer-run 约 6 次 → 48 个 layer-run ≈ **288/token**（v1.3.7 剖面实测 220，部分层跳过 conv 投影）。

**可合并点**：第 1–3 项和 `wk/wv` 里有 4 个都读**同一行** `inp(0)`（wq、gate、rel、sink），
一个 4 路分组内核能把 3 次启动压成 1 次。
**阻碍**：`gemvq2` 只处理「同类型 + 同 cols」，而 `rel`/`sink` 的行数小得多，
需要异构形状的分组内核——正是 llama.cpp README 里写的 "grouped Q8_0 products (also over other
activations of the same shape)"。

**预期**：`gemv_q` 占 decode 约 15%（1.7 / 11.6 ms）。砍掉 3/6 次启动 ≈ −0.85 ms → 84.3 → **约 92 tps**。
真实但到不了 100+；剩下的非 MoE 时间是注意力 21%、`ink_mix` 16%、`ctrl_out` 9%。

**前置条件**：上述百分比来自 v1.3.7 的剖面。v1.4.1 的 `STRATA_VK_PROF` 输出被上游删坏了
（见 G3），**动手前先恢复剖面**，否则无法验收。

**未完成**：四个矩阵的实际量化类型没确认（临时 gguf 解析在 metadata 数组上出错），
需要在 `device.rs` 加一行打印，或先修好剖面从 kernel spec 里读。

---

## H. 2026-11-27 情报扫描（两家上游 + fork）

### H1. llama.cpp 上游：三个关键 PR 全部合入，Makdok 分支没动

| PR | 状态 | 影响 |
|---|---|---|
| **#33063 ggml/CUDA+HIP: Flash Attention with indexed bias** | **已合** | HIP 上有了 Inkling 2 的 banded FA |
| **#32898 vulkan: FA compact bias for Inkling 2 Mini** | **已合** | **Vulkan 上也有了**——这正是 Makdok 分支缺失、导致它 Vulkan 只有 13 tok/s 的那个东西 |
| #33060 CUDA: fuse short conv / depth mix / loop controller / L2 clip | **已合** | launch 融合 |
| #33167 HIP: split-K F32 GEMM for untuned RDNA3 | open | 正打我们 7900 XTX |
| #33150 Inkling 2 在 HIP 上 `-np 2` 会重复吐字 | open bug | |
| #33062 nvfp4 pass-through | 仍 open | |
| #33116 Vulkan 五链融合 | 关闭未合 | |

`Makdok/llama.cpp-inkling2-amd` 的最后一次提交仍是 `64d6de3`（2026-11-23），**没有新东西**。

**结论：我们的「131.27 tok/s 基线」很可能已经过期。** 上游 main 现在比 Makdok 分支多三个性能 PR，
而且 Vulkan 路径补上了 FA bias。**必须用当前 main 重测一次基线**（Vulkan 和 HIP 各一次）。

顺带一个好消息：我们的本地模型是 `inkling2_loop` 架构名，正是当前 main 吃的格式，
**重测不需要再下 17 GB**。

### H2. RustingStrata 上游：3 个新提交 + 两个和我们直接相关的东西

- `2ff9c265` / `4352f08d`：vision 上 GPU（Qwen3.8 Flash-Next）
- `0cecb248` **ROADMAP.md 重写**：方向改为「Serving: vLLM 风格的 MoE 批处理」——**上游不再以单请求 decode 为主攻**
- **#129（open，作者 `hun`）+ `hun/RustingStrata` 的 `inkling-port` 分支**：
  「HIP 上跑 Inkling 2 + VRAM 专家池」。RX 9070 XT（gfx1201，16 GB，专家部分落 CPU）：
  **decode ~60 tok/s，prefill ~1650 tok/s @4096**。含：
  - HIP 侧用 `kp16` prefill attention、tiled controllers、`ink_attn_128`（默认开）
  - **单卡 prompt chunk 默认 2048 行**（`STRATA_DS_PF_TOKENS`）——和我们自适应的 1024→256 不同
  - `--fixed-experts` 下输出与 Vulkan 逐字节一致
  - 验证了 hiprtc 对 gfx1010/1030/1100/1151/1201 都能编
- **#125（open）**：few-row batched GEMM 做验证批（CUDA only）——仍未合
- **#102（open）**：hip 不认当前设备 — 和我今天修的 Windows 加载相关

**结论：`inkling-port` 是「HIP + Inkling 2」的现成实现**，比我判断的「没人做过」要好——有人做了，
而且今天还在活跃（最新提交 2026-11-27 10:35）。配合我今天修的 Windows HIP 加载，理论上可以在本机试。

### H3. 优先级（据以上重排）

| # | 事项 | 理由 | 预期 |
|---|---|---|---|
| **1** | **用 llama.cpp 当前 main 重测基线（Vulkan + HIP）** | 三个关键 PR 已合，基线可能全面过期；Vulkan 现在有 FA bias | 可能把「llama.cpp 只有 HIP 能跑」这个前提推翻 |
| **2** | 拉 `hun/inkling-port` 试 HIP | 唯一现成的 HIP Inkling 2 实现；我们已修好 Windows HIP 加载 | 未知，但 HIP 在 llama.cpp 上是 3301 vs Vulkan 122 |
| 3 | 查 `ink_mix`(120/token) + `rms_norm`(153/token) | 见 I 节 | 未量化 |
| 4 | `pf_tokens` 2048 vs 我们的自适应规则 | hun 那边用 2048，我们用 1024→256 | 对比即可 |
| 5 | 长上下文 chunk 效率缺口（G5）、banded FA（B1） | 上游 #32898/#33063 已给出参考实现 | 大 |

---

## I. 下一个大头：`ink_mix` 120 次/token + `rms_norm` 153 次/token

decode 剖面（`STRATA_NO_GRAPH=1`，见 G3/G7）：

| kernel | 占比 | 次数/token | 每次 |
|---|---|---|---|
| `ink_mix` | 14.4% | **120** | 18.9 µs |
| `rms_norm` | 4.5% | **153** | 4.7 µs |
| `ink_conv` | 2.6% | 192 | 2.1 µs |
| `ink_ctrl_out` | 7.5% | 48 | 24.8 µs |

`ink_mix` 120 次/token 意味着**每个 layer-run 2.5 次**，`rms_norm` 153 次 ≈ 3.2 次/layer-run。

**查法**：
1. 在 `device.rs` 的 decode 路径把每个 `ink_mix` / `rms_norm` 调用点标号打印（或用一个静态计数器），
   确认 120 和 153 具体由哪些调用组成；
2. 看哪些能用 `n_n` 已经存在的批量变体合并（`ink_mix_n`、`rms_norm_streams` 之类）；
3. 预期：这两个加起来 18.9%，若能把调用数砍一半而单次不变，收益约 9%（decode 84.3 → ~92）。

**注意**：`ink_mix` 单次 18.9 µs 不算小，本身可能也有效率问题（它就是那个「depth mix」，
llama.cpp 在 #33060 里把它和其它四条链融合成一个 kernel）。

### H1b. 重测结果（2026-11-27，本机，`llama-bench -p 512,2048 -n 128 -r 2`）

**上游 main 不能加载老架构文件**（`check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`），
而 Makdok 的分支不能加载新架构文件。所以两个引擎只能用各自支持的打包，**无法同文件对比**。

| 引擎 / 后端 | 模型文件 | pp512 | pp2048 | tg128 |
|---|---|---|---|---|
| **Makdok 分支 b12568 / HIP** | old（`inkling2`） | **3300.6** | **3289.3** | **92.5** |
| Makdok 分支 / Vulkan | old | 121.9 | 122.1 | 13.0 |
| 上游 main 2a8bf0f / HIP | mainline（`inkling2_loop`） | 1938.6 | 1904.2 | 59.5 |
| 上游 main 2a8bf0f / Vulkan | mainline | 1720.3 | 1706.5 | 55.4 |
| Strata v1.4.1+ / Vulkan | mainline | ~1343 | ~1282 | **84.3** |

**三条结论**：
1. **Makdok 的分支仍是 llama.cpp 系里最快的**：比当前 main 的 HIP 快 1.7×（prefill）和 1.55×（decode）。
   合进去的 #33060/#33063/#32898 没有补齐——Makdok 还有 main 没有的东西（小算子融合到 1215 launch、
   NVFP4 MoE 的 tile/grid 顺序等）。
2. **Vulkan 从 122 → 1720（14 倍）**，#32898 的效果是真的。对 Vulkan 用户来说 main 现在完全不同了。
3. **在 Vulkan 上 Strata 的 decode 仍赢**：84.3 vs 55.4（1.52×），而 prefill 输 1.28×（1343 vs 1720）。

**所以「131 tps 基线」不用改**——它来自 Makdok/HIP，仍然是最快的 llama.cpp。但基线表要补上
「main/Vulkan 1720+55」「main/HIP 1938+59」两行，并注明文件不同、不可直接跨引擎比。

### H2b. 最小验证结果：HIP 方向不值得全量合并（2026-11-27）

做了最小切片：`hun/inkling-port` 的移植提交 `d01ae4f hip: Inkling 2 on the ROCm backend`
（只改 `src/hip/mod.rs`，+126/−1；**它的父提交 `70ee521` 就在我们历史里，能干净 cherry-pick**）。
配合我们已有的 Windows HIP 加载修复（还要把 hiprtc 的库名也改成 `hiprtc0604.dll`），
**HIP 在 Windows 上首次真正跑起 Inkling 2**。

同树同文件对比（`--reps 3`）：

| 后端 | prefill pp512 | prefill pp2048 | decode |
|---|---|---|---|
| **HIP + 移植** | **1421.0**（+7%） | **1366.9**（+6%） | 72.1（**−15%**） |
| Vulkan | 1326.4 | 1288.6 | **84.9** |

**结论：prefill 略胜、decode 明显更差 → 不做全量合并。**

关键更正：hun 分支上「HIP 是自家 Vulkan 的 2 倍」（1121/75.8 vs 552/41.1）是**他们分支 Vulkan 偏弱**造成的
（v1.4.0 基线、没有我们的自适应 chunk），**不是 HIP 内核本身有 2 倍优势**。搬到我们的树上后优势消失。

另外：他们「HIP 默认用更快内核」的那个提交 `2305802` **不能单独搬**——依赖前面「VRAM 池/暂存」的基础设施
（`Gpu` 构造里多了 `side`/`marks`/`pinned`/`flags` 等字段）。要搬就得连池一起搬，而池是为「专家落 CPU」
设计的，对我们 17.6 GB 全驻留的场景没有意义。

**行动项关闭：HIP 路线不再投入。** decode 的问题在 `moe_gemv`(26%) / `ink_attn`(16%) / `ink_mix`(14%)，
不在后端选择上。

---

## J. 2026-11-27 收尾：单请求优化已到顶

单机使用的目标已定为「单请求最快」。这一节是最后一轮尝试的完整记录，**结论是所有可调旋钮都已试尽**。

### J1. decode 成本模型（两家的同一把尺子）

深度扫描（llama.cpp Makdok/HIP，6 个深度点，`--temp 0`，无投机）：

| 深度 | 268 | 1,528 | 4,019 | 7,744 | 9,307 | 21,211 |
|---|---|---|---|---|---|---|
| ms/token | 11.47 | 12.18 | 12.34 | 12.51 | 12.62 | 13.17 |

拟合 **`ms/token = 11.45 + 8.1e-5 × 深度`**；Strata 是 `11.7 + 2.58e-4 × 深度`。

| | 固定成本（深度 0） | 每 key 注意力 | 65k 处 |
|---|---|---|---|
| llama.cpp | **11.45 ms** | **8.1e-5 ms** | 16.7 ms → 60 tps |
| Strata | 11.7 ms | **2.58e-4 ms（3.2×）** | 28.5 ms → 35 tps |

**两个关键结论**：
1. **固定成本两家几乎一样（11.45 vs 11.7）**——「llama.cpp 靠 launch 融合领先」的猜测被否定。
2. **长上下文的差距 100% 是注意力斜率（3.2×）**，不是别的东西。

### J2. 那 11.45 ms 里 MoE 只占 25%

按 Strata 的可信剖面折算：

| 组成 | 时间 | 占比 |
|---|---|---|
| **MoE 专家流**（1.72 GB） | **2.9 ms** | 25% |
| 注意力（深度 512） | 1.8 ms | 16% |
| 220 次小 `gemv_q` | 1.7 ms | 15% |
| `ink_mix` | 1.6 ms | 14% |
| `ink_ctrl_out` + `ink_route` | 1.4 ms | 12% |
| `rms_norm` + `ink_conv` | 0.8 ms | 7% |

**读专家权重只花 25%，75% 在别处。** 理论天花板（非 MoE 趋零）= 1.72 GB / 460 GB/s = 3.7 ms ≈ 270 tps，两家共同。

### J3. 三项「改代码」的尝试，全部否决

| 项 | 做了什么 | 结果 |
|---|---|---|
| **LM head** | 写了 `INKLING2_HEAD_ROWS` 探针把 `output.weight` view 砍到 1/8 | 模型加载失败（`n_vocab` 一致性校验）；且上限只有 492 MB = **8%**。**否决** |
| **prefill tile** | 先在 Strata 测出 tile 曲线，再扫 llama.cpp 三个开关 | 默认已最优。**否决** |
| **launch 融合** | 读 `inkling2-fused.cu`（3106 行） | 该做的已做，剩下是零碎 op，本会话无法安全完成 |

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

**32 和 128 是甜点，48–64 是坑。** llama.cpp 的 96 token tile 正好落在 26.1 TFLOPS 上——**它已经坐在甜点上**，这是它三个 tile 开关全扫后默认最优的原因。
复跑：`cargo test --release --test prefill_tile_curve -- --ignored --nocapture`

### J4. llama.cpp 全部旋钮的扫描结果（这是「已到顶」的证据）

| 类别 | 试过 | 最优 | 结论 |
|---|---|---|---|
| draft 长度 | 3 / 5 / 8 | **5 → 131.1 tok/s** | 比官方推荐（3）快 3.3% |
| 投机类型 | dspark / ngram / 混合 | **dspark 单独** | 混合更差（117.8） |
| KV 量化 | f16 / q8 | 深上下文 q8（+8%），浅上下文 f16 | 交叉点 ~16k |
| MoE tile | `LDS1` / `TN96` / `MOE_F16` 各值 | **默认全优** | 每个替代都更慢 |
| 专家放置 | 全驻留 / `-ncmoe`+`--moe-cache-mib` | **全驻留** | 见 J5 |
| 思考长度 | `--reasoning-budget` / `reasoning_effort` | **`reasoning_effort: none`** | 见 J6 |

### J5. `--moe-cache-mib` 是灾难（已实测）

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

### J6. `ops864` 的三个 patch 对 Inkling 2 的适用性

来源：`ops864/inkling2-mini-8gb`（RTX 3070 8 GB，15.1 → 28–36 tok/s）。三个 patch 均未合入上游。

| patch | 内容 | 对我们 |
|---|---|---|
| `0001` scheduler：循环层 host 权重按 split 复制 | `-ub≥32` 时 compute buffer 涨 3 GB | 24 GB 有富余，**影响小** |
| `0002` MoE cache：循环专家只存一次（上游 #32744，open） | 缓存按「层+pass」作 key，存 3 份 | 我们全驻留不开 cache，**不适用** |
| `0003` reasoning budget：每次回复一个预算（上游 #32836） | 每次新 `<think>` 重置预算 | **前提错误，不适用**，见下 |

**0003 的真相**：Inkling 2 **不用 `<think>` 标签**，它的思考由 chat template 的 `reasoning_effort` 参数控制（0.0–0.99）。
实测：`reasoning_effort: none` → 438 token **自然结束**；`high` → 512 撞上限。
所以 `--reasoning-budget` 对它**完全无效**（没有标签可匹配），正确旋钮是 `reasoning_effort`。
我实现过 `INKLING2_REASONING_ONCE`（对 `<think>` 类模型是真修 bug），**已按要求回滚**。

### J7. 仓库调查：没有可用的「换算法」捷径

| 候选 | 能用吗 | 速度收益 |
|---|---|---|
| 上游 #33062 nvfp4 pass-through | 能 | **0**（是转换工具，+159/−20，无性能数字；价值在保真：官方权重本就是 NVFP4 原生） |
| `ericflo/inkling-2-mini-loom`（AMD Loom，3–6× 于 llama.cpp） | **不能**（Linux + `/dev/kfd` only） | 拿不到 |
| `hun/inkling-port`（Strata HIP + 专家池） | 已验证：搬到我们树后 **prefill +7%、decode −15%** | **负**，不做全量合并 |
| `ops864` 三个 patch | 见 J6 | 对我们 ~0 |

### J8. 最终状态

**单机单请求，llama.cpp (Makdok/HIP) 的最优配置**：

```bat
llama-server -m <old.gguf> -dev ROCm0 -ngl 99 -fa 1 -c 32768 -np 1 -b 2048 -ub 1024 --jinja ^
  -md dspark-Inkling-2-Mini-Q8_0_Old.gguf -ngld 99 ^
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-n-ubatch 512 ^
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
```

- **131.1 tok/s**（22,676 token 深度，接受率 61.9%）；无投机 89.4
- 深度 >16k 加 `-ctk q8_0 -ctv q8_0`（+8%）
- 请求里加 `chat_template_kwargs: {"reasoning_effort": "none"}` 控制思考长度
- 不要用混合投机、不要用 `--moe-cache-mib`、不要开 `-ncmoe`

**prefill 3266 tok/s**（MoE tile 三个维度全扫，默认最优）。

**再往上只能改 kernel 算法**（nvfp4 pass-through 是质量不是速度；Loom 的汇编内核在 Linux）。

### J9. 下一个会话如果还想推进

按潜在收益排，都超出「调参」范畴：

1. **Strata 的注意力斜率 3.2×**（J1）—— 长上下文唯一的大头，照 llama.cpp 的 banded FA 重写。目标：65k 处 35 → 60 tps。
2. **非 MoE 的 75%**（J2）—— 需要逐 kernel 优化，Strata 侧剖面已修好可用。
3. **llama.cpp 的 launch 融合**—— 在 3106 行现有实现上继续，需要读透 `inkling2.cpp`(1089 行) + `ggml-cuda.cu` 的融合框架。

**已封的方向（不要再试）**：专家连续布局、rpw、F16 替代 int8、`--moe-cache-mib`/`-ncmoe`、混合投机、MoE tile 开关、LM head、`--reasoning-budget` 对 Inkling 2、HIP 后端（Strata）、全量合并 `hun/inkling-port`。

### J10. `-b` / `-ub` 扫描（2026-11-27 补测，修正 J8 的配置）

这个维度之前完全没扫过——所有测试都固定了 `-b 2048 -ub 1024`。

**llama-bench 上看起来有 +25%**：

| `-b` | `-ub` | prefill pp2048 | decode |
|---|---|---|---|
| 2048 | 1024 | 3548.8 | 81.1 |
| 8192 | 2048 | 4036.1 | 89.3 |
| 8192 | 8192 | **4087.0** | 88.3 |

**但这是 llama-bench 的假象。** 三项验证：

1. **显存**：`-ub 8192` 的 compute buffer 从 355 → **3000 MiB**，预计占用 20,808 / 24,397 MiB，**余量只剩 15%**（`-ub 1024` 时是 29%）。
2. **`-ub 8192` 在真实长 prompt 下崩溃**：22,676 token 的 prefill 直接连接重置。**不可用。**
3. **server 上 `-b 8192 -ub 2048` 与默认持平**：79.52 / 75.15 对 81.73 / 74.43。

原因：`llama-bench -p 2048` 是一次性喂 2048 token，server 按请求分块，`-b`/`-ub` 的作用路径不同。

**带 drafter 时有小幅真收益**：

| 配置 | decode | 接受率 |
|---|---|---|
| `-b 2048 -ub 1024` | 134.87 | 61.9% |
| **`-b 8192 -ub 2048`** | **136.39** | **66.2%** |

**修正后的最优配置**（J8 的 `-b 2048 -ub 1024` 作废）：

```bat
llama-server -m <old.gguf> -dev ROCm0 -ngl 99 -fa 1 -c 32768 -np 1 -b 8192 -ub 2048 --jinja ^
  -md dspark-Inkling-2-Mini-Q8_0_Old.gguf -ngld 99 ^
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-n-ubatch 512 ^
  --backend-sampling --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
```

**136.39 tok/s**（原 131.1）。**不要用 `-ub 8192`**：compute buffer 3 GB，长 prompt 会崩。

**三条教训**：
1. `llama-bench` 和 `llama-server` 不可混比——差点把 4036 tok/s 当成真收益。
2. `-b`/`-ub` 这个维度因为一直用默认值而漏扫。
3. 显存余量是硬约束，15% 在长 prompt 下不够。


# The kanten2 prefill fusions and the upstream depth_mix float4, both measured (2026-12-03)

Two outside changes were checked against this branch. Neither is a gain, and the reasons are worth keeping
because they explain why this fork keeps failing to find prefill work in the places other forks find it.

## kanten2's five prefill commits: four are already here, the fifth is neutral

`kanten2/llama.cpp-inkling-rdna3` v0.2.0 to v0.2.3 is five commits on `src/models/inkling2.cpp`,
`ggml/src/ggml-cuda/ggml-cuda.cu`, `scale.cu` and `src/llama-model.cpp`. None of them apply with `git apply`
(this tree and that one have no common ancestor: both were re-imported from source archives), so each was read
and matched by hand against what this branch already does.

| commit | what it does | this branch |
| --- | --- | --- |
| `9abf37c3` | share the SWA residual input and its `rms_norm(cur)` across the three controllers | already there, at `inkling2.cpp` `inputs[j] = is_swa && j > 0 ? inputs[0] : mix_row(...)` |
| `95ed0cd1` | fuse the controller gates and the residual update into one launch | `ggml_cuda_ink2_match_gate`, a 12 node fusion (mask bit 4) |
| `af7d47f8` | batch the two controller projections with one `cublasSgemmStridedBatched` | the same two products are already inside `match_gate` |
| `1b4cbacf` | fuse the per head row clipping, multi block per row | `ggml_cuda_ink2_match_clip`, SQR to MUL in one launch (mask bit 1) |
| `50ae6665` | pack `wk` and `wv` of a sliding layer into one tensor, so prefill does one product instead of two | not present; ported and measured here |

The fifth was ported as `INKLING_PREFILL_KV=1` (pack in `llama-model.cpp`, a realigned `convolve` so it accepts a
non contiguous view, and a `kv_projection` view in `build_layer`). It runs and it is exact, but it does not pay:

| `-p` | without packing | with packing | first pair | second pair |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 3391.7 +- 88.6 | 3347.9 +- 95.8 | -1.3 % | |
| 2048 | 3906.6 +- 20.5 | 3843.8 +- 9.5 | -1.6 % | |
| 8192 | 3296.1 +- 7.0 | 3285.7 +- 10.2 | -0.3 % | |

Reversed order, same binary, `-r 3`: 3337.2 / 3856.6 / 3305.8 against 3347.9 / 3843.8 / 3285.7, so the whole
difference sits inside the run-to-run spread. The reason it cannot win here is in `inkling2.cpp` already: the K,
V and q side products of a layer share one launch ("the Q8_0 products of K, V and the q-side share one launch",
groups of products of several activations). Packing the weights removes a launch that is not there and adds a
strided half of a wider product. The patch was reverted.

## The upstream depth_mix float4 does not map onto this kernel

Upstream #33507 (`994cc45e`, 2026-12-03) vectorizes `depth_mix_f32` in `ggml/src/ggml-cuda/inkling2.cu` with
float4 loads and 192 threads, worth 5.9 % of tg128 on an RTX 5070 Ti. That kernel does not exist here: this
branch's depth mix is `ink2_depth_mix_f32` in `inkling2-fused.cu`, a different design that keeps every state
value in registers for the second pass (`CH = 9`, one thread owns 9 adjacent elements, bit identical to the
element loop by construction). The patch has no line in common with it.

The nearest equivalent was written and measured: `GGML_CUDA_INK2_MIX_REG=2` gives 12 elements to each of 192
threads, which makes every thread's slice 16 byte aligned, so the state loads become three float4 instead of
nine scalar loads. It is bit exact, verified with the built in comparator (2448 calls, 0 differing values under
`GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_CMP=mix`), and it is still slower:

| | repeat 1 | repeat 2 |
| --- | ---: | ---: |
| `GGML_CUDA_INK2_MIX_REG=1`, 9 elements over 256 threads | 87.65 | 90.37 |
| `GGML_CUDA_INK2_MIX_REG=2`, 12 elements over 192 threads | 86.58 | 89.59 |

About -1 %, consistently, on `tg128` at `-b 4096 -ub 512` with `-p 0`. Wider loads do not pay because the load
was never the limit: a warp already reads a contiguous 1152 byte run per state per pass, and the 12 element form
spends more registers (72 floats of state, plus the accumulator and the coefficients) on a kernel whose time is
the shared reduction, not the traffic. Reverted.

The lesson repeats what the fusion mask scan already said: on this branch the remaining decode time is compute
(24.5 % expert matmuls, 23.5 % q8_0 products) and the remaining prefill time at depth is the banded attention
(57.4 % of a 145k prompt). Neither of these two outside patches touches either.
