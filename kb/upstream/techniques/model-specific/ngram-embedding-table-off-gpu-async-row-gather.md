---
id: ngram-embedding-table-off-gpu-async-row-gather
name: N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather
  overlapping layer 0
category: model-specific
secondary_categories:
  - offload-memory
  - cpu-kernels
summary: Keep a huge hashed n-gram embedding table (DeepSeek-V4.1 Engram 196B params, Qwen4 PLE
  20.48B, Qwen3.8-Flash-Next PLE 51.2B) in host RAM or on NVMe and, because its rows depend only on
  token ids, hash and gather the few rows a token needs on CPU helper threads while the GPU runs the
  embedding and layer 0; dsx cut the Engram gather from 6.2 to 0.6 ms per token, and q4x serves 41
  GB of BF16 PLE for 0.08 ms per step with 0 GB of VRAM.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K + 128 GB DDR4-3200 (~42.4 GB/s)
  - NVMe SSD
  - 8x V100-SXM2-32GB + 2x Xeon Gold 6248 / 754 GB RAM
  - AMD MI325X host (157 GiB RAM)
hardware_features:
  - mmap + Linux page cache
  - madvise MADV_RANDOM / MADV_WILLNEED / MADV_POPULATE_READ
  - pinned host staging + async H2D on a side stream
  - mapped host flag for cross-stream completion
  - CPU thread pinning
model_features:
  - Engram hashed n-gram tables at DeepSeek-V4.1 layers 1 and 14 (2 x 384M rows, ~48 rows of 264 B
    per token)
  - "per-layer n-gram embedding (PLE) at 0-based layer 1: 8 bigram + 8 trigram hash heads"
  - row ids are a pure function of token ids
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - persistent-pinned-engram-gather-threads
  - engram-prefill-chunk-dedup-and-prefetch
  - ple-gate-and-dilated-conv-on-gpu
  - background-page-cache-prewarm-mmapped-tables
  - pinned-staging-for-per-token-h2d-inputs
  - spinning-threads-own-physical-core
  - ple-conv-history-rewind-by-recompute
  - hugepage-pinned-host-arena
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: decode Engram gather 6.2 -> 0.6 ms per token on 2x RTX 3090 (plain threads instead of rayon,
      overlapping layer 0); prefill per-chunk dedup 3x fewer reads
  - project: q4x
    status: default
    date: 2026-12-03
    result: 41 GB BF16 table at 0 GB VRAM; once page-cached 0.08 ms (M=1) / 0.15 ms (M=8) per step,
      under 0.7% of a 22.5 ms step; 0/256 hash mismatches vs BF16 teacher
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 50.7 GiB Q8_0 table in RAM; PLE stage at T=5 1.735 -> 0.089 ms with page prewarm; after
      prewarm T=1 0.078 ms, T=5 0.126 ms on the test machine
  - project: volta
    status: default
    date: 2026-10-21
    result: step setup 5-12 ms -> 1.5 ms on 8x V100; with CUDA graphs 128 sessions 108.6 -> 97 ms per step
  - project: other:strata
    status: default
    date: unknown
    result: Qwen3.8-Flash-Next 28.8 GB n-gram table on SSD, a few rows per token read with O_DIRECT by
      default; startup probe warns under 15K rows/s
lineage:
  origin: The row-gather-off-GPU pattern is original to dsx (project contributors, the tested revision
    on 2026-10-17, no outside source cited); q4x and qfnx ported dsx's engram_gather.rs. Off-GPU
    Engram storage is also the convention in vLLM (pinned host + UVA), SGLang (host table),
    llama.cpp (CPU tensor override), DeepInfer, ds4 and Project Maya (SSD); the Engram and PLE
    architectures are DeepSeek's and Qwen's.
  credit:
    - project contributors (dsx)
    - DeepSeek (Engram)
    - Qwen team (PLE)
    - vLLM authors (engram.py)
    - DeepSeek DeepInfer (engram.py)
    - Niko1221 / @coldniko (Strata ple/ngram reference)
    - Maxrio9 / CallitaCrushes (basalt async PLE staging)
    - satellitedown (qwengine)
    - antirez (ds4)
    - mw00 / @PeasantSmith (Project Maya)
    - alesha-pro
    - Unsloth (PLE quantization study, IQ4_NL Engram)
  confidence: high
  source_urls:
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/antirez/ds4
    - https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/models/v4_modules/engram.py
    - https://github.com/mw00/project-maya
    - https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/common/engram.py
    - https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw
    - https://huggingface.co/roboalchemist/DeepSeek-V4.1-Flash-1017-MXFP4-Engram
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://raw.githubusercontent.com/Maxrio9/basalt/qwen4-nvfp4-gb10/src/models/qwen4exp/kernels/q80_vhead.cu
    - https://unsloth.ai/docs/models/qwen4.md
---

## What it does

Some recent models add a giant lookup table indexed by hashed n-grams of the input tokens. DeepSeek-V4.1 calls it
Engram (196B parameters at layers 1 and 14); Qwen4-35B-A3B and Qwen3.8-Flash-Next call it a per-layer n-gram
embedding, PLE (20.48B and 51.2B parameters, at 0-based layer 1). The table is a large fraction of the model (36%
of Qwen4's weights) but each token reads only a few kilobytes of it. It does not fit in VRAM next to the network,
and it does not need to: the rows a token needs are known as soon as the token id is known, before any layer runs.

So the table stays in host RAM (or on NVMe through the page cache), and CPU helper threads hash the n-grams and
gather the rows while the GPU runs the token embedding and layer 0. The gathered rows go up over PCIe through a
pinned buffer and are ready by the time the first layer that uses them starts. Done right, the table costs zero
VRAM and close to zero step time.

## How it works

**Sizes per model.**

| model | table | layout | rows read per token | bytes per token |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash Engram | 196B params; 203 GB FP8 + E8M0 (official), IQ4_NL in dsx-t16 GGUF | 2 tables x 384M rows | ~48 (24 per layer, layers 1 and 14) | ~25 KB (264 B rows) |
| Qwen4-35B-A3B PLE | 20.48B params, 40.96 GB BF16 | 128 shards of `[1,250,028, 128]` | 16 (8 bigram + 8 trigram heads) | 4 KB (16 x 128 BF16) |
| Qwen3.8-Flash-Next PLE | 51.2B params, 95.4 GiB BF16, 50.66 GiB Q8_0 | 128 shards of `[2,500,012, 160]` (320,001,536 rows) | 16 | 2,720 B as Q8_0 (170 B rows) |

**Hash (Qwen PLE, from qfnx `ple.rs` / QFN_SPEC).** `ctx = [current, t-1, t-2]`; a missing predecessor or an EOS cuts
that position and every older one to EOS (the current token is never cut), matching Transformers'
`_shift_right_ignore_eos`. With three per-layer I64 multipliers, `m2 = c0*M0 ^ c1*M1` and `m3 = m2 ^ c2*M2` in
wrapping u64 arithmetic; heads 0-7 use `m2`, heads 8-15 `m3`; `row = offset[h] + m % vocab[h]`, with 16 prime-sized
head vocabularies of about 20M rows (Flash-Next). The 16 rows are concatenated in head order into one vector
(2,048 or 2,560 wide). The GPU then runs the PLE post-ops (key/value projections, gates, a dilated causal depthwise
conv with position history) in VRAM.

**Gather pipeline (decode).**

1. As soon as the next token is known (sampled, or the speculative drafts are known), the host computes its hashes.
2. A persistent, zero-spawn worker (q4x `PlePrefetcher`, modelled on dsx `engram_gather.rs`) receives the row ids
   over a channel and copies the rows from the mmapped table into a pinned staging buffer. Workers are plain OS
   threads pinned to cores away from the spinning CPU-expert pool (qfnx pins them to E-cores).
3. An async H2D copy on a side stream uploads the rows; in q4x a mapped host u32 flag signalled from the side
   stream tells the main stream the PLE upload is done.
4. Meanwhile GPU0 runs the embedding and layer 0 (about 260 us in q4x); layer 1 consumes the rows.

q4x v0.1.4 (87423ef) closed one more gap: a trace showed GPU0 100% idle for 288 us between the drafter and
`hc_expand` while the CPU synchronously gathered `embed_tokens` rows and the layer-1 PLE. The fix keeps
`embed_tokens` (1.02 GB) resident in VRAM, launches the verify graph immediately, uploads PLE on a side stream during
layer 0, and unpacks Q8 PLE rows on the GPU (`ple_q8_to_f32`); projected saving 220-260 us per step.

**Prefill.** dsx deduplicates rows across each prefill chunk (3x fewer reads) and uses 32 gather threads
(517e64f); see [engram-prefill-chunk-dedup-and-prefetch](<./engram-prefill-chunk-dedup-and-prefetch.md>).

**Keeping pages hot.** The table is mmapped, and a cold page fault on a 4 KB page to fetch a 256 B row is the
dominant cost until the table is resident. The projects attack it differently:

- q4x opens the shards with `MADV_RANDOM` so scattered 256 B reads do not trigger readahead, and issues
  `MADV_WILLNEED` per gathered row (`Q4X_PLE_WILLNEED`, on by default).
- qfnx prewarms the whole table with reader threads pinned round-robin to E-cores (`prewarm_on`, optional mlock)
  so decode never takes a first-touch fault.
- volta calls `madvise(MADV_POPULATE_READ = 22)` over the table mapping in a background thread while the GPUs load
  (Linux 5.14+), which fills page tables without per-row faults.
- dsx on the MI325X host, where the 203 GB tables exceed 157 GiB of RAM, reads them from NVMe through the page cache
  and starts each token's reads the moment it is sampled; layer 1, the first Engram layer, runs only about 0.1 ms
  later, so the reads have to be issued that early.
- Strata keeps Qwen3.8-Flash-Next's 28.8 GB n-gram table on SSD and reads a few rows per token with O_DIRECT by
  default (`--ple-io direct|ram|mmap`, `STRATA_PLE_AUTO_MMAP`); a startup probe warns below 15K rows/s but never
  switches mode by itself.

**Decode of the stored format.** volta decodes FP8 E4M3 x E8M0 rows through two static 256-entry lookup tables
(`fp8_e4m3_to_f32`, `e8m0_to_f32`), then rounds to BF16; the reference's per-value `powi` took about 15 us per row.

## Why it fits the hardware and the model

The key model property is that row ids depend only on token ids, never on activations, so the lookup can start
before the layers run and overlap them completely. The per-token working set is tiny (4-25 KB), which a PCIe link
moves in microseconds, while the table itself (41-203 GB) would take most or all of a 24 GB card. Host DDR4 at
~42 GB/s and a page cache are more than fast enough for 16-48 random rows per token, provided the pages are
resident. On hosts with less RAM than the table, NVMe random reads of a few dozen small rows per token are still
feasible, which is how ds4, Project Maya and Strata run it.

## Results

| project | hardware | measurement | result |
|---|---|---|---|
| dsx | 2x RTX 3090, i7-12700K | Engram gather per decode token, rayon -> plain helper threads overlapping layer 0 ([revision omitted]) | 6.2 -> 0.6 ms |
| dsx | same | prefill row reads with per-chunk dedup (517e64f) | 3x fewer reads |
| q4x | 2x RTX 3090, 128 GB DDR4 | PLE per step once page-cached | 0.08 ms (M = 1), 0.15 ms (M = 8 verify), < 0.7% of a 22.5 ms step |
| q4x | same | before page-cache warm-up (cold NVMe pages) | 0.54 ms per token at M = 1, 2.03 ms per step at M = 8 |
| q4x | | hash parity vs BF16 teacher | 0 / 256 mismatches |
| q4x | | async layer-1 staging + resident embed table (87423ef) | projected -220 to -260 us per step |
| qfnx | 2x RTX 3090 (the test machine) | PLE stage at T = 5 with E-core prewarm | 1.735 -> 0.089 ms |
| qfnx | same | PLE per step after prewarm | 0.078 ms (T = 1), 0.126 ms (T = 5) |
| volta | 8x V100, 2x Xeon 6248 | step setup with `MADV_POPULATE_READ` + LUT decode | 5-12 ms -> 1.5 ms; with CUDA graphs, 128 sessions 108.6 -> 97 ms per step |

Quality of storing the table in fewer bits (relevant to the RAM budget):

| table | format | measured effect | source |
|---|---|---|---|
| Qwen4 PLE | BF16 / Q8 / Q5_1 / IQ4_NL | relative RMSE 0 / 0.0053 / 0.0377 / 0.0758; KLD 0.0319 / 0.0325 / 0.0321 / 0.0334 on UD-Q4_K_XL | Unsloth |
| Qwen4 PLE | Q8_0 | about +0.001 KL | q4x |
| V4.1 Engram | MXFP4 | tables 2 x 91.6 -> 2 x 48.6 GiB, ~12% relative RMS error | roboalchemist |
| V4.1 Engram | turned off | code PPL 1.909 -> 4.16 | LibertAIDAI |

## Tradeoffs and pitfalls

- **Thread pools collide with spinning workers.** dsx's first version gathered through rayon, whose pool shared
  cores with the spinning CPU-expert threads; plain threads on their own cores took the gather from 6.2 to 0.6 ms.
  volta found the opposite failure: 8 GPU threads gathering at once through rayon's shared pool were slower than
  each GPU's thread gathering serially, since an in-RAM row costs about 1 us.
- **Cold faults dominate.** Until the mmapped table is resident, each row is a page fault (q4x: 2.03 ms per M = 8
  step cold vs 0.15 ms warm). Prewarm, populate or lock the table, and use `MADV_RANDOM` so readahead does not
  thrash.
- **Hash exactness.** Positions after an EOS hash wrong unless the EOS window cut matches `_shift_right_ignore_eos`
  exactly. Transformers uses a signed I64 remainder; qfnx's unsigned remainder is equal only because all products
  stay below 2^63 for that checkpoint. Shard padding to 128 changes physical extent only, never the hash modulus.
- **Off-by-one layer id.** `ple_layer_ids = [2]` in the config is 1-based; the tensors live under `layers.1` and
  are consumed by 0-based layer 1. Reading it as 0-based puts PLE in the wrong layer.
- **CPU contention.** Gather threads take cores the CPU experts could use; pin them away from the expert pool.
- **RAM budget.** BF16 Qwen4 PLE needs ~42 GB (a 128 GB host); 64 GB hosts need the Q8_0 variant. qfnx's Q8_0
  Flash-Next table uses 50.7 GiB of a 128 GB budget. volta's FP8 Engram needs about 400 GB of host RAM; hosts with less would need a quantized table (4-bit, about
  100 GB, not measured in volta).
- **Speculation.** The PLE dilated conv keeps a short position history that must be rolled back on draft
  rejection (see [ple-conv-history-rewind-by-recompute](<../speculative/ple-conv-history-rewind-by-recompute.md>)).
- Image positions are excluded from Engram lookups in dsx.
- volta's original design proposed GPU UVA reads of pinned host memory (vLLM's approach); its 2026-10-24 run verified
  that `cuMemHostRegister` of 1 GiB works even with a 64 KiB `RLIMIT_MEMLOCK`, but the shipped path gathers on the host.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [antirez/ds4](<https://github.com/antirez/ds4>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/models/v4_modules/engram.py>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/common/engram.py>)
- [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](<https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw>)
- [roboalchemist/DeepSeek-V4.1-Flash-1017-MXFP4-Engram](<https://huggingface.co/roboalchemist/DeepSeek-V4.1-Flash-1017-MXFP4-Engram>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [aktor-lab/basalt](<https://raw.githubusercontent.com/Maxrio9/basalt/qwen4-nvfp4-gb10/src/models/qwen4exp/kernels/q80_vhead.cu>)
- [Qwen4 35B-A3B: How to Run Locally](<https://unsloth.ai/docs/models/qwen4.md>)

## Related techniques

- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<./persistent-pinned-engram-gather-threads.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<./engram-prefill-chunk-dedup-and-prefetch.md>)
- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<./ple-gate-and-dilated-conv-on-gpu.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<../offload-memory/pinned-staging-for-per-token-h2d-inputs.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<../cpu-kernels/spinning-threads-own-physical-core.md>)
- [PLE conv history rewind by recompute for speculative rollback](<../speculative/ple-conv-history-rewind-by-recompute.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)

<!-- END GENERATED REFERENCES -->
