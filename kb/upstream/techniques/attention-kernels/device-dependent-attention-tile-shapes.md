---
id: device-dependent-attention-tile-shapes
name: Flash-attention tile shapes as template parameters chosen by shared memory per block
category: attention-kernels
secondary_categories:
  - serving-system
summary: Compile the prompt flash-attention kernel for several (query tiles per block, keys per
  tile) shapes and let the host pick by compute capability and GQA group size, so 227 KB parts
  (H100, H200, B200, B300) run longer key tiles than the 99 KB RTX 50-series; on an H100 groups of 4
  went 123 -> 158 TFLOPS and groups of 6 97 -> 168.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - 227 KB vs 99 KB shared memory per block
  - mma.sync BF16 tensor cores
  - MFMA on gfx942
model_features:
  - head dim 256
  - GQA groups of 4 and 6 query heads per KV head
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: compute
related:
  - fa3-intra-warpgroup-pipelining-pingpong
  - fa4-tcgen05-attention-tmem
  - query-in-registers-mma-fragments
  - gqa-shared-flash-prefill-mma-sync
  - amd-mfma-attention-transposed-scores
  - attention-kv-pipeline-stage-tuning
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "H100 bench-attn: g4 123 -> 158 TFLOPS, g6 97 -> 168; 64k-token prompt TTFT 9B 4.9 -> 3.9 s,
      27B 12.7 -> 11.3 s. B200 (7b23cca, 4,096 tokens after 28,672): g4 147 -> 218, g6 172 -> 226;
      9B 64k TTFT 2.86 -> 2.30 s. RTX 5090 queries-in-registers shape (8daac7a): g4 128 -> 141, g6
      107 -> 115."
lineage:
  origin: Original to pocket-engine (project contributors sessions); no external source is cited in
    the commits or the session transcript. Picking a compiled tile config per device is standard
    practice in FlashAttention and CUTLASS (tile_size.h-style heuristics), but this shape table and
    its measurements are ours.
  credit:
    - the project team
    - Claude (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine's portable prompt (prefill) attention kernel was first written for an RTX 5090, which allows 99 KB
of shared memory per block. H100, H200, B200 and B300 allow 227 KB. A single tile shape sized for 99 KB leaves
those parts running short key tiles with little reuse of each loaded query tile. Making the shape a template
parameter and choosing it at load time lets each device run the largest tiles it can hold.

## How it works

The kernel is named `attn_group*_g<G>_t<NT>_k<BN>`: G query heads per KV head (the GQA group: 4 for most Qwen3.5
sizes, 6 for others), NT query tiles of 16 tokens per block, and BN keys per tile. Several instantiations are
compiled into the binary. `fa_shape(g, arch, fp8)` in `src/model.rs` picks one per model at load:

| device (compute capability) | G | query tiles | keys per tile | notes |
|---|---|---:|---:|---|
| Hopper, B200, B300 (90, 100, 103) | 4 | 2 | 64 | 227 KB |
| Hopper, B200, B300 | 6 | 2 | 32 | two query tiles instead of longer keys |
| others with a bf16 cache (RTX 50) | 4 | 2 | 32 | queries held in registers (`qreg`) |
| others with a bf16 cache | 6 | 1 | 32 | `qreg` |
| fallback (99 KB, FP8 cache) | any | 8 / G (1 for G = 6) | 16 | 8 warps of queries |
| AMD gfx942 (arch 94 under HIP) | 4, 6 | 2 | 32 | `attn_mfma` on matrix cores |

`bench-attn --shape NT,BN,s` runs any compiled shape on any device, which is how each row was chosen: try the
compiled shapes on the real part, keep the fastest that fits.

On Hopper and B200 this portable kernel was later replaced by the wgmma and tcgen05 kernels (see
[fa3-intra-warpgroup-pipelining-pingpong](<./fa3-intra-warpgroup-pipelining-pingpong.md>) and [fa4-tcgen05-attention-tmem](<./fa4-tcgen05-attention-tmem.md>)); the shape table still serves the
fallback paths (`POCKET_NO_WS=1`) and the RTX and AMD paths.

## Why it fits the hardware and the model

Head dim 256 makes each key or value row 512 bytes in BF16, so a 64-key tile of K plus V is 64 KB per stage.
Two stages and a query tile fit in 227 KB but not in 99 KB. Longer key tiles amortize the per-tile softmax
bookkeeping and barriers over more MMAs, and more query tiles per block reuse each loaded K/V tile more times.
For groups of 6, two query tiles beat longer keys because six heads already make the query side large.

## Results

| commit | device | measurement | before -> after |
|---|---|---|---|
| [revision omitted] (2026-10-13) | H100 | bench-attn kernel, g4 / g6 | 123 -> 158 / 97 -> 168 TFLOPS |
| [revision omitted] | H100 | first token for a 64k-token prompt | 9B 4.9 -> 3.9 s; 27B 12.7 -> 11.3 s |
| 7b23cca (2026-10-13) | B200 | bench-attn, 4,096 tokens after 28,672 cached, g4 / g6 | 147 -> 218 / 172 -> 226 TFLOPS |
| 7b23cca | B200 | 9B 64k-token prompt TTFT | 2.86 -> 2.30 s; short prompts unchanged |
| 8daac7a (2026-10-13) | RTX 5090 | bench-attn, queries in registers with 32-key tiles, g4 / g6 | 128 -> 141 / 107 -> 115 TFLOPS |
| 8daac7a | RTX 5090 | 9B 64k-token prompt TTFT | 7.05 -> 6.87 s |
| 8daac7a | RTX 5090 | single-buffered variant (FlashAttention 2's layout for head size 256 on 99 KB), 64-key tiles | spills, 105 TFLOPS (slower; kept only for bench-attn --shape) |

## Tradeoffs and pitfalls

- More compiled instantiations mean longer builds and a larger binary; only shapes that won on some device are
  kept.
- The B200 entry was missed at first: [revision omitted] matched only arch 90, so the B200 ran the 99 KB shape until
  7b23cca added 100 and 103. Key the table on the shared-memory limit (or list every datacenter arch), not on
  "is Hopper".
- The RTX `qreg` shapes apply only to a bf16 cache; an E4M3 cache falls back to the 16-key shape.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<./amd-mfma-attention-transposed-scores.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)

<!-- END GENERATED REFERENCES -->
