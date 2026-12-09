---
id: taller-tiles-amortize-activation-reads
name: Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM
category: gemm-gemv
secondary_categories:
  - moe
  - quant-weights
  - prefill-batching
summary: When a grouped expert GEMM or batched expert GEMV re-reads the token activations once per
  weight tile, compute more weight rows per activation load (256-row tiles on Hopper, two 16-row
  tiles per wave on MI325X) so activation traffic per weight row halves; the best grouped W4A16 rate
  on Hopper at large M is ~700 TF/s.
hardware:
  - H200 (sm_90a)
  - AMD Instinct MI325X (gfx942)
hardware_features:
  - wgmma RS mixed-input mainloop (CUTLASS SM90)
  - shared-memory activation tile
  - wave64 register accumulators
  - power-cap clocking
model_features:
  - MoE grouped expert GEMM with many tokens per expert (prefill, large-batch decode)
  - 384 routed experts top-6 (DeepSeek-V4.1-Flash)
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - mixed-input-rs-wgmma-mainloop
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - decode-once-rs-wgmma-expert-weights
  - dequant-to-smem-ss-wgmma
  - multi-token-gemv-weight-reuse
  - gemv-activation-smem-staging
  - l2-x-reread-model-skinny-gemm
  - activation-tma-multicast-cluster
  - swap-ab-mma-sync-tiny-token-tiles
  - prefill-gemm-power-throttling
  - per-weight-instruction-budget
  - amd-wvsplitk-gemv-decode-lessons
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200 grouped W4A16 MoE: T=753 519 -> 488 us (-6%), T=3012 1574 -> 1483 us (-6%); kept as
      (256,128) up to 4096 tokens and (128,256) above: 487 / 1485 / 2280 us"
  - project: muse-serving
    status: default
    date: unknown
    result: "H200 SXM 700 W: ~700 TF/s at ~512 rows per expert, at the best published Hopper W4A16 rate
      (Humming 685-699 TF/s)"
  - project: dsx
    status: default
    date: 2026-10-21
    result: "MI325X B=256 decode: routed experts 84.7 -> 60 ms per step (~3.7 TB/s); B=32 Lucebox KL
      0.081-0.083"
lineage:
  origin: Tile-shape choice to balance operand reuse is standard GEMM practice; the Muse kernel is
    NVIDIA CUTLASS's SM90 mixed-input GEMM (example 55) with a header overlay. The specific
    'activation re-reads per weight tile' budget and the R-tiles-per-wave GEMV are original to the
    project's Muse and dsx-amd sessions (from their own traffic accounting, no outside source
    cited).
  credit:
    - NVIDIA CUTLASS
    - Muse Dev 5 (the project team team)
    - Muse Dev B (serving)
    - dsx-amd session (project contributors)
    - inclusionAI / vllm-project (Humming, comparison)
    - Meta FBGEMM (comparison)
    - Neural Magic (Machete, comparison)
    - HazyResearch (ThunderKittens, comparison)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
    - https://github.com/inclusionAI/humming
    - https://github.com/inclusionAI/humming/tree/main/benchmarks/results/h200
    - https://github.com/pytorch/FBGEMM/pull/3710
---

## What it does

In a grouped expert GEMM each CTA (or wave) owns one tile of weight rows and loops over K, loading a slice of the
token activations at every k-step. Every weight tile that covers the same tokens loads the same activation slice
again. With low-bit weights the weight bytes are small, so this activation re-read can be the bigger stream: in the
Muse W4A16 MoE on H200, a 128 x 128 tile read 16 KB of activations per k-step (128 tokens x 64 k x 2 bytes) against
4.6 KB of packed weights, 3.5 to 1.

The fix is to compute more weight rows per activation load. A 256-row weight tile halves activation bytes per weight
row. On AMD, dsx-amd's batched-decode expert GEMV gives each wave two adjacent 16-row weight tiles and gathers each
token's activation fragments once for both.

## How it works

**Muse W4A16 MoE (CUTLASS SM90 mixed-input, H200).** The kernel is CUTLASS's RS wgmma mixed-input mainloop: packed
4-bit weights are the A operand converted in registers, BF16 activations are B in shared memory. Tile =
(weight rows, tokens). Moving from (128, 128) to (256, 128) keeps the activation tile the same and doubles the weight
rows that consume it, so B traffic per weight row halves. Above 4096 tokens the kernel switches to (128, 256), and a
(256, 256) tile at 16K tokens was pathological (43 ms) and is never selected.

Dev 5 found this lever by elimination. Same routing (T = 753, 1161 local routes), ncu: W13 / W2 at 128x128 ran
354 / 190 us. Time scaled with the number of decoded weight tiles (each weight tile is decoded once per token tile),
so per-weight mainloop work was the limit, with the weight side at ~1 TB/s of packed weights. Then:

1. 64-token tiles: 22% slower (more weight-tile decodes per token).
2. Scale loads cut from 8 to 2 LDS per 8 weights (a fragment has only 2 distinct scales, rows g and g+8): no change
   (T=753 519 vs 521 us), reverted.
3. TILE_M 256: -6% at T = 753 and T = 3012, kept.

**dsx-amd `vgemv_xr_impl<R>` (MI325X, batched decode).** One wave (64 lanes) owns R adjacent 16-row weight tiles of
an expert; lane `col = lane & 15` is a token column, `g8 = 8 * (lane >> 4)` picks the k-sub-slice. Per k-block the
wave loads each live token's quantized activation fragment and its scale once (`xq`, `xs` from the token's row
`J.rows[col]`), then runs the decode-and-dot for all R weight tiles into `f4 acc[R]`. A block is 4 waves = 64R rows;
blocks per job = ceil(n / 64R) x split. Jobs are built on the device (`J.dyn`: format, token count, weight and scale
offsets), and an expert with zero tokens returns early. The commit comment states the reason: "the activation
gathers - 16 token rows per k-block - cost more memory instructions than the 3-bit weights themselves". R = 2 shipped
as `vgemv_xr2`.

## Why it fits the hardware and the model

Low-bit weights make activations relatively expensive: at 4 bits a weight element is a quarter of a BF16 activation
element, so the operand with more bytes per k-step flips from weights to activations as soon as a tile covers more
than ~32 tokens. MoE at large batch or in prefill reaches that regime per expert (at B = 256 on DeepSeek-V4.1-Flash
~377 of 384 experts are read per layer, each with several tokens).

The limit on tile height is the accumulator register budget and, on Hopper, how many weight conversions can be
hidden behind queued wgmmas. The prior-art pass estimated that a 256-wide tile needs only ~8 dequantized weights per
clock per SM (~15-35% of the integer pipe), so at large M the issue slots for dequant are not the limit; conversion
latency, registers and the 700 W power cap are.

## Results

| Project | Setting | Before -> after |
|---|---|---|
| muse-kernel (H200, CUTLASS W4A16 MoE) | T = 753, TILE_M 128 -> 256 (128 tokens) | ~519 -> 488 us (-6%) |
| muse-kernel | T = 3012 | ~1574 -> 1483 us (-6%) |
| muse-kernel | final (256,128) to 4096 tokens, (128,256) above | 487 / 1485 / 2280 us at T = 753 / 3012 / 16K, rel err 3.8e-3 |
| dsx (MI325X, B = 256 batched decode) | one -> two 16-row tiles per wave (`vgemv_xr2`) | routed experts 84.7 -> 60 ms per step (~3.7 TB/s) |
| muse-serving (H200 SXM 700 W) | grouped NVFP4 expert GEMM at ~512 rows/expert | ~700 TF/s (71% of BF16 peak) |

The prior-art comparison for the ~700 TF/s figure: Humming INT4 W4A16 on H200 685-699 TF/s (M = 2048-16384,
N = K = 8192), cuBLAS FP16 640-692, vLLM Marlin 406-414, FBGEMM `bf16i4bf16_rowwise_batched` on H100 704 (BF16 scales)
/ 763 (FP32 scales), FlashInfer CUTLASS MXFP4 x BF16 ~245, SGLang Marlin MoE ~197 TF/s. Dense BF16 o_proj with
K = 1024 caps near ~630 TF/s (cuBLAS 633 in ThunderKittens Table 2); the blended dense estimate of ~696 matched the
measured 695. During that run cuBLAS clocked 1,545 MHz and the Muse kernel 1,725 MHz under the power cap.

The same pass summarized how the published kernels shape their tiles. Machete (dense) keeps weights as the wgmma A
operand converted in registers and activations in shared memory, with a cooperative schedule, stream-K, 128 x 256
tiles for M > 256 and 3 wgmmas in flight. TensorRT-LLM / FlashInfer's CUTLASS path dequantizes through a PRMT lookup
table, supports MXFP4 only and caps the FP4 tile at 128 x 128.

Rejected variants on the dsx-amd side, kept in code for experiments: `vgemv_xs` (activation slice staged in LDS: not
faster) and `vgemv_xp` (persistent blocks looping over the device job count: slower), switches `DSXA_XR`, `DSXA_XS`,
`DSXA_NOXP`.

## Tradeoffs and pitfalls

- Taller is not always better: (256, 256) at 16K tokens took 43 ms. Pick the tile per token range from measurement.
- At small T the Muse CUTLASS RS mainloop stayed at ~1 TB/s of packed weights whatever the tile; Step F's stop rule
  says further small-T gains need a different mainloop (a producer warpgroup decoding weights once into shared memory
  for several consumer warpgroups on SS wgmma, or split-K to raise per-expert parallelism). Full MoE at T = 753 was
  still 487 us against a ~108 us floor.
- Cheaper decode alone did nothing at small T in that kernel: first find which operand's traffic or which pipe is the
  limit, then change the tile.
- On AMD, a full-size grid of mostly empty device-built jobs left the launch bound by block dispatch (~1 TB/s); dsx
  loops a fixed grid over the real jobs' blocks instead.
- Power cap: at large M the GEMM is clock-limited by the 700 W cap; compare kernels at the clocks they actually reach.
- Copy-engine NVLink traffic beside a compute-bound GEMM had no published Hopper measurement; NCCL on SMs slows H100
  compute 2.3-7.25% on average (arXiv 2507.03114), and HazyResearch reports copy engines need ~256 MB chunks to
  saturate NVLink on H100 (Muse's were ~32 MB). Relevant if expert outputs move across GPUs during the GEMM.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [vllm-project/humming](<https://github.com/vllm-project/humming>) — [Citation 1](<https://github.com/inclusionAI/humming>), [Citation 2](<https://github.com/inclusionAI/humming/tree/main/benchmarks/results/h200>)
- [Performance Optimization: Optimized TileShape Configuration for bf16 and Mixed Formats (#3591)](<https://github.com/pytorch/FBGEMM/pull/3710>)

## Related techniques

- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<./dequant-to-smem-ss-wgmma.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Stage GEMV activations in shared memory vs reading them from global](<./gemv-activation-smem-staging.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<../hardware-os/prefill-gemm-power-throttling.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)

<!-- END GENERATED REFERENCES -->
