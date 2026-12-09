---
id: multi-token-gemv-weight-reuse
name: Multi-token GEMV that reads each weight once for all verify tokens
category: gemm-gemv
secondary_categories:
  - speculative
  - model-specific
summary: For speculative-verify and draft batches of 2-16 tokens, apply every weight read to all T
  tokens inside one GEMV (and stage the tokens' activations once per CTA in shared memory, or share
  them across several rows per warp), instead of looping one-token GEMVs or re-reading activations
  per row.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - RTX 2080 Ti (sm_75)
  - AMD RDNA4 (gfx12, HIP)
hardware_features:
  - __dp4a
  - BF16 mma.sync
  - INT8 mma.sync m16n8k32
  - shared-memory activation staging
  - bank-conflict-free 16-byte smem loads
  - __launch_bounds__
model_features:
  - MTP / DSpark / DFlash verify windows of T tokens
  - hyper-connections (hc = 4)
  - Gated DeltaNet in_proj a/b
  - sparse-attention (QSA) indexer
  - MoE router + shared-expert gate
  - Q8_0 dense projections
  - VRAM-resident routed experts in a verify window
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next (177B, 512 experts top-10)
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - verify-on-multitoken-decode-kernels
  - verify-rows-in-weight-bound-regime
  - int8-mma-small-batch-verify-gemm
  - small-n-bf16-mma-gemv
  - q8-0-planar-dp4a-gemv
  - verify-pass-expert-gemv-tuning
  - hyper-connection-fusion
  - low-rank-hyper-connection-tensor-core-kernels
  - dspark-builtin-block-draft-layers
  - batch-invariant-gemm-numerics
  - exact-spec-batch-invariant-verify
  - cuda-graphs-per-verify-width
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "5090 16-layer integration (with other dense changes): decode T=1 3.40 -> 3.19 ms, verify
      T=5 6.50 -> 5.92 ms, draft x4 1.81 -> 1.52 ms; hc+gdn T=5 111.2 -> 97.1 us; route+shared T=5
      41.7 -> 31.1 us"
  - project: dsx
    status: opt-in
    date: 2026-11-24
    result: on one-token decode shapes gemv_q8r4 ran 0.45-0.85x the speed of gemv_q8r (9be924f), so it
      stays off without DSpark; verify-pass gain not measured separately
  - project: q4x
    status: superseded
    date: 2026-12-04
    result: draft time 2.47 -> 1.99-2.13 ms, RTX 3090; later replaced by INT8 mma.sync Q8R kernels
  - project: other:strata
    status: opt-in
    date: 2026-10-12
    result: bitwise identical to the default kernels; RTX 2080 Ti gate/up kernel -11/-20/-22/-23% at T =
      1-4, decode +1.1% on a 131K layer split; Q2_0 down 0.78x in the micro-bench but ~10% slower in
      a 2080 Ti 131K decode, so off for CUDA down (checkout at 2af30ccaa)
lineage:
  origin: "A standard batched-GEMV idea; in the project's projects it was written independently in q4x
    (Stage-B agent), qfnx (ported from q4x by the dense agent, building on dsx bench/hc_fuse.cu and
    q4x's 3090 layer bench), dsx (gemv_q8r4, enabled for verify by an outside contributor's DSpark
    PR #33), and seen in Strata's EXPDEC kernels (first committed by imanu on 2026-10-12, RDNA4
    versions from bsorensen110's PRs 3259/3264, repo maintained by Niko1221)."
  credit:
    - the project team and agents (q4x, qfnx, dsx)
    - "Christian Butterweck (butterwecksolutions, dsx PR #33 DSpark)"
    - imanu (Strata EXPDEC)
    - bsorensen110 (Strata RDNA4 kernels)
    - Niko1221 / @coldniko and Strata contributors
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Speculative decoding verifies T draft tokens (typically 2-16) in one target forward pass. In the weight-bound
decode regime, a pass's cost is the weight bytes it reads. If each small projection runs as T separate one-token
GEMVs, or as one GEMV that re-reads activations per output row, the verify pays up to T times the bytes of a
single-token step and most of the speculative gain disappears. A multi-token GEMV reads each weight once, keeps all
T tokens' activations close (registers or shared memory), and applies every weight to all of them. Time then grows
slowly with T, which is what makes a 5-token verify cheap.

## How it works

The common structure: one warp (or lane group) owns a few output rows, streams that row's weights once, and for
each weight chunk loops over the T tokens, accumulating `acc[t][row]` in registers. What differs between projects
is where the activations come from and how many rows share them.

**qfnx BF16 "rows" GEMV** (dense.cuh). Small, sensitive projections stay BF16 and are computed for all verify
tokens per weight read, specialised for K = 2560 (`QFN_D`): hyper-connection down (320 x 10240) and up
(10240 x 320), the router (512 x 2560), GDN `in_proj_a` and `in_proj_b` (48 x 2560 each, fused as `dual`), the QSA
indexer (640 x 2560), and a fused router + shared-expert gate (`aux1`). There is a generic version and an MMA version
for T = 2..8, and the outputs are bit-identical to T = 1 for every T. Each HC site is two launches (down + inject,
up + mix). The same kernels serve the indexer qk and the route at T >= 2. The Q8_0 dense path got a matching "rows"
family (1-4 matrices per launch), using `__dp4a` at T = 1 and 9..16 and INT8 `mma.m16n8k32` at T = 2..8, with
deterministic split-K for out_proj/o_proj at T >= 2.

**q4x Q8_0 dp4a GEMV with staged activations** (gemv.cuh, [revision omitted]). The CTA cooperatively loads the INT8
activations and their scales for all M = 8 or 16 tokens into shared memory once; each warp then streams Q8_0
weight rows and does `__dp4a` against every token's activation vector. Before this, small-M verify re-read
activations from L2 for every row.

**dsx gemv_q8r4** (dsx.cu). The base `gemv_q8r` already loops over T tokens per weight chunk, but at one row per
warp its x reads are T times the weight bytes (the 129K-row head took 3.4 ms for 5 rows). `gemv_q8r4` gives each
warp 4 rows: it loads 16 int8 weights per row per lane with one 16-byte `__ldg`, dequantizes them with the row's
FP16 block scale, and each token's x float4 loads are shared across the 4 rows. It is chosen when
`kname == gemv_q8r && t > 1 && n % 16 == 0 && q8r4`, and `q8r4` defaults to on only when a DSpark draft model is
loaded, because it changes the summation order and prefill chunks without `--dspark` keep main's numerics.

**Strata EXPDEC** (iq_kernels.cu). For VRAM-resident routed experts in a verify window, each expert group's
entries (the window rows that picked it) are staged in shared memory 4 at a time, in a layout where a call's 8
q8_1 words are two bank-conflict-free 16-byte loads (the block's halves in separate planes) and the FP16 block scale
is pre-converted to float. Each lane computes R rows (`STRATA_EXPDEC_R`, `_DR`), a block takes `rb` rows
(`STRATA_EXPDEC_RB`, sized to keep `STRATA_EXPDEC_MINBLK` = 800 blocks), IQ3 codebooks are staged in shared memory
too, and `__launch_bounds__(256, STRATA_EXPDEC_MINB)` keeps 4 blocks per SM. The default kernel had re-read each
entry's 36-byte q8_1 block with 9 scattered 4-byte loads; at a 131K decode on a 2080 Ti that made an extra window
entry cost about 60% of a whole expert (~1.6 us against ~2.6 us per expert).

## Why it fits the hardware and the model

The trick needs a weight-bound regime: on a 3090 or 5090 at T <= 16 the tensor or dp4a math for T tokens is small
next to streaming the weights, so applying each weight to more tokens is nearly free until the accumulators or the
math catch up. It pays most on the model's small projections, because there launch and activation traffic are a
large share of the cost: Qwen3.8-Flash-Next's hyper-connections (hc = 4) and GDN gates, DeepSeek-V4.1's Q8_0 dense
layers and huge head, and MoE experts in a verify window, where several window tokens hit the same expert.

## Results

| Project | Hardware | Measurement | Result |
|---|---|---|---|
| qfnx | RTX 5090 | HC down + inject, T = 1 vs T = 5 | 7.9 us (844 GB/s) vs 12.3 us (540 GB/s): 5x the tokens for 1.56x the time |
| qfnx | RTX 5090 | hc+gdn site, T = 5 | 111.2 -> 97.1 us |
| qfnx | RTX 5090 | route + shared, T = 5 | 41.7 -> 31.1 us; T = 1 26.0 -> 20.5 us |
| qfnx | RTX 3090 transcript | hc+gdn + hc+qsa, verify | 10.31 -> 8.97 ms; route 1.95 -> 1.40 ms; ~2.5-3.0 ms projected off a 5-token verify |
| qfnx | RTX 5090, 16-layer local bench | integration of rows GEMVs with other dense changes | decode T = 1 3.40 -> 3.19 ms, draft x4 1.81 -> 1.52 ms, verify T = 5 6.50 -> 5.92 ms |
| q4x | RTX 3090 | Q8_0 dp4a GEMV with smem-staged M = 8/16 activations | draft time 2.47 -> 1.99-2.13 ms |
| dsx | RTX 3090 | gemv_q8r4 on one-token decode shapes | 0.45-0.85x the speed of gemv_q8r (slower); unused until DSpark |
| dsx | RTX 3090 | DSpark with q8r4 on | part of DSpark's +7.0% on code; not isolated |
| Strata | RTX 2080 Ti | EXPDEC gate/up kernel, T = 1/2/3/4 | 1.60 / 2.58 / 3.51 / 4.16 -> 1.42 / 2.07 / 2.75 / 3.20 ms (-11 / -20 / -22 / -23%); decode +1.1% on a 131K layer split |
| Strata | RTX 2080 Ti, 131K decode | EXPDEC Q2_0 down | 0.78x time in the micro-bench, ~10% slower end to end |

## Tradeoffs and pitfalls

- **Keep numerics batch-invariant where you need it.** qfnx's rows kernels are bit-identical to T = 1 for every T,
  which keeps verify exact against the one-token path. dsx's q8r4 changes the summation order, so it is gated on
  DSpark to leave prefill numerics unchanged. Strata's EXPDEC reproduces the default kernel's reduction tree lane for
  lane and is bitwise identical across 10 format pairs x T 1-4 x 2 window shapes on 2 cards.
- **A multi-token kernel can lose at T = 1.** gemv_q8r4 was 0.45-0.85x of gemv_q8r on single-token shapes, so
  dispatch by T.
- **Micro-bench wins can lose end to end.** EXPDEC's Q2_0 down was 0.78x in isolation and 10% slower in the real
  131K decode on a 2080 Ti, so it stays off for CUDA down and out of the sm_86 default set.
- **Remove hidden fences.** qfnx dropped a per-block `__threadfence_system` in the route kernel at T >= 2, worth about
  10 us per layer on the 3090.
- **Fused sites are architecture-specific.** qfnx's fused HC site at T = 1 was dropped because it was slower on
  sm_86; the choice of path is arch- and T-aware (`route_auto`, `shared_expert_auto`, `gemv_q8`).
- **Later kernels superseded the dp4a version.** In q4x the staged-dp4a GEMV gave way to INT8 mma.sync Q8R kernels
  (see [int8-mma-small-batch-verify-gemm](int8-mma-small-batch-verify-gemm.md)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Speculative verify through multi-token decode kernels with a cost gate](<../speculative/verify-on-multitoken-decode-kernels.md>)
- [Spend spare weight-bound step capacity on verify rows](<../speculative/verify-rows-in-weight-bound-regime.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<../model-specific/low-rank-hyper-connection-tensor-core-kernels.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)

<!-- END GENERATED REFERENCES -->
