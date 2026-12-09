---
id: persistent-tma-mbarrier-ring-gemm-sm120
name: Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: A persistent-CTA GEMM for sm_120 in which thread 0 (no dedicated producer warp) issues
  swizzled TMA loads into a STAGES-deep mbarrier ring, warps read fragments with ldmatrix and run
  mma.sync (bf16, e4m3, block-scaled MXFP8), with four selectable mainloop pipelines including the
  nvjet-style one-barrier-per-stage loop copied from cuBLAS; about 140 autotuned tile configs reach
  cuBLAS parity on the RTX 5090.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - TMA cp.async.bulk.tensor 2D with SWIZZLE_64B/128B
  - mbarrier
  - ldmatrix
  - mma.sync m16n8k16 bf16 (HMMA)
  - mma.sync kind::f8f6f4 m16n8k32 (QMMA)
  - mma.sync kind::mxf8f6f4.block_scale (QMMA.SF)
  - 96 MB L2
model_features:
  - dense projection shapes qkv / o / gate_up / down (hidden 4096 intermediate 12288; hidden 5120
    intermediate 17408)
models:
  - Qwen3.5-9B
  - Qwen3.6-27B
bottleneck: compute
related:
  - per-tensor-fp8-via-block-scaled-mma
  - mbarrier-ring-protocol
  - opaque-pins-and-warp-uniform-indices
  - cupti-dump-vendor-runtime-kernels
  - stream-k-and-tile-stealing
  - swap-ab-mma-sync-tiny-token-tiles
  - producer-warp-load-ownership
  - cublaslt-offline-algorithm-search
  - fixed-clock-ncu-replay-timing
  - sass-listing-and-cubin-patching
  - early-smem-stage-release
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "Geomean vs exhaustive-best cuBLAS over 48 cases each: bf16 0.985x (up to +7% at M =
      512-2048 with stream-K, 4-8% behind at decode); MXFP8 1.001x (up to +17% at mid M, worst -7%).
      MXFP8 9b.gate_up M=8192 at 2.0 GHz: 470 -> 526 TFLOP/s through the ladder, then parity"
lineage:
  origin: The mainloop structure converged with cuBLAS's runtime-generated nvjet sm_120 kernels (2-3
    stage TMA ring, one CTA barrier per stage, ldmatrix then MMA bursts, 255 registers, 8 warps of
    64x64), which the agent disassembled locally after the project team allowed disassembling NVIDIA
    library cubins on the machine. CUTLASS's sm_120 kernels were named as the reference in the
    project brief. Everything else (the four MODEs, the thread-0 producer choice, opaque()) is
    original to sass-gemm.
  credit:
    - NVIDIA cuBLAS team (nvjet kernels)
    - NVIDIA CUTLASS
    - sass-gemm session (project contributors)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
---

## What it does

The sass-gemm study asked whether a hand-written GEMM on consumer Blackwell could match cuBLAS (whose sm_120
kernels are the runtime-generated "nvjet" family), and whether dropping to SASS would beat PTX. The answer was a
PTX-level kernel at parity with cuBLAS's exhaustive-search best, and no SASS-only win. The kernel computes
`Y[M,N] = X[M,K] . W[N,K]^T` with FP32 accumulation and BF16 output, for BF16, per-tensor FP8 (e4m3) and MXFP8
(e4m3 with UE8M0 per-32 scales).

## How it works

**Loads.** TMA moves X and W tiles into a ring of STAGES shared-memory slots guarded by mbarriers, using 64B or 128B
swizzle with one swizzle atom per row so `ldmatrix` reads are conflict-free. For MXFP8 the UE8M0 scale tiles are
also loaded by 2D TMA, directly from cuBLASLt's 128x4-tiled scale layout, so the same scale tensors feed both
libraries. There is no dedicated producer warp: thread 0 issues the TMA (or, in MODE 1, the last warp to release a
slot). The reason is register allocation: 9 warps get allocated as if they were 12, which caps each thread at 168
registers, and the big MXFP8 tiles need up to 254.

**Compute.** WM x WN warps read A and B fragments with `ldmatrix` and issue `mma.sync`: bf16 m16n8k16 (HMMA), e4m3
m16n8k32 (QMMA), or block-scaled mxf8f6f4 m16n8k32 (QMMA.SF).

**Persistence and order.** CTAs loop over output tiles in grouped order (group_m tile-rows share each W column
block, which keeps W in L2), and TMA loads for the next tile start while the warps run the current tile's
epilogue. The epilogue transposes quads with shuffles and writes 16-byte stores.

**Mainloop modes** (selectable per config):

| MODE | Pipeline | Use |
|---|---|---|
| 1 | Per-warp pipeline. Fragments for k-step s+1 load while s's MMAs issue; a warp releases a slot once it has issued all its ldmatrix; the last warp to release a slot refills it at once. No CTA barrier, so warps may drift up to STAGES apart. | some shapes' best |
| 2 | Per stage, every warp loads all its fragments to registers, CTA barrier, thread 0 refills, MMAs run from registers | |
| 3 | In-stage software pipeline (fragments s+1 load during s's MMAs), CTA barrier at stage end, thread-0 refill. This is the cuBLAS nvjet sm_120 structure. | some shapes' best |
| 4 | Like 3 without fragment double-buffering: each k-step loads its fragments right before its MMAs. Fewest registers; lets ptxas fit 192x256 MXFP8 tiles in 254 registers without spills. | large warp tiles |

Producer state (ring phase and slot) lives in shared memory, not registers.

**Work split and configs.** Optional split-K over gridDim.y (FP32 partials reduced by a second kernel), stream-K
(equal contiguous (tile, k-stage) ranges per CTA with a cross-CTA fix-up), and swap-AB for small M, where W rows
take the MMA's M side and tokens its N side. About 140 tile configs (for example `256x128x64B s3 4x2`,
`128x256`, `192x256` MXFP8) are autotuned per shape. Correctness is checked against cuBLAS (rel L2 < 5e-3); BF16
results are bit-identical to cuBLAS's.

## Why it fits the hardware and the model

sm_120 has TMA and mbarriers like Hopper but no wgmma or tcgen05, so the tensor cores are fed by warp-level
`mma.sync` from registers. That makes the register budget the main constraint and is why the producer is one
thread rather than a warp and why MODE 4 exists. TMA swizzle removes the bank-conflict work that a `cp.async`
kernel would need. The 96 MB L2 rewards the grouped tile order. At decode sizes (M = 1-16) the shapes are
bandwidth-bound and swap-AB or 16-row tiles with split-K reach 89-97% (bf16) and 80-96% (MXFP8) of the
1.68 TB/s DRAM read rate (REPORT.md per-shape tables, M = 1 and 16).

## Results

RTX 5090, cold timing at default clocks, cuBLAS best = exhaustive cuBLASLt search winner re-timed in the same
interleaved rounds.

| Precision | Geomean ours / cuBLAS | Cases | Notes |
|---|---:|---:|---|
| bf16 | 0.985x | 48 | ahead at M = 512-2048 (up to +7%, stream-K); 4-8% behind at decode |
| MXFP8 | 1.001x | 48 | ahead at mid M (up to +17%); worst -7%; min 0.931x, max 1.173x |
| per-tensor FP8 | 0.678x | 24 | instruction choice; see [per-tensor-fp8-via-block-scaled-mma](per-tensor-fp8-via-block-scaled-mma.md) |

The decode deficit comes from fixed per-launch overhead (TMA ramp-up and tail, about 1 us on a ~20 us transfer),
not bandwidth: for example 9b.o M=1 ran 22.5 us against cuBLAS's 21.4 us at 89% of DRAM bandwidth.

The ladder for MXFP8 9b.gate_up M=8192 at a locked 2.0 GHz:

| Step | TFLOP/s |
|---|---:|
| first working kernel | 470 (cuBLAS 570) |
| nvjet-style stage barrier (MODE 3) | ~470 |
| lean hot loop: compile-time instrumentation, precomputed ldmatrix offsets, constant scale selectors | 472 |
| `opaque()` against rematerialization (registers 225 -> 174, loop 40% shorter) | 526 |
| stream-K and larger tiles at default clocks | parity |

The biggest single step was not the pipeline structure but stopping ptxas from rematerializing loop-invariant
per-lane offsets inside the mainloop (~55 instructions per stage), fixed with an `asm volatile` mov barrier.

The SASS phase found nothing more: BF16 256x128 at M=8192 already ran at 99.9% of HMMA peak at fixed clock,
editing QMMA/HMMA stall counts (11 -> 1-8) changed nothing (MMA accumulator dependencies are interlocked), and a
verified mutation search on the MXFP8 hot blocks found one variant at -0.9% at fixed clock that was not measurably
different at default clock.

## Tradeoffs and pitfalls

- The pipeline structure alone (copying nvjet) gave nothing until the code-generation defect was fixed. Read the
  SASS of the mainloop before tuning the pipeline.
- A dedicated producer warp costs registers on sm_120 because of the 9-warps-allocated-as-12 rule.
- Swizzle and TMA box sizes must match the ldmatrix addressing exactly; rows are one swizzle atom here.
- SASS tooling traps found on the way: basalt missed a real hazard (moving a uniform-register read one slot earlier
  gave an illegal address with 0 reported errors), so every SASS edit needs a bit-exact GPU gate. Several mutation
  candidates passed basalt and failed bit-exactness.
- Decode M is better served by a GEMV-style kernel or swap-AB tiles; the persistent ring's fixed ramp cost shows at
  ~20 us kernels.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)

## Related techniques

- [Per-tensor FP8 GEMM through the full-rate block-scaled MMA with unit scales](<./per-tensor-fp8-via-block-scaled-mma.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<../low-level-gpu/opaque-pins-and-warp-uniform-indices.md>)
- [Disassemble vendor runtime-generated kernels via CUPTI module dump](<../low-level-gpu/cupti-dump-vendor-runtime-kernels.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<../low-level-gpu/producer-warp-load-ownership.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [SASS control-field listing and in-place cubin patching](<../low-level-gpu/sass-listing-and-cubin-patching.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<./early-smem-stage-release.md>)

<!-- END GENERATED REFERENCES -->
