---
id: bulk-reduce-topk-combine
name: TMA bulk-reduce top-k combine
category: moe
secondary_categories:
  - launch-fusion
  - numerics
summary: Combine the top-k expert outputs of a fused MoE by having each CTA's GEMM2 epilogue add its
  router-scaled rows into the output with one cp.reduce.async.bulk .add (or 4-wide
  red.global.add.v4.f32) instead of hundreds of thousands of scalar atomics or a grid barrier plus a
  finalize kernel; costs bitwise reproducibility.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.reduce.async.bulk.global.shared::cta.bulk_group.add (TMA reduce, sm_90)
  - red.global.add.v4.f32 (vector red, sm_90)
  - PDL
model_features:
  - MoE top-k combine (top-8 on the Muse board)
  - router weights applied before the sum
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - fused-moe-combine-finalize
  - last-arriver-fused-moe-finalize
  - bulk-async-reduce-split-k
  - cooperative-finalize-grid-barrier
  - deterministic-fixed-order-reductions
  - deepgemm-masked-grouped-gemm-topk-slots
  - monomoe-weight-major-persistent-moe
  - split-i-fused-moe
  - persistent-two-phase-single-launch-moe
  - fixed-reference-max-atomic-split-merge
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-26
    result: "Unmeasured. Audit priced the prize at ~4-6 us on bs1 MoE (+2-3% board); probe kill line:
      NORED arm must be >= 2 us faster than sub_fused"
lineage:
  origin: FlashInfer's SM90 CuTe-DSL fused MoE (use_fused_finalize=True) fuses the router-scaled
    scatter-reduce into GEMM2 with cp.reduce.async.bulk.add. The Muse team's audit independently
    found that its own one-kernel MoE fusions lost to scalar reduction drain and listed bulk and
    vector reductions as never-used Hopper features.
  credit:
    - FlashInfer contributors (fused_moe cute_dsl SM90)
    - Muse kernel team independent reviewer (explained-cost audit, 2026-10-26)
    - MonoMoE authors (FP32 stripe-counter alternative)
  confidence: high
  source_urls:
    - https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cute_dsl_fused_moe_bf16.html
    - https://github.com/flashinfer-ai/flashinfer
---

## What it does

A MoE layer ends with a combine: each token's output is the router-weighted sum of its k expert outputs. In a
grouped or fused MoE kernel, different CTAs own different (expert, row block) pieces, so the sum crosses CTAs. The
usual ways to do it are a grid-wide barrier followed by a finalize kernel that sums k slots per token, or scalar
atomic adds from every CTA into the output. Both cost a lot at batch 1, where the whole MoE is ~20-30 us.

The technique lets each CTA's GEMM2 epilogue push its router-scaled output rows into the output in one bulk
operation: TMA's `cp.reduce.async.bulk ... .add` performs the add in L2 for a whole shared-memory tile, or
`red.global.add.v4.f32` adds four floats per instruction. No combine kernel runs and no CTA waits for the grid.

## How it works

FlashInfer's SM90 CuTe-DSL fused MoE does it as follows (default `use_fused_finalize=True`):

- GEMM2's epilogue scales each row by its token's router weight, stages the tile in shared memory, and issues a TMA
  bulk reduce-add of the tile into the BF16 output tensor at the token's row. The add happens in the output dtype.
- The output must start at zero (zero it in the kernel prologue, before the first add) or the first route must store
  instead of add.
- With `use_fused_finalize=False` it runs a deterministic FP32 fixed-order sum in an extra kernel instead.
- Kernels launch with PDL, so each prologue overlaps the previous kernel's tail.

The Muse audit wrote out the two Hopper primitives as replacements for scalar atomics:

- `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32`: one bulk add of a CTA's 16 KB y partial, done in
  L2 (PTX 9.7.10.28.4.2, sm_90).
- `red.global.add.v4.f32`: four times fewer reduction operations ("vector types require sm_90").

Its probe design: add a timing-only NORED arm to the fused kernel that skips the y adds, plus CTA stamps from the
last CTA's exit to the finalize start. If NORED at bs1 comes in at ~22.5 us or less, the reduction was the blocker and
the bulk-reduce version is worth building; if NORED is not at least 2 us faster than the fused kernel, kill the idea.
The planned redesign (H1) also cuts each CTA's items into 2-4 I-slices so slice s+1's W13 streams while slice s's W2
partial computes.

## Why it fits the hardware and the model

At batch 1 the MoE output is tiny (one token x hidden), but a fused kernel that splits work across ~128 CTAs makes
each output element the target of many partial sums. Scalar atomics serialize in L2: the Muse `sub_fused` attempt
issued 128 x 4096 = ~524K scalar float atomics, and the cluster variant `fz` drained ~540K scalar `red.add`s in
~6.9 us before the finalize could read. A bulk reduce turns a CTA's whole partial into one L2-side operation, and
the v4 form cuts instruction count 4x. Both need sm_90.

It helps only where the combine is on the critical path: small batch, fused one-launch MoE. At large batch the GEMMs
dominate and a separate finalize is cheap.

## Results

Nothing was measured; the idea stayed on the Muse kernel team's list.

| Item | Number | Conditions |
|---|---|---|
| Leader bs1 MoE vs ours | ~18 us vs 27.8 us in-layer | H200, Muse kernel challenge MoE board |
| Our structure with no math, warm weights | ~19.1 us | same |
| `sub_fused` (scalar atomicAdd on y, last-CTA finalize) | x0.972 of baseline | bs1; no stamps of the drain |
| `fz` CL=2/4 (cluster K-split, scalar red.add) | x0.92 / x0.80 | ~540K scalar atomics drain ~6.9 us; DSMEM exchange 2.7 us; post-stream W2 4.3 us |
| Estimated prize from bulk reduction | ~4-6 us at bs1 MoE, +2-3% board | audit estimate |
| Warm-L2 weights ceiling | < 2 us | so prefetch is settled for bs1 |

The same audit measured a read-only toy for the persistent decode layer: 11 phases cost 14.6 us more than one
pass (3 phases 1.1 us), and the persistent version with grid-wide barriers lost 13.5 us that it could not explain.
Its suggested fix for the decode layer is the same family: wait on the matching chunk of the previous phase rather
than a grid barrier, drop zero-byte phases, and fold each norm into a per-token scale applied at the end of the next
kernel.

## Tradeoffs and pitfalls

- **Not bitwise reproducible.** The order of bulk adds depends on CTA timing. In BF16 each route adds one rounding:
  with top-8, each output element takes 8 BF16 adds. A judge or test that requires bitwise equality across runs
  rules it out; the Muse gate checked against a tolerance, so it was allowed if 8 roundings stay inside it.
- **BF16 vs FP32 accumulation.** FlashInfer's fused finalize accumulates in the output dtype (BF16). If the 8
  BF16 roundings fail the tolerance, adding into an FP32 buffer with the `.f32` form (the one the Muse audit named)
  keeps FP32 accumulation but needs a final cast pass.
- **Fallback that still avoids a grid barrier:** MonoMoE's approach, `atomicAdd` into an FP32 buffer plus a
  per-column-stripe arrival counter so only that stripe's writer waits and casts to BF16.
- **Zero the output first,** or make the first route store; doing it in the prologue keeps it off the critical path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer.fused_moe.cute_dsl_fused_moe_bf16 - FlashInfer 0.7.6.post1 documentation](<https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cute_dsl_fused_moe_bf16.html>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)

## Related techniques

- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Split-I fused MoE: CTA owns an intermediate slice end to end](<./split-i-fused-moe.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<../attention-kernels/fixed-reference-max-atomic-split-merge.md>)

<!-- END GENERATED REFERENCES -->
