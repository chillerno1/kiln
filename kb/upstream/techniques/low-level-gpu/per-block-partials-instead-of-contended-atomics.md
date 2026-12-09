---
id: per-block-partials-instead-of-contended-atomics
name: Per-block / per-warpgroup partial buffers instead of contended float atomics
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - model-specific
summary: Same-address float atomics, global or shared, serialize; have each block or warpgroup write
  its partial to its own slot with plain stores and sum the slots in a final pass, and use measured
  contended-atomic costs (about 1.6 ns each in H200 shared memory) to decide when it matters.
hardware:
  - MI325X (gfx942, CDNA3)
  - H200 (sm_90a)
hardware_features:
  - device-scope global float atomics
  - shared-memory float atomicAdd
  - LDS reduction
  - last-block epilogue
model_features:
  - hyper-connections hc=4 with Sinkhorn mix (DeepSeek V4.1)
  - split-K partial combine in bf16 projections
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - hyper-connection-sinkhorn-mix-kernels
  - in-gemm-last-cta-split-k-reduce
  - bulk-async-reduce-split-k
  - cluster-dsmem-split-k-combine
  - deterministic-fixed-order-reductions
  - fixed-reference-max-atomic-split-merge
  - phased-fork-join-cpu-moe-atomics-free-merge
  - atomics-off-lockstep-path
  - shared-memory-reduction-trailing-barrier
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "MI325X decode: hc_step 99 -> 44 us per launch after replacing 8,000 same-address atomics
      with per-block partials; 55 -> 84 tok/s at 128K context (with the other fixes in that step)"
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "H200 bf16 projection R1 kernel, pooler m32: 33.06 -> 29.36 us (predicted ~29.8)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: shared-atomic K-warp reduction M1 .81251-.84680, M8 .50613-.52894; key-half FP32 atomic
      workspace d1s 6.368->7.008 us
lineage:
  origin: "original to both projects: dsx-amd found it on a rented MI325X, the Muse bf16 team by a
    floor-term ablation on H200; replacing contended atomics with partial buffers is standard GPU
    practice"
  credit:
    - DSX AMD session (project contributors)
    - Muse Dev 1, Dev 2, Dev A, Dev B
  confidence: high
  source_urls: []
---

## What it does

When many threads add floats into the same few addresses, the hardware applies the atomics one at a time per address,
so the cost grows with the number of contenders rather than the number of bytes. That is true of device-scope global
atomics and of shared-memory atomics. The fix is to give each producer (a block, or a warpgroup within a block) its own
partial slot, write it with plain stores, and have one pass (the last block, a final loop, or the consumer) sum the
slots. Besides being faster, the result is deterministic, since the summation order is fixed.

## How it works

**dsx on MI325X: hc_step.** DeepSeek V4.1's hyper-connections keep 4 residual streams and mix them with 25 coefficients
per token that come from dot products over the hidden dimension, then a Sinkhorn normalization. The first `hc_step`
kernel had every block accumulate its share of the 24-25 mix dot products into the same 25 global floats with
atomics: about 8,000 device-scope float atomics per launch on 25 addresses. The rewrite (`dsxa.hip`, commit [revision omitted]):

- `NPART = D / 64` blocks each write their partial dot products to `part[block][32]` (25 used, padded to 32).
- A single wave sums the `NPART` partials per coefficient (`reduce_mix`: lane `l < 25` loops over blocks).
- The last block to finish runs the epilogue (Sinkhorn and the next GEMV's activation: rmsnorm, bf16, FP8 codes and
  scales), so no second launch is needed.

Later steps replaced the 25 serial wave reductions with one LDS transpose reduction and moved short reductions from
`__shfl_xor` (which on gfx942 goes through the LDS permute unit) to DPP row operations.

**Muse bf16 projection on H200: the epilogue.** In Dev 2's split-ring R1 kernel two warpgroups' decoding warps hold
the same 32 output rows, so their partials were combined with `atomicAdd(float)` into a shared `red[32][33]`: pairs of
warps hit the same addresses, 16 adds per thread at m32 (8 at m8). The exception-correction loop accumulated with the
same atomics. The fix (r1f) gives each warpgroup its own buffer, `red2[2][32][33]` with plain stores, and the output
loop adds the two while storing. The sparse, low-contention exception loop kept its atomics into WG0's buffer.

## Why it fits the hardware and the model

Both cases are small reductions on the critical path of a decode step: a few dozen outputs, many contributors, and
nothing else for the GPU to do while the atomics serialize. A float atomic cannot be combined in flight the way an
integer reduction sometimes can, and in shared memory the 2-way contention between warpgroups doubles the serialized
work exactly where the epilogue runs at a single-wave tail. Per-producer slots turn the reduction into parallel stores
plus a short sum that a single wave or the store loop absorbs. When contributors are few and sparse (the exception
loop), atomics are fine.

## Results

| Change | Project | Conditions | Result |
|---|---|---|---|
| Sinkhorn moved off one serial thread | dsx | MI325X, DeepSeek V4.1 decode graph, 83 launches per step | hc_step 115 -> 99 us per launch (atomics remained the cost) |
| Per-block partials + single-wave reduction + last-block epilogue | dsx | same | hc_step 99 -> 44 us; decode 55 -> 84 tok/s at 128K context (whole step, with other changes in the same commit) |
| LDS transpose reduction, DPP reductions | dsx | same | further reductions; the session summary records about 10-14 us for hc_step after all fixes (not re-measured here) |
| Ablation: no SMEM partial-sum atomics (NOATOM) | muse-kernel | H200, R1 floor kernel, pooler m32 / m8 / qkv m32 | 18.50 -> 15.09 / 16.59 -> 14.98 / 14.38 -> 10.88 us |
| Cost model term | muse-kernel | H200, 128 CTAs, 2,048 pairwise-contended adds per CTA | about 3.4 us at m32, about 1.6 ns per contended add |
| r1e: per-WG buffers + exception gather per output | muse-kernel | H200, pooler m32 | 33.23 -> 58.58 us (slower: the gather serialized global loads) |
| r1f: per-WG buffers only | muse-kernel | H200, pooler m32 | 33.06 -> 29.36 us (predicted ~29.8) |

**Muse decode layer (Nov 2-3, 2026).** FP32 shared-atomic K-warp reduction in the small-token MoE lost .81-.85 at M1 (+4.1-6.6 us) and .51-.53 at M8 (+42.5-57.8 us) despite no spills and fewer helper loads. Four independent FP32 atomic copies for decode-1 sliding attention lost .9437, and decoding key halves into an FP32 atomic workspace doubled the REDs (6.368 -> 7.008 us). BF16 or packed-BF16 shared partials also lost (.98, .994-.997).

## Tradeoffs and pitfalls

- Partial buffers cost memory (`NPART x 32` floats per token in dsx, a second `32 x 33` tile per CTA in Muse) and a
  final pass; the last-block pattern needs a completion counter and a fence.
- Do not bundle the partial-buffer fix with another restructuring. Muse r1e combined it with a per-output exception
  gather in which each output thread scanned 32 slots and serially issued a global load per match; that lost about
  25 us of latency overlap and hid the 3.7 us gain. The split run (r1f) showed the real effect.
- Leave low-contention atomics alone. Moving the sparse exception loop off atomics was the part that hurt.
- Price the atomic term with an ablation before rewriting: switching the atomics off (`NOATOM`) gave the exact budget,
  and the epilogue's cost turned out to be execution (3.4 of 4.1 us), not the presence of code (0.37 us).
- On gfx942, `__shfl_xor` reductions are not free either: they route through the LDS permute unit; DPP row ops are
  cheaper for widths up to 16.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<../model-specific/hyper-connection-sinkhorn-mix-kernels.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<../attention-kernels/fixed-reference-max-atomic-split-merge.md>)
- [Phased fork/join CPU MoE executor with atomics-free weighted merge](<../cpu-kernels/phased-fork-join-cpu-moe-atomics-free-merge.md>)
- [Keep global atomics and work claims off the lockstep warp](<./atomics-off-lockstep-path.md>)
- [Trailing barrier audit for reused shared-memory reduction buffers](<./shared-memory-reduction-trailing-barrier.md>)

<!-- END GENERATED REFERENCES -->
