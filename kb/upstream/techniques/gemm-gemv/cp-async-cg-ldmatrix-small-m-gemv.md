---
id: cp-async-cg-ldmatrix-small-m-gemv
name: cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: For decode and verify GEMVs at M = 1-8 tokens on sm_86, stream weight tiles with
  L1-bypassing 16-byte cp.async.cg into two shared-memory stages whose rows are padded to an 80-byte
  stride, build mma.sync fragments with ldmatrix.x4, and run 4 warps per CTA, so the copy of the
  next stage overlaps the MMAs of this one; lm_head reached 768 GB/s (91.4% of an RTX 3090's
  measured device-to-device copy rate).
hardware:
  - "RTX 3090 (sm_86), 2x on the test machine: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no NVLink/P2P"
hardware_features:
  - cp.async.cg 16 B (LDGSTS.BYPASS)
  - ldmatrix.x4
  - mma.sync m16n8k32 INT8 / m16n8k16 BF16
  - shared-memory bank-conflict padding
  - cp.async.wait_group double buffering
model_features:
  - Q8 row-scaled (Q8R) dense projections (out_proj, o_proj, lm_head)
  - hyper-connection (HC) down/up mixes
  - BF16 router and GDN a/b projections
  - M = 1..8 verify tokens from DFlash2 speculation
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - cp-async-weight-staging-bytes-in-flight
  - littles-law-bytes-in-flight-weight-streaming
  - shared-memory-bank-conflict-avoidance
  - swap-ab-mma-sync-tiny-token-tiles
  - int8-mma-small-batch-verify-gemm
  - decode-gemv-split-k-sizing
  - q8-0-planar-dp4a-gemv
  - launch-bounds-register-cap-occupancy
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: lm_head 662 us = 768 GB/s (91.4% of the 3090 D2D roofline); raw M=1 decode 127.7 -> 134.1
      tok/s; M=8 step 17.2 -> 15.34 ms; Wave 3 BF16 MMA router+gate 15.5 -> 9.18 us, shared gate/up
      16.0 -> 10.59 us
  - project: dsx
    status: default
    date: 2026-11-24
    result: "k-split 3/1 on sm_86: one decode expert layer 132 -> 123 us on 2x RTX 3090, 149.7 -> 140.9
      us on 3090 + CMP 170HX; cp.async staging cut long-scoreboard stalls 11.5 -> 4.3 (5090 ncu)"
  - project: qfnx
    status: planned
    date: 2026-12-08
    result: unmeasured; t16fast.cuh at qfnx 9fdac81 splits k-groups across warps with a fixed-order smem
      reduce and does not use cp.async (checked)
lineage:
  origin: cp.async and ldmatrix are NVIDIA Ampere features; the small-M MMA GEMV with cp.async staging
    is common in public sm_86 engines. q4x took it from a research pass over sfumato-ai/seppia,
    alesha-pro/Strata and simplexai-labs/PolyStrata (Dec 4-5 2026). The dsx rules are dsx's own ncu
    work; the sm_86 k-split default is an outside contribution by butterwecksolutions.
  credit:
    - sfumato-ai (seppia)
    - "@FraZuppichini (pointed the project team to seppia)"
    - alesha-pro / @superalesha (Strata)
    - simplexai-labs (PolyStrata)
    - butterwecksolutions (dsx PR, k-split per arch)
    - project contributors (q4x Antigravity session, dsx Dev 4)
  confidence: high
  source_urls:
    - https://github.com/alesha-pro/Strata
    - https://github.com/sfumato-ai/seppia.git
    - https://github.com/sfumato-ai/seppia/pull/17
    - https://x.com/FraZuppichini/status/2128867971699261661
---

## What it does

When an engine verifies several speculative tokens at once (M = 2-8), each dense projection is a tiny GEMM: a
large weight matrix times a handful of activation rows. Tensor cores make the math free, so the kernel's speed is
how close it gets to DRAM bandwidth. q4x's first MMA GEMVs loaded weights with 4-byte global loads straight into
fragment registers from 2 warps per CTA; the loads were uncoalesced and each warp had little in flight.

The fix is the Ampere pattern: copy 16-byte chunks of the weight tile into shared memory with `cp.async.cg`
(bypasses L1, so streaming weights do not evict anything), double-buffer two stages so the next stage's copy runs
under this stage's MMAs, pad the shared rows to avoid bank conflicts, and read MMA A fragments with `ldmatrix.x4`.

## How it works

Taking q4x's BF16 tile (`gemv_bf16_mma_tile16_t8` in `gemv.cuh`) as the reference layout:

- Each warp owns a 16-row weight tile and walks K in 32-element (64-byte) chunks. Shared memory per CTA is
  `uint16_t s_w[4 warps][2 stages][16 rows][40]`: 32 BF16 of data plus 8 of padding per row, an 80-byte stride.
  10 KB per CTA, which allows 4 CTAs per SM; the same buffer is reused for the final reduction.
- The 80-byte stride puts the 8 rows of each `ldmatrix` 8x8 sub-matrix on distinct 16-byte bank groups, so
  `ldmatrix.x4` is conflict free. The INT8 variant uses `int8_t s_w[4][2][16][80]` (64 bytes of data + 16 of pad).
- Each lane issues `cp.async.cg.shared.global [smem], [gmem], 16` for its chunks of the next stage, then
  `cp.async.commit_group`; before computing a stage it waits with `cp.async.wait_group 1` (one stage still in
  flight) and a warp sync.
- Fragments: `ldmatrix_x4(a, &s_w[warp][cur][m_row][m_col])` and again at `m_col + 16`, then `mma.sync.m16n8k16`
  (BF16) or `m16n8k32` (INT8 against per-token-quantized activations). The M <= 8 tokens fill the n = 8 side.
- 4 warps per CTA. Split-K variants with fixed reduction order and no atomics cover the small projections (router +
  gate, GDN a + b).
- Larger kernels follow the same scheme: `shared_gu_swiglu_q8_mma_t8` uses 8 warps, `s_w[8][2][16][144]` (36 KB),
  alternating gate and up in the two stages, then SwiGLU from the shared buffers.

dsx's sm_86 lessons for the same class of kernel (relayed to qfnx):

- Pick K-splits per architecture and keep them fixed, so the float sum order and KL comparisons stay stable: T16
  decode splits 3/1 on sm_86 instead of 4/3 (`DSX_T16_SPLIT=0` restores 4/3).
- Stage activations in shared memory with cp.async when stall sampling shows warps waiting on x: in dsx 47% of
  dp4a stalls were on the per-iteration global x load.
- Keep at least ~3.4-6 KB of loads in flight per SM (Little's law; see [cp-async-weight-staging-bytes-in-flight](<./cp-async-weight-staging-bytes-in-flight.md>)).
- Avoid named barriers and 2-warp tile-pair splits. Named barriers (`bar.sync id, 64`) capped dsx's T16 decode GEMV
  at one block per SM (145 us a layer call). With `__syncthreads` instead, occupancy rose 21 -> 41% but
  t16d_gemv_3 slowed 21.0 -> 25.4 us (640 -> 535 GB/s; long-scoreboard stalls 4.3 -> 12.6), because halving a
  warp's rows halved its bytes in flight and added instructions.

## Why it fits the hardware and the model

sm_86 has `cp.async` but no TMA, so 16-byte async copies are the widest way to move global data into shared memory
without tying up registers. At M <= 8 the operation is a weight stream with ~8 FLOPs per weight byte, far below the
INT8 tensor-core rate, so all that matters is coalesced 128-byte rows, enough bytes in flight per SM, and no bank
conflicts on the fragment reads. Qwen4-35B-A3B's DFlash2 speculation verifies up to 8 tokens per step, and its dense
projections (attention out, lm_head over a large vocabulary, hyper-connection mixes) are a fixed per-step cost that
the MoE experts do not hide.

## Results

All q4x numbers on RTX 3090 at the test machine, Qwen4-35B-A3B, from the q4x session transcript and release notes:

| kernel / metric | before | after |
|---|---|---|
| lm_head (`gemv_q8r_mma_t8`) | 2-warp 4-byte loads | 662 us, 768 GB/s, 91.4% of the 3090 D2D roofline |
| raw M=1 decode | 127.7 tok/s | 134.1 tok/s (16/16 parity, mean KL 0.023508) |
| M=8 step latency | 17.2 ms (v0.1.0) | 15.34 ms |
| `hc_down_inject_mma_t8` w_inject tail | new variant 22.7 us | reverted to the earlier 4-warp MMA path, 17.2 us |
| `gemv_bf16_aux1_mma_t8` (router + gate), Wave 3 (eeec59c) | 15.5 us | 9.18 us |
| `gemv_bf16_dual_mma_t8` (GDN a + b) | 12.7 us | 9.50 us |
| `gemv_bf16_mma_t8` | 15.5 us | 9.98 us |
| `shared_gu_swiglu_q8_mma_t8` (4-warp cp.async INT8) | 16.0 us | 10.59 us |
| GDN in_proj_qkv + z | n/a | 630 GB/s |

dsx (k-split per arch, [revision omitted]): one decode expert layer 132 -> 123 us on 2x RTX 3090 and 149.7 -> 140.9 us on a
3090 + CMP 170HX box.

## Tradeoffs and pitfalls

- Not every kernel wins: q4x reverted `hc_down_inject_mma_t8`'s w_inject tail to its earlier 4-warp MMA path because
  the new version was slower (22.7 vs 17.2 us). Measure each kernel.
- The roofline used for "91.4%" is the 3090's measured device-to-device copy rate (~840 GB/s), not the 936 GB/s
  datasheet number.
- Shared memory per CTA sets occupancy: the 10 KB buffer was sized for 4 CTAs per SM; larger stages or more warps
  per CTA lower it.
- `cp.async.cg` requires 16-byte aligned source and destination; weight packing must keep row starts aligned.
- K-splits change float summation order; dsx fixes them per architecture so restarts and KL tests stay comparable.
- Named barriers (`bar.sync id, n`) can cap a kernel at one block per SM (ncu `launch__occupancy_limit_barriers`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia.git>)
- [Tensor-Core GDN WY, INT8 IQ4_XS/Q4_K MoE WGEMM, and FP8 dense GGUF prefill](<https://github.com/sfumato-ai/seppia/pull/17>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)

## Related techniques

- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
