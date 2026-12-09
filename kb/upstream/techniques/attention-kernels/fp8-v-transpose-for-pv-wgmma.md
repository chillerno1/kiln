---
id: fp8-v-transpose-for-pv-wgmma
name: FP8 V transpose for the PV wgmma
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Hopper's FP8 wgmma needs both operands K-major, so an FP8 V tile stored key-major must be
  transposed before PV; doing it with ldmatrix.x4.trans on byte pairs, two PRMT byte permutes and
  stmatrix.x4 (4 LDSM + 16 PRMT + 4 STSM per 128 keys per warp instead of 41 LDS + 32 PRMT + 16
  STS), with the leftover key permutation absorbed into P or V^T row order, cut Muse verify 32 full
  from 305.6 to 292.2 us on an H200; moving, overlapping or avoiding the transpose all lost.
hardware:
  - H200 (sm_90a)
hardware_features:
  - ldmatrix.trans (LDSM.16.MT88.4)
  - stmatrix (sm_90 STSM)
  - PRMT byte permute
  - wgmma K-major FP8 operand requirement
  - SWIZZLE_128B smem descriptors
  - fence.proxy.async
  - __launch_bounds__ occupancy cap
model_features:
  - FP8 E4M3 paged KV cache with page size 1
  - verify q_len 8 with GQA 8 heads per KV head
  - head dim 64
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode board)
bottleneck: compute
related:
  - fp8-wgmma-attention-sm90
  - launch-bounds-register-cap-occupancy
  - warp-specialized-attention-producer
  - attention-kv-pipeline-stage-tuning
  - kv-head-pair-full-cache-line
  - fp8-k-direct-to-mma-fragments
  - decode-attention-instruction-diet
  - wgmma-rs-vs-ss-small-n
  - flashmla-seesaw-schedule
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200 pod bench_pair: v16 full 162.6 -> 156.3 us, v32 full 305.6 -> 292.2 us, sliding -2 to
      -2.5%; Dev 1: v32 full 300.8 -> 287.1 (-4.6%), v16 155.1 -> 148.6; judge board v6 1.659 -> v7
      1.695x (job 0ff9f0f0). vjeux stmatrix stores: vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%."
lineage:
  origin: "TensorRT-LLM XQA (NVIDIA, Apache-2.0): transposeVTile in cpp/kernels/xqa/mha_sm90.cu and
    storeGemm0AccToShm writing P in the permuted key order. FA3 does the same LDSM.T/STSM transpose
    in its producer warpgroup (transpose_V in hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp). FlashMLA
    avoids the transpose by converting V to 16-bit in a producer warpgroup. The variants (SW128
    paired V^T, double-buffered V^T, transpose-ahead, producer transpose, natural-V FP16 PV) are the
    project's Muse team's experiments and vjeux's and alygg77's flags."
  credit:
    - NVIDIA TensorRT-LLM XQA authors
    - Tri Dao and FlashAttention-3 authors
    - DeepSeek (FlashMLA)
    - vjeux (Christopher Chedeau)
    - alygg77
    - Muse kernel team (Dev 1, Dev 3, Codex dev agents)
    - the project's SASS GEMM agent session
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/vjeux/okc-2026
---

## What it does

In PV, the B operand is V with the key dimension as the reduction (K) dimension. A paged KV cache stores V
key-major (one row of head-dim bytes per key), which for wgmma is the "MN-major" layout. Hopper's 16-bit wgmma can
read an MN-major B through its descriptor, but FP8 wgmma requires K-major operands. So an FP8 V tile has to be
transposed in shared memory before every PV. In Muse verify attention (q_len 8, issue-bound) that transpose was a
large block of instructions: removing it in an ablation saved about 37 us on v32 full (304.7 -> 267.8 us raw).

The technique is doing the transpose with matrix-load/store instructions that move 16 bytes per lane, instead of
scalar shared loads and stores.

## How it works

Per 32 x 16-byte block of V (FP8), in the consumer warps:

1. `ldmatrix.x4.trans` treating each pair of FP8 bytes as one b16 element. The hardware transposes 8 x 8 b16
   matrices, so after the load each 32-bit register holds bytes from two keys and two head dims in an interleaved
   order.
2. Two `PRMT` byte permutes with selectors {0,4,2,6} and {1,5,3,7} split the bytes so each register holds 4 FP8
   values along the key dimension for one head dim.
3. `stmatrix.x4` stores the result as V^T rows.

Per 128 keys per warp this is 4 LDSM + 16 PRMT + 4 STSM, against the previous 41 LDS + 32 PRMT + 16 STS.

The b16-pair trick leaves the keys in a permuted order (0, 8, 1, 9, 2, 10, ...). PV sums over keys, so any key
permutation is harmless as long as P's columns use the same order. XQA writes P in that permuted order
(`storeGemm0AccToShm`). The Muse version (attention-002) instead swizzles raw V in shared memory as
`chunk ^ (k & 7)`, permutes V^T rows for conflict-free stores, and un-permutes at the O dump. vjeux's later kernel
writes V^T as two `stmatrix.x4` per thread instead of eight 4-byte stores, with a row/half swap for bank spread
(`vst_off = 1024*(stm>>1) + 128*stj + 64*((stm&1) ^ (stj>>2)) + ((vwq ^ (stj&3)) << 4)`).

After the stores, a `fence.proxy.async` makes the generic-proxy writes visible to the wgmma (async proxy) before
PV reads V^T.

## Why it fits the hardware and the model

The constraint is Hopper-specific: FP8 wgmma operands must be K-major, and `stmatrix` is new on sm_90. The cost
matters because Muse verify full is issue-bound: 4 register-capped warpgroup chains per SM issue every
instruction, so instructions removed from the loop come off the time almost one for one (about 0.8x slope). With
head dim 64, the V tile per 64-key stage is small and the transpose is a large fraction of the per-stage work next
to two QK and two PV QGMMAs.

## Results

| variant | conditions (H200) | result | status |
|---|---|---|---|
| ldmatrix.trans + PRMT + stmatrix (attention-002, [revision omitted]) | pod bench_pair | v16 full 162.6 -> 156.3 us; v32 full 305.6 -> 292.2; sliding -2 to -2.5% | kept (v7) |
| same, Dev 1's numbers | judge-like | v32 full 300.8 -> 287.1 (-4.6%); v16 155.1 -> 148.6; board v6 1.659 -> v7 1.695x (16/16 tests) | kept |
| same, without `__launch_bounds__(256, 2)` | v16 full raw | 162.6 -> 235 us (+45%): 134 registers -> 1 CTA per SM | fixed |
| vjeux: V^T as two stmatrix.x4 per thread | per-request kernels / flat kernel | vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1% / flat +0 to 1.5% slower | in v298 |
| paired-head SW128-swizzled V^T (both KV heads of a pair, SWIZZLE_128B B descriptor) | case 9 (B16 full verify) | +1.07% (CI from 0.38%); bundled with the B32 stage pair -0.28% | experimental |
| lane-permutation of the transpose on the bespoke kernel | shared wavefronts 12.1M vs ideal 9.4M | wavefronts unchanged | rejected |
| double-buffered V^T in the KH batch-1 kernel | case 7 | +0.85% screen, +1.26% repeat | experimental |
| transpose-ahead: build V^T for stage i+1 during PV of stage i (verify-overlap) | v32 / v16 full | 304.7 -> 328.2 / 162.3 -> 175.4 us (slower) | rejected |
| head-staggered V transpose | B32 / B16 full | 0.988 / 0.972 speedup; separate K/V-consumed barriers 0.990 / 0.996 | rejected |
| transpose in producer warps (FA3 style; vjeux OKC_PTR, PTRD=2) | v16f / v32f | 0.906 / 0.902 speedup ("producers stall on their copies"); alygg77 v16f 0.55-0.87 us slower | rejected |
| natural (untransposed) V with exact E4M3 -> FP16 decode and FP16 PV | B32 full | 0.793 speedup (-26.1%) | rejected |
| V held in registers (bespoke B16 register-V) | B16 full | 0.627 speedup | rejected |
| fold the stmatrix fence into the next stage's cp.async fence | - | needs V^T one stage ahead, which is transpose-ahead | killed by reasoning |

**Codex attention-bespoke native chain (2026-10-25).** The bespoke workers extracted the paired 512-thread B32
verify kernel (v6 PV overlap) into a selected-only native build and stacked one change per step, each a single-case
local screen (case 11 = B32 verify full, case 9 = B16 verify full) against the same historical control of about
242 us (case 11) and 134 us (case 9). The unchanged extraction (v18) already read 1.0269, so compare rows with each
other, not with 1.0:

| step | case | paired factor (control / candidate) |
|---|---|---|
| v23: SW128 K tile (parent of the transpose steps) | 11 | 1.0510 (242.2 -> 230.3 us) |
| v24: issue both independent V `ldmatrix` bands before packing or storing either | 11 | 1.0604 (241.9 -> 228.3 us) |
| v27: double-buffered per-warpgroup V^T tiles (drops the `wait_group 1` before each transpose; +16 KB shared, still 1 CTA/SM) | 11 | 1.0686 (242.1 -> 226.6 us) |
| v29: v24's band ordering ported to the B16 cooperative SW128 loader | 9 | 1.0638 vs 1.0634 for its parent (flat) |
| v30: B16 double-buffered V^T in otherwise unused prologue shared memory | 9 | 1.0465 (worse than its 1.0638 parent) |
| v31: B32 v27 + B16 v26 combined, all 12 cases, run twice | 11 / 9 / others | 1.0676 and 1.0667 / 1.0621 and 1.0648 / cases 7-8 +2.1-3.1%, the rest within -0.8..+1.3% |

The v24 hypothesis came from the profile: PRMT after LDSM dominated short-scoreboard samples while QK was in flight,
so issuing the second band's loads before the first band's PRMT/STS shortened the dependence. Double-buffering V^T
paid on the B32 two-head pair kernel but not on B16, where the prior PV was not exposed. None of these were judged
officially; they were recorded as LOCAL_SCREEN_ONLY.

**Permutation pitfall on a swapped (N8) layout.** When the bespoke team moved decode to native wgmma with 8 queries in
N (K x Q^T, then V^T x P^T), four builds failed the organizer check (relative L2 0.62 on the first) before the
cause was found: the retained ldmatrix/PRMT/stmatrix transpose stores V^T in a permuted key order defined by the
original register-A P packing, `F(k) = (k & ~15) + ((k & 12) >> 1) + (k & 1) + ((k & 2) << 2)`, plus a feature
scatter `J(d) = 16*(d//16) + 2*(d%8) + (d%16)//8`. A shared P plane written in natural key order pairs the wrong
keys. v36g wrote shared P at `F^-1(key)` and passed, but ran 177.2 -> 188.5 us (0.941), so the N8 decode path was
closed. A diagnostic that dumps the first tile's staged Q, K and V^T bytes on the organizer input (v36d/v36e: Q and K
exact, QK error 7e-5, V^T error 1.307) located the fault in one run.

## Tradeoffs and pitfalls

- Register pressure is the trap. The first build used 134 registers, which dropped the kernel to one CTA per SM
  (2 x 256 x 128 = exactly the 64K register file) and made it 45% slower. `__launch_bounds__(256, 2)` capped it at
  128 with no spills.
- Overlapping the transpose with PV does not help an issue-bound kernel. Dev 3's transpose-ahead was 8% slower;
  the ablation that "saved 37 us" saved it by removing instructions, not by shortening a latency chain. Overlap
  tricks only move work when every warp on the SM is issuing.
- Moving the transpose to producer warps exposes the QK wgmma latency that the consumer transpose was hiding, and
  makes producers stall on their own copies. alygg77 could not build a one-tile-per-warpgroup variant because it
  needs 72 accumulator + 32 score + 8 P registers in a 104-register budget, and the team's attn-prof sweep found
  OKC_PTR with more producer threads (NP8 = 256) does not compile.
- Avoiding the transpose by going to FP16 PV doubles operand bytes and MMA count; it lost 21-37%.
- `fence.proxy.async` after the stmatrix stores is required (generic writes, async-proxy reader). It is legal to
  fold it into the next stage's cp.async fence, but only if V^T is built a stage early, which costs more than the
  fence.
- Bank conflicts: the plain transpose stores showed 12.1M shared wavefronts against an ideal 9.4M; swizzling V^T
  (SW128) recovered about 1% on one shape, lane permutation recovered nothing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)
- [Load K/V operands straight into MMA fragments (Q-permuted FP8 K, direct global delivery)](<./fp8-k-direct-to-mma-fragments.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [FlashMLA seesaw schedule: two warpgroups alternate KV blocks, each owning half of O](<./flashmla-seesaw-schedule.md>)

<!-- END GENERATED REFERENCES -->
