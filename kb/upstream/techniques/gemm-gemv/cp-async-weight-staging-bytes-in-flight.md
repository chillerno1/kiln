---
id: cp-async-weight-staging-bytes-in-flight
name: cp.async double-buffered weight staging to raise bytes in flight (Little's law)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: Stream each warp's decode-GEMV weight words through shared memory with 16-byte cp.async,
  double-buffered, so every SM keeps the 3.4-6 KB in flight that Little's law requires at ~320 ns
  DRAM latency; dsx's T16 expert GEMV went from 23% to 50-61% of DRAM peak on an RTX 5090 (95.4 ->
  54.2 us per six-expert layer call), while splitting tiles across more warps was rejected.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
hardware_features:
  - cp.async 16 B (LDGSTS)
  - shared-memory double buffering
  - cp.async.wait_group
  - dp4a / IDP
model_features:
  - MoE top-6 routed experts at decode
  - T16 trellis-coded expert weights decoded in registers
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - littles-law-bytes-in-flight-weight-streaming
  - cp-async-cg-ldmatrix-small-m-gemv
  - t16-trellis-codebook
  - deterministic-fixed-order-reductions
  - decode-gemv-split-k-sizing
  - sm70-volta-port-without-cp-async
  - launch-bounds-register-cap-occupancy
  - dp4a-int8-expert-kernels
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "RTX 5090, six-expert layer call K 1.5/2: 95.4 -> 54.2 us, K 2/2.5: 88.0 -> 62.3 us,
      bit-identical; t16d_gemv_3 34.5 us / 401 GB/s -> 14.5 us / 927 GB/s; RTX 3090 model-level
      decode +1.1%"
lineage:
  origin: Original to dsx (Dev 4 session, 2026-10-23), derived from an ncu profile, a pointer-chase
    DRAM latency measurement and Little's law. cp.async itself is NVIDIA Ampere's async copy.
  credit:
    - dsx Dev 4 (the project's dsx agent team)
    - NVIDIA (cp.async)
  confidence: high
  source_urls: []
---

## What it does

A decode GEMV reads each weight once, so it should run at DRAM bandwidth. To get there, the SM must keep enough
bytes of loads outstanding to cover DRAM latency: bytes in flight = bandwidth x latency (Little's law). dsx's T16
expert GEMV (DeepSeek V4.1 routed experts, trellis-coded "T16" weights decoded with integer dp4a in registers) ran
at 23% of the RTX 5090's DRAM peak because each warp had only about one loop iteration of loads outstanding. Moving
the weight words, and then the activations, into shared memory with double-buffered 16-byte `cp.async` let each
warp keep the next group's whole 1.5 KB in flight while it computes the current one.

## How it works

**Kernel shape.** `t16d_gemv_K2`: one warp per (expert pick, pair of 16-column tiles, k-split s), 4 warps a block. A
decode layer call with 6 picks launches 432 blocks for gate/up (S = 4) and 720 for down (S = 3). S is fixed because it
fixes the order of the float sum over 256-element groups, and the output must be bit-identical to the reference
(`gpu_t16 t16_decode_bits` hashes the output; hash 1148e32a0aaa9120 stayed the same through every change).

**The budget.**

```
DRAM latency (unloaded, pointer chase over 1 GiB)  = 320 ns   (~600 ns loaded)
bytes in flight per SM = 1.79 TB/s x 320 ns / 170 SMs = 3.4 KB  (~6 KB loaded)
original kernel: 401 GB/s x 320 ns / 170 = 0.75 KB per SM, ~75 B per warp
```

The original SASS issued three `LDG.32` per lane per iteration (96 B per warp) interleaved with the previous
iteration's dp4a, so a warp had at most one iteration in flight, and 10 warps per SM could not cover the latency.

**Step 1, weights through shared memory (b9434a0).** Each warp's two tile columns of a 256-group are copied with
`cp.async` 16-byte chunks (`LDGSTS`, 100% sector use vs 90% for the LDG.32s) into a two-stage shared buffer: the
next group's 16 rows are in flight while this group is computed. With 10 warps per SM that is up to 15 KB in flight,
4x the Little's-law need. A register prefetch of the group's 48 words had given only 34.5 -> 30.5 us, because the
compiler interleaved the loads back into the compute.

**Step 2, activations through shared memory (e70c24c).** ncu stall sampling then showed 47% of warp stalls were dp4a
waiting on its per-iteration x load from global. The group's 16 x rows are now staged in shared memory with the
weights.

**Step 3, loop-invariant offsets (93979a9, main 58ede8d).** Each lane's cp.async chunk offsets (global and shared)
are computed once instead of per group; the issue loop had ~64 IMADs a group from a division by CH and row x step
products. That moved the kernel from 4.27 to 3.9 thread-instructions per weight.

After these steps the kernel is issue-bound at ~3.7-3.9 instructions per weight (sm_86 SASS hot loop for 64
weights a lane: 64 IMAD hash + 68 SHF + 32 PRMT + 32 IDP + 20 LDS = 3.69 per weight). Two weights cannot share one
32-bit multiply without breaking bit-identity (the low product's carry), so ~3 instructions per weight is T16's
decode floor.

## Why it fits the hardware and the model

`cp.async` moves global data into shared memory without occupying registers until use, so a warp can have a whole
next stage outstanding while it runs ~1,100 instructions of LDS -> funnel shift -> IMUL -> PRMT -> IDP on the
current one. That is the only way to get bytes in flight up without more warps, and more warps are limited by 69
registers per thread (~29 resident warps per SM on the 3090). The model side: DeepSeek V4.1 decode runs six routed
experts per layer, each a small GEMV over coded weights, so the per-expert kernel is short and latency exposure is
high.

On the dual-3090 box the win mostly did not reach the decode rate: GPU0 waits ~4.3 ms per token on the CPU experts
anyway, so the predicted decode gain there was +0-2%, and the measured model-level gain was +1.1%. It helps prefill,
verify and GPU1 more.

## Results

| step | conditions | result |
|---|---|---|
| original | RTX 5090, sudo ncu, K 1.5 gate/up, 64 experts (nothing stays in L2) | t16d_gemv_3 34.5 us, 401 GB/s (23% of peak), long-scoreboard 11.5, issue use 18% |
| cp.async weights (b9434a0) | same | 20.9-21.0 us, 640-646 GB/s (36-37%), long-scoreboard 4.3, issue 34%; layer call K 1.5/2 98.7 -> 60.3 us, K 2/2.5 99.9 -> 68.8 us; t16d_gemv_5 down 23.4 -> 28.6 us (slower: 3 groups a warp) |
| scaling check | more picks per launch (T16_SPEED_T) | 630 / 860 / 1006 / 1111 GB/s at 6 / 12 / 24 / 48 picks (36 / 49 / 57 / 64% of peak) |
| x staged in smem (e70c24c) | RTX 5090 | layer call K 1.5/2 60.3 -> 54.5 us, K 2/2.5 68.8 -> 62.3 us; t16d_gemv_3 21.0 -> 15.5 us (866 GB/s, 49%); t16d_gemv_4 gate/up 22.8 -> 16.5 us (1076 GB/s, 61%); issue 34 -> 54% |
| offsets hoisted (93979a9) | RTX 5090 | t16d_gemv_3 15.5 -> 14.5 us (927 GB/s, 53%); down (K 2) 18.5 -> 17.5 us |
| integrated, interleaved A/B (a6b581c) | RTX 5090 | layer call K 1.5/2 95.2 / 95.6 -> 54.2 / 54.2 us; bit hash equal both ways |
| model level | 2x RTX 3090 (the test machine) | decode +1.1% (FINDINGS.md 9b step T), not the microbenchmark's 43% |
| rejected: two warps per tile pair (d5845ae) | RTX 5090 | named barriers: one block per SM, 145 us a layer call; with `__syncthreads`: occupancy 21 -> 41% but t16d_gemv_3 21.0 -> 25.4 us (640 -> 535 GB/s), long-scoreboard 4.3 -> 12.6, layer call 60.3 -> 62.2 us |
| rejected: 3-stage pipeline (a6b581c) | RTX 5090 | 54.5 -> 57.2 us (3-5 groups a warp) |
| rejected: four separate dp4a chains | RTX 5090 | 60.3 vs 61.3 us a layer call: no change, so not a single dependency chain |

## Tradeoffs and pitfalls

- Warps per SM alone is not the cap. Splitting each group's rows across two warps doubled warps but halved bytes in
  flight per warp, so the SM's total stayed the same and the split added instructions.
- Named barriers (`bar.sync id, 64`) limited occupancy to one block per SM (`launch__occupancy_limit_barriers` = 1),
  and the driver then sized shared memory at 8 KB.
- Keep the k-split fixed when changing the loop: it fixes the float sum order, which keeps outputs bit-identical
  and KL comparisons valid.
- A register prefetch is not the same as cp.async: the compiler re-interleaved the prefetch loads into the compute.
- A 43% kernel win became +1.1% at model level on the 3090 box, because GPU time was not the critical path there.
  Price the end-to-end effect before investing.
- sm_70 has no cp.async: dsx keeps the old kernel for pre-sm80 GPUs (`g.is_pre_sm80()` in experts.rs) and behind
  `DSX_T16_GEMV=0` for A/Bs.
- After bytes in flight stop capping it, the kernel becomes issue-bound; the next lever is instructions per weight,
  not memory.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<./cp-async-cg-ldmatrix-small-m-gemv.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
