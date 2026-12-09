---
id: mufu-ex2-bound-hd64-attention
name: MUFU ex2 throughput ceiling for head-dim-64 FP8 attention
category: attention-kernels
secondary_categories:
  - methodology
  - numerics
summary: At head dim 64 every (query, key) pair carries only 256 FLOPs but needs one MUFU ex2, so
  the exponential unit (16 per SM per clock), not FP8 tensor cores, bounds attention at roughly 990
  TFLOP/s on H200; ncu showed FA3's FP8 kernel at 60-67% MUFU busy with no SM-level overlap of exp
  and wgmma, and a survey plus four probes closed every obvious lever.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
hardware_features:
  - MUFU / XU pipe (16 ex2 per clock per SM)
  - FP8 E4M3 QGMMA (wgmma)
  - warpgroup specialization
  - ex2.approx.f16x2
model_features:
  - head dim 64
  - GQA 8 (16 query heads / 2 KV heads per GPU)
  - sliding window 2048 plus full layers
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge prefill_layer board and serving prefill)
bottleneck: compute
related:
  - mufu-exp-offload-polynomial-lut
  - packed-f16x2-softmax-exponentials
  - fp8-wgmma-attention-sm90
  - fa3-intra-warpgroup-pipelining-pingpong
  - fa3-split-count-override
  - fp8-softmax-probabilities-for-pv-mma
  - predict-confirm-kill-lever-budget
  - dead-end-map-of-killed-levers
  - fa4-tcgen05-attention-tmem
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "FA3 FP8 hd64 kept: MUFU 60.4% / 66.6% busy (turn-4 full / first-turn 64K), measured 967
      cycles per warpgroup tile vs 640 MUFU floor (1.51x exact-exp ceiling); every custom-kernel
      lever lost or was priced below the 5% board bar"
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: prefill full layers ran 545-601 TFLOP/s on every chunk with FA3 FP8; ceiling ~950-1,000
      TFLOP/s; FA3 keeps MUFU 53-59% busy; sliding layers <=425 TFLOP/s
lineage:
  origin: "The MUFU-bound analysis of attention is from the FlashAttention-3 paper (Shah, Bikshandi,
    Zhang, Thakkar, Ramani, Dao), which gives the 3.9 TFLOPS exp rate on H100, and from Tri Dao's
    statement in flash-attention issue #1848 that at hd64 'the bottleneck is mostly the softmax and
    not the mma'. FlashAttention-4 originated the partial exp2 emulation on the FMA pipe. The H200
    counter analysis, the per-tile cycle budget and the four probes that closed the levers are our
    own (Muse kernel Dev D and Dev C, 2026-10-26). lee101's openkernels log independently found
    ex2.approx.f16x2 gives no gain on sm_90."
  credit:
    - Tri Dao / Dao-AILab (FlashAttention-3, FlashAttention-4)
    - Jay Shah et al. (FA3 paper)
    - lee101 (openkernels)
    - Tsinghua thu-ml (SageAttention, surveyed)
    - HazyResearch (ThunderKittens, surveyed)
    - the project's Muse kernel team (Dev C, Dev D, Supervisor)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://arxiv.org/abs/2603.05451
    - https://arxiv.org/pdf/2410.20399
    - https://github.com/Dao-AILab/flash-attention/issues/1848
    - https://github.com/lee101/openkernels
    - https://github.com/thu-ml/sageattention
    - https://pytorch.org/blog/flashattention-3/
---

## What it does

This page is a bound, not a kernel. It records how the Muse team proved that prefill attention at head dim 64 on
H200 is limited by the exponential unit, why that makes FP8 tensor-core speed irrelevant, and which levers were
tried against it and lost. Anyone planning a faster small-head-dim attention kernel on Hopper should start from
these numbers instead of from the FP8 tensor-core peak.

Each (query, key) pair in attention costs 2 x d FLOPs for QK^T plus 2 x d for PV, and exactly one exponential in
the softmax. At d = 64 that is 256 FLOPs per exp. The MUFU (XU) pipe issues 16 ex2 per SM per clock, and the
bf16x2 form also yields only 16 values. On H200 that gives 16 x 132 SMs x ~1.83 GHz = ~3.9 T pairs/s, or
**~990 TFLOP/s at hd64**, before counting the row max, the scaling and the FP8 conversion of P. FP8 dense peak is
about twice that, so at this head dim the tensor cores can never be the limit for exact-exp attention. At hd128 the
FLOPs per exp double and the picture changes; this bound is specific to small heads.

## How it works

The method has three steps: write the per-tile budget, check it against ncu, then probe each lever with a
microbenchmark that isolates it.

**Budget per warpgroup tile.** FA3's sm90 FP8 E4M3 kernel at hd64 uses a 192 x 160 tile (each of three consumer
warpgroups owns 64 x 160 = 10,240 pairs), one 128-thread producer warpgroup, two stages, PackGQA, a persistent LPT
scheduler with 132 CTAs in one wave, and the gathered page-size-1 load path (PagedKVNonTMA). For one warpgroup tile
Dev D counted:

| unit | cycles per 64 x 160 tile |
|---|---|
| MUFU ex2 at 16/clk/SM | 640 |
| issue (~6.4 instructions per pair) | 512 |
| tensor (QK + PV QGMMA) | 315 |
| measured | 967 |

The measured 967 cycles is the serial sum of MUFU and tensor (955) within 1%. ncu busy shares agree: MUFU 60-67%
plus tensor 30-32% add to 90-99%. So FA3's hd64 FP8 kernel effectively does not overlap exp with wgmma at the SM
level. Perfect overlap would reach the MUFU floor, a 1.51x ceiling for exact exps; reaching 1.2x of the floor
(~768 cycles) would need at least 63% of the tensor time hidden under exp.

**ncu of FA3** (kit FAST_NCU mode, clocks unlocked, SM at 1.80 GHz, 512 threads, 128 registers, small local
spills that were not a visible stall source):

| unit | turn-4 full (1.541 ms) | first-turn full 64K (7.653 ms) |
|---|---|---|
| XU (MUFU) pipe | 60.4% | 66.6% |
| issue slots busy | 53.4% | 52.6% |
| tensor pipe active | 29.5% | 32.5% |
| L2 hit / DRAM | 94% / 1.5% | 99% / 0.2% |
| eligible warps per scheduler | 0.89 of 4 | 0.89 |

In SASS, MUFU.EX2 was 16.3% of executed warp instructions and 24% of stall samples; QGMMA waits 8.8%; FMNMX
12.9%. Memory (94% L2 hit, 1.5% DRAM), tensor (30%) and tail (SM active 96% of elapsed) are not binding, so GQA-8
KV reuse, a larger Q tile or a different split cannot help. P is already FP8 in PV.

**The structural reason.** One warpgroup's softmax is latency-bound, not exp-throughput-bound: max, exp, sum and
convert form a dependent chain of ~6.4 instructions per element with one warp per scheduler. Filling the exp unit
takes several warpgroups in softmax at once, and they then compete with GEMM issue. Getting closer to the floor
needs a restructured softmax with ILP across rows, not a schedule switch.

## Why it fits the hardware and the model

The bound comes from two numbers: the MUFU rate (16/clk/SM on sm_90, the same rate the FA3 paper gives as 3.9
TFLOPS on H100) and the model's head dim of 64. Muse Spark's attention has 16 query heads and 2 KV heads per GPU at
hd64, with sliding-window-2048 layers and full layers. Attention was 12.5-18.9% of GPU busy time across the prefill
board's loads, so even the full 1.51x would move the board only about +2.5-4%.

Sliding layers sit lower, at <=425 TFLOP/s, because each tile touches only ~14 key blocks, 8% of keys fall outside
the window, and the grid is 10.35 waves.

## Results

Three independent figures agree that FA3 at hd64 FP8 runs at ~565-575 TFLOP/s on these shapes: the team's
microbench, the kernel track's 570, and the FA3 paper's FP8 hd64 572 causal / 613 non-causal at 16K (Fig. 9).
cuDNN FP8 measured ~438/481 and Triton ~511/483. On the prefill board FA3 ran ~600 TF/s, ~60% of the MUFU ceiling,
which is why linearizing the KV cache (v22) barely moved it. In serving (2026-11-16), full layers ran 545-601
TFLOP/s on every chunk.

Levers tested, all on H200:

| lever | measurement | verdict |
|---|---|---|
| `ex2.approx.f16x2` (two exps per op; P is rounded to E4M3 anyway) | f32 15.43 vs f16x2 15.39 exps/clk/SM at 1.98 GHz (`mk_mufu.py`) | killed: same exp rate; lee101 found it lowers to 2x `MUFU.EX2.F16` + PRMT |
| FA4 sm90 BF16 forward in place of FA3 FP8 | 1,920 us vs FA3 FP8 ~1,626 us at turn-4 full; 2.3x slower at turn-1 full (no split-KV, non-persistent: a 753-query request launches ~64 CTAs on 132 SMs) | killed |
| FA4 sm90 configs (stage 0b, `sub_fa4sweep.py`) | FA3 FP8 1,549.1 us; FA4 default 1,939.0, 192x128 RS+OL 3 WGs 1,929.0, 128x128 RS+OL 2 WGs 2,260.3, 128x160 2 WGs 2,227.7, 128x128 SS+OL 2 WGs 2,520.3 | FA4's best ~1,204 cycles per tile vs its serial 640 + 630 = 1,270: ~5% overlap |
| FA4 exp emulation on FMA (stage 1b, Dev C) | emulated share 0 / 1/8 / 2/8 / 3/8 / 1/4: +1,921 / +2,059 / +2,155 / +2,325 / +2,188 us over FA3 | killed: each emulated eighth adds ~130-170 us |
| softmax-alone microkernel (stage 0c, `sub_smx.py`; FA3 layout, FP8 P packing, no GEMMs) | 3 WGs 2,457.6 vs floor 1,920 = 1.28x; 4 WGs 1.30x; 2 WGs 1.39x; 4 rows/thread 1.64-2.63x | gate (<=1.15x) failed; best ~819 cycles per tile |
| FA3 knobs (`pack_gqa`, `num_splits`) | within +-0.35% on sliding; full `pack_gqa=False` 0.968; `num_splits=2` 0.993; `num_splits=1` 0.735 on the 80K single-request full layer | defaults win |

The softmax-alone result is the strongest one: a kernel that does max, scale, sum, FP8 packing and O rescale with
no matrix work at all already takes ~819 cycles per tile, so FA3 at 967 is only 1.18x above a matmul-free softmax.
The non-exp softmax work cannot hide under the exp unit at hd64, and more rows per thread makes it worse.

The prior-art survey found no public sm_90 FP8 hd64 kernel above ~650 TF/s: FA3 hd64 on H100 reaches 540 TF/s BF16
and 650 TF/s FP8 (issue [#1848](<https://github.com/Dao-AILab/flash-attention/issues/1848>)); FA4 sm90 asserts FP8 is SM100-only (`interface.py:924-925`) and has exp emulation
only in `SoftmaxSm100`; SageAttention2's sm90 path uses INT8 QK with FP8 PV, which changes numerics;
ThunderKittens is BF16 only and "competitive" with FA3; FlashInfer's FA3-FP8 template shares FA3's design.

The Supervisor closed the attention line on 2026-10-26 ("MUFU-bound at 66%, 1.51x exact ceiling, custom kernel
parked"). The remaining idea, a from-scratch FA3-class hd64 FP8 kernel with more consumer warps in flight and
exp emulation balanced against issue (floor ~576 cycles), was priced at ~+1.5% of board for days of work and not
built.

## Tradeoffs and pitfalls

- An early note (12:39 PT) concluded MUFU never binds because FA4's emulation lost. The ncu run corrected it: FA4
  lost because FA4 itself (1.92 ms) is far from its MUFU floor, so moving exps to FMA only added issue work. Check
  how far the specific kernel sits from its floor before reading an emulation result as a statement about the unit.
- `ex2.approx.f16x2` looks like it halves MUFU work but runs at the same exp rate on H200.
- FA4's 2-warpgroup configs run the scheduler-barrier pingpong (enabled at hd64 in FA4) and are slower; the
  compile switch FA3 turns off for FP8 hd64 would not create overlap either.
- Polynomial exp2 on FMA units would pass the MUFU limit but the serving rules banned it as a numerics change.
- `num_splits=1` on a single 80K full-layer request lost 26.5%: that shape needs FA3's split heuristic.
- The budget shows the realistic upside of a custom kernel (1.2-1.4x on attention) is only +2.5-4% of the board
  when attention is 12-19% of each load. Price the lever against its share before building.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [ThunderKittens: Simple, Fast, and Adorable AI Kernels](<https://arxiv.org/pdf/2410.20399>)
- [FP8 compute path not active in FlashAttention-3 on Hopper?](<https://github.com/Dao-AILab/flash-attention/issues/1848>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [thu-ml/SageAttention](<https://github.com/thu-ml/sageattention>)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision - PyTorch](<https://pytorch.org/blog/flashattention-3/>)

## Related techniques

- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<../numerics/mufu-exp-offload-polynomial-lut.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<../numerics/packed-f16x2-softmax-exponentials.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<../numerics/fp8-softmax-probabilities-for-pv-mma.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)

<!-- END GENERATED REFERENCES -->
