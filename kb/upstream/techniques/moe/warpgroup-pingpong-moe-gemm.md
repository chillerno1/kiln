---
id: warpgroup-pingpong-moe-gemm
name: FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)
category: moe
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: Alternate two consumer warpgroups with named barriers so one dequantizes 4-bit weights on
  CUDA cores while the other's wgmmas run, following FlashAttention-3's ping-pong protocol or
  CUTLASS's Pingpong kernel schedule; both Muse attempts (decode cand66 and the prefill grouped
  GEMM) were slower than the cooperative baseline.
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma (RS form, A from registers)
  - named barriers bar.sync / bar.arrive (ids 8 and 9)
  - warpgroup_wait
  - TMA warp-specialized producer
model_features:
  - MoE with NVFP4 E2M1 weights and BF16 activations (W4A16)
  - register-side E2M1 -> BF16 conversion before the MMA
models:
  - Muse Spark challenge model (decode_layer and prefill_layer)
bottleneck: compute
related:
  - fa3-intra-warpgroup-pipelining-pingpong
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - dequant-to-smem-ss-wgmma
  - setmaxnreg-producer-consumer-register-split
  - timing-only-skeleton-bound-experiments
  - graph-safe-custom-w4a16-expert-kernel
  - warp-specialized-attention-producer
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Decode cand66 slower than cand64 (2026-10-29). Prefill MoE GEMMs (2026-10-25, bitwise
      equal): T=3012 985 -> 1033 us, T=16384 3115 -> 4360 us, killed"
lineage:
  origin: FlashAttention-3 inter-warpgroup ping-pong scheduling (Shah, Bikshandi, Zhang, Thakkar,
    Ramani, Dao), protocol taken from flash-attention hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp;
    NVIDIA CUTLASS's Pingpong warp-specialized kernel schedule for the prefill attempt
  credit:
    - Jay Shah
    - Ganesh Bikshandi
    - Ying Zhang
    - Vijay Thakkar
    - Pradeep Ramani
    - Tri Dao (Dao-AILab)
    - NVIDIA CUTLASS
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/Dao-AILab/flash-attention
    - https://pytorch.org/blog/cutlass-ping-pong-gemm-kernel/
---

## What it does

A W4A16 MoE GEMM on Hopper that feeds wgmma from registers (the RS form) has to convert 4-bit E2M1 weights to BF16 on
CUDA cores inside the same consumer warpgroups that issue the MMAs. In a cooperative schedule both consumer warpgroups
convert, then both issue wgmma, then both wait, so the tensor cores idle during conversion and the CUDA cores idle
during the MMAs. Ping-pong staggers the two warpgroups by half a step: while warpgroup 0's wgmmas run, warpgroup 1
converts its next fragments, and then they swap. FlashAttention-3 uses this to overlap softmax with GEMM and reports
gains of about 10% when the two phases cost about the same.

The Muse team tried it twice on the H200, once in the hand-written decode MoE kernel and once in the CUTLASS grouped
GEMM used for prefill. Both were slower, and a timing probe on the prefill kernel showed conversion was not the term
that bound it.

## How it works

**FA3 protocol (used for decode cand66).** Two named barriers, one per MMA warpgroup (ids 8 and 9 here, because ids 0-7
were already in use in cand64). For each step, which in cand64 is one wgmma commit group:

```
bar.sync(own_id, 256)                  // wait for my turn
wgmma.fence; wgmma batches over k; wgmma.commit_group   // issue, do not wait
bar.arrive(other_id, 256)              // hand the tensor cores to the other warpgroup
warpgroup_wait                         // wait for my MMAs
CUDA-core work (E2M1 dequant of the next fragments, bookkeeping)
```

At the start the first MMA warpgroup self-arrives on its own barrier so it can go first. After the loop, one extra
arrive releases the other warpgroup's last `bar.sync`. There is no runtime guard: both warpgroups must execute exactly
the same number of steps on every path, or the kernel deadlocks. cand64 satisfied this because both warpgroups run the
same stage sequence.

cand64 itself was the 2-consumer-warpgroup variant of the Muse WGS MoE kernel: 8 consumer warps as 2 warpgroups with 2
64-row pieces each, a producer padded to a warpgroup with `setmaxnreg`, and named barriers `3 + wg` for the
per-warpgroup fixup. Its core-loop microbenchmark (2 consumer warpgroups x 2 pieces of a 256-row unit, setmaxnreg
40/232) streamed 594 MB in 140.5 / 140.2 / 151.9 / 168.7 / 196.1 us at N = 8 / 16 / 32 / 48 / 64 tokens, against
158.1 / 168.0 / 186.1 / 208.8 / 231.4 us for the then-current 4-warpgroup shape and a bare stream of 137.2 us. On
verify-32's job mix the core loop went 190 -> 164 us, which set the target for the real kernel (verify-32 about 170 us,
from 196). The real cand64 build carried far more per-stage bookkeeping than the microbench's 459-instruction loop, and
cand65's deeper pipelines serialized at 232 registers, which is why ping-pong came up as a rescue.

**CUTLASS Pingpong (used for prefill).** A template change in the CUTLASS ptr-array grouped mixed-input MoE: switch the
kernel schedule from the cooperative one to `KernelPtrArrayTmaWarpSpecializedPingpong` with 128 weight rows per
warpgroup tile. In Pingpong each consumer warpgroup owns a whole output tile and the two alternate their mainloops
through an ordered barrier, so one converts E2M1 while the other's wgmma runs. An earlier 64-row Pingpong configuration
had failed on scale-byte alignment; 128 rows avoided it.

## Why it fits the hardware and the model

Ping-pong pays when a warpgroup's work splits into a tensor-core phase and a CUDA-core phase of similar length that can
run on different pipes. FA3's softmax/GEMM split has that shape. W4A16 MoE has it only on paper: the E2M1 -> BF16
conversion runs on the integer and FP16 ALU pipes while the MMA runs on the tensor pipe, but at decode sizes (N = 8-32
tokens per expert) the wgmmas are tiny, so the MMA phase is short and the loop is bound by instruction issue and
per-stage bookkeeping. A prior bf16 ping-pong by Dev 1 at N = 8-32 had already missed by more than 2x because decode and
wgmma issue did not overlap. At prefill (N = 128) the MMA phase is longer, which was the reason to try again there.

## Results

All on H200, Muse Spark challenge model, measured by the Muse team.

| attempt | date | baseline | ping-pong | verdict |
|---|---|---|---|---|
| decode cand66 (FA3 protocol on cand64) | 2026-10-29 | cand64 | slower than cand64 | rejected |
| prefill CUTLASS Pingpong, T = 3012 (MoE GEMM sum) | 2026-10-25 | 985 us | 1033 us | killed |
| prefill CUTLASS Pingpong, T = 16384 | 2026-10-25 | 3115 us | 4360 us at TN 128 | killed |

The prefill prediction had been MoE GEMMs 986 -> 720-820 us (+2.4 to +3.8% on the turn-4 score), with a kill rule of a
GEMM sum above 900 us or any output difference beyond the check. The output was bitwise equal, so the loss is purely
schedule.

A no-decode timing probe (job claude-dev2-prefill-nd, conversion removed, output wrong, timing only) bounded what any
conversion overlap could buy: T = 3012 988 -> 843 us (-15%), T = 16384 3239 -> 2955 us. Even removing the conversion
entirely leaves most of the GEMM time, so hiding it with ping-pong could never reach the predicted 720-820 us.

For decode, the STRATEGIES notes judged that ping-pong alone or cutting cand64's per-stage bookkeeping alone would land
near cand52 (213 -> about 195 us at verify-32), and both together would be needed to beat it. cand66 tested ping-pong
alone and lost.

## Tradeoffs and pitfalls

- Run a no-decode (or no-math) timing probe before building an overlap scheme. It shows the largest saving overlap can
  give; on Muse prefill it was 15% at best, well short of the predicted 17-27%.
- Both warpgroups must run identical step counts. Any data-dependent early exit, ragged tail or per-warpgroup expert
  count breaks the barrier pairing and hangs the kernel.
- Named barrier ids collide with ones the kernel already uses; cand64 had ids 0-7 taken, so cand66 used 8 and 9.
- At small N per expert the wgmmas are too short to hide a conversion phase behind, and staggering the warpgroups adds
  barrier latency per step. The decode kernel was issue-bound, not pipe-bound.
- The loss grew with T: +5% at T = 3012 but +40% at T = 16384 (3115 -> 4360 us at TN 128). The notes do not say why;
  Pingpong gives each warpgroup its own output tile, so tile count and balance differ from the cooperative schedule,
  which is one plausible cause to check before retrying.
- CUTLASS Pingpong with 64-row warpgroup tiles failed on scale-byte alignment for group-16 E4M3 scales; 128 rows were
  needed.
- The alternative the prefill notes ranked next was moving dequant into a producer warpgroup that writes BF16 to
  shared memory and running SS wgmma 128 x 256 ([dequant-to-smem-ss-wgmma](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)), to be built only if conversion overlap
  proved to be the binding term, which the probe showed it was not.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [Deep Dive on CUTLASS Ping-Pong GEMM Kernel - PyTorch](<https://pytorch.org/blog/cutlass-ping-pong-gemm-kernel/>)

## Related techniques

- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<../attention-kernels/fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<./graph-safe-custom-w4a16-expert-kernel.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)

<!-- END GENERATED REFERENCES -->
