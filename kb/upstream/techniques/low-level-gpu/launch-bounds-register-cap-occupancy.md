---
id: launch-bounds-register-cap-occupancy
name: Register caps and smaller per-warp work to raise occupancy class
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - linear-attention-ssm
  - attention-kernels
summary: Cap registers with __launch_bounds__(threads, minBlocks) or shrink each warp's work so one
  more CTA (or 4x the warps) fits per SM; across these projects, changes that moved a kernel to a
  higher occupancy class were the tuning wins that held, while caps that forced spills always lost.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - V100-SXM2-32GB (sm_70)
  - RTX 3090 (sm_86)
hardware_features:
  - 64K-entry 32-bit register file per SM
  - __launch_bounds__ min blocks per SM
  - ptxas register allocation
  - occupancy
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - MoE expert LUT GEMV
  - FP8 verify attention
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.5-9B Q4_K_M GGUF (unsloth)
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - setmaxnreg-producer-consumer-register-split
  - sass-resource-build-gate
  - cluster-occupancy-query
  - grid-underfill-more-ctas
  - littles-law-bytes-in-flight-weight-streaming
  - opaque-pins-and-warp-uniform-indices
  - move-thread-arrays-to-lds-to-avoid-spill
  - gdn-scan-input-prefetch-smem-cut
  - cp-async-weight-staging-bytes-in-flight
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "verify attention at 134 regs fell to 1 CTA/SM and ran 45% slower; __launch_bounds__(256,2)
      holds 128 regs, 0 spills: v16 full 162.6 -> 156.3 us, judge-like 1.678 -> 1.699 (+1.3%)"
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "H100, one 48-value-head GDN layer, 4,096 tokens: scan4 429 -> 321 us (32 heads: 217 -> 202
      us), with the barrier merge; RTX 5090 within noise"
  - project: sass
    status: default
    date: 2026-10-13
    result: "171 -> 168 registers, 8 B stack, 3 blocks/SM: a further -3% kernel time on RTX 5090;
      minBlocks that spill lose 10-50%"
  - project: volta
    status: default
    date: 2026-10-21
    result: "one 32-row group per warp: 170 -> 64 registers, ~550 -> ~680 GB/s on V100
      (tests/split_test.cu)"
  - project: q4x
    status: superseded
    date: 2026-12-03
    result: 1 warp per block raised occupancy 4x but left lanes idle (33% achieved occupancy); replaced
      by 4-warp split-K, 5.41 -> 3.87 ms
lineage:
  origin: Standard CUDA practice (__launch_bounds__ is a CUDA C++ qualifier); each project found its
    specific cap by reading ptxas register counts after a regression or an unexpected fast build.
    Original to the project's projects as applied.
  credit:
    - Muse Dev 1 / Dev 3 (attention)
    - project contributors (pocket-engine, Volta Main, SASS Lab sessions)
    - q4x agent swarm
  confidence: high
  source_urls:
    - https://forums.developer.nvidia.com/t/hopper-launch-bounds-and-setmaxnreg-conflicts/317408/2
---

## What it does

Occupancy on NVIDIA GPUs moves in steps. An SM has 65,536 32-bit registers, so a kernel's resident CTA count is
`floor(65536 / (threads_per_CTA x regs_per_thread))` (rounded to the allocation granularity), and the same bound
applies to shared memory and the CTA/warp limits. A kernel at 129 or 134 registers with 256 threads fits one CTA
per SM; at 128 it fits two. That one-register difference can halve the warps available to hide memory or
pipeline latency.

The technique has two forms:

1. **Register cap.** Add `__launch_bounds__(maxThreads, minBlocksPerSM)` so ptxas must fit `minBlocksPerSM` CTAs,
   which caps registers per thread. It works when ptxas can meet the cap without spilling (or with a trivial stack
   frame).
2. **Shrink per-warp work.** When a cap would spill, reduce what each warp holds: one row group per warp instead of
   four, so the kernel naturally needs fewer registers and more warps fit.

The Muse supervisor's register of open questions recorded the cross-board pattern on 2026-10-26: "Only
occupancy-class changes ever won." Every promotable gain that day changed CTAs per SM (MoE nt2 KC256/S4 at 2
CTAs/SM +5.5% at d16; bs8 tiles +3.7%; decode nt1 512-2 +0.8%), while single-step stage count, chunk size, split
and plan-literal changes lost or were noise. The same register closed the megakernel question the other way: a
persistent whole-layer kernel bought nothing over PDL edges that stream weights before `griddepcontrol.wait`
(persistent 56.9 us vs PDL-separate 57.2 us at d1), and PDL edges pay only when the predecessor is latency-bound on
few SMs. Fusing into tuned hot kernels went 0 for 4 on decode (LESSONS 51), so occupancy-class and launch-edge
changes were the cheaper levers. (The same file also records the dense BF16 weights at 10.46 bits/weight of entropy
against 12.02 stored, a bound for weight compression rather than for occupancy.)

## How it works

The recipe each project followed:

1. Build with `-Xptxas -v` (or read `cuobjdump --dump-resource-usage`) and note registers, stack frame and spill
   bytes per kernel.
2. Compute the occupancy class: `regs x threads` against the 64K register file, and check shared memory per CTA
   against the per-SM budget. Find the register count that drops you one class (for 256 threads and 2 CTAs/SM it is
   128; for 128 threads and 3 CTAs/SM it is 170, ptxas rounds to 168).
3. Add `__launch_bounds__(T, B)` with the target `B`. Rebuild and require 0 spill bytes. A small stack (8 B in the
   sass-lab case) can be acceptable; spills into local memory in the hot loop are not.
4. If the cap spills, restructure instead: give each warp less state. Volta's lookup kernel `vlut_mm<FMT, NT, R>`
   is instantiated with `R = 1` (one 32-row group per warp), guarding row groups past N because 576-row
   tensor-parallel slices are not a multiple of 4 row groups.
5. Measure the kernel and the model step. Make the cap a build gate so a later edit that adds registers cannot
   silently drop the class again ([sass-resource-build-gate](<../methodology/sass-resource-build-gate.md>)).

Examples from the code:

```cuda
// Muse verify attention (fused.cu), MINB = 2 for the verify config
__global__ void __launch_bounds__(Cfg<L, MT, KS, S>::THREADS, Cfg<L, MT, KS, S>::MINB) fused_attn(...);

// sass-lab q6_lb3.h: only qtile_q6_k_32 gets minBlocks 3
#define QTILE_LB(T, MT) __launch_bounds__(128, ((MT == 32 && T == T_Q6_K) ? 3 : 0))
```

## Why it fits the hardware and the model

The kernels that gained were latency-bound, not throughput-bound: Muse's FP8 verify attention is issue/latency
bound per warpgroup, so a second resident CTA supplies independent warpgroup chains; pocket-engine's GDN chunked
scan on H100/B200 is a sequential per-chunk recurrence with barriers, so a second block per SM overlaps one
block's barrier waits with the other's math; Volta's LUT expert kernel is "limited by load latency at its
occupancy" and needs more warps with loads in flight (see [littles-law-bytes-in-flight-weight-streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)).

It does not help when the kernel is bound by something occupancy does not touch. On the RTX 5090 the same GDN scan
change was within noise because the scan there is tensor-core-throughput bound (f32-accumulate mma at half rate;
`math_pipe_throttle` dominates the stall profile). On H200 the Muse supervisor's sweep (Dev C, 2026-10-26) found
occupancy did not help the gemv12 projection kernel: 2 CTAs/SM with halved rings stayed within +-0.7% at m1 and lost
3-5% at m8, so its 48% of DRAM peak was not an in-flight-bytes limit.

## Results

| Project | Kernel / hardware | Change | Measured |
|---|---|---|---|
| muse-kernel | FP8 verify attention, H200 | `__launch_bounds__(256, 2)`: 2 x 256 threads x 128 regs = exactly 64K | without it 134 regs, 1 CTA/SM: v16 full 162.6 -> 235 us raw (+45%). With it, 0 spills: v16 full 162.6 -> 156.3 us, v32 full 305.6 -> 292.2 us, sliding -2 to -2.5%; judge-like 1.678/1.673 -> 1.699/1.696; submitted at 1.695x (job 0ff9f0f0) |
| pocket-engine | `gdn_scan2` / `gdn_scan4`, H100 and B200 | `__launch_bounds__(256, 2)`: 129 -> 128 regs, 2 blocks/SM, no spills; landed together with folding three per-chunk barriers into one | H100, one 48-head layer of 4,096 tokens: 429 -> 321 us; 32 heads: 217 -> 202 us. At 129 registers Qwen3.8-27B's 192 blocks ran in two waves. RTX 5090: within noise |
| sass | `qtile_q6_k_32`, RTX 5090, Qwen3.5-9B Q4_K_M | `__launch_bounds__(128, 3)`: 171 -> 168 regs, 8 B stack | a further -3% on that kernel |
| sass | `q4_k_32`, `qmma` | minBlocks 4 (q4_k_32), 8/5/6 (qmma), both spill | -10%; -33% to -50% (rejected) |
| volta | LUT expert GEMV, V100 | R = 1 row group per warp: 170 -> 64 regs, 4x the warps | ~550 -> ~680 GB/s; a plain read of the same layout reaches ~850 GB/s. Dense 8-token matmuls: R = 1 with the longest K chunk that still gives >= 3 blocks/SM |
| volta | same | capping registers instead of shrinking work | spills and runs slower |
| q4x | `moe_trellis_inner`, RTX 3090, Qwen4-35B-A3B | 1 warp per block | occupancy up 4x on paper, 33% achieved, idle lanes; superseded by 4-warp split-K (5.41 -> 3.87 ms) |

## Tradeoffs and pitfalls

- **Spills erase the gain.** Every cap that forced spills lost: sass-lab -10% to -50%, Volta slower, and Volta's
  3-6-stage prefetch rings spilled at a 128-register cap. Treat a nonzero spill count as a failed build.
- **One register matters.** pocket-engine's scan at 129 registers fit one block per SM; the fix was found because a
  build that happened to land at exactly 128 ran anomalously fast on H100. Muse's verify kernel crossed from 128 to
  134 through an unrelated change (the V-transpose rewrite) and lost 45% before anyone looked at register counts.
  Check ptxas output on every change to a hot kernel.
- **The cap forces rematerialization.** Under Muse's 128-register cap, ptxas re-derives addresses every stage: the
  attention count check found ~100 of 400 instructions per warp-stage were integer address work (5 `S2R SR_TID`, 3
  magic-multiply modulos, 12 `R2UR`), and the edge-mask path sits right at the cap. See
  `loop-invariant-address-hoisting` and [opaque-pins-and-warp-uniform-indices](<./opaque-pins-and-warp-uniform-indices.md>).
- **More warps with the same bytes in flight is not a win.** dsx's two-warps-per-tile-pair T16 split raised
  occupancy 21 -> 41% but halved each warp's bytes in flight, so the SM total stayed the same and the extra
  instructions made it slower (640 -> 535 GB/s). Named barriers (`bar.sync id, 64`) in that variant also capped
  occupancy at one block per SM (`launch__occupancy_limit_barriers = 1`).
- **Fewer warps per block can idle lanes.** q4x's 1-warp blocks raised theoretical occupancy but left lanes idle;
  split-K across 4 warps was the better shape.
- **The effect is hardware-specific.** The GDN scan cap only showed on datacenter GPUs. Re-measure per target.
- **setmaxnreg works inside the launch allocation.** In warp-specialized Hopper kernels, `setmaxnreg` can move
  registers between warpgroups but cannot exceed `threads x launch registers`; a 640-thread CTA at 96 registers hung
  when consumers asked for 120 (supervisor LESSONS 30). `__launch_bounds__` and `setmaxnreg` interact; see
  [setmaxnreg-producer-consumer-register-split](<./setmaxnreg-producer-consumer-register-split.md>) and the NVIDIA forum thread in the lineage.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hopper __launch_bounds__ and setmaxnreg conflicts?](<https://forums.developer.nvidia.com/t/hopper-launch-bounds-and-setmaxnreg-conflicts/317408/2>)

## Related techniques

- [setmaxnreg register rebalancing between producer and consumer warpgroups](<./setmaxnreg-producer-consumer-register-split.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [Query cluster occupancy before choosing cluster layouts](<./cluster-occupancy-query.md>)
- [Fix grid underfill so small kernels cover every SM](<./grid-underfill-more-ctas.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<./move-thread-arrays-to-lds-to-avoid-spill.md>)
- [GDN scan cp.async chunk prefetch and shared-memory cut](<../linear-attention-ssm/gdn-scan-input-prefetch-smem-cut.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)

<!-- END GENERATED REFERENCES -->
