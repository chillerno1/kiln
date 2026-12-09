---
id: setmaxnreg-producer-consumer-register-split
name: setmaxnreg register rebalancing between producer and consumer warpgroups
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - moe
  - gemm-gemv
summary: In warp-specialized Hopper kernels the producer warpgroup gives registers back with
  setmaxnreg.dec so the MMA warpgroups can grow with setmaxnreg.inc; the total is fixed by the
  launch allocation and by the 16,384-register file of each SM sub-partition, and ptxas silently
  drops or mis-checks it in several cases.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
hardware_features:
  - setmaxnreg.inc / setmaxnreg.dec (sm_90a)
  - warp specialization
  - register file 64K per SM, 16,384 per sub-partition
  - wgmma async groups
  - __launch_bounds__
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: compute
related:
  - warp-specialized-attention-producer
  - producer-warp-load-ownership
  - launch-bounds-register-cap-occupancy
  - warpgroup-pingpong-moe-gemm
  - fa3-intra-warpgroup-pipelining-pingpong
  - ptxas-wgmma-serialization-avoidance
  - two-warpgroups-per-kv-head-alternate-stages
  - sass-resource-build-gate
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "attention verify16/32 full: setmaxnreg off 100.0 -> 364.1 us / 184.9 -> 721.7 us; MoE core
      microbench with 40/232 split 158.1-231.4 -> 140.5-196.1 us at N 8-64; register donation on the
      18-warp WGS core rejected (0.949/0.942 at GS4)"
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: "reference: ptxas pitfalls C7508 and C7602 collected for future warp-specialized kernels;
      lesson 30 (launch-allocation budget) after a hung 600 s queue slot"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: WGS setmaxnreg balance .9994/.9996 (reconvergent version spilled 224 B; with whole-job
      activation reuse .939); full-verify 132 CTA consumer 232/producer 32 .8255/.8181
lineage:
  origin: "setmaxnreg is an NVIDIA PTX instruction for sm_90a, used by CUTLASS's warp-specialized
    Hopper mainloops (12 warps: 2 MMA warpgroups at 232 + a producer warpgroup at 40). The Muse
    attention use is vjeux's public okc-2026 kernel; the register-file sub-partition rule and the
    donation negative results are our own; the ptxas pitfalls are from NVIDIA developer forum
    threads."
  credit:
    - NVIDIA (PTX ISA, CUTLASS)
    - vjeux (Christopher Chedeau)
    - Muse decode-wf / WGS team (Claude and Codex sessions)
    - NVIDIA developer forum posters
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
    - https://forums.developer.nvidia.com/t/hopper-launch-bounds-and-setmaxnreg-conflicts/317408/2
    - https://forums.developer.nvidia.com/t/ptxas-says-registers-not-enough-for-m64n256k32-integer-wgmma-after-setting-regcount-from-128-to-200-by-setmaxnreg-inc/366875
    - https://forums.developer.nvidia.com/t/setmaxnreg-ignored-unable-to-determine-register-count-at-entry/361145
    - https://forums.developer.nvidia.com/t/sm90-setmaxnreg-will-change-occupancy-dynamically/302068
    - https://github.com/NVIDIA/cutlass
    - https://github.com/vjeux/okc-2026
---

## What it does

A warp-specialized kernel splits a CTA into a producer (one warpgroup, or a few warps, that issues TMA or
`cp.async` loads) and consumer warpgroups that run wgmma and the epilogue. The producer needs few registers; the
consumers need many for their accumulators. Registers are allocated per thread at launch, uniformly, so without help
every warp gets the same count and either the consumers spill or occupancy drops.

`setmaxnreg` (PTX, sm_90a only) lets a warpgroup change its own register count at run time: the producer executes
`setmaxnreg.dec.sync.aligned.u32 N` to release registers, and the consumers execute `setmaxnreg.inc.sync.aligned.u32 M`
to take them. CUTLASS's Hopper mainloops are the reference design: 12 warps, a producer warpgroup at 40 registers
and two MMA warpgroups at 232.

## How it works

The budget has two hard limits.

1. **The launch allocation.** setmaxnreg moves registers inside what the CTA got at launch; it never grows it.
   Every `.inc` must be paid by `.dec`s of the same total, or the `.inc` blocks forever. For the CUTLASS split:
   128 x 40 + 256 x 232 = 64,512 registers, which is exactly 384 threads launched at 168.
2. **The sub-partition register file.** An SM's 65,536 registers are split across 4 sub-partitions of 16,384, and
   a CTA's warps are spread over the 4. With W warps, some sub-partition holds ceil(W / 4) of them, so the
   per-thread cap is 16,384 / (ceil(W / 4) x 32), rounded down to a multiple of 8. At 18 warps (the Muse WGS MoE: 16
   consumer + 2 producer warps) 5 warps land on some sub-partitions: 16,384 / 160 = 102, so 96 registers. At 12
   warps (3 per sub-partition: one producer warp at 40 and two consumer warps at 232) the CUTLASS split fits:
   40 x 32 + 2 x 232 x 32 = 16,128.

Values must be multiples of 8 in [24, 256]. The instruction is warpgroup-aligned: all 128 threads of a warpgroup
execute it together.

**vjeux's attention verify kernel (`OKC_SETMAXNREG`, `OKC_PREGS`).** 384 threads (one producer warpgroup, two
consumer warpgroups), 2 CTAs per SM, 114.7 KB shared memory each, launched at about 80 registers per thread on
average. The producer decrements to a small count and the consumers increment, so the consumers hold 104 or more
registers while 2 CTAs still fit per SM.

**CUTLASS-style split for the MoE W4A16 core (`core2/corebench.cu`).** 2 consumer warpgroups, each taking 2
64-row pieces of the 256-row unit, plus a producer warpgroup, setmaxnreg 40 / 232, pool exact at 384 threads, GS 2,
depth 1. At 232 registers the consumers can keep up to 7 wgmma groups in flight, where the 18-warp WGS core at 96
registers could keep only one (deeper waits serialized the wgmmas, ptxas warning C7511).

## Why it fits the hardware and the model

Decode-sized MoE and attention kernels on H200 are latency-bound: the consumers need deep async wgmma pipelines
(many accumulators live at once) to hide the decode-to-wgmma dependency, and that is a register problem. setmaxnreg
is how a Hopper kernel gets both a dedicated producer and fat consumers without dropping to one CTA per SM. It does
nothing on sm_80 or sm_120 (consumer Blackwell), which have no setmaxnreg.

## Results

| Kernel | Change | Measured |
|---|---|---|
| vjeux attention, verify16 full / verify32 full (H200, reps=30) | `OKC_SETMAXNREG=0` (no rebalancing) | 100.02 -> 364.11 us / 184.94 -> 721.70 us (speedup 0.275 / 0.256), outputs identical |
| same | `OKC_PREGS=24` | neutral: 99.58 -> 99.52 us / 184.13 -> 184.32 us |
| same | `OKC_PREGS=40` | 99.50 -> 145.65 us / 184.94 -> 282.91 us (0.68 / 0.65): consumers starved |
| same | `OKC_PREGS=16 / 20 / 28` | fail in ptxas (not multiples of 8 >= 24) |
| same | `OKC_NP8=64` producer threads | built, then hung until the 1,450 s deadline; 96 and 160 fail a static_assert; 256 fails register allocation; only 128 works |
| MoE core microbench (decode-wf, 2026-10-29) | 2 consumer WGs at 232 + producer WG at 40 vs today's shape | per 594 MB: 140.5 / 140.2 / 151.9 / 168.7 / 196.1 us at N 8 / 16 / 32 / 48 / 64 vs 158.1 / 168.0 / 186.1 / 208.8 / 231.4 (bare stream 137.2); v32 job mix 190 -> 164 us |
| MoE real kernel cand64 | same structure | computes ~12% slower per stage than the microbench (x-ring waits, LDS and address work, deferred flush add ~15% instructions; 2 warps per sub-partition vs 4 leave dependency chains exposed, IPC 0.57 vs 0.70) |
| MoE cand65 | deeper pipelines at 232 | serialized |
| MoE 4-warpgroup WGS incumbent (hj lanes, Oct 31 to Nov 3) | donate producer registers: consumer 112 / producer 32, the exact 61,440-register pool | narrow GS4 0.9488 / 0.9416 at M128 / M256; plain GS2 0.9926 / 0.9934. Rejected. |
| same | full-producer-WG donation, GS4 | 112-register consumers spill 8 B; spill-free repair loses 5.413% at M256 |
| same | fold producers into 16 warps (Folded16) | native GS4 loses ~30% at M128 / M256 |

**Muse decode layer (Nov 2-3, 2026).** A balanced setmaxnreg producer warpgroup for the WGS (pad 576 -> 640 threads, 128 producers drop 96 -> 64 registers, 512 consumers rise 96 -> 104, 61,440 total) was flat (.9994/.9996), and its reconvergent form spilled 224 B. A full-verify attention grid with one resident CTA per SM (consumer 232, producer 32 registers) was spill-free and lost .8255/.8181: same 330.9 MB HBM, active warps 35.77% -> 18.74%, achieved HBM 3.487 -> 2.891 TB/s.

## Tradeoffs and pitfalls

- **setmaxnreg cannot raise the total.** A 640-thread CTA launched at 96 registers whose consumers asked for 120
  hung forever and cost a 600 s judge queue slot (supervisor lesson 30); cand63 hung the same way. Budget
  threads x launch registers per warpgroup before building.
- **Count warps per sub-partition first.** 18 warps cap every thread at 96 no matter how setmaxnreg moves things;
  GS > 2, deeper wgmma groups and register retention all failed on the WGS core for this reason.
- **ptxas drops it silently without full launch bounds** (warning C7508, "'setmaxnreg' ignored; unable to determine
  register count at entry", seen with `__launch_bounds__(32)`). Give both maxThreads and minBlocks (for example
  `(512, 4)`) or pass `-maxrregcount`, so ptxas knows the entry count.
- **ptxas checks each wgmma against the entry register count, not the raised one** (error C7602 "Insufficient
  registers (128)" for s8 m64n256k32 after `setmaxnreg.inc` to 200 under `__launch_bounds__(512, 1)`; reproduces on
  CUDA 12.8 and 13.2; NVIDIA bug 6089012). Workaround: split into 2 x m64n128k32. A forum reply suggests splitting
  roles on `threadIdx.x < 256` rather than `threadIdx.y`, so ptxas can prove warpgroup alignment.
- Producer counts that do not match the kernel's setmaxnreg assumptions can hang rather than fail (NP8=64).
- A producer that keeps more registers than it needs starves the consumers: PREGS=40 cost 32 to 35% on the
  attention kernel, while 24 was neutral.
- A microbench of the core loop overpredicts unless it carries the real loop's per-stage bookkeeping and the same
  warps per sub-partition (MODEL.md invariant 19).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [1. Introduction — PTX ISA 9.5 documentation](<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>)
- [Hopper __launch_bounds__ and setmaxnreg conflicts?](<https://forums.developer.nvidia.com/t/hopper-launch-bounds-and-setmaxnreg-conflicts/317408/2>)
- [PTXAS says registers not enough for m64n256k32 integer wgmma after setting regcount from 128 to 200 by setmaxnreg.inc](<https://forums.developer.nvidia.com/t/ptxas-says-registers-not-enough-for-m64n256k32-integer-wgmma-after-setting-regcount-from-128-to-200-by-setmaxnreg-inc/366875>)
- ['setmaxnreg' ignored; unable to determine register count at entry](<https://forums.developer.nvidia.com/t/setmaxnreg-ignored-unable-to-determine-register-count-at-entry/361145>)
- [Sm90: setmaxnreg will change Occupancy dynamically?](<https://forums.developer.nvidia.com/t/sm90-setmaxnreg-will-change-occupancy-dynamically/302068>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<./producer-warp-load-ownership.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)](<../moe/warpgroup-pingpong-moe-gemm.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<../attention-kernels/fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<../attention-kernels/two-warpgroups-per-kv-head-alternate-stages.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)

<!-- END GENERATED REFERENCES -->
