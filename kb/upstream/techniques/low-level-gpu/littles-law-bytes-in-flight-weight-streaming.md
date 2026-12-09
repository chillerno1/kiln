---
id: littles-law-bytes-in-flight-weight-streaming
name: Little's-law bytes-in-flight sizing for HBM weight streaming
category: low-level-gpu
secondary_categories:
  - methodology
  - gemm-gemv
summary: Size a weight-streaming kernel's load pipeline (LDG, cp.async, TMA/bulk rings) so each SM
  keeps bandwidth x latency / SMs bytes outstanding, using measured per-mechanism bandwidth curves
  to choose ring depth, copy size and CTAs per SM.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
  - H200 (sm_90a)
  - H100 (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - cp.async (LDGSTS) 16 B
  - cp.async.bulk 1D bulk copy
  - TMA tensor copies
  - mbarrier rings
  - LDG.128
  - ld.global.nc.L1::no_allocate
  - HBM3e 4.8 TB/s
  - GDDR7 1.79 TB/s
model_features:
  - streamed-once MoE expert weights (6 picks per layer)
  - batch-1 decode GEMVs
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - cp-async-weight-staging-bytes-in-flight
  - mbarrier-ring-protocol
  - tma-copy-granularity-cost
  - achievable-rate-reference-microbenchmarks
  - fixed-cost-decomposition-streaming-kernel
  - launch-bounds-register-cap-occupancy
  - load-cache-path-qualifiers
  - l2-weight-prefetch-into-idle-bubbles
  - cta-contiguous-weight-ranges
  - roofline-bytes-per-token-decode-model
  - vector-width-global-accesses
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "RTX 5090 ncu, t16d_gemv_3 gate/up K1.5: 34.5 -> 21.0 us, 401 -> 640 GB/s DRAM; with x
      staging and offset hoisting the six-expert layer call went 95.4 -> 54.2 us; ~1.1% model-level
      decode on the 3090"
  - project: muse-kernel
    status: default
    date: 2026-10-28
    result: "H200 2 GB cold read: LDG.128 4.448 TB/s, cp.async ring 4.481, 1-D bulk 64K x 2 slots 4.489
      (theoretical 4.81); 283 MB only 3.76-3.81 TB/s; empty launch 3.6 us"
  - project: muse-serving
    status: planned
    date: 2026-11-16
    result: our 2-D tensor-map qkv probe read 37.7 MB in 12.16 us vs ~10.4-11.4 us the external model
      allows; GO <= 11.0 us, KILL >= 11.8 us
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: "H200 cold read-only streams: 8 / 16 / 36 / 72 / 144 MiB at best 1.860 / 2.560 / 3.335 /
      3.889 / 4.233 TB/s; best 36 MiB schedule 3.471 TB/s vs a 3.840 TB/s target, so the 80%-of-peak
      QKV GEMM target was closed as unreachable at that footprint"
  - project: volta
    status: rejected
    date: 2026-10-22
    result: "V100: deeper prefetch rings (2-6 units ahead) slower, spilled at a 128-register cap; the
      1-token expert pass was bound by 4-byte loads (14.4 us vs 10.5 us with 16-byte loads for the
      same bytes)"
lineage:
  origin: Little's law (queueing theory) applied to GPU memory systems; H100/H800 latency and TMA
    characterizations from Luo et al. (arXiv 2501.12084), arXiv 2608.15764 and Bose, Avalos Baddouh,
    Pan and Rogers (arXiv 2610.34907); H200 ring curves from emeraldant, lee101, chenwainuo,
    PhilippMarquardt and infraax; the dsx and Muse measurements are original
  credit:
    - Luo et al.
    - Bose, Avalos Baddouh, Pan, Rogers (Purdue)
    - Sim-FA authors
    - emeraldant
    - lee101
    - chenwainuo
    - Philipp Marquardt
    - infraax
    - Xuefeng-Zhu
    - tie-pilot-qxw
    - project contributors (dsx)
    - Muse Dev A / decode-wf lane
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2501.12084
    - https://arxiv.org/abs/2610.34907
    - https://arxiv.org/html/2608.15764
    - https://github.com/PhilippMarquardt/kernel-development
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://github.com/tie-pilot-qxw/h100-roofline
    - https://sysml.cs.princeton.edu/blogs/memory-bound-kernels.html
---

## What it does

A kernel that streams weights from DRAM reaches peak bandwidth only if enough load requests are outstanding to
cover the DRAM round trip. Little's law gives the number: bytes in flight = bandwidth x latency. Divided by the SM
count, it says how many bytes each SM must have requested but not yet received at every moment. A kernel called
"memory-bound" that reaches 23-40% of peak usually fails this test: each warp issues one iteration's loads,
waits for them, computes, and only then issues the next, so the SM never has enough requests in flight.

The technique is to compute that target first, then compare it to what the kernel actually keeps outstanding
(loads per thread x threads resident per SM, or ring slots x slot size for an async copy ring), and redesign the
load pipeline to meet it: multi-stage `cp.async` into shared memory, a TMA / `cp.async.bulk` ring on mbarriers, or
more independent vector loads per lane.

## How it works

**1. Measure latency and bandwidth on the target.** dsx measured unloaded DRAM latency on the RTX 5090 with a single
thread chasing a random cycle through 1 GiB (`gpu_latency`): 320 ns. H100's idle latency is ~353 ns (arXiv
[2608.15764](<https://arxiv.org/abs/2608.15764>), pointer chase over >59 MB). Under load the round trip grows: dsx assumed ~600 ns loaded on the 5090,
the bf16proj research ~700 ns on H100, the X Digest TMA research pass ~1.35 us on H200, and infraax's OKC latency
model ~1.45 us for a loaded global round trip on H200.

**2. Compute per-SM bytes in flight.**

| GPU | bandwidth | latency used | SMs | bytes in flight per SM |
|---|---|---|---|---|
| RTX 5090 (dsx) | 1.79 TB/s | 320 ns unloaded / ~600 ns loaded | 170 | 3.4 KB / ~6 KB |
| H100/H200 (bf16proj research) | 4.3 TB/s | 353 ns idle / ~700 ns loaded | 132 | ~11.5 KB / ~23 KB |
| H200 (TMA paper reading) | 4.8 TB/s | ~1.35 us loaded round trip | 132 | ~48 KiB |
| H200 random KV gathers | 4.8 TB/s | ~1 us | 132 | ~36 KB |

The spread is large because loaded latency rises as the memory system fills. Measured ring curves (step 4) are
more reliable than the formula at the high end: H200 needed far more than the idle-latency estimate.

**3. Count what the kernel keeps in flight.** For dsx's original `t16d_gemv_K2`: 401 GB/s x 320 ns / 170 SMs =
0.75 KB per SM, ~75 B per warp, less than one iteration's 96 B. The SASS showed each iteration's three LDG.32 loads
interleaved with the previous iteration's dp4a, so each warp had about one iteration of loads outstanding, and
with 10 warps per SM that capped throughput.

**4. Redesign the pipeline to cover the gap.**

- *cp.async double buffer (dsx, [revision omitted]).* Each warp streams its two tile columns of the next 256-weight group into
  shared memory with 16-byte `cp.async.cg` copies (`commit_group` / `wait_group`), computing on the current group
  while the next 1.5 KB is in flight. With 10 warps that is up to 15 KB per SM, 4x the Little's-law need. A register
  prefetch of the group's 48 words was tried first and gave only 34.5 -> 30.5 us because the compiler interleaved
  the loads back into the compute.
- *Bulk / TMA ring (Muse).* One producer lane issues 1-D `cp.async.bulk` copies of 16-64 KB into an S-slot ring
  per CTA; consumer warps signal slot release on an mbarrier (see [mbarrier-ring-protocol](<./mbarrier-ring-protocol.md>)). Ring bytes per SM =
  slots x chunk x CTAs per SM.
- *More independent loads per lane (Muse/infraax recipe).* 16 independent 16-byte loads per lane, 8 KB in flight per
  warp, 4 CTAs/SM at 77 registers: ~4.0 TB/s on H200.

**5. Confirm with ncu.** DRAM throughput vs peak, long-scoreboard stalls, sector utilization and warps per SM.
In dsx the cp.async change cut long-scoreboard stalls 11.5 -> 4.3 and lifted sector use of the weight loads from
90% (LDG.32 x 3 a lane) to 100% (LDGSTS 16 B).

## Why it fits the hardware and the model

Batch-1 decode reads every active weight once per token, so expert GEMVs and dense projections are bandwidth
problems on paper. In practice MoE at 6 picks per layer gives each launch only a few MB, few warps per SM, and
short loops, so latency hiding, not bandwidth, sets the speed. Async copies (sm_80+ `cp.async`, sm_90+ bulk/TMA)
are the hardware feature that lets a kernel hold many bytes in flight without spending registers; on V100 (sm_70,
no `cp.async`) the only levers are wider loads and more warps.

## Results

**dsx (DeepSeek-V4.1-Flash, T16 trellis expert GEMV).** Measured on the RTX 5090 with `sudo ncu`
(`gpu_t16 t16_decode_speed`, K1.5 gate/up, 64 experts so nothing stays in L2):

| | original | cp.async ([revision omitted]) |
|---|---|---|
| time / DRAM read | 34.5 us, 401 GB/s (23% of peak) | 21.0 us, 640 GB/s (36%) |
| sector use | 90% (LDG.32 x 3) | 100% (LDGSTS 16 B) |
| warps per SM / issue use | 10.0 / 18% | 10.0 / 34% |
| top stall (long scoreboard) | 11.5 | 4.3 |

With more picks per launch the same kernel reached 630 / 860 / 1006 / 1111 GB/s at 6 / 12 / 24 / 48 picks (36-64% of
peak), showing that after the fix throughput scaled with warps per SM. The follow-ups staged the x rows in shared
memory (e70c24c: t16d_gemv_3 21.0 -> 15.5 us) and computed cp.async offsets once (93979a9: 15.5 -> 14.5 us, 927
GB/s); the integrated kernel took a six-expert layer call 95.4 -> 54.2 us on the 5090. On the 2x RTX 3090 box the
model-level decode gain was ~1.1%, not the microbenchmark's 43% (FINDINGS section 9b, step T). The harvest record
for this work said the Little's-law arithmetic was done for the 3090 (936 GB/s / 82 SMs); the doc itself uses the
5090's 1.79 TB/s and 170 SMs.

**Muse (H200, OKC harness, L2 flushed, median of 7).** `work/membw/membw.cu` measured every load mechanism against
a theoretical 4.81 TB/s (6016-bit bus at 3201 MHz):

| mechanism | best config | 2 GB stream |
|---|---|---|
| LDG.128 grid-stride | 1024 threads, 2 CTAs/SM, U = 4 loads in flight | 4.448 TB/s |
| cp.async 16 B per-thread ring | 1024 threads, 1 CTA/SM, K = 2, S = 6 (160 KB in flight/SM) | 4.481 TB/s |
| 1-D bulk ring, one producer lane | 64 KB chunk x 2 slots (128 KB/SM) | 4.489 TB/s |
| MoE's own pattern | 36 KB x 3 slots, 1 CTA/SM | 4.488 TB/s (4.426 when consumers touch every smem byte) |

Size dependence dominated real kernels: 283 MB streamed at 3.76-3.81 TB/s (77.9-78.9 us), 594 MB at 4.01-4.18 TB/s,
2 GB at 4.29-4.49 TB/s, and an empty launch costs 3.6 us. Dev A's ring probe streamed the decode layer's 167.5 MB
once with an 8 x 16 KB TMA ring in 43.4 us (~3.9 TB/s, vs 34.1 us at nominal), a ~5 us cold intercept per kernel
plus slope; splitting the same bytes into 11 / 6 / 3 phases cost 57.5 / 49.0 / 44.0 us vs 42.9 us in one pass.
A later fit: plain read ~3 us fixed + 3.9 TB/s on the pod; judge-scale cold read 2.6 us + S / 4.6 TB/s for S >= 32
MB. The membw rates (~4.36-4.49 TB/s at judge scale, 91-93% of theoretical) became the streaming rate used in every
Muse floor estimate. The ring probe's 3-point fit (6.3 / 28 / 50 MB) put per-SM DRAM at ~32 KB/us and attributed
~9.3 us of the d1s gap to the read curve itself. The bf16proj research measured that a plain read kernel needs ~64
warps/SM x 16 B per thread to saturate.

The serving track's Astra lane measured the same size effect at the native bank sizes of the decode projections
(Lium H200, Nov 18, cold NCU replays plus graph medians; three read-only kernels with no activations, tensor
instructions or output stores: 264 CTAs x 512 threads of vector loads, 132 CTAs of contiguous 32 KiB bulk TMA chunks,
264 CTAs of interleaved 8 KiB bulk chunks; best of the three per size):

| cold bank | fastest physical DRAM rate | fastest graph median | 80%-of-useful-weight budget |
|---|---|---|---|
| 8 MiB | 1.860 TB/s | 7.712 us | 2.185 us |
| 16 MiB | 2.560 TB/s | 9.472 us | 4.369 us |
| 36 MiB (QKV bank) | 3.335 TB/s | 14.080 us | 9.830 us |
| 72 MiB | 3.889 TB/s | 22.352 us | 19.661 us |
| 144 MiB | 4.233 TB/s | 38.512 us | 39.322 us |

An earlier 8 KiB x 8 bulk control (132 CTAs, eight copies in flight per CTA) reached 3.471 TB/s on the 36 MiB QKV
bank, the best of five read-only schedules, still short of the 3.840 TB/s (80%) target before adding any tensor work.
The marginal rate between 72 and 144 MiB was 4.494-4.653 TB/s, so a 36 MiB read carried another 2.9-3.3 us of ramp
and tail at that rate. The lane's conclusion: at a 36 MiB footprint no measured read path clears 80% of peak, so a
skinny decode GEMM over that bank cannot be priced at the large-transfer rate (see cluster-split-k-skinny-bf16-gemm).

Measured per-kernel achieved rates read from public OKC repos (research subagent, 2026-11-01): infraax's recipe
(16 independent 16-B loads per lane, 8 KB in flight per warp, 4 CTAs/SM at 77 registers) reached ~4.0 TB/s and moved
a 64 MB calibration in 20.4 us (3.29 TB/s including ramp); its latency model uses ~1.45 us for a loaded global round
trip and ~0.5 us for a dequant + mma chain; its achieved rates were best GEMVs 3.6-3.7 TB/s, cuBLAS qkv 2.6-2.8,
random-gather attention 2.9-3.1, MoE dequant + mma.sync ~2 and a bulk-copy mbarrier ring at 1 CTA/SM ~2.4 TB/s. The
Xuefeng-Zhu (XZ) OKC repo measured per projection: pooler M8 BMM 67 MB in 17.56 us (~3.8 TB/s from 64 CTAs), QKV m1
3.15 TB/s, O m1 (16 MB) 2.8, unpooler m1 (8 MB) 2.1, router FP32 m1 1.6 TB/s, so below ~16 MB the per-kernel fixed
cost dominates.

**Outside ring curves used to size Muse rings (H200, cold L2, no compute).**

- [lee101/openkernels](<https://github.com/lee101/openkernels>): 1-D `cp.async.bulk` with >= 16 KB units 4.29-4.43 TB/s vs 2-D TMA 3.96-4.02; one producer
  thread with 2-4 KB units 1.0-2.0 TB/s; 37 KB in flight per SM caps at ~2.4 TB/s; ~147 KB/SM needed for peak;
  16-warp rings of 2.2-9 KB units 4.21-4.35.
- chenwainuo `hbm_ring_bench` (132 CTAs): 8 KB/SM 1.82 TB/s, 32 KB 4.28, 48 KB 4.58, max 4.61; a single issuing
  thread with 8 KB slots stalls at 3.75 while 264 CTAs reach 4.57.
- emeraldant (Guild): ceiling 4.49 TB/s with 8-16 KB bulk copies and >= 72 KB in flight per SM; 4.39-4.44 TB/s with
  LDG.128.
- [PhilippMarquardt/kernel-development](<https://github.com/philippmarquardt/kernel-development>) (`okc-challenge/reports/weight-streaming-limits.md` at cca338a, no licence,
  ideas only): T = 1.7 us + bytes / 4.62 TB/s with plain 1-D bulk copies, 132 CTAs, one contiguous range per CTA,
  36-98 KB units, >= 144 KB in flight per SM, no L2 hint. Muse's 2-D tensor-map qkv probe (128 rows x 128 B boxes
  at a 16 KB row stride on a 144-CTA grid) read 37.7 MB in 12.16 us against ~10.4-11.4 us the model allows; the
  suspected cause is scattered 128 B row pieces. The planned kill test: contiguous ~286 KB slice per CTA as
  32-64 KB bulk copies, GO <= 11.0 us, KILL >= 11.8 us (expected qkv 14.1 -> ~11 us, ~0.19 ms per cycle,
  +0.3-0.5% geomean). The same report's ramp: 14.6 MB in 4.61 us and 24.3 MB in 6.78 us above an empty kernel; and
  `cp.async.bulk.prefetch.L2` issued ahead of a running stream was always slower (4.04 down to 2.53 TB/s).
- [tie-pilot-qxw/h100-roofline](<https://github.com/tie-pilot-qxw/h100-roofline>): TMA bulk reads hit 95% of H100 HBM peak with ~32 SMs; memory-bound tail waves are
  cheap while compute-bound ones cost k/132. Muse used this for prefill overlap reasoning.
- The TMA characterization papers: ~32 KiB in flight per SM saturates H100 HBM (3.2 TB/s, 96%); below 16 KiB TMA's
  small-issue latency is 2-3x LDGSTS; each tensor TMA costs ~170 cycles more than a regular load, ~130 of it
  tensor-map setup that 1-D bulk copies skip. FA3 decode at 92% of HBM peak ties TMA and cp.async within 0.2%; TMA
  cuts load-issue instructions 26-33x, which matters only for issue-bound kernels. Suggested ring: 6 x 18 KB instead
  of 3 x 36 KB (same 108 KB footprint, 90 KB in flight while one slot is consumed), a producer that runs ahead
  into the next job's weights, and one variable-size TMA per job tail. Luo et al. measured bulk, 2-D and 3-D copies
  above 1,800 GB/s on H800, with tall y/z boxes losing bandwidth at 16 KB per load. The ~48 KiB-per-SM H200 figure
  in the table above is the research pass's own inference from the H100 numbers, not a measurement.

**Volta (V100, rejected).** Deeper rings (2-6 units ahead with 16-byte loads), a 128-register cap and smaller K
chunks were all slower in the 1-token expert pass (25-29 us vs an 8.3 us naive floor). The pass was bound by
4-byte loads at low parallelism: a plain stream of the same bytes took 14.4 us at 90 blocks with 4-byte loads vs
10.5 us with 16-byte loads. 3-6-stage rings spilled at 128 registers, and finer K chunks repeated each block's
~2.2 us prologue.

## Tradeoffs and pitfalls

- **Per-thread unrolling of plain loads has a ceiling.** arXiv [2608.15764](<https://arxiv.org/abs/2608.15764>) found H100 `ld.global` with .cg 16-byte
  loads peaks at about K = 2 independent loads per thread (3.05-3.11 TB/s) and drops ~35% at K = 8 as L2 sector
  traffic rises while DRAM bytes stay flat; cp.async reached 2.1-2.9x the matched plain-load kernel at high depth.
  Async copies into shared memory hold bytes in flight without register cost.
- **A single producer thread can cap the ring.** One thread issuing 2-4 KB units reached only 1.0-2.0 TB/s
  (lee101); with 8 KB slots it stalled at 3.75 TB/s (chenwainuo). Use >= 16 KB units or more issuing CTAs.
- **Prefer 1-D bulk copies for contiguous weights.** 2-D tensor-map boxes lose 0.3-0.4 TB/s and pay tensor-map
  setup; keep boxes wide in x. Hopper has no gather TMA, so per-row TMA for random 128 B KV rows probably does not
  help (~170 cycles each); for gathers, add depth with `cp.async.bulk.prefetch.L2` several stages ahead, evict_first,
  and no `L2::256B` hint (attention literature subagent, 2026-10-23). The same survey cited the GLA paged kernel
  and FA4's B200 page-size-1 result (18.6 -> 44.6 TFLOP/s) from cooperative address computation and far page-table
  prefetch, and noted that `ex2.approx.f16x2` on sm_90a compiles to two `MUFU.EX2.F16` + `PRMT`, so it does not
  halve MUFU work.
- **Splitting a row across more warps can keep bytes in flight the same.** dsx's two-warps-per-tile-pair variant
  doubled occupancy (21 -> 41%) but halved each warp's bytes in flight, so the SM total stayed flat and extra
  instructions made it slower (640 -> 535 GB/s, a layer call 60.3 -> 62.2 us). Count bytes, not warps.
- **Short streams lose ~15% to ramp.** Fit a fixed cost plus slope per kernel; below ~16 MB the intercept dominates
  and Little's law alone will not explain the gap (see [fixed-cost-decomposition-streaming-kernel](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)).
- **Microbenchmark gains shrink end to end.** dsx's 43% kernel gain became ~1.1% of decode on the 3090.
- **Not every bandwidth gap is in-flight bytes.** Muse's gemv12 sat at 48% of DRAM peak, but neither deeper rings
  nor 2 CTAs/SM moved it at m1; the remaining suspects were the per-call fixed chain and the cross-CTA reduction
  tail. Prove the mechanism with ncu + SASS before redesigning the load path (supervisor LESSONS 7a); prefetch only
  helps a latency-bound kernel with idle bandwidth.
- **Registers.** Deeper per-thread pipelines cost registers and can drop the occupancy class or spill (Volta).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [When and Why to Use TMA: A Workload-Grounded Characterization of Tensor Memory Acceleration on NVIDIA Hopper GPUs](<https://arxiv.org/abs/2610.34907>)
- [Concurrency Response of Plain Global Loads on the NVIDIA H100](<https://arxiv.org/html/2608.15764>)
- [PhilippMarquardt/kernel-development](<https://github.com/PhilippMarquardt/kernel-development>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [tie-pilot-qxw/h100-roofline](<https://github.com/tie-pilot-qxw/h100-roofline>)
- [SAIL@Princeton](<https://sysml.cs.princeton.edu/blogs/memory-bound-kernels.html>)

## Related techniques

- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<./tma-copy-granularity-cost.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<../methodology/achievable-rate-reference-microbenchmarks.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<./load-cache-path-qualifiers.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<./l2-weight-prefetch-into-idle-bubbles.md>)
- [Per-CTA distant contiguous weight ranges beat all CTAs sweeping one window](<./cta-contiguous-weight-ranges.md>)
- [Bytes-per-token roofline model of decode speed](<../methodology/roofline-bytes-per-token-decode-model.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)

<!-- END GENERATED REFERENCES -->
