---
id: profile-on-real-hardware-first
name: "Profile on the real box first: nsys for where, ncu for why, SASS for what"
category: methodology
secondary_categories:
  - low-level-gpu
summary: Start performance work with a research brief plus nsys timelines, ncu limiter/stall
  counters and SASS of hot loops on the target hardware, re-testing any claim that counters are
  unavailable, and build a per-kernel limiter and floor table before designing variants.
hardware:
  - H200 SXM (sm_90a)
  - H100
  - RTX 5090 (sm_120)
  - MI325X (gfx942)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - ncu hardware counters
  - nsys timelines
  - CUPTI
  - cuobjdump/nvdisasm SASS
  - AMD ISA dumps
  - wall_clock64 / clock64 probes
  - RmProfilingAdminOnly driver setting
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Qwen3.5 0.8B-9B
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - in-kernel-globaltimer-phase-stamps
  - ncu-executed-instruction-census
  - nsys-graph-node-hotspot-ranking
  - fixed-clock-ncu-replay-timing
  - hardware-fixed-cost-constant-tables
  - achievable-rate-reference-microbenchmarks
  - sass-resource-build-gate
  - verify-emitted-code-before-inferring
  - retro-prediction-ledger-assumption-citations
  - roofline-bytes-per-token-decode-model
  - stock-serving-bottleneck-profile
projects:
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: Lium H200 box turned out to allow counters (RmProfilingAdminOnly 0); ncu worked at once
      after weeks of nsys-only work; per-stage NCU/SASS attributions (e.g. verify attention sliding
      13.66 us, 116 regs, 94,208 B smem)
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "external ncu profiles used as reference: MoE at v32s reads 622 MB for ~540 MB touched (3.19
      TB/s, not_selected top stall); FA3 verify latency-bound on page gather (36.8% DRAM, 43.4%
      long-scoreboard)"
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "MI325X: guess-and-check split kernel was 2-40x slower; research + ISA + in-kernel
      timestamps found branch-serialized loads and shipped 1.5-1.7x kernel wins in one round"
  - project: volta
    status: default
    date: 2026-10-22
    result: V100 knob sweeps (dense blocks/SM, expert K chunk) changed nothing; the project team
      redirected the work to first-principles timing analysis
lineage:
  origin: "the project's directives, given three times: 2026-10-14 on MI325X ('Are we doing too much
    trial and error and not enough research driven optimization?'), 2026-10-22 on V100, and
    2026-11-17 on the Muse serving track ('the first thing would be to understand exactly what is
    fast and what is slow'). External H200 profile facts came from public Open Kernel Challenge
    repos by alygg77 and Xuefeng Zhu."
  credit:
    - the project team
    - alygg77
    - Xuefeng Zhu
    - Muse serving team (Kimi-a NCU/SASS attributions)
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

Before designing any kernel or algorithm change, measure what the hardware actually does on the box the code will
run on, in a fixed order. nsys (or a CUPTI timeline) says where the time goes: which kernels, which gaps. ncu says
why a kernel takes the time it does: its limiter, stall reasons, occupancy, DRAM, L2 and tensor-pipe use. The SASS
(or AMD ISA) of the hot loop says what instructions actually run. From these, build a per-kernel table of limiter
and floor, and predict each change's effect before touching code. the project's phrasing: "a naive algorithm that fits the
hardware beats a clever one that doesn't."

## How it works

1. **Research brief.** Collect the architecture quirks with sources before experiments (agents can fan out): cache
   hierarchy, fence costs, register file layout, instruction rates.
2. **Check that profiling works, in one command.** On NVIDIA, read `RmProfilingAdminOnly` from the driver and the
   container's capabilities. Where the host has `RmProfilingAdminOnly=1`, ncu still works from a CUDA devel
   container run with `--cap-add SYS_ADMIN` (pocket-engine) or from a root VM (Lambda). RunPod and Vast containers
   block counters. Re-test every "can't profile here" belief on the actual box.
3. **nsys / CUPTI timeline** of the real serving or benchmark path: per-kernel time and the exposed gaps.
   `muse-spark/serve/prof/run_all.sh` runs the serving profile set.
4. **ncu on the top kernels:** limiter, stall breakdown (long-scoreboard, not_selected), achieved DRAM and L2
   throughput, warps active, tensor pipe use, registers and shared memory.
5. **SASS / ISA of the hot loops.** Settle "do we use instruction X" only from disassembly. To find how others use a
   rare instruction, search raw code for SASS/PTX strings (grep.app, Sourcegraph, `gh search code`).
6. **Fixed-cost microbenchmarks and in-kernel timestamps** when counters are coarse or missing: empty kernel in a
   graph, latency per memory level, fence and barrier costs, `wall_clock64`/`clock64` phase stamps in a small lab
   translation unit that compiles in seconds.
7. **Floor table and prediction.** For each kernel on the critical path: bytes over bandwidth and dependent-latency
   chains. Predict each change's milliseconds, implement only predicted wins, and A/B end to end.
8. **Price the whole machine before removing a cost.** A handoff or barrier usually buys something (balance, SM
   coverage). Measure what it buys before taking it out.

## Why it fits the hardware and the model

Decode and verify kernels for large MoE models are usually bandwidth- or latency-bound, and the limiter is rarely
the one a source reading suggests. Counters distinguish an HBM-bound kernel from one stalled on dependent page
gathers or issue, and those need opposite fixes. The method applies to any GPU; on AMD the equivalents are
`rocprofv3` (which inflates short kernels), ISA dumps for `s_waitcnt` placement, and `wall_clock64` probes.

## Results

| Project | Hardware | What the profile-first pass found |
|---|---|---|
| pocket-engine | MI325X (gfx942) | A guess-and-check split-kernel attempt ran 2-40x slower because agent-scope fences flush the XCD L2. The research + measurement pass found loads serialized by branches (visible in ISA `s_waitcnt` and in-kernel timestamps) and shipped 1.5-1.7x kernel wins in one round (2026-10-14). |
| volta | 8x V100 | Knob sweeps (dense blocks/SM, expert K chunk) changed nothing; the project team ruled that knob sweeps count as trial and error and sent the work back to timing analysis, manuals and ISA (2026-10-22). |
| muse-serving | H200 (Lium) | The team had nsys timings and arithmetic floors but no counters for weeks, because everyone believed Lium blocked them, a belief carried over from RunPod/Vast and never re-tested. One check showed `RmProfilingAdminOnly 0` and full caps; ncu worked at once (2026-11-17). Kimi-a then produced NCU/SASS attributions per AF decode stage, e.g. verify attention sliding 13.664 us, 116 registers, 94,208 B dynamic shared memory. |
| muse-serving | H200 | A K-split redesign of the decode expert kernel that bound each expert to an 8-SM cluster ran 2.5x slower. The kernel is HBM-bound and spreads every expert over all 132 SMs; the redesign cut bandwidth and balance. |
| muse-kernel (external facts) | H200 | alygg77's measured facts: v32s time budget 305.6 us (MoE 188.2), d32s 154.1 us (MoE 84.0); MoE at v32s reads 622 MB from DRAM for ~540 MB of touched experts (~15% over-read) at 3.19 TB/s with 81% L2 throughput and `not_selected` as the top stall. Xuefeng Zhu's ncu of FA3 full-attention verify at V32 (page size 1, grid 132x256): DRAM 36.8% of peak, long-scoreboard 43.4% of stalls, warps active 12.5%, tensor pipe 11.5%: latency-bound on page gathers, not bandwidth-bound. |

## Tradeoffs and pitfalls

- **Untested "we can't profile here" beliefs are expensive.** The Muse serving team lost weeks of counter data to a
  rule carried over from a different provider.
- **Knob sweeps are trial and error too.** They feel like measurement but test no mechanism.
- **Don't stop at documented behavior.** the project team: "C is still really high level"; the disassembly is the source of truth
  for what runs.
- **PC samples are not cycles.** The serving team's notes flag that ncu PC sampling does not give removable time, and
  that DRAM/L2 byte totals can come back unknown in application-replay reports; "unknown" is not zero.
- **Profiles of external code are reference, not results.** The alygg77 and Xuefeng Zhu facts describe their kernels;
  they say where a design's limiter sits, not what ours does.
- **Before releasing a box, ask every thread for queued counter jobs** (LESSONS 13a: the only ncu VM was released
  minutes before a budget made ncu counts the deciding test).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)

<!-- END GENERATED REFERENCES -->
