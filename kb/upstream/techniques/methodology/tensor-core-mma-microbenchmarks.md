---
id: tensor-core-mma-microbenchmarks
name: mma.sync and wgmma throughput/latency microbenchmarks
category: methodology
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: Time chains of mma.sync and wgmma instructions with clock64 in the exact shape, warp count
  and commit/wait pattern a kernel will use, convert to cycles per pipeline stage, and compare with
  the stage's memory time, to learn whether a design is tensor-bound, issue-bound or memory-bound
  before building it.
hardware:
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16 BF16
  - wgmma.mma_async m64nNk16 RS (A from registers)
  - ldmatrix
  - wgmma commit_group / wait_group
  - clock64
  - SM clock 1980 MHz
model_features:
  - MoE W4A16 NVFP4 expert GEMMs at small token counts (N = 8-64)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge MoE board)
bottleneck: compute
related:
  - timing-only-skeleton-bound-experiments
  - wgmma-rs-vs-ss-small-n
  - ptxas-wgmma-serialization-avoidance
  - achievable-rate-reference-microbenchmarks
  - sync-primitive-edge-cost-microbenchmarks
  - probe-kernel-mma-fragment-layout
  - per-weight-instruction-budget
  - gpu-power-cap-throttles-microbenchmarks
  - mixed-input-rs-wgmma-mainloop
  - decode-once-rs-wgmma-expert-weights
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-28
    result: wgmma m64n64k16 at 4 WG/SM 128 cycles (2,048 MAC/clk/SM, BF16 peak, 96% of the 2,146-cycle
      stage memory time); m64n8k16 52 cycles (39%); mma.sync m16n8k16 ~25 cycles per warp-step at 16
      warps; accumulator count irrelevant
lineage:
  origin: Classic GPU microbenchmarking (Jia et al. on Volta; Luo et al. on Hopper wgmma/TMA
    latencies). These specific benchmarks were written by the project's Muse kernel team (Claude
    worker 'A-claude') to answer one design question; the Hopper paper was pasted by the project
    team as background on 2026-10-13.
  credit:
    - Muse kernel team (A-claude worker under the project team)
    - Weile Luo et al. (Dissecting the NVIDIA Hopper Architecture through Microbenchmarking)
    - Zhe Jia et al., Citadel (Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/1804.06826
    - https://arxiv.org/abs/2402.13499
    - https://arxiv.org/abs/2501.12084
---

## What it does

A dequant-fused MoE GEMM streams compressed weights from HBM, decodes them in registers and feeds tensor cores.
Whether a redesign can help depends on which of the three is binding, and vendor peak numbers do not answer that for
small-N shapes, register-sourced operands or a particular commit/wait pattern. These microbenchmarks time the exact
instruction mix in isolation (constant operands, no memory traffic, one CTA per SM) and express the result in cycles
per pipeline stage, the same unit as the stage's memory budget. If the math alone takes as long as the stage's
weight stream, the kernel is tensor-bound and no pipelining fixes it; if it takes far less, the gap is elsewhere.

## How it works

**The budget.** The Muse MoE kernel moves 36 KB of weights per stage per SM. At 4.49 TB/s across 132 SMs that is
36,864 B / (4.49 TB/s / 132) = 1,084 ns = 2,146 cycles at the 1,980 MHz SM clock. `wgmma_lat.cu` prints this line so
the comparison sits next to the measurements.

**`mma.sync` bench (`mma_sync.cu`).** One CTA of 16 warps (the MoE consumer count) or 4 warps, `__launch_bounds__(512, 1)`.
Each warp holds A and B fragments in registers (constant BF16 bit patterns) and runs 4,096 k16 steps of
`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` over `NT` n-tiles, rotating through `NCH` independent
accumulators (`acc[k % NCH]`), optionally loading B with `ldmatrix.sync.aligned.m8n8.x2/x4` from shared memory every
k16 step (the pattern of candidate cand20). `clock64()` brackets the loop; the kernel runs twice and the second run
is reported, as cycles per k16 step per warp and per 16-step stage.

**`wgmma` bench (`wgmma_lat.cu`).** RS form (A from registers, B from a shared-memory descriptor),
`wgmma.mma_async.sync.aligned.m64n8k16` and `m64n64k16`, BF16 in, F32 accumulate. 256 wgmmas per timed run (16
stages x 16 k16 steps, one MoE stage loop), issued in commit groups of 2 (as the kernel's `OKC_WGSGS 2`). Five
patterns:

| Pattern | Accumulators | Wait |
|---|---|---|
| chain1 | 1 | `wait_group<1>` after every commit (the kernel's pattern) |
| chain1n | 1 | none until the end (legal because A registers are constant) |
| acc2 / acc4 | 2 / 4, alternating groups | `wait_group<1>` after every commit |
| acc2n | 2 | none until the end |

Each runs with 1 and 4 warpgroups per SM (4 is the MoE kernel's count), 64 KB dynamic shared memory, a warm-up launch,
8 iterations, and the slowest warpgroup's clock64 delta divided by the wgmma count.

## Why it fits the hardware and the model

Hopper's legacy `mma.sync` path and its asynchronous `wgmma` path have different ceilings, and wgmma's rate depends
strongly on N. The Muse MoE at decode batch sizes has 8-64 tokens per expert, which is exactly where small-N wgmma
sits far below peak. Measuring at the kernel's own N, warp count and wait pattern gives numbers that transfer; a
generic peak-FLOPs table would have said the math is free.

## Results

H200, `.out` files from 2026-10-28:

| Instruction, config | Cycles | Per 16-step stage | Share of 2,146-cycle stage |
|---|---|---|---|
| mma.sync m16n8k16, 1 n-tile, 1 chain, 16 warps | 26.4 per warp-step | 422 | 20% |
| same, 4 chains | 24.8 | 397 | 18% |
| same, 4 chains + ldmatrix | 32.4 | 519 | 24% |
| 2 n-tiles, 1 / 2 chains | 50.2 / 49.8 | 804 / 797 | 37% |
| 2 n-tiles + ldmatrix | 65.4 | 1,046 | 49% |
| 8 n-tiles (N = 64), 16 warps | 195.6 | 3,130 | 146% |
| 8 n-tiles, 4 warps | 50.1 | 802 | n/a (different warp count) |
| wgmma m64n8k16, 1 WG/SM | 13.5-19.8 per wgmma | 216-317 | 10-15% |
| wgmma m64n8k16, 4 WG/SM | 52.2 | 835 | 39% |
| wgmma m64n64k16, 1 WG/SM | 32.1-35.2 | 514-563 | 24-26% |
| wgmma m64n64k16, 4 WG/SM | 128.2-128.4 | 2,052-2,054 | 96% |

Derived rates: m64n64k16 at 4 warpgroups is 4 x 65,536 MAC / 128.4 cycles = about 2,042 MAC/clk/SM, the BF16 tensor
peak. m64n8k16 at 4 warpgroups is 4 x 8,192 / 52.2 = about 628 MAC/clk/SM, about 31% of peak, and one warpgroup gets
about the same rate (8,192 / 13.5 = 607), so small-N wgmma is capped per SM, not per warpgroup. mma.sync with 8 n-tiles
reaches 16 x 8 x 2,048 MAC / 195.6 = about 1,340 MAC/clk/SM at 16 warps (1,310 at 4 warps), about 65% of the wgmma peak,
in line with Luo et al.'s "legacy mma reaches about 63% of peak, wgmma over 95%".

What the team concluded (LOG 14:35, MODEL.md invariant 1): accumulator count and wait pattern are irrelevant (1, 2 or
4 accumulators give the same time), so the suspected accumulator-chain serialization was not the cost. Big-N stages
are tensor-bound at peak by themselves (96% of the stage's memory time); small-N stages are issue-bound by the NVFP4
unpacking, which is why candidate cand20, which halved their tensor time, gained nothing. That fed invariant 1 ("the
NVFP4 decode + MMA costs about as much SM issue as streaming the weights").

## Tradeoffs and pitfalls

- `ptxas` injects `warpgroup.wait` (warning C7517) when registers written by a GMMA are reused, in every variant of
  this bench; the "no wait" patterns are only as asynchronous as the compiler allows. Grep the build log for C75xx
  (`runw.sh` does) and read the SASS.
- Constant operands and no memory traffic make these upper bounds: real kernels add operand loads (ldmatrix cost
  ~8 cycles per step here), decode instructions and register pressure.
- One CTA per SM measures one SM's pipe; it says nothing about clock behaviour under full-chip power. Run the bench
  at the kernel's warp count, and watch for power-cap throttling on back-to-back runs.
- The 4-warp mma.sync row is not comparable with the 16-warp rows per warp; compare per-SM MAC rates.
- A microbenchmark answers the question it was built for. The same day's skeleton ladder (no-math builds) was needed
  to show where the remaining time went (epilogue stores, final combine).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](<https://arxiv.org/abs/1804.06826>)
- [Benchmarking and Dissecting the Nvidia Hopper GPU Architecture](<https://arxiv.org/abs/2402.13499>)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)

## Related techniques

- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<./sync-primitive-edge-cost-microbenchmarks.md>)
- [Probe kernel to discover undocumented mma fragment layouts](<../low-level-gpu/probe-kernel-mma-fragment-layout.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)

<!-- END GENERATED REFERENCES -->
