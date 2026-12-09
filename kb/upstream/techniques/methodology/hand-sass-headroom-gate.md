---
id: hand-sass-headroom-gate
name: Headroom gate before hand-SASS work
category: methodology
secondary_categories:
  - low-level-gpu
summary: Before building SASS tooling or running a SASS schedule search, measure how close the
  kernel already is to the hardware limit at fixed clock and how much of its stall time no other
  warp covers; build a SASS path only if direct SASS beats the best equally-tuned PTX by at least
  about 10% on a kernel that matters, because each GEMM regime binds on hardware (tensor pipe, TMA
  L2->SM, DRAM, power) before it binds on instruction order.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
hardware_features:
  - HMMA/QMMA tensor peak
  - TMA L2->SM throughput
  - DRAM bandwidth
  - 575 W power cap
  - SASS control bits (stall, yield, scoreboard, reuse)
model_features: []
models:
  - Qwen3.5-9B Q4_K_M
  - Muse Spark challenge model
bottleneck: other
related:
  - hand-written-sass-kernels
  - sass-schedule-mutation-search
  - sass-resource-build-gate
  - sass-assembler-construction
  - fixed-clock-ncu-replay-timing
  - typed-rust-kernels-cuda-oxide
  - speed-of-light-ceiling-audit
  - predict-confirm-kill-lever-budget
  - hardware-fixed-cost-constant-tables
  - stream-k-and-tile-stealing
  - deepgemm-ffma-yield-reuse-interleave
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "Gate not met: best SASS over best PTX +2.6-2.9% (qtile_q4_k_32), +0.6-1.2% (q6_k, noise),
      <=0 elsewhere; MXFP8 GEMM +0.9% at fixed clock, unmeasurable at default clocks; bf16 GEMM
      already 99.9% of HMMA peak. Decision: no Rust->SASS compiler, adopt cuda-oxide (Rust->PTX)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: Predicted 0-1.5% at bs256 for a SASS schedule/control-bit pass, under the 1% kill line; not
      pursued. Try_wait suspend hint and dropping per-stage __syncwarp measured neutral (within
      +-0.8%)
lineage:
  origin: "The 10% gate was the project's (sass-lab BRIEF.md step 6); the headroom measurements and
    the mechanistic verdict are original to the sass-lab/sass-gemm agents. It matches the sass-lab
    prior-art survey finding: no public hand-SASS GEMM verifiably beating cuBLAS on Hopper or
    Blackwell (maxas reached about 98% of peak and up to 4.8% over cuBLAS on Maxwell)"
  credit:
    - the project team (gate)
    - sass-lab and sass-gemm Claude agents
    - Scott Gray (maxas, prior art)
  confidence: high
  source_urls:
    - https://github.com/NVlabs/cuda-oxide.git
    - https://github.com/NervanaSystems/maxas/wiki/SGEMM
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/kacper-daftcode/cubit
    - https://github.com/sunnypatell/basalt
---

## What it does

Hand-written or hand-patched SASS is expensive: an assembler, a hazard model, a cubin patcher and a verification
loop. This gate decides, from measurements, whether a kernel has any room that only SASS can reach. It has two
parts. First, measure how far the kernel is from its hardware limit at fixed clock, and how much of that gap sits
in the instruction stream rather than in a pipe, a bandwidth or the power cap. Second, compare stock, the best
CUDA/PTX version (given the same tuning effort) and the best SASS version on the kernels that dominate the real
workload, and only build SASS tooling if SASS wins by at least about 10%.

## How it works

**Headroom at fixed clock (sass-gemm, RTX 5090).**

1. Time at a fixed base clock, so ±7% default-clock noise does not hide 1% effects.
2. Compute the percentage of the tensor-pipe peak the kernel reaches (`tools/eff.py`).
3. Build instrumented variants (`GEMM_INSTR` in `kernels/gemm_tma.cuh`): a compute-only mainloop (no loads) and a
   loads-only loop. The compute-only loop's share of peak is the most any schedule can reach. The gap between it
   and the full kernel is the overlap loss, and it splits into loads (not SASS-addressable) and issue order.
4. Read stall reasons. "Math pipe throttle" and "not selected" mean the pipes are busy and other warps are eligible,
   so a stall hidden that way costs nothing. Issue-slot occupancy of 15-20% means the scheduler is not the limit.

**Stall coverage (muse-kernel, H200).** For the MoE W4A16 GEMM1 at bs256, ncu SourceCounters + WarpStateStats per
PC gave 98.8M warp-instructions, 2.36 IPC/SM and issue slots 59% busy. Stalls were long scoreboard 20.8%,
fixed-latency wait 17.3%, not selected 15.8% and math-pipe throttle 15.7%. A control-bit or schedule search can only
trim fixed-latency waits that no other warp covers, and the high not-selected share says most were covered. An
earlier "removal slope" (15% fewer instructions gave about 1%) bounded the instruction-count route. Prediction: 0-1.5%,
under the 1% kill line in expectation, and shipping it would have needed a JIT-time cubin patch plus driver-launch
path in the submission.

**Equal-effort comparison (sass-lab, RTX 5090, pocket-engine serve).**

1. Pick kernels from nsys traces of the real server under several workloads (here 32-stream decode of Qwen3.5-9B
   Q4_K_M, where quantized matmuls dominate; prefill was 79% cuBLAS and out of scope).
2. Give the CUDA/PTX level real tuning before trying SASS. Here that meant a cheaper nibble decode via `__byte_perm`,
   one-step-ahead activation pipelining, Q5_K 16-byte head loads, unroll and launch bounds.
3. Time with a driver-API harness that replays the engine's launches on real tensors, L2 cold (>= 512 MB of weight
   copies), images interleaved, 3 processes x 40 samples, median with p10/p90, confirmed at locked 2400 MHz and with
   swapped order.
4. Require every variant to be bit-exact against stock on 8 inputs, nvdisasm-clean, and to produce identical greedy
   completions in the engine.

## Why it fits the hardware and the model

The sass-gemm verdict explains the result per regime on sm_120:

| Regime | Binding limit | Why instruction order cannot move it |
|---|---|---|
| bf16 large M | tensor pipe at half rate (252 TFLOP/s f32-accumulate, 512 flop/clk/SM on GeForce) | already 99.9% of HMMA peak at fixed clock |
| MXFP8 large M, 256x128 tiles | TMA L2->SM throughput (about 12.4 B/clk/SM; the tile needs about 11.9 B/clk/SM at full rate) | compute-only loop 97.1%, full kernel 92.4%; the rest is TMA/compute overlap at the bandwidth limit, SASS-addressable share about 3% |
| decode (small M) | DRAM (1.68 TB/s) | the kernel streams bytes; issue slots are idle |
| any sustained GEMM | 575 W power cap (clocks 2.9 -> 2.2-2.5 GHz) | fewer instructions do not lower power much |

MMA accumulator dependencies are interlocked in hardware, and memory waits are hidden by 2 warps per scheduler plus
async TMA and ldmatrix prefetch. The one real ptxas defect found (rematerializing loop-invariant per-lane offsets
inside the mainloop, about 55 instructions per stage) was fixable from PTX with an `asm volatile` mov barrier
(`opaque()`). The differences that did matter against cuBLAS were structural and reachable from CUDA: stream-K
tile scheduling (up to +17% at mid M), per-launch overhead at decode (cuBLAS 4-8% ahead there from TMA ramp-up and
tail), and instruction selection (cuBLAS uses full-rate `QMMA.SF` with unit scales for per-tensor FP8, 1.5x over
`kind::f8f6f4`).

## Results

| Kernel (sass-lab, 32-stream decode share) | Stock us | Best CUDA/PTX us | Best SASS us | SASS vs PTX-best |
|---|---:|---:|---:|---:|
| qtile_q4_k_32 (27%) | 27.55 | 27.18 | 26.49 | +2.6-2.9% |
| qtile_q6_k_32 (15%) | 42.36 | 33.5 | 33.17 | +0.6-1.2% (noise is ±1%) |
| qmma_q5_k_32 (17%) | 38.6 | 30.2 | none faster | <= 0 |
| qtile_q4_k_8 (control, 43% single-stream) | 21.6 | 21.45 | none faster | <= 0 |

End to end (pocket-engine serve, Qwen3.5-9B Q4_K_M, 32 streams) the PTX-level work gave about +5% tokens/s and the
SASS edits added 0-0.4%. The only SASS change that ever won was a yield-bit search.

sass-gemm (RTX 5090, CUDA 13.4): QMMA stall 11 -> 8/6/4/2/1 on 78 instructions and HMMA stall 11 -> 4/2/1 on 96
instructions were all bit-exact and had no effect (2628-2630 us vs 2630 us; 9712-9720 us). The verified mutation
search (`tools/sass_search.py`, 30 iterations, 2-4 mutations each) found one accepted candidate: a yield toggle on
one LDSM plus one instruction swap, 2632.9/2632.0/2635.8 -> 2609.6/2612.9/2607.1 us at base clock (-0.9%), and
2672 vs 2648 us at default clocks, inside the ±7% noise.

muse-kernel (H200): the SASS pass on the MoE GEMM1 was predicted at 0-1.5% and not built. Dev 4's two cheaper
probes of the same spin overhead (try_wait suspend hint at 1 us and 100 us, dropping the per-stage `__syncwarp`) were
neutral within ±0.8% on every shape.

Decision: no Rust->SASS compiler for pocket-engine; kernels stay at PTX level written in typed Rust via cuda-oxide,
and a SASS backend is revisited only if a later kernel shows a measured >= 10% that only SASS can reach.

## Tradeoffs and pitfalls

- **Silent hazards.** Several search candidates passed the basalt hazard checker and failed bit-exactness. Fixed-
  latency hazards across basic blocks on the uniform datapath are not interlocked, so every SASS variant needs a
  bit-exact check, not only a hazard check.
- **Default-clock noise is ±7% on the 5090.** A 1% SASS gain is invisible there; measure at fixed clock and then
  accept that the gain may not exist at serving clocks.
- **Fairness.** Comparing SASS to stock instead of to tuned PTX credits SASS with gains that CUDA-level work gets for
  free (here 1.2-29% per kernel).
- **Instruction counts from an older build mislead.** The Supervisor's premise for the MoE pass quoted spin, NOP,
  YIELD and WARPSYNC counts from an earlier build (9.5M + 6.9M + 4.8M + 4.4M of 124M); v16 had about 7.2M (7.3%) of
  producer spinning plus 1.1M of per-stage NOP/WARPSYNC, and the spins filled issue slots nobody else needed.
- **Where the headroom actually was** in sass-lab's kernels: overlap and register budget, a joint register-allocation
  and scheduling problem, not control bits.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVlabs/cuda-oxide.git>)
- [NervanaSystems/maxas](<https://github.com/NervanaSystems/maxas/wiki/SGEMM>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)

## Related techniques

- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<../low-level-gpu/hand-written-sass-kernels.md>)
- [Verified search over SASS schedules and control bits](<../low-level-gpu/sass-schedule-mutation-search.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<../low-level-gpu/sass-assembler-construction.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<../low-level-gpu/typed-rust-kernels-cuda-oxide.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [DeepGEMM-style post-compile FFMA yield/reuse bit interleave](<../low-level-gpu/deepgemm-ffma-yield-reuse-interleave.md>)

<!-- END GENERATED REFERENCES -->
