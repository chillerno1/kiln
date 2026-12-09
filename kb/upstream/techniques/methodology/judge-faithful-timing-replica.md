---
id: judge-faithful-timing-replica
name: "Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays"
category: methodology
secondary_categories:
  - launch-fusion
summary: Copy the scorer's timing exactly in every local harness (read-only L2 flush, the same flush
  value in both arms, a gate kernel queued ahead, fresh inputs and routing per replay, back-to-back
  graph replays and the judge's 2*one - two overhead subtraction), because each deviation biases
  small-kernel A/Bs by 1-18%.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - L2 cache (50 MB on H200, 96 MB on RTX 5090)
  - CUDA graphs
  - CUDA event resolution 2.048 us (RTX 5090 box)
  - ld.global.cs evict-first loads
model_features:
  - MoE routing-dependent work (busiest 32-expert range)
  - latency-bound decode shapes
models:
  - Muse Spark challenge model (OKC kernel boards decode_layer, MoE, attention, bf16, prefill)
bottleneck: other
related:
  - interleaved-paired-ab-order-swap
  - judge-contract-model
  - local-judge-replica
  - l2-cold-weight-rotation-benchmarks
  - memory-placement-timing-noise
  - box-vs-judge-hardware-parity
  - aa-calibrated-keep-rule
  - hardware-fixed-cost-constant-tables
  - judge-clone-safe-prepared-state
  - gpu-power-cap-throttles-microbenchmarks
  - fixed-clock-ncu-replay-timing
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: pod raw - (2*one - two) with a 300 us gate lands -0.01 us (median) from the judge on 30
      bf16_proj shapes vs +1.30 us with empty-graph subtraction; write flush added +0.45 to +6.34 us
      per call (H200)
  - project: sass
    status: default
    date: 2026-10-13
    result: zero vs one L2-flush fill made identical code (qmma_iq1_m_16) time up to 18% apart on RTX
      5090; fixed by one fill value, alternating order, --reps
lineage:
  origin: The timing method is the OKC judge's (rules at openkernelchallenge.dev, judge code mirrored
    in msaroufim/openkernelchallenge-audit). Measuring how far local harnesses were from it, and the
    read-vs-write flush, 2*one - two, gate and ldcs findings, are the project's Muse team's own H200
    measurements (h200-facts section 4). Several public OKC competitors documented the same traps
    independently (chenwainuo, iyerramji, infraax, caoshiyi/EAT, vjeux). The flush fill-value effect
    matches Horace He's known zero-input power effect.
  credit:
    - OKC organizers (Paradigm / Meta)
    - msaroufim
    - the project team Muse kernel team (Dev 2, Dev 3, Dev 4, Dev 5, Dev 6, Muse Research)
    - SASS GEMM session
    - chenwainuo
    - iyerramji
    - infraax
    - Shiyi Cao (caoshiyi)
    - vjeux (Christopher Chedeau)
    - Horace He (thonking.ai)
    - Patel et al. (input-dependent GPU power)
  confidence: high
  source_urls:
    - https://github.com/caoshiyi/EAT
    - https://github.com/chenwainuo/okc
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/msaroufim/openkernelchallenge-audit
    - https://github.com/vjeux/okc-2026
    - https://homes.cs.washington.edu/~patelp1/papers/inputpower-sssc24.pdf
    - https://openkernelchallenge.dev/rules
    - https://www.thonking.ai/p/strangely-matrix-multiplications
---

## What it does

A local harness that times kernels a little differently from the scorer produces A/B results that disagree with
the scorer, and on 2-20 us kernels the disagreement is as large as the gains being chased. During the Muse Spark Open
Kernel Challenge (OKC) on H200, an audit of the team's 38 timing harnesses found 18 using write flushes the judge
never charges, most subtracting the wrong fixed cost, and only two regenerating inputs per replay like the judge.
The Dev 5 decode_layer harness read +2.0 to +4.5% above the judge and the prefill harness -0.9 to -3.0% below it.
The fix is one shared harness that copies the judge's timing step by step, imported by every tree instead of copied.

## How it works

The OKC judge, per shape: 60 timed replays per side, paired and alternating, median of paired ratios. Each replay:

1. **Gate.** A ~300 us kernel is queued ahead (`gate_ns` 295-304 us in the judge records), so the host launch latency
   is hidden. Timing a replay with nothing queued ahead puts the launch inside the interval: an empty graph reads
   6.78 us instead of 2.82 us. Locally: `torch.cuda._sleep(300 * 1980)` before each flush on a 1,980 MHz H200.
2. **Read-only L2 flush.** `torch.sum` over a 256 MB buffer (larger than the 50 MB L2), which leaves clean lines. A
   write flush (`flush.add_(1)`, `zero_()`) leaves L2 full of dirty lines that the timed kernel pays to write back as
   it evicts them.
3. **Fresh inputs.** Inputs and MoE routing are regenerated per replay through the reference's `case_fields`, which
   sets `local_start` to the busiest 32-expert range. Defaulting local experts to 0-31 made MoE work lighter (+1.7% /
   -5% offsets; fixed in the tested revision).
4. **Graph replay, back to back.** Event-to-event time of one CUDA-graph replay, with replays running back to back
   the way the eval runs them.
5. **Subtract `2*one - two`.** Replay graphs holding one and two small (~132-CTA) kernels; the overhead is
   `2*med(one) - med(two)`, 4.06 us median on the judge (3.58-4.58 over 464 records; one 5.12 us, two 6.21 us). The
   per-node cost left in your time is `two - one` = 1.09 us, so each extra graph node costs ~1.0-1.1 us.

```python
probe = torch.zeros(132 * 128, device="cuda")
g1 = graph(lambda: probe.add_(1)); g2 = graph(lambda: (probe.add_(1), probe.add_(1)))
fixed = 2 * med(g1) - med(g2)          # ~4.2 us on the pod, judge 4.06
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")   # 256 MB
def t(g):
    torch.cuda._sleep(300 * 1980); flush.sum()                     # gate, then read flush
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 - fixed
```

Two more rules came from other boxes. In a C++ harness, flush with ordinary loads: `__ldcs` / `ld.global.cs`
(evict-first) does not evict lines already in L2, so after a 256 MB `__ldcs` read a dependent `ld.global.cg` walk
took 327 cycles per load (L2 hit) against 690 after a plain-load flush (HBM); `common.h` was fixed in [revision omitted]. And
use the same flush fill value in both arms: sass-lab's harness wrote zeros before one image and ones before the
other, and identical code timed up to 18% apart.

## Why it fits the hardware and the model

The biases scale with exactly the things small decode kernels are made of. Write-flush cost grows with the bytes a
kernel pulls through L2 (+0.45 us at 2 MB, +6.34 us for a 96 MB GEMV). The fixed-cost error is a constant ~1.3 us,
which is 20% of a 6.9 us shape and under 1% above ~130 us, so it pulls every short-shape ratio toward 1.0. MoE work
depends on how many local experts the routing touches (SGLang bs8 ran 114-173 us depending on 5-11 touched experts
per seed), so fixed inputs measure one point of a distribution the judge averages. On long, compute-bound shapes
these details barely move the ratio.

## Results

**Fixed-cost subtraction** (SGLang bf16_proj kernels, 30 scored shapes, pod minus judge, H200):

| Pod method | Median | Range | Mean abs |
|---|---|---|---|
| raw replay, no subtraction, vs judge raw | +0.04 us | -0.56 .. +1.82 | 0.27 us |
| raw - empty graph (Dev 2 `judge_like.py`, Dev 5 `harness.py`) | +1.30 us | +0.75 .. +3.06 | 1.27 us |
| raw - (2*one - two), no gate | -0.21 us | -0.75 .. +1.55 | 0.34 us |
| raw - (2*one - two), 300 us gate first | -0.01 us | -0.56 .. +1.31 | 0.25 us |

Example: SGLang's `o` projection at m 1 is 6.9 us on the judge; a 5.0 us kernel scores 1.38x there but 8.2 / 6.3 =
1.30x on a pod subtracting the empty graph. One entrant's one-sided subtraction inflated an 8.5 us shape by 18%.

**Flush type** (`judge4.py`, 100 replays per cell, us, median):

| Workload | No flush | Read flush | Write flush | Write - read |
|---|---|---|---|---|
| sum of 2 MB | 3.30 | 8.70 | 9.15 | +0.45 |
| sum of 16 MB | 5.86 | 11.84 | 13.34 | +1.50 |
| sum of 64 MB | 18.94 | 24.02 | 28.94 | +4.93 |
| bf16 GEMM m 16, 4096x4096 | 6.40 | 14.21 | 16.90 | +2.69 |
| bf16 GEMM m 1, 4096x12288 | 22.56 | 28.26 | 34.59 | +6.34 |
| bf16 GEMM m 256, 4096x4096 | 13.02 | 18.35 | 21.65 | +3.30 |

Decisions the write flush got wrong: in the MoE lab, v20's bs1 W2 prefetch looked +0.6% with a write flush and lost
with a read flush (41.7 vs 40.5 us); MoE bs1 GEMM1 read 17.5 us under stamps with a write flush, really 14.0 us, and
a "21 GB/s per SM wall" turned out to be an artifact; in decode_layer a 256 MB write flush made a -1 us change look
like a win; a zero_ write flush changed m = 256 rankings in chenwainuo's repo. Box-vs-judge SGLang calibration in the
MoE lab went from 0.81/0.87 to 0.94-0.95 after the flush and seeding fixes. In the SASS GEMM session, earlier
+2.18% / +0.53% deltas were slightly understated rather than wrong, because the write flush added a constant cost to
both arms. After the fix, Dev 2's harness predicted the bf16_proj submission at 1.0910x against the judge's 1.0917x.

**Paired noise after the fix** (40 alternating pairs per trial, 15 trials): ~14 us GEMM 0.39% stdev, 16 MB sum
0.26%, ~18 us GEMM 0.76%; 2.6 us elementwise 1.5% with a +3% bias between identical graphs. Two graphs of the same
cuBLAS GEMM can differ by a steady +0.7%. The judge itself reports a 95% interval of at least +-1.5%; gains under
~1% vanish into it (judge noise ~1.3% on these shapes, +-1.5% near 2-3 us), so the team set a 3% bar on targeted
short shapes. With the read flush and the judge's subtraction, the attention pod harness predicted okc results within
~0.5%.

**Back-to-back vs gapped.** Shiyi Cao's EAT harness "energy auditor" found a team timing candidates with gaps
between calls while the eval ran them back to back; device time was 1.08-1.29x the gapped time, and fixing it
broke a plateau. infraax measured empty-graph replay at 3.104 us median (first sample 24.9 us) and same-stream
main-to-reducer gaps of 0.318-0.320 us without PDL; at T = 1, 20 launches cost ~7 us of gaps, and ~15 us of a 125 us
layer with glue kernels. infraax's reading of the judge put the per-shape subtraction at ~4.1-4.8 us and scored
time at first-kernel start to last-kernel end. Identical A/A graphs drifted up to 1.98%.

## Tradeoffs and pitfalls

- **Fix shared harness code everywhere at once.** The write flush was found in decode_layer, then in all three
  attention trees, then in the MoE bench. One shared `judge_harness.py`, imported, prevents re-forking.
- **Stamp, profiling and perturbation harnesses need the read flush too**; dirty lines distort phase stamps.
- **Don't trust worker timing after device errors.** CUDA 700/717 errors on attempt 1629 were not candidate
  specific; re-establish a healthy A/A baseline before trusting a worker.
- **Position effects remain.** `bench.py`'s first-listed module ran up to ~7% faster at bs1; repeat order-swapped
  ([interleaved-paired-ab-order-swap](<./interleaved-paired-ab-order-swap.md>)).
- **Memory placement moves timings.** +3 MB of prepare scratch slowed SASS-identical, unchanged kernels by 0.5-2.43
  us; repeat across at least 4 layout pads. Single-layout deltas under 0.7 us (1.5 us at v32) are noise. Compare only
  results from one judge cluster (sfo3 and sfo3c differ by an offset; cross-cluster comparisons faked +4.19% for a
  real +2.4%, and +2.46% for a real +1.25%). Judge noise on an unchanged file was 0.8-2.2%.
- **CUDA event resolution.** On the RTX 5090 box events come in 2.048 us steps; average R back-to-back launch
  sequences per sample (`--reps`).
- **ptxas deletes unread work.** wgmmas whose results are never read get removed, and a fake m = 256 looked 3.7 us
  faster; keep probe accumulators live. Timing right after pack work reads 3-4 us high.
- **Off-judge platforms differ.** iyerramji found Modal timing used a write flush and included the 4-6 us replay, so
  cuBLASLt gains measured there did not transfer. iyerramji also found that cuDNN graph capture needs a
  preallocated output and an already-warmed plan.
- **Probe and profile inputs must match the scored run.** Probe rows must be bit-exact, and profile routing seeds
  differ from the scored run's, so a profile on one seed does not price the judge's draw.
- **Other contest traps from public repos.** Byte-identical resubmits return the cached result; prepare took 273-312
  s on the judge against a 300 s limit (and 105-120 s vs 35 s on the box in another repo, where one scored run
  silently skipped its RS128 bake and scored 3361 instead of 3294); fresh judge threads need a CUDA context bound for
  raw cuBLASLt; dispatch by exact m so m = 33 never takes the m = 32 path; Marlin leaves remote slots uninitialized
  and NaN survives multiplication by zero; spinning mergers and grid barriers need a co-resident grid and bounded
  spins (vjeux's `OKC_COOPGUARD` traps after 2^24 polls); a CUTLASS TMA epilogue issuing reduce-add from all 32
  lanes gives a 32x result (+25 us); torch 2.8 needs `TORCH_CUDA_ARCH_LIST=9.0a`.
- **Flush fill value.** Zero data likely draws less power (and may compress), the same input-dependent power effect
  Horace He showed for matmuls; give both arms the same fill.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [caoshiyi/EAT](<https://github.com/caoshiyi/EAT>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [msaroufim/openkernelchallenge-audit](<https://github.com/msaroufim/openkernelchallenge-audit>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [homes.cs.washington.edu/~patelp1/papers/inputpower-sssc24.pdf](<https://homes.cs.washington.edu/~patelp1/papers/inputpower-sssc24.pdf>)
- [Muse Spark Open Kernel Challenge](<https://openkernelchallenge.dev/rules>)
- [Strangely, Matrix Multiplications on GPUs Run Faster When Given "Predictable" Data! \[short\]](<https://www.thonking.ai/p/strangely-matrix-multiplications>)

## Related techniques

- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Clone-safe prepared state (__deepcopy__) for harness-copied kernel state](<./judge-clone-safe-prepared-state.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)

<!-- END GENERATED REFERENCES -->
