---
id: box-vs-judge-hardware-parity
name: Eval-box vs judge hardware parity study
category: methodology
secondary_categories: []
summary: Before trusting local numbers, verify that rented eval boxes match the official judge (SKU,
  power, clocks, driver, base image, byte-identical reference code), then compare many paired jobs
  on identical sources to measure node effects, per-case judge/box ratios and whether gains
  transfer; correct only absolute times per case and use gains at face value with a stated noise
  band.
hardware:
  - H200 SXM (sm_90a)
  - 700 W
  - 1,980 MHz
hardware_features: []
model_features: []
models:
  - Muse Spark challenge model (decode, MoE, prefill, bf16 projection and attention boards)
bottleneck: other
related:
  - judge-faithful-timing-replica
  - local-judge-replica
  - judge-contract-model
  - interleaved-paired-ab-order-swap
  - memory-placement-timing-noise
  - correctness-soak-failure-rate
  - nvlink-topology-verification-on-rentals
  - aa-calibrated-keep-rule
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "139 judge jobs vs 366 local fast-path jobs: hardware identical; gains transfer about 1:1
      (judge/fast mean 0.96, max deviation 0.46 points over 5 pairs); per-run judge score SD
      0.37-0.94% by board; replay fixed cost judge 4.06 us vs box 2.30 us"
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: same 700 W limit and 1980/3201 MHz limits, identical public base image and reference/check
      bytes; driver 580.178.04 (judge) vs 580.173.02 (rental), not shown to cause any regression
lineage:
  origin: Original to the Muse kernel team (the project's Claude research lane and the Codex Muse
    agents of the attention-clean-native lineage); no outside source cited.
  credit:
    - the project team Muse kernel team research lane
    - Codex Muse team agents
  confidence: high
  source_urls: []
---

## What it does

In the Muse Spark Open Kernel Challenge the official judge timed submissions on its own H200 nodes, while the project's team
iterated on rented H200 boxes with a local "fast path" replica of the judge. Every local decision assumes that a
microsecond saved on a box is worth the same on the judge. This study tests that assumption directly instead of
arguing about it. It has two layers: an environment check (same SKU, power limit, clock limits, base image, and
byte-identical reference and check code) and a statistical comparison of many judge jobs and many local jobs on the
same source files. The output is a rule for which local numbers can be quoted as judge predictions and which cannot.

## How it works

**Environment check** (`work/attention-bespoke/ENVIRONMENT-COMPARISON.md`): compare `nvidia-smi` power limit and
max SM/memory clocks, recorded clocks before and after an official job, driver version, the public base image config,
and file hashes of the reference and check code. Record differences without assuming they matter.

**Parity study** (`research/hardware-parity-20261026.md`, data and scripts in `-data/`):

1. **Data.** 139 judge jobs (checks and runs, 2026-10-23 to 10-26; 129 from local profiles plus 10 fetched read-only
   with `GET /jobs/{id}`) and 366 fast-path jobs on two boxes created that morning, with the box per job taken from
   the job outbox. No new judge jobs were submitted for the study.
2. **T1, hardware identity.** Name/SKU (700 W implies SXM; NVL reports 600 W), SM clock max and observed, memory clock,
   driver, CUDA/torch, temperature after the job, and the replay fixed cost measured as `2*one - two` (time of one
   replay times two minus time of two back-to-back replays).
3. **T2, node effects.** Fit `log(baseline) = case + node` over 2,100 case observations of the SGLang baseline to get
   each judge node's speed offset, and compare it with the job-to-job spread within a node.
4. **T3, absolute time per case.** Judge time is `median_raw_ns - overhead_ns` from the job record; box time is the
   fast-path summary median; report judge/box and the difference in us, per board and case.
5. **T4, do gains transfer.** For five source-vs-control pairs where both arms were judge-timed, compare the fast-path
   gain with the judge's score ratio and per-case paired ratio.
6. **T5, judge noise.** From 28 check/run pairs on identical source, the score SD per run, the per-case paired-ratio
   SD, and the job-level SGLang offset.

## Why it fits the hardware and the model

The challenge cases are 2-20 us kernels, where fixed costs (launch, graph replay, input refresh) are a large fraction
of the time. Two boxes with identical silicon can still disagree on those fixed costs because of the harness, the
driver or the VM, and the disagreement is shape-dependent: it shows up on tiny kernels and on cases where the judge
refreshes inputs between repeats. That is why a single global correction factor fails and why per-case factors are
needed for absolute claims, while per-case factors cancel in a gain.

## Results

| Finding | Numbers |
|---|---|
| Hardware matches | All 14 judge nodes (3 clusters) and both boxes: H200 SXM, 700 W, 1,980 MHz boost; judge memory clock 3,201 MHz. Drivers: judge 580.159.03 (8 nodes) and 580.178.04 (6 nodes), boxes 580.173.02 |
| Node effects | SGLang offset per node -0.17% to +0.65% (SD 0.20%), a third of the within-node job-to-job SD (0.68%); by cluster -0.00% / -0.06% / +0.13%, so the driver split made no measurable difference |
| Box vs box | median 0.9994 (range 0.994-1.006) over 46 cases; repeats of one control +-0.5-1% per case |
| Box vs judge, absolute (T3) | decode b1/b16 0.990-1.017; decode verify 32 sliding/full 1.047 / 1.035 (+17 / +19 us); MoE decode 1 1.237 (+6.3 us); MoE decode 16 / verify 1 / verify 16 +4.3 / +4.3 / +4.9 us; prefill sliding 1.10-1.13, full 1.04-1.14; bf16 weight-streaming layers 0.936-0.950 (~1 us faster on the judge) |
| Gains transfer (T4) | decode v46 vs v41 fast +1.58% vs judge paired +1.91%; v49 +2.94% vs +2.56%; v43e +1.38% vs +1.00%; MoE bundle1_sfc +2.71% vs +2.62%; prefill v26 +2.25% vs +2.32%. Judge minus fast -0.46 to +0.36 points, mean judge/fast 0.96; no decision would have flipped |
| Judge noise (T5) | score SD per run: decode 0.44%, prefill 0.94%, MoE 0.64%, bf16 0.37%, attention 0.83%; two runs of one source differed by median 0.49%, max 2.42% |
| Replay fixed cost | judge 4.06 us (one 5.15, two 6.21) vs boxes 2.30 / 2.34 us, unexplained |

The judge draws fresh seeds per case per job, shared by candidate and baseline, and per-case changes between runs
correlate (r = 0.65-0.85), so the paired ratio removes most of the noise. One check is good to about +-1.2% (2 sigma);
two checks of the same code agree to about +-1.7%.

Recommendations the study adopted: correct only absolute us claims (SOL distance, floors), per case, with the T3
factor (decode verify 32 x1.04; MoE decode 1/16 and verify 1/16 +4-6 us; prefill sliding x1.11; prefill full
x1.04-1.14; bf16 streaming -1 us). Never correct gains; use fast-path gains at face value with a +-0.5-point band at
board level and +-1.5% per case. Board gains under ~1% are below one check's resolution. Discount MoE decode 1 gains to
about 0.8x, because the judge's extra ~6 us is an additive offset a kernel change does not touch.

The earlier environment comparison found the same limits, the same base image and byte-identical reference code, and
a driver difference (580.178.04 on the judge job examined vs 580.173.02 on the rental). It recorded that the profiler
ran with clock control off and that dynamic clocks (~1.76 GHz SM in one profile) do not prove the judge's clocks were
fixed throughout timing.

## Tradeoffs and pitfalls

- **The judge's per-case "yours" time is not an independent measurement.** It equals `baseline_ns / paired_ratio`
  (checked exactly on attention case 0) and read 89.6 us on v41 decode 1 sliding against an independent 86.9 us, about
  3% high. Compare absolute times with `median_raw_ns - overhead_ns`.
- **Additive offsets dilute gains.** A fixed extra cost on the judge shrinks the relative gain the judge sees even when
  the absolute saving is identical.
- **A good linear fit does not exist.** Fitting judge = a*box + b per board left residual SDs of 2.5-4.6% against box
  repeats of 0.5%, so corrections must be per case.
- **Absolute numbers on some classes are unreliable locally**: all prefill, MoE decode 1/16 and verify 1/16, decode
  verify 32, bf16 weight-streaming layers. Their gains stay usable.
- **Driver differences are facts, not causes.** The environment check recorded the driver split without blaming it;
  the node-effect fit then showed it made no measurable difference.
- Open questions the study left: why the box replay fixed cost is 1.76 us lower; whether verify 32 is slower on the
  judge because fixed local seeds draw shorter contexts; whether the MoE +4-6 us and prefill +4-14% come from the
  judge refreshing inputs across repeats. Proposed fills: one SGLang baseline A/A per box, an `nvidia-smi`
  clocks/ECC/power snapshot in every fast summary, a second judge run of the decode anchor, judge-like seed draws on
  the fast path.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Correctness soak tests to estimate official failure rate](<./correctness-soak-failure-rate.md>)
- [Verify NVLink topology on rented multi-GPU boxes before hydrating them](<../multi-gpu/nvlink-topology-verification-on-rentals.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)

<!-- END GENERATED REFERENCES -->
