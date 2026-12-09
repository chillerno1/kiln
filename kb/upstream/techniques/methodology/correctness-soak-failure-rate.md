---
id: correctness-soak-failure-rate
name: Correctness soak tests to estimate official failure rate
category: methodology
secondary_categories:
  - attention-kernels
  - moe
summary: When a judge checks every timed call against a tolerance, a file that passes a few local
  checks can still fail some official runs; run thousands of fresh inputs across every shape, test
  and router draw through an exact copy of the judge's check, record how close each check came to
  its bound, fit the tail of the closest margin to estimate the per-run failure probability with a
  confidence interval, and separately measure official run-to-run score noise by resubmitting
  identical behaviour.
hardware:
  - H200 (sm_90a)
hardware_features:
  - FP8 E4M3 wgmma (QK^T)
  - CUDA graph replay refilled in place
model_features:
  - MoE top-8 of 32 local experts with a judge keep rule on near-tied experts
  - FP8 E4M3 queries in verify attention (q_len 8)
models:
  - Muse Spark challenge model (muse_decode_layer)
bottleneck: quality
related:
  - exact-fp32-router-bf16-hi-lo-split
  - routing-precision-changes-expert-load
  - box-vs-judge-hardware-parity
  - judge-contract-model
  - local-judge-replica
  - aa-calibrated-keep-rule
  - contest-rules-gray-area-review
  - fp8-wgmma-attention-sm90
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: 7,860 inputs (1,179,900 token-inputs) all passed; closest keep-rule drop 0.0287 vs 0.03
      limit on verify 32 full; estimated 2.3% (95% CI 0.9-5.4%) of official runs at risk; four
      official runs of one file 2.3995-2.4708 (sd ~1.1%)
lineage:
  origin: Original to the project's Muse kernel team (an FP8-correctness subagent built the soak
    harness on 2026-11-03), prompted by another team, bobrenjc93, reporting that plain FP8 queries
    flipped routing about once in 30 runs.
  credit:
    - the project team Muse kernel team (FP8 correctness subagent, dattn lane, rw lane)
    - bobrenjc93
  confidence: high
  source_urls:
    - https://bobrenjc93.github.io/explanations/okc-kernels/
---

## What it does

The Muse decoder-layer judge checks every timed call, not just a sample. Each check compares the kernel's MoE routing
and outputs with an FP32 reference under tolerances, and one failed check fails the run. A kernel whose arithmetic
differs from the reference in a way that occasionally moves a near-tied expert across the threshold will pass every
local test and still fail some fraction of official runs. Because the organizers rerun top entries several times and
rank on medians, the question that matters is the per-run failure probability.

A soak answers it. Run thousands of fresh inputs through a line-for-line copy of the judge's check, record how close
each part came to its bound, fit the tail of the worst margin, and convert that into a per-run failure probability
with a confidence interval. A second measurement, submitting identical behaviour several times, gives the official
score noise, which bounds how finely official runs can rank two files.

## How it works

**Model the judge's check exactly.** From the public `reference.py` (`check_implementation`) and `checks.py`
(`compare`): the judge ranks experts with its own FP32 reference (BF16 queries, an FP64 router GEMV, sigmoid plus
router bias). The kernel's `topk_ids` must be in range with no repeats; every pick must score within 0.05 of the
reference's 8th best; the keep rule says every reference top-8 expert on this GPU that beats the reference's 9th best
by more than 0.03 (0.04 above 256 tokens) must be picked; local route counts must be at least 0.92x the reference's
minus 4, distinct local experts at least 0.85x minus 2. Outputs are compared by relative L2 against bounds of 2.5x the
reference's own error with E4M3 queries, clamped to [0.03, 0.15], with a per-row limit and an 8% bound on new cache
entries. So a flip between the 8th and 9th experts passes by itself; a failure needs the dropped expert's lead over the
9th to exceed 0.03.

**Count what one official run checks.** 60 timed calls per shape, every one checked; the 6 verify shapes hold 8 + 8 +
128 + 128 + 256 + 256 tokens, so one run checks 60 x 784 = 47,040 verify token-inputs.

**Soak scripts** (`hj/research/soak-1103/`):

- `soak.py` copies `check_implementation` line for line and records each check's margin as a fraction of its bound.
  It agreed with the judge's own function on all 59 inputs where both ran. Scored shapes run the way the judge times
  them: one captured CUDA graph, refilled in place for each fresh input; tests run eagerly. All 12 scored shapes and 13
  tests, with seeds `4,000,000 + 100,000*draw + 1,000*case + j`, the same for both files.
- `soak_route.py` checks only routing on the verify shapes, per token, recording each token's largest dropped local
  margin for the kernel and for an FP8-query reference, with disjoint seeds (`5,000,000 + ...`).
- `sim_queries.py` runs the reference alone with BF16, plain E4M3 and hi + lo E4M3 queries.
- Router draws: the 3 recovered official draws plus 3 arbitrary router seeds not tuned to the load targets.
- Every command ran under the box's GPU job lock with `timeout -s KILL 300`.

**Estimate the tail.** With zero failures, a direct bound is weak (zero in 1.06M token-inputs only bounds the rate at
12% per run, 95%). Instead `estimate.py` fitted an exponential to the excesses of the 246 tokens whose dropped margin
exceeded 0.015 (mean excess 0.0024); the fit reproduced the observed counts above 0.016, 0.018, ..., 0.028
(171/163, 74/72, 25/32, 15/14, 5/6, 2/2.7, 1/1.2). P(drop > 0.03) per verify token times 47,040 tokens gives P(run
fails).

**Measure official noise.** Three unscored `okc check` runs of each of two files, interleaved, plus each file's scored
run; each check copy differs from its file only by a trailing comment.

## Why it fits the hardware and the model

The risk came from a numerics choice that was allowed: the verify attention path (q_len 8) rounds queries to plain FP8
E4M3 for the QK^T wgmma, as FA3 does with an FP8 cache. That shifts attention outputs slightly, the router's biased
scores move by 0.0057 RMS (largest 0.050, 1.7x the keep margin), and occasionally a top-8 local expert within 0.03 of
an outsider is dropped. MoE routing with many near ties is exactly the setting where a tolerance check fails rarely
but not never. The decode path used F16 queries (`mma_f16`) through the same router and flipped under 4% of tokens with
no decode drop above 0.0016.

## Results

| Measurement | Result |
|---|---|
| Inputs checked | ours.py 7,860 inputs (1,179,900 token-inputs); base.py 5,820 (810,300); reference-only simulation 1,200 inputs (230,400 tokens) |
| Failures | none, any shape, test or router draw, either file; the FP8-query reference never failed either |
| Tightest keep-rule margin | 0.0287 of 0.03 (0.96 of the bound), both files, verify 32 full, recovered draw 0, token 94 (8th-9th gap 0.018); next 0.0278, 0.0257, 0.0252, 0.0241 |
| Other checks' tightest | pick below 8th 0.62 of bound; residual update 0.64; worst row 0.20; next attention input 0.45; cache entries 0.45 |
| Flip rates | verify shapes ~27% of tokens differ from the BF16 reference's top 8 (FP8-query reference ~26%); decode under 4% vs 21-23% for the FP8-query reference; identical experts on 596 of 600 paired inputs |
| P(one run fails) | ours 2.3% (0.9-5.4%); base 3.4% (1.2-9.0%); read as 2-3%, one run in 30-45, matching bobrenjc93's "about once in 30 runs"; ~7% that at least one of 3 reruns fails |
| hi + lo E4M3 query pair (simulation) | score shift RMS 0.0057 -> 0.0004; largest shift 0.045 -> 0.0035; largest dropped margin 0.0278 -> 0.0016; tokens dropping above 0.012: 167 -> 0 |
| hi + lo pair, measured cost (dattn, 2026-11-03 12:54) | 0.271% of the layer, almost all on verify 16 full (+2.31%) and verify 32 full (+3.09%); not adopted |
| Official A/B | file A (1:12 PM) board 2.4708, checks 2.3995 / 2.4484 / 2.4204, median 2.4344, sd 0.031; file B (3:04 PM) board 2.4179, checks 2.4555 / 2.4499 / 2.4122, median 2.4339, sd 0.022 |

Decision: plain E4M3 queries stayed. The adoption bar was a cost of 0.1% of the layer or less, the measured cost was
0.271%, and finals use medians of reruns, where a run that fails about one time in 35 rarely moves the median. The
official A/B showed the two files at the same speed (both ~2.434) and one file spanning over 3% across runs, so files
closer than about 2-3% cannot be ranked by single official runs; the team ranked with its local paired judge and used
official runs to confirm the level.

## Tradeoffs and pitfalls

- "All inputs passed" is not a failure-rate estimate. Report the closest margin to each bound and extrapolate the
  tail, or the risk stays invisible.
- The failure probability scales with how many inputs a run checks; compute it per official run, and per number of
  reruns.
- Run the scored shapes the way the judge does (captured graph refilled in place), or the soak tests a different
  execution path.
- Cover several router draws, including arbitrary ones; the tail rate was similar on all six (1.7-3.0 tokens per
  10,000 with margin above 0.015).
- Check that your copy of the check agrees with the judge's function on inputs where both run.
- The baseline carries the same risk: stock SGLang's FP8-query path is what the E4M3 reference models, and it shows
  the same tail. A rare-failure finding is a reason to price the fix, not automatically to adopt it.
- Single official scores are noisy at the 1% level; never read one run's ranking change as a code change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)

## Related techniques

- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<../moe/routing-precision-changes-expert-load.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)

<!-- END GENERATED REFERENCES -->
