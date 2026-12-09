---
id: confidence-early-stop-drafting
name: Confidence-based early stop of drafting
category: speculative
secondary_categories:
  - sampling
summary: Stop drafting (or truncate the verify block) once the running product of draft top-1
  probabilities, or the recent per-draft acceptance raised to the j-th power, falls below a
  threshold, so verify width follows how predictable the text is.
hardware:
  - 2x RTX 3090 (sm_86)
  - 8x V100-SXM2-32GB (sm_70), DGX-1 NVLink2
  - 8x H200 SXM (sm_90a)
hardware_features:
  - single-pass online softmax + argmax on GPU
  - 8-byte pinned device-to-host copy
model_features:
  - MTP head
  - DSpark draft
  - DFlash2 block drafter
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - cost-model-per-step-draft-length
  - in-graph-verify-truncation-moe-masking
  - temperature-matched-stochastic-drafting
  - speculation-on-off-governor
  - native-mtp-chained-self-speculation
  - verify-window-by-batch-size
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: part of the MTP-1207 hardening that beat the DFlash2 path by +16% on a 4-sequence average;
      not measured alone
  - project: volta
    status: default
    date: 2026-10-22
    result: "64 sessions, k<=5: code 25.2 tok/s/session (best fixed k 26.0), prose 17.6 (best fixed
      17.9, no drafts 17.5); one setting serves both"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "oracle +6%, realistic +2-3% before costs; FA3 fallback for ragged rows cost +2.4 ms/cycle
      at 32 users: closed"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "4-user cycle 16.46 ms vs 15.89 ms maximum; 1-user gain 1.98% vs a 2% bar: killed"
lineage:
  origin: "q4x's cumulative-probability cutoff and volta's p^j rule are original to those projects (no
    outside source cited; volta's was inspired by DeepSeek DeepInfer's confidence-scheduled
    verification). D-Cut is arXiv 2607.14647; compact verify is SGLang PR #46190."
  credit:
    - project contributors (volta, q4x)
    - DeepSeek (DeepInfer, inspiration)
    - D-Cut authors (arXiv 2607.14647)
    - "SGLang #46190 author(s)"
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2607.14647
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://github.com/sgl-project/sglang/pull/46190
---

## What it does

A drafter proposes K tokens, but the chance that the target accepts draft j falls roughly geometrically with j, and
much faster on prose than on code. Verifying all K every step wastes verify rows on prose; capping K low wastes
acceptance on code. Confidence early stop picks the cut per step from a cheap signal: either the drafter's own
top-1 probabilities (q4x) or the session's recent acceptance rate (volta). The verify block shrinks when the text
is unpredictable and grows to K when it is not.

## How it works

**Cumulative draft probability (q4x MTP).** The autoregressive MTP chain drafts one token at a time. After each
draft step, the GPU kernel `sampler_argmax_conf_p1/p2` computes argmax and the maximum softmax probability in one
pass with an online softmax, and returns `(token, p_max)` in a single 8-byte pinned device-to-host copy. The host
keeps `cum_p *= p_max` and continues drafting while `cum_p >= Q4X_MTP_TAU` (0.25) and `k < Q4X_MTP_K` (5, clamped
to 1..7). Confident code and math run to K=5; uncertain prose stops after one or two drafts, saving both the draft
steps and the verify width. A separate `Q4X_MTP_STOCH_TAU` applies the same rule to stochastic (T>0) drafting from
step 1 on; it defaults to 0 (off).

**Recent acceptance power rule (volta DSpark).** Each session keeps an exponentially weighted per-draft acceptance
rate p. The number of drafts verified is the largest j <= k with p^j >= theta (theta 0.35, k 5). p^j is the
probability that all j drafts are accepted under an independence assumption, so the rule stops where the expected
marginal gain of one more row falls below theta. Volta then equalizes the verify count across its 8 GPUs (the
busiest GPU's count rounded up to a multiple of 8) and hands the spare slots to the sessions likeliest to accept
one more draft, so the step shapes stay inside CUDA graphs.

**DFlash2 VL1 cut (q4x).** The same cumulative product runs inside the DFlash2 selector walk kernel
(`vl1_tau`, `vl1_min_draft`): the kernel writes a verify length after the 8 drafted tokens and the fixed-width
graph masks the rest. That variant is described in [in-graph-verify-truncation-moe-masking](<./in-graph-verify-truncation-moe-masking.md>).

**Compact verify and D-Cut (Muse serving, rejected).** SGLang [#46190](<https://github.com/sgl-project/sglang/pull/46190>) drops draft rows past the predicted accept
length from the verify batch; D-Cut (arXiv [2607.14647](<https://arxiv.org/abs/2607.14647>)) prunes draft tokens jointly across the batch by drafter
confidence and a runtime cost model. Both make the verify batch ragged.

## Why it fits the hardware and the model

The rule pays when verify cost grows with the number of rows. On the 2x3090 q4x rig each extra MoE row pulls in
new experts; on volta at 64 sessions a step with 6 tokens per session costs about 157 ms against about 55 ms for 1.
When verify is nearly free up to some width (a weight-bound regime with spare compute, see
`verify-rows-in-weight-bound-regime`), stopping early saves little, and the cut can even lose acceptance. It also
needs a calibrated signal: MTP top-1 probability is a usable proxy for acceptance under greedy verify, while
DSpark's raw confidence head scores run overconfident (dsx had to calibrate them per position, see
`dspark-builtin-block-draft-layers`).

## Results

| Project | Setting | Measurement |
|---|---|---|
| volta, 8x V100, DeepSeek-V4.1-Flash DSpark, 64 sessions, greedy | adaptive k<=5, theta 0.35 | code 25.2 tok/s/session vs best fixed k 26.0; prose 17.6 vs best fixed 17.9 and 17.5 with no drafts; after tensor-core attention 27.2 / 18.2 |
| volta, same | theta 0.2 vs 0.35, A/B/B/A, 2026-10-24 | +3.88% / +2.45% primary, failed the 5% promotion gate; 0.35 kept |
| volta, same | 5 vs 4 drafts | 87/81 vs 78/83 tok/s per request, same within noise |
| q4x, 2x3090, Qwen4-35B-A3B | tau 0.25, K up to 5 | shipped as part of MTP-1207 (+16% over DFlash2 on a 4-sequence average); not isolated |
| Muse serving, 8x H200, Muse Spark + DFlash2 | compact verify ([#46190](<https://github.com/sgl-project/sglang/pull/46190>)) | oracle +6%, realistic +2-3% before costs; FA3 fallback for irregular rows +2.4 ms/cycle at 32 users; closed |
| Muse serving, same | D-Cut | 16.46 ms 4-user cycle vs 15.89 ms maximum allowed; 1-user estimate +1.98% vs a 2% bar; killed |
| Muse serving, same | reduced DFlash drafter (smaller projection/convolution, tested alongside) | 905.0 us vs 90.3 us stock for the 8-row component, outputs differed from reference; killed |
| Muse serving, same | drafter TP-split / transposed step 1 | saved 39-40 us vs a 70 us bar; killed |

The adaptive rule's value is that one setting comes within a few percent of the best fixed k on both code and
prose, not that it beats the best fixed k for either.

## Tradeoffs and pitfalls

- Greedy-confidence early stop is not distribution-preserving at T>0 if it stops based on the sampled token's
  probability under a different temperature; q4x handles T>0 with a separate stochastic tau and
  temperature-matched drafting ([temperature-matched-stochastic-drafting](<../sampling/temperature-matched-stochastic-drafting.md>)).
- Ragged verify (dropping rows per request) needs attention kernels that accept irregular rows. On the Muse stack
  the fallback to FA3 for ragged rows cost more (+2.4 ms/cycle at 32 users) than compact verify saved.
- Small-percentage gains need a promotion bar and an A/B/B/A protocol: volta's theta 0.2 looked +3.88% and still
  failed its 5% gate; Muse's D-Cut fell 0.02 points short of its 2% bar.
- A cut that changes the number of verify rows per step multiplies CUDA graph shapes; volta pads to multiples of 8
  and equalizes across GPUs, q4x keeps one fixed-width graph and masks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](<https://arxiv.org/abs/2607.14647>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [\[Feat\] spec: confidence-scheduled compact verify for DFLASH](<https://github.com/sgl-project/sglang/pull/46190>)

## Related techniques

- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [Temperature-matched probabilistic draft sampling](<../sampling/temperature-matched-stochastic-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)

<!-- END GENERATED REFERENCES -->
