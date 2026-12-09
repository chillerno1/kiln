---
id: drafter-only-changes-under-greedy-verify
name: Drafter-only changes are lossless under greedy verification
category: methodology
secondary_categories:
  - speculative
summary: With greedy verification the target alone decides every output token, so a change that
  touches only the drafter (its attention backend, kernels, block length, fc sharding) moves speed
  and acceptance length but cannot change outputs, which makes drafter tweaks the safest lever class
  under losslessness rules.
hardware:
  - H200 (sm_90a) 8x NVLink
hardware_features: []
model_features:
  - DFlash2 block drafter
  - greedy (temperature 0) verification
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - dflash-block-diffusion-drafter
  - audit-stock-sglang-levers
  - batch-invariance-score-test
  - early-eot-output-gate
  - stock-serving-bottleneck-profile
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: drafter is 2-4% of the step (c=1 ~0.8 ms of ~19 ms), so the class is safe but small; drafter
      fc gather and fc ownership repair both killed for speed
lineage:
  origin: Muse serving team's own analysis of SGLang v0.5.23's DFLASH path (upstream-levers research
    subagent, 2026-11-12). The underlying property is the standard guarantee of greedy speculative
    decoding.
  credit:
    - Muse serving team
    - SGLang (sgl-project)
    - z-lab (DFlash)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang
---

## What it does

Serving rules for the Muse challenge required lossless output: any change to target numerics needs an agreement run
against stock. Speculative decoding with greedy verification has a property that sorts levers into two classes.
The verifier accepts a drafted token only when it equals the target's own argmax, and the target computes every
emitted token. Anything that changes only the drafter therefore changes how many tokens are accepted per step (and so
speed), never which tokens come out. Drafter changes need a speed measurement, not a correctness campaign.

## How it works

The research note sorted SGLang v0.5.23 flags by which side they touch:

| lever | side | verdict in the note |
|---|---|---|
| `--speculative-num-draft-tokens` / `--speculative-dflash-block-size` (must match; default 16) | drafter window, but sets verify width T | real lever, lossless; whether DFlash2 tolerates a window other than its trained block size is unverified |
| `--speculative-draft-attention-backend` | drafter only | lossless, cheap to A/B (judge passes `fa4` on SM90) |
| DFlash `fc` split over TP with a multicast gather (PR #45895) | drafter only | ~-0.13 ms/iteration at c <= 4 |
| `--speculative-attention-mode`, `--attention-backend` | target | changes numerics, needs an agreement run |
| `--speculative-use-block-verification` | sampled drafts | no effect at temperature 0 |

The note's own step budget puts the drafter at ~0.8 ms of a ~19 ms step at c=1 (T=8) and ~1.3 of ~57 ms at c=32
(T=256): 4% and 2%. The routed Marlin MoE is 55% of target forward at c=1 and ~75% at c=16/32, 2.9-4.3x above its byte
floor, and communication is ~6%. So the safe class is also a small one; the large levers sit in target kernels and need the agreement gate.

## Why it fits the hardware and the model

It needs greedy verification. At temperature > 0 with rejection sampling the same argument holds for the output
distribution, but not for exact token equality. It also needs a verifier whose numerics do not depend on how many
draft tokens it scores (see pitfalls).

## Results

No standalone drafter-only win was recorded in the harvest. The Muse serving LINEAGE shows two drafter-side changes
screened and killed on speed, not correctness: the wider drafter FC gather reached 14.13 us against a 10 us bar, and
drafter FC ownership repair passed exact native checks but raised 32-user short cycles 3.59% and 4-user full wall
2.80%. Splitting the separate convolution projection regressed 15.50 / 9.65 us at 128 / 256 rows.

Related SGLang findings from the same note: none of 15 old patch commits applied to v0.5.23 (kernels moved, 100-300
lines changed per model file); the patch cap is 400 KB against 782 KB of kernel-track kept source (MoE alone ~300 KB);
`--moe-runner-backend` is not a lever on H200 (Marlin forced on SM80-90); `--mem-fraction-static` tops out at 0.86;
`--num-continuous-decode-steps` is read by nothing in v0.5.23. Worth measuring: `--swa-full-tokens-ratio`,
`--enable-mixed-chunk`, `--prefill-decode-interval`, and chunk size against the TTFT cap.

## Tradeoffs and pitfalls

- Draft window length is not purely drafter-side. It sets the verify width T = window x batch, which changes target
  GEMM and attention shapes. If target kernels are not batch-invariant (split-K choice, tile plan keyed on T), a
  different T can round differently and change a greedy argmax. Treat window changes as target-shape changes unless
  the verifier is proven batch-invariant. (This caveat is the page author's reading; the note calls the window
  lossless.)
- Losslessness does not mean free: a drafter change that lowers acceptance or adds launches can lose speed, as both
  killed fc changes did.
- Output gates still apply to any build that also touches target code paths (see [early-eot-output-gate](<./early-eot-output-gate.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<./audit-stock-sglang-levers.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Per-request early-EOT output gate vs stock](<./early-eot-output-gate.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)

<!-- END GENERATED REFERENCES -->
