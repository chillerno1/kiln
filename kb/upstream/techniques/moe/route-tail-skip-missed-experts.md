---
id: route-tail-skip-missed-experts
name: Route tail skip for missed low-rank experts
category: moe
secondary_categories:
  - numerics
  - offload-memory
summary: When an expert is not on the GPU and every token of the verify window routes it at rank 7
  or lower, Strata neither copies nor computes it and drops its weight; on an RTX 5090 with
  Qwen3.8-Flash-Next this raised decode 73.4 -> 94.5 tok/s at KL 0.0126 against exact routing, and
  Strata turned it off by default in 0.2.17 because answers change.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3060 12 GB (sm_86)
  - RTX A4000 16 GB (sm_86)
  - AMD HIP gfx1200/gfx1201
hardware_features:
  - PCIe expert streaming
  - CPU expert compute for misses
model_features:
  - top-10 routing with small tail weights
  - MoE expert cache with misses
  - speculative verify windows (DFlash2)
models:
  - Qwen3.8-Flash-Next
  - GLM-5.3-Flash (Xolotl)
bottleneck: PCIe
related:
  - router-bias-toward-resident-experts
  - expert-deferral-one-layer-late
  - pcie-streaming-of-missed-experts-to-gpu
  - adaptive-gpu-expert-cache
  - teacher-logit-kl-quality-gate
  - routing-precision-changes-expert-load
projects:
  - project: other:strata
    status: rejected
    date: unknown
    result: "RTX 5090 UD-Q4_K_XL DFlash2 --spec 6: decode 73.4 -> 94.5 tok/s, KL 0.01260, top-1 97.30%;
      off by default since 0.2.17"
  - project: other:xolotl
    status: default
    date: 2026-10-10
    result: "GLM-5.3-Flash 3.0-bit on a hybrid Strata-style engine: --skip-miss 0.05 -> 0.15 took decode
      9.72 -> 20.65 tok/s for +0.21% code perplexity; 0.25 / 0.50 gave 24.44 / 31.20 tok/s at +27% /
      +45% decode-loop perplexity; --renorm-skip made the skip usable with a routed-expert LoRA
      (5.44 -> 16.27 tok/s)"
lineage:
  origin: Strata engine by Niko1221 (@coldniko) and contributors; no outside source cited in its docs
  credit:
    - Niko1221 / @coldniko
    - Strata contributors
    - Indras-Mirror (Xolotl / Strata-DSV4.1, GLM port)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/Niko1221/Strata
---

## What it does

In an engine that caches some experts on the GPU and serves misses from RAM (by PCIe copy or CPU compute), a miss
costs far more than a hit. Many misses are experts that the router picked at a low rank with a small mixing weight.
Route tail skip drops those: a missed expert that every token in the current verify window routes at rank 7 or lower
(of top-10) is neither copied nor computed, and its contribution is left out of the weighted sum. It is a deliberate
approximation of the MoE output.

## How it works

Per layer and per verify window (the tokens a speculative pass checks together, or one token at plain decode):

1. After routing, for each picked expert that is not resident, find the best (lowest) rank at which any token in the
   window picked it.
2. If that best rank is >= the threshold (`STRATA_ROUTE_TAIL_SKIP=7`; values 1-9 choose another rank, only 7 was
   measured), skip the expert for the whole window: no copy, no compute, its weight dropped.
3. Experts any token ranks higher than the threshold are served as usual. Resident experts are never skipped.

Strata does not apply it when every expert is in VRAM, with `--batch` slots, with a peer tier or helper GPU, on HIP
other than gfx1200/gfx1201 and SYCL, or when 90% or more of experts are cached (`STRATA_TAIL_SKIP_MAX_CACHED=<percent>`
moves the line; it is 60% on an AMD layer split). The setting is in the app as "Skip rarely used parts of the model".

## Why it fits the hardware and the model

Qwen3.8-Flash-Next routes top-10, and the weights at ranks 7-10 are small, so the dropped mass is small. The speed
comes from the link: each avoided miss saves an expert's worth of PCIe or DRAM traffic. The rule "every token of the
window" matters for speculation, because a verify window's union of experts is larger than one token's; requiring
every token to rank the expert low keeps a high-weight use for any token from being dropped. On a card where most
experts fit, there is little to skip and the cutoff disables it.

## Results

| version / conditions | arm | KL vs exact routing [95% CI] | top-1 equals exact | decode |
|---|---|---|---|---|
| RTX 5090, UD-Q4_K_XL, DFlash2 `--spec 6`, 48 prompts, 12,288 forced positions, 300 new tokens, 2 interleaved rounds | skip off, all experts in RAM | 0 | 100% | 73.4 tok/s |
| same | skip on (rank 7), all in RAM | 0.01260 [0.00981, 0.01612] | 97.30% | 94.5 tok/s (x1.29 mean of five prompt kinds, x1.16 to x1.40 by kind) |
| same | skip off, `--resident-budget-gib 40` | 0.00712 [0.00488, 0.01073] | 98.12% | 58.5 tok/s |
| same | skip on, `--resident-budget-gib 40` | 0.01331 [0.00978, 0.01858] | 97.23% | 72.3 tok/s (x1.24, x0.95 to x1.54 by kind) |
| engine 0.1.42, RTX 3060 12 GB IQ3_XXS and RTX A4000 16 GB Q2_0, 28 chat prompts, ~6,000 scored tokens | skip on vs 0.1.41 | 0.0058 / 0.0056 greedy / sampled (3060), 0.0032 / 0.0030 (A4000); same-engine floor 0.0006-0.0007 | 97.7% / 97.5% and 98.2% / 98.2% | perplexity x1.011 and x1.005; HumanEval (82) 76 and 78 vs 78 (3060), 76 and 76 vs 76 (A4000) |

Prompt speed with it on was 0.96, 0.97, 0.98 and 0.98 of skip off at 4K, 16K, 32K and 65K tokens.

**Xolotl's GLM-5.3-Flash port (a weight threshold instead of a rank).** Xolotl, a fork of Strata for other MoE models
(Indras-Mirror/Strata-DSV4.1), skips a decode-time VRAM miss whose gate weight is below `skip_miss` times the token's
routed weight sum (`--skip-miss`; `--skip-file` and `--skip-file-prefill` do the same for the file tier and the prompt
path). On GLM-5.3-Flash at 3.0 bits (prefill chunk 1024, 524,288-token context, 72 GiB host arena, 2026-10-09/10):

| `--skip-miss` | decode | perplexity |
|---|---:|---|
| 0.05 (shipped before) | 9.72 tok/s | code 3.5989 (1,999 positions) |
| 0.15 | 20.65 tok/s | code 3.6066 (+0.21%); decode-loop 13.73 (13.31 in a second run) |
| 0.20 | ~22 tok/s | decode-loop 15.91 (+16% vs 0.15) |
| 0.25 | 24.44 tok/s | decode-loop 17.49 (+27%) |
| 0.45 | 30.21 tok/s | decode-loop 19.06 (+39-43%) |
| 0.50 | 31.20 tok/s | decode-loop 19.96 (+45%) |

The decode-loop column scores 299 positions through the decode path itself, since that is the path the skip touches;
only loop-against-loop numbers compare. Above 0.15 the curve is steep, so a target of 30 tok/s from the skip alone
failed its quality gate. The original skip zeroed a dropped expert's weight without renormalizing the layer's sum,
which shrinks the MoE output by the dropped fraction. `--renorm-skip` (default off) rescales by the surviving weight
fraction, is exactly 1.0 and byte-identical when nothing is dropped, and at 0.15 moved stock code perplexity from 3.6206
to 3.6090 (-0.32%).

## Tradeoffs and pitfalls

- It changes answers. The added KL (0.0126) is the same order as quantization error, and HumanEval runs could not
  separate the settings, but Strata's owner still made it off by default in every mode from 0.2.17.
- Default-state drift: engine 0.1.62 and older read an unset value as rank 7 on CUDA, so an old install was lossy
  without the user choosing it. Strata now writes `STRATA_ROUTE_TAIL_SKIP=0` into run configs at every start when
  neither the config nor the environment names it, and a 0.2.16 install set to "Automatic" runs with it off after the
  update. A lossy switch needs an explicit, sticky default.
- Speed numbers measured with it on are not comparable with exact-routing engines.
- At a high cache hit rate it barely helps, which is why it switches itself off above 90% cached.

- **A skip that never computes an expert also never applies that expert's adapter delta (Xolotl, GLM-5.3-Flash).** With
  a routed-expert LoRA (an abliteration adapter on 26 layers) the 0.15 skip made the model a token-by-token mix of
  adapted and unadapted experts, and prefill and decode skipped by different rules. The result was not a quality dip
  but degeneration: one prompt looped (`from ctypes import LPVOID, LPVOID, ...` 107 times, finish=length), while skip 0
  gave a clean complete answer under the same sampling and under the model's own default sampling. The first fix forced
  the skip to 0 whenever the adapter was loaded, which also forced every miss over PCIe and dropped decode to 5.44
  tok/s; with `--renorm-skip` the adapted model at skip 0.15 scored code perplexity 3.5899 against 3.5943 at skip 0,
  passed the loop prompt (0 repeats), and decoded at 16.27 tok/s (3x). Baking the rank-1 delta into the q2_k/q4_k
  weights instead was measured and rejected: the deltas are 0.2-1% of the weight norm, below the quantizer step, so
  requantizing kept 52% to 306% of the intended change, and even a zero-delta control drifted 2%.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Strata-DSV4.1>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Router bias toward GPU-resident experts](<./router-bias-toward-resident-experts.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)

<!-- END GENERATED REFERENCES -->
