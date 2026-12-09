---
id: router-bias-toward-resident-experts
name: Router bias toward GPU-resident experts
category: moe
secondary_categories:
  - numerics
  - offload-memory
summary: Add a selection-only bonus (dsx) or a multiplicative prior (Strata) to the router scores of
  experts already on the GPU so near-ties go to resident experts and fewer picks land on the CPU or
  PCIe; dsx measured 20.3 -> 24.4 tok/s at a bonus of 0.2 for about 2 points of top-1 agreement and
  kept it off, and Strata's 1.5 prior gave +15-37% on a 12 GB RTX 3060 but cut agent-task passes
  from 5.6 to 4.5 of 10, so its owner took it back to opt-in.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200 (the test machine)
  - RTX 3060 12 GB (sm_86)
  - RTX 4090 (Xolotl)
hardware_features:
  - none specific; trades routing exactness for fewer host-memory expert reads
model_features:
  - MoE top-6 of 384 (DeepSeek-V4.1-Flash)
  - top-10 routing (Qwen3.8-Flash-Next)
  - router scores sqrt(softplus(logit)) + bias used only for selection
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: host RAM
related:
  - route-tail-skip-missed-experts
  - expert-deferral-one-layer-late
  - teacher-logit-kl-quality-gate
  - adaptive-gpu-expert-cache
  - routing-precision-changes-expert-load
  - predictive-expert-prefetch
  - warp-top-k-expert-router
projects:
  - project: dsx
    status: rejected
    date: 2026-10-17
    result: "3,000-token agent prompt on the test machine, before the attention fix: exact 20.3 tok/s,
      bonus 0.05 21.5, bonus 0.2 24.4; about 2 points of top-1 lost at 0.2; off by default"
  - project: other:strata
    status: opt-in
    date: 2026-10-29
    result: "RTX 3060 12 GB IQ3_XXS: story +15%, code +37% decode; agent tasks 4.5 of 10 (4 runs) vs 5.6
      (7 runs) off; default-on in 0.2.7, reverted in 0.2.8"
  - project: other:xolotl
    status: default
    date: 2026-10-17
    result: ~26 tok/s decode on one RTX 4090 + 90 GB RAM with biased routing vs 3.5 tok/s with exact
      routing (as reported in the dsx competitor survey)
lineage:
  origin: "Biased routing toward cached experts was already in Xolotl (Indras-Mirror's Strata fork)
    when dsx surveyed V4.1 engines on 2026-10-17; dsx's selection-only bonus with exact mixing
    weights is its own variant; Strata (Niko1221) later shipped STRATA_ROUTE_PRIOR; Project Maya PR
    #252 has a GLM-only 'routing affinity' (+0.02 on VRAM-resident experts)."
  credit:
    - Indras-Mirror (Xolotl)
    - Niko1221 / @coldniko and Strata contributors
    - mw00 / @PeasantSmith (Project Maya)
    - project contributors (dsx)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://github.com/mw00/project-maya
---

## What it does

In an engine where some experts sit on the GPU and the rest are computed from host RAM, the router decides how much
slow memory each token touches. Biasing the router toward resident experts makes near-ties go to the GPU: a CPU
expert whose score barely beats a GPU expert's loses its slot. Fewer CPU or PCIe picks per token means faster decode,
at the price of no longer running the model's own routing.

## How it works

**dsx (selection-only bonus).** The router kernel `router_topk` (one warp per token, E = 384, k = 6) computes
`s = sqrt(softplus(logit))` per expert and selects the top-6 by `s + bias[e]` (the model's own routing bias). The
option adds a third term, `sel_bonus[e]`, to the selection key only:

```
kk = s + bias[e] + (sel_bonus ? sel_bonus[e] : 0)   // selection key
w  = s / sum(s over picks) * route_scale             // mixing weight, unbiased
```

`DSX_ROUTE_BIAS=x` fills a `[layers][E]` array with x for experts resident on any GPU and 0 elsewhere. The mixing
weights still use the unbiased score, so a picked expert contributes exactly what the model would give it; only
which experts are picked changes. The option is part of the session cache's numeric fingerprint, so a cached session
computed with it is never reused without it.

**Strata (multiplicative prior).** `STRATA_ROUTE_PRIOR=1.5` makes the router prefer experts already on the card (the
docs describe it as a multiplier on preference); `STRATA_ROUTE_RESIDENT` and `STRATA_ROUTE_RESIDENT_MTP` are related
routing changes. It is offered only for discrete NVIDIA cards of 13 GiB or less as "Faster answers on 12 GB NVIDIA
cards".

## Why it fits the hardware and the model

It helps in proportion to how many picks miss the GPU and how close those picks' scores are to resident experts'.
On the test machine about 22% of V4.1 picks were CPU-computed and CPU expert reads bound decode. On a 12 GB card most experts
miss, so Strata's gain was largest there. DeepSeek V4.1 spreads routing evenly across experts, so many near-ties
exist and a small bonus moves many picks, which is also why quality moves.

## Results

| project | conditions | setting | result |
|---|---|---|---|
| dsx | V4.1-Flash-1017 GSQ 2.03 bpw, the test machine, 3,000-token agent prompt, before the tiled split-K attention fix | exact / 0.05 / 0.2 | 20.3 / 21.5 / 24.4 tok/s |
| dsx | Lucebox teacher-KL eval, biases 0, 0.05, 0.1, 0.2 | 0.2 (strongest) | about +4 tok/s for about 2 points of top-1 token agreement; off by default |
| Xolotl (external, as reported) | one RTX 4090, 90 GB RAM, V4.1 | biased vs exact | ~26 vs 3.5 tok/s |
| Strata | RTX 3060 12 GB, IQ3_XXS | 1.5 vs off | story +15%, code +37% decode; 80 tasks with no copy or code errors |
| Strata | same card, 10 agent tasks | 1.5 vs off | 4.5 passed on average over 4 runs vs 5.6 over 7 runs (off runs ranged 4-6); 2.0 showed copy and code defects |
| Strata | engine 0.1.45, RTX 3060 | 0.5 | KL 0.0126 against a same-engine floor of 0.0012 |

After dsx's attention fix the same day (31.5 tok/s exact), CPU experts were no longer the largest cost, and FINDINGS
records that routing bias "buys little and costs KL".

## Tradeoffs and pitfalls

- It changes the model's outputs. dsx's design keeps exact routing (FINDINGS section 9, DESIGN principle 6) and lists
  "exact routing, no router bias" as a property of its numbers.
- Short-horizon KL and top-1 understate the damage. Strata's prior passed 80 copy/code tasks but caused repetition
  loops and weaker long agent sessions (issue #4402). Strata 0.2.7 turned 1.5 on by itself for small NVIDIA cards and
  0.2.8 took that back (owner decision of 2026-10-29); with nothing set, the engine routes exactly as 0.2.6 did.
  Measure routing changes on long agent tasks, not only KL.
- Competitor speed numbers that rely on biased routing are not comparable with exact-routing engines; Xolotl's 26
  tok/s was 3.5 tok/s exact.
- A selection-only bonus keeps mixing weights exact but still swaps experts, so it is not "nearly exact"; the error
  is the full contribution of the expert that lost its slot.
- Any routing change must be part of cache keys and fingerprints (dsx's session cache does this), or a cached state
  from one routing mode leaks into another.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Route tail skip for missed low-rank experts](<./route-tail-skip-missed-experts.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [Single-warp top-k expert router](<./warp-top-k-expert-router.md>)

<!-- END GENERATED REFERENCES -->
