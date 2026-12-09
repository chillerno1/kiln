---
id: multi-token-router-normalization-race
name: Router weight-normalization race on multi-token paths
category: moe
secondary_categories:
  - numerics
  - methodology
summary: A race in dsx-amd's top-6 router left the 6th selected expert with its raw, unnormalized
  score (about 5x its correct weight) on every multi-token path (prefill, speculative verify,
  batched decode) while single-token decode was correct; keeping the picked scores in registers and
  having one lane write the normalized weights once cut prompt-path KL from 0.197 to 0.087, and the
  rule learned is to evaluate every multi-token path separately from T=1 decode.
hardware:
  - AMD MI325X (gfx942)
hardware_features:
  - 64-lane wavefront
  - LDS / shared struct writes from all lanes
  - __shfl wave reductions
model_features:
  - top-6 routing over 384 experts with sqrt-softplus scores
  - bias for selection
  - normalization and route_scale
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - warp-top-k-expert-router
  - fused-router-topk-publish
  - teacher-logit-kl-quality-gate
  - async-pdl-race-bug-classes
  - routing-precision-changes-expert-load
  - mtp-input-contract-oracle-check
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "Lucebox 1017 eval, prompt path one token at a time: KL 0.197 -> 0.087, against 0.084 for
      decode; batched decode afterwards KL 0.0796 at B=8"
lineage:
  origin: "Original to dsx: a bug found and fixed by the DSX Dev 2 agent session while building
    batched decode on the MI325X."
  credit:
    - DSX Dev 2 (the project's dsx agent session)
  confidence: high
  source_urls: []
---

## What it does

This page records a bug and the rule it taught. In dsx's AMD runner for DeepSeek-V4.1-Flash, the router device
function `route_top6` selects 6 of 384 experts and writes their normalized weights. On the multi-token prompt path
(`route_t`, used by prefill, speculative verify and batched decode) the 6th pick sometimes kept its raw score instead
of its normalized weight, about 5x too large. Single-token decode used a path where the race did not show, so every
decode-only quality check passed while every prefill and verify token was computed with a wrong MoE mix.

## How it works

The buggy code, inside one 64-lane wavefront, ran 6 rounds of a wave-wide argmax. In each round every lane stored the
winning score into the shared route record, and after the loop lane 0 read the 6 stored scores back, normalized them
and wrote them again:

```c
// before ([revision omitted]^): every lane stores each raw score; lane 0 normalizes in place afterwards
for (int s = 0; s < 6; s++) {
    ... wave argmax -> bi, scv ...
    if (lane == 0) r->ids[s] = bi;
    r->wts[s] = scv;            // all 64 lanes write
    sum += scv;
}
if (lane == 0)
    for (int s = 0; s < 6; s++) r->wts[s] = r->wts[s] / (sum + 1e-20f) * route_scale;
```

In `route_t` the raw store of the 6th weight by some lane could land after lane 0's normalization, so the record ended
with the raw score in slot 5. The fix keeps the selected scores in a per-lane register array and lets lane 0 write
each weight exactly once:

```c
float sum = 0, wsel[6];
for (int s = 0; s < 6; s++) { ...; wsel[s] = scv; sum += scv; }
if (lane == 0)
    for (int s = 0; s < 6; s++) r->wts[s] = wsel[s] / (sum + 1e-20f) * route_scale;
```

The general pattern: when many lanes write the same value to a shared location and one lane later rewrites it,
nothing orders the late writers against the rewrite. Write shared results from one lane, from registers, once.

## Why it fits the hardware and the model

The race needs more than one writer to the same address with no barrier before the read-modify-write. On a GPU a
"uniform" store from all lanes looks harmless because every lane writes the same value, which hides it in review. The
model makes the damage large: DeepSeek-V4.1's router normalizes 6 sqrt-softplus scores and multiplies by
`route_scale`, so an unnormalized score is several times the intended weight and one expert dominates the MoE output.

## Results

| Path | Before fix | After fix |
|---|---|---|
| Prompt path (prefill / verify), Lucebox 1017 eval, one token at a time | KL 0.197 | KL 0.087 |
| Single-token decode (reference) | 0.084 | 0.084 |
| Batched decode, 8 sequences teacher-forced as one batch | | KL 0.0796 (decode 0.081 on that mostly-3-bit load) |

After the fix, batched decode on the MI325X reached 750 / 1,263 / 1,745 tok/s at B = 32 / 64 / 128 with 30K context,
with KL 0.081-0.085 at B = 8, 32 and 64, matching decode.

## Tradeoffs and pitfalls

- **Evaluate each code path separately.** Prefill, verify, batched decode and single-token decode often use
  different kernels for the same layer. A KL gate on decode alone says nothing about the others. dsx added `peval`
  (prompt-path eval) and `pcmp` (per-layer decode vs prompt path comparison) so a prompt-path regression shows up as a
  per-layer diff instead of a vague quality drop.
- **Old numbers become suspect.** Every AMD prefill and speculative-decoding quality number from before `[revision omitted]`
  was computed with the bug. Speculative acceptance in particular is sensitive, because verify used the wrong
  weights while drafting did not.
- **The symptom is quiet.** Output stayed fluent; only KL against the FP8 teacher showed it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Single-warp top-k expert router](<./warp-top-k-expert-router.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<./fused-router-topk-publish.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)
- [MTP input-contract oracle verification against byte ranges and other packs](<../methodology/mtp-input-contract-oracle-check.md>)

<!-- END GENERATED REFERENCES -->
