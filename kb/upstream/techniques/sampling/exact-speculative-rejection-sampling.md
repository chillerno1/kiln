---
id: exact-speculative-rejection-sampling
name: Exact speculative sampling (min(1,p/q) accept, residual resample)
category: sampling
secondary_categories:
  - speculative
  - serving-system
summary: "Let sampled (temperature > 0) requests speculate too: accept each draft token with
  probability min(1, p/q) and on rejection resample from normalized max(p - q, 0), so the output is
  distributed exactly as plain sampling; with one-hot drafts (argmax, MTP-greedy or prompt lookup)
  this reduces to keeping d with probability p(d) and otherwise sampling from p with d removed."
hardware:
  - AMD Instinct MI325X (gfx942)
  - 8x V100-SXM2-32GB (sm_70)
  - 2x RTX 3090 (sm_86)
  - RTX 3060
  - Radeon 8060S
hardware_features:
  - GPU block-wide prefix sums for inverse-CDF sampling
  - counter-based RNG for CUDA graphs
model_features:
  - MTP head
  - DSpark draft head
  - prompt-lookup drafts from long shared context
  - large vocab 129,280 / 248,320
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - temperature-matched-stochastic-drafting
  - hashed-gumbel-noise-exact-verify
  - prompt-lookup-ngram-drafting
  - native-mtp-chained-self-speculation
  - host-sampler-candidate-truncation
  - gpu-sampling-ids-only-readback
  - sort-free-small-k-topk-multiblock-softmax
  - exact-spec-batch-invariant-verify
  - hesitation-token-logit-penalty
  - graph-capturable-device-side-params
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "MI325X, copy request, 1 session, T 0.6 / top-p 0.95: 271 tok/s, acceptance 0.76, output
      similarity 0.9992; 8 sessions on a ~258K shared prefix: 64 tok/s each plain -> 92 tok/s each
      speculative"
  - project: dsx
    status: experimental
    date: 2026-10-24
    result: "MI325X: 1,152 targeted cases and a 128,000-draw histogram pass; sampled DSpark proposals
      replayed at about 147 aggregate tok/s with 0.44 accepted per pass for 4 sessions, slower than
      plain decode, not adopted"
  - project: volta
    status: default
    date: 2026-10-22
    result: "64 code sessions: 20 -> 27 tok/s each with drafts (README); since 0277b5e eligible rows go
      to vspec_sample, and this host path still serves top-p < 1, hesitation-penalty and
      head-parallel rows"
  - project: volta
    status: default
    date: 2026-10-23
    result: "8x V100, 8 concurrent 1000-token answers at T=1, DP 1 slot/GPU, 128K: 51 -> 80-89 tok/s per
      request, step 66 -> 40 ms, 349 -> 530-588 tok/s total"
  - project: q4x
    status: default
    date: 2026-12-07
    result: "2x RTX 3090, T=1.0 thinking=medium Pelican SVG prompt, 1,200 tokens: 240.0 -> 329.5 tok/s
      (+37.3%) with temperature-matched stochastic MTP drafts"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured at T > 0 (benchmark suite runs T=0); MTP-1 acceptance 89.10-89.16% at greedy
  - project: other:strata
    status: rejected
    date: unknown
    result: sampled drafting raised acceptance (Radeon 8060S 52.8% -> 59.9%, 41.1 -> 44.9 tok/s) but on
      an RTX 3060 decode stayed 43.3 vs 42.8 tok/s, inside run-to-run spread; kept opt-in
lineage:
  origin: "Speculative sampling: Leviathan, Kalman and Matias (Google, 2023) and Chen et al.
    (DeepMind, 2023). Prompt-lookup drafting from Apoorv Saxena's prompt-lookup-decoding. The
    one-hot reduction, the GPU kernels and the engine wiring are the project's projects' own."
  credit:
    - Yaniv Leviathan
    - Matan Kalman
    - Yossi Matias
    - Charlie Chen et al. (DeepMind)
    - apoorvumang (Apoorv Saxena)
    - Niko1221 / @coldniko (Strata)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2211.17192
    - https://arxiv.org/abs/2302.01318
    - https://github.com/Niko1221/Strata
    - https://github.com/apoorvumang/prompt-lookup-decoding
---

## What it does

Speculative decoding is easy to make exact under greedy decoding: keep drafts while they equal the target's argmax.
Most real traffic is not greedy. Agent harnesses often send no temperature at all, so the server's default (usually
the model card's T=0.6-1.0) applies, and an engine whose drafts only run at T=0 gets no speculation for exactly the
long, repetitive agent sessions where it pays most. Speculative sampling closes that gap: the target verifies a run of
drafts in one pass and accepts or rejects each with a rule that leaves the output distribution identical to sampling
token by token.

## How it works

For each draft position i, with target distribution p (after temperature, top-k, top-p, min-p and penalties, in the
same order the plain sampler applies them) and draft distribution q:

1. Accept draft d_i with probability `min(1, p(d_i) / q(d_i))`.
2. On the first rejection, sample the replacement from `norm(max(p - q, 0))` and stop.
3. If all drafts are accepted, sample one bonus token from the target row after the last draft.

**One-hot drafts.** Argmax drafts, greedy MTP drafts and prompt-lookup (n-gram copy) drafts are deterministic, so q is
a point mass on d. The rule collapses to: keep d with probability p(d); otherwise sample from p with d removed and
renormalized. dsx's `Sampler::accept_or_resample(logits, d)` is exactly this, built on the same `dist()` function the
plain sampler uses, so the accepted-or-resampled token is distributed exactly as `sample(logits)`. Volta's server does
the same over `exp((l - max)/t)` weights with an optional top-p nucleus, and if the nucleus consisted only of the
rejected token it falls back to everything else.

**Temperature-matched stochastic drafts (q4x).** With greedy drafts at T=1 the acceptance rate is p(argmax), which is
low on flat thinking-mode distributions. q4x's `draft_mtp` instead samples each draft from the MTP head at the
request's own temperature, top-p and top-k (using the GPU `sampler_topk_p1/p2` kernels) and records q_T(d_i);
`lossless_verify_topk_stochastic` compares against the target's p_T over the GPU top-K and applies the full
min(1, p/q) rule with residual resampling. A 40,000-trial unit test checks that the empirical output distribution
matches the target. This variant has its own page, [temperature-matched-stochastic-drafting](<./temperature-matched-stochastic-drafting.md>).

**GPU kernel (Volta `vspec_sample`).** One 1024-thread block per session does acceptance, residual and next-token
sampling, and returns only `(drafts kept, token)`. Inputs per row: an int table `[rb, nd, d0..d7]` (first logits row,
draft count up to 8, draft ids) and a float table `[temp, u0..u8]` with nd + 1 uniforms drawn on the host. Each thread
owns a contiguous slice of the vocabulary; the block finds the max with the (larger value, lower index) order, computes
exp weights, and a block prefix sum over the per-thread slice sums orders the cumulative weights by token id, so
inverse-CDF sampling with the host uniform is deterministic. Draft j is kept with probability p(d_j); at the first
rejection the token is drawn from p with d_j removed; if all are kept it samples from row rb + nd. Rows with top-p < 1,
an active hesitation penalty or (by default) head-parallel mode stay on the CPU path.

**GPU kernel for sampled (non-one-hot) proposals (dsx AMD `reject_logits_b`).** Built 2026-10-24 for DSpark/MTP
proposals that are themselves sampled from the draft distribution q rather than argmax. One 1,024-thread block per
verify row reads the target logits p and, when `qrow >= 0`, the draft head's logits row q. It reduces both maxima,
then both FP64 masses with the same 30-temperature-unit cutoff the CPU sampler uses. Thread 0 accepts the draft d
when `p(d) >= q(d)` or `u_accept < p(d) / q(d)`. Otherwise the block draws the recovery token from the unnormalized
residual `max(p/P - q/Q, 0)` with the two-level inverse-CDF draw of `sample_logits_b` (per-thread strided slice
masses, wave and block prefix sums, `atomicMin` winner, `__ballot` endpoint fallback), using a second uniform. Rows
with `qrow < 0` (prompt-lookup or bonus rows) sample p directly. Each row needs two host uniforms and returns one int.

**RNG.** qfnx's GPU sampler uses a counter-based Philox4x32-10 keyed by seed and step
(`philox((i, step_lo, step_hi, 0), seed).x >> 8` scaled to [0, 1)), so uniforms can be generated inside CUDA graphs
without RNG state; the host side uses SplitMix64.

**Verify batch shape (dsx AMD).** `DSXA_VERIFY_ROWS=31` caps the total verify rows per step: with five desired
proposals it allows lengths 5/5/5/5/5/4/3/2 at one through eight sessions, because throughput dropped when the verify
batch crossed 32 rows on that engine (cause unresolved).

## Why it fits the hardware and the model

Decode on all of these machines is weight-bandwidth bound, so verifying 4-8 positions costs little more than one.
Long agent contexts (a 258K shared code prefix in the dsx demo) make prompt-lookup drafts very likely to be right,
and MTP heads give 0.6-0.9 acceptance. The gain disappears if the sampler itself is slow: a host sampler that copies
each verified row's logits and walks the vocabulary on one core can eat the whole win (see
[host-sampler-candidate-truncation](<./host-sampler-candidate-truncation.md>) and [gpu-sampling-ids-only-readback](<./gpu-sampling-ids-only-readback.md>)).

## Results

| Project | Hardware and conditions | Result |
|---|---|---|
| dsx | MI325X, copy request, 1 session, T 0.6 / top-p 0.95 | 271 tok/s, acceptance 0.76, output similarity 0.9992 |
| dsx | MI325X, 8 sessions sharing a ~258K prefix (`lspec`) | 64 tok/s each plain -> 92 tok/s each with prompt-lookup |
| dsx | MI325X, T 0.6, before the sampler fix | only ~40% of drafts accepted, ~1.2 tokens/session/step at ~34 ms/step |
| dsx | MI325X, 8 concurrent sampled rewrites (0.6 / 0.95), host sampler fixed (one logits copy per step, sessions on parallel threads, ~20 serial 129K-vocab row passes per step removed) | 435-482 -> 580-644 tok/s total, step 67-78 -> 48-65 ms, acceptance unchanged (0.67-0.73) |
| dsx (AMD) | MI325X, `reject_bench.hip`: targeted cases plus a 16-token toy p = (.6, .3, .1), q = (.1, .3, .6) histogram over 128,000 draws (32 rows x 4,000 rounds) | 1,152 targeted cases pass; output histogram within 0.006 of p, acceptance near the expected 0.5 |
| dsx (AMD) | MI325X, 4 sessions, recorded shape-code requests replayed with sampled DSpark proposals (`prob_draft`, `gpu_sample`, draft limit 4) | about 147 aggregate decode tok/s with 0.44 drafts accepted per pass, slower than ordinary decode (about 268 aggregate in the GPU-sampling gauntlet); path not adopted. Native-MXFP4 and 3-bit draft experts had both accepted about 0.3 per pass |
| volta | 8x V100, 64 code sessions, CPU sampler | 20 -> 27 tok/s each with drafts |
| volta | 8x V100, 8 concurrent 1000-token answers at T=1, DP, 128K, vspec_sample on GPU | 51 -> 80-89 tok/s per request; step 66 -> 40 ms; 349 -> 530-588 tok/s total; acceptance 0.645 (CPU) vs 0.625 / 0.719 (GPU runs); first-token histograms over 400 samples agree |
| volta | server table, 1 / 8 / 32 streams | 38 / 29 / 20 -> 93 / 72 / 39 tok/s per stream |
| q4x | 2x RTX 3090, T=1.0 thinking=medium, Pelican SVG prompt, 1,200 tokens | 240.0 -> 329.5 tok/s (+37.3%, stochastic MTP drafts) |
| qfnx | 2x RTX 3090 + CPU experts, greedy suite | MTP-1 acceptance 89.10-89.16%, 3.15 tokens/step live; removing an old spec fallback policy gave 96.19 tok/s median (+15.9%) |
| Strata | Radeon 8060S UD-Q4_K_XL, `--spec 4 --mtp`, T=1.0, 12-13 requests per arm | coupled/Gumbel drafts: accepted 52.8% -> 59.9%, 41.1 -> 44.9 tok/s |
| Strata | RTX 3060 IQ3_XXS, 12 interleaved pairs | 62.1% -> 66.9% -> 68.0% accepted, decode 43.3 vs 42.8 tok/s (noise); median tok/s at T 0.3/0.7/1.0: default 42.4/43.2/43.3, coupled 40.6/42.4/43.3, rejection sampling 41.0/42.6/42.6 |

## Tradeoffs and pitfalls

- **Exact means exact in distribution, not in text.** Volta's GPU and CPU paths consume RNG differently and reduce in
  different orders, so equal seeds do not give identical text. For bit-identical output with and without drafts, use
  shared hashed Gumbel noise instead ([hashed-gumbel-noise-exact-verify](<./hashed-gumbel-noise-exact-verify.md>)).
- **Every logits adjustment must be inside p.** The acceptance test has to see the same temperature, top-k, top-p,
  min-p, penalties and masks as the plain sampler, in the same order (qfnx follows HF order). Volta and dsx turn drafts
  off while a hesitation penalty is active rather than fold it into p.
- **Draft-side filters break exactness unless they are part of q.** Strata found that gating drafts with
  `--spec-min-p` on the token the draft head drew, while computing acceptance against the unfiltered q, shifts the
  output: with p = (0.5, 0.5), q = (0.875, 0.125) and a 0.5 threshold the old rule produced (0.5625, 0.4375). The fix
  keeps q's mass on tokens that pass the gate (mu, not renormalized), accepts D with min(1, p(D)/mu(D)), and draws
  replacements for rejections and failed gates from the positive part of p - mu. Strata verifies this by exact
  enumeration on a two-token vocabulary.
- **Sampled drafting is not automatically faster.** Strata's acceptance gains did not survive run-to-run noise on an
  RTX 3060, so the flags stay opt-in. q4x's +37% came from a thinking-mode workload where greedy drafts were rejected
  often.
- **Policy fallbacks can silently disable speculation.** qfnx's old `spec_policy` turned MTP off for 67% of tokens;
  forcing speculation on (`--no-spec-fallback`) was worth +15.9%.
- **Verify batch boundaries.** dsx AMD saw a throughput cliff past 32 verify rows and capped at 31 rows without finding
  the cause.
- **Output arrives in bursts.** Several accepted tokens land per step, so streaming looks bursty rather than one token
  at a time.
- **Remote demos lie about smoothness.** In the dsx demo, perceived smoothness was dominated by 130 ms RTT and ssh
  tunnel chunk bunching (150-550 ms pauses), not by the engine.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fast Inference from Transformers via Speculative Decoding](<https://arxiv.org/abs/2211.17192>)
- [Accelerating Large Language Model Decoding with Speculative Sampling](<https://arxiv.org/abs/2302.01318>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [apoorvumang/prompt-lookup-decoding](<https://github.com/apoorvumang/prompt-lookup-decoding>)

## Related techniques

- [Temperature-matched probabilistic draft sampling](<./temperature-matched-stochastic-drafting.md>)
- [Exact sampled verification via shared hashed Gumbel noise](<./hashed-gumbel-noise-exact-verify.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step)](<./host-sampler-candidate-truncation.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Hesitation-token logit penalty inside the reasoning block](<./hesitation-token-logit-penalty.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
