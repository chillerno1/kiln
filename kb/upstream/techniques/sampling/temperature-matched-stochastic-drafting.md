---
id: temperature-matched-stochastic-drafting
name: Temperature-matched probabilistic draft sampling
category: sampling
secondary_categories:
  - speculative
summary: When the target samples at T>0, sample each draft token from the draft model's distribution
  under the request's exact temperature/top-k/top-p, keep that distribution q, and verify with
  min(1, p/q) plus residual resampling; drafting the argmax instead (a delta q) caps acceptance at
  p_target(argmax) and throws away most of speculation's gain in high-entropy text.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no NVLink/P2P"
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - GPU top-k/top-p sampler kernels (sampler_topk_p1/p2)
  - small pinned device-to-host copy of the draft top-k
  - CUDA graphs keyed by sampling parameters
model_features:
  - MTP head
  - DFlash2 block drafter
  - truncated draft vocabulary
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: memory bandwidth
related:
  - exact-speculative-rejection-sampling
  - confidence-early-stop-drafting
  - native-mtp-chained-self-speculation
  - truncated-draft-vocabulary-head
  - dflash-block-diffusion-drafter
  - cuda-graph-draft-loop
  - gpu-sampling-ids-only-readback
  - sampling-defaults-against-quant-overthinking
  - cost-model-per-step-draft-length
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: "2x RTX 3090, Qwen4-35B-A3B, Pelican SVG prompt, 1,200 tokens, one stream: T=1.0
      thinking=medium 240.0 -> 329.5 tok/s; T=0.7 352.2 -> 344.7; T=0 420.3 -> 407.7"
  - project: other:hyperqwen
    status: default
    date: 2026-11-01
    result: "one RTX 3090, Qwen3.8-27B, single stream (model-default T / greedy): MTP-4 78/99 -> 90/98
      tok/s, 2.2/2.7 -> 2.6/2.7 tokens per step; shipped config greedy drafts 97/124 vs
      probabilistic ~114/~124"
lineage:
  origin: "Speculative sampling: Leviathan, Kalman and Matias, 'Fast Inference from Transformers via
    Speculative Decoding' (arXiv 2211.17192), and Chen et al. at DeepMind, 'Accelerating Large
    Language Model Decoding with Speculative Sampling' (arXiv 2302.01318). The deployed form came
    from vLLM's draft_sample_method option as configured by syv-ai's HyperQwen; q4x reimplemented it
    natively after a postmortem."
  credit:
    - Yaniv Leviathan, Matan Kalman, Yossi Matias (Google)
    - Charlie Chen et al. (DeepMind)
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM
    - project contributors (q4x postmortem)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2211.17192
    - https://arxiv.org/abs/2302.01318
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Speculative decoding keeps the target model's output distribution exact only if verification knows the probability
q(d) with which the drafter proposed each token d. The acceptance rule is: accept d with probability
min(1, p(d) / q(d)); on rejection, sample a replacement from the residual norm(max(0, p - q)). Expected acceptance
per position is the overlap sum over x of min(p(x), q(x)).

Many engines draft greedily: the drafter's argmax becomes the draft and q is treated as a delta (q(d) = 1). That is
still exact, but under a delta q the acceptance probability collapses to p(d), the target's probability of the
drafter's argmax. At T=0 that is fine, since the target is deterministic too. At T=1.0, in open-ended text where the
target's top token may hold 45-65% of the mass, every draft position has at best a 45-65% chance, and the chain
usually dies at the first or second draft.

The fix is to draft the way the target samples: apply the request's temperature, top-k and top-p to the draft
logits, sample the draft from that distribution q_T, and keep q_T for verification. When q_T and p_T agree, the
overlap sum of min(p, q) is close to 1 even though neither distribution is peaked. The q4x unit test makes the gap
concrete: with p = [0.50, 0.30, 0.20] and q = [0.25, 0.55, 0.20], stochastic drafting accepts 75% of the time. A
greedy drafter would always propose q's argmax (the second token) and be accepted with p = 30%, and even a drafter
whose argmax matched the target's could not exceed 50%.

## How it works

**q4x (native Rust/CUDA engine, Qwen4-35B-A3B on two RTX 3090s).** `draft_mtp` in `crates/q4x-cuda/src/model.rs`
chooses the mode per call:

```rust
let use_stochastic = !self.mtp_greedy_draft          // Q4X_MTP_GREEDY_DRAFT=1 forces argmax
    && params.temperature > 1e-6
    && (params.top_k == 0 || params.top_k <= 64);
let k_val = if params.top_k == 0 { 64 } else { params.top_k.min(64) };
```

In stochastic mode each MTP draft step runs the GPU sampler kernels `sampler_topk_p1`/`sampler_topk_p2` on the MTP
head's logits with `1/T` and `top_p`, which write the normalized top-`k_val` probabilities and ids contiguously into
one staging buffer. One pinned device-to-host copy brings back `[probs[0..k_val], ids[0..k_val]]` (at most 128
words). The host maps draft-vocabulary ids back to full-vocabulary ids when the truncated draft head is in use, draws
the draft token with a uniform from the request's RNG, pushes the token, and stores the whole `(id, q)` list as that
position's draft distribution. The next MTP step embeds the sampled token. In greedy mode the step instead copies 8
bytes (`[raw_id, p_max]`) and records `None` as the distribution.

Verification runs the target over the anchor plus drafts, and the same top-k sampler (or `sampler_topk_from_top64`)
produces the target's normalized top-`k_val` distribution per position under the same T/top-p. That is copied back
and handed to `lossless_verify_topk_stochastic` in `crates/q4x-cuda/src/spec.rs`, which for each draft position:

1. looks up p(d) in the target's top-k list (0 if absent) and q(d) in the stored draft list (1.0 for a delta draft);
2. accepts with probability `min(1, p_d / max(q_d, 1e-12))`;
3. on rejection, walks the target top-k list and samples from max(0, p(x) - q(x)) normalized, where q(x) is the
   stored draft probability (or the delta), falling back to plain sampling from p if the residual is empty, and
   returns;
4. if every draft is accepted, samples the bonus token from the last target row.

The same function serves delta drafts from prompt lookup, burst drafting and DFlash2 (`draft_dists[i] = None`), so one
verifier covers mixed draft sources. `lossless_verify_topk` is now a wrapper that passes `None`.

The CUDA graph for an MTP draft step is keyed by `(sparse, lm_head index, stochastic flag, k_val, inv_temp bits,
top_p bits)`, so each distinct sampling setting captures its own graph; the cache is cleared when it reaches 32
entries.

An optional early stop, `Q4X_MTP_STOCH_TAU`, ends the draft chain after at least two drafts once the running product
of draft top-1 probabilities falls below the threshold. Stopping on the draft's own confidence does not change the
output distribution. It shipped off by default (0.0); the greedy path keeps its own cutoff `Q4X_MTP_TAU` (default
0.25), described in [confidence-early-stop-drafting](<../speculative/confidence-early-stop-drafting.md>).

**HyperQwen (syv-ai's patched vLLM, Qwen3.8-27B on one RTX 3090).** Here the technique is vLLM's
`speculative_config` field `draft_sample_method`, set to `probabilistic` by HyperQwen's launch scripts for both the
MTP head and the DFlash2 drafter:

```
{"method":"mtp","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}
```

HyperQwen also carries a sampler patch that truncates drafts to the target's top-k/top-p, so q and p share a support,
and exposes `DRAFT_SAMPLE` (default `probabilistic`) and `DRAFT_TOKENS` (4 by default, 3 for `CTX=long`/`huge`).

## Why it fits the hardware and the model

Decode on these setups is weight-bandwidth bound: a verify pass over 5 positions costs little more than a pass over
1, so every accepted draft is nearly free throughput, and every rejected chain wastes a verify. A native MTP head
trained on the target's own hidden states produces a distribution close to the target's, which is exactly the
condition under which min(p, q) overlap is high while argmax agreement is low. Reasoning ("thinking") modes are the
worst case for greedy drafts because q4x's `thinking: medium` mode samples at T=1.0, and `<think>` prose has far
higher entropy than code.

At T=0 there is nothing to gain: q4x falls back to argmax drafting, and HyperQwen measured the same speed either way.
The extra cost of stochastic drafting is one larger readback per draft step (up to 128 words instead of 2) and host
work to sample and store the list, which is why q4x lost 2-3% at low temperature.

## Results

**q4x**, 2x RTX 3090 on the test machine, Qwen4-35B-A3B, one stream, Pelican SVG prompt, 1,200 generated tokens, before and after
commit [revision omitted] (agent's controlled A/B in the 2026-12-07 postmortem):

| Mode | Argmax (delta) drafts | Stochastic drafts | Change |
|---|---:|---:|---:|
| T=1.0, thinking=medium | 240.0 tok/s | 329.5 tok/s | +37.3% |
| T=0.7, thinking off | 352.2 tok/s | 344.7 tok/s | -2.1% |
| T=0.0, thinking off | 420.3 tok/s | 407.7 tok/s | -3.0% |

The postmortem named greedy drafting as the main reason thinking-mode decode averaged about 200-244 tok/s: drafts
early-stopped at K=2 and were rejected even when q_T and p_T agreed. It also found two smaller contributors that this
change does not address: `<think>` prose runs near 250 tok/s while SVG/Three.js code streams at 303-393 tok/s, and
QSA sparse-attention scoring adds about 15% past 2K context (294.5 tok/s short vs 249.2 tok/s at 11K). In the demo
recording after the fix, the first thinking turn sustained 255.9 tok/s over 10,809 tokens, up from 244.0 tok/s on
the previous take.

**HyperQwen**, one RTX 3090, Qwen3.8-27B W4A16, single-user mode, 8 realistic prompts, numbers given as
model-default sampling / greedy (from `docs/optimizations.md` and `single-user/README.md`):

| Config | tok/s | tokens per step | acceptance at position 0 |
|---|---:|---:|---:|
| MTP-4, int8 drafter, 40k draft head, fp16 state, argmax drafts | 78 / 99 | 2.2 / 2.7 | 58% / 70% |
| + `draft_sample_method: probabilistic`, k=4 (`CTX=fast`) | 90 / 98 | 2.6 / 2.7 | 69% / 70% |
| same, k=3 (`CTX=long`, FlashInfer, fp8 KV, 150k) | 84 / 89 | 2.5 / 2.4 | 69% / 71% |
| same, k=6 | 76 / 94 | 2.3 / 2.7 | |
| shipped fast variant (all later steps), probabilistic | ~114 / ~124 | 2.8 / 3.0 | 74% / 77% |
| same, k=5 | 106 / 105 | 3.0 / 2.9 | |
| same, `draft_sample_method: greedy` | 97 / 124 | 2.3 / 3.0 | |

Under default sampling, probabilistic drafting took MTP-4 from 78 to 90 tok/s and left greedy decoding flat (99 vs
98). On the final shipped configuration, switching back to greedy drafts drops default-sampling decode from ~114 to
97 tok/s while greedy decoding stays at 124; HyperQwen's README summarizes greedy drafts as "same speed at T=0, ~15%
slower at T>0". Four drafts was the knee: k=5 and k=6 were slower.

A separate HyperQwen measurement shows what losing q costs on the DFlash2 path (reference 3090, `CTX=fast`, k=15):
without the draft-logits buffer, 2.66 tokens per step and 101.4 tok/s; with it, 3.23 and 121.7 (vLLM 0.27.1 fork:
3.19 and 120.5).

## Tradeoffs and pitfalls

- **Greedy drafts are only optimal at T=0.** Any engine that drafts argmax and serves sampled requests is leaving
  acceptance on the table; check acceptance at the temperatures users actually send, especially thinking modes.
- **Exactness is relative to the truncated distribution.** q4x verifies against the target's top-`k_val`
  distribution, with `k_val = 64` when the request has no top_k, and only takes the stochastic path when top_k is 0
  or at most 64. For a request with no top_k, the sampled tail beyond the top 64 target tokens is dropped; the result
  equals the target only up to that truncation.
- **Drafts and target must use identical sampling transforms.** q4x passes the request's T, top-p and top-k into both
  the draft sampler and the verify sampler. A mismatch does not break exactness (the rule corrects for any q) but
  lowers acceptance.
- **The draft distribution has to survive to verify.** HyperQwen issue #73: vLLM's 0.27.1 fork allocated the
  draft-logits buffer unconditionally, but the 0.28 port inherited the upstream base class, which allocates it only
  when `draft_sample_method` is set. Without it the rejection test loses its denominator, the draft probability is
  pinned to 1, and acceptance becomes strictly stricter (about 16% lower; 101.4 vs 121.7 tok/s in the DFlash2
  measurement above). HyperQwen's scripts now always set `draft_sample_method`, and the boot log shows `draft_logits`
  when the buffer is present.
- **k=4 can crash FlashInfer on vLLM 0.28.0.** With fp8 KV (needed for 150k context), four drafts hit an illegal
  memory access as soon as one request finishes while another is mid-generation; club-3090 reported the same "n=4
  eventually dies, n=3 stable" pattern. HyperQwen's `CTX=long` therefore drafts 3 and gives up about 7%; `CTX=fast`
  (FlashAttention, bf16 KV, ~64k) keeps k=4.
- **A small cost at low temperature.** q4x measured -2.1% at T=0.7 and -3.0% at T=0 on the same build. T=0 still
  drafts argmax, so the T=0 loss is either overhead in the changed code path or run-to-run noise; it was not isolated.
- **Graph cache churn.** q4x captures a draft-step CUDA graph per distinct (k, T, top-p), and clears all 32 cached
  graphs when full. Clients that vary temperature per request will recapture often.
- **Test exactness statistically.** q4x's `lossless_verify_topk_stochastic_draft_preserves_exact_target_dist` runs
  40,000 trials with a mismatched q and checks each emitted frequency within 0.012 of p, plus the 75% expected
  acceptance; `lossless_verify_stochastic_preserves_target_distribution` covers the full-logits path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fast Inference from Transformers via Speculative Decoding](<https://arxiv.org/abs/2211.17192>)
- [Accelerating Large Language Model Decoding with Speculative Sampling](<https://arxiv.org/abs/2302.01318>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Confidence-based early stop of drafting](<../speculative/confidence-early-stop-drafting.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<./sampling-defaults-against-quant-overthinking.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<../speculative/cost-model-per-step-draft-length.md>)

<!-- END GENERATED REFERENCES -->
