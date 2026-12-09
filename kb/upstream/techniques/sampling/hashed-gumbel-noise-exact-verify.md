---
id: hashed-gumbel-noise-exact-verify
name: Exact sampled verification via shared hashed Gumbel noise
category: sampling
secondary_categories:
  - speculative
summary: Sample with Gumbel-max using noise hashed from (request seed, output position, token id),
  so a verify row at output position g draws exactly the token plain decoding would draw at g;
  drafts are accepted while they equal that pick, making sampled speculation output-identical to
  non-speculative decoding without draft probabilities or rejection bookkeeping.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - stateless integer hash in registers
model_features:
  - MTP head
  - prompt-lookup point-mass drafts
  - Gated DeltaNet state rollback via spare slots
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gumbel-max-counter-hash-sampling
  - radix-select-topk-topp-threshold
  - exact-speculative-rejection-sampling
  - exact-spec-batch-invariant-verify
  - prompt-lookup-ngram-drafting
  - native-mtp-chained-self-speculation
  - temperature-matched-stochastic-drafting
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "GPU tests: speculative decoding gives the same tokens as decoding without it, greedy and
      sampled"
lineage:
  origin: The coupling idea (shared Gumbel noise makes two samplers agree) is published as
    Drafter-Invariant Speculative Decoding by Daliri, Musco and Suresh (arXiv 2408.07978); our
    sources do not cite it, and pocket-engine's implementation was written independently as a
    consequence of its hashed Gumbel sampler.
  credit:
    - project contributors (pocket-engine sessions)
    - Majid Daliri
    - Christopher Musco
    - Ananda Theertha Suresh
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2408.07978
---

## What it does

Standard speculative sampling (min(1, p/q) accept, residual resample) preserves the output distribution but not the
output itself: with the same seed, a run with drafts and a run without produce different text, because the two paths
consume random numbers differently. That makes testing hard (no token-exact comparison against a reference) and
makes results depend on whether speculation happened to be on.

pocket-engine samples with Gumbel-max and makes the noise a pure function of (seed, output position, token id). The
token at output position g is therefore `argmax_i(x_i / T + G(seed, g, i))` over the filtered candidates, regardless
of which forward pass computed the logits. A verify pass that feeds drafts d_1..d_k computes, for each fed position,
the same pick plain decoding would have made there. Drafts are accepted while they equal that pick; the first
mismatch is replaced by the pick itself, and all rows after it are discarded. Output with drafting is identical to
output without it, for greedy and sampled requests alike.

## How it works

1. The scheduler fills a per-row seed for every output row of the step: `g = generated_len + j` for the j-th output
   row of a sequence, `seed = request_seed ^ g * 0x9e3779b97f4a7c15`, folded to 32 bits. Plain decode and verify use
   the same formula, so a row computing output position g always gets the same seed.
2. The sample kernel filters (min-p, top-k, top-p by radix select) and then takes
   `argmax(x / T - log(-log(u)))` with `u = hash(seed_row, token_index)` (lowbias32 `mix32`, 24-bit uniform).
   T <= 0 rows skip the noise and are plain greedy with lowest-index ties.
3. The host compares each draft with the returned pick for its row. Keep while equal; at the first mismatch emit the
   pick; if all match, the last row's pick is the bonus token.
4. Linear-attention state (Gated DeltaNet) has advanced through rejected drafts during verify; the engine writes the
   state after each draft into a spare slot and rolls back by choosing the slot of the last accepted position.

Acceptance probability is unchanged from point-mass speculative sampling: a draft d at a position is accepted iff
the Gumbel argmax equals d, which happens with probability p(d). The difference is that the outcome is determined by
the seed rather than by an extra uniform.

## Why it fits the hardware and the model

The verification needs nothing beyond the sampler's own output ids: no draft distribution q, no full logits on the
host, no residual distribution. That keeps the D2H traffic at one int per row and lets the same kernel serve decode,
verify and prefill-last-row sampling inside CUDA graphs. It fits drafters that propose point masses: prompt lookup
n-grams and argmax MTP chains.

## Results

pocket-engine's GPU test suite asserts that speculative decoding gives the same tokens as decoding without it. No
throughput number is attributed to the coupling itself; it is the correctness basis that let MTP and n-gram drafts stay
on for sampled requests.

## Tradeoffs and pitfalls

- **Exactness requires bit-identical logits.** A verify pass that runs a different batch shape or reduction order
  from plain decode produces slightly different logits, and a near-tie in `x/T + g` can flip. The guarantee is only as
  good as the engine's batch invariance ([exact-spec-batch-invariant-verify](<../speculative/exact-spec-batch-invariant-verify.md>)).
- **Point-mass drafts only.** A drafter that samples from its own distribution q gains nothing here; to exploit q
  (higher acceptance at high temperature) you need min(1, p/q) rejection sampling, or a drafter that uses the same
  Gumbel noise on its own logits (the Daliri et al. construction).
- The seed must depend on output position, not on step or row index; otherwise speculation changes which noise a
  position sees.
- Any filtering (top-k/top-p/min-p, penalties, grammar masks) must be applied identically on decode and verify rows.
- The pocket-engine survey notes HyperQwen lost ~8% on sampled requests when point-mass lookup drafts replaced better
  drafter proposals, and gated lookup to greedy; pocket-engine's conclusion was to pick drafts by score rather than
  blind override.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Coupling without Communication and Drafter-Invariant Speculative Decoding](<https://arxiv.org/abs/2408.07978>)

## Related techniques

- [Gumbel-max temperature sampling with counter-based hash(seed, index) noise](<./gumbel-max-counter-hash-sampling.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Temperature-matched probabilistic draft sampling](<./temperature-matched-stochastic-drafting.md>)

<!-- END GENERATED REFERENCES -->
