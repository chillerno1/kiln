---
id: host-sampler-candidate-truncation
name: Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max,
  one copy per step)
category: sampling
secondary_categories:
  - serving-system
  - speculative
summary: "Keep a CPU sampler cheap by never sorting the full vocabulary: use partial selection
  (select_nth) for top-k and nucleus candidates, consider only tokens whose temperature-scaled logit
  is within 30 of the max (under 1.2e-8 of the mass over 129K tokens), copy every session's verify
  logits in one D2H per step, and sample sessions on parallel threads."
hardware:
  - AMD Instinct MI325X (gfx942) host
  - RTX 3090 (sm_86) + i7-12700K AVX-VNNI
  - 128 GB DDR4-3200
hardware_features:
  - multi-core host threads (std::thread::scope)
model_features:
  - large vocab 129,280
  - speculative verify rows
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - gpu-sampling-ids-only-readback
  - exact-speculative-rejection-sampling
  - sort-free-small-k-topk-multiblock-softmax
  - radix-select-topk-topp-threshold
  - sparse-penalties-logit-bias-single-pass
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: unmeasured separately (listed among FINDINGS section 5 dense-half optimizations)
  - project: dsx
    status: default
    date: 2026-10-23
    result: "MI325X, 8 concurrent sampled rewrites (T 0.6 / top-p 0.95): 435-482 -> 580-644 tok/s total,
      step 67-78 -> 48-65 ms, acceptance unchanged (0.67-0.73)"
lineage:
  origin: Original to dsx (project contributors sessions). Partial selection instead of sorting is a
    standard algorithmic move; the 30-unit cutoff and its mass bound are dsx's own, stated in the
    commit and code comment.
  credit:
    - project contributors (dsx sessions)
  confidence: high
  source_urls: []
---

## What it does

A CPU sampler over a 129,280-token vocabulary does three expensive things per row if written naively: a blocking
device-to-host copy of the row, a full sort for top-p, and an exp over every token. With speculation each session
contributes several verify rows per step, and with 8 sessions the serial host work becomes a third of the step. dsx
cut it in three ways: truncate the candidate set to tokens that can matter, use partial selection instead of sorts,
and batch the copy while parallelizing the per-session decisions.

## How it works

**Candidate cutoff.** For temperature T, compute the row max `mx` (ignoring NaN) and keep only tokens with
`l >= mx - 30 * T`, i.e. whose temperature-scaled logit is within 30 of the top one. Each excluded token has weight
below e^-30 (about 9.4e-14) relative to the top token, so all excluded tokens together hold less than
129,280 x 9.4e-14, about 1.2e-8, of the mass. Weights are `exp((l - mx) / T)` in f64 for the survivors only.

**Nucleus by growing partial selection.** If top_p < 1, set `target = top_p * sum` and start with k = min(64, n):
`select_nth_unstable_by(k - 1)` puts the k heaviest first, sort just those, and accumulate until the target is
reached; if k candidates are not enough, grow k by 4x and repeat. The usual nucleus is a few dozen tokens, so the
first round almost always ends it. The earlier 3090 path ([revision omitted]) made the same switch for its top-k candidate list:
`select_nth_unstable_by(k - 1)` followed by sorting only the first k, instead of sorting all 129K entries.

**Sampling.** Draw `r = u * mass` and walk the (unsorted for top_p = 1, sorted for the nucleus) candidates
subtracting weights. Speculative acceptance (`accept_or_resample`) reuses the same `dist()`, so the truncation is
consistent between plain sampling and verification.

**One copy per step, parallel sessions (MI325X runner).** All verify rows' logits come down in a single
`dtoh(rows_n * VOCAB)` copy, and sampled sessions are decided on `std::thread::scope` threads, one per session,
instead of one blocking copy and serial pass per row.

dsx's later opt-in GPU categorical sampler (`DSX_GPU_SAMPLE`) uses the same max-30 cutoff so its weights match the
CPU sampler's.

## Why it fits the hardware and the model

On the MI325X the GPU step was ~34 ms with 8 sessions; host-side sampling had grown to ~11 ms of it because each of
~20 verified rows per step triggered a 0.5 MB copy and a vocabulary pass on one core. Truncation turns the per-row
work into a single max scan plus work proportional to a small candidate set; threads spread what is left across the
host's many cores.

## Results

| Change | Hardware and conditions | Result |
|---|---|---|
| 30*T cutoff + one copy + parallel sessions ([revision omitted]) | MI325X, 8 concurrent sampled code rewrites, T 0.6 / top-p 0.95, prompt-lookup speculation | total 435-482 -> 580-644 tok/s; step 67-78 -> 48-65 ms; acceptance 0.67-0.73 before and after; host sampling ~1/3 of the step -> ~2% |
| Partial top-k selection ([revision omitted]) | RTX 3090 + 12700K | unmeasured separately |

## Tradeoffs and pitfalls

- The cutoff makes the sampled distribution differ from exact softmax by at most ~1.2e-8 of the mass at this vocab
  size; scale the bound with vocabulary size if you reuse it (248K tokens gives ~2.3e-8).
- NaN logits must be filtered before the max; dsx skips them for the max and returns greedy if the max is not finite.
- Truncation does not fix the copy itself. Moving sampling to the GPU ([gpu-sampling-ids-only-readback](<./gpu-sampling-ids-only-readback.md>)) removes it, and
  dsx later did that for eligible requests.
- An earlier variant (rayon for host work) shared cores with the spinning expert pool; the same [revision omitted] commit moved
  to plain threads (6.2 -> 0.6 ms for the Engram helper). Thread pools for sampling should not compete with spinning
  compute threads.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)

<!-- END GENERATED REFERENCES -->
