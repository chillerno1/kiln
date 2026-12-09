---
id: gpu-sampling-ids-only-readback
name: On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe
category: sampling
secondary_categories:
  - speculative
  - prefill-batching
  - serving-system
summary: Run argmax, top-k and categorical sampling on the GPU (including inside captured graphs and
  for the last row of prefill chunks) and copy back only token ids, confidences or a top-K candidate
  list instead of the full-vocabulary FP32 logits block, removing a blocking multi-megabyte D2H copy
  and a CPU pass over 129K-248K floats per row.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU1 on PCIe 3.0 x4)
  - 8x V100-SXM2-32GB (sm_70)
  - i7-12700K host
hardware_features:
  - multi-block reductions
  - zero-copy mapped host memory
  - CUDA graphs
model_features:
  - large vocab 129
  - 280 (DeepSeek) / 248
  - 320 (Qwen)
  - speculative verify rows (up to 8 per step)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: PCIe
related:
  - exact-speculative-rejection-sampling
  - sort-free-small-k-topk-multiblock-softmax
  - host-sampler-candidate-truncation
  - deterministic-multiblock-argmax-lowest-index
  - screened-lm-head-exact-argmax
  - radix-select-topk-topp-threshold
  - vocab-sharded-sampling-across-gpus
  - mixed-verify-prefill-step
  - graph-capturable-device-side-params
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-24
    result: "RTX 3090 + 12700K, T16 quant: sampling call 0.69 -> 0.078 ms; decode 44.5468 -> 45.5407
      tok/s (+2.23%), 6 paired runs, all 768 draws matched"
  - project: q4x
    status: default
    date: 2026-12-04
    result: D2H per verify step 7.95 MB -> 1.28 KB; live pt=6,037 T=1.0 90.7 -> 126.3 tok/s and 6K
      decode 81.7 -> 141.2 tok/s (both together with other changes in the commit)
  - project: volta
    status: default
    date: 2026-10-21
    result: greedy verify downloads ids only; unmeasured separately
  - project: volta
    status: default
    date: 2026-10-24
    result: "8x V100, A/B/B/A four-client traces: fixed 112.24 -> 126.03 (+12.29%) and 116.90 -> 128.13
      (+9.60%); mixed 63.28 -> 74.48 (+17.70%) and 63.35 -> 73.36 (+15.80%) tok/s"
  - project: dsx
    status: opt-in
    date: 2026-10-24
    result: "MI325X: about 76 us for four rows in the isolated bench; 768/768 test draws equal to a
      long-double CPU reference; whole-engine decode gain not separately measured"
lineage:
  origin: Original to the project's projects as engine work; GPU-side sampling is standard in
    vLLM/SGLang/FlashInfer. q4x's blueprint lists HyperQwen's fast GPU top-k as the model for its
    sampler.
  credit:
    - project contributors (dsx gauntlet window, Volta six-hour run)
    - project contributors (Volta Main session)
    - syv-ai (HyperQwen)
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

The lm_head writes a logits row of 129,280 (DeepSeek) or 248,320 (Qwen) FP32 values per output position. A host-side
sampler needs the whole row: 0.5-1 MB per row, times up to 8 verify rows per step, through a blocking (often pageable)
copy, followed by a single-threaded pass over the vocabulary. At 30-40 ms steps this is a measurable share; at
10 ms steps with speculation it can be a third of the step. The technique keeps the decision on the GPU and returns
only what the host needs: a token id (4 bytes), an id plus confidence (8 bytes), the number of drafts kept and the
next token, or a top-K list of ids and probabilities for verification.

## How it works

The variants differ by what the host still has to decide.

- **Greedy and greedy verify.** A per-row argmax kernel (Volta `vargmax_rows`: one block per row, (value, lower
  index) reduction; q4x `sampler_argmax_p1/p2`: 128 blocks per row then a merge) writes ids. The host compares them
  with drafts. q4x's `argmax_conf` variant also returns the winner's probability (8 bytes per row) for confidence-based
  draft stopping; its greedy verify path writes results straight into zero-copy mapped host memory (32 bytes instead
  of 8 MB). In head-parallel Volta, each GPU returns its slice's (value, id) pair and the pairs are merged.
- **Categorical sampling (dsx).** Three kernels replace the CPU distribution build: a per-256-element block max with
  a non-finite flag (`__syncthreads_or`), a weights kernel that reduces the maxima and computes exp weights with the
  CPU sampler's max-30 cutoff and double-precision partial sums, and a draw using one 53-bit uniform supplied by the
  CPU. Only the token returns. Scratch is allocated after expert placement so it does not displace experts. Any
  non-finite logit or unsupported setting falls back to the CPU path without consuming the CPU RNG, so the CPU stream
  stays in step. Eligible requests: temperature 1, top-p >= 1, no hesitation penalty.
- **Two-level inverse-CDF draw in one block (dsx AMD).** `sample_logits_b` runs one 1,024-thread block per row
  (16 wave64s). Each thread sums the FP64 weights `exp((l - max) / T)` of its strided slice of the vocabulary (tokens
  `tid, tid + 1024, ...`), keeping only logits within 30 temperature units of the max, as the CPU sampler does; the
  max comes from the greedy argmax the engine already computed. A wave prefix sum (`__shfl_up` over 64 lanes) and a
  second prefix sum over the 16 wave totals give each thread its CDF interval. The thread whose interval holds
  `u * total` (one CPU-supplied FP64 uniform per row) wins by `atomicMin`, then walks only its own strided slice,
  subtracting weights until the remainder goes negative. A `__ballot` of threads with positive mass picks the last
  such thread as the endpoint when rounding leaves no winner (u at the very top of the range). So the kernel reads the
  row twice but only one thread does the serial walk, and the host gets one int per row. Rows with a non-finite max
  keep the argmax, as the CPU does; truncated distributions (top_p < 1) stay on the CPU path. `reject_logits_b` reuses
  the same two-level draw for speculative acceptance and residual recovery (see [exact-speculative-rejection-sampling](<./exact-speculative-rejection-sampling.md>)).
- **Top-K for sampled verify (q4x).** `sampler_topk_p1/p2` (see [sort-free-small-k-topk-multiblock-softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)) produce
  per-position top-K ids and normalized probabilities on the GPU; verification at T > 0 needs only those, so the
  copy drops from 8 x 248,320 x 4 B = 7.95 MB to 1.28 KB per step, and the CPU no longer scans ~2M floats per
  verify step. The same kernels apply the presence penalty on device.
- **Speculative sampling on the GPU (Volta).** `vspec_sample` returns `(drafts kept, token)` per session; see
  [exact-speculative-rejection-sampling](<./exact-speculative-rejection-sampling.md>).
- **Prefill rows.** Volta first limited GPU sampling to rows with at most 9 tokens, so one session prefilling a long
  chunk forced every session in that step onto the CPU logits-download path. Commit [revision omitted] lets a long prefill chunk
  sample only its last row on the GPU with zero drafts, keeping the 8-draft limit for decoding rows and the top-p,
  hesitation and head-parallel exclusions. It was a Rust-only change (identical sm_70 fatbin), checked against 64
  controlled table cases including last-row indices 31, 32 and 63.

## Why it fits the hardware and the model

The second GPU in the test 2x3090 boxes sits on PCIe 3.0 x4 and the host links are shared with expert traffic, so any
per-step multi-megabyte copy competes with real work. Large vocabularies make each row expensive to move and to scan
on one CPU core. Speculation multiplies the rows per step by the verify width. The GPU already has the row in L2 right
after the lm_head, so a reduction over it costs tens of microseconds.

## Results

| Project | Hardware and conditions | Before -> after |
|---|---|---|
| dsx | RTX 3090 + i7-12700K, T16, 6 alternating CPU/GPU pairs of 128 forced tokens, fresh seed per pair, 125 W CPU cap | sampling call 0.69 -> 0.078 ms; 44.5468 -> 45.5407 tok/s (+2.23%); 768/768 sampled draws matched, same routing counts, no fallbacks |
| q4x | 2x RTX 3090, Qwen4-35B-A3B, T=1.0, live prompt of 6,037 tokens | 90.7 -> 126.3 tok/s (with the commit's other changes: tensor-core split-KV verify, DFlash2 prefix cache) |
| q4x | same, 6K decode | 81.7 -> 141.2 tok/s (same caveat); D2H 7.95 MB -> 1.28 KB per step |
| volta | 8x V100, four-client traces, A/B/B/A | fixed 112.24 -> 126.03 and 116.90 -> 128.13 tok/s; mixed 63.28 -> 74.48 and 63.35 -> 73.36 tok/s |
| volta | vargmax_rows | unmeasured separately |
| dsx (AMD) | MI325X, `sample_bench.hip`, 129,280-token rows, 6 logit modes (flat, one-hot, Gaussian, -inf holes, NaN holes, +inf) x 4 temperatures x 32 rows | 768/768 draws equal to a long-double reference; about 76 us for four rows (from the run's notes); full-engine gain unmeasured, kept opt-in |

## Tradeoffs and pitfalls

- **Sampling equivalence is not bit equivalence.** dsx's GPU weights use FP32 exponentials and double sums while the
  CPU uses FP64 exponentials, so rare CDF rounding differences remain possible; dsx kept it opt-in and called the
  result a screening result, not proof of universal sample equivalence.
- **Eligibility rules leak.** A single ineligible row (long prefill, top-p < 1, hesitation penalty, a penalty
  setting) can push the whole step to the slow path. Volta's prefill gate cost 10-18%. In q4x a server default of
  presence_penalty=1.5 for reasoning-off requests silently sent non-thinking traffic to the eager path with an 8 MB
  D2H (fixed by allowing the penalty on device; see [screened-lm-head-exact-argmax](<./screened-lm-head-exact-argmax.md>)).
- **Check the reference too.** The first dsx AMD bench run flagged a mismatch at a uniform draw just below 1; the
  cause was rounding in the double-precision CPU reference, and switching the reference's per-thread masses and total
  to `long double` made all 768 cases agree. The bench now prints any remaining difference as a CDF-boundary case with
  its quantile error, failing only above 2e-12.
- **Fallback must not consume the RNG** of the other path, or seeded runs diverge after the first fallback.
- **Measure with the model card's sampling.** Greedy benchmarks hide the whole cost; the q4x and qfnx gaps only
  showed up at T=1.0 and with penalties on.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step)](<./host-sampler-candidate-truncation.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<./deterministic-multiblock-argmax-lowest-index.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
