---
id: sort-free-small-k-topk-multiblock-softmax
name: Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax
category: sampling
secondary_categories:
  - speculative
summary: When top-k is small (<= 64, default 20) and known on the host, select candidates with a
  two-pass multi-block top-k (each of 64 blocks extracts its local top-K by K rounds of register
  max, then one block merges the 64*K candidates) instead of sorting the 248K vocabulary, apply
  temperature, softmax and top-p over the K survivors, and return only the sampled token and the
  K-entry distribution.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - 2x RTX 3090
hardware_features:
  - register-resident per-thread candidate arrays
  - warp shuffles
  - multi-block grid per row
model_features:
  - 248,320-token vocabulary
  - MTP and DFlash2 drafts verified at T > 0
models:
  - Qwen3.8-27B (W4A16 AutoRound / AWQ)
  - Qwen3.8-27B-TWIN-TURBO-709
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - radix-select-topk-topp-threshold
  - gpu-sampling-ids-only-readback
  - exact-speculative-rejection-sampling
  - temperature-matched-stochastic-drafting
  - screened-lm-head-exact-argmax
  - sparse-penalties-logit-bias-single-pass
  - split-kv-multi-query-verify-attention
  - deterministic-multiblock-argmax-lowest-index
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Qwen3.8-27B on one RTX 3090, single stream on realistic prompts: 90 / 98 -> 93 / 99 tok/s
      (+4% at default sampling), together with the split-KV verify attention patch"
  - project: q4x
    status: default
    date: 2026-12-04
    result: sampled verify downloads 1.28 KB instead of 7.95 MB of logits per step; greedy verify reads
      back 32 B via zero-copy memory instead of 8 MB
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured; raw top-K logits path for TP=2 stochastic verification pulls ~1.5 KB instead of
      ~6 MB
lineage:
  origin: HyperQwen by syv-ai (Mads Henrichsen and contributors), a vLLM patch series for Qwen3.8-27B
    on one RTX 3090; q4x and q38x headers call their samplers 'HyperQwen-style'.
  credit:
    - syv-ai / mhenrichsen (HyperQwen)
    - the project team (fork the project team/HyperQwen)
    - project contributors (q4x, q38x)
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

HyperQwen found that vLLM's top-k/top-p masking sorted the whole 248K vocabulary for every row and ran the softmax
with one thread block per row: 140 us for a single 248K-wide row, called several times per speculative step. With
top-k known on the host and small (Qwen's recommended top_k is 20), there is no reason to touch more than k
candidates after one selection pass: the mask becomes one `torch.topk`, the softmax is spread over many blocks, and
drafts are sampled from the same truncated support as the target. q4x rewrote the idea as two CUDA kernels that run
inside its own engine and return only ids and probabilities.

## How it works

q4x / q38x `sampler.cuh`, for T rows of V = 248,320 logits:

**Optional presence penalty first.** `sampler_presence_penalty`: grid (ceil(n_seen / 256), T), subtracts the penalty
from each unique seen token id in place.

**Pass 1, `sampler_topk_p1`**, grid (64, T), 256 threads. The 64 x 256 = 16,384 threads of a row stride over the
vocabulary, so each thread holds at most 16 elements (248,320 / 16,384 = 15.2) in registers
(`local_v[16]`, `local_i[16]`). Then K rounds (K <= 64):

1. each thread finds the max of its own <= 16 values,
2. a warp shuffle reduction with (larger value, lower index) ties,
3. thread 0 merges the 8 warp winners and writes `sh_v[k], sh_i[k]`,
4. the owning thread sets its copy of the winner to -inf.

The block writes its K candidates to `part_vals/part_ids[t, b, 0..K)`. No sort, no shared-memory heap; everything
except the K winners stays in registers.

**Pass 2, `sampler_topk_p2`**, grid (T), 256 threads. The 64 x K <= 4,096 candidates are loaded 16 per thread and the
same K-round extraction gives the exact global top-K in descending order. Thread 0 then computes
`exp((v_k - v_0) / T)` over the K values, normalizes, accumulates until the cumulative probability reaches top_p,
renormalizes the kept prefix, zeroes the rest and samples with a uniform `u[t]` supplied per row. It writes the token
and, optionally, the K probabilities and ids, which speculative verification uses for min(1, p/q) acceptance.

**Raw variant (q38x `sampler_topk_raw_p2`).** Returns the top-K raw FP32 logits and local vocab ids so each GPU in a
TP=2 vocab split can send its candidates (about 1.5 KB) and the merge plus softmax happens once.

A separate `sampler_argmax_p1/p2` pair (128 blocks per row) serves greedy rows, and `argmax_conf` adds the winner's
probability.

## Why it fits the hardware and the model

At K = 20 each thread does about 20 x 16 register compares plus 20 shuffle reductions, and the row is read once from
L2. Using 64 blocks per row puts most of a 3090's 82 SMs on one row at batch 1, where vLLM's one-block-per-row softmax
used one. The approach depends on Qwen's sampling defaults (top_k = 20, top_p = 0.95): with k known and small, the
softmax over the full vocabulary is never needed for sampling.

## Results

| Project | Conditions | Result |
|---|---|---|
| HyperQwen | Qwen3.8-27B W4A16, one RTX 3090 (250 W), default sampling, single stream on realistic prompts (two prompt sets) | 90 / 98 -> 93 / 99 tok/s (+4%) together with the split-KV verify attention patch; draft acceptance unchanged (69% / 70%) |
| q4x | 2x RTX 3090, Qwen4-35B-A3B, T > 0 verify of 8 rows | D2H 7.95 MB -> 1.28 KB per step; greedy verify readback 32 B instead of 8 MB; part of the gains in [gpu-sampling-ids-only-readback](<./gpu-sampling-ids-only-readback.md>) |
| q38x | 2x RTX 3090, Qwen3.8-27B | unmeasured separately |

## Tradeoffs and pitfalls

- **Only valid when top-k is set.** The softmax runs over the K survivors, so the distribution is the top-k-truncated
  one. A request with top_k = 0 (no top-k) needs a different path, such as [radix-select-topk-topp-threshold](<./radix-select-topk-topp-threshold.md>) or a
  full-vocabulary softmax.
- **Hard per-thread capacity.** p1 holds at most 16 elements per thread (`count < 16`), so it covers
  V <= 64 x 256 x 16 = 262,144. A larger vocabulary would silently drop elements; the kernel has no check. Likewise
  p2 assumes 64 x K <= 4,096 candidates.
- K rounds of block-wide synchronization cost grows linearly in K; it is fast for K = 20 and slower near 64.
- The q4x header comment says pass 1 also accumulates a partial softmax sum, but the code shown does not; the softmax
  is computed only over the K candidates in pass 2.
- HyperQwen warmed and prewarmed its Triton kernels at boot (separate warmup patches) so the first requests did not
  pay compilation.
- Drafts should be sampled from the same truncated support as the target, or acceptance drops.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Temperature-matched probabilistic draft sampling](<./temperature-matched-stochastic-drafting.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<./deterministic-multiblock-argmax-lowest-index.md>)

<!-- END GENERATED REFERENCES -->
