---
id: radix-select-topk-topp-threshold
name: Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max
category: sampling
secondary_categories:
  - low-level-gpu
summary: Find the exact top-k and top-p cutoffs over a 248K-wide logits row with a 4-round 8-bit
  radix select on order-preserving float keys (per-warp shared-memory histograms, no sort), apply
  min-p as a key floor, then sample the survivors with hashed Gumbel-max so only token ids return to
  the host.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - shared-memory histograms with atomicAdd
  - warp shuffles
  - 1024-thread blocks
model_features:
  - 248,320-token vocabulary
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gumbel-max-counter-hash-sampling
  - hashed-gumbel-noise-exact-verify
  - sparse-penalties-logit-bias-single-pass
  - sort-free-small-k-topk-multiblock-softmax
  - gpu-sampling-ids-only-readback
  - deterministic-multiblock-argmax-lowest-index
  - structured-output-grammar-masks-llguidance
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured in isolation; GPU tests check kept sets and sampled proportions against the
      model's probabilities
lineage:
  origin: Radix selection on order-preserving float keys is the classic GPU k-selection method
    (PyTorch's CUDA topk uses a radix select); FlashInfer's sorting-free sampling kernels address
    the same problem differently. The combination with mass-based top-p, min-p floors and hashed
    Gumbel-max is original to pocket-engine.
  credit:
    - project contributors (pocket-engine sessions)
    - PyTorch CUDA topk (radix select)
    - FlashInfer (sorting-free sampling)
  confidence: medium
  source_urls:
    - https://flashinfer.ai/2025/03/10/sampling.html
---

## What it does

vLLM-style top-k/top-p masking sorts the whole vocabulary per row; for a 248,320-token Qwen row that is the slowest
part of sampling, and doing it on the host means copying the row out. pocket-engine never sorts. It computes the exact
key threshold for top-k (the k-th largest scaled logit) and for top-p (the smallest set holding top_p of the mass) by
radix selection, which needs a fixed number of passes over the row regardless of k or p. Elements at or above the
threshold survive, and a Gumbel-max argmax over the survivors draws the token in the same kernel.

## How it works

**Keys.** Map each float to an unsigned key whose integer order equals the float order:
`fkey(x) = (u & 0x80000000) ? ~u : (u | 0x80000000)` with u the float's bits. Thresholds are keys; "survives"
means `fkey(x) >= floor`.

**Radix select** (`radix_select(row, V, inv_t, m, floor, target, mass, ...)`, one 1024-thread block per row):

- Four rounds, shifts 24, 16, 8, 0. Each round is one pass over the row: every element with `key >= floor` and
  `(key & mask) == prefix` adds to bin `(key >> shift) & 255` of its warp's 256-entry histogram in shared memory
  (32 warps x 256 floats = 32 KB). It adds 1 in count mode, `exp(x - m)` in mass mode (x = logit / T, m = row max).
- The 32 warp histograms are summed into 256 bins. Thread 0 scans bins from 255 down, accumulating until
  `cum + bins[b] >= need`; that bin b becomes the next 8 bits of the prefix, and `need -= cum` carries into the next
  round. In mass mode the first round also computes the survivors' total and sets `need = top_p * total`.
- If no bin reaches `need` (fewer survivors than asked), it returns the incoming floor. Otherwise after four rounds
  the prefix is the largest key K whose elements >= K hold at least `target` (count or mass).

**Filter order** in `sample` (per row, only if T > 0 and some filter is set):

1. Row max m of x = logit / T.
2. min-p: `floor = fkey(m + log(min_p))`, i.e. keep tokens with probability at least min_p times the top one.
3. top-k: `floor = radix_select(..., floor, k, count)` among survivors of min-p.
4. top-p: `floor = radix_select(..., floor, top_p, mass)`, the smallest set holding top_p of the remaining mass.
5. Gumbel-max over survivors: `argmax(x - log(-log(u)))`, `u` from a hash of (per-position seed, token index),
   (value, lower index) reduction across the block. Only the id is written.

T <= 0 rows are greedy argmax with ties to the lowest index and skip all filtering. The same `radix_select` in count
mode, with T = 1, finds the k-th largest logit for `top_logprobs` (k up to 20): elements at or above it are collected
(up to 64 candidates, since ties may add a few), insertion-sorted largest first with ties by lower id.

## Why it fits the hardware and the model

The row is 1 MB of FP32 and sits in L2 right after the lm_head, so repeated passes are L2 reads, not HBM reads. Top-k
plus top-p costs up to eight histogram passes plus a max pass and the sampling pass, all in one launch with no global
synchronization, no temporary arrays and no host round trip. The cost is independent of k and p, which matters for
requests with top_k = 0 and top_p = 0.95, where a "small-k" sampler ([sort-free-small-k-topk-multiblock-softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)) does
not apply.

## Results

No isolated timing was recorded. Correctness is checked by GPU tests that compare kept sets and sampled proportions
with the model's probabilities. The sampler is the default on every pocket-engine target (Hopper, Blackwell, RTX 5090,
MI325X).

## Tradeoffs and pitfalls

- **Ties at the cutoff are all kept.** The threshold is a key, so if several tokens share the k-th value, more than k
  survive. That differs slightly from implementations that break ties by index.
- **One block per row** does all passes; at large batch it parallelizes across rows, but at batch 1 one SM does the
  work. A multi-block variant would need a cross-block histogram merge per round.
- **Float histogram atomics** make bin sums order-dependent in the last bits. In mass mode a token right at the top-p
  boundary could flip between runs (our reading of the code; not observed in our records). Count mode is exact up to
  2^24 elements.
- Mass mode uses `expf(x - m)` per element per round; four rounds recompute it four times. Caching the exp in shared
  memory is not possible at this row size.
- Filters apply in a fixed order (min-p, top-k, top-p); top-p is relative to the mass left after the earlier filters,
  which matches vLLM's semantics but not every API's.
- The kernel reads penalties, logit_bias and grammar masks already applied in place by `penalize`
  ([sparse-penalties-logit-bias-single-pass](<./sparse-penalties-logit-bias-single-pass.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sorting-Free GPU Kernels for LLM Sampling](<https://flashinfer.ai/2025/03/10/sampling.html>)

## Related techniques

- [Gumbel-max temperature sampling with counter-based hash(seed, index) noise](<./gumbel-max-counter-hash-sampling.md>)
- [Exact sampled verification via shared hashed Gumbel noise](<./hashed-gumbel-noise-exact-verify.md>)
- [Penalties, logit_bias and grammar masks applied sparsely in one logits pass](<./sparse-penalties-logit-bias-single-pass.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<./deterministic-multiblock-argmax-lowest-index.md>)
- [Structured output via llguidance masks computed per row on CPU cores and applied on GPU](<./structured-output-grammar-masks-llguidance.md>)

<!-- END GENERATED REFERENCES -->
