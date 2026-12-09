---
id: gumbel-max-counter-hash-sampling
name: Gumbel-max temperature sampling with counter-based hash(seed, index) noise
category: sampling
secondary_categories:
  - numerics
summary: Sample a token by adding Gumbel noise -log(-log(u)) to logits/T and taking the argmax, with
  u computed from a stateless integer hash of (seed, token index); this fuses sampling into one
  argmax pass with no softmax normalization, no prefix sum and no RNG state, and makes every draw
  reproducible from the seed.
hardware:
  - H100 SXM
  - RTX 5090 (sm_120a)
  - any CUDA GPU
hardware_features:
  - warp shuffles
  - integer multiply-xorshift hash in registers
model_features:
  - large vocab 248,320
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - hashed-gumbel-noise-exact-verify
  - radix-select-topk-topp-threshold
  - deterministic-multiblock-argmax-lowest-index
  - exact-speculative-rejection-sampling
  - graph-capturable-device-side-params
projects:
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: unmeasured; temperature only (no top-k/top-p); the crate moved to the project
      team/pocket-engine
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured in isolation; GPU tests check kept sets and sampled proportions against the
      model's probabilities
lineage:
  origin: Gumbel-max trick (E. J. Gumbel's extreme-value distribution; popularized for ML sampling by
    Maddison, Tarlow and Minka's A* sampling); counter-based RNG idea as in Salmon et al.'s
    Random123 (Philox). The hash used is Chris Wellons' lowbias32 from hash-prospector (constants
    0x7feb352d, 0x846ca68b). The kernel is original to switchyard-cuda / pocket-engine.
  credit:
    - E. J. Gumbel
    - Chris J. Maddison
    - Daniel Tarlow
    - Tom Minka
    - John Salmon et al. (Random123)
    - Chris Wellons (skeeto, lowbias32)
    - project contributors (switchyard-cuda / pocket-engine sessions)
  confidence: medium
  source_urls:
    - https://github.com/skeeto/hash-prospector
---

## What it does

Categorical sampling from softmax(logits / T) normally needs the row max, an exponentiated sum, a prefix sum (or a
sort) and a uniform random draw from a stateful generator. The Gumbel-max trick gives the same distribution from a
single argmax: if g_i are independent standard Gumbel variables, then `argmax_i(logit_i / T + g_i)` is distributed
exactly as softmax(logits / T). The kernel is the greedy argmax kernel with one extra term per element.

Making the noise a pure function of (seed, token index) removes RNG state entirely. Any thread can compute its own
noise, the draw is reproducible from the seed, and the kernel works unchanged inside CUDA graphs.

## How it works

Per row, one 1024-thread block:

```c
seed = mix32(seeds[r] ^ 0x9e3779b9);           // per row (and, via the host, per output position)
for i in thread's strided slice of V:
    x = logits[i];
    if (T > 0) {
        h = mix32(seed ^ mix32(i));
        u = ((h >> 8) + 0.5f) * (1.0f / 16777216);   // 24-bit uniform in (0, 1), never 0 or 1
        x = x / T - logf(-logf(u));                    // Gumbel noise
    }
    take max with (value, lower index) order
warp + block reduce, write the index
```

`mix32` is xorshift-multiply-xorshift-multiply-xorshift with shifts 16/15/16 and multipliers 0x7feb352d and
0x846ca68b (lowbias32). `T <= 0` skips the noise and gives greedy decoding with ties to the lowest index, so one kernel
serves both. The `+ 0.5` keeps u strictly inside (0, 1), so neither `log(0)` nor `log(-log(1))` can occur.

The kernel hashes only (seed, index), so the host must change the seed for every output position. pocket-engine's
scheduler sets `seed = request_seed ^ (g * 0x9e3779b97f4a7c15)` with g the index of the token being generated, then
folds it to 32 bits. That choice matters for speculation: the noise at output position g is the same whether the token
is produced by plain decode or by a verify row, which is what [hashed-gumbel-noise-exact-verify](<./hashed-gumbel-noise-exact-verify.md>) builds on.

pocket-engine later put this behind radix-select filtering (min-p, top-k, top-p): elements whose key falls below the
cutoff are skipped, and Gumbel-max runs over the survivors ([radix-select-topk-topp-threshold](<./radix-select-topk-topp-threshold.md>)).

## Why it fits the hardware and the model

The cost over a greedy argmax is one hash, two logs and a divide per element, all in registers, on data that is
already being read. For a 248K vocabulary the pass is bandwidth-bound on reading the FP32 row, so the extra ALU work is
close to free. No normalization pass and no block-wide prefix sum are needed, which removes two synchronizing
reductions from the per-step critical path at batch 1.

## Results

No isolated timing was recorded. switchyard's custom engine documented temperature-only sampling (no top-p/top-k).
pocket-engine's GPU tests check that sampled proportions match the model's probabilities and that filtered sets are
correct.

## Tradeoffs and pitfalls

- The uniform has 24 bits of resolution, so Gumbel noise is bounded (about -2.85 to 17.3). The tails of the
  distribution are truncated slightly; for tokens with tiny probabilities this is irrelevant in practice.
- Reproducibility holds only if logits are bit-identical. Different batch shapes or reduction orders upstream change
  logits and therefore samples, even with the same seed.
- The noise depends on the token index, so any change in vocabulary order or padding changes samples.
- The host must vary the seed per position; reusing one seed across positions correlates every draw.
- switchyard's version supported temperature only; top-k/top-p need a filtering step first, which pocket-engine added
  with radix select.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [skeeto/hash-prospector](<https://github.com/skeeto/hash-prospector>)

## Related techniques

- [Exact sampled verification via shared hashed Gumbel noise](<./hashed-gumbel-noise-exact-verify.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<./deterministic-multiblock-argmax-lowest-index.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<./exact-speculative-rejection-sampling.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
