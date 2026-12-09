---
id: deterministic-multiblock-argmax-lowest-index
name: Multi-block vocabulary argmax with (value, lowest index) total order
category: sampling
secondary_categories:
  - numerics
  - speculative
  - low-level-gpu
summary: Reduce the argmax over a large vocabulary across many blocks, with the last block (by
  atomic ticket) reducing the per-block pairs, and break exact ties toward the lowest token id so
  greedy output matches PyTorch/vLLM and does not depend on how the vocabulary was split.
hardware:
  - V100-SXM2-32GB (sm_70)
  - H100 SXM
  - RTX 5090 (sm_120a)
  - RTX 3090 (sm_86)
  - any CUDA GPU
hardware_features:
  - warp shuffles (__shfl_xor_sync)
  - float4 loads
  - atomic ticket counter
  - __threadfence
  - 64-bit atomicMax on packed keys
model_features:
  - large vocab (129, 280 DeepSeek, 248, 320 Qwen)
  - BF16 logits with frequent exact ties
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - screened-lm-head-exact-argmax
  - gpu-sampling-ids-only-readback
  - gumbel-max-counter-hash-sampling
  - vocab-sharded-sampling-across-gpus
  - teacher-forced-reference-accuracy
  - exact-spec-batch-invariant-verify
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: part of the fixes that reached 512/512 F32 greedy decisions matching the Transformers
      reference; the earlier misses (2-3 of 217) were exact ties
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: same rule carried into the custom CUDA engine; unmeasured separately
  - project: volta
    status: default
    date: 2026-10-23
    result: "DSpark Markov draft argmax, V100: 1 session 53.9 -> 5.1 us cold (28.9 -> 3.8 us warm); 8
      sessions 60.0 -> 13.8 us; 768/768 checks pick the same token; engine pass 25.52 -> 25.30 ms"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured separately
  - project: q4x
    status: default
    date: 2026-12-05
    result: unmeasured separately; packed (ordered value, ~row) key makes atomicMax pick the smallest
      row on ties
lineage:
  origin: Original to the project's projects. The tie rule copies torch.argmax semantics (first
    maximal element); the multi-block ticket reduction is the standard last-block-reduces pattern,
    written for Volta in the Volta Scout kernel lab.
  credit:
    - Codex (switchyard accuracy debugging)
    - project contributors (Volta Scout session)
    - PyTorch argmax semantics
  confidence: high
  source_urls: []
---

## What it does

Greedy decoding is an argmax over the vocabulary row. Two things make a naive GPU argmax wrong or slow. First, BF16
models produce exact ties between logits far more often than people expect, and a parallel reduction that keeps
"whichever lane won" returns a token that depends on thread layout. Greedy outputs then diverge from PyTorch, vLLM or
any reference that returns the first maximal element, and accuracy gates fail on what look like random tokens.
Second, one block per row is slow for a 129K-248K vocabulary: a single block cannot pull the row at full memory
bandwidth.

The technique defines a total order on (value, index): larger value wins, and on an exact tie the lower index wins.
Any reduction tree that applies this comparison at every merge returns the first maximal element, so the result is
independent of block count, warp order and vocabulary split. With that guarantee the argmax can be spread over many
blocks per row, with a final cheap reduction of the per-block pairs.

## How it works

The comparison used everywhere (thread-local scan, warp shuffle, block reduce, cross-block reduce):

```c
take(best, arg, v, i):  if (v > best || (v == best && i < arg)) { best = v; arg = i; }
init: best = -INF, arg = INT_MAX
```

Each thread scans its elements in increasing index order with a strict `x > best` (so the first maximum in its slice
survives and NaN is never taken, since `NaN > best` is false). Warp reduction uses `__shfl_xor_sync` on both value
and index with the same rule, then a block reduction over warp leaders.

Volta's `vmarkov_argmax2` (the DSpark Markov draft head's argmax over 129,280 entries) spreads one session's row over
many blocks:

- grid `(nb, S)` with `nb = ceil(160 / S)` (about two blocks per SM on an 80-SM V100 regardless of session count),
  256 threads, float4 loads (requires `vocab % 4 == 0`), two float4 of logits plus bias in flight per thread.
- Each block writes its `(max, index)` pair to `pval/pidx[s * nb + b]`, does `__threadfence()`, then takes a ticket
  with `atomicAdd(&tick[s], 1)`. The block that draws ticket `nb - 1` reduces the `nb` pairs with the same rule,
  writes `out[s * B + i]` and `prev[s]`, and resets `tick[s]` to zero for the next launch (the tick array is zeroed
  once before the first launch, so the kernel stays graph-replayable).
- A `pair` output mode writes `(value bits, index + base)` instead of the final token, so in head-parallel mode each
  GPU reduces its slice of the vocabulary and a later step combines the GPUs' pairs with the same order.

switchyard's native sampler does it in two reductions: a max reduction over the row, then a minimum-id reduction over
the entries equal to the max, using reusable GPU index and sentinel tensors. q4x packs the rule into one 64-bit key so
it can use `atomicMax`: `key = (order_preserving(value) << 32) | (0xFFFFFFFF - row)`, where the order-preserving map
is `u & 0x80000000 ? ~u : u | 0x80000000` on the float bits. Larger key means larger value, then smaller row.

## Why it fits the hardware and the model

The large vocabularies of DeepSeek (129,280) and Qwen (248,320) make the argmax a memory read of 0.5-1 MB per row in
FP32, which one block cannot do at full bandwidth. At one session on V100 the single-block version took 53.9 us cold;
spread over 160 blocks it took 5.1 us. At 8 sessions the kernel reads 8.3 MB (a logits row plus a bias row per
session) and lands at 13.8 us, which the lab report puts at the ~12 us floor for 690 GB/s. BF16 weights and
activations quantize logits coarsely enough that exact ties are common, which is why the tie rule matters in
practice rather than in theory.

## Results

| Project | Conditions | Result |
|---|---|---|
| switchyard | Qwen3.5 0.8B/2B/4B, F32 greedy decisions vs Transformers 5.17.0 oracle | 512/512 decisions match after the tie fix (together with other arithmetic fixes); earlier misses of 2-3 of 217 were exact ties |
| volta | V100-SXM2-32GB, vocab 129,280, draft length B = 5, graph-timed per call | 1 session 53.9 / 28.9 us (cold / warm) -> 5.1 / 3.8 us; 2 sessions 56.1 / 30.5 -> 6.4 / 4.3; 4 sessions 59.0 / 53.3 -> 9.1 / 6.7; 8 sessions 60.0 / 59.8 -> 13.8 / 13.6 |
| volta | engine, DP, one session, 4 drafts, code prompt | 25.52 -> 25.30 ms per pass |
| volta | correctness | same token as the single-block reference in all 768 checks: 8 data sets including coarse values with many exact ties, all-equal rows, two tied maxima far apart; S = 1/3/8; draft positions 0 and 4; 16-160 blocks per session |

## Tradeoffs and pitfalls

- A tie rule only helps if every merge applies it. One reduction stage that keeps "the other lane" on equality
  reintroduces layout dependence. switchyard added a regression test with ties placed across CUDA reduction lanes.
- Library argmax is not safe by default: Candle's CUDA argmax kept a higher id from a lower thread lane.
- Rejected in Volta: fusing the bias add into `markov_head`'s output so the argmax reads one array (4.3-9.3 us cold
  instead of 5.1-13.8). The matmul accumulates K chunks with atomics, so starting from the logit computes
  `((logit + p1) + p2) ...` instead of `logit + (p1 + p2 ...)`; the different rounding can flip a near-tie. The report
  judged that a behaviour change worth considering only at 4-8 sessions, and only with a fixed-order (deterministic)
  matmul that adds the logit last.
- The ticket counter must be reset by the last block, and the pair writes need a `__threadfence()` before the ticket,
  or the last block can read stale pairs.
- Determinism of the argmax does not make the logits themselves deterministic. Atomic-accumulated GEMMs or
  batch-size-dependent kernels can still change which token is the maximum; see [exact-spec-batch-invariant-verify](<../speculative/exact-spec-batch-invariant-verify.md>).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Gumbel-max temperature sampling with counter-based hash(seed, index) noise](<./gumbel-max-counter-hash-sampling.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)
- [Teacher-forced accuracy against a reference implementation](<../methodology/teacher-forced-reference-accuracy.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)

<!-- END GENERATED REFERENCES -->
