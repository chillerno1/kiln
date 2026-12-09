---
id: cooperative-single-launch-draft-steps
name: Single cooperative launch for all draft steps with atomic cross-SM argmax
category: launch-fusion
secondary_categories:
  - speculative
  - sampling
  - gemm-gemv
summary: One cooperative kernel (one CTA per SM) runs all gamma steps of a DSpark Markov-head draft
  walk, keeping the int8 bigram weight table on chip and doing each step's vocabulary-wide argmax
  with a packed (value, index) atomic max in global memory, so no relaunch, reduce kernel or host
  round trip separates the steps.
hardware:
  - H100 SXM (sm_90a, 132 SMs)
hardware_features:
  - cooperative launch
  - red.relaxed.gpu.global.max.u64 / atomicMax on a packed key
  - relaxed polling
  - mma.sync m16n8k32 int8
  - wgmma m64nNk32 int8 (A in registers, B in smem)
  - TMA ring from L2
  - CUDA graphs
model_features:
  - DSpark vanilla Markov head (rank-256 bigram bias W2 @ W1[prev] added to each draft step's base
    logits)
  - large vocabulary (151,936 or 248,320)
models:
  - Qwen3-4B DSpark drafters
  - Qwen3.6-27B DSpark drafter
  - UIUC-SSAIL/Qwen3-8B-Markov-b16
bottleneck: latency/launch
related:
  - dflash-candidate-selector-markov-walk
  - dspark-builtin-block-draft-layers
  - cuda-graph-draft-loop
  - fused-sharded-draft-head-topk
  - warp-top-k-expert-router
  - int8-mma-small-batch-verify-gemm
  - pdl-chain-vs-megakernel
projects:
  - project: other:sglang
    status: experimental
    date: 2026-10-04
    result: walk 712 -> 62 us per round at K=16, bs=1 (Qwen3 vocab); whole spec round 6.237 -> 5.508 ms
      (+13.2%) for Qwen3-4B-DSpark-b16 on H100 SXM; not adopted by any the project team project
lineage:
  origin: "Xinwei Qiang (tie-pilot-qxw, @QiangXinwe38067): dspark-markov-walk repo and SGLang PR #42855"
  credit:
    - Xinwei Qiang (tie-pilot-qxw, @QiangXinwe38067)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/42855
    - https://github.com/tie-pilot-qxw/dspark-markov-walk
    - https://tie-pilot-qxw.github.io/
    - https://tie-pilot-qxw.github.io/blog/markov-walk-on-chip/
---

## What it does

A DSpark drafter proposes gamma tokens per speculative round. Its vanilla Markov head adds a rank-256 bigram bias to
each step's base logits, and each step depends on the previous step's argmax:

```
prev = anchor
for k in range(gamma):
    u       = W1[prev]                  # [256]
    logit_k = bf16(base_k + W2 @ u)     # [V]
    tok_k   = argmax(logit_k)           # or a sample of softmax(logit_k / T)
    prev    = tok_k
```

SGLang's stock `run_markov_block` launches a full-vocabulary W2 GEMV, an add and a sampler for every step, and each
step re-reads W2 (78 MB in BF16 at V = 151,936). Xinwei Qiang's kernels run the whole walk as one cooperative
launch per round, with one CTA on every SM and W2 held on chip for all steps. The serial argmax between steps,
normally a separate reduce kernel, becomes a single global atomic. The walk dropped from 712 us to 62 us per round
at K = 16, bs = 1 on an H100.

## How it works

**W2 on chip.** W2 is quantized to int8 with one FP32 scale per row. For bs = 1 (`markov_walk_i8.cu`) the 38.9 MB
table at V = 151,936 fits entirely in the registers and shared memory of 132 SMs: 24 tiles in shared memory plus 6
register tiles per warp, 256 threads per CTA, 1,152 vocabulary rows per CTA. For bs 2-4 (`i8b`) the same layout
serves 4 requests per MMA pass (8 MMA columns = 4 requests x hi/lo plane). For bs 5-64 and the big vocabulary
(`i8s`), 11 tiles stay resident per CTA and the rest stream from L2 every step through a TMA ring, using `wgmma`
with operands swapped (u = A in registers, W2 = B in shared memory) so the register file holds no W2.

**u as two int8 planes.** `u = W1[prev]` is stored as `s_hi*q_hi + s_lo*q_lo` with `s_lo = s_hi/256`, so both dot
products are exact int32 on int8 tensor cores (`mma.sync m16n8k32` at bs 1, `wgmma` for larger batches) and nothing
is dequantized in the inner loop. Error per element is at most about 3.1e-5 x max|u|.

**Cross-SM argmax.** Each CTA reduces its own rows, then packs the result into a 64-bit key: the order-preserving
FP32 bits of the score in the high half and the inverted row index in the low half, so a plain unsigned max picks
the largest score and breaks ties toward the smallest index. Every CTA does one atomic max on that key
(`red.relaxed.gpu.global.max.u64` in the PR description). In the served repo kernels the key and an arrival counter
share one 16-byte pair, updated with `atomicMax` and an add and read with relaxed polling. There is no `grid.sync`,
and per-round state alternates by round parity, so CUDA-graph replays need no memset.

**Sampling.** For T > 0, Philox noise is generated in the kernel keyed by (seed, row, step, round counter);
i8/i8b use per-row Gumbel-max, i8s an inverse CDF inside 8-row items plus Gumbel-max across items. Temperatures are
read per request on the device, so one captured graph serves greedy, sampled and mixed batches. Logits are rounded
to BF16 once, and the same bits go to `corrected_out`, from which the verifier rebuilds q, so rejection sampling
stays lossless up to the sampler's floating-point error.

**Dispatch.** `MarkovWalker` picks the kernel statically from bs (a Python int), so each captured graph bucket is
fixed at capture time; batches above 64 fall back to the stock walk.

## Why it fits the hardware and the model

The walk is a chain of gamma tiny dependent steps, each a full-vocabulary GEMV of a few dozen MB. Launching each
step separately pays launch latency plus a full W2 re-read from HBM per step. A cooperative grid with one CTA per SM
is guaranteed co-resident, so CTAs can spin on a global atomic without deadlock, and the aggregate on-chip storage of
132 H100 SMs is just large enough for the int8 table at the Qwen3 vocabulary. The trick depends on the Markov head
being small (rank 256) and data-independent apart from `prev`; a drafter whose bias depends on hidden state would
not fit on chip.

## Results

All on H100 SXM, temperature 0, p25 of per-request round cost, 2 interleaved reps (repo README):

| Drafter | Target | bs = 1 spec round, stock -> fused | Gain |
|---|---|---|---|
| shreybirmiwal/Qwen3-4B-DSpark-b16 (block 16) | Qwen3-4B | 6.237 -> 5.508 ms | +13.2% (bs 4-7 +13.4%, bs 16-31 +11.9%) |
| stepnivlk/Qwen3.6-27B-DSpark (block 15, V = 248,320) | Qwen3.6-27B, TP2 | 16.910 -> 16.046 ms | +5.4% |
| deepseek-ai/dspark_qwen3_4b_block7 | Qwen3-4B | 5.727 -> 5.433 ms | +5.4% |

Walk alone: 712 -> 62 us per round at K = 16, bs = 1 (Qwen3 vocabulary); 935 -> 217 us at K = 15, bs = 1 with the
248,320-token vocabulary. The bs = 1 kernel is 33.0 us per round at K = 7. Accept length tied in 10 of 12 A/B tags;
the other two moved -0.38% and +0.95%. The PR's own summary claims about 9x on the walk.

Measured dead ends from the author's notes: a cluster/DSMEM hierarchical argmax exchange was slower than one global
atomic pair (41.0 vs 37.6 us per round), because the argmax spans all 132 SMs and the L2 round trip stays; prefetch
issued from all 132 CTAs was 2-3% slower than from one CTA (PR description, as summarized in the footprint sweep); an FA3-style two-warpgroup dual-accumulator version made
each tile 30% faster but each warpgroup did twice the tiles (+28% total); a decentralized ping-pong i8s was -4% on
sampling but +20% at B = 16. No the project team project has built or run this kernel.

## Tradeoffs and pitfalls

- H100 (132 SMs) only as written: the tiling assumes the SM count, and the cooperative grid holds every SM for the
  walk's duration. Vanilla Markov heads only: rank 256, gamma <= 16, V <= 270,336, bs <= 64. About 240 MB of extra
  weight layouts at V = 151,936.
- Warm up before graph capture. The first launch of a cooperative kernel loads its module (CUDA lazy loading), and a
  module load while another cooperative grid spins on its exchange slots deadlocks. The same deadlock appeared when
  two cooperative kernels shared the GPU; the fix was to configure and query both before any launch and order them
  with PDL instead of two streams.
- Padded graph rows can carry garbage: a drafter produced all-NaN logits on pad rows, i8s emitted token 0xFFFFFFFF,
  and the next step's W1 gather read out of bounds (illegal memory access at bs >= 9 only). Rows with no finite logit
  now get token 0, as `torch.argmax` does.
- Graph staging writes only `[:bs]`, so a pad row left non-greedy by an earlier larger batch would sample for nobody;
  the hook clears stale sampling rows.
- One Philox key per kernel family: with a shared key, a request moving from bs = 1 to a 2-4 batch replayed its own
  earlier noise (correlation 1.000000).
- The int8 W2 and the different rounding point (stock rounds the bias to BF16 before the add) can flip near-ties.
- Bench under cold L2 with graph replay; a warm-L2 bench flatters a kernel that streams W2 from L2.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] \[NVIDIA\] dspark: Opt-in fused int8 Markov walk kernel for bs <= 64 on Hopper](<https://github.com/sgl-project/sglang/pull/42855>)
- [tie-pilot-qxw/dspark-markov-walk](<https://github.com/tie-pilot-qxw/dspark-markov-walk>)
- [Xinwei Qiang](<https://tie-pilot-qxw.github.io/>)
- [Keeping the Draft Walk on Chip: One Launch for DSpark’s Markov Head · Xinwei Qiang](<https://tie-pilot-qxw.github.io/blog/markov-walk-on-chip/>)

## Related techniques

- [DFlash2 candidate-selector Markov walk over top-16 candidates](<../speculative/dflash-candidate-selector-markov-walk.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)

<!-- END GENERATED REFERENCES -->
