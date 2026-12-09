---
id: deterministic-fixed-order-reductions
name: Deterministic fixed-order reductions instead of float atomics
category: numerics
secondary_categories:
  - gemm-gemv
  - moe
  - multi-gpu
  - methodology
summary: Replace float-atomic split-K, scatter-add and expert-combine sums with per-slice partials
  added in a fixed order (and break score ties by a stable key), so runs, devices, CUDA graphs and
  eager execution give bit-identical results and near-tied MoE routing stops flipping from run to
  run.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
  - i7-12700K
hardware_features:
  - float atomicAdd
  - split-K workspaces
  - last-CTA counters
model_features:
  - near-tie top-k MoE routing
  - shared expert
  - replicated residual state across GPUs
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - batch-invariant-gemm-numerics
  - in-gemm-last-cta-split-k-reduce
  - head-parallel-attention-mode
  - deterministic-multiblock-argmax-lowest-index
  - exact-spec-batch-invariant-verify
  - online-learned-expert-tiering
  - explicit-fma-chains-rounding-match
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: identical requests no longer diverge at near ties on Qwen3.8-27B GGUF; no throughput cost
      reported
  - project: volta
    status: default
    date: 2026-10-22
    result: "head-parallel mode: all 8 V100s hold the same residual and expert picks (hash-checked); one
      session 20.9 -> 18.1 ms per step (47.5 -> 55 tok/s), KL 0.131"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: device-driven MoE exchange bit-identical to the host-synchronous path, and CUDA graphs
      bit-identical to eager
  - project: dsx
    status: opt-in
    date: 2026-10-24
    result: traced run-to-run adaptive-cache drift (mean KL 0.000100, 15,384,316 changed F32 values) to
      equal-score evictions; AMD build's float atomics give KL 0.049 vs 0.047 on two runs
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: balanced-tree slot combine killed on a cancellation fixture (sequential 0 vs balanced
      5.96e-8); slot-ordered variant killed on one differing element; both before timing
lineage:
  origin: original to these projects; each found it from its own reproducibility failures (no outside
    source cited in commits, docs or transcripts). Fixed-order split-K reduction is a standard
    technique in GEMM libraries (for example cuBLAS's deterministic modes).
  credit:
    - the project team
    - Claude (pocket-engine; Volta Main and dsx sessions)
    - qfnx agent swarm
  confidence: high
  source_urls: []
---

## What it does

Float addition is not associative, so a sum's last bits depend on the order of its terms. `atomicAdd` on floats
commits in whatever order the CTAs arrive, which changes from run to run. In a dense model that shows up as tiny
logit noise. In a MoE model it changes behavior: router scores for the 6th and 7th expert are often within 1e-4
or 0.002 of each other, so a last-bit difference swaps which expert runs, and from that point the hidden state and
the generated text differ. The fix is to make every reduction deterministic: each split or source writes its own
partial result, and one pass adds the partials in a fixed index order. Where a choice depends on comparing equal
scores (cache eviction, argmax), break the tie by a stable key.

## How it works

**Fixed-order split-K (pocket-engine, qfnx, volta).** A split-K GEMV/GEMM has `Z` slices of the K dimension. Each
slice writes its f32 partial to `workspace[z * M * N + e]`, and a finish step computes
`y[e] = sum_{z=0..Z-1} workspace[z][e]` in a loop over `z`:

- pocket-engine: `qmma` writes partials to a 64 MB `SPLIT_WORKSPACE`; `qmma_finish` sums them in slice order and
  converts to bf16 or writes f32 (commit `[revision omitted]`).
- volta: matmuls take a `zst` stride; K chunk `z` adds into its own copy of Y at `Y + z * zst`, then `vsum_z` sums
  `z` in order. The default dense path still uses atomics; the fixed-order mode is used where bit identity matters.
- qfnx: `gemv_q8r_mma_splitk_det_t8` uses a last-CTA pattern instead of a second kernel. Each CTA writes
  `part[split][8][rows]`, fences, increments a per-tile counter; the CTA that sees `count == gridDim.y - 1` adds the
  splits in index order and resets the counter, so it is safe inside a CUDA graph. qfnx keeps the atomic
  `gemv_q8r_mma_splitk_t8` too and marks it "NOT bit-deterministic". `ops/dense.rs::gemv_q8` picks the
  deterministic 4-way split-K (`SK_SPLITS = 4`, `rows <= 4096`) for long-K matrices (`cols >= 4096`, e.g. out_proj /
  o_proj `[2560, 6144]`, T > 8 run as two halves) and, on the RTX 3090, for few-row matrices at T = 4..8
  (`rows <= 1536`, `cols % 256 == 0`); its doc comment gives 26.95 us for splitk4 vs 34.8-36.8 us for the mma / dp4a
  kernels at T = 4..8. The scratch is shared per `DenseKernels`, so two of these must not run concurrently on
  different streams of one GPU.

**Fixed expert-combine order (qfnx).** MoE outputs are merged per token as `s = fmaf(w, y, s)` from 0 over the
device's own experts in ascending expert id (CSR-style `ent`/`entw`/`ent_cnt` lists), then
`out = ((g0 + g1) + cpu) + shared` across GPU0, GPU1, the CPU tier and the shared expert. The host-synchronous path
uses the same order, so both paths, and graphs vs eager, are bit-identical.

**Replicated state across GPUs (volta head-parallel).** In `--head-parallel` mode every V100 runs every session
with 8 of the 64 attention heads and must then make the same routing decision from its own copy of the residual.
Attention partials are summed in GPU order (`vsum_parts_f`, or the f32 cube all-gather), the router and the Engram
projection add their chunk sums in a fixed order (`zst` + `vsum_z`), and argmax ties go to the lower id.
`VOLTA_HP_CHECK` prints an FNV hash of each GPU's residual stream and last-layer picks every step to prove they
match; `VOLTA_DRAFT_VERIFY` checks drafts the same way.

**Stable tie-breaking (dsx).** dsx's adaptive GPU expert cache evicted residents read from a hash map and sorted by
score alone. Two experts with the same calibration count (4,375) could be evicted in either order; with rank-3 CPU
deferral that turned into a different forward pass. `cache_order.rs` sorts by `(score, layer, expert)` when
`DSX_ADAPT_STABLE=1`, with a unit test that permutes equal-score inputs and checks the victim never changes.

## Why it fits the hardware and the model

Atomics are attractive because they need no workspace and no second pass, and on most GPUs they are fast enough for
decode-sized outputs. The cost of determinism is one f32 buffer of `Z x output` and either a tiny finish kernel or
a last-CTA epilogue, which is small next to reading the weights. MoE routing is what makes it necessary: top-k
selection is a discontinuous function of the scores, so a dense model's harmless noise becomes a different expert
set. Replicated multi-GPU designs (volta HP) have no other way to keep GPUs in agreement short of broadcasting the
picks.

## Results

| Project | What it fixed | Measured | Conditions |
|---|---|---|---|
| pocket-engine | split-K atomics made identical requests diverge at near ties | determinism restored; no throughput cost reported | Qwen3.8-27B Q4_K_M GGUF on RTX 5090 (54 tok/s single stream in the same commit) |
| volta | GPUs in head-parallel mode must pick the same experts | same bits on every GPU every step; one session 20.9 -> 18.1 ms per step (47.5 -> 55 tok/s, 191 with drafts on code); KL 0.131 | 8x V100-SXM2, DeepSeek V4.1 |
| qfnx | host vs device MoE exchange; graphs vs eager | bit-identical | Qwen3.8-Flash-Next 177B, two-GPU + CPU hybrid engine |
| dsx | adaptive-cache run-to-run drift | repeat run differed by mean KL 0.000100, worst-position KL 0.00707, 15,384,316 changed F32 values; adaptive KL took discrete values 0.1509 / 0.1516 / 0.1578 by cache trajectory | 2x RTX 3090 + CPU, adaptation 8 |
| dsx-amd | float atomics in k-split GEMVs and scatter-adds (not fixed) | KL 0.049 and 0.047 on two runs of the same build (earlier placement 0.051) | MI325X |

## Tradeoffs and pitfalls

- Deterministic is not the same as batch-invariant. qfnx's deterministic split-K is bit-identical run to run but
  not to the T=1 kernel, because the K order differs; that is why it stays out of `--exact-spec`. See
  [batch-invariant-gemm-numerics](batch-invariant-gemm-numerics.md).
- Fixed-order reductions block some fusions. The volta scout found that fusing a logit bias into a matmul that
  accumulates K chunks atomically computes `((logit + p1) + p2)...` instead of `logit + (p1 + p2 ...)`, which can
  pick a different token on a near tie; the deterministic mode can add the bias last in `vsum_z`.
- Put a cancellation case first in any gate for a reassociated sum. Muse serving's codex-b tested a parallel
  (balanced-tree) combine of the eight MoE expert slots against the sequential FP32 sum; the first fixture was a
  cancellation case where the sequential order gives exactly 0 and the balanced order gives 5.96e-8, so the variant
  was killed before any random test or timing (job 134443, 2026-11-16). A follow-up that kept the additions in slot
  order 0-7 and only parallelized normalization was also killed, at one differing element in the first mixed-route
  8-row case (job 140547).
- pocket-engine's LoRA shrink still uses split-K atomics on purpose; know which kernels are allowed to be
  nondeterministic.
- When spec decode and plain greedy differ, check for near ties before calling it a bug. dsx-amd's DSpark output
  equals plain greedy only up to the first near tie because of atomics.
- Report eval variance across runs when atomics remain; dsx runs exactness checks at `DSX_ADAPT=0` with equal GPU0
  expert counts because adaptive-cache KL varies by trajectory.
- dsx's stable ordering is opt-in and its repeated-run validation was still underway at commit time.
- Ties elsewhere matter too: switchyard's sampler reduces to the lowest vocabulary id on equal logits to match
  PyTorch, because Candle's CUDA argmax could keep a higher id from a lower lane. See
  [deterministic-multiblock-argmax-lowest-index](../sampling/deterministic-multiblock-argmax-lowest-index.md).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<./batch-invariant-gemm-numerics.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<../multi-gpu/head-parallel-attention-mode.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [FMA contraction differences and explicit fma chains](<./explicit-fma-chains-rounding-match.md>)

<!-- END GENERATED REFERENCES -->
