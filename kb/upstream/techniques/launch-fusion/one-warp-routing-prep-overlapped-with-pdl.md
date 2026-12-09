---
id: one-warp-routing-prep-overlapped-with-pdl
name: One-warp/one-block routing prep overlapped with the PDL wait
category: launch-fusion
secondary_categories:
  - moe
summary: At small token counts, build the MoE expert counts, slot offsets and token permutation in
  one warp or one block (shuffle ranks, ballots, packed counts) and run it during the PDL wait or
  under an input TMA, so several serial routing and zeroing nodes collapse into one launch whose
  cost hides behind the predecessor.
hardware:
  - H200 (sm_90a)
  - GB300 (sm_103, published numbers)
  - V100-SXM2-32GB (sm_70, without PDL)
hardware_features:
  - __shfl_sync
  - __ballot_sync
  - __match_any_sync
  - cub WarpScan / BlockRadixRank
  - 64-bit atomicAdd packing slot base + arrival tally
  - PDL griddepcontrol
model_features:
  - MoE top-8 of 256 routed experts
  - 32 local experts per GPU slice
  - top-6 picks over 384 local experts (DeepSeek-V4.1 head-parallel)
models:
  - Muse Spark challenge model
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - in-gemm-routing-no-prep-kernel
  - trtllm-fused-routing-glue-kernels
  - warp-top-k-expert-router
  - device-side-counting-sort-route-grouping
  - route-table-bank-conflict-padding
  - fused-router-topk-publish
  - pdl-trigger-wait-placement
  - pdl-edge-selection-co-residency
  - early-expert-weight-tma-before-routing
  - instruction-cache-hot-code-budget
projects:
  - project: muse-kernel
    status: default
    date: unknown (in the ledger by 2026-10-28)
    result: "v17: bs1 40.2 -> 36.3 us (+10.9%), +3.8% geomean, judge 2.038x, by removing the ~5.4 us
      serial prep kernel; dab2: bs1 ~34.6 -> 30.4 us (+13.6%), H200 MoE board"
  - project: volta
    status: default
    date: 2026-10-23
    result: "lab: 4 routing nodes 12.5 -> 6.2 us at t=1 (4.5 us saved at t=8); engine head-parallel 1
      session 11.06 -> 10.66 ms per token (off/on, same build), 8x V100"
lineage:
  origin: "SGLang align_single_token.cuh (one-warp shuffle rank, PDL-chained) and PR #32395; NVIDIA
    TensorRT-LLM routingIndicesSmallTokenKernel and RoutingLlama4 warp kernel; FlashInfer MonoMoE
    prepare_moe_topk; DeepSeek DeepGEMM mega_moe scheduler. Volta's vroute_hp is original to the
    Volta Scout lab."
  credit:
    - SGLang (sgl-project)
    - NVIDIA TensorRT-LLM
    - FlashInfer (flashinfer-ai)
    - DeepSeek DeepGEMM
    - project contributors (Volta Scout and Muse sessions)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/sgl-project/sglang
---

## What it does

Before an MoE layer can run its expert GEMMs, something has to turn the router's top-k picks into the tables the
GEMM reads: how many tokens each expert got, where each expert's rows start, which (token, k) pair goes in which slot.
General-purpose engines do this with an align kernel plus a count-and-sort kernel (or more), each a separate launch
with its own grid drain. At decode sizes (1 to ~32 tokens, 8 picks each) the actual work is tiny, so the cost is
almost all launches and serial dependent loads.

The technique specializes the prep by size. With at most a few dozen (token, k) pairs, one warp or one block can build
every table in a handful of shuffle and ballot steps, often folding in neighbouring glue work (zeroing accumulators,
packing the token's exchange row). That one launch is then hidden: it runs during the PDL wait of its own kernel, or
the prep is replicated inside each GEMM CTA while other warps load the input.

## How it works

The donors all build the same tables in different ways:

- **SGLang `align_single_token_kernel`** (`python/sglang/kernels/jit/csrc/moe/align_single_token.cuh`, M = 1). At one
  token the top-k ids are distinct, so each lane's rank among the 8 picks is a `__shfl_sync` loop over the K lanes. The
  lane writes `expert_ids[rank]` and the padding. It calls `PDLWaitPrimary` first and `PDLTriggerSecondary` last. SGLang
  PR #32395 adds a one-CTA Triton version for numel <= 64 with a pairwise rank on an [NP, NP] axis.
- **TRT-LLM `routingIndicesSmallTokenKernel`** (`RoutingCustomKernels.cuh:1154-1480` @d7ec5162, <= 8 tokens, one block):
  one warp per token does the top-K and fills a byte map expert -> (token, k); one thread per expert scans the counts
  packed into a single 32-bit value; then the CTA maps and the permutation. Four barriers in all, and the setup runs
  during the PDL wait. DeepSeek-style routing there is 2 launches (top-K, then a single-cluster kernel). TRT-LLM's
  CUTLASS MoE path builds the permutation with a single-block `cub::BlockRadixRank` (`moe_kernels.cu:339`), but its
  W4A16-FP4 path falls back to 3 kernels. The finalize step is either a separate `finalizeMoeRoutingKernel` or a
  `red.global` scatter-add in the GEMM2 epilogue (`sm90_visitor_scatter.hpp`), which needs an output memset first;
  the fused version is off for W4A16-FP4.
- **TRT-LLM `RoutingLlama4.cu` `routingIndicesWarpKernel`** (< 4 tokens, one 32-thread warp): 4-bit packed counts in
  shared memory and `cub::WarpScan`. It **triggers PDL before writing the permutation**, so the GEMM's prologue starts
  while the warp is still storing.
- **FlashInfer MonoMoE `prepare_moe_topk`** (`csrc/fused_moe/monomoe/src/moe_routing.cuh` @8ec9464): zero launches.
  Every CTA replicates the prep: a `__match_any_sync` tally, a dual warp scan into `expert_slot_start[]`, a rank per
  pair, while warps 1-11 quantize the input at the same time.
- **DeepGEMM mega MoE** (`impls/sm100_fp8_fp4_mega_moe.cuh` L368-419, `scheduler/mega_moe.cuh` L286-342 @5081f85):
  zero launches. One 64-bit `atomicAdd((1ull<<32) | local_count)` per (CTA, expert): the low half returns the slot
  base, the high half is an arrival tally, and a consumer spins until the high half equals gridDim. Expert -> m-block
  mapping is a warp inclusive scan of `ceil(cnt/BM)` (one lane per local expert) plus a ballot.

For a 32-local-expert table built from 8 pairs, the Muse survey's floor estimate is one dependent global load (~1 us
cold) plus a few shuffles.

**Volta `vroute_hp`** (`engine/src/kernels/volta.cuh`, commit [revision omitted]). V100 has no PDL, so Volta used only the
folding half of the idea. Its head-parallel (HP) MoE path at t <= 8 tokens had four serial nodes on the critical
path: `vpack_xf` (1 x 256 threads, pack the x row to FP16 plus 6 picks and weights, 3.3 us), `vsrc_f16` (1280 blocks
to zero one ypart row, 3.9 us), `vroute_all` (1 x 1024: counts over 384 local experts, scan, (tok, wt) pair lists,
~768 descriptor entries bucketed by count, 9.3 us) and `vzero_c` (zero gate/up rows below the total, 2.5 us), about
19 us plus 4 gaps. `vroute_hp<<<1 + t, 1024>>>` replaces them: block 0 runs `vroute_all`'s phases reading the picks
straight from the router outputs (`sel`/`wts`) and zeroes the gate/up rows p < total after its scan; blocks 1..t each
write token t's exchange row and ypart row. It requires the HP layout (ntok[g] = 0 for g > 0) and `vroute_all`'s
limits (nl <= 2048, <= 16 lists, tg * k <= 3072).

## Why it fits the hardware and the model

Top-8-of-256 routing with 32 experts per local slice means a decode step has at most 8 x T pairs, small enough that
one warp holds the whole problem in registers and a warp scan over one lane per local expert finishes the offsets.
Shuffles, ballots and `__match_any_sync` stay inside the SM, so the critical path is the one global load of the
router output. On sm_90+ PDL lets the prep's launch and prologue overlap the router or norm in front of it, and an
early trigger lets the expert GEMM's weight stream start before the permutation is even written.

It stops paying as T grows: at bs256 a per-CTA replicated prep costs real time (Muse's killed v8 measured 17.5 us,
5.6 us after spreading the zero-row writes), and the general multi-kernel sort is the better tool for prefill.

## Results

| Project | Change | Conditions | Result |
|---|---|---|---|
| SGLang (published) | one-warp align vs align + count_and_sort | code comment | ~1.5 us vs ~4.4 us |
| SGLang PR #32395 (published) | 2 launches -> 1 | H20, bs1 | ~4 us saved |
| TRT-LLM (published) | small-token kernel, E256/K8 | GB300 | 3.0 us at 1 token, 3.55 us at 6 tokens |
| triton_kernels `routing()` (published, vLLM PR #43135) | softmax + top-k + bitmatrix + metadata in 1 launch, was 3 | gpt-oss-20b H100 | ITL 4.32 -> 3.22 ms per token (whole model) |
| Muse MoE board, v11 | PDL between kernels + atomic work queue | H200, pod timing | bs1 42.0 -> 40.1 us, +4.5% every shape |
| Muse MoE board, v17 | routing inside the GEMM prologues for M <= 512, no moe_prep kernel | H200 | bs1 40.2 -> 36.3 us (+10.9%), +3.8% geomean, judge 2.038x |
| Muse MoE board, dab2 (Codex team) | M=1 bitset routing, packed-key rank for M = 2-256 | H200, per-load vs v17 | bs1 ~34.6 -> 30.4 us (+13.6%); bs256 +3% (unpaired, different node) |
| Volta, vroute_hp lab | 4 nodes -> 1 launch | V100, t = 1 / 2 / 4 / 8 | 12.5 -> 6.2 / 12.7 -> 6.5 / 12.7 -> 7.1 / 12.7 -> 8.2 us |
| Volta engine | VOLTA_ROUTE_HP on vs off | 8x V100, DeepSeek-V4.1-Flash, HP, 1 session | 11.06 -> 10.66 ms per token (base 11.12) |

The Muse target from the survey was <= 1.5 us of prep, down from the 5.4 us serial prep kernel of v11. v17 took the
in-kernel route (MonoMoE/DeepGEMM style) rather than a one-warp PDL kernel, and Dev 4 later priced the remaining
routing term at ~2.2 us before the first weight TMA, which dab2's bitset routing then mostly removed.

Volta's lab predicted ~12 us saved and measured 6.3 us: the lab's 4-node chain cost 12.5 us, not the engine's ~23 us,
because the engine's per-node gaps are larger. It passed its kill line (5 us at t = 1). The next step, running block
0's code in the router's last-arriving block (`vrouter_topk_d`'s ticket tail) to remove one more node, was budgeted at
1.5-2.5 us and cancelled when Volta paused.

## Tradeoffs and pitfalls

- **Specialize by size.** A per-CTA routing build that costs nothing at bs1 costs 5.6-17.5 us at bs256 (Muse v8,
  killed). Keep the large-T path separate and dispatch on token count.
- **Overlap is the point.** The donors that win all hide the prep behind something: the PDL wait (TRT-LLM), an
  input TMA or quantization on other warps (MonoMoE). Muse's killed v8 computed routing per CTA without that and saved
  nothing at bs1.
- **Atomics make list order nondeterministic.** Volta compared expert lists and hot buckets as multisets because the
  reference fills them with atomics; exact equality checks on order would fail spuriously. Counts, offsets and totals
  must still match exactly.
- **One block per token row lost.** Volta's first version, with a single block writing every token's exchange row,
  lost 1.3 us at t = 8; one block per token fixed it.
- **Folding hidden dependencies.** `vroute_hp` must also respect the engine's flag that skips ypart zeroing when the
  shared slice ran early.
- **Native CUDA top-8 is not automatically faster.** In the Muse decode layer, nine native CUDA top-8 builds by four
  lanes (single-warp, four-queue + merge, warp-local + 64-candidate merge, one-warp redux, and others) each lost
  0.5-8% against the existing Triton route kernels; the route node's whole span increment was only 1.5-3.3 us per
  shape (traps-proposed-1102.md item 12). Price the node before rewriting it.
- **Instruction cache.** Adding a compiled-in route stub to a hot kernel cost ~0.8% at d1 in the Muse decode layer;
  in-kernel routing code is not free even when it rarely runs (see [instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>)).
- **Router weight placement.** DeepGEMM and MonoMoE apply the router weight in the GEMM1 epilogue so the combine is an
  unweighted sum. Muse could not, because its weight multiplies after a per-expert RMSNorm that would cancel any scale
  applied earlier.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [Routing inside the MoE GEMM CTAs (no prep kernel)](<../moe/in-gemm-routing-no-prep-kernel.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<./trtllm-fused-routing-glue-kernels.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Device-side counting-sort route grouping](<../moe/device-side-counting-sort-route-grouping.md>)
- [Bank-conflict padding and warp-parallel scans in MoE route-table builds](<../moe/route-table-bank-conflict-padding.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [Early expert-weight streaming before routing finishes](<../moe/early-expert-weight-tma-before-routing.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)

<!-- END GENERATED REFERENCES -->
