---
id: deepgemm-masked-grouped-gemm-topk-slots
name: Masked grouped-GEMM scheduler with per-(token, top-k) output slots
category: moe
secondary_categories:
  - gemm-gemv
  - numerics
summary: DeepGEMM's persistent masked grouped GEMM has every CTA walk the experts linearly by block
  index (iteration x SMs + blockIdx), reading each expert's row count masked_m from global memory so
  empty experts cost nothing and no prep or prefix-sum kernel runs; its Mega MoE kernel applies the
  router weight before GEMM2 and writes each GEMM2 row to its own (token, top-k) slot without
  atomics, followed by a deterministic FP32 top-k sum.
hardware:
  - H800 / H200 (sm_90a) for the masked scheduler
  - B200 (sm_100a) for Mega MoE
hardware_features:
  - persistent static round-robin grid
  - TMA multicast of A across 2-CTA clusters
  - warp specialization with setmaxnreg
  - symmetric-memory stores
  - cooperative grid sync
model_features:
  - MoE with variable and often zero tokens per expert
  - top-k routing weights
models:
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - deepep-low-latency-dispatch-combine
  - bulk-reduce-topk-combine
  - fused-moe-combine-finalize
  - last-arriver-fused-moe-finalize
  - deterministic-fixed-order-reductions
  - gemm1-gemm2-readiness-signaling
  - persistent-two-phase-single-launch-moe
  - in-gemm-routing-no-prep-kernel
  - device-side-counting-sort-route-grouping
  - tma-multicast-moe-operands
  - stream-k-and-tile-stealing
  - heaviest-first-atomic-moe-work-queue
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: Unmeasured for us; mapped onto the H200 single-GPU MoE kernel (1-32 tokens, 32 local
      experts) as an atomic-free fused combine idea
lineage:
  origin: DeepSeek's DeepGEMM (MIT; scheduler/gemm.cuh masked m_grouped GEMM;
    impls/sm100_fp8_fp4_mega_moe.cuh), studied at the tested revision. DeepEP v1.2.1's low-latency
    dispatch produces the masked_m counts it consumes.
  credit:
    - DeepSeek (deepseek-ai/DeepGEMM, deepseek-ai/DeepEP)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepEP
    - https://github.com/deepseek-ai/DeepGEMM.git
---

## What it does

Two problems sit at the ends of a grouped expert GEMM. At the start, the kernel must map its blocks to (expert,
m-block) pairs when each expert has a different and often zero row count; the usual answer is a prep kernel that
builds prefix sums. At the end, top-k outputs per token must be summed; the usual answers are split-K atomics plus a
finalize, or a grid barrier.

DeepGEMM handles the first with a persistent scheduler that walks experts linearly per CTA, reading the per-expert
count array `masked_m` directly, so no prep launch and no prefix sum exist. Its Mega MoE kernel handles the second by
folding the router weight into the GEMM1 epilogue and giving every (token, top-k) pair its own output slot, so GEMM2
rows are plain stores and the final sum is a deterministic FP32 add in a fixed order.

## How it works

**Masked grouped scheduler** (`deep_gemm/include/deep_gemm/scheduler/gemm.cuh`, `struct sched::Scheduler`, lines
30-310, the tested revision):

- Persistent loop (`get_next_block`, lines 185-272): each CTA computes
  `next_block_idx = (++current_iter) * kNumSMs + blockIdx.x`, a static round-robin stride over one virtual block
  space with no atomics.
- Masked group walk (lines 188-204): `grouped_layout` is the `masked_m` int array, one entry per expert, read from
  global memory with no preprocessing. Each CTA keeps a private cursor (`current_group_idx`, `current_m_cumsum`).
  For group g, `num_m_blocks = ceil_div(masked_m[g], BLOCK_M)`; if
  `next_block_idx < (current_m_cumsum + num_m_blocks) * num_n_blocks` the block is in g, otherwise the cursor adds
  g's m-blocks and advances. Because `next_block_idx` only grows, each CTA walks the groups once over the kernel's
  lifetime: O(G) per CTA, one `masked_m` load per group, prefix sums accumulated lazily.
- An empty expert contributes zero blocks and is skipped by the same loop. A partial last m-block is still
  scheduled; the math warpgroup skips rows past the valid count per 64-row WGMMA slab (`is_computation_valid`,
  lines 301-302).
- Addressing: A and D are dense `[G, M_max, .]`, B is `[G, N, K]` (`get_global_idx`, lines 154-156).
- Swizzle: blocks are tiled in super-groups of 8 or 16, chosen at compile time to minimize
  `candidate*BLOCK_M + ceil(SMs/candidate)*BLOCK_N` for L2 reuse.
- TMA multicast on sm90 with cluster size 1 or 2; an odd block count splits off a trailing singleton so pairs stay
  aligned, and the host heuristic requires `ceil_div(n, block_n) % cluster == 0` so the peer CTA always gets the same
  group and m-block. BLOCK_M is 64 or 128, sized by `expected_m`, not the actual counts.
- Upstream has no per-group completion signal for the masked GEMM.

**Atomic-free top-k slots** (Mega MoE, `impls/sm100_fp8_fp4_mega_moe.cuh`, sm100 only):

- GEMM1 (L1) epilogue, lines 1085-1160: computes `silu(gate) * up * topk_weight` in FP32 (the weight was copied per
  token into `l1_topk_weights_buffer` at dispatch), optional clamp, amax, FP8 quantization for GEMM2's input. The
  routing weight is applied before GEMM2, so the combine is an unweighted sum.
- GEMM2 (L2) epilogue, lines 1273-1358: each row carries `TokenSrcMetadata{rank, token, topk}` written at dispatch
  and is stored as BF16 into `combine_token_buffer[topk_slot][token]` on the source rank through the symmetric
  mapping. One slot per (token, top-k), no atomics.
- Combine, lines 1365-1520: grid sync; SM0 stores the launch's unique grid index into each peer's
  `combine_ready_grid_idx` (unique per launch, so no reset); per token chunk one warp waits for the owning ranks'
  ready flags, TMA-loads each top-k BF16 row (2-stage double buffer), accumulates in FP32 registers, casts to BF16
  and TMA-stores y.

The study's mapping for the Muse H200 kernel: apply the routing weight in the GEMM1/SwiGLU epilogue, write GEMM2 rows
to `out_slots[token][topk]`, then grid-sync (or keep per-token counters) and reduce top-k in FP32. This replaces
split-K atomics plus finalize, but only if GEMM2 is not split-K (or split-K is reduced into the slot first). With 32
local experts, a warp inclusive prefix sum of `ceil(cnt/BLOCK_M)` plus `ballot` maps a flat block index to (expert,
m-block, valid_m) in O(1), which beats the sm90 per-CTA linear walk.

**Where `masked_m` comes from** (DeepEP v1.2.1 low-latency path, same study): dispatch writes a packed
`[expert, rank*max_tokens, hidden]` receive buffer whose per-expert count (`packed_recv_count`) is exactly
DeepGEMM's `masked_m`; row order inside an expert is nondeterministic (atomicAdd race across source ranks). With
`return_recv_hook`, send and receive are two launches, so GEMMs can run between them; DeepEP's combine applies the
top-k weights in FP32. DeepEP's `antgroup-opt` branch (`76f0271`) waits on a per-(expert, m-block) `comp_signal`
so combine starts before the whole GEMM finishes, which is the per-block alternative to the grid sync above; the
GEMM that writes those signals is not in upstream DeepGEMM (the study infers a fork). See
[deepep-low-latency-dispatch-combine](<./deepep-low-latency-dispatch-combine.md>).

## Why it fits the hardware and the model

MoE row counts are data-dependent, and at decode most experts get zero or one m-block. A walk that costs one load
per expert and nothing per empty expert, with no launch before it, suits that. The static stride keeps the
scheduler atomic-free and deterministic. The top-k slot layout trades k x hidden x tokens of BF16 scratch for
reproducibility: the final sum always adds the same values in the same order.

## Results

Nothing measured in our projects. Published numbers recorded in the Muse MoE stall research:

| Kernel | Hardware | Result |
|---|---|---|
| DeepGEMM masked grouped GEMM (FP8) | H800 | 4 groups x 256 rows: 2,047-2,064 GB/s (~62% of 3.35 TB/s) |
| DeepGEMM Mega MoE (FP8 x FP4) | Blackwell, DSV4-Flash EP8 | batch 1: 56.5 us at 1,311 GB/s; batch 512: 146.5 us at 3,192 GB/s, 1.73x over the legacy path |

## Tradeoffs and pitfalls

- **Mega MoE is sm100 only** (tcgen05/UMMA, TMEM, 2-CTA clusters; device-asserts on other archs). The slot and
  weighting mechanisms are portable, the MMA and epilogue code is not.
- **Linear walk is O(G) per CTA.** Fine for 32-256 experts; with many groups a warp scan is cheaper.
- **BLOCK_M sized from expected_m, not actual counts,** so skewed experts can be poorly tiled.
- **Top-k slots need GEMM2 without split-K,** or split-K must reduce into the slot first, and they cost scratch
  memory proportional to tokens x k.
- **License.** DeepGEMM is MIT. DeepEP v1.2.1, which feeds `masked_m`, has `ibgda_device.cuh` and the NVSHMEM patch
  under the non-permissive NVSHMEM SLA.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepEP](<https://github.com/deepseek-ai/DeepEP>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM.git>)

## Related techniques

- [DeepEP low-latency dispatch/combine mechanics (completion tags, hook-based two-phase receive)](<./deepep-low-latency-dispatch-combine.md>)
- [TMA bulk-reduce top-k combine](<./bulk-reduce-topk-combine.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [TMA multicast of MoE weights or activations across a CTA cluster](<./tma-multicast-moe-operands.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)

<!-- END GENERATED REFERENCES -->
