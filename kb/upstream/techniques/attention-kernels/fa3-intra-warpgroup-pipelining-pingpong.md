---
id: fa3-intra-warpgroup-pipelining-pingpong
name: FA3 intra-warpgroup pipelining and warpgroup ping-pong
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: "FlashAttention-3's two Hopper scheduling tricks: inside a warpgroup, run the softmax of
  tile i while PV of tile i-1 and QK^T of tile i+1 are on the tensor cores; across two consumer
  warpgroups, alternate so one's softmax overlaps the other's GEMMs. pocket-engine's port of the
  first (plus separate K/V mbarrier pipelines and a persistent longest-first schedule) doubled H100
  prompt attention from 330 to 661 TFLOPS; ping-pong gave nothing in pocket-engine and was killed on
  paper and probe for Muse verify attention."
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
hardware_features:
  - async wgmma (wgmma.wait_group)
  - 128-byte swizzled smem descriptors
  - mbarrier full/empty pipelines
  - TMA
  - named barriers
  - setmaxnreg producer/consumer register split
  - persistent kernels
model_features:
  - head dim 256
  - GQA groups of 4 and 6
  - causal prompt attention over long cached prefixes
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B (Open Kernel Challenge verify attention)
bottleneck: compute
related:
  - warp-specialized-attention-producer
  - separate-k-v-stage-barriers
  - setmaxnreg-producer-consumer-register-split
  - ptxas-wgmma-serialization-avoidance
  - flashmla-seesaw-schedule
  - two-warpgroups-per-kv-head-alternate-stages
  - fa4-tcgen05-attention-tmem
  - device-dependent-attention-tile-shapes
  - lazy-online-softmax-rescaling
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "H100, 4,096 new tokens after 28,672 cached: 330 -> 661 TFLOPS (g4), 335 -> 664 (g6); H100
      9B 64k TTFT 2.29 s vs vLLM 2.28 s."
  - project: pocket-engine
    status: superseded
    date: 2026-10-13
    result: "H100 (wgmma, next QK^T issued with this PV): 158 -> 218 TFLOPS (g4), 168 -> 216 (g6) vs
      mma.sync; 64k TTFT 9B 3.9 -> 3.2 s, 27B 11.3 -> 9.6 s"
  - project: pocket-engine
    status: rejected
    date: 2026-10-13
    result: no gain ('tried, no gain yet'), not kept
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Priced from probes on v16/v32 verify full: intra-warpgroup pipelining <= ~0.4 us at v16
      (not built); ping-pong ~-0.15 us of loop for +0.9 us overhead (killed). alygg77's one-CTA
      FA3-style pipeline on his base: 116.4 vs 100.5 us (lost)."
lineage:
  origin: "FlashAttention-3 (Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani,
    Tri Dao, 2024): warp specialization, ping-pong scheduling between warpgroups, and
    intra-warpgroup GEMM-softmax overlap; persistent longest-processing-time-first scheduling from
    the same codebase; warpgroup_fence_operand register pinning from CUTLASS."
  credit:
    - Jay Shah
    - Ganesh Bikshandi
    - Ying Zhang
    - Vijay Thakkar
    - Pradeep Ramani
    - Tri Dao (FlashAttention-3)
    - NVIDIA CUTLASS
    - project contributors (pocket-engine port)
    - Muse kernel team Dev 1 (pricing)
    - alygg77
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/NVIDIA/cutlass
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://tridao.me/blog/2024/flash3/
---

## What it does

In flash attention each key tile goes through QK^T (tensor cores), softmax (exp on the MUFU and FMA units, row
max and sum), then PV (tensor cores). Run in order, the tensor cores sit idle during the softmax, and on Hopper
the softmax can be as long as the matmuls. FlashAttention-3 has two ways to overlap them:

- **Intra-warpgroup pipelining.** One warpgroup keeps two tiles in flight: while the tensor cores run PV for tile
  i and QK^T for tile i+1, the warps compute the softmax of the scores they already have. wgmma is asynchronous,
  so issuing an MMA and then doing other work until `wgmma.wait_group` is legal.
- **Ping-pong.** Two consumer warpgroups take turns via named barriers: warpgroup A's softmax runs while warpgroup
  B's GEMMs run, then they swap.

pocket-engine used the first in its Hopper prompt attention kernel and got a 2x speedup; the second gave nothing
there. The Muse team priced both for its verify attention and built neither.

## How it works

pocket-engine's Hopper kernel took two steps.

**[revision omitted], wgmma flash attention.** The motivation was the Hopper microbenchmark result the session cited:
`mma.sync` reaches about 63% of Hopper's tensor peak, wgmma above 95%. A block takes 64 query tokens of two heads of one KV group, one warpgroup per
head. QK^T runs as `wgmma m64n64k16` with both operands from shared-memory descriptors (128-byte swizzle; a 64 x
256 BF16 tile is four 64-column swizzle atoms). PV runs as `m64n256k16` with P in registers: the score
accumulator layout already is the A-fragment layout, so no shuffle is needed. V is read transposed by the
descriptor. The next tile's QK^T is issued with this tile's PV, and P alternates between two register sets so
ptxas need not serialize. Accumulator registers are pinned around wgmma stages (`wg_pin`, the same idea as
CUTLASS's `warpgroup_fence_operand`) so ptxas cannot move reads into a running wgmma, which otherwise triggers the
C7513/C7514 serialization warnings.

**[revision omitted], FA3 pipelining.** Three changes:

1. Softmax runs while PV is on the tensor cores. Probabilities stay in FP32 until PV of the previous tile has read
   the P registers; the rescale of O runs while QK^T is in flight; a shared-memory store placed between them keeps
   ptxas from hoisting the PV wait above the softmax.
2. Keys and values pass through separate mbarrier pipelines (full/empty pairs), so a key stage frees as soon as
   QK^T has read it and the next keys load during PV. Each producer warp loads one page. The pipelines run on
   across work items.
3. Persistent grid: block b takes work items b, b + grid, ... Items are ordered KV head slowest, then head pair,
   then query tile with the last (longest, causal) tiles first. All blocks then stream the same head's K/V at
   about the same time, so a long context's cache (too big for L2 if blocks drift apart) is read from HBM about
   once per head.

The producer warpgroup keeps few registers and the consumers take the rest (FA3's 24/240 split via
`setmaxnreg`; pocket-engine's earlier warp-specialized version used 40/232).

**Ping-pong** (pocket-engine experiment, not committed): two consumer warpgroups scheduled with named barriers
so their softmax and GEMM phases alternate, on the attn_ws kernel with 64 x 64 tiles and two stages.

**Muse pricing.** Dev 1 instrumented the verify loop with `FA_PHASES` (per-phase cycle stamps over 5 stages).
v16 (2 warps per SMSP) ran ~10,000 cycles: softmax ~4,950, QK + V transpose 1,710, loads 1,040, PV ~950,
wait+sync 630, barrier 590. v32 (4 warps per SMSP) ran ~13,300 with softmax ~6,980. The tensor work that
intra-warpgroup pipelining could hide is only the PV wait (~190 cycles per stage) and the QK wait (~15, because
the V transpose already covers QK), so at most ~0.4 us at v16. For ping-pong, `FA_STAGGER` delayed warpgroup 1
by 150/300/600 ns before the loop; warpgroup 0's loop did not move (v16 5.50 -> 5.47/5.44/5.41 us, v32 6.66 ->
6.66/6.72/6.85 us), so the two warpgroups were not contending. A 3/2-stage split priced from the KH measurement
(per-warp stage 2,040 -> 3,240 cycles, +0.9 us for norms and exchange) came to 3 x 3,240 = 9,720 vs 10,000
cycles: ~-0.15 us of loop for +0.9 us overhead.

## Why it fits the hardware and the model

Overlap pays only when there is idle tensor-core time behind the softmax. Qwen3.5 prompt attention at head dim
256 has long matmuls per tile (256-wide PV), so the tensor cores really were idle during softmax, and hiding the
softmax doubled throughput. Muse verify attention has head dim 64 and q_len 8 (64 rows per warpgroup); its
softmax was half the loop and its MMAs were short, so there was little tensor work to hide the softmax behind.
The Muse loop was issue-bound across warps on the SM, not latency-bound on one warpgroup's dependency chain, so
reordering moved work without removing it. Ping-pong needs two warpgroups that contend for the tensor cores;
the stagger probe showed they did not.

## Results

| project | change | conditions | result |
|---|---|---|---|
| pocket-engine | mma.sync -> wgmma ([revision omitted]) | H100, bench-attn, g4 / g6 | 158 -> 218 / 168 -> 216 TFLOPS |
| pocket-engine | same | 64k-token prompt TTFT | 9B 3.9 -> 3.2 s, 27B 11.3 -> 9.6 s |
| pocket-engine | FA3 pipelining + split K/V pipelines + persistent LPT ([revision omitted]) | H100, 4,096 new tokens after 28,672 cached, g4 / g6 | 330 -> 661 / 335 -> 664 TFLOPS |
| pocket-engine | same | H100 9B 64k TTFT | 2.29 s vs vLLM 2.28 s |
| pocket-engine | ping-pong consumer warpgroups | H100 attn_ws | "tried, no gain"; FA3 itself reaches 676-752 TFLOPS on the comparison table |
| muse-kernel | intra-warpgroup pipelining | H200, v16 verify full | <= ~0.4 us priced, not built |
| muse-kernel | ping-pong | H200, v16/v32 verify full | ~-0.15 us loop, +0.9 us overhead; killed on paper and probe |
| alygg77 (external) | one-CTA FA3-style intra-warpgroup pipeline | H200, full verify on his base | 116.4 vs 100.5 us, lost |

FA3's own ablation (H100, FP16, non-causal, batch 4, seqlen 8448, 16 heads, head dim 128): full kernel 661
TFLOPS, without GEMM-softmax pipelining 582, without warp specialization 570. FA3 also reports that a 3-stage
intra-warpgroup pipeline was worse than 2-stage.

## Tradeoffs and pitfalls

- ptxas serializes wgmma if code touches accumulator registers of an in-flight wgmma; pin them
  (`warpgroup_fence_operand` or an equivalent asm barrier) and check for C7510/C7513/C7514 warnings.
- ptxas will hoist the PV `wgmma.wait_group` above the softmax unless something orders them; pocket-engine used a
  shared-memory store as the fence.
- The first persistent version deadlocked when a block got a second work item, because V's last stage was never
  released at the end of the first item. Release every stage at item boundaries when pipelines run across items.
- A stray deadlocked GPU process from an ablation survived `pkill` and time-sliced every later measurement
  (giving invalid 189 and 658 TFLOPS readings). Check the GPU is idle before trusting a bench; the kernel was
  parked on branch hopper-attention-pipeline until re-verified.
- Ping-pong costs registers (two consumer warpgroups each holding O) and barrier overhead; when the warpgroups
  do not contend, it only adds cost.
- Price the overlap first: measure per-phase cycles and how much tensor time is actually exposed. Muse saved
  itself two builds this way.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | Tri Dao](<https://tridao.me/blog/2024/flash3/>)

## Related techniques

- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [Separate K and V readiness barriers per stage](<./separate-k-v-stage-barriers.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [FlashMLA seesaw schedule: two warpgroups alternate KV blocks, each owning half of O](<./flashmla-seesaw-schedule.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)
- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)

<!-- END GENERATED REFERENCES -->
