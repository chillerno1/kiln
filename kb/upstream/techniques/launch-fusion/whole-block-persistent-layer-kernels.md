---
id: whole-block-persistent-layer-kernels
name: Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)
category: launch-fusion
secondary_categories:
  - moe
  - multi-gpu
  - low-level-gpu
summary: Run an entire decoder layer, or its attention block and its MoE FFN block, as one or two
  persistent launches that occupy every SM, with norms, router, top-k, grouped GEMMs, combine and
  the tensor-parallel all-reduce inside the kernel; TileRT does 2 launches per MoE layer on B200,
  Meta's sgl-muse-mega does 1 per layer on GB300 (step 12.9 -> 5.9 ms), AMD's vLLM FlyDSL path does
  1-3 per layer boundary; the Muse H200 team studied all three and did not build one.
hardware:
  - 8x B200 (sm_100a, TileRT)
  - 8x GB300 (sm_103, sgl-muse-mega)
  - MI355X (gfx950, vLLM FlyDSL)
  - H200 (sm_90a, our port target)
hardware_features:
  - persistent one-CTA-per-SM kernels (grid = SM count)
  - ~209 KB dynamic shared memory with a page prefetch ring
  - tcgen05 / TMEM (GB300)
  - PDL between layer kernels
  - Lamport all-reduce
  - multimem
  - TMA L2 prefetch
  - per-SM instruction cache
model_features:
  - MoE layers (router, top-k, grouped up/gate, SiLU, grouped down, combine)
  - MLA or GQA attention block
  - tensor-parallel all-reduce per sublayer
  - DFlash2 draft layers
models:
  - GLM-5 and DeepSeek-V3.2 (TileRT trace)
  - Muse Spark Open 816B-A42B NVFP4 and Muse-Spark-Open-DFlash2 (sgl-muse-mega; vLLM PR 63440)
bottleneck: latency/launch
related:
  - pdl-chain-vs-megakernel
  - in-house-persistent-megakernel-attempts
  - mirage-mpk-persistent-runtime
  - hazy-paged-smem-megakernel
  - cohere-moe-megakernel
  - kimi-k3-gb300-specialized-decode
  - vllm-dsv4-hopper-specialized-decode
  - instruction-cache-hot-code-budget
  - megakernel-launch-gap-headroom-bound
  - flag-in-data-small-allreduce-ll-lamport
  - predictive-expert-prefetch
  - dflash-block-diffusion-drafter
  - persistent-two-phase-single-launch-moe
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-03
    result: "studied, not built: our own persistent/grid-edge attempts at T<=8 lost to a PDL chain (trap
      2); TileRT published order only, no timings"
  - project: muse-serving
    status: planned
    date: 2026-11-12
    result: priced +5 to +8% for a Hopper per-layer megakernel (-2 to -3 ms per cycle at 1-4 users);
      explicitly 'not to be started'; estimated 2-4 ms per 1-user cycle on H200
lineage:
  origin: "TileRT (tile-ai), traced by tie-pilot-qxw; facebookresearch/sgl-muse-mega (Meta) with the
    LMSYS Nov 5 2026 blog; vLLM PR #63440 (AMD, FlyDSL)"
  credit:
    - tile-ai (TileRT)
    - tie-pilot-qxw (launch-order trace)
    - Meta (facebookresearch sgl-muse-mega)
    - LMSYS
    - AMD vLLM contributors
  confidence: high
  source_urls:
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://github.com/tie-pilot-qxw/tilert-launch-order
    - https://github.com/tile-ai/TileRT
    - https://github.com/vllm-project/vllm/pull/63440
    - https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast
---

## What it does

A stock batch-1 MoE decode step launches dozens of small kernels per layer (norm, projections, attention, all-reduce,
norm, router, top-k, expert GEMMs, combine, all-reduce), and each launch pays a boundary plus an HBM round trip for
its activations. The whole-block approach widens the fusion boundary from "norm + GEMM" to a whole sub-block or a
whole layer: one persistent kernel with a CTA on every SM runs every operator of the attention block, another runs
the whole expert FFN including the tensor-parallel all-reduce, and the step becomes a flat list of a few large
launches captured in a CUDA graph.

Three outside systems do this at different granularities:

| System | Hardware | Granularity | Launches |
|---|---|---|---|
| TileRT (tile-ai) | 8x B200 | one kernel per attention block, one per MoE FFN; dense layers 3 (attention, FFN up/gate, FFN down + all-reduce) | GLM-5: 162 per step per rank (78 layers); DeepSeek-V3.2: 128 (61 layers) |
| sgl-muse-mega (Meta) | 8x GB300, TP8 | one kernel per decoder layer, from attention through the next layer's qkv / KV write | about 1,450 -> 97 kernels per step |
| vLLM [#63440](<https://github.com/vllm-project/vllm/pull/63440>) (AMD, FlyDSL) | MI355X | a layer's tail through the next layer's head (attention output to next layer's q / o-gate / KV insert) as 1 or 3 persistent launches, for verify steps | not recorded |

## How it works

**TileRT** (from tie-pilot-qxw's host-side launch-order trace). Every launch uses `grid=148` (one CTA per B200 SM),
`block=384` (three warpgroups) and exactly 214,016 bytes (209 KB) of dynamic shared memory. Inside it, a page prefetch
pipeline is a sub-allocation of that fixed smem: attention and MoE run 4 pages of 36,864 bytes, `DownAllreduce` and
`Top1Allreduce` run 5 pages of 32,768 bytes. On the MLA ranks one `PureMlaExecutorImpl` launch covers input RMSNorm,
q and kv down-projections, q-LoRA RMSNorm, q up-projection, KV-latent RMSNorm and cache write, the absorbed
`W_UK`/`W_UV` MLA core, the output projection and the cross-rank all-reduce. Rank 0 owns the DSA sparse selector and
runs `SparseSelectMlaExecutorImpl`, which adds the index-key/query projections, RoPE, the DSA rotation, the
sparse-index logits and top-k. One `FusedMoe...ExecutorImpl` launch covers post-attention RMSNorm, the router GEMM,
top-k, grouped up/gate GEMM, SiLU, grouped down GEMM, weighted combine and all-reduce. The binary also contains
standalone `UnprojOAllreduce` and `RMSNormQuant` kernels that this configuration never launches, so counting fatbin
symbols overstates the launch count. The trace was recorded on H100s: TileRT's device code is Blackwell-only, but its
host schedule is arch-independent, so the launch order could be captured without executing a kernel.

**sgl-muse-mega** (as our serving research recorded it). One launch per decoder layer: 144 CTAs, 12 warps, clusters
of 4, from attention through o_proj, Lamport all-reduce + norm, pooler, router / top-k, MoE, combine, unpooler and
the next layer's qkv and KV write; PDL starts the next layer about 4 us early. Measured facts it is built around:

- Code per layer kernel is 200-320 KB against about 128 KB of per-SM instruction cache. Stitched code ran 19.5 us vs
  12.4 us solo, so each launch warms its code into L2.
- A GPU-wide fence costs 0.4 us idle and 3.6-4.0 us with TMA loads in flight; a one-way GPU-to-GPU flag about 1.9 us.
- A dedicated warp loads the next op's weights into a 5 x 32 KB smem ring (otherwise L2 evict-first).
- Speculative expert prefetch: this GPU's slices of the experts most used in the previous step, up to 48 MiB of L2
  (14 experts x 3.375 MiB), scheduled first (about 0.2 ms).
- Drafter: each of the 5 DFlash2 draft layers is one launch (175 kernels -> 8); draft and verify share one graph; the
  lm_head pre-scores in E4M3 and rescores the top 32 exactly in BF16.

**vLLM [#63440](<https://github.com/vllm-project/vllm/pull/63440>)** splits verify attention across 256 CTAs by (request, KV head, key range) inside the persistent
launch; our record has no further detail.

## Why it fits the hardware and the model

The approach pays when launch boundaries, not bytes, dominate: batch 1, many layers, many small operators per layer.
MoE layers have the most glue (router, top-k, dispatch, combine), and tensor parallelism adds an all-reduce per
sublayer that can be done in-kernel with Lamport flags. It needs hardware with enough shared memory for a resident
weight ring and, on Blackwell, tcgen05/TMEM GEMMs that don't need register-file accumulators, which leaves registers
for the rest of the layer. On Hopper the GEMMs would have to be wgmma W4A16 with FP4 -> BF16 dequant, and H200's L2
(about 50 MB vs about 135 MB on GB300) limits the speculative expert prefetch.

The catch is that a persistent kernel replaces each kernel boundary with an in-kernel barrier or flag, and those are
not free either. If an in-kernel edge costs as much as a PDL boundary, the megakernel only adds code size.

## Results

| System | Conditions | Result |
|---|---|---|
| sgl-muse-mega | 8x GB300, batch 1, greedy DFlash2 with token tree | step 12.9 -> 5.9 ms (draft 1.16 -> 0.44, verify 10.9 -> 5.3); 517 -> 1,109 tok/s |
| vLLM [#63440](<https://github.com/vllm-project/vllm/pull/63440>) | MI355X, MXFP4 W4A4 | serving +21-57% |
| TileRT | 8x B200 | launch order only, no timings published |

Our own measurements on H200 (Muse decode_layer, batch 1, T <= 8) argue against the persistent form there. A
global-memory edge inside a kernel cost 0.73-1.35 us (counter barrier 0.92, last arriver 1.35, one-CTA flag 0.73)
against 0.56 us for an empty PDL boundary, a PDL chain landed within 1.4-2.7% of a persistent kernel, and a no-math
stage-0 skeleton of a persistent layer already took 43.5 us. Cluster-scope edges (0.21-0.25 us) were not covered by
that result. The Nov 3 sweep also logged arXiv 2611.00495 (Qiang et al.), which found PDL-chained kernels beating a
megakernel on H100 (-5.7%) because a successor needs its whole CTA footprint free.

The serving side priced a Hopper per-layer megakernel at +5 to +8% of end-to-end throughput (-2 to -3 ms per cycle
at 1-4 users, about -1 ms at 16+), from a 1-user cycle of 11.64 ms against 5.16 ms of floors and about 1,520-1,650
launches per cycle, and estimated 2-4 ms per 1-user cycle on H200 with the largest effort of any lever. It was marked
"not to be started". Ported pieces were narrower: the sliding-attention `mma.sync` loop, Lamport exchanges, PDL, TMA
L2 prefetch, multimem and the phase structure.

## Tradeoffs and pitfalls

- **Instruction cache.** A layer kernel's code (200-320 KB in sgl-muse-mega) exceeds the per-SM instruction cache, and
  stitched code ran 19.5 us vs 12.4 us solo. Warm code into L2 at launch, and expect dead code to cost: our decode
  kernels paid +7.4/+8.6 us for 38.6 KB of dead code (see [instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>)).
- **In-kernel edges cost as much as PDL boundaries** at small T on H200 (above); fences get slower with TMA loads in
  flight (0.4 -> 3.6-4.0 us).
- **Fence plain global stores before a later phase's TMA reads them.** An unfenced one-kernel layer crashed in the
  Guild sweep (trap 22).
- **Not portable.** sgl-muse-mega's GEMMs and global attention use tcgen05/TMEM and its kernels are SM103-only;
  TileRT ships Blackwell-only device code. A Hopper port is a rewrite.
- **Full-SM occupancy** means nothing else can run beside the kernel; side work has to be inside it.
- **Fatbin symbols overstate launches** (TileRT's unused standalone kernels); trace launches, don't count symbols.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [tie-pilot-qxw/tilert-launch-order](<https://github.com/tie-pilot-qxw/tilert-launch-order>)
- [tile-ai/TileRT](<https://github.com/tile-ai/TileRT>)
- [\[ROCm\]\[Perf\]\[Muse Spark\] FlyDSL decode monokernel for DSpark verify steps on MI355X (--monokernel)](<https://github.com/vllm-project/vllm/pull/63440>)
- [Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second](<https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast>)

## Related techniques

- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [vLLM Kimi K3 GB300 and sgl-nvidia-mega specialized decode](<./kimi-k3-gb300-specialized-decode.md>)
- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<../multi-gpu/flag-in-data-small-allreduce-ll-lamport.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<../moe/persistent-two-phase-single-launch-moe.md>)

<!-- END GENERATED REFERENCES -->
