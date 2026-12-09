---
id: deepinfer-layer-fusion
name: "DeepInfer layer fusion: fold tiny steps into neighbours, chain with PDL, no persistent scheduler"
category: launch-fusion
secondary_categories:
  - moe
  - model-specific
  - numerics
summary: DeepSeek's DeepInfer keeps a decode layer as a chain of ordinary kernels inside CUDA
  graphs, removes the tiny serial kernels by fusing them into a neighbour (residual add + RMSNorm +
  FP8 cast written straight into the MoE input buffer, gate GEMM + top-k written straight into the
  MoE routing buffer, routed and shared experts in one Mega MoE call), and overlaps the remaining
  boundaries with programmatic dependent launch instead of a megakernel.
hardware:
  - B200/B300 (sm_100)
  - Ascend 950 (NPU path)
  - H200 (sm_90a) as the target we studied it for
hardware_features:
  - programmatic dependent launch (griddepcontrol / pdl_sync / pdl_trigger)
  - CUDA graphs
  - FP8 E4M3 with UE8M0 per-32 scales
model_features:
  - mHC hyper-connections (hc_mult 4)
  - MoE with routed + shared experts (384+64 experts per the research subagent's report)
  - sqrtsoftplus router with bias
  - RMSNorm before every sub-layer
models:
  - DeepSeek-V4 / V4.1-Flash (DeepInfer's target)
  - Muse Spark challenge model (where we wanted to apply it)
bottleneck: latency/launch
related:
  - pdl-chain-vs-megakernel
  - pdl-weight-preload-before-wait
  - pdl-trigger-wait-placement
  - pdl-edge-selection-co-residency
  - producer-epilogue-activation-quant
  - fused-residual-add-rmsnorm
  - hyper-connection-fusion
  - fused-router-topk-publish
  - fused-moe-combine-finalize
  - cooperative-single-launch-draft-steps
  - async-pdl-race-bug-classes
  - in-house-persistent-megakernel-attempts
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: read only, not run; used as prior art for the batch-1 H200 decode-layer design (PDL chain vs
      megakernel). No measurement of our own.
lineage:
  origin: DeepSeek's open-source inference engine DeepInfer (deepseek-ai/DeepInfer), with its kernel
    libraries DeepGEMM (mega_mhc, bf16_mega_gate, Mega MoE) and TileKernels/TileLang ops.
  credit:
    - DeepSeek (DeepInfer, DeepGEMM, TileKernels)
    - "@tianyi (Tianyi Cui), who announced the open-sourcing"
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/deepseek-ai/DeepInfer
    - https://x.com/tianyi/status/2112471106426900677
---

## What it does

At batch 1 to a few requests, a decoder layer has many steps that move almost no data: RMSNorm, residual add, the
activation cast to FP8, the router's top-k, zeroing counters. Each one costs a kernel launch and a full drain/fill
of the GPU, which adds a few microseconds per step and dominates the layer at small batch. There are two broad
answers. One is a persistent megakernel that runs the whole layer in one launch with an in-kernel scheduler. The
other, which DeepSeek's DeepInfer takes, keeps ordinary kernels but makes sure there are very few of them, and
overlaps the ones that remain with programmatic dependent launch (PDL) inside a CUDA graph.

The DeepInfer recipe has three parts:

1. **Fold every tiny serial step into its producer or consumer.** The norm kernel also does the residual add and
   the FP8 cast and writes its output directly into the buffer the MoE kernel reads, so there is no separate copy.
   The router is one DeepGEMM call (gate GEMM, sqrtsoftplus, bias, top-k, EPLB mapping) that writes straight into the
   MoE's top-k index buffer. Routed and shared experts run in one Mega MoE call. With hyper-connections, the
   previous sub-layer's post-mix, this sub-layer's pre-mix and the RMSNorm + FP8 cast are one `deep_gemm.mega_mhc`.
2. **Chain the remaining kernels with PDL.** Every library kernel is switched to PDL mode at startup
   (`deep_gemm.set_pdl(True)`, `tile_kernels.set_pdl(True)` in `runtime_config.py:64-66`), so the next kernel's
   CTAs launch while the previous kernel is still finishing and wait at `pdl_sync` only for the data they need.
3. **Never use a grid-wide barrier.** A cooperative launch with `grid.sync()` blocks PDL overlap, so where a step
   needs all-CTA ordering (for example zeroing counters before atomics) DeepInfer issues a tiny separate launch.

## How it works

**Norm kernel** (`tilelang_ops/cuda/norm.py`). One CTA of 128 threads handles a block of `blk_m` rows (a power of
two chosen so each thread holds a bounded number of elements), with `d <= 8192`. The order of operations inside
the kernel is the important part:

```
T.copy(w, weight_local)        # static RMSNorm weight -> registers, before the PDL wait
T.pdl_sync()                   # wait for the producer of x / residual
x_in = x + residual            # residual add in BF16, written back as residual_out
rstd = rsqrt(mean(x_in^2) + eps)   (FP32)
y = x_in * rstd * (w * out_scale)
if FP8:  per-32 amax -> UE8M0 power-of-two scale -> E4M3 store into the consumer's input buffer
         T.pdl_trigger()       # after the FP8 data is written, before the scale stores
         store scales (TMA-aligned column-major, or packed UE8M0 in the Mega MoE layout)
else:    T.pdl_trigger(); store y
```

Loading the weight before `pdl_sync` means that load overlaps the producer's tail. Triggering before the scale
stores lets the consumer's CTAs start launching a little earlier; the consumer still waits on `pdl_sync`, which
covers all the producer's writes. The norm can write the scale factors in the exact packed UE8M0 layout the Mega
MoE kernel reads (including a "shared" scale layout with the UTCCP 128x4 row transpose), so the MoE kernel needs no
prologue conversion.

**Router** (`v4_modules/mlp.py:397-400`). On GPU, `deep_gemm.bf16_mega_gate(hidden_states, gate.weight, ...)`
replaces the gate GEMM plus a separate `moe_topk_gate` kernel.

**Hyper-connections** (`v4_modules/hc.py:229-250`). `_mega_mhc` performs the previous sub-layer's post, this
sub-layer's pre (mixes, with the Sinkhorn normalization, and apply) and the RMSNorm with FP8 cast in one `deep_gemm.mega_mhc` call; the first layer,
which has no previous post data, falls back to separate expand and pre kernels.

**Sampler** (`cuda/sampler.py:339-342`). Counters are zeroed by a separate 1-CTA, 32-thread launch; the source
comment says this is "without a cooperative grid barrier that would prevent PDL launches".

**Triggers fire early in general.** The research subagent's read found DeepInfer kernels calling `pdl_trigger`
before their final block reduction, not at the very end, so the next kernel's launch overlaps as much of the tail
as possible; small constant parameters are loaded before the `pdl_sync`, the same as the norm's weight.

**Small copies skip the PDL wait entirely when they cannot overlap anything useful.** The state-cache slice copy
emits `pdl_sync` only when `block_size * feature_dim >= 65536` bytes (`cuda/state_cache.py:40`).

## Why it fits the hardware and the model

PDL lets a dependent kernel's prologue (launch, register/smem setup, loading static weights) overlap the previous
kernel's tail, which is most of what a tiny kernel costs. It works only between ordinary launches in the same
stream or graph, which is why a cooperative grid barrier is poison here. The model makes the fusion targets
obvious: every sub-layer starts with residual add + RMSNorm + FP8 quant feeding one large GEMM, and the router
output feeds only the MoE, so each tiny step has exactly one natural neighbour to live in.

For a single H200 decode-layer board (our Muse case) the same logic applies, but DeepInfer's fused pieces
(Mega MoE, mega_mhc, UE8M0 layouts) are SM100 kernels, so the portable part is the strategy and the ordering rules,
not the code.

## Results

We did not run DeepInfer. The research subagent reported DeepInfer's own decode figures (EP64/DP64 decode around
325 tok/s per user at 8 requests per rank; dynamic vs fixed-5 speculative verification -1.5% to +11%; the open
FlashMLA decode 5-10% slower than DeepSeek's internal build, which has extra SASS tuning). These numbers are not in
the local clone's README and were not re-checked here; treat them as second-hand.

## Tradeoffs and pitfalls

- Writing directly into the consumer's input buffer couples the producer to the consumer's layout (FP8 data plus
  UE8M0 scales in a TMA-aligned or packed layout). Change the MoE kernel and the norm kernel must change with it.
- Triggering early is safe only because every consumer calls `pdl_sync` before reading. A consumer that reads
  before its wait sees partial data (see [async-pdl-race-bug-classes](<../low-level-gpu/async-pdl-race-bug-classes.md>)).
- Any `grid.sync()` / cooperative launch breaks the PDL chain; a separate tiny launch is cheaper than the lost
  overlap.
- A `pdl_sync` on a tiny copy can cost more than it saves; DeepInfer gates it on copy size.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)
- [Post by @tianyi](<https://x.com/tianyi/status/2112471106426900677>)

## Related techniques

- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<../moe/fused-moe-combine-finalize.md>)
- [Single cooperative launch for all draft steps with atomic cross-SM argmax](<./cooperative-single-launch-draft-steps.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)

<!-- END GENERATED REFERENCES -->
