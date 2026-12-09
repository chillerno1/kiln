---
id: multi-precision-expert-pool-manifest
name: Multi-precision expert pool with a per-deployment manifest
category: quant-calibration
secondary_categories:
  - moe
  - serving-system
  - quant-weights
summary: Quantize every routed expert at several widths once, and let a manifest built from routing
  telemetry and the target machine's VRAM/RAM/disk budget pick each expert's width at load time (and
  possibly promote hot experts at run time), instead of shipping one fixed bit allocation.
hardware:
  - DGX Spark GB10 clusters (EXLR8)
  - 2x RTX 3090 + 128 GB DDR4 (dsx plan)
hardware_features:
  - FP8 tensor cores for prefill on FP8-exact codebooks (EXLR8)
  - HTTP range fetches of tensor-parallel slices (EXLR8)
model_features:
  - MoE with skewed
  - task-dependent routing
  - per-layer shared Hadamard rotation across experts (EXLR8)
models:
  - GLM-5.3 744B MoE (EXLR8)
  - DeepSeek-V4.1-Flash-1017 (dsx plan)
bottleneck: VRAM capacity
related:
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - hotness-split-native-mxfp4-cold-requant
  - multi-gpu-tiered-expert-placement
  - per-expert-scalar-quant-tiers
  - cross-layer-expert-tier-allocation-error-per-byte
  - exl3-qtip-trellis-quant
  - hadamard-128-expert-rotation
  - runtime-cost-aware-bit-allocation
projects:
  - project: dsx
    status: planned
    date: 2026-10-19
    result: unmeasured
  - project: other:exlr8
    status: default
    date: 2026-10-19
    result: Reported KL 0.192 at 2.6 bpw and 0.147 at 3.25 bpw on its own harness
lineage:
  origin: "EXLR8 by kindlingai (Matt Mastracci, @mmastrac) for GLM-5.3 on DGX Spark clusters; related
    academic work DynaExq (arXiv 2511.15015), SliceMoE (arXiv 2512.12990) and arXiv 2512.04476 (hot
    experts in HBM, per-expert bit widths). The dsx task-profile variant (issue #7) is dsx's."
  credit:
    - Matt Mastracci (@mmastrac, kindlingai)
    - DynaExq authors
    - SliceMoE authors
    - dsx
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2511.15015
    - https://arxiv.org/abs/2512.04476
    - https://arxiv.org/abs/2512.12990
    - https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4
    - https://x.com/mmastrac/status/2112246946094268590
---

## What it does

A fixed quant gives every expert one width decided at build time. Two things make that wasteful on an MoE model. Where
an expert runs changes what its bits cost: a GPU-resident hot expert costs VRAM but is read at HBM speed, while a cold
expert in RAM costs host bandwidth on every pick. And which experts are hot depends on the workload: on DeepSeek-V4.1
agent text the hottest 25% of experts take 55-61% of picks, yet a GPU cache ranked on agent text served only 15% of
picks while generating prose. A multi-precision pool stores each expert at several widths and lets each deployment
choose.

## How it works

EXLR8 (kindlingai, Matt Mastracci) for GLM-5.3 stores every routed expert at 2, 3 and 4 bits as EXL3-style trellis
codes with per-width error tables, and a JSON manifest picks a width per half-expert at load time with no re-encode.
Two further choices make the pool cheap to serve: the codebook is rounded to FP8 so decoded weights are exactly FP8
and prefill can run on FP8 tensor cores, and one Hadamard rotation per layer is shared by all experts, so experts at
different widths take the same rotated input. The tensor-parallel layout is fetched by HTTP range requests. The card
says workloads' hot sets "barely overlap".

dsx's plan (issue #7, sibling of #6) has five steps:

1. Routing telemetry per task type (agent/tool calls, code, math, prose, multilingual, images) from `DSX_LOG_ROUTES`:
   per-expert pick counts per layer per task.
2. Quantize every expert at 3-5 levels from the same calibration with GPTQ per level: ternary, Q2_0, Q3_K, a 4-bit
   tier, and the checkpoint's own MXFP4 (exact).
3. Store compactly: separate per-expert blobs; bit-sliced planes where higher precisions add planes on top of lower
   ones so one copy serves several levels (SliceMoE); or zstd over packed codes.
4. Assemble per use from telemetry plus a budget (VRAM GB, RAM GB, disk): experts a task leans on get more bits. Ship
   one GGUF per profile, or let the engine pick from the pool at load.
5. Optionally adapt at run time, promoting an expert to a higher width as it heats up, the way the GPU0 expert cache
   already swaps experts in.

Issue #6 is the placement-only version: more bits for GPU-resident hot experts (cheap in VRAM terms), fewer for cold
RAM experts.

## Why it fits the hardware and the model

The idea pays when routing is skewed and task-dependent and when the memory tiers differ a lot in cost per byte, as on
a 2x RTX 3090 + DDR4 desktop or a cluster of unified-memory boxes. The basis for spending bits per expert: quality loss
tracks per-expert error (dsx's ternary experts carry ~50% output error, Q3_K ~15%), so bits on the experts a task uses
should buy more than raising the average.

## Results

Nothing built in dsx. EXLR8 reports KL 0.192 at 2.6 bpw and 0.147 at 3.25 bpw on its own harness, not comparable to
dsx's Lucebox numbers. Related papers report gains for online per-expert precision (DynaExq, about +4.5 points vs a
static allocation per the dsx session notes).

## Tradeoffs and pitfalls

- Disk: five levels of 15,360 experts is roughly 4-5x one build unless bit-sliced; EXLR8-style multi-width storage
  adds ~15% RAM for the GPU-eligible set.
- Measure first. dsx's issue makes per-task hot-set overlap (top-k Jaccard per layer) the first step, before building
  anything; if the hot sets overlap, one allocation is enough.
- Routing drifts within a conversation, so a static per-task profile and run-time promotion are different designs.
- Device-specific formats restrict the cache: trellis codes are too slow on dsx's CPU path for RAM-resident experts,
  so an expert that may move between CPU and GPU needs a width that decodes fast on both.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference](<https://arxiv.org/abs/2511.15015>)
- [Context-Aware Mixture-of-Experts Inference on CXL-Enabled GPU-NDP Systems](<https://arxiv.org/abs/2512.04476>)
- [SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient MoE Inference](<https://arxiv.org/abs/2512.12990>)
- [kindlingai/glm-5.3-exlr8-k2-k3-k4](<https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4>)
- [Post by @mmastrac](<https://x.com/mmastrac/status/2112246946094268590>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Placement- and kernel-time-aware bit allocation](<./runtime-cost-aware-bit-allocation.md>)

<!-- END GENERATED REFERENCES -->
