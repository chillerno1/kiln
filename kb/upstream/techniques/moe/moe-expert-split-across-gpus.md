---
id: moe-expert-split-across-gpus
name: Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches
category: moe
secondary_categories:
  - multi-gpu
summary: Keep all dense layers on GPU0 and split every layer's routed experts between two GPUs,
  alternating them by measured routing frequency, so a speculative-verify or prefill batch reads
  both cards' VRAM at once while only per-layer activations and partial sums cross PCIe; on q4x
  (Qwen4-35B-A3B, 2x RTX 3090, no P2P) prefill went 560.7 (pp2) -> 626.3 tok/s, at a cost at M=1
  decode (110.3 -> 102.4 tok/s).
hardware:
  - 2x RTX 3090 (sm_86)
  - GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via the PCH
  - no NVLink or P2P
hardware_features:
  - cuStreamWaitValue32 / cuStreamWriteValue32
  - write-combined mapped pinned host memory
  - CUDA graphs across two devices
model_features:
  - MoE 256 routed experts top-8 + shared expert
  - skewed (Zipf-like) routing frequency
  - speculative verify touching ~38-57 unique experts per layer
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next (Strata, qfnx)
bottleneck: memory bandwidth
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - pipeline-parallel-layer-split
  - tensor-parallel-tp2-over-pcie
  - compressed-activation-exchange-over-pcie
  - shared-expert-overlap-with-cross-gpu-hop
  - multi-gpu-tiered-expert-placement
  - dual-gpu-per-token-bubble-scheduling
  - unique-expert-dedup-token-grouping
  - adaptive-gpu-expert-cache
  - dual-3090-hybrid-moe-deployment-recipe
  - slow-pcie-slot-second-gpu-options
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: "expert-split vs pp2: prefill 626.3 vs 560.7 tok/s, M=1 decode 102.4 vs 110.3 tok/s; v0.1.5
      live server at frac 0.50 with DFlash2 M=8: 313-346 tok/s short code, 308-454 tok/s at
      2.8K-3.5K agent context"
  - project: other:strata
    status: opt-in
    date: unknown
    result: "Disjoint helper/primary expert caches, 32K cached request: generation 81.5 -> 94.1 tok/s,
      request 12.997 -> 11.417 s (historical build)"
lineage:
  origin: Expert parallelism itself is standard (GShard, DeepSpeed-MoE). The two-GPU, no-P2P form with
    an asymmetric split, a calibration-ranked expert file and a lock-free handoff over mapped host
    memory comes from the project's dsx (DeepSeek-V4.1) engine, reused by q4x's blueprint. The
    disjoint-cache rule is a contributor PR to Strata (Niko1221 / @coldniko).
  credit:
    - the project team (dsx, q4x)
    - Niko1221 / "@coldniko" and Strata contributors
    - GShard / DeepSpeed-MoE (expert parallelism)
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

On a two-GPU box with no NVLink and a slow second slot (the project's the test machine: GPU1 on PCIe 3.0 x4 through the chipset,
~3.3 GB/s), the usual ways to use both GPUs fit a single-stream MoE badly. Pipeline parallel (PP2: layers 0-19 on
GPU0, 20-39 on GPU1) runs one GPU at a time. Tensor parallel needs ~80 all-reduces per token over x4.

Expert-split keeps everything that is not a routed expert on GPU0 (attention, Gated DeltaNet, hyper-connections,
router, shared expert, lm_head, KV and SSM state, the DFlash2 drafter) and splits each layer's 256 routed experts
between GPU0 and GPU1. Each MoE layer then runs its routed experts on both GPUs in parallel, and only small
activations cross PCIe. With speculative decoding, an M = 5-8 token verify touches ~38-57 unique experts per layer
(the birthday problem over top-8 of 256), so both cards' memory bandwidth is in use for the expensive part of the step.

## How it works

**Placement.** At load, q4x reads `expert-rank.json` (per-layer expert orders or routing counts from calibration).
`ExpertRank::balanced_split(layer, 256, gpu0_frac)` sorts experts by count, hottest first, and alternates them between
GPU0 and GPU1 until GPU0 holds `round(256 x gpu0_frac)` experts; the rest go to GPU1. Each GPU gets one contiguous
expert arena plus a `[256] ExpertSlot` table (64 bytes per entry, mirrored in `moe.cuh`) mapping expert id to device
and slot. The default fraction is 0.45 when the experts are the Q8_0 profile (~34.2 GB of experts) and 0.48 for the
trellis profile (~20-24 GB); GPU0 gets fewer because it also owns all dense work. It was tuned live with
`--gpu0-expert-frac 0.48`, then raised to 0.50 once hyper-connection weights moved to Q8_0 and freed VRAM.

**Per-layer handoff** (from dsx's `handoff.rs`, no NCCL, no P2P, no CPU in the loop):

1. GPU0 runs attention, hyper-connections and the router, then writes [M, 2048] BF16 activations plus [M, 8] expert
   ids and weights into pinned write-combined host memory mapped into both devices, and bumps a monotonic ROUTE flag
   with `cuStreamWriteValue32`.
2. GPU1, blocked on `cuStreamWaitValue32(ROUTE)`, computes its resident experts for those rows and writes its
   partial sums (BF16 or Q8) plus a GPU1 flag.
3. Meanwhile GPU0 runs the shared expert and its own experts, then waits on the GPU1 flag and fuses the combine with
   the hyper-connection write.

Both GPUs' sequences are captured in CUDA graphs. Prefill exchanges activations as Q8_0 to cut PCIe bytes.

**Disjoint caches (Strata).** When the helper GPU also has an adaptive expert cache, the primary GPU's promotion
candidates exclude any expert the helper already holds (a live `RemoteExperts::holds` query), so the two GPUs never
spend VRAM on the same expert. The Strata doc counts ~1,900-2,000 duplicate slots avoided.

## Why it fits the hardware and the model

The MoE's routed experts are most of the bytes per step; attention and the dense layers are small for an A3B model.
At M = 1 only 8 experts per layer run, so splitting them buys little and the 40 per-layer PCIe hops (~1.0 ms per step
at the measured 24.2 us per 4 KB hop) cost more than PP2's 1-2 hops. At verify and prefill sizes, many experts run per
layer and the second card's 936 GB/s of GDDR6X bandwidth becomes the gain. Routing skew is why the split alternates by frequency:
splitting by expert id would put hot experts unevenly on one card. The GPU1 link only carries activations
([M, 2048] BF16 is 4 KB per token), never weights, which is why x4 is tolerable.

## Results

| configuration (q4x, 2x 3090) | M=1 decode | prefill (512) | notes |
|---|---:|---:|---|
| pp2 | 110.3 tok/s | 560.7 tok/s | 1 hop per token |
| expert-split | 102.4 tok/s | 626.3 tok/s | first live numbers; DFlash2 114.8-128.8 tok/s |
| expert-split 0.50, v0.1.5 live server (DFlash2 M=8, Q80P + ReplaySSM, 1M-context NVFP4 KV) | - | 3,332-3,643 tok/s at 1.7K-11.5K | 313-346 tok/s short code, 308-454 tok/s at 2.8K-3.5K agent context; 22.8 / 10.6 GiB used |

Handoff costs: 24.2 us per hop at 4 KB and 37.5 us at 32 KB. In a DFlash2 M=8 verify, GPU0's wait for GPU1 was 3.1 us
(fully overlapped), and later 0.09 ms in total across 40 layers. Strata's disjoint caches took a 32K cached request
from 81.5 to 94.1 tok/s generation (+15.5%; 12.997 -> 11.417 s per request) on a historical build; the Strata doc lists its
test box as 2x RTX 3080 20GB.

## Tradeoffs and pitfalls

- Loses at M = 1 against PP2 (40 hops per step), so it only pays when verify or prefill batches touch many experts.
- GPU1 idles during attention and GDN; GPU0 VRAM is the binding constraint (23.9 of 24.6 GB in one configuration). At
  1M context a 0.50 fraction OOM'd by ~50 MiB until hyper-connection weights were made Q8_0, so VRAM freed elsewhere
  gets spent on GPU0's share.
- `gpu0_frac` is a fraction of the expert count, not of routed traffic. The alternation over hottest-first experts
  balances traffic only roughly; the doc comment calls it "serpentine", but the code alternates even/odd positions,
  which slightly favours whichever GPU takes position 0 of each pair.
- Calibration routing counts may not match live traffic; nothing rebalances at run time in q4x.
- Two GPUs holding the same expert in caches waste VRAM; keep caches disjoint.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<../multi-gpu/tensor-parallel-tp2-over-pcie.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<../multi-gpu/compressed-activation-exchange-over-pcie.md>)
- [Early ROUTE signal to overlap the shared expert with the cross-GPU expert hop](<../multi-gpu/shared-expert-overlap-with-cross-gpu-hop.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<../multi-gpu/dual-gpu-per-token-bubble-scheduling.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache, drafting, mmap PLE table)](<../model-specific/dual-3090-hybrid-moe-deployment-recipe.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<../multi-gpu/slow-pcie-slot-second-gpu-options.md>)

<!-- END GENERATED REFERENCES -->
