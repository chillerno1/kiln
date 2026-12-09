---
id: runtime-cost-aware-bit-allocation
name: Placement- and kernel-time-aware bit allocation
category: quant-calibration
secondary_categories:
  - moe
  - offload-memory
summary: Make the bit allocator's cost reflect runtime speed instead of bytes, either by giving
  VRAM-resident hot experts more bits than RAM/CPU experts under separate VRAM and RAM budgets, or
  by adding a measured per-format kernel-time term and maximizing tok/s under a KL limit.
hardware:
  - 2x RTX 3090 (sm_86) + 128 GB DDR4
  - 8x V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
hardware_features:
  - VRAM vs host RAM bandwidth asymmetry (~936 GB/s vs ~40 GB/s CPU expert path)
  - per-format dequant instruction cost on sm_70
model_features:
  - skewed MoE routing (hottest 25% of experts take 55-61% of picks on agent text)
  - checkpoint-native MXFP4 experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - cross-layer-expert-tier-allocation-error-per-byte
  - hotness-split-native-mxfp4-cold-requant
  - multi-precision-expert-pool-manifest
  - tiered-expert-placement-vram-ram-nvme
  - online-learned-expert-tiering
  - rco-riemannian-bit-allocation-teacher-kl
  - noise-injection-kl-sensitivity-bit-allocation
projects:
  - project: dsx
    status: planned
    date: 2026-10-19
    result: "Desktop proposal unmeasured; MI325X analog keeps 59% of routed experts MXFP4 and 41% 3-bit:
      KL 0.049 / top-1 90.6% on the Lucebox eval"
  - project: volta
    status: planned
    date: 2026-10-23
    result: unmeasured; Volta paused 2026-10-23 before the allocator change was built
lineage:
  origin: "The joint tier/placement proposal (dsx issue #6) and the kernel-time cost term (Volta
    DESIGN.md) are original to the project's projects; the issue's related-work search found no
    local runtime doing it. Closest published work: DynaExq, HOBBIT, arXiv 2512.04476 (CXL near-data
    processing), SliceMoE, MC#."
  credit:
    - project contributors sessions (dsx, Volta Main)
    - DynaExq authors
    - HOBBIT authors
    - SliceMoE authors
    - arXiv 2512.04476 authors
    - MC# authors
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2411.01433
    - https://arxiv.org/abs/2511.15015
    - https://arxiv.org/abs/2512.04476
    - https://arxiv.org/html/2512.12990v4
    - https://arxiv.org/pdf/2510.10962
---

## What it does

Standard bit allocators, including dsx's own `v41_alloc.py`, pick each routed expert's quant tier to minimize
measured output error under one byte budget. That treats every byte as equally expensive. At runtime they are not.
A byte read from a 3090's VRAM costs about 1/20 of a byte that the CPU has to stream from DDR4, and on a V100 a 3-bit
codebook expert can cost more time than a 4-bit one because its dequant needs more instructions per weight. This
technique changes what the allocator minimizes so that bits go where they cost the least speed and remove the most
error.

There are two variants, both still proposals in our projects:

- **Placement-aware (dsx issue #6).** Choose tiers and placement together. GPU-resident hot experts get the high
  tiers (Q3_K, or the checkpoint's own MXFP4 where it fits), cold RAM-resident experts stay at the low tiers, and
  the budget is two numbers, GB of VRAM and GB of RAM, instead of one average bpw.
- **Kernel-time-aware (Volta DESIGN.md).** Add a measured kernel time per expert per format, at the batch each
  expert is expected to see, as a second cost term, and change the objective to the most tok/s subject to KL against
  FP8 below a limit (proposed: KL <= 0.12 on the Lucebox eval, about Unsloth UD-Q2_K_XL's 0.114).

## How it works

The existing allocator, `quant/v41/v41_alloc.py` in dsx, is the starting point. Each routed expert (or each expert's
gate+up and down separately with `--per-proj`) is an item with a few candidate tiers (`ptq1` 1.75, `iq2xxs` 2.06,
`q2_0` 2.25, `q3_k` 3.44 bpw). The cost of a choice is held-out output error `||f(x;W) - f(x;Q)||^2`, normalized by
the layer's held-out routed output energy so every layer counts the same. The solver is Lagrangian relaxation: for a
multiplier `lam`, each item takes `argmin(err + lam * bytes)`, bisection on `lam` hits the byte budget, and a greedy
pass spends the remainder (see [cross-layer-expert-tier-allocation-error-per-byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)).

Placement-aware allocation keeps that solver and splits the price of a byte by where the expert will live. A sketch
of the idea (ours, not code that exists):

```
for each expert e with hotness p_e (fraction of routed picks):
    place[e] = VRAM if e is in the hot set that fits the VRAM budget else RAM
    for each tier t:
        cost[e,t] = p_e * err[e,t]                     # error weighted by how often e is used
                  + lam_vram * bytes[t] * (place[e] == VRAM)
                  + lam_ram  * bytes[t] * (place[e] == RAM)
solve with two multipliers, bisecting each to its own budget
```

Weighting error by hotness is the reason to spend bits on hot experts: error removed there counts on most tokens. The
two multipliers encode that a RAM byte is far more expensive than a VRAM byte, because RAM experts' bytes set the CPU
expert time, which is the desktop decode limit. The hot set itself has to come from calibration text that matches
use, including reasoning text, or the bits land on experts that only agent traffic uses.

The kernel-time variant replaces `bytes[t]` with `time[e,t]`, a measured kernel time for format `t` at the expected
tokens per expert. Volta's candidate formats show why bytes are a poor proxy on sm_70:

| Format | bpw | Dequant on Volta | Quality |
|---|---|---|---|
| MXFP4 (checkpoint's own experts) | 4.25 | e2m1 -> fp16 bit trick or a 16-entry `prmt` lookup | exact |
| cb3: 8-level codebook + e4m3 scale per 32 | 3.25 | `prmt` lookup from 4 registers, about 2 instructions per 2 weights | rel. error 0.021 vs FP4 |
| cb2: 4-level codebook | 2.25 | same, cheaper | rel. error 0.10 |
| int4 / int2 with fp16 scales | 4.25 / 2.25 | magic-number trick | GPTQ + Hadamard tooling exists |

Volta's rules for the formats that feed this allocator: group size 32 along K to match the tile, weights pre-swizzled
at load for the `mma.m8n8k4` fragments, one format per expert with a few formats per layer (the persistent MoE kernel
dispatches per work item), and uniform bytes per card across the 8 GPUs, because the slowest card sets the step time.

## Why it fits the hardware and the model

The placement variant needs a large bandwidth gap between tiers and skewed routing. On the dsx desktop (2x RTX 3090,
128 GB DDR4) VRAM reads run at about 936 GB/s and the CPU's RAM expert path at about 40 GB/s, and on agent text the
hottest 25% of V4.1-Flash's experts take 55-61% of routed picks. Extra bits on GPU-resident experts barely move decode
speed, while every extra byte on a RAM expert adds CPU time. On a machine where the whole model fits in VRAM the
variant reduces to ordinary hotness-weighted allocation.

The kernel-time variant matters when decode stops being bandwidth-bound. Volta's DESIGN.md notes that on V100 the
format's instruction count per weight, not HBM bandwidth, becomes the limit as soon as an expert sees more than one
token, so a byte-minimizing allocator would pick formats that are smaller but slower.

## Results

Nothing on the desktop was built or measured. The closest shipped instance is dsx's AMD MI325X build, which uses
hotness rather than a joint optimizer: 8,992 of 15,360 routed experts keep the checkpoint's MXFP4 and the 6,368
least-used are fit to a 3-bit codebook so the model fits one GPU's HBM (270.5 GB). Against the FP8 model on the
Lucebox eval (8 x 1,024 tokens) it measured KL 0.049, top-1 90.6% and perplexity 8.71 (FP8: 8.56). Its coding
profile moves more experts to 3-bit (3,378 MXFP4, 11,982 3-bit, about 235.8 GB) to free memory for concurrent
sessions, and an earlier eval with that placement measured top-256 KL 0.076-0.083 and about 88.3% top-1.

Issue #6 also records why where the bits go may matter more than the average: ternary experts have about 50% RMS
output error on held-out text against about 15% for Q3_K, and a 2.6-bit build with 46% Q3_K experts still reasoned
2-3x longer on one test problem (issue #5 tracks the longer reasoning of the 2-bit build). The issue's planned measurement is an equal-download-size A/B
against the current allocation on Lucebox KL, top-1 and perplexity, decode tok/s on 2x RTX 3090, and reasoning tokens
on fixed rows (hosted baseline medians: 9.4K tokens for problem A, 10.7K for problem B).

Published results from related work, as summarized by the research sub-agent (not reproduced by us):

| Work | Mechanism | Reported result |
|---|---|---|
| DynaExq (arXiv [2511.15015](<https://arxiv.org/abs/2511.15015>)) | Online, under an HBM budget: hottest experts stay high precision, the rest are demoted, with asynchronous switching | Qwen3-80B accuracy 73.09% -> 77.57% vs static quantization; up to 2.73x throughput |
| HOBBIT (arXiv [2411.01433](<https://arxiv.org/abs/2411.01433>)) | On an expert cache miss, load a low-precision copy of less important experts; layer prefetch | Up to 9.93x decode speedup (paper's figure) |
| arXiv [2512.04476](<https://arxiv.org/abs/2512.04476>) | Prefill statistics choose the hot experts pinned in GPU HBM and 1-4 bit widths for cold experts on CXL near-data processors | Up to 8.7x speedup at -0.13% accuracy (paper's figure) |
| SliceMoE (arXiv [2512.12990](<https://arxiv.org/abs/2512.12990>)) | Bit-sliced expert storage, so a cached expert's precision can be raised on demand without a second copy | not recorded |
| MC# (arXiv [2510.10962](<https://arxiv.org/abs/2510.10962>)) | Sets bits by importance and error, without placement | not recorded |

## Tradeoffs and pitfalls

- The optimal split changes per machine (2x 3090 + 128 GB vs one RTX 5090 + 128 GB). That means per-machine builds,
  or one build that stores a few tier variants per expert and lets the loader choose (see
  [multi-precision-expert-pool-manifest](<./multi-precision-expert-pool-manifest.md>)). An outside commenter on the issue asked whether a GGUF can even hold
  several quantizations of one expert; it needs a custom container or sidecar.
- dsx's GPU0 cache swaps experts between RAM and VRAM as the conversation changes, so an expert can be hot on one turn
  and cold on the next. The open question is whether to store swap candidates twice (high tier for VRAM, low tier for
  the RAM arena) or once at a middle tier. SliceMoE's bit-sliced storage is one answer to the duplicate-copy cost.
- The hot set must be calibrated on reasoning text as well as agent text, or the extra bits go to experts the model
  does not use when it thinks.
- Kernel time must be measured at the expected tokens per expert, not at batch 1, because the format ranking flips
  once an expert sees several tokens.
- Two lessons for dsx's GPU0 cache came out of the same research and stand on their own: add an admission filter or
  hysteresis, and keep prefill bursts from evicting the decode hot set.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](<https://arxiv.org/abs/2411.01433>)
- [Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference](<https://arxiv.org/abs/2511.15015>)
- [Context-Aware Mixture-of-Experts Inference on CXL-Enabled GPU-NDP Systems](<https://arxiv.org/abs/2512.04476>)
- [SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient MoE Inference](<https://arxiv.org/html/2512.12990v4>)
- [MC#: Mixture Compressor for Mixture-of-Experts Large Models](<https://arxiv.org/pdf/2510.10962>)

## Related techniques

- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [Multi-precision expert pool with a per-deployment manifest](<./multi-precision-expert-pool-manifest.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<./rco-riemannian-bit-allocation-teacher-kl.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<./noise-injection-kl-sensitivity-bit-allocation.md>)

<!-- END GENERATED REFERENCES -->
