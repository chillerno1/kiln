---
id: per-expert-scalar-quant-tiers
name: Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)
category: quant-weights
secondary_categories:
  - quant-calibration
  - moe
summary: Give each routed expert one of three scalar grids (ternary PTQ1_0 at 1.75 bpw, Q2_0
  {-1,0,1,2} at 2.25, Q3_K at 3.44) chosen by its measured output error per byte, so a 15,360-expert
  MoE fits VRAM + RAM at about 2 bpw with dense weights at Q8_0; later engines converted these
  experts exactly into their own layouts.
hardware:
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - int8 mma tensor cores
  - AVX2 / AVX-VNNI / AVX-512 VNNI CPU expert kernels
model_features:
  - 384 routed experts x 40 layers
  - experts FP4 and dense FP8 in the checkpoint
  - Hadamard-rotated expert weights (v4+)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - gsq-rco-scalar-grid-quants
  - cross-layer-expert-tier-allocation-error-per-byte
  - batched-cuda-gptq-many-experts
  - hadamard-128-expert-rotation
  - hessian-weighted-group-scale-refit
  - iq2xxs-fourth-expert-tier
  - t16-trellis-codebook
  - ggml-kquant-iquant-cpu-expert-kernels
  - calibration-with-model-own-reasoning-traces
  - held-out-calibration-transfer-diagnostics
  - mse-shrinkage-output-gain-correction
  - noise-injection-kl-sensitivity-bit-allocation
  - iq1s-delta-shift-fold-activation-sums
  - on-gpu-codebook-requant-at-load-scale-search
projects:
  - project: dsx
    status: superseded
    date: 2026-10-18
    result: "148 GB builds on the Lucebox 1017 eval: v1 2.0 bpw per layer KL 0.462 / top-1 71.5% / ppl
      11.66; best scalar build v4b KL 0.373 / 74.4% / 10.68; superseded by T16 trellis (KL 0.196)"
  - project: volta
    status: superseded
    date: 2026-10-21
    result: "8x V100 phase 1 on the dsx v5 2-bit build: KL 0.3746, top-1 74.4%, ppl 10.60 (matches dsx's
      0.373 / 74.4% / 10.68); 64 sessions 181 ms/step, 354 tok/s"
lineage:
  origin: Formats and GSQ pipeline from Xolotl / Strata's tools/v41 (Niko1221 and the Strata
    contributors, MIT), the tested revision, patched for dsx; PTQ1_0 is llama-tq's ternary type;
    Q2_0 and Q3_K are ggml block types. The tier allocation by error per byte is Xolotl's pipeline;
    the cross-layer budget, Hadamard rotation and scale refit are dsx's additions. The finer-scale
    ternary proposal follows llama.cpp's IQ1_S design (ikawrakow).
  credit:
    - Niko1221 and the Strata contributors (Xolotl)
    - ggml-org (Q2_0, Q3_K)
    - ikawrakow (IQ1_S)
    - project contributors (dsx, volta)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
---

## What it does

DeepSeek-V4.1-Flash-1017 has 384 routed experts in each of 40 layers, about 544B parameters of experts. dsx's target box has 2x 24 GB of VRAM and 128 GB of RAM, so the experts have to average about 2 bits per weight. Experts differ a lot in how much quantization error they tolerate, so dsx gave each expert its own format from a menu of three scalar grids and let an allocator pick, per expert, the tier with the best output error per byte under a total budget. Dense weights (attention, shared experts, head) stay Q8_0; the Engram table stays unquantized.

| Tier | bpw | Grid | Block (ggml id, bytes) |
|---|---:|---|---|
| PTQ1_0 | 1.75 | ternary {-1, 0, 1}, fp16 scale per 128 | 143: qs[24] base-3 (5 trits per byte), qh[2], fp16 d = 28 B per 128 weights |
| Q2_0 | 2.25 | {-1, 0, 1, 2}, fp16 scale per 64 | 42: fp16 d, qs[16] 2-bit (00=-1, 01=0, 10=+1, 11=+2) = 18 B per 64 |
| Q3_K | 3.44 | 8 levels, 6-bit sub-scales per 16 | 11: hmask[32], qs[64], scales[12], fp16 d = 110 B per 256 |

The engine had CPU kernels (AVX2, AVX-VNNI, AVX-512 VNNI) and int8 tensor-core GPU kernels for each tier, so an expert's tier was independent of whether it lived in VRAM or RAM.

## How it works

1. **Calibration.** Run calibration text layer by layer through DeepSeek's reference `model.py` on the official FP8/FP4 checkpoint, capturing each expert's input activations and Hessian. Calibration text was 128 x 2048 tokens of coding-agent sessions and agent/code prompts through v2, then 160 x 2048 tokens including 53 sequences of the full model's own reasoning traces from v3a.
2. **Quantize every expert in every tier.** GPTQ against the expert's own Hessian for each grid, as batched native CUDA kernels over experts (one layer 159 -> 70 s; a full model ~2.5 h -> ~1.5 h on two 3090s).
3. **Measure.** For each expert and tier, the output error on held-out calibration text.
4. **Allocate.** Pick tiers to minimize total error under the byte budget (error per byte, Xolotl's GSQ pipeline). v1 budgeted 2.0 bpw per layer; v2 shared one budget across layers 2-36, which gave sensitive layers (3-13, 17, 32) 2.2-2.75 bpw and most decoder layers ~1.76.
5. **Encode.** `v41_formats.py` writes the exact ggml block bytes from GPTQ's quantized values and stored-format scales. It recovers codes as Q / S and checks they are integers in the tier's range, so a scale/value mismatch fails loudly instead of writing a different weight. Layouts are bit-checked against ggml's dequantizers and Strata's `ptq1_0.cpp`.

Later builds added a 128-block Hadamard rotation of every expert (v4; the engine rotates expert inputs to match) and a least-squares scale refit after GPTQ that re-solves each group's scale for GPTQ's codes against the full Hessian, then runs GPTQ again (v4b).

### Exact conversion into another engine (Volta)

Volta's phase-1 V100 engine served the dsx v5 2-bit build before it had its own checkpoint repack, by converting each GGUF expert type exactly into its `vmoe` layout: PTQ1_0 and Q2_0 map to 2-bit offset-binary with a scale per 32, and Q3_K (2,263 of 15,360 experts in v5) maps to 4-bit with a scale per 16, so the vmoe unit carries two scales per 16-byte unit (per 16 weights at 4-bit, per 32 at 2-bit). Because v5's experts are stored Hadamard-rotated (`expert_rot`), routed experts take FWHT(x) as input and the SwiGLU output gets an FWHT before the down projection (`vfwht_c` over the real pair count).

### Proposed: a finer-scale ternary tier

dsx research agents found on 2026-10-20 that llama.cpp's IQ1_S beats dsx's ternary mostly through finer scales (a 3-bit scale plus an asymmetric +-1/8 shift per 32 weights), not through its codebook. A ternary tier with per-32 3-bit sub-scales relative to a block scale plus a shift bit would cost about 1.83 bpw and stay CPU-fast. It was costed at about a day (new format plus CPU and GPU kernels) and not built before T16 replaced the scalar tiers.

## Why it fits the hardware and the model

Scalar grids decode in a few integer ops on both an AVX-VNNI CPU and int8 tensor cores, which mattered because 25-31% of expert picks ran on the CPU on typical prose. MoE experts are independent matrices with very different sensitivities, so per-expert choice spends bits where they reduce error most. The limit is the grid itself: scalar grids cost 1.7-2.1x the error of T16 trellis codes at the same bits, and dsx's experts also generalized worse from calibration text to general text than Unsloth's codebook experts.

## Results

dsx, 148 GB builds, Lucebox's 1017 eval (8 x 1024 tokens against FP8 top-256 log-probs):

| Build | KL | Top-1 | Perplexity |
|---|---:|---:|---:|
| v1: 2.0 bpw per layer | 0.462 | 71.5% | 11.66 |
| v1 without a limit on ternary | 0.463 | 71.8% | 11.93 |
| v2: one budget for layers 2-36 | 0.395 | 74.1% | 10.93 |
| v3a: v2's tiers, calibration with reasoning traces | 0.397 | 74.1% | 10.81 |
| v4: + 128-block Hadamard rotation of every expert | 0.382 | 74.9% | 10.69 |
| v4b: + least-squares scale refit after GPTQ | 0.373 | 74.4% | 10.68 |
| Reference: Lucebox ROCMFP, 2.5 bpw | 0.253 | 78.7% | 9.78 |
| Reference: Unsloth UD-IQ1_S (~122 GB without Engram) | 0.361 | 75.1% | 10.76 |
| Reference: Unsloth UD-IQ1_M (~140 GB without Engram) | 0.275 | 78.8% | 10.11 |
| Successor: T16 trellis v1 | 0.196 | 80.9% | 9.54 |

v2 was also faster: smaller decoder-layer experts let about 200 more experts fit in VRAM (agent workload 30.0 tok/s; one prose run reached 37.2 tok/s with only 10.6% of picks on the CPU). v3a's calibration change shows more in behaviour than in KL: its reasoning traces on two hard math problems were ~1.2x the length of a near-lossless build's, against ~1.8x for v2.

Allocation experiments at v4b's size (rented RTX PRO 6000, v4b there 0.3746 / 74.2% / 10.69): weighting each layer's error by measured KL sensitivity (v5) gave 0.3759, no gain; Unsloth UD-IQ1_M's layout in dsx's formats (v6) gave 0.400, worse; adding ggml's IQ2_XXS as a fourth tier (v7, 1,968 experts) gave 0.3765 ([iq2xxs-fourth-expert-tier](../quant-weights/iq2xxs-fourth-expert-tier.md)).

Volta phase 1, 8x V100, dsx v5 build converted exactly: KL 0.3746, top-1 74.4%, ppl 10.60, matching dsx's own figures; 64 sessions at 181 ms/step (354 tok/s aggregate, 5.5 tok/s per session); 8 sessions at 92 ms/step (87 tok/s).

## Tradeoffs and pitfalls

- **Scalar grids hit a ceiling.** At equal bits they carry 1.7-2.1x T16's error, and the best scalar build (KL 0.373 at 148 GB) still trailed Unsloth's UD-IQ1_S (0.361 at ~122 GB). T16 trellis experts replaced them.
- **Calibration transfer.** dsx's experts lost 1.2-1.7x from calibration text to Lucebox's text (whole allocations up to 2.9x), against 0.99-1.14x for Unsloth's experts, and their outputs shrank (<y_hat, y>/<y, y> 0.65-0.81 at 2 bits, 0.93-0.95 at Q3_K). Correcting the shrink at run time helped only partly (KL 0.373 -> 0.365). See [held-out-calibration-transfer-diagnostics](../quant-calibration/held-out-calibration-transfer-diagnostics.md) and [mse-shrinkage-output-gain-correction](../quant-calibration/mse-shrinkage-output-gain-correction.md).
- **Ternary cap.** The harvest notes say the allocator over-uses ternary without a per-layer cap; the measured effect at v1 was small (KL 0.462 -> 0.463, perplexity 11.66 -> 11.93).
- **Separate tiers for down vs gate/up projections did not help.**
- **Screening bias.** Comparing a new tier (IQ2_XXS) against unrotated, unrefit scalar tiers overstated its advantage about 1.35x; screen candidates against the full pipeline.
- **Converting into another engine needs both scales.** Q3_K's per-16 scale does not fit a per-32 layout; Volta had to widen its unit format. A rotated build also needs the matching FWHT on expert inputs and on the SwiGLU output, or outputs are wrong while still looking plausible.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)

## Related techniques

- [GSQ-RCO scalar-grid IQ1_M quants](<./gsq-rco-scalar-grid-quants.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<../quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Native batched CUDA GPTQ over many experts](<../quant-calibration/batched-cuda-gptq-many-experts.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<./iq2xxs-fourth-expert-tier.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)
- [Calibration on the full model's own reasoning traces](<../quant-calibration/calibration-with-model-own-reasoning-traces.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<../quant-calibration/held-out-calibration-transfer-diagnostics.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<../quant-calibration/mse-shrinkage-output-gain-correction.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<../quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<../cpu-kernels/iq1s-delta-shift-fold-activation-sums.md>)
- [On-GPU codebook re-quantization at load with group-scale search](<./on-gpu-codebook-requant-at-load-scale-search.md>)

<!-- END GENERATED REFERENCES -->
