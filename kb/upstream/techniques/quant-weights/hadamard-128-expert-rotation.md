---
id: hadamard-128-expert-rotation
name: 128-block Hadamard rotation of routed experts with online activation rotation
category: quant-weights
secondary_categories:
  - quant-calibration
  - prefill-batching
  - cpu-kernels
summary: Store each routed expert as W R, where R is a block-diagonal normalized Walsh-Hadamard over
  128-wide blocks of the input dimension, quantize it against R H R so outliers are spread before
  rounding, and at runtime feed the expert R x by rotating the activations (once per token per layer
  for gate/up, per expert row for down, and per chunk in prefill) instead of un-rotating weights;
  wider blocks and random signs gave no further gain.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K AVX2 / AVX-VNNI
  - 128 GB DDR4-3200
hardware_features:
  - fast Walsh-Hadamard transform (fwht_blocks; shared-memory FWHT in prefill)
  - fused into activation quantization
model_features:
  - MoE routed experts share the gate/up input within a layer
  - hidden 5120 and expert width 2304 both multiples of 128
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - hadamard-rotation-defeats-importance-weighting
  - hadamard-in-register-gemv-input
  - two-bit-hadamard-scalar-ls-refit
  - hessian-weighted-group-scale-refit
  - per-expert-scalar-quant-tiers
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - gptq-hadamard-int4-g128-experts
  - dequant-then-cublas-prefill
  - hadamard-lloyd-max-3bit-kv-codec
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "Full model (v4) KL 0.397 -> 0.382, top-1 74.1 -> 74.9%, ppl 10.81 -> 10.69 on Lucebox 1017
      eval; activation-side rotation in prefill 3K 217 -> 300 tok/s, 8K 338 -> 472 tok/s on 2x3090;
      512-wide blocks and random signs: no gain"
lineage:
  origin: Incoherence processing from QuIP# (Tseng et al., Cornell RelaxML) and rotation-based outlier
    removal from QuaRot (Ashkboos et al.); dsx's quant/README credits both. Rotating activations
    instead of weights in prefill and the per-layer GGUF switch are dsx's.
  credit:
    - Albert Tseng et al. (QuIP#; Cornell RelaxML)
    - Saleh Ashkboos et al. (QuaRot)
    - dsx agents (DeepSeek Quant session)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2404.00456
    - https://github.com/Cornell-RelaxML/quip-sharp.git
---

## What it does

Low-bit scalar grids (ternary, Q2_0, Q3_K at 1.6-3.4 bits) are hurt most by a few large weights, which inflate
their group's scale and waste the grid's levels on the rest. An orthogonal rotation of the input dimension spreads
each outlier across the block, making the weights close to Gaussian without changing the function the layer
computes, because `W x = (W R)(R^T x)`. dsx applies a 128-wide block Hadamard to every routed expert of
DeepSeek-V4.1-Flash-1017 before quantizing, and the engine rotates activations at runtime.

## How it works

**The rotation.** `R` is a block-diagonal orthonormal Sylvester Hadamard with 128-wide blocks
(`rot_mat` in `quant/v41/v41_quant.py`). It is symmetric and its own inverse, so experts are stored as `W R` and the
engine feeds them `R x`. Both expert input widths are multiples of 128: the gate/up input is the hidden size 5120,
and the down input is the expert width 2304.

**Quantization.** With `--rot`, each expert's gate, up and down weights are multiplied by `R` on the input side
(`W1 @ Rd`, `W3 @ Rd`, `W2 @ Rf`) and its input Hessians are rotated on both sides (`Rd @ H1 @ Rd`). GPTQ and the
scalar tiers then quantize in the rotated basis. The error that drives the next layer's calibration input is
evaluated and propagated in the original basis, so calibration does not drift.

**Decode.** All routed experts of a layer share the gate/up input, so the engine computes `R x` once per token per
layer with a fast Walsh-Hadamard (`numerics::fwht_blocks`), fused into the activation quantization step
(`quant_act` with rotation). The down projection's input is per expert, so its rotation is applied per expert row.
This is supported in the CPU expert worker, GPU decode on both cards (including verify), both prefill paths and the
CPU reference; the serial path and `DSX_OLD_MOE` refuse rotated layers. A
GGUF key switches rotation per layer, and `dsx split --expert-rot-from` carries it into split files.

**Prefill (the tested revision).** Prefill dequantizes experts to f16 for tensor-core GEMMs. The first rotated build
(a29e889) used `fwht_rows_f16` to un-rotate every dequantized expert matrix (5120 x 2304) each chunk, an O(d^2) transform per expert that made
prefill regress. The fix applies the 128-wide FWHT (`fwht_rows_f16`) to the routed activation rows of the chunk
(`R x` for gate/up, `R h` per expert's rows for down) and feeds the rotated dequantized weights to the GEMM unchanged.
That costs O(T d log d) for the chunk's routed rows.

**Variants tried (quant/experiments/quant_variants.py).** On dumped experts (weights, Hessians and held-out inputs
saved by `V41_DUMP`), the variants `had128`, `had512` (512-wide blocks), `hads128` and `hads512` (with random signs)
were quantized at each tier and scored by relative held-out output error.

## Why it fits the hardware and the model

The online cost is small: one FWHT of a 5120-wide vector per layer per token for gate/up (shared by all 6 routed
experts), which fuses into the activation quantization the experts already need. The model fits because every
expert in a layer reads the same normalized hidden state, so one rotation serves all of them, and because both widths
are multiples of 128. The gain is largest where the grid is coarsest (ternary) and shrinks as bits increase. Rotation
also flattens the diagonal of the Hessian, which removes the signal that importance-matrix weighting relies on (see
[hadamard-rotation-defeats-importance-weighting](<../quant-calibration/hadamard-rotation-defeats-importance-weighting.md>)), so test rotation and importance weighting together, not
separately.

## Results

| Test | Result | Conditions |
|---|---|---|
| One-layer A/B, 128-block rotation | held-out expert error: ternary 0.179 -> 0.158 (-11%), Q2_0 0.113 -> 0.108 (-4%), Q3_K 0.019 -> 0.018 (-6%) | dumped layer-5 experts, 16 experts (a29e889, 61aae48) |
| Least-squares scale refit on top | ternary -2%, Q2_0 -6% more | same |
| 512-wide blocks / random signs | no further difference (L5 e0 ternary: had512 0.1554, hads128 0.1537, hads512 0.1551) | exp3.json |
| Spot test, layers 0-5 rotated | held-out error -10 to -22%; Lucebox KL unchanged within noise (prefill 0.399 vs 0.397, decode 0.394 vs 0.397) | only 6 layers rotated, 6-39 from v3a (f98d786) |
| Full model, v4 build | KL 0.397 -> 0.382, top-1 74.1 -> 74.9%, ppl 10.81 -> 10.69 | Lucebox 1017 eval, 8 x 1024 tokens vs FP8 top-256 |
| Prefill, weights rotated -> activations rotated | 3K tokens 217 -> 300 tok/s; 8K 338 -> 472 tok/s | 2x RTX 3090, v4 |
| Prefill-path quality after the change | KL 0.3824 -> 0.3816, top-1 74.9 -> 74.3%, ppl 10.69 -> 10.73 | f16 rounding moves near-ties |

The next step on top, a least-squares refit of group scales after GPTQ, took KL 0.382 -> 0.373 (v4b). Rotation later
carried into T16, where both sides are rotated: `y = svh * had128(had128(x * suh) @ W_inner)`, the same form q4x
uses for its EXL3 trellis experts.

## Tradeoffs and pitfalls

- Build the Hadamard matrix in fp32. With PyTorch's bf16 default dtype the matrix was wrong.
- `--rot` needs the native batched path; the old per-expert path does not rotate.
- Profile after every format change. The prefill regression from rotating weights was invisible on the decode
  benchmark.
- The full-model gain (0.015 KL) is much smaller than the per-layer error drops suggest; a 6-layer spot test did
  not move model KL outside noise.
- Xolotl (Indras-Mirror's quant toolchain on Strata, from which dsx's calibration pipeline was derived) had tried
  rotation and measured it worse, per dsx's historical engine comparison; the result depends on the grid and on
  whether importance weighting is also in use.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](<https://arxiv.org/abs/2404.00456>)
- [Cornell-RelaxML/quip-sharp](<https://github.com/Cornell-RelaxML/quip-sharp.git>)

## Related techniques

- [Hadamard rotation flattens diag(H), defeating imatrix importance](<../quant-calibration/hadamard-rotation-defeats-importance-weighting.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)
- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<./two-bit-hadamard-scalar-ls-refit.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [GPTQ + Hadamard-128 INT4 g128 experts (Marlin-style W4A16)](<./gptq-hadamard-int4-g128-experts.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<../kv-cache/hadamard-lloyd-max-3bit-kv-codec.md>)

<!-- END GENERATED REFERENCES -->
