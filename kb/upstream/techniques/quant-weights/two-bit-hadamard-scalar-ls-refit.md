---
id: two-bit-hadamard-scalar-ls-refit
name: 2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)
category: quant-weights
secondary_categories:
  - gemm-gemv
summary: Requantize NVFP4 decoder weights at load to uniform 2-bit levels {-3,-1,1,3} per 128-weight
  block after a signed Hadamard rotation shared with the activation, with a least-squares-refit FP8
  scale; it reached 78 tok/s on a dense 33B model but collapsed output quality (perplexity 41.74 vs
  10.30).
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - dp4a
  - warp shuffles for 2-bit packing
  - FP8 E4M3 scales
model_features:
  - dense 33B decoder
  - NVFP4 checkpoint weights
models:
  - Nanbeige4.3-33B
bottleneck: memory bandwidth
related:
  - hadamard-128-expert-rotation
  - hadamard-in-register-gemv-input
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - lloyd-fitted-scalar-codebook-experts
  - codebook-screening-gaussian-rd-bound
  - hessian-weighted-group-scale-refit
projects:
  - project: other:nanbeige
    status: rejected
    date: 2026-10-25
    result: 78 tok/s decode but perplexity 41.74 and repetitive output (baseline 10.30), RTX 5090;
      replaced by a calibrated EXL3 trellis quant
lineage:
  origin: Reuse of dsx's Hadamard-rotation and scale-refit ideas (QuIP#-style incoherence processing),
    applied without calibration; the uncalibrated scalar recipe is the dsx-nanbeige Codex agent's
    own.
  credit:
    - the project team (dsx T16 work)
    - Tseng et al. (QuIP# incoherence processing)
    - project contributors (dsx-nanbeige session)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2402.04396
---

## What it does

The experiment tried to halve the weight bytes of a dense 33B model's decoder (from the checkpoint's NVFP4 to 2 bits
per weight) with nothing but a rotation and a scale fit at load time: no calibration data, no Hessian, no error
feedback. It is recorded as a negative result: decode got faster, and the model stopped producing usable text.

## How it works

`nb_q2_weights` runs one 128-thread block per 128-weight group of a row:

1. Decode the group from NVFP4 (`__nv_cvt_fp4x2_to_halfraw2` plus the E4M3 block scale, divided by the global scale).
2. Multiply by a fixed random sign per position, apply a 128-point Walsh-Hadamard transform in shared memory, and
   scale by 1/sqrt(128).
3. Set d = 0.498 * RMS of the rotated group. Each value maps to level +-1 if |v| < 2d, else +-3.
4. Refit the scale by least squares, `s = sum(v * l) / sum(l^2)`, and store it as FP8 E4M3 (clamped at 448, with the
   global scale folded back in).
5. Pack codes `(l + 3) / 2` four per byte using warp shuffles.

`nb_rotate_input` applies the same signed Hadamard to each 128-wide block of the activation, so the dot product is
preserved: (Hx) . (Hw) = x . w for orthonormal H. `nb_q2_gemv` expands four 2-bit codes into four signed bytes with
`z = (z*2 + 0x7d7d7d7d) ^ 0x80808080` and runs `dp4a` against int8 activations, one FP8 scale per 128 weights.

## Why it fits the hardware and the model

Batch-1 decode of a dense 33B model on an RTX 5090 is weight-bandwidth-bound, so halving the bytes is the obvious
lever, and the Hadamard rotation makes the weights close to Gaussian so a uniform 4-level grid is not wasted on
outliers. What it lacks is everything that makes 2-bit work in practice: a 4-level scalar grid is far from the
rate-distortion bound on Gaussian data (dsx measured a 2-bit Lloyd-Max scalar at MSE 0.1175 against 0.0640 for
EXL3's trellis, bound 0.0625), and without Hessian-aware rounding the errors compound through a dense model where
every weight is used on every token.

## Results

Nanbeige4.3-33B on one RTX 5090, dsx-nanbeige runner, 2026-10-25:

| Variant | Decode | Perplexity | Output |
|---|---:|---:|---|
| baseline cache and head | | 10.30 | normal |
| smaller output head (kept) | | 10.60 | normal |
| 2-bit Hadamard scalar decoder (DSX_NB_W2) | 78 tok/s | 41.74 | repetitive, collapsed |

The agent left it experimental and moved on to calibrated EXL3 trellis quantization. Later in the same session the
runner's own 2.5 bpw EXL3 pack reached 64.1 tok/s at perplexity 12.70 on a short coding prompt, and Luni's existing
4.0 bpw EXL3 quant (Hugging Face `Luni/Nanbeige-4.3-33B-EXL3`, not re-quantized) reached 52.9 tok/s at perplexity 11.11,
with KL against saved full-precision logits 0.061 vs 0.193 on a small sample. the project team asked for the 4 bpw decoder as the
default, and the session made it the local default (the tested revision on the `nanbeige` branch). These later perplexities
come from a different measurement than the 10.30 baseline above, so compare them only with each other.

## Tradeoffs and pitfalls

- Uncalibrated 2-bit scalar quantization is far too lossy for a dense 33B model; a speed number from such a build is
  meaningless without a quality gate, and the runner's goal text explicitly required reporting quality drift.
- The rotation must be identical on weights and activations (same signs, same normalization), or the dot product is
  silently wrong.
- Requantizing from NVFP4 rather than from the bf16 originals stacks two roundings.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)

## Related techniques

- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<./lloyd-fitted-scalar-codebook-experts.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)

<!-- END GENERATED REFERENCES -->
