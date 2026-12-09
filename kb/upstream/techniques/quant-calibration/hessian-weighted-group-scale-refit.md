---
id: hessian-weighted-group-scale-refit
name: Hessian-weighted least-squares scale refit after GPTQ/LDLQ
category: quant-calibration
secondary_categories:
  - quant-weights
summary: With GPTQ's integer codes fixed, re-solve each row's group scales in closed form against
  the full input Hessian, run GPTQ again on the refit scales, and refit once more; in dsx's scalar
  DeepSeek tiers it took KL 0.382 -> 0.373, while the same idea added almost nothing on codebook
  tiers (held-out error flat) and on q4x's EXL3 trellis tiles (-0.01% to -0.03% proxy error).
hardware:
  - CUDA GPU (batched matmuls and batched small linear solves)
  - RTX 3090 on the test machine
hardware_features:
  - batched GPU linear solves (torch.linalg.solve over rows x ng x ng systems)
model_features:
  - MoE routed experts with group-scaled scalar tiers (ternary per-128, Q2_0 per-64)
  - Hadamard-rotated expert inputs
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - batched-cuda-gptq-many-experts
  - per-expert-scalar-quant-tiers
  - hadamard-128-expert-rotation
  - gptq-error-feedback-on-iq-codebooks
  - two-bit-hadamard-scalar-ls-refit
  - mse-shrinkage-output-gain-correction
  - hessian-damping-ldlq-calibration-transfer
  - fast-fractional-k-trellis-viterbi-kernel
projects:
  - project: dsx
    status: superseded
    date: 2026-10-19
    result: "v4 -> v4b at 148 GB: Lucebox KL 0.382 -> 0.373, ppl 10.69 -> 10.68 (top-1 74.9% -> 74.4%);
      on the IQ2_XXS tier held-out error did not move (layer 20 0.1463 -> 0.1467)"
  - project: q4x
    status: rejected
    date: 2026-12-06
    result: post_ldlq_sv closed-form per-column rescale moved proxy error only -0.01% to -0.03% at K=5,6
      (claimed -0.53% to -0.68% upstream); existing checkpoint kept
lineage:
  origin: The GSQ pipeline in Xolotl designed a scale-refinement step but left it as a TODO; dsx
    implemented it as a Hessian-weighted least-squares refit plus a second GPTQ pass (v4b,
    2026-10-19). MiaAI-Lab's exl3-fast-quant later shipped a closed-form Hessian-optimal per-column
    rescale after LDLQ (post_ldlq_sv), which q4x tested.
  credit:
    - dsx (implementation)
    - Indras-Mirror / Niko1221 (Xolotl GSQ design)
    - MiaAI-Lab (@MiaAI_lab, post_ldlq_sv)
    - turboderp (exllamav3 refit_scales)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/MiaAI-Lab/exl3-fast-quant.git
    - https://github.com/turboderp-org/exllamav3
    - https://x.com/MiaAI_lab/status/2128386084098711808
---

## What it does

GPTQ picks integer codes for scales it was given up front. In dsx's scalar tiers those scales came from a greedy,
diag(H)-weighted search per group before GPTQ ran, so once error feedback has moved weights around, the scales are no
longer the best ones for the codes GPTQ chose. The refit fixes the codes and solves for the scales that minimize the
actual Hessian-weighted output error, `(w - s q) H (w - s q)^T` per row. It is cheap because, with codes fixed, the
problem is linear in the scales.

dsx then alternates once more: GPTQ again with the refit scales (codes may change), then a final refit for the new
codes.

## How it works

For one row `w` (length C), codes `q` (integers), G-wide groups (ng = C / G) and input Hessian `H`, the reconstruction
is `sum_g s_g q_g`, where `q_g` is the code vector masked to group g. Minimizing
`(w - sum_g s_g q_g)^T H (w - sum_g s_g q_g)` gives an ng x ng system:

```
A[g][h] = q_g^T H q_h        (only group g's and h's columns of H matter)
b[g]    = q_g^T (H w)
s       = solve(A, b)
```

`refit_scales(W, Q, Sx, H, G)` in `v41_quant.py` does this for all rows at once, chunked 256 rows at a time on the GPU:
`WH = W @ H`; `T = einsum(q-blocks, H reshaped [ng, G, C])` (one matmul per chunk); `A = <q_g, T_h>`;
`b = <q_g, WH_g>`; then one batched `torch.linalg.solve` over `[rows, ng, ng]`. Codes are recovered as
`round(Q / Sx)` from GPTQ's dequantized output. Guards:

- groups whose codes are all zero ("dead") get 1 on the diagonal and keep their old scale;
- live groups get a ridge of `1e-6 x mean |diag A|`;
- the result is rounded through fp16 (the stored format), and exact zeros become 1e-30.

The pipeline (`--refit`, only for the ternary `ptq1` and `q2_0` tiers; Q3_K's 6-bit sub-scales are left alone):

1. diag(H)-weighted scale search, then batched native GPTQ;
2. refit scales for GPTQ's codes;
3. GPTQ again with the refit scales as its fixed scales;
4. refit again for the new codes, and split the stored group scales back per matrix (gate, up, down).

The IQ2_XXS codebook tier has its own `refit()` in `v41_iq2.py`: one least-squares scale per 32 columns, then stored as
an fp16 super-scale per 256 weights plus 4-bit `ls` per 32. It adds a keep-old guard: per row, the new stored scales
are kept only if they lower `((W - Q) H (W - Q)^T)`, because the least-squares optimum is for unconstrained scales
and an ill-conditioned H can give one block a wild scale that the shared fp16 super-scale then forces onto its
neighbours.

exllamav3 already refits its per-channel scales (`suh`, `svh`) after quantization (`refit_scales`), which is why a
diag-H row rescale (`+rs`) on T16 trellis experts changed nothing. MiaAI-Lab's `post_ldlq_sv` goes one step further for
EXL3: a closed-form Hessian-optimal per-column rescale after LDLQ. Its exl3-fast-quant v1.1.0 release also claims a
2.47x faster bit-exact `quantize_tiles` kernel (~2x end-to-end conversion) and an upstream `argmin_cost` off-by-one
fix.

## Why it fits the hardware and the model

The refit pays where scales are coarse relative to the codes: ternary and 2-bit grids with one fp16 scale per 64 or
128 weights, where a scale that is a few percent off moves every weight in the group. It costs one batched matmul and
one batched small solve per chunk of rows, so on a GPU it is minor next to GPTQ itself. For trellis formats (EXL3, T16)
there are no group scales to speak of and the per-channel ones are already refit, so little is left to gain.

## Results

| Project / test | Before | After | Conditions |
|---|---:|---:|---|
| dsx one-layer test, ternary / Q2_0 error | | -2% / -6% | on top of Hadamard rotation |
| dsx spot test, layer 0 / layer 1 error | 0.0120 / 0.0030 | 0.0105 / 0.0028 (-12% / -7%) | |
| dsx v4 -> v4b, full model | KL 0.382, top-1 74.9%, ppl 10.69 | KL 0.373, top-1 74.4%, ppl 10.68 | Lucebox 1017 eval, 148 GB |
| dsx IQ2_XXS tier, layer 20 held-out error | 0.1463 | 0.1467 | refit lowered fit-token error only |
| q4x exl3-fast-quant post_ldlq_sv, proxy error | | -0.01% to -0.03% | mul1 tiles at K=5,6, proxy ~0.00016 |

v4b was measured with newer prefill code, under which v4 scores 0.3816, so the clean delta is 0.3816 -> 0.373. Top-1
fell half a point while KL improved. v4b was dsx's best own scalar quant before the project switched to Unsloth's
experts (dsx-ud) and then T16, which is why the technique is marked superseded.

## Tradeoffs and pitfalls

- The refit fits the calibration tokens more tightly, so it inherits the full-Hessian transfer problem: on the
  codebook tier it lowered fit-token error and left held-out error flat, and dsx turned it off there by default.
- The first Python version was too slow and was parked until it became batched GPU code.
- Extra quant time: v4b took about 3 h on the test machine.
- Only refit what has free scales; dsx skips Q3_K, and on EXL3 / T16 exllamav3's own refit already covers it.
- The least-squares solution ignores the storage constraints (fp16, shared super-scales, 4-bit sub-scales); round
  to the stored form and compare row error before accepting it.
- When checking an upstream "quantizer fix", verify your tree first: q4x's exllamav3 source already had the
  `argmin_cost` off-by-one fix that exl3-fast-quant advertised.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [MiaAI-Lab/exl3-fast-quant](<https://github.com/MiaAI-Lab/exl3-fast-quant.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [Post by @MiaAI_lab](<https://x.com/MiaAI_lab/status/2128386084098711808>)

## Related techniques

- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<./gptq-error-feedback-on-iq-codebooks.md>)
- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<../quant-weights/two-bit-hadamard-scalar-ls-refit.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Fast dense fractional-K Viterbi kernel for trellis quantization](<./fast-fractional-k-trellis-viterbi-kernel.md>)

<!-- END GENERATED REFERENCES -->
