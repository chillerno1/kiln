---
id: per-expert-hessians-from-stored-activations
name: Exact per-expert Hessians built on demand from stored activations
category: quant-calibration
secondary_categories:
  - moe
  - offload-memory
summary: Store each layer's calibration MoE inputs, routing indices and per-pick SwiGLU outputs
  once, and form each expert's H1 = X_e^T X_e and H2 = Z_e^T Z_e at quantization time, avoiding 340+
  GiB of dense per-expert covariance files.
hardware:
  - any CUDA GPU (calibration)
  - 2x RTX 3090 (sm_86) for the resulting engine
hardware_features: []
model_features:
  - MoE 512 routed experts top-10 per layer
  - 48 layers
  - hidden 2560
  - expert intermediate 640
  - exact BF16 teacher
models:
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - layer-streamed-calibration-forward
  - per-expert-hessian-shrinkage-to-layer-hessian
  - per-expert-gptq-routing-weighted-down-hessian
  - mtp-layer-identity-hessian-quant
  - disjoint-calibration-heldout-corpora
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: qfn-best (4.17 bpw T16 experts, 64.453 GiB) eval KL 0.0078258 / top-1 98.59% vs BF16 teacher
      from 28,932 calibration tokens
lineage:
  origin: The Hessians are GPTQ's (arXiv 2210.17323); storing activation factors instead of dense
    per-expert covariances is original to qfnx's quant side, written by a Codex agent per QFN_SPEC.
  credit:
    - Elias Frantar et al. (GPTQ)
    - qfnx Codex quant agent
    - the project team
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2210.17323
---

## What it does

Per-expert GPTQ/EXL3 needs one input Hessian per expert matrix. For Qwen3.8-Flash-Next (48 layers x 512 experts =
24,576 experts) dense fp32 Hessians would be `24,576 x (2560^2 + 640^2) x 4 bytes` = ~685 GB, or ~342 GB as upper
triangles, the order of the "340+ GiB" the spec quotes. qfnx stores the factors instead: the activations each Hessian is a sum of
outer products over. With a short calibration set that is far smaller, and each expert's Hessian is still exact.

## How it works

`collect_calib_qfn.py` runs a layer-streamed BF16 teacher pass (FP8 E4M3 sources are decodable with scalar,
per-expert, per-row or per-block scales; ambiguous scale layouts are rejected). A forward pre-hook on each layer's
`mlp.experts` captures, per layer L:

| Tensor | Shape | Meaning |
|---|---|---|
| `x` | [T, 2560] BF16 | MoE input for every token |
| `indices` | [T, 10] I64 | the token's top-10 expert picks |
| `z` | [T, 10, 640] BF16 | each pick's `silu(gate) * up`, the down_proj input |
| `counts` | [512] I64 | tokens per expert |

`z` is computed in the hook expert by expert (`i, j = where(indices == e)`, then `gate, up = linear(x[i],
gate_up_proj[e]).chunk(2)`). At quantization time, for expert e, select the pairs (i, j) with `indices[i, j] == e`:

```
X_e = x[i]            H1[e] = X_e^T X_e      # gate_up Hessian, fp32
Z_e = z[i, j]         H2[e] = Z_e^T Z_e      # down Hessian, fp32
```

then normalize with isotropic shrinkage; unobserved experts use identity. Unlike dsx's down Hessian, `z` carries no
routing-weight factor. The hook is removed after the calibration records, so held-out records still flow through the
teacher (for the held-out `Q4XTEVAL` teacher fixture) without being captured. The same pass also writes router counts
(`expert-rank.json`) and the 40,960-id draft vocabulary.

Size per token is `2560 x 2 + 10 x 640 x 2` = 17,920 bytes plus indices, so 28,932 calibration tokens are about 0.5 GB
per layer and ~25 GB for 48 layers, against ~342 GB of dense triangles.

## Why it fits the hardware and the model

Factor storage wins when `T x (d_in + k x d_ff)` is small next to `E x (d_in^2 + d_ff^2) / 2`, that is, when there are
many experts with wide inputs and the calibration set is short. It also keeps exact information that a dense sum
loses: shrinkage strength, token weighting, or a subset of tokens can be changed at quantization time without
re-running the teacher. The crossover is near 400K calibration tokens for this model (about 18 KB per token per layer x 48
layers reaches the dense triangles' ~342 GB); dsx-scale corpora (1M+ tokens) would favor dense or per-expert streaming accumulation.

## Results

From 28,932 calibration tokens (74 records: code 35, prose 15, math 16, tool 8; held-out 49 records / 21,164 tokens,
disjoint by SHA-256 and capped token-sequence tests) qfnx built `qfn-best.qfnx` at 64.453 GiB (58.916 GiB routed
experts, 4.170 GiB Q8_0 and 1.367 GiB BF16 dense), which scored eval KL 0.0078258 and top-1 98.59% against the BF16
teacher with MTP-1 acceptance 89.16% on 2x RTX 3090 (qfnx `docs/ENGINE_STATUS.md`). There is no A/B against dense
per-expert Hessians; the method is exact by construction, so the comparison would only measure the shrinkage choice.

## Tradeoffs and pitfalls

- Short calibration means rare experts see very few tokens and lean on shrinkage or identity; the MTP weights used
  identity Hessians because the pass does not run the MTP head.
- Production quantization requires the BF16 source; ambiguous FP8 scale layouts are rejected rather than guessed.
- Factor storage grows linearly with tokens; past the crossover, accumulate dense Hessians instead.
- Forming `X_e^T X_e` at quantization time repeats a GEMM per expert; cheap at this size, but budget it if the
  quantizer runs many passes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)

## Related techniques

- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [MTP draft layer quantized with an identity Hessian at higher bits, plus a calibrated draft vocabulary](<./mtp-layer-identity-hessian-quant.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<./disjoint-calibration-heldout-corpora.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)

<!-- END GENERATED REFERENCES -->
