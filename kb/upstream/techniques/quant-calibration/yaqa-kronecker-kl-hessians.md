---
id: yaqa-kronecker-kl-hessians
name: YAQA Kronecker-factored full-model-KL Hessians - infeasible for many experts
category: quant-calibration
secondary_categories: []
summary: YAQA replaces LDLQ's layer-local input Hessian with Kronecker factors of the Hessian of the
  end-to-end KL, which the paper reports cuts KL by about 30% at 2 bits; dsx rejected it because
  fp32 factors for 40 x 384 experts would need several TB and exllamav3's collector skips fused MoE
  experts.
hardware:
  - n/a (rejected before running); dsx quantizes on 8-GPU rented pods and 2x RTX 3090
hardware_features: []
model_features:
  - MoE with 15
  - 360 routed experts (40 layers x 384)
  - few calibration tokens per expert
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - hessian-damping-ldlq-calibration-transfer
  - per-expert-hessian-shrinkage-to-layer-hessian
  - rco-riemannian-bit-allocation-teacher-kl
  - sequential-quantized-input-calibration
  - held-out-calibration-transfer-diagnostics
projects:
  - project: dsx
    status: rejected
    date: 2026-10-21
    result: Not run; literature figure Llama-3.1-70B-Instruct KL 0.497 -> 0.335 at 2 bits; rejected on
      storage (several TB of fp32 factors) and tooling (exllamav3's collector skips fused MoE
      experts)
lineage:
  origin: YAQA paper ('Model-Preserving Adaptive Rounding', Tseng, Sun and De Sa) and code from
    Cornell RelaxML, the group behind QuIP# and QTIP.
  credit:
    - Albert Tseng
    - Sun
    - De Sa (Cornell RelaxML)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2505.22988
    - https://arxiv.org/html/2505.22988v3
    - https://github.com/Cornell-RelaxML/yaqa-quantization
    - https://huggingface.co/relaxml/Llama-3.1-70B-Instruct-2Bit-YAQA-QTIP
---

## What it does

LDLQ, the rounding step inside QTIP and ExLlamaV3's EXL3 (and therefore dsx's T16), quantizes a weight matrix `W` to
minimize the layer-local proxy `tr((W - Q) H (W - Q)^T)`, where `H = E[x x^T]` is the Hessian of the layer's own
output reconstruction error with respect to its inputs. That objective ignores how an error in this layer's outputs
propagates to the model's final distribution. YAQA replaces `H` with an
approximation of the Hessian of the full model's KL divergence against the original model, with respect to this
layer's weights. The quantizer then spends its accuracy on the output directions the final logits are sensitive to.

dsx considered YAQA in October 2026 as the obvious next step for T16's rounding and rejected it for
DeepSeek-V4.1-Flash on cost.

## How it works

The full Hessian of a scalar loss with respect to an `m x n` weight matrix is `mn x mn`, far too large to store. YAQA
approximates it as a Kronecker product of two small factors, roughly `H_full ≈ H_out ⊗ H_in`: an `n x n` factor
built from the layer's inputs (like LDLQ's `H`) and an `m x m` factor built from gradients of the end-to-end KL with
respect to the layer's outputs. Collecting the output factor needs backward passes through the whole model on
calibration text, with the original model's output distribution as the KL target. Rounding then uses both factors in
an LDLQ-style sequential error-feedback quantizer, so error feedback accounts for output sensitivity as well as input
correlation. For exact estimator and rounding details, read the paper.

## Why it fits the hardware and the model

It fits dense models, where the number of matrices is small. It does not fit DeepSeek-V4.1-Flash, for three reasons.

**Storage.** The factors are per matrix, and V4.1-Flash has 15,360 routed experts, each with gate, up and down
matrices. With hidden size 5120 and expert width 2304, one matrix's two fp32 factors are about
`(5120^2 + 2304^2) * 4 B ≈ 126 MB`, so three matrices per expert come to about 380 MB and the whole expert set to
about 5.8 TB (about 4.2 TB if gate and up share their input factor). This arithmetic is ours; dsx's doc states
"several TB". For comparison, LDLQ's input Hessians alone are about 126 MB per expert, and dsx's T16 pipeline already
streams about 75 GB of weights plus Hessians per layer through NVMe with backpressure to handle them. YAQA would
double or triple those bytes and add the cost of the backward passes.

**Tooling.** exllamav3's Hessian collector, which dsx's T16 patch builds on, skips fused MoE experts, so the output
factors would need a new collector written against DeepSeek's reference `model.py`. YAQA's own code needed two
8 x 80 GB nodes to collect Hessians for a 70B dense model.

**Statistics.** Each routed expert sees only a few thousand calibration tokens. dsx's main remaining loss is already
overfitting to those tokens: T16 experts lose 1.6-2.4x from calibration to eval tokens. A second, gradient-based
factor estimated from the same few tokens per expert is likely to be noisier still. This is our inference, not
something dsx measured.

## Results

dsx measured nothing. The literature figure it recorded is the paper's: on Llama-3.1-70B-Instruct at 2 bits, YAQA
lowered KL to the original model from 0.497 to 0.335, about 30% lower than LDLQ's layer-local objective.

The same section of `docs/t16.md` ranked where T16's quality could still improve without changing the format, and
YAQA was the rounding item. The other two items were bit allocation (RCO, Q-Palette's ILP; dsx v2's tier selection by
output error per byte had already moved KL from 0.462 to 0.395 for UD types) and calibration coverage (the
1.6-2.4x transfer gap). Both of those were pursued instead; see [rco-riemannian-bit-allocation-teacher-kl](<./rco-riemannian-bit-allocation-teacher-kl.md>) and
[hessian-damping-ldlq-calibration-transfer](<./hessian-damping-ldlq-calibration-transfer.md>).

## Tradeoffs and pitfalls

- The factor storage scales with the number of matrices, not parameters, so the cost is worst for fine-grained MoE
  models with hundreds of experts per layer. For a dense 27-35B model it may be affordable; q38x (Qwen3.8-27B, dense)
  would be the natural place in our projects to try it.
- Collecting output factors needs full-model backward passes with the teacher distribution, which for a model that
  only fits in RAM layer by layer means a layer-streamed backward pass as well as a forward one.
- Few tokens per expert make any per-expert curvature estimate noisy; shrinkage toward a layer-shared factor (as q4x
  does for input Hessians, [per-expert-hessian-shrinkage-to-layer-hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)) would likely be needed.
- The 30% figure is for a dense 70B model at 2 bits with the paper's calibration budget; it does not transfer
  directly to 1.5-2.5 bit MoE experts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Model-Preserving Adaptive Rounding](<https://arxiv.org/abs/2505.22988>) — [Citation 1](<https://arxiv.org/abs/2505.22988>), [Citation 2](<https://arxiv.org/html/2505.22988v3>)
- [Cornell-RelaxML/yaqa-quantization](<https://github.com/Cornell-RelaxML/yaqa-quantization>)
- [relaxml/Llama-3.1-70B-Instruct-2Bit-YAQA-QTIP](<https://huggingface.co/relaxml/Llama-3.1-70B-Instruct-2Bit-YAQA-QTIP>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<./rco-riemannian-bit-allocation-teacher-kl.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)

<!-- END GENERATED REFERENCES -->
