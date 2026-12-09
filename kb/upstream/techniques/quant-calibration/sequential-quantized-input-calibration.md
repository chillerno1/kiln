---
id: sequential-quantized-input-calibration
name: Sequential calibration on the already-quantized model
category: quant-calibration
secondary_categories: []
summary: Collect each layer's Hessians from the outputs of the earlier, already-quantized layers
  instead of the teacher's, so later layers are fit on the inputs the quantized model will actually
  produce and can compensate upstream rounding.
hardware:
  - any CUDA GPU
  - 2x RTX 3090 + 128 GB (Maya-XS v2 target)
hardware_features: []
model_features:
  - deep MoE stacks where per-layer error accumulates
  - few calibration tokens per expert
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - layer-streamed-calibration-forward
  - multi-pod-layer-block-quantization
  - held-out-calibration-transfer-diagnostics
  - hessian-damping-ldlq-calibration-transfer
  - requant-from-published-lowbit-double-rounding
  - resumable-layer-cache-quant-pipeline
  - per-expert-gptq-routing-weighted-down-hessian
  - batched-cuda-gptq-many-experts
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: Used in the v2-v5 GGUF builds, never A/B'd against teacher propagation; the T16 pipeline
      (teacher propagation) still has a 1.6-2.4x calibration-to-eval error gap and sequential
      calibration for it is untested
  - project: other:project-maya
    status: default
    date: 2026-11-02
    result: "Maya 178 GB: KL 0.195 on the Lucebox eval (dsx T16 v1: 0.196); Maya-XS v2 115 GB with a
      quant-matched 4.3 GB drafter"
lineage:
  origin: Sequential layer-by-layer quantization with quantized inputs is how GPTQ (Frantar et al.,
    IST Austria) runs its reference pipeline; in our sources the explicit pointer is Project Maya
    (peasantsmith / mw00), and dsx's v41 quant pass, derived from Xolotl's tools, already
    implemented it as --propagate quant.
  credit:
    - Frantar
    - Ashkboos
    - Hoefler
    - Alistarh (GPTQ)
    - peasantsmith / mw00 (Project Maya)
    - Niko1221 and the Strata contributors (Xolotl tools)
    - the project team + dsx agent sessions
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/mw00/project-maya
    - https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
---

## What it does

Hessian-based quantizers (GPTQ, LDLQ in EXL3/QTIP) fit each matrix to minimize error on its own inputs, weighted by
the input Hessian `H = sum x^T x`. The question is which inputs. With teacher propagation, layer L's inputs come from
the full-precision model, so every layer is fit as if everything upstream were exact. At inference the quantized
layers 0..L-1 have already distorted the activations, so layer L sees inputs it was never fit to.

Sequential calibration propagates the quantized model instead. Layers are processed in order. Layer L is quantized,
then the calibration tokens are pushed through the quantized layer L, and those outputs become layer L+1's
calibration inputs and the source of its Hessians. Each later layer is fit on the activations the deployed model
will really produce, so its rounding can partly compensate for upstream error.

## How it works

dsx's implementation lives in `quant/v41/v41_quant.py`, a second layer-by-layer chain through DeepSeek's reference
`model.py` that reuses `v41_calib.py`'s layer loop with an expert hook:

1. `v41_quant.py init --qwork DIR` links tokens and metadata from the calibration work dir and writes the layer-0
   inputs (`h/L00`, `pre/L00`).
2. `v41_quant.py layer L --map alloc.json` loads layer L, runs the attention part, routes the tokens, and for each
   routed expert collects the tokens routed to it. GPTQ (static diag(H)-weighted scales, damp 1.0) quantizes gate+up
   against the expert's input Hessian and down against the Hessian of the clamped SwiGLU output times the routing
   weight, fit on the FIT sequences only.
3. With `--propagate quant` (the default) the hook returns the quantized expert's output, computed chunk by chunk
   straight into the output dtype, and that output replaces the teacher's in the layer's MoE sum. With
   `--propagate teacher` it returns the FP4 teacher output, as the screening run does.
4. The layer's output hidden states are written to disk (`h/L{L+1}`) and become the next layer's inputs. A layer is
   done when its `DIR/q/LNN.json` exists, so the chain resumes at any layer.

Held-out sequences stay held out throughout: errors on them (`q_err` against the teacher expert output) are
recorded but never used in the fit, so the head gate's eval split remains an honest comparison of a mixed tier map
against an all-Q2_0 control run in another work dir. Dense weights (attention, shared expert) stay at the source FP8
during this pass. Only routed experts are quantized, so in dsx's case the quantized-input effect comes entirely from
upstream experts.

Project Maya describes the same procedure for its DeepSeek-V4.1-Flash quants: each expert is rounded GPTQ-style
against its own inputs, and layers are calibrated in sequence on the already-quantized model, on about 400 chat and
agent sequences.

## Why it fits the hardware and the model

The idea targets error accumulation. DeepSeek-V4.1-Flash has 40 layers of 384 routed experts each and is quantized to
1.5-3.4 bits per expert weight, so upstream activations differ noticeably from the teacher's by the late layers. The
second problem is calibration transfer. dsx's T16 trellis experts lose 1.6-2.4x going from calibration tokens to eval
tokens (for example, layer 5 at K=2: relative output error 0.051 on calibration tokens, 0.106 on Lucebox eval
tokens), while Unsloth UD-IQ1_M's experts lose only 1.0-1.2x. That gap is larger than any codebook difference dsx
measured, and fitting on the activations the quantized model actually produces is one way to narrow it.

It conflicts with parallelism. Sequential calibration forces layer L+1's Hessians to wait for layer L's
quantization, so the forward chain and the quantizers cannot overlap. dsx's T16 pod pipeline deliberately uses teacher
propagation for that reason: GPU 0 runs the forward chain and dumps every expert's weights and Hessians (about 75 GB
per layer) while 21 workers on GPUs 1-7 quantize experts as they appear. [multi-pod-layer-block-quantization](<./multi-pod-layer-block-quantization.md>) makes
the same choice across pods. q4x and q38x also propagate the teacher (q38x pushes the BF16 states through each layer
with the original weights). On a single GPU, where nothing would overlap anyway, sequential costs little extra: one
quantized forward per layer instead of a teacher forward.

## Results

| Pipeline | Propagation | Measured |
|---|---|---|
| dsx v41 scalar-tier GGUF chain (v2-v5 builds, `ptq1`/`iq2xxs`/`q2_0`/`q3_k` experts) | quantized (default `--propagate quant`) | Builds shipped this way; no A/B against `--propagate teacher` was found |
| dsx T16 trellis pipeline (`t16_full.sh`, `t16_worker.py`) | teacher | Full model KL 0.196 on Lucebox eval; 1.6-2.4x calibration-to-eval gap on experts |
| Project Maya (GPTQ-style IQ2_XXS/IQ3_XXS, 178 GB) | quantized | KL 0.195 on the Lucebox eval |
| Maya-XS v2 (IQ1_S experts, ~1.6 bpw, 115 GB) | quantized | 87.5% top-1 on Maya's own eval (not comparable to Lucebox); a user reported ~50 tok/s on 2x3090 + 128 GB, Maya's own table lists Maya-S at 33 tok/s on 2x3090 |

Maya at 178 GB and T16 v1 reach about the same Lucebox KL (0.195 vs 0.196), which says nothing direct about the
calibration mode, since the formats, bit widths and sizes differ. The survey's proposed experiment for T16 is to
run the same T16 layout with a sequential chain and compare held-out expert error and full-model KL against v1.

## Tradeoffs and pitfalls

- **Serial dependence.** Layer L+1 cannot start until layer L's experts are quantized. This removes the producer and
  consumer overlap that dsx's T16 pod pipeline and multi-pod block quantization rely on, and lengthens wall time on
  multi-GPU setups.
- **Resume needs stored activations.** With teacher propagation a restart can rebuild layer L's inputs from the
  original weights. With quantized propagation it has to replay the quantized layers bit-exactly or load stored
  activations; dsx stores `h/LNN.bin` per layer for this reason.
- **Screening and final quantization must not mix modes silently.** dsx's screening run (per-tier error stats used by
  the allocator) uses teacher propagation, since "the chain's propagated activations do not depend on the tiers", and
  the final quant uses quantized propagation. The allocator's error estimates therefore come from teacher inputs while
  the final fit sees quantized inputs; that is a deliberate approximation.
- **Memory.** A hot expert's full fp32 output for all its tokens (layer 7: 1.88 GiB) OOM'd; computing the quantized
  output chunk by chunk directly into the output dtype fixed it.
- **It does not fix overfitting by itself.** Few calibration tokens per expert remain the main cause of the transfer
  gap; strong Hessian damping ([hessian-damping-ldlq-calibration-transfer](<./hessian-damping-ldlq-calibration-transfer.md>)) and more diverse calibration text address
  that directly.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](<https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF>)

## Related techniques

- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Requantizing a published low-bit quant (double rounding) - rejected](<./requant-from-published-lowbit-double-rounding.md>)
- [Resumable per-layer cache in quantize/pack pipelines](<./resumable-layer-cache-quant-pipeline.md>)
- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)

<!-- END GENERATED REFERENCES -->
