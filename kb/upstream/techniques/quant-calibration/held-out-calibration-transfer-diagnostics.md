---
id: held-out-calibration-transfer-diagnostics
name: Held-out calibration transfer and output-shrink diagnostics
category: quant-calibration
secondary_categories:
  - methodology
summary: Score sampled experts' quantization error on calibration held-out tokens and on the eval
  set's own tokens (routed through the reference model), report the eval/calib ratio, the output
  shrink <y_hat, y>/<y, y> and the bias share, and use that per-stage breakdown to find which part
  of a quant pipeline loses quality before spending a full-model KL run.
hardware:
  - H100 and RTX PRO 6000 (rented pods); the analysis runs on any GPU that holds one layer's dumped
    experts
hardware_features: []
model_features:
  - MoE experts that each see only ~5K calibration tokens
  - SwiGLU experts with routing weights
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - hessian-damping-ldlq-calibration-transfer
  - mse-shrinkage-output-gain-correction
  - disjoint-calibration-heldout-corpora
  - hadamard-rotation-defeats-importance-weighting
  - gptq-error-feedback-on-iq-codebooks
  - teacher-logit-kl-quality-gate
  - cross-layer-expert-tier-allocation-error-per-byte
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: showed dsx's scalar experts lose 1.2-1.7x from calibration to Lucebox text (whole
      allocations up to 2.9x) and shrink outputs to 0.65-0.81, while Unsloth's lose 0.99-1.14x and
      shrink 0.92-0.99; led to damped LDLQ and output-gain correction in T16
lineage:
  origin: Original to dsx (V2 agent and the coordinating DeepSeek Quant session, 2026-10-20/21),
    prompted by the project team asking what Unsloth documents about its process and how it differs.
    Unsloth's UD-IQ1_M experts and published imatrix were the comparison target.
  credit:
    - dsx
    - Unsloth (Daniel Han, Michael Han; comparison experts and imatrix)
    - Lucebox (eval token set)
  confidence: high
  source_urls:
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/imatrix_unsloth.gguf_file
    - https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
    - https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs
    - https://unsloth.ai/docs/models/deepseek-v4
---

## What it does

End-to-end KL against the teacher says how good a quant is but not where it lost quality. This diagnostic opens the
pipeline at the expert level. For a sample of experts (every 8th expert of layers 5, 20, 32 and 39 in dsx), it dumps
the weights, the per-expert Hessians and the routed inputs from two token sets: the calibration corpus's held-out
sequences, and the evaluation set's own tokens pushed through the reference model. Every quantizer variant is then
scored on both sets with the same metrics. The ratio eval/calib tells you whether a method transfers; the shrink
ratio tells you whether its errors are noise or a systematic bias.

## How it works

**Dumps.** A forward-only calibration chain with screening off (`V41_SCREEN_TIERS="" V41_SCREEN_IQ2=0`) and
`V41_DUMP=... V41_DUMP_LAYER=5,20,32,39` writes, per sampled expert, `W1, W3, W2`, `H1` (input Hessian), `H2`
(Hessian of the down projection's input), the SwiGLU clamp limit, and the held-out inputs and routing gates. A second
chain over Lucebox's 8 x 1,024 eval tokens (`v41_calib.py prep-ids heldout.i32 --rows 8`) dumps the same experts'
routed inputs from that text. A third chain over the corpus's web sequences only gives web-only Hessians.

**Metrics**, per expert and token set, with `y` the reference expert output (gate weight included) and `y_hat` the
quantized one:

- token-weighted mean relative error, and `E_L = sum ||y_hat - y||^2 / sum ||y||^2`;
- eval/calib ratio of both;
- shrink `<y_hat, y> / <y, y>` (below 1 means outputs are systematically too small);
- bias share: the fraction of error energy that is a constant offset, `n * ||mean(e)||^2 / sum ||e||^2`, and
  `cos(mean e, mean y)`, which shows whether the error points against the expert's mean output.

**Scripts** (`quant/experiments/ud_diag`): `eval2.py` scores dsx tiers (rotated + refit), IQ2_XXS, the v5 / v7
allocations and UD's dequantized experts on both sets; `eval3.py` breaks the pipeline down (RTN, diag-H, GPTQ, GPTQ
damp 10, production); `eval4.py` compares all-domain vs web-only Hessians; `repro.py` runs ggml's own quantizers via
ctypes on `libggml-base.so` with UD's per-tensor layout and either imatrix; `cmpbytes.py` compares UD's raw IQ2_XXS
blocks with stock ggml's on the same weights; `wspace.py` compares weight-space error. The T16 version of the same
test is `quant/t16/q_eval.py` with Hessian modes (`full`, `dampX`, `diag`, `eye`).

## Why it fits the hardware and the model

A full DeepSeek V4.1 requant takes hours and a KL eval needs the whole model loaded; one layer's sampled experts fit
on a single rented GPU and a variant scores in minutes (the T16 transfer sweep took 2.51 h and about $6.25 on one RTX
PRO 6000 for dozens of variants). The MoE property that makes the diagnostic necessary is token starvation: each
routed expert sees a few thousand calibration tokens, enough to fit a 5,120-wide Hessian's noise, so per-expert
overfitting is likely and is invisible in a same-pool held-out split.

## Results

Token-weighted relative output error, calibration held-out -> Lucebox text (FINDINGS section 7):

| Layer | dsx Q2_0, rotated + refit (2.25 bpw) | dsx ternary (1.75) | UD-IQ1_M's experts |
|---:|---|---|---|
| 5 | 0.092 -> 0.153 | 0.141 -> 0.232 | 0.174 -> 0.198 (1.73 bpw) |
| 20 | 0.157 -> 0.232 | 0.235 -> 0.345 | 0.156 -> 0.154 (2.23 bpw) |
| 32 | 0.231 -> 0.281 | 0.341 -> 0.414 | 0.258 -> 0.261 (2.15 bpw) |
| 39 | 0.102 -> 0.161 | 0.153 -> 0.239 | 0.129 -> 0.146 (2.31 bpw) |

What the breakdown showed:

- dsx's experts lose 1.2-1.7x from calibration to general text (whole allocations up to 2.9x); UD's lose 0.99-1.14x
  and beat dsx's on Lucebox text at equal bits.
- dsx's outputs shrink: 0.65-0.81 at 2 bits (0.93-0.95 at Q3_K), against 0.92-0.99 for UD's, and the error points
  against the expert's mean output.
- Rounding without error feedback (RTN) transfers perfectly but is poor and halves the outputs (ternary shrink 0.49).
  GPTQ roughly halves calibration error, and about a third of that gain survives on Lucebox text. Damping 10x
  transfers a little better at the same Lucebox error. Web-only Hessians change error by less than 2%.
- Correcting the shrink at run time helps only partly: a quarter-power gain took KL 0.373 -> 0.365; the full 1/s
  made it worse, 0.384 (restoring magnitude amplifies the noise).
- ggml's stock quantizers with UD's exact layout and either dsx's or Unsloth's published imatrix score 9-33% worse
  than UD on Lucebox text, about dsx's level. Their IQ2_XXS blocks share only 6% of the fp16 scales and 71% of the
  grid indices with UD's, and UD's weight-space error is slightly larger than stock ggml's (L32 gate 0.131 vs 0.124):
  UD optimizes something other than weight error.
- Loading UD's actual experts into dsx with dsx's dense half gave KL 0.2703 / top-1 79.0% / ppl 10.13, better than UD
  in llama.cpp (0.275 / 78.8%), and became the dsx-ud build.

Why dsx overfit and Unsloth did not (V2 session analysis, 2026-10-21). Each dsx expert's 5120 x 5120 GPTQ Hessian
(~26M entries) was fit from only a few thousand tokens (~5K per expert across 384 experts), while an imatrix holds
~5K diagonal numbers per expert, which generalize. The two pipelines side by side:

| | Unsloth / llama.cpp | dsx (before dsx-ud) |
|---|---|---|
| Importance | imatrix, one importance per input column | full-Hessian GPTQ + rotation + refit |
| Rounding | weighted codebook search, no error compensation | GPTQ error feedback |
| Calibration text | 0.3-1.5M+ diverse tokens | 327K tokens, mostly agent/reasoning |
| Formats | separate formats for gate/up vs down | one format per expert |

V2 also found that scalar formats rounded the llama.cpp way have 2x Unsloth's error (0.386 vs 0.198 in layer 5), so
the codebook formats themselves carry much of the quality. The outcome was abandoning dsx's own expert quantizer for
Unsloth's experts (the dsx-ud build). The fix for the split: hold out by document or session, not by sequence, and
measure expert error on a disjoint domain.

The same test on trellis experts (T16 and EXL3 mul1) found 1.6-2.4x eval/calib growth with full-Hessian LDLQ, which
damping then fixed; see [hessian-damping-ldlq-calibration-transfer](<./hessian-damping-ldlq-calibration-transfer.md>).

## Tradeoffs and pitfalls

- Held-out rows from the same pools as the fit rows do not predict general-text error. dsx's `is_eval` rows came in
  runs of 3-13 consecutive sequences; the coordinating session suspected they shared documents with fit rows. The
  check found they share no documents but do come from the same pools, and they were still optimistic. Every
  screening error, allocation and A/B dsx had run before used those optimistic numbers.
- Score on the evaluation set's own tokens (through the reference model), or on a truly disjoint domain, not only on
  calibration held-out.
- Per-expert error is a proxy: confirm with full-model KL. The shrink bias only became visible as a problem in the
  full model.
- A web-only Hessian control is cheap and rules out "wrong calibration domain" as the explanation; in dsx it ruled it
  out (< 2%), which pointed at Hessian starvation instead.
- Unsloth's process cannot be reproduced from stock llama.cpp plus their published imatrix; treat UD experts as a
  black-box reference.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>) — [Citation 1](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>), [Citation 2](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/imatrix_unsloth.gguf_file>)
- [Unsloth Dynamic 3.0 GGUFs | Unsloth Documentation](<https://unsloth.ai/docs/basics/dynamic-3.0-ggufs>) — [Citation 1](<https://unsloth.ai/docs/basics/dynamic-3.0-ggufs>), [Citation 2](<https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs>)
- [DeepSeek-V4: How to Run Locally | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4>)

## Related techniques

- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<./disjoint-calibration-heldout-corpora.md>)
- [Hadamard rotation flattens diag(H), defeating imatrix importance](<./hadamard-rotation-defeats-importance-weighting.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<./gptq-error-feedback-on-iq-codebooks.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)

<!-- END GENERATED REFERENCES -->
