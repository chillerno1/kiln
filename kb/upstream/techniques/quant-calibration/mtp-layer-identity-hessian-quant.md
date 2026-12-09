---
id: mtp-layer-identity-hessian-quant
name: MTP draft layer quantized with an identity Hessian at higher bits, plus a calibrated draft
  vocabulary
category: quant-calibration
secondary_categories:
  - speculative
  - quant-weights
summary: When the calibration pass never runs the native MTP head, quantize mtp.fc and mtp.layers.0
  with an identity Hessian (plain trellis rounding, no error feedback) at 5 bpw with 6 bits for
  k_proj, v_proj and down_proj, and export a 40,960-id draft vocabulary chosen by measured teacher
  probability mass for a truncated draft lm_head.
hardware:
  - 2x RTX 3090 (sm_86)
hardware_features:
  - EXL3 trellis tiles (exllamav3 quantize_exl3_batch)
model_features:
  - native MTP head (mtp.fc + one decoder layer)
  - large vocab (248, 320 in Qwen3.8-Flash-Next)
models:
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen3.8-Flash-Next (qfnx, same rule)
bottleneck: quality
related:
  - per-expert-hessians-from-stored-activations
  - quantized-draft-model
  - mtp-head-expert-placement
  - exl3-qtip-trellis-quant
  - layer-streamed-calibration-forward
  - lm-head-embedding-requant
projects:
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (no isolated MTP-quant acceptance or KL number)
lineage:
  origin: "Original to the project's projects: the identity-Hessian MTP pass and draft-vocab export
    were written by the project's agent sessions in q38x, carrying over the same rule from qfnx
    (QFN_SPEC: MTP has no measured Hessians and uses identity) and patterns from q4x and dsx. The
    trellis quantizer is exllamav3's."
  credit:
    - the project team and Claude/Codex agent sessions (q38x, qfnx)
    - turboderp (exllamav3)
  confidence: medium
  source_urls:
    - https://github.com/turboderp-org/exllamav3
---

## What it does

A model with a native multi-token-prediction (MTP) head ships one extra decoder layer (`mtp.layers.0`) plus a fusion
projection (`mtp.fc`) used only for drafting. A calibration pass that runs the main model forward never exercises
those weights, so there are no input activations to build a GPTQ/LDLQ Hessian from. Rather than build a separate MTP
calibration pass, q38x quantizes the MTP weights with an identity Hessian and compensates by giving them more bits than
the main body. It also writes the draft head's truncated vocabulary as a list of token ids picked from calibration.

## How it works

In `quantize_q38_trellis.py`, after the main layers, an MTP pass quantizes eight matrices (`mtp.fc.weight` and the
layer's q/k/v/o and gate/up/down projections) through the same `quantize_exl3_batch` call as the body, passing `H =
None`. The wrapper turns that into `torch.eye(K)`; with an identity Hessian LDLQ has no off-diagonal curvature to feed
errors forward, so the result is plain Hadamard-rotated trellis rounding of each matrix. Widths: 6 bpw for `k_proj`,
`v_proj` and `down_proj`, 5 bpw for the rest; `sigma_reg` is the body's (default 0.025); seeds are `9000 + mi` so MTP
tiles are reproducible and never collide with body seeds (`1000 + l*16 + mi`). Tiles go to `mtp_k5.safetensors` via a
`.tmp` file and `os.replace`, so a crash never leaves a half-written file, and the pack step merges them by key.

At pack time the optional draft vocab (`draft_vocab_pt`, a tensor or `{"ids": [...]}`) is exported as
`draft_vocab_ids.json` beside the output. qfnx's spec defines that file as a plain ascending list of 40,960 distinct
original token ids, selected by measured full-vocabulary teacher probability mass on calibration plus the tokenizer's
special ids. The engine's draft lm_head then multiplies only those rows, which is far cheaper than the full vocabulary
(248,320 ids in Qwen3.8-Flash-Next).

## Why it fits the hardware and the model

The MTP layer is one layer out of dozens, so a bit or so more on it costs a few hundred MB at most, and it is cheaper
than writing and running a second calibration forward that feeds the MTP head the main model's hidden states. The
draft only has to agree with the target often enough to be accepted; small quality loss shows up as a lower acceptance
rate, not wrong output, because the target verifies every token. That makes an uncalibrated but higher-bit quant a
reasonable default. The extra bits on k/v and down follow the same per-role sensitivity the body uses.

## Results

There is no isolated measurement of what the identity Hessian costs. The nearest data point is qfnx, which applies the
same identity-Hessian rule to its MTP weights: its 4.17 bpw build reached eval KL 0.0078258 and top-1 98.59% against
the BF16 teacher with MTP-1 acceptance 89.16% on 2x RTX 3090 (qfnx `docs/ENGINE_STATUS.md`). That shows the rule is
not crippling, but nobody compared it against a calibrated MTP quant.

## Tradeoffs and pitfalls

- Untested against the alternative. The right check is MTP acceptance rate (or draft-vs-teacher KL on the MTP
  output) with identity vs calibrated Hessians at equal bits.
- Identity Hessian means no error feedback; at low bit widths that loses most of what GPTQ/LDLQ buys, which is why the
  widths are raised to 5-6 bpw. Do not apply the rule at 2-3 bpw.
- A truncated draft vocabulary chosen on one corpus can miss tokens another workload needs (code identifiers,
  multilingual text); the draft just never proposes them, which lowers acceptance there.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [Exact per-expert Hessians built on demand from stored activations](<./per-expert-hessians-from-stored-activations.md>)
- [Quantizing the draft model (INT8, INT4 and codebook drafters)](<../quant-weights/quantized-draft-model.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Output head and embedding requantization at load](<../quant-weights/lm-head-embedding-requant.md>)

<!-- END GENERATED REFERENCES -->
