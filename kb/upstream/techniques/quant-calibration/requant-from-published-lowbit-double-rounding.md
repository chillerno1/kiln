---
id: requant-from-published-lowbit-double-rounding
name: Requantizing a published low-bit quant (double rounding) - rejected
category: quant-calibration
secondary_categories:
  - methodology
summary: Quantizing your format from someone else's low-bit release instead of the original weights
  stacks a second rounding on the first and roughly doubled expert-output error in dsx's pilot, so
  always quantize from the teacher weights and borrow only data and ideas from published quants.
hardware:
  - 2x RTX 3090 (sm_86) + 128 GB host RAM
hardware_features: []
model_features:
  - MoE 384 routed experts per layer
  - routed experts shipped as FP4 in the checkpoint
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - gsq-rco-scalar-grid-quants
  - hotness-split-native-mxfp4-cold-requant
  - sequential-quantized-input-calibration
  - teacher-logit-kl-quality-gate
  - cross-layer-expert-tier-allocation-error-per-byte
  - mse-shrinkage-output-gain-correction
  - hybrid-gguf-mixed-tensor-recipes
  - t16-trellis-codebook
projects:
  - project: dsx
    status: rejected
    date: 2026-10-26
    result: "GSQ-RCO IQ1_M -> T16 roundtrip: relative expert-output error 0.374 (GSQ alone) and 0.235
      (T16 from BF16) became 0.522 (roundtrip), layer 5 expert 0; full model on Lucebox eval T16 KL
      0.196 vs GSQ-RCO 0.323"
  - project: dsx
    status: default
    date: 2026-12-03
    result: No public V4.1-Flash quant uses QAT or error correction; requantizing any of them would not
      lower T16 error at the same size and speed
lineage:
  origin: The experiment and the rule are dsx's own (Codex session on 2026-10-26, survey doc on
    2026-12-03); the source quant is ISTA-DASLab's GSQ-RCO GGUF release. That stacked rounding adds
    error is general quantization knowledge, not a claim from a specific paper.
  credit:
    - ISTA-DASLab (GSQ-RCO release)
    - the project team + dsx agent sessions (pilot and survey)
    - release authors listed in docs/published-quants.md
  confidence: high
  source_urls:
    - https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
    - https://huggingface.co/KeinNiemand/DeepSeek-V4-Flash-0731-IK_GGUF
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4
    - https://huggingface.co/amd/DeepSeek-V4.1-Flash-Quark-MXFP4
    - https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw
    - https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix
    - https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw
    - https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-GRAFT-3bpw
    - https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits
    - https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit
    - https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound
    - https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4
    - https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
    - https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

When a strong low-bit quant of a model already exists on Hugging Face, it is tempting to convert it into your own
format instead of quantizing from the original checkpoint. The published quant may have used better calibration
data or a cleverer allocator, and its bytes are already small. dsx tested this on DeepSeek-V4.1-Flash-1017 by
converting ISTA-DASLab's GSQ-RCO experts into dsx's T16 trellis format, and the result was clearly worse than
quantizing T16 straight from the teacher weights. The page records that negative result and the rule dsx took from
it: start from the model's own weights (for V4.1, DeepSeek's FP8 dense and FP4 expert weights). A published quant
can only add value if it carries information the original weights lack, which means quantization-aware training,
fine-tuned error correction (PV-tuning, AQLM fine-tunes, LoRA error compensation) or better calibration data. The
December 2026 survey found none of the public V4.1-Flash releases had the first two.

## How it works

The pilot (`the test machine:[local path]`) is read-only and scores single experts, not the whole model:

1. Pick experts 0, 40 and 88 of layers 5 and 20 before scoring. In the GSQ-RCO GGUF these are GGML type 29
   (IQ1_M) for gate, up and down.
2. Dequantize the GSQ-RCO expert to float and quantize that tensor into T16 (codebook `0x3A2F`, column-major
   tile order, `sigma_reg=2`, seed 1) at T16's layout rates 1.5 / 1.5 / 2 bits for gate / up / down. This is the
   "roundtrip" weight.
3. Separately quantize the BF16 teacher expert directly into T16 with the same settings ("direct").
4. Run saved held-out activations from dsx's `v41_calib` teacher dumps through four versions of the expert
   (teacher, GSQ, direct T16, roundtrip T16) and report relative output error, `||f(x;W) - f(x;Q)||^2 / ||f(x;W)||^2`,
   for each pair. The scores use the quantizer's f32 effective weights, before fp16 packed-scale rounding.
5. Repeat at 2.5 / 2.5 / 2.5 bits (`pilot-2p5.log`) to see whether giving T16 more bits rescues the roundtrip.

Then confirm at model level: run the full GSQ-RCO model and the full T16 model through dsx's Lucebox eval
(8 sequences, 8,184 scored tokens, top-256 KL against the FP8 model).

The survey half of the technique is a checklist for each published quant: does it carry trained corrections, is
its calibration data or per-tensor allocation published, and is its quality measured on an eval you can reproduce?
Anything that passes is borrowed as data or as an idea. The bytes themselves are not reused.

## Why it fits the hardware and the model

Nothing here is hardware-specific. The model property that matters is that DeepSeek ships V4.1-Flash's routed
experts in FP4, so "the original weights" are already low-bit and are themselves the teacher. dsx's MI325X build
requantizes its coldest experts from those FP4 values into a 3-bit codebook (see
[hotness-split-native-mxfp4-cold-requant](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)), and that is not double rounding in the sense of this page, because the
FP4 checkpoint is the reference that every eval compares against. The rule targets a third party's lossy copy of
the teacher.

The mechanism behind the failure shows in the pilot's `roundtrip_vs_gsq` column. T16 adds its normal error on top
of whatever error the source already has. For layer 20 expert 0, T16's error against the GSQ weights (0.107) is
about the same as its error against the teacher (0.105), and the roundtrip error against the teacher (0.406) is
larger than either alone. The two error terms add, and higher target precision cannot remove the first one: at 2.5
bits the roundtrip still sits above GSQ's own error, while direct T16 drops to 0.074.

## Results

Relative expert-output error against the BF16 teacher on held-out activations (dsx pilot, 2026-10-26, run on the test machine
with 2x RTX 3090):

| Layer / expert | GSQ-RCO IQ1_M | Direct T16 (1.5/1.5/2) | Roundtrip GSQ -> T16 (1.5/1.5/2) | Direct T16 (2.5) | Roundtrip (2.5) |
|---|---:|---:|---:|---:|---:|
| L5 e0 | 0.374 | 0.235 | 0.522 | 0.082 | 0.424 |
| L5 e40 | 0.239 | 0.140 | 0.340 | 0.048 | 0.275 |
| L5 e88 | 0.179 | 0.115 | 0.273 | 0.038 | 0.213 |
| L20 e0 | 0.345 | 0.105 | 0.406 | 0.074 | 0.403 |
| L20 e40 | 0.290 | 0.087 | 0.361 | 0.061 | 0.341 |
| L20 e88 | 0.314 | 0.103 | 0.382 | 0.069 | 0.361 |

At T16's normal rates the roundtrip roughly doubles the direct error in layer 5 (0.235 -> 0.522 for expert 0) and
roughly quadruples it in layer 20 (0.105 -> 0.406). Applying T16's published gate/up output gain of 1.13 does not
change the picture (layer 5 expert 0: 0.280 direct with gain, 0.558 roundtrip with gain).

At model level on the Lucebox eval (8,184 tokens), T16 v1 scored top-256 KL 0.195973, top-1 agreement 80.9% and
perplexity 9.54 (`t16.log`), while GSQ-RCO run natively scored KL 0.322832, top-1 76.6% and perplexity 10.39
(`gsq.log`). The source quant was already worse than T16, so there was nothing to gain from it.

The December 2026 survey of public V4.1-Flash quants (`docs/published-quants.md`) recorded each release's method
and quality, and concluded that requantizing any of them would not lower T16's error at the same size and speed.
It listed four borrowable ideas that need no format change:

| Idea | From | What dsx would do with it |
|---|---|---|
| Independent eval with full-vocabulary FP32 teacher logits (512 x 2,048 and 128 x 8,192) | brandonmusic | Check how much of T16's 0.196 comes from output gains tuned on the Lucebox eval |
| Per-expert widths chosen by measured KL per byte | brandonmusic K2-Mix | Cross-check T16's 1.5 / 2 / 2.5-bit mix |
| Sequential calibration on the already-quantized model | peasantsmith Maya | Target T16's 1.6-2.4x calibration-to-eval error gap (see [sequential-quantized-input-calibration](<./sequential-quantized-input-calibration.md>)) |
| Per-row output gains fit on activations | OsaurusAI JANGHT | Replace T16's one gain per matrix type (x1.13 or x1.04) |

## Tradeoffs and pitfalls

- The pilot's metric is an expert-output proxy on six experts, not whole-model perplexity. The model-level KL gap
  between GSQ-RCO and T16 supports the same conclusion, but nobody built a full roundtrip model.
- Published quality numbers come from different evals. Only rows that use the Lucebox eval compare directly with
  T16 (Maya 0.195, Lucebox ROCMFP 0.194-0.253, icecubetr 0.197 / 0.158 / 0.128). Others, such as JANGHT1.4's
  0.109-0.161 on assistant tokens or GRAFT's 0.0369 at 3.0 bpw, use their own evals.
- Published imatrix files (Lucebox, Unsloth) hold only diagonal activation statistics. T16's LDLQ needs full
  Hessians, so those files can at most rank importance; they cannot replace calibration.
- The exception to the rule is a release with trained corrections. If someone publishes a QAT or PV-tuned quant,
  requantizing it could help, and the same pilot (direct vs roundtrip on held-out activations) is the test.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](<https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF>)
- [KeinNiemand/DeepSeek-V4-Flash-0731-IK_GGUF](<https://huggingface.co/KeinNiemand/DeepSeek-V4-Flash-0731-IK_GGUF>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4](<https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4>)
- [amd/DeepSeek-V4.1-Flash-Quark-MXFP4](<https://huggingface.co/amd/DeepSeek-V4.1-Flash-Quark-MXFP4>)
- [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](<https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw>)
- [brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix](<https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix>)
- [codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw](<https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw>)
- [coolbho3k/DeepSeek-V4.1-Flash-GRAFT-3bpw](<https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-GRAFT-3bpw>)
- [brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits](<https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits>)
- [icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit](<https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit>)
- [intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound](<https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound>)
- [nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](<https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4>)
- [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](<https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF>)
- [turboderp/DeepSeek-V4.1-Flash-1017-exl3](<https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [GSQ-RCO scalar-grid IQ1_M quants](<../quant-weights/gsq-rco-scalar-grid-quants.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<./hybrid-gguf-mixed-tensor-recipes.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)

<!-- END GENERATED REFERENCES -->
