---
id: mtp-input-contract-oracle-check
name: MTP input-contract oracle verification against byte ranges and other packs
category: methodology
secondary_categories:
  - speculative
  - quant-calibration
summary: When the reference implementation has no forward pass for the MTP head, pin down its input
  contract numerically (norm gamma convention, norm grouping, projection quant error) by reading the
  exact tensors from a pinned checkpoint revision, by byte range if needed, and comparing them with
  another engine's packed weights and source.
hardware:
  - CPU (no GPU allocations)
hardware_features:
  - HTTP range requests against Hugging Face shards
model_features:
  - MTP head pre_fc_norm_embedding / pre_fc_norm_hidden
  - hyper-connection residual streams (4 x 2560 = 10240 hidden)
  - zero-centered RMSNorm gamma (1 + w)
models:
  - Qwen3.8-Flash-Next (177B)
bottleneck: quality
related:
  - native-mtp-chained-self-speculation
  - mtp-layer-identity-hessian-quant
  - mtp-head-finetuning-and-adapter-alignment
  - adapter-overlay-reference-parity
  - reference-engine-numerics-and-byte-accounting
  - golden-reference-kernel-parity-gates
  - hyper-connection-fusion
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Gammas = 1 + BF16 weight exactly (max error 0); Strata Q8_0 projections rel L2 0.005555 /
      0.011771; whole-width 10240 hidden RMS adopted; MTP-1 acceptance 89.16%
lineage:
  origin: Original to qfnx's quant side (Codex agent). The comparison target is Strata's MTP
    implementation (core/mtp.cpp) and its installed MTP pack, by Niko1221.
  credit:
    - the project team
    - qfnx Codex agent
    - Niko1221 (Strata)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Speculative decoding with a model's own MTP (multi-token prediction) head needs the head's inputs built exactly the
way training built them. For Qwen3.8-Flash-Next, the head normalizes the token embedding and the previous hidden
state with two RMSNorms (`mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`), projects each with a 2560 x 2560
matrix (`mtp.fc_embedding`, `mtp.fc_hidden`), and combines them. Two details are ambiguous from the weights alone:
whether the norm weight is used raw or as 1 + w (zero-centered gamma), and whether the 10240-wide hidden state (4
hyper-connection streams of 2560) is normalized as one vector or per stream. A wrong choice does not crash; it quietly
lowers draft acceptance.

The usual fix is to compare against the reference implementation's forward. Here there was none: the installed
Transformers source (5.27.0.dev0, `modeling_qwen4_exp.py`) lists `_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`
and has no MTP forward class. The check pins the contract down from the other evidence available.

## How it works

`quant/verify_mtp_oracle.py` runs on CPU with no GPU allocations:

1. **Read the exact tensors from a pinned revision.** The four MTP pre-projection tensors are read from local shards
   if present, or else (`--range-fallback`) by HTTP `Range: bytes=start-end` requests against the pinned Hugging Face
   revision (812d96e1...), using the safetensors header offsets. The script refuses a response that is not 206. This
   let the check run while the 131-shard bulk download was still in progress. Each tensor's shape, dtype, shard and
   sha256 are recorded.
2. **Compare with another engine's packed weights.** Strata's installed MTP pack stores the gammas as F32 and the
   projections as Q8_0. For each gamma, test both `packed == w` and `packed == 1 + w` and record the maximum error of
   each. For each projection, record relative L2 error of Q8_0 against BF16.
3. **Read the other engine's source for the grouping.** Hash Strata's `engine/src/core/mtp.cpp` and its header, and
   extract the relevant lines: by default `native_qsa_rms_norm_weighted` over `HC * N` (whole width, 10240), and only
   under `--mtp-hnorm stream` the grouped per-stream form (N = 2560 per stream).
4. **Inspect the reference.** Record whether Transformers exposes an MTP forward, whether its backbone RMSNorm
   supports group sizes and adds one to gamma (both true for the backbone), and say plainly that exact reference
   activation parity is not available (`status: checkpoint_verified_reference_missing`).
5. **Optional activation fixture.** If an independently captured activation is supplied, `compare_oracle` evaluates
   every combination of hidden group size and gamma convention against it.

The resulting contract (whole-width hidden RMS, embedding RMS over 2560, gamma = 1 + w) is written into the qfnx spec
as Strata-compatible, and the end-to-end check is the measured MTP acceptance.

## Why it fits the hardware and the model

Hyper-connection models carry several residual streams, so "the hidden state" fed to an MTP head has two plausible
normalizations, and zero-centered RMSNorm weights look like ordinary weights near zero. Both are invisible to a shape
check. Byte-range reads matter for a 177B checkpoint split into 131 shards: the four tensors needed total about 26 MB of BF16 in
four shards (114, 118, 120, 124).

## Results

From `docs/mtp_oracle.json`:

| Tensor | Shape | Check | Result |
|---|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | 2560 | Strata F32 vs raw / 1 + w | max error 1.0 / 0.0 |
| `mtp.pre_fc_norm_hidden.weight` | 10240 | Strata F32 vs raw / 1 + w | max error 1.0 / 0.0 |
| `mtp.fc_embedding.weight` | 2560 x 2560 | Strata Q8_0 vs BF16 | rel L2 0.005555 |
| `mtp.fc_hidden.weight` | 2560 x 2560 | Strata Q8_0 vs BF16 | rel L2 0.011771 |

With the whole-width default, qfnx measured MTP-1 acceptance of 89.16% (eval KL 0.0078258, top-1 98.59%), unchanged
across the later prefill and transport changes.

## Tradeoffs and pitfalls

- Matching another engine is not the same as matching the reference. The check establishes a Strata-compatible
  contract and the checkpoint bytes, and says explicitly that independent HF MTP activation parity cannot be claimed.
- The other engine has an opt-in alternative (`--mtp-hnorm stream`). Read its source, not only its defaults, so the
  alternative is known and can be tested against acceptance.
- The hidden projection's Q8_0 error (0.0118) is about twice the embedding projection's (0.0056); if acceptance is
  marginal, that projection is the first to keep in higher precision.
- Pin the checkpoint revision. Byte offsets from one revision's safetensors header are wrong for another.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [MTP draft layer quantized with an identity Hessian at higher bits, plus a calibrated draft vocabulary](<../quant-calibration/mtp-layer-identity-hessian-quant.md>)
- [Fine-tuning or LoRA-aligning the MTP draft head](<../speculative/mtp-head-finetuning-and-adapter-alignment.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<./adapter-overlay-reference-parity.md>)
- [Study the model vendor's reference engine for exact numerics, KV formats and per-token byte/FLOP accounting](<./reference-engine-numerics-and-byte-accounting.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)

<!-- END GENERATED REFERENCES -->
