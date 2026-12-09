---
id: weight-delta-svd-rank-analysis
name: Weight-delta SVD rank analysis to choose overlay vs full quant
category: model-specific
secondary_categories:
  - methodology
  - quant-calibration
summary: "Before deciding how to ship a fine-tune of a model you already serve, diff each tensor
  against the base and measure the delta's singular-value energy spectrum (EFF_R90 = rank holding
  90% of the energy); a low-rank delta (q4x: the OrcaRouter abliteration is one shared rank-3
  output-space projection) can be a few-MB runtime overlay on the base quant, while a full-rank
  merge (q38x: Twin-Turbo-709, full rank in all 64 layers) needs its own quant."
hardware:
  - "{'any (analysis ran on the test machine host CPU': 'i7-12700K'}, 128 GB RAM)"
hardware_features: []
model_features:
  - fine-tune or merge of a known base checkpoint
  - residual-stream writer tensors (attn o_proj, GDN out_proj, down_proj, embeddings)
models:
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge)
  - Qwen4-35B-A3B
  - Qwen4-35B-A3B-abliterated (OrcaRouter GGUF)
bottleneck: VRAM capacity
related:
  - runtime-low-rank-model-overlays
  - dense-weight-edit-overlay-gguf
  - runtime-control-vector-steering
  - undo-gguf-gdn-conventions-at-load
  - batched-unmerged-multi-lora
  - adapter-overlay-reference-parity
projects:
  - project: q38x
    status: default
    date: 2026-12-07
    result: "Twin-Turbo-709 vs Qwen3.8-27B: embed_tokens delta 21.30% of base norm, EFF_R90 4,001 of
      5,120; lm_head 18.05%, EFF_R90 4,286; full rank in all 64 layers -> shipped as a separate full
      quant, only lm_head usable as a zero-reload overlay"
  - project: q4x
    status: default
    date: 2026-12-06
    result: OrcaRouter abliterated Qwen4-35B-A3B GGUF = one global rank-3 output-space projection W' =
      (I - U3 U3^T) W across 82 writer sites (alpha 1.000, residual 0.007-0.009 = Q8_0 noise);
      extracted as a ~2 MB overlay with 0 ms reload
lineage:
  origin: Original to the project's q4x / q38x sessions as an engineering decision procedure (no
    outside source cited in the script or transcripts). Low-rank structure of fine-tune deltas is
    the premise of LoRA, and the rank-k projection it found matches how abliteration edits weights;
    the specific EFF_R90 report, the range-fetched GGUF probe and the permutation-invariant residual
    check are the sessions' own.
  credit:
    - the project team
    - q4x and q38x Antigravity agent sessions
    - DavidAU (Twin-Turbo-709 merge analyzed)
    - OrcaRouter (abliterated GGUF analyzed)
  confidence: high
  source_urls:
    - https://huggingface.co/DavidAU/Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-ULTRA-HERETIC-Uncensored
    - https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF
---

## What it does

When a community fine-tune of a model you already serve appears, there are two ways to offer it: ship a separate
full quant (another 20-30 GB of weights, a model swap to switch) or ship a small overlay that the engine applies on top
of the base quant at runtime (a few MB, switchable per request). Which one is possible depends on how the fine-tune
changed the weights. This technique measures that directly: for every tensor the two checkpoints share, compute
`delta = W_finetune - W_base`, its size relative to the base, and how many singular directions it takes to hold most
of its energy. If the delta is low-rank (and ideally shares one subspace across layers), it can be an overlay; if it
is full-rank everywhere, it needs its own quant, and its own drafter may also be needed.

## How it works

**Full-checkpoint spectrum (q38x, `quant/analyze_delta_svd.py`).** Load both safetensors indexes (both 55 GB BF16
checkpoints of Qwen3.8-27B and Twin-Turbo-709; 1,199 tensors each, all common), then for a probe set (embeddings,
`lm_head`, final norm, MTP tensors, a vision block, and the GDN, attention and MLP tensors of layers 0, 3, 15, 31, 47,
60 and 63):

```
diff = W_tt.float() - W_base.float()
rel  = ||diff|| / ||W_base||                    # "REL_DIFF"
if ||diff|| < 1e-7: IDENT
s2   = eigvalsh(diff^T diff  or  diff diff^T)   # Gram of the smaller side = squared singular values
cum  = cumsum(sorted s2) / sum(s2)
report E@r1, E@r8, E@r32, E@r64, E@r256 = cum at those ranks
EFF_R90 = 1 + count(cum < 0.90)                 # rank holding 90% of the delta energy
```

It uses eigenvalues of the Gram matrix rather than a full SVD, which for the 248,320 x 5,120 embedding and `lm_head`
means a 5,120 x 5,120 symmetric eigenproblem on the CPU instead of an SVD of a 1.27-billion-element matrix.

**Structured probe of a quantized GGUF fine-tune (q4x).** The OrcaRouter repo only shipped full 31-33 GB GGUFs, so
the agent parsed the GGUF header from the first 12 MB with an HTTP Range request, located the writer tensors
(`attn_output`, `ssm_out`, `ffn_down_shexp`; Q8_0 in that file) and fetched only those byte ranges, dequantized Q8_0
in numpy, and diffed against the local BF16 Qwen4-35B-A3B base. Per layer it printed `rel_dW`, the top-8 singular
values of the delta, and a structural test: if `W' = W - alpha U U^T W` (an output-space projection), then the
delta's top right singular vector `v0` satisfies `cos(-v0, u0^T W) = 1` and `alpha0 = 1`. It then compared the top-3
left subspaces across layers (principal cosines against layer 19's `U3`) and, for tensors whose diff looked wrong,
used a residual that does not depend on column order: `||U3^T W_ft|| / ||U3^T W_base||`, which is near zero when the
fine-tune projected `U3` out of the outputs.

## Why it fits the hardware and the model

An overlay keeps one base quant in VRAM and pays only for the overlay's factors, which on two 3090s is the difference
between serving variants by flag and reloading 25 GB. Writer tensors (everything that writes into the residual
stream) are where abliteration and style edits live, and a rank-k output-space projection on them is exactly what
[runtime-low-rank-model-overlays](<../serving-system/runtime-low-rank-model-overlays.md>) implements with zero graph re-capture. The analysis needs no GPU: Gram
eigenvalues for 5,120-wide matrices run on the host CPU.

## Results

**q4x, OrcaRouter abliterated Qwen4-35B-A3B (2026-12-06).** Attention output layers 3-39: `rel_dW` 0.036-0.040,
three singular values near 1.7-2.2 then a drop to about 0.03-0.06, `cos(-v0, u0^T W) = +1.0000`, `alpha0 = 1.000`.
Layers 3-15 shared the same global rank-3 subspace (principal cosines 0.99998 x 3) with residual 0.008, the Q8_0 noise
floor, and the final check extended that to all 10 `attn_output` layers (L03-L39, principal cosines against layer 19's
`U3`, residual 0.0077-0.0085). The one BF16 writer in the file, `blk.1.ple_value.weight`, showed it most cleanly: top-3
singular values 0.9214, 0.8840 and 0.8341, then 0.0039 for the 4th (a 235x drop to the BF16 mantissa floor), with
`cos(-v, u^T W) = +0.999996` and `alpha = 1.0000` on all 3 directions. The same `U3` projected every writer site: all `ssm_out` (layers 0-38), `ffn_down_shexp` (0-39), routed
`ffn_down_exps` (residual 0.073 on Q4_K) and `token_embd` (0.079 on IQ4_NL), 82 sites in all, described by 24 KB of
basis vectors. The agent extracted it from the BF16 `ple_value` tensor (stored unquantized in that GGUF) into
`orcarouter-edit.safetensors`: about 2 MB on disk and in VRAM, 0 ms reload, composable with the `styletune` overlay.
OrcaRouter's own card reports harmful refusal 91.9% -> 7.2% across 7 benchmarks with no MMLU-Pro / GSM8K drop.

**q38x, Twin-Turbo-709 vs Qwen3.8-27B (2026-12-07/08).**

| Tensor | Shape | REL_DIFF | E@r1 | E@r8 | E@r32 | E@r64 | E@r256 | EFF_R90 |
|---|---|---|---|---|---|---|---|---|
| embed_tokens | 248320 x 5120 | 21.30% | 0.1% | 0.5% | 1.7% | 2.9% | 9.6% | 4,001 |
| lm_head | 248320 x 5120 | 18.05% | 6.1% | 7.3% | 8.9% | 10.3% | 15.9% | 4,286 |
| final norm | 5120 | 1.97% | | | | | | 1-D |
| mtp.fc | 5120 x 10240 | identical | | | | | | 0 |
| mtp.layers.0.q_proj | 12288 x 5120 | 20.58% | 0.5% | 1.6% | 4.2% | 7.2% | 20.4% | 3,128 |

The delta was full rank in all 64 layers, so no few-MB overlay could represent it. Consequences recorded in the
sessions: Twin-Turbo-709 got its own full EXL3 Trellis quant; the base model's DFlash2 drafter accepted poorly on the
merge, so q38x used the model's native MTP-1 head with a calibrated draft `lm_head`; and the zero-reload overlay path
could only swap `lm_head`, not the backbone.

## Tradeoffs and pitfalls

- The full-checkpoint analysis needs both BF16 checkpoints locally (2 x 55 GB for a 27B model).
- A delta that looks huge can be a layout difference, not a fine-tune. In the OrcaRouter probe, `ssm_out` (GDN
  `out_proj`) showed `rel_dW` 1.36-1.37 and a flat spectrum with `alpha` 1.45-1.48, while every other writer showed a
  clean rank-3 projection; the column-order-invariant residual `||U3^T W_ft|| / ||U3^T W_base||` then came out at
  0.007-0.008 for all `ssm_out` layers, the same noise floor. The likely cause is that the GGUF converter stores GDN
  `out_proj` input columns in tiled value-head order ([undo-gguf-gdn-conventions-at-load](<./undo-gguf-gdn-conventions-at-load.md>)). Diff GGUF tensors against an
  HF base only after mapping the layout, or use a permutation-invariant test.
- Relative norm alone is misleading: Twin-Turbo's `embed_tokens` changed by 21.3% but its top 256 directions hold only
  9.6% of the delta energy. Report the energy spectrum, not just the size.
- Gram-matrix eigenvalues square the condition number, so in FP32 the smallest singular values are noise. That is fine
  for energy fractions like EFF_R90, not for estimating a tiny tail.
- Probing only a sample of layers can miss local edits; the q4x probe confirmed the shared subspace across all 40
  layers and all writer types before extracting the overlay.
- A full-rank merge also invalidates drafters trained on the base: check speculative acceptance, not only quant
  quality, before reusing them.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DavidAU/Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-ULTRA-HERETIC-Uncensored](<https://huggingface.co/DavidAU/Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-ULTRA-HERETIC-Uncensored>)
- [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](<https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF>)

## Related techniques

- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<../serving-system/runtime-low-rank-model-overlays.md>)
- [Weight-edit overlay GGUF carrying only changed dense tensors](<../serving-system/dense-weight-edit-overlay-gguf.md>)
- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<./runtime-control-vector-steering.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<./undo-gguf-gdn-conventions-at-load.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<../serving-system/batched-unmerged-multi-lora.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)

<!-- END GENERATED REFERENCES -->
