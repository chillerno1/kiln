---
id: emulate-reference-precision-without-native-format
name: Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format
category: numerics
secondary_categories:
  - model-specific
summary: On GPUs without FP8 (sm_86) or bf16 (sm_70), round activations through emulated E4M3 or
  bf16 in FP32 registers at the same points the reference rounds them, and keep the residual, norms,
  hyper-connections and router in FP32, because plain FP16 substitution drifts measurably from an
  FP8/bf16-produced teacher (KL 0.129 vs 0.087 on a CPU spot check).
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
hardware_features:
  - no FP8 tensor cores on sm_86
  - no bf16 math on sm_70
  - FP32 bit manipulation (frexpf; rintf; integer rounding)
model_features:
  - FP8 E4M3 activation quantization per 32 values in DeepSeek's reference model.py
  - bf16 residual with 4 hyper-connection copies
  - SwiGLU clamp 10
  - residual magnitudes up to ~8.8K
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - match-reference-rounding-points
  - fp32-precision-sensitive-intermediates
  - fused-qk-norm-rope-kv-store
  - coarse-block-int8-activation-quant
  - teacher-logit-kl-quality-gate
  - reference-engine-numerics-and-byte-accounting
  - fp8-ocp-e4m3-vs-fnuz-on-amd
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: fused fake-FP8 epilogues bit-identical to the separate kernels (positions 0..60000); merge +
      inverse RoPE + fake FP8 5.52 -> 3.67 us on RTX 5090; KV-store fusion (e993723) 29.1/28.8 ->
      29.3/29.1 tok/s on 2x RTX 3090 with identical outputs
  - project: volta
    status: default
    date: 2026-10-21
    result: "FP16 GEMM inputs with FP32 residual/norms/router: KL vs FP8 teacher 0.059 -> 0.071
      excluding position 0 (CPU reference, 95 tokens); accepted as small next to quant loss"
  - project: other:dsx-volta-port-study
    status: rejected
    date: 2026-10-21
    result: "FP16 + FP32 residual vs bf16 reference rounding: KL 0.1294 vs 0.0872, top-1 89.5% vs 93.7%,
      ppl 25.1 vs 22.6; zero overflows"
lineage:
  origin: "original to dsx and volta: both copy the rounding points of DeepSeek's own reference
    implementation (model.py / kernel.py of the V4.1 release), which quantizes activations to E4M3
    per 32 values before every FP8/FP4 linear."
  credit:
    - the project team
    - Claude (dsx sessions; Volta Main session and its FP16 study sub-agent)
    - DeepSeek (reference rounding points)
  confidence: high
  source_urls: []
---

## What it does

DeepSeek V4.1 was produced (and its teacher logits generated) with bf16 activations and FP8 E4M3 rounding of the
inputs to every FP8/FP4 linear layer. An engine on an RTX 3090 has no FP8 tensor cores, and one on a V100 has no
bf16 at all. The obvious substitute, "just use FP16", gives different numbers than the model was trained and
evaluated with, and the difference is measurable in KL. The technique is to reproduce the reference's roundings in
software: compute in FP32 registers, and at each point where the reference rounds to E4M3 or bf16, apply a
quantize-dequantize to that format, so the values flowing into the next op match the reference's grid. Where the
reference keeps high precision (or where FP16 would overflow), keep FP32.

## How it works

**Fake FP8 (dsx, also replicated in volta).** `fake_fp8` processes one 32-value block per warp:

```c
float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
float s = pow2_ceil(amax / 448.f);              // power-of-two scale, like the reference
x = e4m3_round(clamp(v / s, -448, 448)) * s;   // round to the E4M3 grid, back to float
```

`e4m3_round` handles subnormals below 2^-6 with a fixed step of 1/512 and otherwise uses `frexpf` to find the
binade and rounds to 3 mantissa bits with `rintf` (round to nearest even, matching torch), saturating at 448.
dsx applies it where the reference does: on the inputs of checkpoint FP8/FP4 linears, on new KV rows after the KV
head norm and RoPE, and on the attention output after the merge and inverse RoPE (before `wo_a`). To keep the cost
down, the roundings were fused into existing epilogues: `e993723` put KV head norm + RoPE + fake FP8 + window store
in one launch, and `[revision omitted]` put attention merge + inverse RoPE + fake FP8 in one (`sparse_attn_merge_rf`).

**bf16 rounding on Volta.** `bf16r(x)` rounds an FP32 value to bf16 and back (`__float2bfloat16` /
`__bfloat162float`, which on sm_70 is a short integer sequence). dsx-amd's `common.h` shows the explicit form used
there: `(u + 0x7FFF + ((u >> 16) & 1)) >> 16`, three integer ops for round-to-nearest-even. volta applies `bf16r` at
the points the reference rounds (SwiGLU output, attention output normalization, the o_b preparation, low-latency
mode outputs).

**What stays FP32 on Volta.** The residual stream, the 4-copy hyper-connection mixing and Sinkhorn, the norms and
the router stay FP32 (norm eps 1e-20). GEMM inputs go to the tensor cores as FP16 with per-token scales. The
spot check below found the largest GEMM input at about 150 (the SwiGLU output before the down projection, held in
range by the reference's clamp at 10), far below FP16's 65,504, while the residual reaches 8,779 and is kept FP32
(the MoE output peaked at 4,294). The study recorded max-abs at every rounding point of a patched CPU reference
(`prec.rs`; example `fp16eval`, switched with `DSX_PREC=fp16`).

## Why it fits the hardware and the model

sm_86 has FP16/bf16/int8 tensor cores but no FP8; sm_70 has FP16 only. In both cases the math units are fine; only
the storage grid differs, so emulation costs a few ALU instructions per element in an epilogue that is already
bandwidth-bound. The payoff depends on the model having been produced with these roundings. A KL eval against a
teacher generated with FP8 activations rewards an engine whose activations carry the same rounding noise; MoE
routing amplifies any systematic difference because near-tied experts flip.

## Results

The FP16 study (CPU reference `core/src/model.rs` on the FP8 checkpoint, sequence 0, positions 0-95, against the
teacher's top-256; about 22 minutes per variant on 20 threads):

| Variant | KL (top-256) | Top-1 | ppl |
|---|---|---|---|
| bf16 rounding (reference behavior) | 0.0872 | 93.7% | 22.6 |
| FP16 GEMM inputs + FP32 residual | 0.1294 | 89.5% | 25.1 |

Position 0 accounted for most of the gap (2.74 vs 5.60); without it the KL was 0.059 vs 0.071. 1,890 of 3,800
token-layer top-6 sets (49.7%) differed in at least one expert, which is 10.4% of individual picks. Nothing
overflowed, so the loss is drift from the bf16 numerics, not range. Volta's DESIGN.md judged the 0.059 -> 0.071
excluding position 0 small next to quantization loss and went ahead with FP16 GEMM inputs plus FP32 residual and
emulated bf16 rounding where needed.

For dsx, the fusions were bit-identical to the unfused kernels: `sparse_attn_merge_rf` matched at positions
0..60000 and took the merge + RoPE + fake-FP8 sequence from 5.52 to 3.67 us back-to-back on the RTX 5090 (window
30's trace had merge 3.55 + RoPE 1.76 + fake FP8 1.82 us plus two ~0.8 us gaps per layer). `e993723` removed 80
launches per token with identical outputs (decode-path eval KL 0.396779, prefill-path 0.381643).

## Tradeoffs and pitfalls

- The study is a 95-token spot check and noisy; it did not separate the FP16 GEMM inputs from the FP32 residual.
  The next step it proposed was to measure them separately.
- Near-tie router scores amplify FP16-level differences, so use a teacher KL eval, not logit matching, as the check.
- dsx's GGUF path does not apply fake FP8 to dense or expert inputs (`act_fp8` is false for GGUF tensors), only to
  checkpoint FP8/FP4 tensors. The audit estimated this missing rounding at 0.01-0.03 KL (not measured); the AMD
  runner does apply it.
- A fused epilogue that reorders the RoPE arithmetic can stop being bit-exact on one architecture (dsx's fused q_b
  RoPE was 1 ulp off in ~700 of 4,096 values on sm_86, exact on sm_120). See
  [explicit-fma-chains-rounding-match](explicit-fma-chains-rounding-match.md).
- The `1e-4` floor on `amax` in `fake_fp8` and the reference's own scale floor must match, or all-small blocks
  round differently.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Keeping precision-sensitive intermediates in FP32 in a BF16 engine](<./fp32-precision-sensitive-intermediates.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<../launch-fusion/fused-qk-norm-rope-kv-store.md>)
- [Int8 decode activations with one scale per 256 values](<./coarse-block-int8-activation-quant.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Study the model vendor's reference engine for exact numerics, KV formats and per-token byte/FLOP accounting](<../methodology/reference-engine-numerics-and-byte-accounting.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<./fp8-ocp-e4m3-vs-fnuz-on-amd.md>)

<!-- END GENERATED REFERENCES -->
