---
id: fp8-block-scale-dequant-reference-pitfall
name: Apply FP8 block scales when running reference code on raw checkpoints
category: model-specific
secondary_categories:
  - methodology
  - speculative
  - numerics
summary: DeepSeek V4.1's checkpoint stores the DSpark draft layers' attn.wo_a as FP8 E4M3 with E8M0
  32x32 block scales, while the reference model.py builds that module in bf16 because convert.py
  normally dequantizes it; a loader that feeds the raw checkpoint into model.py must apply the block
  scale itself, or wo_a comes out ~512-2050x too large and offline draft acceptance collapses from
  2.58 to 0.35-0.44 accepted tokens per step.
hardware:
  - CPU (offline harness)
hardware_features: []
model_features:
  - DSpark/MTP 3-layer draft stack fed by the hyper-connection mean of the streams entering layers
    37-39
  - FP8 E4M3 weights with E8M0 power-of-two block scales (32x32 and 128x128)
  - FP4 E2M1 experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - dspark-builtin-block-draft-layers
  - mtp-input-contract-oracle-check
  - golden-reference-kernel-parity-gates
  - fp8-block-scaled-projection-exact-order-gemv
  - emulate-reference-precision-without-native-format
projects:
  - project: other:xolotl
    status: default
    date: 2026-10-13
    result: "on FP8-teacher states, 96 steps: 0.44 -> 2.58 accepted per pass (3.58 tokens per pass),
      first draft 77%"
  - project: dsx
    status: default
    date: 2026-10-17
    result: harness docstring reports 2.58 accepted/step with the dequant vs 0.35 without; the file is
      upstream's text apart from the reference path, so this is not a separate dsx measurement
lineage:
  origin: Found and fixed in the Xolotl / Strata-DSV4.1 tooling by its author (git author Excidos,
    working with Claude) on 2026-10-13; dsx's quant tooling on the test machine is derived from
    Xolotl's tools/v41 and carries the same fix.
  credit:
    - Excidos (Xolotl / Indras-Mirror Strata-DSV4.1)
    - DeepSeek (model.py, convert.py)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/Indras-Mirror/Xolotl
---

## What it does

When an engine's speculative draft performs badly, a standard check is to run the official reference implementation
of the draft on the engine's real hidden states and see what acceptance it should get. For DeepSeek V4.1's DSpark
draft stack, that harness (`dspark_accept.py`) loads weights straight from the FP8/FP4 checkpoint into DeepSeek's
`model.py` modules. One tensor family broke it: `mtp.N.attn.wo_a` is stored in the checkpoint as FP8 E4M3 with E8M0
block scales, but `model.py` declares that module's parameter as bf16, with the comment "convert.py dequantizes it
to bf16". The official path converts the checkpoint first; a loader that skips convert.py and simply casts the FP8
codes to bf16 drops the scale. The weight is then off by the reciprocal of the block scale (about 512-2050x on the
DSpark blocks) and every draft is garbage. The fix is to apply the block scale whenever a checkpoint FP8 tensor
lands in a non-FP8 parameter.

## How it works

The harness side (`dspark_accept.py`):

- The engine dumps, per step, `{int32 token, int32 pos, 3 x 5120 f32}`: the step's input token and the
  hyper-connection mean of the stream entering layers 37, 38 and 39 (`STRATA_DUMP_MAIN=main.bin` in the Xolotl
  engine). The first 128 records are the prompt tail that fills DSpark's sliding window; the rest are decode steps.
- For each step j it calls `forward_spec(next token, main_hidden_j, pos_j)` exactly like `model.py`'s `__main__`,
  scores the 5 drafted tokens against the engine's greedy output (accepted length = matching prefix), reports
  acceptance when verification is cut at depth 1..5, and checks the confidence head's calibration.

The loader fix (`load(module, prefix, src, fp8_dequant=True)`): for every module parameter, read the checkpoint
tensor; if the stored dtype is `F8_E4M3` and the parameter is not `float8_e4m3fn`, and a sibling `.scale` tensor
exists, infer the block size from the shapes (`bs = rows / scale_rows`, asserted equal for columns and in
{32, 128}) and dequantize as convert.py does:

```python
w = q * scale[row // bs, col // bs]     # fp32: E4M3 code x E8M0 block scale
```

then convert to the parameter dtype. `--no-fp8-dequant` disables this to reproduce the failure, and the loader logs
`SCALE DROPPED ...` for each affected tensor. A probe found the three DSpark `wo_a` tensors are the only
FP8-with-scale-on-a-non-FP8-parameter cases in the checkpoint.

A second trick in the same harness makes the CPU run affordable: `model.py`'s `fp8_gemm` / `fp4_gemm` stand-ins
dequantize the whole weight to fp32 on every call (~2G parameters per draft step). FP8 E4M3 or FP4 E2M1 times a
power-of-two scale is exact in bf16, and so is the FP8-quantized activation, so each weight is dequantized once into
a bf16 cache keyed by storage address and the GEMM runs in bf16 with fp32 accumulation: the same values, only the
summation order differs.

## Why it fits the hardware and the model

DeepSeek ships mixed storage: most dense weights FP8 with 128x128 E8M0 block scales, experts FP4, and a few tensors
whose reference module expects pre-dequantized bf16. Reference code written against a converted checkpoint silently
assumes the conversion happened. Since E8M0 scales are pure powers of two, a dropped scale does not produce NaNs or
obviously broken shapes; it produces a weight off by a constant factor per block, and the downstream norms keep the
model running while its outputs are wrong. Draft stacks are especially exposed, since the target model's
verification hides draft errors as a speed loss rather than a correctness failure.

## Results

| Who | Conditions | Without scale | With scale |
|---|---|---|---|
| Xolotl (`[revision omitted]`, 2026-10-13) | FP8-teacher states, 96 steps | 0.44 accepted per pass | 2.58 accepted (3.58 tokens per pass), first draft 77%, confidence head calibrated |
| `dspark_accept.py` docstring (Xolotl text, copied to `[local path]` on the test machine by 2026-10-17) | engine trunk states (conditions not stated) | 0.35 accepted per step | 2.58 accepted per step |

The 0.35 and 0.44 figures are two upstream measurements of the same broken loader; no dsx-specific run of the harness was found. The Xolotl audit's verdict: the engine and the calibration teacher were always right (`v41_calib.py` already
dequantized `wo_a` "like convert.py", and `v41_gguf.py` writes it as Q8_0); the offline harness was the only broken
reader. Before finding this, the harness's 0.4 had been mistaken for a feeding-convention bug in how main hidden
states are passed to the draft.

## Tradeoffs and pitfalls

- Rule: for every tensor, compare the checkpoint storage dtype with the reference module's parameter dtype. Any FP8
  tensor that lands in a non-FP8 parameter needs its scale applied; check the conversion script (convert.py) for
  every such special case.
- Symptom pattern: plausible but very low acceptance with a running model, no NaNs. Reproduce with the dequant off
  (`--no-fp8-dequant`) to confirm the cause rather than tuning the feeding convention.
- Block size differs by tensor (32x32 for these `wo_a`, 128x128 elsewhere); infer it from shapes and assert it.
- The bf16 weight cache in the harness is exact for FP8/FP4 x power-of-two scales only. A format with non-power-of-two
  scales would not be exact in bf16.
- The confirmed convention for DSpark inputs (from the same audit, checked against model.py, vLLM and a C reference):
  main hidden = the uniform mean over the 4 hyper-connection copies of the residual entering each target layer
  37/38/39, concatenated, then `main_norm(main_proj(h))`; not the layer output and not the `hc_pre` collapse.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/indras-mirror/xolotl>) — [Citation 1](<https://github.com/Indras-Mirror/Strata-DSV4.1>), [Citation 2](<https://github.com/Indras-Mirror/Xolotl>)

## Related techniques

- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [MTP input-contract oracle verification against byte ranges and other packs](<../methodology/mtp-input-contract-oracle-check.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [FP8 block-scaled projection weights with an order-preserving GEMV](<../quant-weights/fp8-block-scaled-projection-exact-order-gemv.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<../numerics/emulate-reference-precision-without-native-format.md>)

<!-- END GENERATED REFERENCES -->
