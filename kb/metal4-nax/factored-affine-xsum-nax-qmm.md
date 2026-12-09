---
id: factored-affine-xsum-nax-qmm
name: Hoisted row-major xsum sidecar for factored affine Q4/Q6/Q8 Metal 4.0 NAX prefill and MoE
category: metal4-nax
secondary_categories:
  - quant-weights
  - moe
summary: "Factor affine group-quantized matmul sum_k x_k * (s_g * q_k + b_g) into an NAX tensor-core product plus b_g * sum_{k in g} x_k, precomputing the per-group activation xsum sidecar once per layer so QKV and token-sorted double-buffered Ws[2] NAX MoE tiles avoid per-element bias FMA overhead."
hardware:
  - Apple M5 Ultra (64 GPU cores, 256 GiB unified memory, Metal 4.0)
hardware_features:
  - mpp::tensor_ops::matmul2d
  - Threadgroup double-buffered SRAM Ws[2]
model_features:
  - MLX oQ4e affine group quantization (Q4/Q6/Q8, gs=32/64/128)
  - High-expert-count MoE (72-256 experts)
models:
  - Qwen4-35B-A3B-oQ4e-mtp
  - Inkling-2-Mini-oQ4e-mtp
bottleneck: compute
projects:
  - project: qwen4max
    status: default
    date: 2026-12-08
    result: "Lifted prefill@2048 to 7,365 tok/s on Qwen4-35B-A3B and prefill@4096 to 5,379.7 tok/s (+46.6% over oMLX 0.8.3) on Inkling-2-Mini"
---

## What it does

Decouples the affine zero-point/bias term $b_g$ from inner weight unpack loops by computing a tiny `[M, K / gs]` FP32 `xsum` sidecar once per normalized activation tensor, allowing packed nibble/byte unpacking into double-buffered threadgroup tiles `Ws[2]` to feed Metal 4.0 `matmul2d` directly.
