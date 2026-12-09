---
id: per-tensor-fp8-via-block-scaled-mma
name: Per-tensor FP8 GEMM through the full-rate block-scaled MMA with unit scales
category: gemm-gemv
secondary_categories:
  - quant-weights
  - numerics
  - low-level-gpu
summary: On sm_120 the plain FP8 mma (kind::f8f6f4, f32 accumulate) issues at half rate while the
  block-scaled kind::mxf8f6f4.block_scale (QMMA.SF) runs at full rate, so a per-tensor FP8 GEMM
  should call the block-scaled instruction with every UE8M0 scale set to 2^0 (0x7f) and apply the
  real tensor scales in the epilogue.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - mma.sync kind::mxf8f6f4.block_scale m16n8k32 (QMMA.SF)
  - mma.sync kind::f8f6f4 (QMMA)
  - UE8M0 scale operands
model_features:
  - dense FP8 (per-tensor scaled) projections
models:
  - Qwen3.5-9B
  - Qwen3.6-27B projection shapes
bottleneck: compute
related:
  - persistent-tma-mbarrier-ring-gemm-sm120
  - tensor-core-mma-microbenchmarks
  - cupti-dump-vendor-runtime-kernels
projects:
  - project: sass
    status: experimental
    date: 2026-10-13
    result: Before the fix our per-tensor FP8 kernel was 0.678x cuBLAS (24 cases, M = 512-8192, ~87% of
      the half-rate peak). The fix compiles to QMMA.SF but was never timed or validated on the GPU.
lineage:
  origin: "Inferred by the sass-gemm agent from throughput arithmetic: cuBLAS ran per-tensor FP8 at
    630-700 TFLOP/s, above the 503 TFLOP/s peak of the plain instruction measured in
    micro/mma_peak.cu, so cuBLAS had to be using the block-scaled instruction. Not confirmed by
    disassembling that cuBLAS kernel."
  credit:
    - sass-gemm session (project contributors)
    - NVIDIA cuBLAS (the behaviour it inferred)
  confidence: high
  source_urls: []
---

## What it does

Blackwell consumer GPUs (sm_120) have two FP8 matrix instructions in `mma.sync`: the plain
`kind::f8f6f4` (SASS `QMMA`) and the block-scaled `kind::mxf8f6f4.block_scale` (SASS `QMMA.SF`), which takes a
UE8M0 (power-of-two) scale for each 32-element block of A and B. The sass-gemm micro-benchmarks found that with FP32
accumulation the plain instruction runs at half rate and the block-scaled one at full rate. A per-tensor FP8 GEMM
(one scale per tensor, as most FP8 checkpoints ship) therefore runs faster if it pretends to be MXFP8 with all
block scales equal to 1 and multiplies by the per-tensor scales at the end.

## How it works

UE8M0 is an 8-bit biased exponent; 127 (0x7f) encodes 2^0 = 1. Packing four such bytes gives the constant
0x7f7f7f7f, which is passed as both the A and B scale operands of every MMA. With selectors fixed at 0 the
instruction computes exactly the plain FP8 dot product, now at full rate. The real per-tensor scales (activation
scale x weight scale) are applied once per output element in the epilogue, as before.

In `kernels/gemm_tma.cuh` this is a compile-time switch:

```c
#define FP8_BLOCKSCALED 1
...
if constexpr (FP8_BLOCKSCALED) mma_mxe4m3<0, 0, 0>(acc[i][j], a[i], b[j], 0x7f7f7f7fu, 0x7f7f7f7fu);
```

No scale tiles need to be loaded, since the scale operands are immediates in registers; the rest of the kernel
(TMA ring, ldmatrix fragments, epilogue) is unchanged from the e4m3 path.

## Why it fits the hardware and the model

Measured on the RTX 5090 (`micro/mma_peak.cu`, `micro/qmma_issue.cu`):

| Instruction | Peak | Per SM per clock |
|---|---:|---:|
| bf16 `mma.sync m16n8k16`, f32 acc | 252 TFLOP/s at 2.9 GHz | 512 flop (half rate) |
| e4m3 `kind::f8f6f4 m16n8k32`, f32 acc | 503 TFLOP/s | 1024 flop (half rate) |
| e4m3 `kind::mxf8f6f4.block_scale` (QMMA.SF) | 1000 TFLOP/s | 2048 flop (full rate) |
| QMMA.SF with varied operands, selectors and LDSM reloads | 977-996 TFLOP/s | |

The trick helps only in the compute-bound regime (large M, where our kernel sat at ~87% of the plain
instruction's peak). At decode sizes FP8 GEMMs are bandwidth-bound and the instruction rate does not matter.

## Results

Before the fix, sass-gemm's per-tensor FP8 kernel was 0.678x cuBLAS geomean over 24 cases (M = 512 / 2048 / 8192;
M <= 64 was not run). For example 9b.qkv M=512 ran 83.4 us (412 TFLOP/s) against cuBLAS's 53.5 us (642 TFLOP/s).
The report's conclusion was that the gap came from instruction choice, not scheduling. The fix was committed
([revision omitted]) and verified to compile to `QMMA.SF`, but the project paused before it was timed or checked for
correctness on the GPU; REPORT.md and the handoff list it as the first open item.

## Tradeoffs and pitfalls

- Unvalidated: whether the block-scaled path gives bit-identical FP32 accumulation to the plain one was not checked.
  Run the correctness gate (rel L2 vs cuBLAS) before trusting it.
- The inference that cuBLAS uses QMMA.SF is arithmetic, not a disassembly. The same project did dump cuBLAS's
  nvjet kernels via CUPTI for other work, so a check is cheap.
- This is a sm_120-specific rate quirk. Datacenter Blackwell (tcgen05) and Hopper (wgmma) have different FP8 rate
  rules; measure the instruction peaks per architecture first.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<./persistent-tma-mbarrier-ring-gemm-sm120.md>)
- [mma.sync and wgmma throughput/latency microbenchmarks](<../methodology/tensor-core-mma-microbenchmarks.md>)
- [Disassemble vendor runtime-generated kernels via CUPTI module dump](<../low-level-gpu/cupti-dump-vendor-runtime-kernels.md>)

<!-- END GENERATED REFERENCES -->
