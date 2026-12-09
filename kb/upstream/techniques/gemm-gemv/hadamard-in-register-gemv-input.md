---
id: hadamard-in-register-gemv-input
name: In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
  - launch-fusion
summary: EXL3/QTIP trellis weights live in a Hadamard-rotated basis, so every projection needs
  had128 on its input and output; doing the 128-point Walsh-Hadamard transform in registers (two
  butterfly stages per thread, five warp-shuffle stages, no shared memory) fused with the sign
  vector and the FP32-to-FP16 cast, and doing the output rotation inside the split-K finisher,
  removes an FP32 round trip, a cast launch, and the atomicAdd + memset of grid split-K.
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - __shfl_xor_sync warp shuffles
  - float4 vector loads
  - register-resident butterflies
model_features:
  - Hadamard-rotated weights (EXL3 / QuIP# / QTIP incoherence processing)
  - per-column sign vectors suh / svh
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge)
bottleneck: latency/launch
related:
  - exl3-qtip-trellis-quant
  - hadamard-128-expert-rotation
  - exl3-trellis-mma-decode-gemv
  - decode-gemv-split-k-sizing
  - small-n-bf16-mma-gemv
  - t16-trellis-codebook
  - trellis-tile-position-order-for-gemv
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: unmeasured in isolation; used on every EXL3 expert input and output
  - project: q38x
    status: default
    date: 2026-12-07
    result: "unmeasured in isolation. Follow-up proposal (2026-12-08): fold had128 into the trellis
      kernels themselves, estimated -1.5 to -2.0 ms/step (+6-8%) by removing ~800 launches, 2x RTX
      3090 at a 230 W cap"
lineage:
  origin: Hadamard incoherence processing comes from QuIP# (Tseng et al.) and QTIP, and ExLlamaV3
    (turboderp) applies a 128-point Hadamard on both sides of each EXL3 matrix. The register/shuffle
    formulation and its fusion with the cast and the split-K finisher were written in the project's
    q4x and q38x sessions.
  credit:
    - turboderp (ExLlamaV3)
    - Tseng et al. / Cornell RelaxML (QuIP#, QTIP)
    - q4x and q38x agent sessions (the project team)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2406.11235
    - https://github.com/turboderp-org/exllamav3
---

## What it does

An EXL3 (QTIP-style) matrix is quantized in a rotated basis. The forward pass of one projection is

```
y = had128( had128(x * suh) @ W_inner ) * svh
```

where `had128` is the normalized 128-point Walsh-Hadamard transform applied to each 128-wide block, `suh` and `svh`
are per-column sign/scale vectors, and `W_inner` is the decoded trellis matrix. So each projection needs an input
rotation before the GEMV and an output rotation after it. Done naively that is two extra kernels per projection,
an FP32 intermediate written and read back, a separate FP32-to-FP16 cast for the tensor-core GEMV, and, with grid
split-K, an atomicAdd accumulation into a buffer that must be memset first.

The q4x and q38x kernels do the transform entirely in registers within one warp per 128-vector, and fuse it with
its neighbours: the input kernel multiplies by `suh`, rotates, scales and writes FP16 directly; the output kernel
sums the split-K partials, rotates, scales and multiplies by `svh` in one pass.

## How it works

One warp handles one 128-element block. Lane `l` loads 4 consecutive values (`float4` at column `b * 128 + 4l`).
A Walsh-Hadamard transform of size 128 has log2(128) = 7 butterfly stages:

- Stages with stride 1 and 2 are inside the lane's 4 values, done in registers:
  `a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3; v0 = a0 + a2, v2 = a0 - a2, v1 = a1 + a3, v3 = a1 - a3`.
- Strides 4, 8, 16, 32, 64 cross lanes, so they use `__shfl_xor_sync` with masks 1, 2, 4, 8, 16. For each mask, the
  lane with the mask bit set computes `partner - own`, the other `own + partner`, for all four registers.
- Multiply by `rsqrtf(128)` to normalize, then apply the post multiplier if any.

No shared memory and no `__syncthreads` are involved, and a block of 128 threads handles four 128-vectors.

The q38x variants:

| Kernel | Role | Fusion |
|---|---|---|
| `had128_f32_to_f16` | input rotation for T > 8 | `x * suh`, rotate, scale, round to FP16 (`__floats2half2_rn`), store row-major `[T, K]` for the prefill64 kernel or cuBLAS. One launch, no FP32 intermediate |
| `had128_f32_to_f16_tiled8` | input rotation for T <= 8 | same, but stores K-tile-contiguous `[K/16, 8, 16]` FP16 and zero-pads rows t >= T, so the decode MMA kernel reads one coalesced 256-byte block per K tile with no branches |
| `had128_splitk_f32` | output rotation after grid split-K | reads `[split_k, T, D]` FP32 partials, sums them, rotates, scales, multiplies by `svh`, writes `[T, D]`. Replaces atomicAdd + `cuMemsetD8Async` for T <= 8 |

`launch_trellis_proj` in q38x picks the path by token count: T <= 8 uses the tiled input, a 4-stage `cp.async.cg`
FP16-MMA trellis kernel with grid split-K (split 16 / 8 / 4 / 2 / 1 for <= 8 / 16 / 48 / 100 / more 64-column
blocks), then `had128_splitk_f32`; 9 <= T < 128 uses the fused prefill64 kernel; T >= 128 dequantizes once and calls
cuBLAS. The q38x code comments say the decode matches the EXL3 codebook bit for bit.

## Why it fits the hardware and the model

The rotation is cheap arithmetic (7 add/sub stages on 4 values per lane plus 5 shuffles), so its cost is almost
all launch overhead and memory traffic. Keeping it in registers inside one warp needs no barriers, and fusing it
with the cast and the split-K reduction makes each rotation ride on a pass that had to exist anyway. The 128 block
size maps exactly onto 32 lanes x 4 values. The technique only applies to weights quantized in a Hadamard basis;
plain block formats need no rotation.

dsx's earlier int8 expert path did the 128-wide FWHT in shared memory inside its activation-quantization kernel for
rotated layers. The register version avoids that kernel's barriers.

## Results

No isolated measurement exists for either project. The motivation for the next step is measured: on q38x
(Qwen3.8-27B, 2x RTX 3090 at a 230 W power cap) the separate `had128_f32_to_f16_tiled8` and `had128_splitk_f32`
kernels still cost about 1.5 ms per decode step across ~800 launches. The 2026-12-08 proposal folds them into the
trellis GEMV kernels, estimated at 1.5-2.0 ms per step (+6-8%) and lower power under the cap. It had not been built
when the record was written.

## Tradeoffs and pitfalls

- The fused kernels are still separate launches from the GEMV. At decode the launch count (~800 per step on the 27B
  model) is the remaining cost, which is why folding the rotation into the GEMV prologue and epilogue is the
  planned step.
- The tiled8 layout zero-pads rows t >= T so the consumer has no branches. A consumer that assumes T rows must not
  read the padded rows as data.
- The split-K finisher sums partials in a fixed order, which keeps results deterministic; the atomicAdd version it
  replaced was neither deterministic nor free of the memset node.
- The sign of the butterfly depends on which lane holds the upper element; getting the `hi ? (o - v) : (v + o)`
  assignment backwards gives a valid-looking but wrong transform. Check against a reference FWHT.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Column-major position order inside 16x16 trellis tiles](<../quant-weights/trellis-tile-position-order-for-gemv.md>)

<!-- END GENERATED REFERENCES -->
