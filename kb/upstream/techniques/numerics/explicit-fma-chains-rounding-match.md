---
id: explicit-fma-chains-rounding-match
name: FMA contraction differences and explicit fma chains
category: numerics
secondary_categories:
  - methodology
  - low-level-gpu
summary: Compilers contract a*b+c into FMA differently per kernel, per architecture and per frontend
  (nvcc vs LLVM NVPTX), so wherever two code paths must agree bit for bit, write the arithmetic as
  explicit round-to-nearest fma/mul/add intrinsics (or inline-PTX mul.f32) instead of leaving
  contraction to the compiler.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - any CUDA GPU
hardware_features:
  - FFMA contraction (-fmad)
  - __fmaf_rn / __fmul_rn / __fadd_rn intrinsics
  - inline PTX mul.f32
model_features:
  - RoPE rotation
  - RMSNorm/LayerNorm variance sums
  - FP8 attention score scaling
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 (pocket-engine kernels ported to Rust)
bottleneck: quality
related:
  - typed-rust-kernels-cuda-oxide
  - bitwise-exact-switch-sets
  - golden-reference-kernel-parity-gates
  - nofma-kernel-image-for-ffma-throttled-gpus
  - deterministic-fixed-order-reductions
  - fast-rope-sincos-range-reduction
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "Rust (cuda-oxide) ports of pocket-engine kernels bit-exact with nvcc again: 9B engine check
      172/220 identical positions before, IDENTICAL after; paged8_g6/g8 attention from 1-2 ulp off
      on 2-3 elements to bit-exact"
  - project: dsx
    status: default
    date: 2026-11
    result: fused q_b RoPE in the GEMV epilogue was 1 ulp off in ~700 of 4,096 rotated values on sm_86
      (exact on sm_120), so it stays opt-in; merge_rf fusion exact on both
lineage:
  origin: original to these projects. sass-lab hit it while porting nvcc-compiled kernels to NVIDIA's
    cuda-oxide Rust compiler (Rust MIR -> LLVM -> NVPTX), which the project team pointed the session
    at; dsx hit it comparing fused and unfused kernels across GPUs.
  credit:
    - the project team
    - Claude (SASS Lab session; dsx sessions)
    - NVIDIA cuda-oxide team (the compiler whose contraction differed)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

`a * b + c` can be computed as one fused multiply-add (one rounding) or as a multiply and an add (two roundings).
CUDA compilers contract by default (`-fmad=true`), but which expressions get contracted depends on the surrounding
code, the optimizer and the target. Two kernels that compute "the same" formula, a fused and an unfused version, or
the same source compiled by nvcc and by an LLVM-based frontend, can therefore differ in the last bit. That is
harmless for accuracy and fatal for bit-exactness tests, which are how these projects prove that a fusion or a port
changed nothing. The fix is to remove the compiler's choice: write the operations with explicitly rounded
intrinsics in the exact order the reference path computes them.

## How it works

**Sums of products from zero.** nvcc compiles `acc = 0; for (...) acc += a[i] * b[i];` as
`acc = fma(a0, b0, 0); acc = fma(a1, b1, acc); ...`. LLVM folds `0 + a0*b0` to a plain product `a0*b0` and then
fuses the second product into the add: `fma(a1, b1, a0*b0)`. The first two terms round differently. sass-lab's
cuda-oxide port defines

```rust
#[inline(always)]
pub fn fma_rn(a: f32, b: f32, c: f32) -> f32 { cuda_device::float::fma_rn_f32(a, b, c) }
```

and writes every sum of products as an explicit `fma_rn` chain from 0 (rmsnorm variance, layernorm variance
(`a87788d`), mtp_input norms, vision-embedding interpolation).

**Products that must not fuse.** In paged FP8 attention, nvcc keeps the E4M3 score scaling `d * ks` separate from
the following `d - max`. LLVM's aggressive NVPTX fusion turned it into an FMA. `fmul_nc` forces a plain multiply:

```rust
pub fn fmul_nc(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("mul.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
    r
}
```

**Across kernels and architectures (dsx).** dsx's fusion step Y moved q_b's RoPE into the q_b GEMV epilogue. On
the RTX 5090 the fused output bit-matched the separate RoPE kernel; on the RTX 3090 it was 1 ulp off in about 700
of 4,096 rotated values, because nvcc contracted the rotation `a*c - b*s` differently in the two kernels for sm_86.
The fusion stays behind `DSX_QB_ROPE=1`. The proposed proper fix is to write the rotation with `__fmaf_rn` /
`__fmul_rn` in both paths and re-verify on sm_86.

## Why it fits the hardware and the model

Every NVIDIA GPU has FFMA, and FMA is both faster and more accurate, so contraction is the right default. The
problem is only reproducibility. It matters most in these projects because they gate every optimization on bit
identity (hash checks, "IDENTICAL" engine comparisons) and because MoE routing can turn a 1-ulp difference into a
different expert set, which makes non-bit-exact changes hard to evaluate cheaply.

## Results

| Project | Case | Before -> after |
|---|---|---|
| sass-lab | rmsnorm etc. in the cuda-oxide port | 9B engine check 172/220 identical positions -> IDENTICAL (commit `[revision omitted]`) |
| sass-lab | paged8_g6/g8 FP8 attention | 1-2 ulp off on 2-3 elements -> bit-exact (the tested revision) |
| dsx | fused q_b RoPE | inexact on sm_86 (1 ulp, ~700/4,096 values), exact on sm_120; left off |

## Tradeoffs and pitfalls

- Random-input harness tests can hide it. sass-lab's per-kernel random rows passed rmsnorm; only the end-to-end 9B
  engine comparison caught the difference.
- Check bit-equality on every target architecture. dsx's lesson: "check bit-equality on the 3090, not only the
  5090".
- dsx never confirmed that disabling the q_b fusion removed its whole KL shift (window 35 base KL 0.160876 vs
  0.170395 with steps Y-Z-W-T); the final deployment report kept that caveat open.
- Explicit intrinsics constrain the optimizer slightly (no reassociation, no re-contraction); keep them to paths
  that have a bit-exact contract.
- Separately from contraction, LLVM did not unroll strided loops of pure `ptx_asm!` loads the way nvcc does; that
  was a speed problem in the same port, not a numerics one.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<../low-level-gpu/typed-rust-kernels-cuda-oxide.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Second --fmad=false kernel image for FFMA-throttled mining GPUs](<../low-level-gpu/nofma-kernel-image-for-ffma-throttled-gpus.md>)
- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory](<./fast-rope-sincos-range-reduction.md>)

<!-- END GENERATED REFERENCES -->
