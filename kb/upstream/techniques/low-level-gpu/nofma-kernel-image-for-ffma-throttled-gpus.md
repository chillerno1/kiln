---
id: nofma-kernel-image-for-ffma-throttled-gpus
name: Second --fmad=false kernel image for FFMA-throttled mining GPUs
category: low-level-gpu
secondary_categories:
  - numerics
  - multi-gpu
summary: Build the CUDA kernels twice, once with FMA contraction disabled, and load the no-FMA image
  per GPU at run time on cards like the CMP 170HX whose FFMA rate is crippled, chosen by hand or by
  a startup timing of a decode GEMV.
hardware:
  - NVIDIA CMP 170HX (GA100 mining SKU)
  - RTX 3090 (sm_86)
hardware_features:
  - FFMA throttle on mining SKUs
  - nvcc --fmad=false
  - per-context module loading (one fatbin per GPU)
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - explicit-fma-chains-rounding-match
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - exact-fp32-router-ffma-tiny-m
projects:
  - project: dsx
    status: opt-in
    date: 2026-11-24
    result: unmeasured in repo docs; docs/dspark.md states a CMP 170HX decodes faster without FMA. auto
      mode keeps the no-FMA image only if it is at least 3% faster on an 8192x5120 Q8 decode GEMV
lineage:
  origin: "outside contributor butterwecksolutions, in dsx PR #33 (DSpark speculative decoding), for
    an RTX 3090 + CMP 170HX workstation"
  credit:
    - butterwecksolutions
  confidence: high
  source_urls: []
---

## What it does

NVIDIA's CMP 170HX is a GA100-based mining card with 64 GB that dsx users pair with an RTX 3090 (as an aux GPU
holding experts or the DSpark draft model). The card's FFMA (fused multiply-add) throughput is cut down in hardware
while separate FMUL and FADD are not, so any kernel where nvcc contracted `a*b+c` into FFMA runs slowly on it. dsx
builds a second copy of all its kernels with FMA contraction disabled and loads that copy only on the GPUs that
benefit, leaving every other GPU on the normal image.

## How it works

**Build.** `nvidia/build.rs` constructs the normal nvcc command, then clones it and appends `--fmad=false`. With the
cargo feature `nofma` it compiles `src/kernels/dsx.cu` a second time into `$OUT_DIR/dsx_nofma.fatbin`; without the
feature it writes an empty file so `include_bytes!` still works. The second pass roughly doubles kernel build time,
which is why it is a feature.

**Load per GPU.** `gpu.rs` embeds both images (`KERNEL_IMAGE`, `KERNEL_IMAGE_NOFMA`). Each `Gpu` owns its own CUDA
context and module, and `Gpu::new_with(ordinal, nofma)` loads one image or the other, so a 3090 and a CMP in the same
process run different code for the same kernel names. `nofma_for(ordinal)` decides:

- `DSX_NOFMA` unset: false everywhere (the default).
- `DSX_NOFMA=1,2`: the listed GPU ordinals load the no-FMA image.
- `DSX_NOFMA=auto`: `pick_kernels` times both images per GPU at startup, before the model's contexts load kernels.
- If the build lacks the second image, it warns once and uses the normal kernels.

**Auto pick.** For each GPU it builds both images side by side and times `gemv_q8r` on an 8192 x 5120 Q8 matrix
(attention-sized decode GEMV). It warms up for 300 ms, alternating the two, because an idle GPU starts at a low clock
and ramps within about 100 ms; the first version timed both at the same low clock and could not tell them apart.
Then six rounds of 40 launches each, keeping the minimum per image. The no-FMA image is chosen only if it is at least
3% faster (`us[1] < 0.97 * us[0]`), and the choice is printed per GPU.

## Why it fits the hardware and the model

dsx's decode GEMVs dequantize weights and accumulate in FP32 with many multiply-adds per byte, so on a card where
FFMA is throttled they turn compute-bound. Splitting each FFMA into FMUL + FADD issues two instructions instead of
one, which is a loss on any normal GPU and a win only where FFMA is artificially slow. Selecting by timing rather than
by device name also covers other cut-down SKUs without a table.

## Results

No before/after numbers are recorded in the repo docs. `docs/dspark.md` documents the knob with "A CMP 170HX
throttles FFMA and decodes faster without it", and the auto mode's 3% threshold means it only engages where the gain
is clear.

## Tradeoffs and pitfalls

- Numerics change. Without contraction every `a*b+c` rounds twice, so outputs on the no-FMA GPU are not bit-identical
  to the FMA image. Any test that compares a GPU's output to a reference bit for bit, or two GPUs to each other,
  must account for which image each GPU loaded. Kernels that rely on explicit `fmaf()` or inline FFMA keep them;
  `--fmad=false` only stops the compiler from contracting separate multiplies and adds.
- Time the pick after warm-up and interleave the two candidates; otherwise clock ramp-up hides the difference.
- The second image doubles nvcc time, so it stays behind a cargo feature.
- The reviewer noted the change rode in on an unrelated PR (#33, DSpark) together with other knobs; it was accepted
  because `pick_kernels` returns at once unless `DSX_NOFMA=auto` is set and the build carries the image.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [FMA contraction differences and explicit fma chains](<../numerics/explicit-fma-chains-rounding-match.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)

<!-- END GENERATED REFERENCES -->
