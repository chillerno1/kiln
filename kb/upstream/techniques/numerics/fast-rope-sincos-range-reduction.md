---
id: fast-rope-sincos-range-reduction
name: "Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory"
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Reduce RoPE angles mod 2*pi with a 3-part Cody-Waite constant and call the MUFU __sincosf
  (about 5e-7 absolute error) instead of the accurate sincosf, or, when bit-exactness with libdevice
  is required, use a sincosf whose Payne-Hanek slow path selects from registers so the kernel keeps
  no local-memory stack frame.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - MUFU.SIN / MUFU.COS
  - local memory (stack frame)
  - FFMA
model_features:
  - RoPE on sliding-window attention layers
  - contexts up to 1,048,576 positions
  - vision-tower rotary embedding
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
  - Qwen3.5 vision tower (pocket-engine kernels ported to Rust)
bottleneck: latency/launch
related:
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - explicit-fma-chains-rounding-match
  - fused-qk-norm-rope-kv-store
  - typed-rust-kernels-cuda-oxide
  - native-vision-tower-mrope
  - move-thread-arrays-to-lds-to-avoid-spill
projects:
  - project: muse-kernel
    status: default
    date: unknown
    result: "vjeux's default; not measured alone. The team's follow-ups (register-retained coefficients,
      vector loads, FP32 RoPE table) lost or were neutral: d1s 0.969 / 0.998, table-only worker
      0.9975"
  - project: sass
    status: default
    date: 2026-10-13
    result: bit-identical to libdevice sinf/cosf with no stack frame (the port's 0-stack gate passes);
      nvcc's own build keeps a 32 B frame
  - project: muse-kernel
    status: default
    date: 2026-10-31
    result: vjeux keep +0.77% (combined change; table not isolated)
lineage:
  origin: Cody-Waite range reduction (Cody and Waite, 1980) and Payne-Hanek reduction are classic libm
    techniques; NVIDIA's libdevice uses both. The fast RoPE variant is vjeux's (okc-2026); the
    register-select Payne-Hanek port is original to sass-lab.
  credit:
    - vjeux (Christopher Chedeau)
    - the project team
    - Claude (SASS Lab session)
    - the project's Muse kernel team (re-measurement)
    - W. J. Cody and W. Waite (reduction method)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/vjeux/okc-2026
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

RoPE needs `sin` and `cos` of `position * inv_freq` for every rotated pair. With long contexts the angle gets large
(position up to 10^6 times an inverse frequency near 1 gives angles near 10^6 radians). The accurate `sincosf` then
has two costs: about 30 instructions of Cody-Waite reduction and polynomial on the normal path, and above |x| of
about 10^5 a Payne-Hanek reduction that multiplies by a long stored 2/pi and keeps its 7-word product in a local
array, which forces a stack frame (local memory). Two responses appear in our projects. When a few times 1e-7 of
absolute error is acceptable, reduce the angle yourself with a cheap 3-term reduction and use the hardware
`__sincosf`. When the result must match libdevice bit for bit, keep libdevice's algorithm but write the slow path so
it selects words from registers instead of indexing an array.

## How it works

**Fast path (vjeux, `OKC_FASTSC`).** The angle is built in FP32 exactly as the reference builds it,
`ang = (float)(seq + j) * inv_freq[i]`, then:

Round `ang / (2π)` to the nearest integer. Subtract that integer times each of the three parts of `2π` (6.25, 0.03318530693650246, and 2.430837753308879e-10), using successive FP32 fused multiply-add operations. The remaining angle is in the small range suitable for `__sincosf`; the split constants avoid losing precision during reduction.


The first constant 6.25 has 5 significant bits, so `kq * 6.25` is exact for |kq| < 2^19, which covers angles up to
about 3e6. The remainder is then accurate enough that the hardware sin/cos on [-pi, pi] gives about 5e-7 absolute
error. The coefficients are computed in the kernel prologue with straight-line `tfor` loops (no loop branches on the
once-path) into shared memory (`S.cs`, `S.sn`) while the first K/V tiles load.

**Register-select Payne-Hanek (sass-lab).** libdevice's `sinf`/`cosf` reduce by pi/2 with a 3-part constant
(`0xBFC90FDA`, `0xB3A22168`, `0xA7C234C5` in sass-lab's port) for |x| < 105,615 and otherwise multiply the mantissa
by six 32-bit words of 2/pi into a 7-word product and pick three consecutive words based on the exponent. libdevice
stores the product in a 28-byte local array and indexes it dynamically. sass-lab's `trig_reduce` computes the same
words into seven scalars and picks with a chain of selects (`if idx == 0 { w[k] } else if idx == 1 { w[k-1] } ...`),
so nothing goes to local memory. `sincosf(x)` then calls `trig_poly(q, r)` and `trig_poly(q + 1, r)` for the two
results. The output is bit-identical to libdevice.

## Why it fits the hardware and the model

MUFU.SIN/COS are single instructions with good accuracy on a reduced argument, so the only real work is the
reduction. In batch-1 decode the RoPE coefficients sit in the prologue, where every cold instruction adds latency
before the first MMA. The Muse model uses RoPE on its sliding-window layers with positions up to 1,048,576, so the
Payne-Hanek path would actually trigger. Local memory matters for a different reason in the sass-lab port: its gate
requires zero stack, and a stack frame in a small kernel costs local-memory traffic and registers for the frame
pointer.

## Results

vjeux ships `OKC_FASTSC=1` as the default; it was not timed alone in our records. The Muse team's variants on top of
it did not help: register-retained RoPE coefficients removed 9 SASS instructions with zero spills but measured
d1s 0.968847 warm and 0.997651 with cold instruction cache; explicit vector loads of the coefficients left the
emitted load widths unchanged (the incumbent already used LDS.128) and lost; an FP32 RoPE table worker measured
0.9975. sass-lab's register-select version met its zero-stack gate and stayed bit-identical to libdevice; nvcc's own
build of the same kernel has a 32-byte frame.

**Table variant (vjeux lineage, Oct 31, 2026).** vjeux's attention-board file keeps a constants-only FP32 RoPE table of 2^17 positions for guarded batch-1 sliding calls; the host bounds the table path, larger positions fall back to the arithmetic path, and the PyTorch fallback reads the frequency prefix. It shipped inside a +0.77% keep together with an aligned-vector full-verify stack, so its own share is not measured.

## Tradeoffs and pitfalls

- The fast path is not bit-exact with the reference's `sin`/`cos`. Use it only where the output's own precision
  (BF16, E4M3) swamps 5e-7, and only for angles within the exact range of the first constant (~3e6).
- Build the angle in the same precision as the reference (FP32 `pos * inv_freq` here). q4x instead computes the
  angle and its mod-2pi reduction in double for 1M-context drift reasons; see
  [avoid-slow-libm-and-fp64-in-hot-kernels](avoid-slow-libm-and-fp64-in-hot-kernels.md) for that tradeoff on GeForce.
- Fewer coefficient loads or fewer instructions in the prologue did not translate into speed; the team's traps file
  says not to retry those without new latency evidence.
- When porting libm code, dynamic indexing of small arrays is what creates local memory; replace it with selects.
- `erff` and other libdevice functions in the same port still come from libdevice via `#[device] extern`; only
  the trig path was rewritten.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Avoiding slow libm transcendentals and FP64 in hot kernels](<./avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [FMA contraction differences and explicit fma chains](<./explicit-fma-chains-rounding-match.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<../launch-fusion/fused-qk-norm-rope-kv-store.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<../low-level-gpu/typed-rust-kernels-cuda-oxide.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<../low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md>)

<!-- END GENERATED REFERENCES -->
