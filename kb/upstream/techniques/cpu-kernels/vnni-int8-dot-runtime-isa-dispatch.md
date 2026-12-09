---
id: vnni-int8-dot-runtime-isa-dispatch
name: VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout
category: cpu-kernels
secondary_categories:
  - moe
  - quant-weights
  - serving-system
summary: dsx's CPU expert matvecs multiply int8 activations by low-bit weights with one kernel macro
  instantiated for AVX-VNNI, AVX-512 VNNI (on ymm) and AVX2 (vpmaddubsw + vpmaddwd, exact), plus a
  scalar reference, picked once at startup; each format's small activation vector is rearranged once
  per token so the huge weights are read straight from their file layout, and each weight row serves
  up to 8 tokens.
hardware:
  - i7-12700K (AVX2 + AVX-VNNI, no AVX-512)
  - i7-13700
  - Ice Lake Xeon (AVX-512 VNNI)
  - Zen 4/5 (AVX-512 VNNI)
  - Zen 2/3 and Haswell to Comet Lake (AVX2 only)
hardware_features:
  - "vpdpbusd: AVX-VNNI _mm256_dpbusd_avx_epi32 and AVX-512 VNNI _mm256_dpbusd_epi32"
  - vpmaddubsw + vpmaddwd
  - BMI2 pdep
  - is_x86_feature_detected!
  - "#[target_feature] per-module codegen"
model_features:
  - MoE routed experts computed on the CPU from a RAM arena or mmapped GGUF
  - verify batches of up to 8 tokens
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - unsigned-offset-vnni-signed-codebook
  - avx2-exact-vpdpbusd-emulation-t16
  - ggml-kquant-iquant-cpu-expert-kernels
  - multi-token-cpu-gemv-weight-decode-reuse
  - t16-trellis-avx-vnni-fused-decode-gemv
  - iq1s-delta-shift-fold-activation-sums
  - per-arch-native-build-targets
  - thread-layout-from-affinity-mask
  - hardware-tuned-cpu-expert-host-avx512-ddr5
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "one P-core of the test machine, 64 rows x 5120 in L2, 1 token: Q2_0 15.4 GB/s vs llama.cpp
      8.7 (open PR #26348 9.2-9.6), IQ2_XXS 6.0 vs 5.2; llama.cpp faster on Q3_K (15.0 vs 12.7) and
      Q8_0 (42.5 vs 16.6); 8-16 threads from RAM hit 40-50 GB/s for every format; scalar fallback
      had been 9-25x slower on non-VNNI CPUs"
lineage:
  origin: "Kernel set and activation-layout scheme original to the project's dsx sessions (project
    contributors); runtime dispatch with AVX-512 VNNI and AVX2 variants contributed by Alekperov
    Fuad (GitHub fuad00) as PR #3 to the project team/dsx"
  credit:
    - Alekperov Fuad (fuad00)
    - project contributors (dsx)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp/pull/26348
    - https://github.com/ggml-org/llama.cpp/pull/29397
    - https://github.com/ggml-org/llama.cpp/pull/30036
---

## What it does

dsx computes 25-30% of DeepSeek-V4.1's routed expert picks on the CPU (on the test machine, the 2x RTX 3090 box), reading weights from
DDR4, so decode speed depends on how close the CPU matvecs get to RAM bandwidth. The kernels in
`nvidia/src/cpu/qdot.rs` quantize each token's activation to int8 in 256-blocks and dot it with GGUF weight rows of
several formats (Q2_0, ternary PTQ1_0, Q2_K, Q3_K, Q8_0, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S) using the u8 x s8
integer dot product.

Three ideas make up the kernel set:

1. **One kernel body, several instruction sets, chosen at run time.** The whole kernel set is a macro instantiated
   once per ISA; the only difference is the 4-byte dot-product primitive `dp`. Startup picks the best set the CPU
   supports, and `DSX_CPU_ISA` can force a lower one.
2. **Rearrange the activation, not the weights.** Each format's activation vector is laid out once per token to
   match how that format stores its bits, so the weights are consumed in their on-disk byte order with no shuffles.
3. **Reuse each weight row across up to 8 tokens** (`MAX_T = 8`), for verify and batched passes.

## How it works

### ISA dispatch

```rust
enum Isa { Vnni /* AVX2 + AVX-VNNI */, Vnni512 /* AVX2 + AVX-512 VNNI on ymm */, Avx2, Scalar }

isa_kernels!(vnni,    "avx2,avxvnni,fma,f16c,bmi2",               true,  |s,a,b| _mm256_dpbusd_avx_epi32(s,a,b));
isa_kernels!(vnni512, "avx2,avx512vnni,avx512vl,fma,f16c,bmi2",   true,  |s,a,b| _mm256_dpbusd_epi32(s,a,b));
isa_kernels!(avx2,    "avx2,fma,f16c",                            false, |s,a,b|
    _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a,b), _mm256_set1_epi16(1))));
```

Each instantiation is a module whose functions carry `#[target_feature(enable = ...)]`, so the compiler emits VNNI
only inside the VNNI modules. `Isa::supported()` checks `is_x86_feature_detected!` for avx2, fma, f16c and the
variant's extras (avxvnni + bmi2, or avx512vnni + avx512vl + bmi2). `isa()` caches the choice in a `OnceLock`,
trying Vnni, Vnni512, Avx2, Scalar in that order; a `DSX_CPU_ISA` request is honoured only if supported, and any
choice other than Vnni is printed to stderr. The AVX-512 variant uses the 256-bit (ymm) encoding of `vpdpbusd`, so
all three SIMD variants share the same 256-bit data layout. The third macro argument enables BMI2 `pdep` in the
IQ2_XXS index build on the VNNI paths; the AVX2 path uses a shift-and-or fold because `pdep` is microcoded on
Zen 1/2. Tests check every supported set against the scalar reference.

### Activation layout per format

From the header of `qdot.rs` (built once per token, so weights need no shuffles):

| Format | Activation layout | Bias correction |
|---|---|---|
| Q2_0 | per 128 activations (two blocks), byte `32k + 16j + m` = `q[64j + 4m + k]`, so bit-plane k of both blocks' `qs` (one ymm load) lines up with plane k of the activations | codes stored as `code - 1`; per-dword sums `q2n`, stored negated to seed the accumulator |
| PTQ1_0 | per 128-block, 160 bytes: plane n (32 bytes) = q at the weights of trit n of block bytes 0..32 (bytes 26..32 and the 5th trit of qh are zero slots) | `trit - 1`; negated per-dword sums `t1n` |
| Q3_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S | natural order | Q3_K's -4 from per-16 sums `s16` |

In `rows_q2_0` one 256-bit load holds the `qs` bytes of two 64-weight blocks (one per 128-bit lane). Four
`and`/`srli` pairs extract the four 2-bit planes, and four `dp` calls multiply each plane's 32 code bytes by 32
pre-arranged activation bytes. The accumulator starts from the negated offset sums, so the `code - 1` bias needs no
separate subtraction, and the two blocks' f16 scales and the token's activation scale are applied with one FMA per
128 weights. PTQ1_0 extracts trits without byte multiplies: `u = q ^ 0x80`, repeated `u <- 3u (mod 256)`, then
`trit = (u > -43) + (u > 42)`, which reproduces the decoder's `((q * 3^n) & 255) * 3 >> 8`.

This is the opposite of llama.cpp's repack path (`ggml/src/ggml-cpu/repack.cpp`, and the open VNNI PRs [#30036](<https://github.com/ggml-org/llama.cpp/pull/30036>) for
Q8_0/Q4_0 and [#29397](<https://github.com/ggml-org/llama.cpp/pull/29397>) for Q4_K), which rearranges weights once at load time. dsx's weights live in a RAM arena or are
read from the mmapped file, and a 256-element activation is cheap to permute once per token, so moving the shuffle
to the activation side costs almost nothing and keeps the weights in their file format.

### Multi-token reuse

Each kernel is generic over `T <= 8` token vectors: a weight row is loaded and decoded once, then `dp`'d against each
token's activation into `T` accumulators. Larger batches are split into passes of 8. See
[multi-token-cpu-gemv-weight-decode-reuse](multi-token-cpu-gemv-weight-decode-reuse.md) for the trellis version.

## Why it fits the hardware and the model

`vpdpbusd` does a u8 x s8 four-way dot product with i32 accumulate in one instruction; AVX2 needs `vpmaddubsw`
(u8 x s8 pair products to saturating i16) then `vpmaddwd` against ones. The two are exactly equivalent only if no
byte-pair sum leaves i16. dsx's formats all stay inside: the worst case is Q8_0's 2 x 128 x 127 = 32,512. On the
i7-12700K (Golden Cove P-cores, AVX-VNNI, no AVX-512) the VNNI form halves the multiply instructions, which matters
for formats that are instruction-bound per core. With 8-16 threads every format saturates DDR4 at one token, so the
per-core advantage shows up only for slow formats, verify passes with several tokens, and cores shared with a
hyperthread sibling.

## Results

**Per core, versus llama.cpp** (DSX AMD session, 2026-10-21, at the project's request): the test machine i7-12700K, P-core 0, one
thread, 64 rows x 5120 resident in L2, one token. dsx = the DeepSeek Quant V2 codebooks branch; llama.cpp = upstream
339f324 at `-march=native`, calling its `type_traits_cpu` vec_dot.

| Format | llama.cpp GB/s | dsx GB/s | Note |
|---|---|---|---|
| Q2_0 | 8.7 (open PR [#26348](<https://github.com/ggml-org/llama.cpp/pull/26348>): 9.2-9.6) | 15.4 | PR [#26348](<https://github.com/ggml-org/llama.cpp/pull/26348>)'s claimed ~3x seems to rely on AVX-512 the 12700K lacks; ~1.1x here |
| IQ2_XXS | 5.2 | 6.0 | both bound by codebook-decode instruction count, ~35 instructions per 32 weights in dsx |
| Q3_K | 15.0 | 12.7 | ggml's `ggml_vec_dot_q3_K_q8_K` is faster |
| Q8_0 | 42.5 | 16.6 | llama.cpp 2.6x faster; no routed expert uses Q8_0 in dsx |
| TQ1_0 vs PTQ1_0 | 8.0 | 8.5 | different formats |
| IQ1_S / IQ1_M | 4.1 / 4.2 | - | llama.cpp only |

**From RAM, multi-threaded** (cpubench quick, the test machine, 8-16 threads, T=1): Q2_0 49-50, PTQ1_0 47, Q3_K 46, IQ2_XXS
40-41, Q8_0 44-45 GB/s, all at the memory ceiling. End to end, the CPU kernels read 30-35 GB/s during decode. At
T=6 (verify) Q3_K drops to 38-40 GB/s, below RAM speed. The DeepSeek Quant session concluded that per-core gaps
barely affect one-token decode, and queued a port of ggml's Q3_K approach because quant v7 put 2,096 experts on Q3_K.

**Dispatch itself** ([revision omitted]): before it, every CPU without AVX-VNNI fell back to the scalar reference, which the
commit puts at 9-25x slower; DSX AMD's ticket summary for the project team called the PR "about 10x faster decode on CPUs without
AVX-VNNI" (a summary figure, no benchmark attached). The dsx session that merged it confirmed on an i7-13700 (AVX-VNNI) that the kernel
tests pass for every supported set, cpubench matched pre-PR speed, and a 64-token decode with the 2-bit model on the
5090 gave identical tokens at the same speed. No per-ISA speed table was recorded.

## Tradeoffs and pitfalls

- **Global target-cpu leaks VNNI everywhere.** Before [revision omitted] the crate built with `target-cpu=alderlake`, which let
  the compiler emit AVX-VNNI outside the kernels too; `cpu::moe` tests died with SIGILL on an Ice Lake Xeon. The fix
  was `#[target_feature]` per kernel module plus `target-cpu=native` in `nvidia/.cargo/config.toml`. The cost of
  `native` is that a binary built on one machine may not run on an older one; each host builds its own.
- **Cargo reads `.cargo/config.toml` relative to where it runs.** After a repo reorganization, builds from the repo
  root silently ignored `target-cpu`; the tested revision moved the config to the root.
- **AVX2 emulation is exact only below the i16 limit.** `vpmaddubsw` saturates pair sums. Every new format or bias
  must be checked against 32,767 (Q8_0's 32,512 is the current worst case); see
  [avx2-exact-vpdpbusd-emulation-t16](avx2-exact-vpdpbusd-emulation-t16.md).
- **pdep differs by vendor.** BMI2 `pdep` is fast on Intel and Zen 3+, microcoded on Zen 1/2. dsx enables it only on
  the VNNI variants, which Zen 1/2 never select.
- **Order matters on CPUs with both VNNI forms.** `isa()` tries Vnni before Vnni512, so a CPU with AVX-VNNI and
  AVX-512 VNNI uses the VEX form; both run on ymm, so this is a naming choice, not a speed loss.
- **Measure the real upstream kernel.** An earlier "llama.cpp IQ kernels run 14-20 GB/s" claim came from
  `bench/iqdot.c`, a synthetic reimplementation with random tables, and its figures were multi-threaded. The
  per-core table above was rerun against upstream llama.cpp's own vec_dot on the same core.
- **Per-core wins are not decode wins.** At one token, 8-16 threads saturate RAM for every format, so the 1.6x Q2_0
  advantage changes little in decode; it pays in verify passes, slow codebook formats and SMT-shared cores.
- **Activation layouts are per format.** Each new weight format needs its own activation permutation and offset
  sums, built in the per-token prepare step.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-cpu: add x86 VNNI Q2_0 dot product -- 3x speed improvement for VNNI-compatible CPUs](<https://github.com/ggml-org/llama.cpp/pull/26348>)
- [ggml-cpu: use AVX-512 VNNI+VBMI in the Q4_K 8x8 repack GEMM](<https://github.com/ggml-org/llama.cpp/pull/29397>)
- [ggml-cpu : add VNNI repack kernels for Q8_0 and Q4_0 on x86](<https://github.com/ggml-org/llama.cpp/pull/30036>)

## Related techniques

- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<./unsigned-offset-vnni-signed-codebook.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<./avx2-exact-vpdpbusd-emulation-t16.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<./ggml-kquant-iquant-cpu-expert-kernels.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<./iq1s-delta-shift-fold-activation-sums.md>)
- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)
- [Derive the CPU thread layout from the process affinity mask](<./thread-layout-from-affinity-mask.md>)
- [Hardware-tuned CPU-expert host: AVX-512 kernels, overclocked DDR5, O_DIRECT hugepage arena](<./hardware-tuned-cpu-expert-host-avx512-ddr5.md>)

<!-- END GENERATED REFERENCES -->
