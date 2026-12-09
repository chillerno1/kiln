---
id: host-precomputed-magic-division
name: Host-precomputed magic multiplier for device integer division
category: low-level-gpu
secondary_categories:
  - numerics
summary: When a kernel divides by a value that is fixed per launch (split count, k-stages per CTA),
  compute a magic multiplier (and shift) on the host and divide on the device with a multiply-high
  and shift instead of a multi-instruction division sequence; vjeux's OKC attention kernel uses
  ceil(2^32 / n_splits) with one __umulhi (IMAD.HI) in its cold once-per-launch path, replacing its
  own fdiv_i float-reciprocal division there, and sass-gemm uses a 64-bit multiply-shift for its
  producer's tile mapping.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
  - any CUDA GPU
hardware_features:
  - IMAD.HI / __umulhi
  - 64-bit IMAD.WIDE
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge attention decode)
bottleneck: latency/launch
related:
  - instruction-cache-hot-code-budget
  - decode-attention-instruction-diet
  - stream-k-and-tile-stealing
  - split-kv-split-count-policy
  - compile-time-shape-specialization
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: not measured on its own; part of vjeux's once-path instruction diet for cold-L2 small shapes
      (one IMAD.HI in place of fdiv_i, which the source calls ~20 instructions at this site and ~8
      in fdiv_i's own comment)
  - project: sass
    status: default
    date: 2026-10-13
    result: not measured on its own; removes the integer division from the MODE 1 producer's iteration
      -> (tile, k-stage) mapping on RTX 5090
  - project: muse-kernel
    status: default
    date: 2026-10-31
    result: vjeux keep +0.74% (stacked with FTZ and paired E4M3 conversions)
lineage:
  origin: Classic division by invariant integers using multiplication (Granlund and Montgomery, PLDI
    1994), the same idea as CUTLASS's FastDivmod. The specific uses here are vjeux's (okc-2026
    attention decode, flag comment credits his 'scout's census') and sass-gemm's own (the tested
    revision).
  credit:
    - Torbjörn Granlund and Peter L. Montgomery (method)
    - NVIDIA CUTLASS (FastDivmod)
    - vjeux / Christopher Chedeau (okc-2026)
    - sass-gemm session (the project team)
  confidence: medium
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

Integer division has no single hardware instruction on NVIDIA GPUs. `x / d` with a runtime `d` compiles to a sequence
of about 20 instructions (a float reciprocal estimate plus integer correction steps). When `d` is known on the host
before launch, as a split count, a tiles-per-CTA count or a k-stage count usually is, the host can precompute a
multiplier `m` (and a shift `s`) such that `x / d == (x * m) >> s` for every `x` the kernel will see. The device then
divides with a multiply-high and a shift.

This matters most in code that runs once per launch on a cold instruction cache (prologues, tile-to-work mappings),
where every instruction is fetched cold, and on producer paths that compute tile coordinates for every refill.

## How it works

**32-bit version, one `__umulhi` (vjeux's attention kernel).** The host computes

For split counts from 2 through 1024, the host supplies the unsigned reciprocal rounded upward, `ceil(2^32 / n_splits)`. Outside that range it supplies zero, indicating the fallback path.


and the device computes the per-split chunk size, a ceiling division, by folding the `+ n - 1` into the numerator:

The device first computes the number of 64-key tiles rounded up, adds `n_splits - 1`, then obtains the quotient from the high 32 bits of the product with the reciprocal. A zero reciprocal selects the fallback value. Multiplying the quotient by 64 converts tiles back to keys.


This replaced `chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits)` (still at line 2483 for the cluster path).
The source comment at the replacement says "one IMAD.HI instead of the ~20-instruction fdiv_i on the once-path
(scout's census)", while `fdiv_i`'s own comment says it is "~8 instructions instead of the ~20 of an integer
division". The two comments disagree on fdiv_i's cost; either way the magic multiply is one instruction.

`__umulhi` is one `IMAD.HI`. With `m = ceil(2^32 / n)`, the error term `e = m*n - 2^32` is below `n <= 1024 = 2^10`,
so `floor(x * m / 2^32)` equals `floor(x / n)` as long as `x * e < 2^32`; the source states exactness for
`ntl < 2^20` and `n_splits <= 1024`, and the host enforces `n_splits <= 1024`. `ns_magic = 0` (n = 1) falls back to
`chunk = ntl`.

The same file keeps a second cheap division for other cold code: `fdiv_i(x, d)`, floor division for
`0 <= x < 2^24` and `1 <= d < 2^24` through `__fdividef(1.f, float(d))` (MUFU.RCP) plus one correction step, about 8
instructions.

**64-bit version, exact for x < 2^24 (sass-gemm).** The host computes

For the K-stage divisor, use the full `K / BK` count in stream-K mode and divide that count by the number of splits otherwise. Let `l = ceil(log2(d))`. The host precomputes shift `32 + l` and multiplier `floor(2^(32+l) / d) + 1`.


and the MODE 1 any-thread producer maps an iteration to (tile, k-stage) with

The device multiplies the unsigned dividend by the precomputed multiplier in 64 bits and shifts the product right by the precomputed shift to obtain the quotient.


The multiplier can need 33 bits, so this is a 64-bit multiply (`IMAD.WIDE` and a shift), not a single `IMAD.HI`, but
it is still a few instructions instead of the division sequence. The comment states exactness for `x < 2^24`.

## Why it fits the hardware and the model

The Muse attention decode board is timed after an L2 flush, so a kernel's once-per-launch code is fetched from DRAM
on every timed replay (see [instruction-cache-hot-code-budget](<./instruction-cache-hot-code-budget.md>)). Every instruction removed from the prologue and the
split-mapping path is time saved at small batch sizes, where the whole kernel takes a few microseconds. vjeux applied
this along with other once-path cuts (compile-time folding of the one-tile-per-split case, out-of-line cluster code).

In sass-gemm the division sits on the producer's refill path, which must issue the next TMA load quickly; a 20-cycle
dependent chain there delays the load it feeds.

## Results

Neither project measured the division change alone. vjeux's source comment credits it to his "scout's census" of the
once-path's instruction count; the Muse team inherited it in the v298-based attention base. sass-gemm committed it
alongside a bit-exact comparison mode in my_bench (commit [revision omitted]), with no separate timing.

**Attention-board lineage (vjeux, Oct 31, 2026).** vjeux's guarded batch-1 sliding specialization used exact multiply-high partition division (`__umulhi` with constants such as 17043522u/134217728u/130150525u baked per shape), stacked with FTZ compilation and paired FP32-to-E4M3 cache conversions, for a +0.74% keep.

## Tradeoffs and pitfalls

- Exactness holds only over the range you prove. Both implementations state their range (x < 2^20 with n <= 1024;
  x < 2^24) and check the divisor on the host; enforce the numerator range too if inputs can grow (context length,
  K).
- `ceil(2^32 / n)` overflows 32 bits for n = 1; vjeux uses 0 as "no division" and the host guards `n >= 2`.
- A multiplier needing 33 bits forces a 64-bit multiply. If the numerator range is small, a 32-bit `ceil(2^32 / n)`
  form with `__umulhi` is cheaper.
- When the divisor is a compile-time constant, nvcc already does this; the trick is only needed for launch-time
  constants.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<./instruction-cache-hot-code-budget.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Split count and rows-per-block sizing for split-KV attention](<../attention-kernels/split-kv-split-count-policy.md>)
- [Compile-time specialization of launch shapes and kernel variants](<./compile-time-shape-specialization.md>)

<!-- END GENERATED REFERENCES -->
