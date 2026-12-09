---
id: funnelshift-trellis-state-extract
name: Trellis state extraction with one 32-bit funnel shift
category: quant-weights
secondary_categories:
  - low-level-gpu
summary: For integer-bit EXL3 trellis rates, pull a group of overlapping 16-bit trellis states out
  of the packed tile stream with one __funnelshift_r across two adjacent 32-bit words, then peel the
  states off with plain shifts, instead of building a 64-bit value per group.
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - SHF funnel shift (__funnelshift_r)
  - 32-bit integer shifts
  - dp4a / hfma2 in the following codebook decode
model_features:
  - Hadamard-rotated routed experts stored as EXL3 trellis tiles
models:
  - Qwen4-35B-A3B
bottleneck: compute
related:
  - integer-k-trellis-branchless-decode
  - exl3-qtip-trellis-quant
  - exl3-trellis-mma-decode-gemv
  - trellis-tile-position-order-for-gemv
  - t16-trellis-codebook
  - magic-number-byte-perm-dequant
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: No isolated number; part of the SM86 trellis decode/MMA kernels shipped in 5ecd2a1 (k2=8
      path) and 7b5b120 (k2=4,6,10,12 paths)
lineage:
  origin: Original to q4x as far as our sources show. The bit layout and the 64-bit merge-and-shift it
    replaces are exllamav3's (turboderp), which q4x matches bit for bit; the funnel shift
    specialization is not cited from anywhere.
  credit:
    - the project team / q4x agents
    - turboderp (exllamav3 trellis layout)
  confidence: medium
  source_urls:
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/turboderp-org/exllamav3
---

## What it does

In a QTIP/EXL3 bitshift trellis, every weight's state is a 16-bit window of a tile's packed bit stream, and
neighbouring windows overlap: at K bits per weight, state t is the 16 bits ending at bit (t+1)*K. Before the
codebook (`3inst`, `mcg` or `mul1`) can turn a state into a weight, the kernel has to extract those windows. The
generic way, used in exllamav3 and kept by q4x for half-integer rates, glues two 32-bit words into a 64-bit value and
shifts it. q4x's integer-rate paths do the same extraction with 32-bit funnel shifts, which compile to one `SHF`
per group and keep everything in 32-bit registers.

## How it works

The decoder `exl3_dq8<K2, CB>` produces 8 consecutive weights from a 16x16 tile whose stream is `4 * K2` u32 words
(`K2` is twice the bit rate, `KA = K2 >> 1` the integer bits). Four consecutive states span `3*KA + 16` bits.

- **KA <= 5 (k2 = 4, 6, 10: 2, 3, 5 bpw).** `3*KA + 16 <= 31`, so four states fit in one 32-bit window. For each
  group of 4, compute the stream bit where the group starts (`b0 = (toff + 257) * KA - 16`, wrapping modulo the
  stream), load the two words that cover it, and take `v = __funnelshift_r(b, a, s2)`. The four states are then
  `v`, `v >> KA`, `v >> 2*KA`, `v >> 3*KA`, each masked to 16 bits by the codebook call.
- **KA == 4 (k2 = 8: 4 bpw).** Eight weights advance exactly 32 bits, so each group of 8 ends on a word boundary:
  the code reads that word `b` and the previous word `a`, takes five states from `b` alone (`b`, `b >> 4` ...
  `b >> 16`) and the other three from one `__funnelshift_r(b, a, 20)` (`s`, `s >> 4`, `s >> 8`).
- **KA == 6 (k2 = 12: 6 bpw).** `3*6 + 16 = 34` bits does not fit, so each group of 4 takes two funnel shifts (the
  last state either from a second funnel shift or a plain shift of the high word).
- **Half-integer KA + 0.5 (k2 = 9, 11).** Kept as exllamav3's `dq8_half` 64-bit merge-and-shift, for bit-exactness
  with the reference.

The extracted states go straight into `exl3_decode_2<CB>` (for `mul1`: multiply by 0x83DCD12D, `dp4a` byte sum,
`hfma2` scale and bias), and the results feed FP16 `mma.sync` fragments.

## Why it fits the hardware and the model

The trellis inner loop on sm_86 is ALU-bound once weights are staged in shared memory: per weight it needs bit
extraction, a 32-bit multiply, a `dp4a` and an `hfma2`. A 64-bit shift of two 32-bit registers can cost a pair of
shifts plus an OR in the generic case; `SHF.R` does the windowed extraction in one instruction. Integer bit rates make
the group arithmetic compile-time constant and branchless, which is why q4x favoured integer `k2` values for decode
(see [integer-k-trellis-branchless-decode](<./integer-k-trellis-branchless-decode.md>)).

## Results

No isolated measurement exists. The paths shipped in two commits: 5ecd2a1 (2026-12-03, the dual-3090 engine with the
k2 = 8 fast path) and [revision omitted] (2026-12-04, SM86 tensor-core kernels, adding the k2 = 4, 6, 10, 12 paths). The
harvest record attributed it to c8ddf5b (N64 trellis MMA, 2026-12-04), but `git log -S__funnelshift_r` shows that
commit did not touch the funnel shift code.

## Tradeoffs and pitfalls

- Only integer rates benefit; half-integer rates keep the 64-bit path to stay bit-identical with exllamav3.
- nvcc often lowers a 64-bit merge-and-shift of two 32-bit words to a funnel shift by itself, so the gain over the
  generic code may be small on some builds. Check the SASS before crediting a speedup to this.
- The word indices wrap modulo `NWORDS` (the stream is circular); the first states of a tile read from the end of
  the stream.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [Integer-bit trellis rates for branchless GPU decode](<./integer-k-trellis-branchless-decode.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [Column-major position order inside 16x16 trellis tiles](<./trellis-tile-position-order-for-gemv.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)

<!-- END GENERATED REFERENCES -->
