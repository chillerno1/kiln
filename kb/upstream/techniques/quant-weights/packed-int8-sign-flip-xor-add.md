---
id: packed-int8-sign-flip-xor-add
name: Packed int8 sign application by XOR plus add-one
category: quant-weights
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: Negate the int8 codebook magnitudes in a packed 32-bit word lane by lane with (g ^ m) + (m
  & 0x01010101), where m is 0xFF in negative lanes, instead of __vsub4; one 32-bit add is safe
  because no negated byte can carry into its neighbour.
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - LOP3
  - IADD3
  - int8 mma.sync tensor cores
model_features:
  - IQ2_XXS codebook experts (grid magnitudes 8/25/43 with a 7-bit sign index per 8 weights)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - ggml-iq-codebook-expert-kernels
  - iq2xxs-fourth-expert-tier
  - unsigned-offset-vnni-signed-codebook
  - gptq-error-feedback-on-iq-codebooks
  - iq1s-delta-shift-fold-activation-sums
projects:
  - project: dsx
    status: superseded
    date: 2026-10-20
    result: "RTX 3090, IQ2 gate x6 tile: 50 -> 49 us; IQ2 expert kernels later superseded as default by
      T16 trellis experts"
lineage:
  origin: Standard two's-complement identity (-g = ~g + 1) applied to packed bytes; its use in dsx's
    IQ2 tile decoder is original to dsx (the tested revision, project contributors).
  credit:
    - project contributors (dsx)
  confidence: high
  source_urls: []
---

## What it does

llama.cpp's IQ2_XXS format stores each group of 8 weights as an index into a 256-entry grid of unsigned magnitudes plus a 7-bit index into a table of sign patterns. A GPU kernel that feeds int8 tensor cores looks up four magnitudes as one packed 32-bit word g and four sign bytes as a mask word m (0xFF in each lane whose weight is negative, 0x00 otherwise), and has to produce the four signed int8 values. dsx's tile kernel did this with `__vsub4(g ^ m, m)`. On sm_86 the per-byte SIMD intrinsics are not single instructions, so the sign step cost several ALU ops per word in the hottest loop.

The replacement is

```
signed4 = (g ^ m) + (m & 0x01010101u);
```

In a negative lane, `g ^ 0xFF` is `~g`, and adding 1 gives `~g + 1 = -g` in two's complement. In a positive lane both terms leave g unchanged. Because the add is one 32-bit integer add, it is correct only if no lane carries into the next.

## How it works

The carry argument, lane by lane:

- Positive lane (m byte 0x00): `g ^ 0 = g`, plus 0. No carry.
- Negative lane (m byte 0xFF): `~g` is at most 0xFE when g >= 1, so `~g + 1` is at most 0xFF. No carry out of the byte.
- The only failing case is g = 0 in a negative lane: `~0 + 1 = 0x100` carries into the next byte. IQ2_XXS grid magnitudes are 8, 25 and 43, never 0, so it cannot happen. The commit message phrases the condition as "magnitudes <= 43", which also guarantees the result fits int8.

In dsx the decoder is a small lambda inside `tile_iq2`: the grid half-word comes from a shared table `G32[2*gi + hf]`, the sign mask from `S32[2*si + hf]`, and the result goes straight into `mma32(...)` as an int8 A operand. The compiler emits a LOP3 for the XOR, a LOP3 (or folds the AND) for `m & 0x01010101`, and one IADD3.

The same file uses a related no-carry trick for Q3_K tiles: `((A >> 2s) & 0x03030303) | ((NA >> s) & 0x01010101) * 0xfc` builds `low2 - 4` as a signed byte in lanes whose high bit is clear (NA is the inverted high-bit mask). Multiplying a 0/1 byte by 0xFC cannot spill across lanes, and OR equals add because the low two bits are free.

## Why it fits the hardware and the model

The int8 tensor-core path on Ampere makes the MMA itself cheap, so the integer decode around it (grid lookup, sign application, scale) sets the kernel's speed at small batch. Ampere and later GPUs dropped most native per-byte video instructions, so `__vsub4` and friends compile to multi-instruction sequences; a 32-bit add is a single IADD3. The trick needs a codebook whose magnitudes are never zero and fit in 7 bits. IQ2_XXS qualifies, and so does any other IQ grid once you check that none of its magnitudes is 0; a scalar format with a zero level does not, unless zero is excluded from negation.

## Results

| Project | Conditions | Result |
|---|---|---|
| dsx `tile_iq2` | RTX 3090, gate projection x6 tile, IQ2_XXS experts of DeepSeek-V4.1-Flash | 50 -> 49 us |

The gain is small (about 2%), which is typical of a one-op-per-word saving in a loop that also does table lookups and MMAs. dsx's IQ2 expert path was later superseded as the default by T16 trellis experts, but the kernel remains in the tree.

## Tradeoffs and pitfalls

- **Zero magnitude breaks it.** If any grid value in a negated lane can be 0, the +1 carries into the next byte and corrupts it silently. Check the codebook, or keep `__vsub4` for formats with a zero level.
- **Magnitudes above 127** would also produce wrong int8 results; the identity gives the correct 8-bit pattern but it no longer represents the intended signed value.
- **Mask convention.** The mask must be exactly 0xFF or 0x00 per byte; a sign table storing 0x80 or 0x01 needs converting first.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [IQ2_XXS as a fourth per-expert allocator tier (codebook GPTQ)](<./iq2xxs-fourth-expert-tier.md>)
- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<../cpu-kernels/unsigned-offset-vnni-signed-codebook.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<../quant-calibration/gptq-error-feedback-on-iq-codebooks.md>)
- [IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums](<../cpu-kernels/iq1s-delta-shift-fold-activation-sums.md>)

<!-- END GENERATED REFERENCES -->
