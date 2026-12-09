---
id: cpu-expert-layout-word-transposes
name: Word-level transposes for expert weight-layout conversion at load
category: cpu-kernels
secondary_categories:
  - serving-system
  - quant-weights
summary: Convert expert codes between a portable row-major GGUF layout and a GPU kernel's
  lane-interleaved word layout by moving whole 32-bit words (2- and 4-bit codes) and sixteen 6-bit
  code pairs (3-bit codes) instead of one bit at a time, which made CB3 load conversion 116 -> 849
  MB/s on one core.
hardware:
  - Intel i7-13700 (one thread, conversion host)
  - 8x V100 (sm_70) target layout
hardware_features:
  - u128 shifts for 96-bit groups
  - whole-word copies
model_features:
  - "DeepSeek-V4.1 routed experts in three tiers: MXFP4 (4-bit E2M1), CB3 (3-bit codebook), CB2
    (2-bit codebook)"
  - one scale byte per 32 codes
  - "TP-8 slices: gate_up 576 x 5120, down 5120 x 288"
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - lossless-codec-exactness-gates
  - warp-interleaved-weight-layout
  - sm70-volta-port-without-cp-async
  - hybrid-gguf-mixed-tensor-recipes
projects:
  - project: volta
    status: default
    date: 2026-10-24
    result: "i7-13700, one thread, gate_up slice: CB3 load 116 -> 849 MB/s, export 111-118 -> 726 MB/s;
      CB2 1716 / 1837 MB/s; MXFP4 2475 / 2667 MB/s; ~4.3 single-core minutes to rebuild a ~220 GB
      mostly-CB3 payload"
lineage:
  origin: Original to the project's volta project (Codex sessions on the portable-quant format,
    October 2026). The doc records the scalar baseline, the predicted mechanism and the kill rule
    before the measurement.
  credit:
    - project contributors (volta)
  confidence: high
  source_urls: []
---

## What it does

volta stores DeepSeek-V4.1's routed experts in a portable GGUF file: each matrix's codes are packed row-major, low
bit first, `bits` per code, with one scale byte per 32 codes. Its V100 kernels want a different order: codes of a
32-row group are interleaved so that 32 lanes read adjacent 32-bit words. Converting between the two at load (and
back at export) is a pure permutation, but the first implementation moved each code one bit at a time and ran at
about 116 MB/s for the 3-bit tier. At that rate a ~220 GB payload needs half an hour of single-core work before the
model can start.

The faster converter keeps the same permutation and the same bytes but moves whole words and 6-bit code pairs.

## How it works

Take one row `r` and one 32-column unit `u`. Its 32 codes occupy exactly `bits` 32-bit words (`bits * 4` bytes) plus
one scale byte. The kernel layout stores word `w` of that row at

```
offset = ((group * bits + w) * 32 + lane(r % 32)) * 4        group = (r / 32) * units + u
lane(r) = 4 * (r >> 3) + (r & 3) + 16 * ((r >> 2) & 1)
```

so the 32 rows of a group sit side by side, word by word, in the lane order the GPU kernel expects. The scale byte
moves the same way (`os[group * 32 + lane] = scales[row_group]`).

- **2-bit and 4-bit codes.** The bits inside each word are already in the order the kernel reads, so conversion is a
  whole-word transpose: copy `bits` u32 words from the row to their lane slots. No bit is touched individually.
- **3-bit codes (CB3).** 32 codes are 96 bits, which do not fall on the same word boundaries in both layouts. The
  converter loads the 12 bytes as one u128, then treats the codes as 16 pairs of 6 bits. Pairs 0-14 go five per
  native word into bits 0-29 of words 0, 1 and 2. The 16th pair is split into three 2-bit pieces, one in the top two
  bits (30-31) of each of the three words. Export does the reverse.

Each 32-weight group still reads and writes `bits * 4 + 1` bytes, uses no extra buffer, and produces output
identical to the scalar version. The change removes up to 96 single-bit extract/insert steps per group.

## Why it fits the hardware and the model

The trick depends on the kernel layout keeping each row's bit order inside a word and only permuting whole words
across rows. When that holds, layout conversion becomes memcpy-like. For 3-bit codes, choosing 6-bit pairs (two
codes) keeps every move inside a u32 and leaves exactly 6 bits for the top bits of three words. A layout that
reorders bits within a word (bit planes, for example) would need real bit transposes, such as SIMD
movemask/shuffle tricks, and would not get this for free.

## Results

i7-13700, rustc 1.99.0 release build, one thread, cached synthetic matrices, 2026-10-24. Rates count code and scale
bytes once:

| Tier | gate_up 576 x 5120, load / export MB/s | down 5120 x 288, load / export MB/s |
|---|---:|---:|
| CB3, bit at a time (before) | 116.3 / 111.0 | 115.9 / 118.3 |
| CB3, word and pair moves | 849 / 726 | 852 / 723 |
| CB2, bit at a time (before) | 108.9 / 111.3 | 107.6 / 110.9 |
| CB2, whole-word transpose | 1716 / 1837 | 1638 / 1758 |
| MXFP4, bit at a time (before) | 132.3 / 141.2 | 131.7 / 141.8 |
| MXFP4, whole-word transpose | 2475 / 2667 | 2518 / 2657 |

The before rows come from the raw receipts (50 repeats); the after rows from 1,000 repeats.

For a ~220 GB mostly-CB3 payload that is about 4.3 single-core minutes of layout reconstruction or 5.1 minutes of
export conversion. Peak child RSS across the two screening processes was 18,184 KiB.

## Tradeoffs and pitfalls

- The numbers are CPU work estimates from cached fixtures. They exclude file I/O, GGUF directory parsing, GPU upload
  and scheduling. Eight concurrent loader threads were not measured, and the doc explicitly does not claim linear
  scaling.
- The doc set a kill rule before measuring: drop the change if any exact-layout test fails or if either CB3
  direction slows down. Exact round trips on both slice shapes passed before timing.
- Multipliers are per TP source slice and stored as exact u32 bits (`mul_bits`); the exporter must not merge or
  normalize them, or the lossless round trip breaks.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<../quant-calibration/hybrid-gguf-mixed-tensor-recipes.md>)

<!-- END GENERATED REFERENCES -->
