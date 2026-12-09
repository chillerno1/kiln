---
id: reference-ptx-table-extraction
name: Extract lookup tables byte-for-byte from reference PTX
category: quant-weights
secondary_categories:
  - methodology
summary: "When porting quantized-weight kernels to a new toolchain, copy the quant grids, sign
  tables and codebooks out of the reference compiler's PTX (where they appear as initialized .global
  arrays) into generated statics, so the tables are guaranteed identical, including whichever #if
  branches the reference build took."
hardware:
  - any CUDA GPU
hardware_features:
  - initialized .global arrays in PTX
  - ld.global.nc loads
model_features:
  - GGUF iq-quant grids (iq2xxs/iq2xs/iq2s, iq3xxs/iq3s, iq1s), ksigns/kmask tables, iq4_nl codebook
models: []
bottleneck: quality
related:
  - tiled-gguf-mma-layout
  - gguf-native-block-decoders
  - ggml-iq-codebook-expert-kernels
  - golden-reference-kernel-parity-gates
  - match-reference-rounding-points
  - hand-written-ptx-engine
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: 9 ggml tables reproduced bit-exact from corpus/build/qwen35.ptx (verified by a probe kernel)
lineage:
  origin: The tables are ggml's (llama.cpp ggml-common.h), carried into pocket-engine's quant.cuh;
    extracting them from the compiled PTX rather than transcribing the C source is original to the
    sass-lab port.
  credit:
    - ggml / llama.cpp authors (tables)
    - project contributors (SASS Lab session)
  confidence: medium
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

GGUF's iq-quant formats decode through large constant tables: 8-byte grid entries for iq2, 4-byte entries for iq3
and iq1, sign and mask tables, and the 16-value iq4_nl codebook. A port that retypes these from `ggml-common.h`
risks transcription errors, and it can also pick the wrong variant, since the header has `#if` branches (for example
a GPU-specific `iq1s_grid_gpu`). sass-lab's Rust port of pocket-engine's kernels instead reads the tables out of the
reference nvcc build's PTX, which contains exactly the bytes the reference kernels use.

## How it works

`gen_quant_tables.py` takes the reference PTX (default `corpus/build/qwen35.ptx`) and, for each table name, matches
the line

```
.global .align N .b8 <name>[<bytes>] = {b0, b1, ...};
```

It pads the byte list with zeros to the declared size (the initializer can be shorter), regroups the bytes
little-endian into the element type (u8, i8, u32 or u64), and writes `pub static NAME: [T; N] = [...]` into
`src/quant_tables.rs` with a do-not-edit header. Tables extracted: `kmask_iq2xs`, `ksigns_iq2xs`, `iq2xxs_grid`,
`iq2xs_grid`, `iq2s_grid` (u64), `iq3xxs_grid`, `iq3s_grid` (u32), `kvalues_iq4nl` (i8), `iq1s_grid_gpu` (u32). The
script exits with an error if any table is missing, so a changed reference build cannot silently drop one.

On the Rust side, a plain `static [T; N]` with an initializer lowers to a `.visible .global` array that keeps its
data, under a hashed name (`__device_global_<hash>_N`), so it cannot collide with the CUDA side's tables when the two
are linked. cuda-oxide's `ConstantMemory` could not hold initializers (zero placeholder only), so it was not usable
for these tables. nvcc reads both weights and tables with `.nc` loads, and the port planned to match that.

## Why it fits the hardware and the model

The goal of the sass-lab port is bit-exact parity with the reference kernels, and table bytes are the easiest place
to lose it silently: a wrong grid entry produces plausible but wrong weights for a fraction of blocks. PTX is the
one artifact that holds the tables after preprocessing, as the reference compiler saw them.

## Results

All nine tables were regenerated from the reference PTX and checked with a probe kernel (since removed). The status
note records that the port was paused on 2026-10-13 at the project's request (GPU in use) with the tables done and the
decoders designed but not yet written. No speed result applies.

## Tradeoffs and pitfalls

- The extraction depends on the reference build existing (`corpus/build` is a symlink to the main checkout's build in
  the worktree) and on nvcc's PTX formatting; the script fails loudly rather than guessing.
- Constant memory cannot be used for initialized tables in cuda-oxide.
- Other bit-exactness rules from the same port: nvcc emits `mul.f32` + `sub.f32` for `d*q - mn` and ptxas fuses them
  into FFMA, while LLVM emits `fma` directly, so results match; keep the C++ evaluation order in the iq formats, for
  example `(hf(d) * (0.5f + x)) * 0.25f`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Hand-written PTX inference engine with no CUDA runtime libraries](<../low-level-gpu/hand-written-ptx-engine.md>)

<!-- END GENERATED REFERENCES -->
