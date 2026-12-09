---
id: q4x-aligned-json-header-container
name: "Single-file Q4X container: magic + JSON header + 64-byte-aligned mmap tensor sections"
category: serving-system
secondary_categories:
  - offload-memory
  - quant-weights
summary: "One custom binary format for every weight pack (quantized experts, Q8 dense, BF16 tables,
  PLE, drafter, MTP, tokenizer assets): a 16-byte preamble, a JSON tensor table with exact HF names,
  then 64-byte-aligned raw blobs that the loader mmaps and madvises directly."
hardware:
  - any (NVMe + host RAM)
  - RTX 3090 (sm_86) x2 on the test machine box
hardware_features:
  - mmap
  - madvise
  - 64-byte aligned zero-copy sections
model_features:
  - many heterogeneous tensors (trellis experts, Q8_0 dense, BF16 PLE n-gram table, drafter, MTP
    layer)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - gguf-container-custom-types-single-file
  - header-only-manifest-byte-range
  - background-page-cache-prewarm-mmapped-tables
  - readahead-tuning-for-mapped-weights
  - native-single-binary-engine
  - sidecar-gguf-and-fp4-to-mxfp4-repack
  - direct-io-parallel-pread-pinned-staging-loader
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: Amalgams of 67.93 GB (lossless BF16 PLE) and 48.73 GB (Q8_0 PLE) served with zero extra
      flags; Hugging Face Xet dedupe made the 67.9 GB upload 78 MB of net-new data
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Real Qwen3.8-Flash-Next packs (main + PLE + MTP, ~118 GB) load in 35.5 s on the test machine
lineage:
  origin: "Original to q4x: designed by the project's q4x agent swarm (quant-lab and engine-core
    agents) in early December 2026; the single-file amalgam was the project's request; qfnx
    inherited the format unchanged."
  credit:
    - the project team
    - q4x agent swarm (quant-lab, engine-core agents)
  confidence: high
  source_urls: []
---

## What it does

The q4x engine for Qwen4-35B-A3B needs a dozen kinds of tensors: EXL3-style trellis experts, Q8_0 dense weights, a
lossless BF16 tier, a 20B-parameter per-layer n-gram embedding (PLE) table, embeddings, a DFlash2 drafter with its
selector and draft vocabulary, an MTP layer, an expert-rank file and the tokenizer. Shipping these as separate
safetensors, GGUF and checkpoint files made deployment fragile: every server start needed the right set of paths and
flags.

The Q4X v1 container puts any subset of these in one file with a self-describing JSON header and raw tensor data at
64-byte-aligned offsets. The loader maps the file and hands tensor slices to the GPU upload path or to host-side code
without parsing or copying. `pack_amalgam.py` can then fold everything into one "amalgam" file so `q4x serve` runs
with no flags at all.

## How it works

The wire layout (little-endian; from `qfnx-core/src/format.rs`, identical in q4x):

| Bytes | Content |
|---|---|
| 0..4 | magic `b"Q4X\0"` (bytes `51 34 58 00`) |
| 4..8 | `u32` version = 1 |
| 8..16 | `u64` JSON header length H |
| 16..16+H | UTF-8 JSON header |
| 16+H..data_base | zero padding, `data_base = align64(16 + H)` |
| data_base..EOF | raw tensor payloads, each offset relative to `data_base` and 64-byte aligned |

The JSON header carries `format = "q4x"`, `version`, an `arch`/`model_type` tag per pack kind (main, `_ple`,
`_vision`, `_mtp` in qfnx), the full HF `config`, free `metadata`, optional `external_assets`, and a `tensors` map from
the exact Hugging Face tensor name to `{dtype, shape, offset, nbytes, meta?}`. Supported dtypes are BF16, F16, F32,
I64, Q8_0, Q8_0_GPU, TRELLIS and INT4_G128. TRELLIS tensors carry their decoding parameters in `meta`, for example
`{k2: 8, codebook: "t16", layout: "dsx_stored", tile_order: "col_major", had_k: 128, had_n: 128}` plus the
Hadamard sign vectors `suh`/`svh`. Stacked `[E, N, K]` expert tensors are stored as back-to-back 64-byte-aligned
per-expert slices, and a per-expert `k2` override lets one tensor mix bit widths.

The writer streams tensors in order and finishes with an atomic rename, so a crashed pack never leaves a valid-looking
partial file. The reader (`Q4xFile` in q4x, the same type in qfnx) mmaps the whole file, validates magic, version and
alignment, and exposes slices; hot tensors are `madvise`d before upload. Keeping exact HF names means calibration,
evaluation and loader code all share one name space with the source checkpoint.

The amalgam is a packing convention on top: the engine looks up `dflash2.*`, `mtp.*`, the draft vocabulary ids and the
expert ranking inside the main file instead of in sibling files. The modular files are still published next to it, so a
user who already has `Qwen/Qwen4-35B-A3B` downloads only the 24.5 GB `qwen4-best.q4x` and reuses the PLE from the base.

## Why it fits the hardware and the model

the test machine box serves from two RTX 3090s with 128 GB of host RAM, and the PLE table and cold experts live in host RAM.
A format that is already in the layout the kernels want (trellis tiles, Q8_0 blocks) lets the loader go straight from
page cache to pinned upload with no per-tensor conversion. 64-byte alignment matches cache lines and keeps vectorized
reads and `cudaMemcpy` sources aligned. For a model with this many tensor kinds, one JSON header is also easier to
version than GGUF's fixed type enum (compare [gguf-container-custom-types-single-file](<./gguf-container-custom-types-single-file.md>), which took the other road).

## Results

| Project | Measure | Value |
|---|---|---|
| q4x | Amalgam with lossless BF16 PLE (`qwen4-35b-a3b-amalgam.q4x`) | 67.93 GB, aimed at 128 GB+ RAM hosts |
| q4x | Amalgam with Q8_0 PLE (`...-amalgam-pleq8.q4x`) | 48.73 GB, aimed at 64 GB RAM hosts |
| q4x | Modular backbone `qwen4-best.q4x` | 24.5 GB |
| q4x | Net-new upload of the 67.9 GB amalgam to Hugging Face | 78 MB (Xet chunk dedupe against already-uploaded pieces) |
| qfnx | Load of real Qwen3.8-Flash-Next packs (~118 GB) on the test machine | 35.5 s |

The Xet figure is a side effect worth knowing: because the amalgam's 64-byte-aligned blobs are byte-identical to the
modular files' payloads, Hugging Face's content-defined chunking deduplicated almost all of it.

## Tradeoffs and pitfalls

- An amalgam is one large download (67.9 GB). Keep publishing the modular pieces for users who already hold the base
  model or the PLE table.
- qfnx's `DESIGN.md` described the magic as ASCII `Q4X0`; the actual inherited bytes are `Q4X` followed by NUL. The
  qfnx spec now states this explicitly. Write magic checks against bytes, not a string literal someone retyped.
- The format is not self-describing about layout beyond what `meta` says. The T16 trellis codebook is distinct from
  q4x's `mul1`, so qfnx stores the codebook and tile order explicitly and its spec warns that q4x shapes cannot be
  reused blindly.
- qfnx's loader accepts both meta spellings and both HF and `V.*` vision names; once several producers write the
  format, the reader ends up carrying aliases.
- In q4x the BF16 PLE shards, the embedding and the vision tower were at first left in the HF safetensors and
  referenced through the header's `external_assets` field; the amalgam (`pack_amalgam.py`) later folded the PLE table
  and the drafter into the one file. qfnx instead packs its PLE (Q8_0), vision and MTP as separate Q4X containers.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<./gguf-container-custom-types-single-file.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Native single-binary inference engine with no Python on the serving path](<./native-single-binary-engine.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)

<!-- END GENERATED REFERENCES -->
