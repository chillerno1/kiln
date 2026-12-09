---
id: split-plane-q8-decode-gemv-uma
name: Split-plane aligned Q8_0 decode GEMV with multi-branch weight reuse on Apple Silicon UMA
category: metal4-nax
secondary_categories:
  - gemm-gemv
  - quant-weights
summary: "Repack 34-byte interleaved GGUF Q8_0 blocks once on upload into 64-byte-aligned split int8 quant and fp16 scale planes so each 32-lane Metal simdgroup streams 16-byte vector loads at 882-1,082 GB/s and reuses every weight read across CFG or small-batch rows."
hardware:
  - Apple M5 Ultra (64 GPU cores, 256 GiB unified memory, Metal 4.0)
hardware_features:
  - Unified memory 800-1058 GB/s bus
  - 32-lane Metal simdgroup vector loads
model_features:
  - Autoregressive decode and multi-stream CFG (M = 1..4)
models:
  - YuE2-RS-FTW-4.6B
bottleneck: memory bandwidth
projects:
  - project: audiomax
    status: default
    date: 2026-12-08
    result: "882-1,082 GB/s isolated GEMV throughput; lifted 3-stream AR decode from 147.5 tok/s (BF16) to 197.3-274 tok/s while cutting residency from 5.34 GB to 2.84 GB"
---

## What it does

Eliminates the 34-byte unaligned struct straddling of raw GGUF `block_q8_0` (`half d; int8_t qs[32]`) on Apple GPUs by separating weights at load/pack time into two contiguous aligned planes: `int8_t quants[N, K]` and `half scales[N, K/32]`.

## Why it fits the hardware

Raw 34-byte GGUF blocks force 2-byte misaligned vector loads on every odd block, wasting coalesced memory transactions on Apple Silicon's wide unified-memory fabric. With split planes, every lane issues aligned 16-byte `char16` / `int4` reads and multiplies against `M = 1..4` input activation rows in registers before reducing via `simd_sum`.
