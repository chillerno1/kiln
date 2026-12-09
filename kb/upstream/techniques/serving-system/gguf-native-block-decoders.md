---
id: gguf-native-block-decoders
name: Native GGUF block-format serving with per-format decoders
category: serving-system
secondary_categories:
  - quant-weights
  - gemm-gemv
summary: Serve llama.cpp GGUF quants without conversion by keeping weights in their ggml block
  formats on the GPU and giving each format one decoder that yields 8 consecutive weights of a row,
  reused by dequant, GEMV, tensor-core GEMM and embedding lookup, with misaligned formats repacked
  at load and every format checked bit-exact against gguf-py; or, in a simpler engine, by Candle's
  packed quantized matmul with Q8_1 activations.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - aligned 4/8-byte vector loads
  - INT8 dot products on Q8_1 activations (Candle)
model_features:
  - GGUF block formats Q4_0..Q8_0, Q2_K..Q6_K, IQ1..IQ4
  - mixed per-tensor quant policies inside one Q4_K_M file
  - GDN value-head ordering in GGUF
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: memory bandwidth
related:
  - tiled-gguf-mma-layout
  - mmq-int8-tensor-core-gguf-gemm
  - undo-gguf-gdn-conventions-at-load
  - ggml-iq-codebook-expert-kernels
  - magic-number-byte-perm-dequant
  - gguf-container-custom-types-single-file
  - low-bit-format-survey-batch1-gemv
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "H100, Q4_K_M, 64 in flight: 9B 2,315 tok/s vs llama.cpp 395; 0.8B 7,439 vs 713; 27B 675 vs
      156"
  - project: pocket-engine
    status: planned
    date: 2026-10-13
    result: "Bug: every q5_0 weight below 16 decodes to about 4.29e9*d; kept bit-compatible, fix pending
      on both sides; no checked model uses q5_0"
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "Unsloth Q4_K_M 0.8B and 2B: 254/256 teacher-forced top-1 matches vs llama.cpp; 0.8B packed
      CUDA 252/256 vs HF F32 oracle, dense diagnostic 256/256"
lineage:
  origin: GGUF and the block formats (k-quants, IQ codebooks) are ggml/llama.cpp's (Georgi Gerganov,
    ikawrakow for k-quants and IQ types). pocket-engine ported ggml's CUDA dequantization with the
    block layouts vendored under MIT; Switchyard uses Hugging Face Candle's quantized CUDA kernels.
    The single dec8 decoder abstraction and the load-time alignment repack are pocket-engine's own.
    The q5_0 bug was found by sass-lab's Rust port built on NVIDIA's cuda-oxide.
  credit:
    - Georgi Gerganov and llama.cpp/ggml contributors
    - ikawrakow (k-quants, IQ formats)
    - Hugging Face Candle
    - unsloth (GGUF quants used for testing)
    - the project team and Claude (pocket-engine)
    - Codex agents (Switchyard)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF
    - https://huggingface.co/unsloth/Qwen3.5-2B-GGUF
    - https://huggingface.co/unsloth/Qwen3.5-4B-GGUF
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

Users bring GGUF files from llama.cpp's ecosystem (for example unsloth's Qwen3.5 Q4_K_M quants), and vLLM's GGUF
support does not load qwen35. Both pocket-engine and Switchyard's Rust engine serve these files natively: weights
stay in their quantized block layout in GPU memory, so they cost the quantized bytes in VRAM and bandwidth, and the
kernels decode on the fly.

pocket-engine does it with one small decoder per format that every kernel shares. Switchyard's engine does it more
simply by calling Candle's packed quantized matmul, which quantizes activations to Q8_1.

## How it works

**One decoder per format (pocket-engine).** `src/kernels/quant.cuh` defines `template <int T> struct Q` with a block
type `B`, a block size `QK` and `dec8(const B* b, int c, float* o)`, which writes weights `8c .. 8c+7` of block `b`.
Dequantization, matrix-vector products, tensor-core products and embedding lookup all call the same `dec8`, so a new
format is one specialization. Formats covered: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K through Q6_K and IQ1 through IQ4,
ported from ggml's CUDA dequantization with block layouts vendored (MIT).

**Alignment repack at load.** Several ggml blocks put a 2-byte `half` scale before the weight bytes, which leaves the
weights misaligned for wide loads. For Q8_0, Q4_0, Q5_0, IQ4_NL, Q3_K and Q6_K, a GPU repack kernel inserts zero
padding at load so decoders can use 4- or 8-byte loads:

```c
struct block_q8_0p { half d; uint16_t pad; int8_t qs[32]; };          // 36 bytes
struct block_q4_0p { half d; uint16_t pad; uint8_t qs[16]; };          // 20 bytes
struct block_q6_Kp { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; uint8_t pad[6]; };  // 216
```

**Undo GGUF conventions.** The loader reverses llama.cpp's conversion choices: norm weights with +1 folded in, `A`
stored as `-exp(A_log)`, and GDN value heads in tiled order (which the GDN kernel reads directly). The tokenizer is
built from the GGUF vocab, merges and chat template with ids matching HF exactly.

**Verification.** A `dequant` command plus `scripts/quant_check.py` checks all 15 formats bit-exact against gguf-py's
reference dequantization.

**Candle path (Switchyard).** Bounded header admission parses GGUF metadata with size limits and checks
architecture, layer types, head, feed-forward and recurrent dimensions, RoPE and norm epsilon against the companion
`config.json`. Tensors stay in F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K layout; Candle's CUDA quantized kernels quantize
the F32 activations to Q8_1 and compute integer dot products. Unsupported IQ or Hadamard variants fail admission.
EOS comes from the GGUF's `tokenizer.ggml.eos_token_id`, not the HF config.

## Why it fits the hardware and the model

Decode at small and medium batch is weight-bandwidth bound, so reading 4-5 bits per weight instead of 16 is the main
win, and a shared decoder keeps every kernel on the quantized bytes. The padding repack costs a little memory (for
example Q8_0 34 -> 36 bytes per 32 weights) to make every load aligned. At high concurrency the advantage over
llama.cpp comes mostly from batching and kernels, not the format.

## Results

pocket-engine, H100, Q4_K_M GGUF, output tok/s by concurrency (docs/benchmarks.md, 'Every model and format, H100'):

| Model | Engine | 1 | 8 | 64 | TTFT p50 at 64 |
|---|---|---:|---:|---:|---:|
| 0.8B | pocket-engine | 459 | 2,512 | 7,439 | 0.062 s |
| 0.8B | llama.cpp | 373 | 591 | 713 | 0.206 s |
| 9B | pocket-engine | 157 | 749 | 2,315 | 0.083 s |
| 9B | llama.cpp | 167 | 257 | 395 | 0.311 s |
| 27B | pocket-engine | 64 | 241 | 675 | 0.217 s |
| 27B | llama.cpp | 62 | 95 | 156 | 0.645 s |

At concurrency 1 the engines are close (llama.cpp is slightly ahead on 9B: 167 vs 157 tok/s); the gap opens with
batching. The "plain blocks" variant (no tiled layout) is slower, for example 9B 2,073 vs 2,315 tok/s at 64.

Switchyard, Candle path (docs/native-gguf-serving.md):

| Check | Result |
|---|---|
| 0.8B Q4_K_M vs llama.cpp, teacher-forced top-1 | 254 / 256 (mean / max logprob diff 0.0260 / 0.8025) |
| 0.8B Q8_0 vs llama.cpp | 253 / 256 (0.0086 / 0.0809) |
| 2B Q4_K_M vs llama.cpp | 254 / 256 (0.0126 / 0.1247) |
| 4B Q4_K_M vs llama.cpp | 256 / 256 (0.0078 / 0.1495) |
| 0.8B packed CUDA vs gguf-py + Transformers F32 CPU oracle | 252 / 256 (0.02150 / 0.89764) |
| 0.8B dense dequantized diagnostic vs oracle | 256 / 256 (3.46e-5 / 1.56e-4) |

The dense diagnostic separates layout and model arithmetic (correct) from the extra Q8_1 activation quantization in
the packed kernels (the residual mismatches). On an RTX 5090 with warm files the four example quants loaded in 0.500-0.911 s and ran a
warm eight-row, 32-token decode batch in 0.227-0.436 s. None of them passes exact free-generation parity or the
unchanged 1e-4 dense logprob gate: only 3 of 16 complete sequences matched llama.cpp, partly because two reference
sequences stopped at EOG despite `ignore_eos`.

## Tradeoffs and pitfalls

- **Reference sign bug kept bit-compatible.** In `Q<T_Q5_0>::dec8`, `qh` is `uint32_t`, so
  `((nibble) | (((qh >> e) & 1) << 4)) - 16` is unsigned and converts with `cvt.rn.f32.u32`: every q5_0 weight below
  16 decodes to about 4.29e9 * d instead of a negative value (ggml has `int` there). sass-lab's Rust port found it
  and kept parity on purpose; the C++ and the Rust `Q5_0::dec_blk` must be fixed together. No checked model uses
  q5_0, which is why tests never caught it. The bug is still present in the current quant.cuh.
- A name like Q4_K_M is a mixed policy, not one format: unsloth's 0.8B file also holds Q5_K recurrent matrices, Q6_K
  embeddings/output and Q8_0 gate matrices. Support every format the file uses, not the one in its name.
- Q8_1 activation quantization in Candle's kernels costs a few top-1 matches against an F32 oracle.
- GGUF files encode conversion conventions (folded +1 norms, `-exp(A_log)`, reordered GDN heads) that must be undone
  exactly or outputs are silently wrong.
- Bit-exact checks against gguf-py are the gate; a decoder that is "close" hides layout bugs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [unsloth/Qwen3.5-0.8B-GGUF](<https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF>)
- [unsloth/Qwen3.5-2B-GGUF](<https://huggingface.co/unsloth/Qwen3.5-2B-GGUF>)
- [unsloth/Qwen3.5-4B-GGUF](<https://huggingface.co/unsloth/Qwen3.5-4B-GGUF>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<../quant-weights/tiled-gguf-mma-layout.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Magic-number / byte-permute low-bit dequant to float](<../quant-weights/magic-number-byte-perm-dequant.md>)
- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<./gguf-container-custom-types-single-file.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<../quant-weights/low-bit-format-survey-batch1-gemv.md>)

<!-- END GENERATED REFERENCES -->
