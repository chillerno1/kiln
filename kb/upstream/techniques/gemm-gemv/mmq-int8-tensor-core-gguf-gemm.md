---
id: mmq-int8-tensor-core-gguf-gemm
name: llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches
category: gemm-gemv
secondary_categories:
  - quant-weights
  - prefill-batching
summary: Quantize activations to int8 per 32 inputs (llama.cpp's Q8_1 scheme), unpack tiled 4-bit
  GGUF weights straight into mma.m16n8k32.s8 fragments for an exact integer dot product per step,
  fold the k-quant min term into one exact TF32 product per chunk, and for prompt batches of 128+
  rows use 128x64 shared-memory-staged block tiles ordered so blocks sharing weights hit L2.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942, off)
hardware_features:
  - mma.sync m16n8k32 s8 (INT8 tensor cores, 4x the BF16 rate on RTX 50)
  - TF32 mma
  - cp.async
  - shared-memory staging
  - L2-aware block ordering
  - 0x4B000000 float-bias int conversion
model_features:
  - GGUF block formats (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS / IQ4_NL)
  - Gated DeltaNet out_proj sensitive to int8 inputs
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B (UD-Q4_K_XL)
bottleneck: compute
related:
  - tiled-gguf-mma-layout
  - dequant-then-cublas-prefill
  - fused-dequant-tiled-prefill-gemm
  - int8-imma-q8-0-prefill-gemm
  - int8-mma-small-batch-verify-gemm
  - marlin-w4a8-int8-activation
  - q6k-single-dp4a-offset-fold
  - gguf-native-block-decoders
  - mixed-input-rs-wgmma-mainloop
  - cp-async-weight-staging-bytes-in-flight
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090: 27B Q4_K matrix 1.3x faster at 64 rows, 1.5-1.9x at 160-1024; 9B Q4_K_M 1,780 ->
      2,372 tok/s at 64 requests; 27B UD 378 -> 542; qbig8 27B MLP at 2048-4096 rows 1.4-1.6x vs
      dequant + cuBLAS, 15k-token first token 17-19% sooner"
lineage:
  origin: "llama.cpp's MMQ kernels (ggml-cuda mmq.cuh: Q8_1 per-32 activations, int8 mma, exact
    d*sum(q*xq) - m*sum(x) epilogue); motivated by HyperQwen's int8 4-bit matmuls (1,035 tok/s at 64
    on a 3090) and the RTX 5090 literature advisor's item C2. The tiled layout, min-term TF32 fold,
    qbig8 block ordering and per-GPU thresholds are pocket-engine's."
  credit:
    - llama.cpp / ggml authors (CUDA MMQ, mainly Johannes Gaessler)
    - syv-ai HyperQwen
    - "@oluwaphilemon1"
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/syv-ai/HyperQwen
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

pocket-engine serves GGUF 4-bit Qwen models (Q4_K_M and friends). With many requests in flight, the decode step's
matmuls stop being weight-bandwidth bound and become tensor-math bound on BF16 mma: for a 27B Q4_K 12288x4096
matrix at 64 rows the BF16 compute floor is 30.7 us against a 16 us memory floor. INT8 mma runs at 4x the BF16 rate
on RTX 50 cards (838 TOPS on a 5090). So the engine quantizes activations to int8 and does exact integer dot
products against the 4-bit weights, as llama.cpp's MMQ kernels do, with a second block kernel for prompt-sized
batches that replaces dequantize-then-cuBLAS.

## How it works

**Activation quantization (`quant_act8`).** `Xq = round(x / d)` in int8 with `d = max|x| / 127` per (token, step of
32 inputs). Each group of 8 is stored in the order 0 4 1 5 2 6 3 7, the byte order the tiled layout's nibble words
unpack to under one mask, and each row's 256-input chunk as `[step pair][lane][step & 1][8 bytes]`, so a lane reads
two steps in one 16-byte load. `Xd` keeps d per chunk and token pair; `Xsum[step]` keeps sum(x) per step. One
thread handles a group of 8; four consecutive threads share a step and reduce amax and sum by shuffles.

**Dot product per format.** For Q4_K and Q5_K the weight is `q * sc - mn`, so

```
dot = sc * dx * sum(q * xq)  -  mn * sum(x)
```

The first term is one int8 mma per step. The second (`dmin * sum_s m_s * sum(x)`) is moved out of the step loop
into one exact TF32 product per chunk, with sum(x) split into two TF32 parts so the product stays exact. Q4_0 uses
`q - 8` as signed nibbles; IQ4_XS/NL use their table values and have no second term. Q6_K takes two int8 products
per step, one per 16-input scale, summed in integers with the scales.

**qtile8 (small and medium batches).** The tiled 4-bit weights unpack straight into `mma.m16n8k32.s8` A fragments.
A block's four warps share each chunk's activations, staged in shared memory a chunk ahead by cp.async. Integer to
float conversion uses the `0x4B000000` trick (OR the integer into a float with exponent 2^23, subtract 8388608.f)
because I2F is slow.

**qbig8 (prompt batches of 128+ rows).** A block takes 128 weight rows (8 tiles of 16) by 64 tokens over all of K.
Each chunk's weights and activations are staged in shared memory a chunk ahead, and 4 x WM warps of 32 rows by
64 / WM tokens read both from there. Blocks run token tiles first, so the blocks that share a weight tile run
together and read it from L2. qbig8 does one int8 product per step, so Q6_K stays on qtile8. The warp layout WM is
picked per format (the 4-warp layout is better for decode-heavy IQ4_XS, slightly worse for Q4_K); `POCKET_QBIG_WM`
overrides it. Each warp computes a templated 32 rows x 64 tokens (189-204 registers) to avoid spills.

**Dispatch thresholds (`Quants::tune` in src/linear.rs).**

| GPU class | int8 path up to | qbig8 from | dequant + cuBLAS from |
|---|---|---|---|
| consumer (RTX 5090) | 4,096 rows | 128 rows | 160 rows |
| datacenter (H100/H200/B200) | 48 rows | 128 rows | 112 rows |
| AMD gfx942 (MI325X) | off | off (no native qbig8) | always (hipBLASLt or the skinny kernel) |

Each is overridable by `POCKET_INT8_MAX_ROWS`, `POCKET_INT8_BIG_ROWS` and `POCKET_DENSE_ROWS`, or by a per-GPU tuning
file. The GDN (linear-attention) out_proj stays BF16: its input loses too much to int8 (9B p95 log-prob difference
0.43 with it, 0.33 without, the same as BF16 activations).

## Why it fits the hardware and the model

On consumer Blackwell, BF16 mma with FP32 accumulation runs at a fraction of the INT8 rate, so a batch of 16-1024
rows that is math-bound in BF16 becomes memory- or issue-bound in INT8. GGUF's per-32 and per-16 block scales map
directly onto int8 mma k-steps of 32, so each step's integer sum is exact and only the scaling is float. On
datacenter GPUs BF16 runs at full rate and cuBLAS is strong, so int8 pays only up to about 48 rows there (~10%
faster at 8-32 rows on H100) and is 2-4x slower than cuBLAS past 160 rows; the thresholds encode that.

## Results

RTX 5090 unless noted.

| Change | Measurement | Result |
|---|---|---|
| [revision omitted] `--int8` for Q4_0 / Q4_K | 27B Q4_K matrix | 1.3x faster at 64 rows, 1.5-1.9x at 160-1024 (replaces dequant + cuBLAS there) |
| [revision omitted] | 9B Q4_K_M serving, 16-64 requests | +15-17% tokens/s |
| d8597a3 Q6_K on int8 (two products per step) | 9B Q4_K_M serving, 16-64 requests | +19-21% tokens/s; Q6_K stops at 640 rows |
| 47724fa Q5_K tiled + int8 | 27B UD-Q4_K_XL (half Q5_K), 8-16 requests | +14-19% tokens/s with no flags; Q5_K 1.9x faster at 8 rows than its plain kernel |
| 6e25ead int8 default | Transformers agreement | 9B Q4_K_M 210/220 picks vs 208 without; 27B UD 210/213 either way |
| final table | 9B Q4_K_M at 64 requests | 2,372 vs 1,780 tok/s with `--no-int8` |
| final table | 27B UD-Q4_K_XL | 542 vs 378 tok/s |
| 98c9b68 qbig8 | 27B MLP matrix at 2048-4096 rows | 1.4-1.6x faster than dequant + cuBLAS |
| 98c9b68 qbig8 | 15k-token prompt, first token | 17-19% sooner on 9B Q4_K_M and 27B UD-Q4_K_XL |
| qbig8 4-warp layout | IQ4_XS at 2,048 rows | 1,509 -> 1,254 us |
| H100 | 8-32 rows | ~10% faster than BF16; 2-4x slower than cuBLAS past 160 rows |

After the L2 ordering, profiling of qbig8 showed DRAM at 10% with math-pipe throttle and one-third bank-conflicted
shared loads remaining.

## Tradeoffs and pitfalls

- **The first int8 build was 2x slower than BF16.** SASS showed a 3.5x slower inner loop; read the SASS before
  blaming the idea.
- **Occupancy and integer-multiply variants were not the bottleneck** in qbig8 and were reverted; register spills
  were the real problem, fixed by templating 32 rows x 64 tokens per warp.
- **Q6_K int8 loses at large batch.** Two products per step make it slower than dense at 2,048 rows, so it stops at
  640.
- **Large tiles at small batches regress.** Mis-tuned thresholds that sent 16-row batches to big tiles were the
  regressions seen; keep per-GPU-class thresholds.
- **Not every layer tolerates int8 inputs.** The GDN out_proj stays BF16.
- **Different splits flip near-ties.** Prefix-cache runs that split prompts differently take different kernels, so
  near-tie tokens can flip; the prefix-cache test was given the quantized formats' agreement bar.
- **AMD has no native version**; on MI325X dequantizing to BF16 for hipBLASLt wins from 16 rows (109 vs 288 us at
  256 rows) and ties below.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<../quant-weights/tiled-gguf-mma-layout.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<./dequant-then-cublas-prefill.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<./marlin-w4a8-int8-activation.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<./q6k-single-dp4a-offset-fold.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)

<!-- END GENERATED REFERENCES -->
