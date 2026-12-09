---
id: tiled-gguf-mma-layout
name: Tiled GGUF k-quant layouts reordered at load for mma consumption
category: quant-weights
secondary_categories:
  - gemm-gemv
  - serving-system
summary: At load, rewrite GGUF Q4_0/Q4_K/Q5_K/Q6_K/IQ4 matrices Marlin-style into chunks of 16 rows
  x 256 inputs in the exact order the mma loop consumes them, with high bits in separate planes and
  scales unpacked to bytes, so each lane fetches two K steps with one coalesced 16-byte load and
  decode stays bit-exact.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
hardware_features:
  - mma.sync
  - coalesced 16-byte loads
  - float-bit trick for int-to-float
  - byte permute (PRMT)
  - MFMA i8 16x16x32 on gfx942
model_features:
  - GGUF block formats (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - mmq-int8-tensor-core-gguf-gemm
  - gguf-native-block-decoders
  - l2-cold-weight-rotation-benchmarks
  - byte-permute-register-lut-decode
  - selective-bf16-shadow-copies
  - marlin-w4a8-int8-activation
  - fused-dequant-tiled-prefill-gemm
  - q6k-single-dp4a-offset-fold
  - reference-ptx-table-extraction
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: 9B Q4_K_M 573 -> 680 tok/s at 8 in flight (Q4_K tiled), 782 with Q6_K tiled too, RTX 5090;
      9B ffn_up Q4_K 8 rows 40.8 -> 22.2 us
  - project: sass
    status: default
    date: 2026-10-13
    result: tiled dequant registers 38/36/32 -> 34/32/30 (still 6 blocks/SM at 256 threads), RTX 5090
lineage:
  origin: The idea of reordering quantized weights offline into the tensor-core consumption order is
    Marlin's (Elias Frantar et al., IST-DASLab), also used by vLLM's Machete. Applying it to GGUF
    k-quants with bit-exact decode, separate high-bit planes and the chunk formats is original to
    pocket-engine (its roadmap item 'Marlin-style 4-bit for GGUF'). The sass-lab Rust port runs on
    NVIDIA's cuda-oxide (cuda-rust) toolchain, which the project team pointed the SASS Lab session
    to.
  credit:
    - Elias Frantar et al. (Marlin, IST-DASLab)
    - Neural Magic / Red Hat (Machete)
    - ggml / llama.cpp authors (k-quant formats)
    - project contributors (pocket-engine sessions)
    - NVIDIA cuda-rust team (cuda-oxide toolchain of the sass-lab port)
    - project contributors (SASS Lab session)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2408.11743
    - https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel
    - https://github.com/IST-DASLab/marlin
    - https://github.com/NVIDIA/cuda-rust
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

GGUF k-quant blocks (Q4_K is 144 bytes per 256 weights, with packed 6-bit scales and mins) are laid out for a CPU
reading one row at a time. A tensor-core kernel that reads them as-is makes byte-wise, poorly coalesced loads and
spends registers unpacking scales. pocket-engine rewrites each GGUF matrix once at load into a tiled layout that
puts every byte where a warp's `mma.sync` loop wants it, while computing every weight exactly as the GGUF decoder
does, so tiled and plain dequantization agree bit for bit.

## How it works

**Chunks.** A matrix becomes chunks of 16 output rows x 256 inputs, row tiles outer. Inside a chunk there are 8
steps of 32 inputs. At step s, lane (g, t) of a warp needs inputs 32s + 8t .. 32s + 8t + 7 of rows g and g + 8 (the
K order of the qmma kernel), which is one 32-bit word of nibbles per row.

**Two steps per 16-byte load.** Each 512-byte block holds two steps, 16 bytes per lane:
`[step 2i row g | step 2i row g+8 | step 2i+1 row g | step 2i+1 row g+8]`. A warp reads the block with one
coalesced 16-byte load per lane, and warps keep the next two chunks in flight. Inside a word, input 2p sits at bits
4p and input 2p+1 at bits 16 + 4p, so pairs come out with one mask. The byte offset of a lane's word is

```
tile_word(r, s, t) = (s >> 1) * 512 + (4 * (r & 7) + t) * 16 + (s & 1) * 8 + (r >> 3) * 4
```

**Per-format chunk contents** (bytes per 16 x 256 chunk):

| Format | Chunk | Contents after the 2048 bytes of low nibbles | bpw |
|---|---:|---|---:|
| Q4_0 | 2304 | per row 8 halves (d per step) | 4.5 |
| Q4_K | 2368 | per row 16 bytes (8 steps' 6-bit scales unpacked, then mins), then (d, dmin) as two halves | 4.6 |
| IQ4_NL | 2304 | Q4_0's layout; weight = d * kvalues_iq4nl[q] | 4.5 |
| IQ4_XS | 2368 | per row 16 bytes (scales less 32 as int8), d as a half, 2 spare | 4.6 |
| Q5_K | 2880 | 512 bytes of high bits (a 16-bit half per step, row g low byte, row g+8 high byte, inputs ordered 0 4 1 5 2 6 3 7), then Q4_K's scales, mins, (d, dmin) | 5.6 |
| Q6_K | 3392 | 1024 bytes of high bits (16 bytes per lane per four steps, a word per step with row g in the low half and row g+8 in the high half, two bits per input), then per row 16 int8 scales and d | 6.6 |

**Exact decode without integer conversion.** A nibble becomes an exact float by bit trick, then one FMA:

```
q_f = __uint_as_float(q | 0x4B000000u) - 8388608.f     // 2^23 | q, less 2^23
w   = fmaf(q_f, scale, -min)                            // Q4_K: q*scale - min
```

Q4_0 folds its -8 into the subtracted constant (8388616.f) and Q6_K its -32 (8388640.f). This is the decoders' own
arithmetic, so `dequant` confirms the tiled path matches plain GGUF decode bit for bit and `quant_check` stays exact.

**IQ4 via byte permute.** IQ4_NL and IQ4_XS map nibbles through llama.cpp's 16-value table, which is already int8.
Three `__byte_perm` calls per register do the lookup: two 8-entry lookups by the low 3 bits, then a pick by bit 3
(`iq4_bytes` in quant.cuh, the tested revision).

**One kernel for 1-160 rows.** The tiled kernel serves decode and small batches; prompt chunks instead dequantize
the tiles to bf16 for cuBLAS. Q5_K and IQ4 also run on the int8 tensor-core path.

**Scale reads (sass-lab port).** In sass-lab's Rust (cuda-oxide) port of these kernels, `TileFmt::scale_mem` loads
only the current step's scale and min bytes instead of the row's 16-byte record followed by a select chain on runtime
s and t. That dropped registers from 38/36/32 to 34/32/30 (nvcc's own build: 26/24/26).

## Why it fits the hardware and the model

Small-batch decode (1 to a few dozen rows) of 4-6-bit weights is bandwidth-bound if, and only if, the weight reads
are wide and coalesced. Marlin's insight is that the reorder can be paid once, offline or at load. GGUF is the format
most local users already have (Unsloth's UD-Q4_K_XL files are about half Q5_K, and Q6_K is about a third of a
Q4_K_M file), so tiling every common type matters more than one fast type. The layout leans on `mma.sync` register
fragments, which is why on Hopper, where it is limited to 16 warps/SM by registers and has no multi-stage pipeline,
it reaches only about 1 TB/s and trails bf16 above 8 rows.

## Results

pocket-engine, RTX 5090 unless noted, bench-linear with weights cycled through copies larger than L2.

| Change | Measurement | Before | After |
|---|---|---:|---:|
| Q4_K tiled ([revision omitted]) | 9B ffn_up, 8 rows | 40.8 us (bf16 64.2) | 22.2 us |
| Q4_K tiled | 9B ffn_up, 32 rows | 65.4 us (bf16 66.8) | 29.5 us |
| Q4_K tiled | 9B Q4_K_M serving, 8 in flight | 573 tok/s | 680 tok/s |
| Q6_K tiled (31c5554) | 9B ffn_down, 8 rows (plain Q6_K was slower than bf16 from 8 to 64 rows: 77 vs 64 us) | 77 us | 33.5 us |
| Q6_K tiled | 27B output layer | 1.80 ms | 0.70 ms |
| Q6_K tiled | 9B Q4_K_M serving, 8 / 16 in flight | 680 / 978 tok/s | 782 / 1,087 tok/s |
| Q5_K tiled + int8 (47724fa) | 64 rows | 158 us | 59 us |
| Q5_K tiled + int8 | 27B UD-Q4_K_XL, 8-16 requests | | +14-19% tok/s, single-row decode 4% slower |
| IQ4_XS/NL tiled + int8 (d16bcef) | 27B UD-Q4_K_XL at 8 / 16 / 64 requests | 186 / 278 / 384 tok/s | 279 / 433 / 523 tok/s |
| All tiled, H100 | 9B at 64 requests | 2,073 tok/s (plain blocks) | 2,315 tok/s |
| All tiled, H100 | 27B at 64 requests | 595 tok/s | 675 tok/s |

Single requests were unchanged by the Q4_K tiling. Q5_K tiled was 1.9x faster than its plain kernel at 8 rows. A
27B IQ4_XS matrix ran 2.3x faster at 8 rows and 2x at 64 once tiled (d16bcef).

On AMD (MI325X), the int8 tiles got a native MFMA version (`qtile8`, 110462b): 9B Q4_K_M went from 27/284/316 to
76/528/814 tok/s at 1/16/64 requests. Measurements then showed dequantizing to bf16 for hipBLASLt wins from 16 rows,
and pocket-engine later moved AMD to a dense bf16 copy of all GGUF weights; see [selective-bf16-shadow-copies](<./selective-bf16-shadow-copies.md>).

## Tradeoffs and pitfalls

- A little more memory than the source format: Q4_K goes from 4.5 to 4.6 bits per weight because scales are
  unpacked to bytes.
- On H100 the mma.sync kernel tops out near 1 TB/s and trails bf16 above 8 rows.
- bench-linear must cycle weights through copies larger than L2. The 5090's 96 MB L2 had flattered every path until
  commit [revision omitted] fixed the benchmark.
- On 9B, running Q5_K on the int8 path raised positions over 0.3 log-prob error from 13 to 18 and doubled median
  error. The cause was the Gated DeltaNet (linear attention) out_proj input, which loses too much in int8 (p95
  log-prob diff 0.43 vs 0.33), so that matrix is excluded from int8.
- With int8 in the mix, the drafts test holds GGUF runs to the FP8 bar, because verification and scoring take
  different kernels and int8 activations magnify that difference.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](<https://arxiv.org/abs/2408.11743>)
- [Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs](<https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Selective BF16 shadow copies of quantized weights for large batches](<./selective-bf16-shadow-copies.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<../gemm-gemv/q6k-single-dp4a-offset-fold.md>)
- [Extract lookup tables byte-for-byte from reference PTX](<./reference-ptx-table-extraction.md>)

<!-- END GENERATED REFERENCES -->
