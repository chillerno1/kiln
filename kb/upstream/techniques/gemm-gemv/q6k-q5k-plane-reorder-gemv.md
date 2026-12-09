---
id: q6k-q5k-plane-reorder-gemv
name: Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
  - launch-fusion
summary: Repack ggml Q6_K (and Q5_K) dense weights at load into bit planes ordered so that four
  whole 6-bit codes come out of one low-nibble word and one high-bits word in three integer ops, and
  turn each code into a float with one __byte_perm into 2^23 + c instead of the quarter-rate
  int-to-float convert; with grouped launches and 8 lanes per row for short K this ran Unsloth's
  dense Q6_K tensors near Q8_0 speed on a 3090, bit-identically.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - __byte_perm (PRMT)
  - LOP3
  - quarter-rate I2F on sm_86
  - 16-byte __ldg vector loads
  - warp shuffles
model_features:
  - dense Q6_K / Q5_K tensors in third-party GGUFs (MLA q_b / o_a / o_b, LM head 5120 x 129280, Q5_K
    shared experts in layers 27-39)
models:
  - DeepSeek-V4.1-Flash-1017 (Unsloth UD-IQ1_M GGUF as shipped)
bottleneck: compute
related:
  - magic-number-byte-perm-dequant
  - byte-permute-register-lut-decode
  - q6k-single-dp4a-offset-fold
  - q8-0-planar-dp4a-gemv
  - multi-token-gemv-weight-reuse
  - gguf-native-block-decoders
  - nsys-graph-node-hotspot-ranking
  - taller-tiles-amortize-activation-reads
  - interleaved-paired-ab-order-swap
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "3090 per call: o_a 126 -> 48 us, q_b 95 -> 71 us, o_b 87-91 -> 58 us, LM head 1027 ->
      899-942 us; decode on the as-is UD file 20.31 -> 22.99 tok/s (49.2 -> 43.5 ms/token),
      bit-identical (KL 0.277178 before and after)"
lineage:
  origin: Original to dsx (the DeepSeek Quant V2 session, project contributors, 2026-10-21). The file
    formats are ggml's Q6_K / Q5_K; the 2^23 + c float construction by byte permute is a
    long-standing CUDA idiom (the 'magic number' int-to-float trick).
  credit:
    - DeepSeek Quant V2 session (project contributors)
    - ggml-org / llama.cpp (Q6_K and Q5_K formats)
    - Unsloth (the UD-IQ1_M GGUF that motivated it)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

dsx normally runs its own weight files, whose dense tensors are Q8_0. To run Unsloth's DeepSeek-V4.1-Flash
UD-IQ1_M GGUF as downloaded, it also had to run that file's dense tensors, which are Q6_K (attention q_b, o_a,
o_b and the LM head, about 4.96 GB read per token) and Q5_K (shared experts of layers 27-39). The first Q6_K GEMV
reached only 345-430 GB/s on a 3090 (Q8_0 at the same shapes: 770-860 GB/s) and took 14 ms of the file's 26.5 ms
of GPU time per token. The fix keeps the weights at 6 (or 5) bits on the GPU, with the same bytes per weight, but
lays the bits out so the kernel's decode is cheap, and shapes the launches to the matrices.

## How it works

**Plane layout (`q6.rs`).** Per row, the 6-bit codes are split into a low-nibble plane `lo` (k/2 bytes), a
high-2-bit plane `hi` (k/4 bytes), int8 sub-scales per 16 weights (k/16) and an fp16 super-scale per 256 (k/256):
6.56 bits per weight, the same as Q6_K. The new part is the order inside each 32-bit word:

- a `lo` word holds 8 weights: byte j = weight j in the low nibble and weight j+4 in the high nibble;
- a `hi` word holds 16 weights: byte j = the high 2 bits of weights j, j+4, j+8, j+12 at bits 0, 2, 4, 6.

So `(lo_word & 0x0f0f0f0f) | ((hi_word << 4) & 0x30303030)` is four whole codes in byte order (weights 0-3), and
`((lo_word >> 4) & 0x0f0f0f0f) | ((hi_word << 2) & 0x30303030)` is the next four. Three integer ops per four
codes. `from_q6k_row` converts ggml Q6_K blocks into this order at load; the conversion is a pure permutation, so
results are bit-identical.

**Int to float by byte permute.** Each code becomes a float without `I2F`, which runs at quarter rate on sm_86:

```c
__device__ __forceinline__ float q6f(unsigned q, int b) {  // byte b of q as a float, code - 32
  return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7540 | b)) - 8388640.f;  // 2^23 + c - (2^23 + 32)
}
```

The permute puts code byte b in the low byte of a float whose high byte is 0x4B, giving the float 2^23 + c exactly;
one subtraction removes both 2^23 and Q6_K's offset of 32.

**Kernel shape.** A lane takes 32 consecutive weights per step: one 16-byte `lo` load and one 8-byte `hi` load per
row, two int8 sub-scales and one fp16 scale, and eight float4 activation loads. Activations stay FP32. Lane partial
sums reduce with `__shfl_xor_sync`. Variants:

| Kernel | Layout | For |
|---|---|---|
| `gemv_q6p` | 1 row per warp, 32 lanes per row | baseline |
| `gemv_q6g4` / `g8` | 4 or 8 rows per lane group, rows grouped: row r reads `x + (r / rpg) * xgs` | o_a's 8 block-diagonal groups in one launch instead of 8 |
| `gemv_q6s8` | 8 lanes per row, 4 rows per lane group | short K: q_b's k = 1280 is 40 chunks of 32, which do not split over 32 lanes (5 per lane of 8 do) |
| `gemv_q6p4` / `gemv_q5p4` | 4 rows per warp, each x load serves 4 rows | from 2048 rows |

**Q5_K (257b12c).** Q5_K shared experts are repacked losslessly into 5-bit planes (low nibbles k/2, fifth bits
k/8, (scale, min) bytes per 32, fp16 (d, dmin) per 256) with `weight = d*scale*code - dmin*min`, instead of
being expanded to f16, which gave back about 0.6 GB of VRAM. Prefill uses `dequant_q6p_f16` / `dequant_q5p_f16`
to f16 and cuBLAS.

## Why it fits the hardware and the model

On Ampere the FP32 FMA rate is high but `I2F` is quarter rate, so a GEMV that converts every weight with `I2F` is
ALU-bound long before the 936 GB/s memory limit. The byte-permute conversion runs on the integer pipe at full rate.
The plane order matters because Q6_K's native 210-byte blocks interleave low and high bits in a way that needs
shifts and masks per code and forces 2-byte loads; the reordered planes give aligned 16-byte and 8-byte loads and
4 codes per 3 ops.

A second limit appeared once the ALU work was gone: with one row per warp, each lane reads 128 B of FP32
activations per 22-26 B of weights, so `gemv_q6p` / `gemv_q5p` are bounded by L1 traffic. Serving 4 rows per
activation load (`q6p4`) fixed that.

## Results

| Measurement | Before | After | Conditions |
|---|---:|---:|---|
| o_a (8 x 1024-row groups) | 126 us | 48 us | 3090, per layer, grouped launch + 8 lanes/row |
| q_b (k = 1280) | 95 us | 71 us | 3090, 8 lanes per row |
| o_b | 87-91 us | 58 us (Q8_0: 58) | 3090 |
| LM head 5120 x 129280 | 1027 us | 899-942 us | 3090 |
| decode, UD-IQ1_M as shipped | 20.31 tok/s (49.2 ms) | 22.99 tok/s (43.5 ms) | 3090 host, prompt 3000, 300 tokens, DSX_ADAPT=0 |
| q6 5120 x 8192, 4 rows/warp | 1203 GB/s | 1803 GB/s | RTX 5090 |
| q6p / q5p, 1 row/warp | 346-384 / 280 GB/s | | 3090, before q6p4 / q5p4 |

Later whole-engine runs of the same file reported 27.1 -> 27.3-29.5 tok/s, and 28.3 -> 30.7-31.7 tok/s with
`--defer-rank 3`, after the Q6_K/Q5_K kernels and other changes (dsx README, the tested revision: 250 GB, KL 0.277,
31 tok/s with `--defer-rank 3`). llama.cpp ran the same file at 12.3 tok/s on the same machine, about 2.3x slower at
about the same quality (KL 0.277 / 78.0% top-1 in dsx, 0.275 / 78.8% in llama.cpp; [local path]).
The same pass (the tested revision) also moved the IQ1_S expert tile onto llama.cpp's packed 4-bit grid (3090: 46 -> 38 us),
a separate change. One harvest record lists the Q6_K path as superseded; the code is on master and its final status
is not stated in our sources.

Rejected inside this work: int8 activations with dp4a (quantize x per 32 like llama.cpp's q8_1, then `gemv_q6d`).
It kept quality (KL 0.277198) but was only ~3% faster per call and needed an extra quantize launch, which showed
that arithmetic was no longer the Q6 limit (about 600 GB/s).

## Tradeoffs and pitfalls

- Only needed for third-party files. dsx's own T16 builds use Q8_0 dense tensors, so this path matters when
  serving a downloaded GGUF without reconverting it.
- No early return in the GEMV: the lane group's shuffles need every lane live, so out-of-range rows clamp their
  index and skip only the store.
- Profile per-token cost by differencing a `-n 64` and a `-n 16` run so prefill drops out.
- Measure activation traffic, not just weight traffic: at one row per warp the FP32 x reads exceed the weight reads
  several times over.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Magic-number / byte-permute low-bit dequant to float](<../quant-weights/magic-number-byte-perm-dequant.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<../quant-weights/byte-permute-register-lut-decode.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<./q6k-single-dp4a-offset-fold.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<./taller-tiles-amortize-activation-reads.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
