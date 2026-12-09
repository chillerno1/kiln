---
id: trellis-tile-position-order-for-gemv
name: Column-major position order inside 16x16 trellis tiles
category: quant-weights
secondary_categories:
  - gemm-gemv
  - cpu-kernels
summary: Store the 256 positions of each 16x16 trellis tile column-major (position t = input row t %
  16, output column t // 16) instead of exllamav3's tensor-core fragment order, so one quantized
  file decodes as a per-row stream on both the CPU and a GPU GEMV, at no quality cost.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K AVX-VNNI
hardware_features:
  - dp4a
  - vpshufb
  - byte-aligned 16-byte loads
  - SHF funnel shift
model_features:
  - MoE experts decoded one token at a time
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - exl3-trellis-mma-decode-gemv
  - funnelshift-trellis-state-extract
  - t16-trellis-avx-vnni-fused-decode-gemv
  - trellis-int8-dot-product-gemv
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: GPU gate x6 GEMV 55.2 us (exllamav3 order) -> 29.5 us (column-major, T16 v4), RTX 3090 K=2;
      CPU 1.69-1.75 -> 1.57 ms per 6-expert call (v6); quality ratio 0.987-1.027
lineage:
  origin: Original to dsx. The starting point is exllamav3's tensor_core_perm in its quantizer and
    reconstruct.cu, which dsx's agents read and then changed.
  credit:
    - project contributors (DSX Dev 3 and DeepSeek Quant sessions)
    - turboderp (exllamav3 layout being modified)
  confidence: high
  source_urls:
    - https://github.com/turboderp-org/exllamav3
---

## What it does

A trellis tile is 256 weights stored as one bit stream, and the order in which those 256 positions map to (input
row, output column) is a free choice as far as the quantizer is concerned. exllamav3 picks the order that matches
its tensor-core kernels. dsx picks the order that makes a batch-1 GEMV cheap on both a CPU and a GPU, so a single
T16 file serves both decoders without per-weight index math.

## How it works

**exllamav3's order.** In exllamav3 v1.6.4, position 8L + j (lane L = 0..31) is row (2q, 2q+1, 2q+8, 2q+9)[j % 4]
with q = L % 4, and column L / 4 (plus 8 for j >= 4) of the tile (`tensor_core_perm` in `quantize.py`, read back in
`reconstruct.cu`). Lane L's 8 decoded values are exactly its two f16 B fragments of `mma.m16n8k16` for the tile's
columns 0-7 and 8-15. That is ideal for exllamav3's own matmul and bad for a GEMV that wants to walk one stream per
output row: it forces a 64-bit funnel shift per 8 positions and per-tile index math.

**dsx's order.** Only `tensor_core_perm` changes in the quantizer. Position t is input row t % 16 and output column
t // 16, so consecutive positions run down a tile column. Tiles are stored by tile column (the (nb*k/16 + kb)-th
tile, 32*K bytes each), and each u32 word is byte-swapped once at conversion (`t16::from_exl3`) so that a tile is
its own big-endian bit stream. On the CPU, the windows for a tile column then end at byte-aligned offsets (3c+3,
4c+4, 5c+5 depending on K), so one or two 16-byte loads and one `vpshufb` per 4 columns build them, with masks fixed
per K. On the GPU, each lane walks one row's stream: a 32-bit load serves 16 consecutive windows and the activation
side is a plain dot product.

**Why the quantizer doesn't care.** LDLQ quantizes 16 input rows at a time (`rows = b_weight[bi:bj]` in exllamav3's
`ldlq`), then cuts those rows into 16x16 tiles. Any grouping of 256 weights inside one 16-row band is compatible
with its error feedback, and the Viterbi search still sees 256-weight sequences of near-Gaussian (Hadamard-rotated)
weights. Column-major order stays inside the band, so the quantizer needs no other change.

## Why it fits the hardware and the model

A batch-1 GEMV over 2-bit trellis weights is integer-instruction-bound on an RTX 3090 (budget about 2.2 ALU ops per
weight per pipe at 850 GB/s and K=2). Fragment-order decode spent about 8 instructions per weight; a per-row stream
spends about 3.7 in the simple kernel and 1.66 ALU + 1.72 FMA-pipe in T16 v4. On the CPU the gain is smaller
because the decode is close to RAM-bound either way. Interop is the cost: exllamav3's inference kernels assume the
tensor-core order, so a column-major file cannot be served by them.

## Results

Measured by DSX Dev 3 on the test machine (RTX 3090, i7-12700K at 14 threads), K=2, 6 experts per call, both Hadamards and
`suh`/`svh` included where noted.

| Layout | CPU ms per 6-expert call | GPU gate/up x6 | GPU down x6 |
|---|---:|---:|---:|
| Unsloth UD-IQ1_M mix, dsx kernels | 1.72-1.75 | IQ2_XXS 43 + 2 us | 39 + 2 us |
| T16 in exllamav3's layout (rejected, dfa0130) | 1.69-1.75 | 55.2 us (f16 mma) / 57.8 us (int8 mma) | 54.4 / 56.5 us |
| T16 column-major, v3 GPU kernel / v3 CPU | 1.75 (UD 1.73 in the same run) | 39.4 us at ncu clock, ALU 75% busy | |
| T16 column-major, v4 GPU / v6 CPU | 1.57 | 29.5 us | 27.9 us |

The exllamav3-layout kernels decoded a tile per warp straight into mma fragments and were integer-bound (ncu: about
8 instructions per weight; f16 kernel FMA-heavy pipe 68%; int8 kernel ALU 62%; DRAM 41-44%). A 1x256 strip layout
(each warp one 256-output strip, lanes owning 8 consecutive outputs, funnel shift + byte permute + 2 `dp4a` per
output) was also tried and lost on memory access pattern.

Quality, from `quant/t16/tile_order_eval.py` (commit [revision omitted]): same build and settings (damp 2), only
`tensor_core_perm` swapped, every 8th expert of layers 5 and 20 (12 each), E = sum of err / sum of |y|^2.

| Layer, K (gate/up/down) | Tokens | Tensor-core order | Column-major | Ratio | Per expert |
|---|---|---:|---:|---:|---|
| 5, 1.5/1.5/2 | calib | 0.07943 | 0.07966 | 1.003 | 0.98-1.01 |
| 5, 1.5/1.5/2 | eval | 0.12765 | 0.13111 | 1.027 | median 1.005 |
| 20, 2/2/2.5 | calib | 0.06726 | 0.06719 | 0.999 | 0.99-1.01 |
| 20, 2/2/2.5 | eval | 0.09808 | 0.09678 | 0.987 | median 1.000 |

Gaussian tiles: 0.07122 vs 0.07124. The eval spread (+2.7% in one layer, -1.3% in the other, medians 1.00) is how
much individual experts generalize differently, not an effect of the order.

## Tradeoffs and pitfalls

- Breaks interop with exllamav3's inference kernels, which assume tensor-core order.
- A 1x256 strip (one input row, 256 consecutive outputs) also stays inside one of LDLQ's 16-row bands, so the
  quantizer could emit it, but its GPU kernel lost on memory access pattern. A harvest note claimed strips would
  need a block-LDLQ change; docs/t16.md says otherwise. Any layout that spans more than one 16-row band would need
  that change. Column-major inside the existing tile keeps the quantizer unchanged apart from `tensor_core_perm`.
- The byte swap at conversion is what makes a tile its own big-endian stream, so CPU v6 can build each column's
  windows from byte-aligned loads; CPU v5, which built each column's 64-bit view lane by lane, was exact but took
  2.6 ms. On the exllamav3 layout, the first CPU kernel (scalar windows, `vpmulld`, tiles 9 KB apart) took 3.2-3.6 ms,
  and a staging buffer that failed store forwarding cost another 1.6x.
- K=1.5 and 2.5 (the half-rate path most matrices use) were not measured in the exllamav3-layout comparison.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [Trellis state extraction with one 32-bit funnel shift](<./funnelshift-trellis-state-extract.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)

<!-- END GENERATED REFERENCES -->
