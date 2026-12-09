---
id: lossless-12bit-bf16-weight-codec
name: Lossless fixed-length 12-bit BF16 weight codec
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
summary: Store each BF16 weight as its raw low byte plus a 4-bit index into a per-matrix window of 8
  exponent values, exact-correct the rare out-of-window weights, and decode in about one instruction
  per weight in registers, so weight-bound small-T projections read 25% fewer bytes with
  bit-identical results.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PRMT byte permute
  - LOP3
  - funnel shift
  - mma.sync m16n8k16 A-fragment register layout
  - wgmma
model_features:
  - BF16 weights whose exponents cluster (entropy 10.46 bits per weight; 4-bit exponent window
    covers 99.993%)
models:
  - Muse Spark challenge model (Muse Spark Open 816B-A42B, BF16 dense projections)
bottleneck: memory bandwidth
related:
  - lossless-12bit-coded-bf16-gemv
  - lossless-bf16-in-gemm-large-m
  - coded-weight-exception-correction
  - entropy-coded-lossless-weights
  - lossless-codec-exactness-gates
  - hardware-generic-memory-compression
  - lossless-6bit-nvfp4-block-scales
  - full-k-per-cta-small-m-gemv
  - swap-ab-mma-sync-tiny-token-tiles
  - in-gemm-last-cta-split-k-reduce
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "m <= 32 projections at the 12-bit floor: qkv m1 8.83 us (floor 8.75), o m1 5.24 (5.34),
      pooler m1 13.36 (13.54); qkv 37.7 -> 28.3 MB; m >= 128 in-register decode loses 2.4-12 us per
      shape"
  - project: sass
    status: superseded
    date: 2026-10-23
    result: "exception trailer + cluster push: judge-like 1.1818 -> 1.1843 (+0.21%), killed then; later
      trailer ports gave decode-1 dense -1.0 us and +0.22%"
  - project: muse-kernel
    status: default
    date: 2026-11-04
    result: "raw 37.75 MB BF16 scalar QKV vs compressed 28.31 MB at full decode-1: raw loses
      .838/.833/.834 (+2.144-2.216 us); raw O1/U1 -.66/-.65% d1"
lineage:
  origin: "Built independently by our Muse team (fixed 12-bit code in a GEMV at m <= 32, Muse Spark
    Dev 5's format, running by 2026-10-23) and by vjeux in the public okc-2026 repo (window-based
    12-bit code with exact FP32 escape correction), which chenwainuo, lee101 and alygg77 then
    adopted. Close relatives: Cloudflare Unweight's palette format; DFloat11 measured the exponent
    entropy of real LLMs."
  credit:
    - Muse Spark Dev 5
    - SASS GEMM session
    - Codex Dev 1 and swarm dev5 (codec11)
    - vjeux (Christopher Chedeau)
    - alygg77
    - chenwainuo
    - "@AdiverseK"
    - Cloudflare Research (Unweight)
    - DFloat11 authors (Zhang et al.)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2504.11651
    - https://blog.cloudflare.com/unweight-tensor-compression
    - https://github.com/HPMLL/ZipServ_ASPLOS26
    - https://github.com/LeanModels/DFloat11
    - https://github.com/cloudflareresearch/unweight-kernels
    - https://github.com/vjeux/okc-2026
    - https://research.cloudflare.com/papers/unweight-2026.pdf
    - https://x.com/AdiverseK/status/2116519029494149293
---

## What it does

At 1-32 tokens, a dense BF16 projection reads every weight once and does almost no math per byte, so its time is the
weight bytes over HBM bandwidth plus a fixed launch and combine cost. The challenge rules allowed only lossless
compression. BF16 weights of a trained model use few distinct exponents: on the judge's weights the entropy is 10.46
bits per weight (sign 1.00, exponent 2.54, mantissa 6.97), and a window of 16 exponent values covers 99.993% of them.

The codec stores each weight in exactly 12 bits: the low byte verbatim and a 4-bit code for the high byte (sign plus
a 3-bit exponent offset into a per-matrix window). A fixed length means no prefix sums and no lookups, so the decode
fits in the integer slack of a bandwidth-bound GEMV. Weights outside the window ("escapes") are corrected exactly.
For the challenge shapes that cut qkv_gate from 37.7 to 28.3 MB, o from 16.8 to 12.6 MB and pooler/unpooler from
67.1 to 50.3 MB.

## How it works

**Format (vjeux's form).** BF16 bits are `s | e[7:0] | m[6:0]`. The low byte (exponent bit 0 plus 7 mantissa bits)
is stored raw. The high byte (sign plus exponent bits 7..1, 128 possible values) becomes a 4-bit code
`code = s << 3 | o`, where `o` is the offset into an 8-value window `[base, base + 7]` of exponent bits 7..1. `base`
is chosen per matrix to cover the most weights (`EXPONENT_WINDOW = 8`).

**Decode, 8 weights from 3 registers** (`decode8`):

```
// lw0, lw1 = low bytes of weights 0-3 and 4-7; nw = eight 4-bit codes (low nibble -> weight b, high -> 4+b)
ha = lop3_sel(nw & 0x07070707, nw << 4, 0x80808080) + base4;   // per byte: s<<7 | (base + o)
hb = lop3_sel((nw >> 4) & 0x07070707, nw, 0x80808080) + base4;
r0 = prmt(lw0, ha, 0x5140);  r1 = prmt(lw0, ha, 0x7362);       // (w0,w1) (w2,w3) as bf16x2
r2 = prmt(lw1, hb, 0x5140);  r3 = prmt(lw1, hb, 0x7362);       // (w4,w5) (w6,w7)
```

`base4 = base * 0x01010101`. Since base + o <= 127 the add never carries into the sign bit. That is about 10 integer
instructions per 8 weights. A variant in chenwainuo's file does `(C & 0x87878787) + Tb` twice (once on
`funnelshift_r(C, C, 4)`) and four PRMT, 9 ops per 8 weights.

**Escapes.** A weight whose exponent bits fall outside the window decodes with its exponent clamped to
`base` or `base + 7`; the kernel adds `x[:, k] * (w - w_decoded)` for it, with both factors exact in FP32
(`esc_delta` rebuilds the clamped value from the stored original and subtracts). Every output then equals the product
with the original weights up to FP32 accumulation order. `prepare()` rejects a packing whose escape share exceeds
1/200 or whose correction is not exact and falls back to uncompressed fragments. Escapes run 0.007-0.014% on
generated judge weights and 0.007-0.050% on real checkpoints.

**Layout.** Weights are stored in mma.m16n8k16 A-fragment order, `[row group][k16 steps / 4][3 parts][32 lanes][16 B]`:
parts 0 and 1 hold the low bytes of a lane's 32 weights over 4 k-steps, part 2 their 32 codes, so each byte streams
once from HBM into registers with 16-byte loads (48 B per lane per 4 steps = 12 bits per weight). x is staged in
shared memory; the BF16 tensor cores accumulate in FP32; split-K runs across warps (smem) and across CTAs (FP32
partials with a self-resetting semaphore, the last CTA reduces) to keep ~128 CTAs streaming.

**Exception trailer (our variant, SASS GEMM + Dev 5).** Instead of a separate escape list folded in an epilogue, each
K step's 1,536 bytes of coded data carry a 16-byte trailer with up to 3 exceptions (1,552 B per step), patched
directly into the decoded A fragments in the main loop; only overflow goes to a slot list, and no overflow means no
epilogue fold.

## Why it fits the hardware and the model

H200 delivers about 12 weights per clock per SM at full HBM bandwidth, and the ALU pipe does 64 ops per clock per SM,
so a decode must stay near 5 ops per weight or below. Variable-length codes (Huffman, ANS) need ~4-5 ALU ops plus a
shared-memory lookup per weight; ZipServ's decoder takes ~21 ALU ops per weight by SASS count and wins only on GDDR
cards. A fixed 12-bit code costs about 1.2 ops per weight and leaves the issue slots to the MMA path. The model side
is the narrow exponent distribution of trained BF16 weights; a matrix with a wide exponent spread would produce too
many escapes and fall back.

The byte saving stops paying as m grows. At m >= 128 the GEMM has enough math per byte that it is no longer
bandwidth-bound, and integer decode does not overlap in-flight HGMMA on Hopper: 286 clocks of ALU and 256 of MMA
became 489 together, not 286.

## Results

| Test (H200, judge-scale us) | Result |
|---|---|
| Small m at the 12-bit floor (alygg77's derivative of vjeux) | qkv m1 8.83 vs 8.75 floor, o m1 5.24 vs 5.34, pooler m1 13.36 vs 13.54 |
| chenwainuo's file | pooler m1 13.53 us, under the BF16 floor of 13.99 |
| bf16 board scores | our cb05 12-bit kernels 1.476; vjeux unchanged 1.4866-1.5201; alygg77 1.5259-1.5502; @AdiverseK 1.569 |
| In-register decode at m128 | o / unpooler 2.4-4.1 us slower, pooler ~12 us slower; QKV128 by producer expansion .671, by register-A decode .647 (reads -10 MB, instructions 1.7M -> 3.9M) |
| 12-bit RS split-K at m128 | 27.0 vs cuBLASLt 19.7 us (11 us of atomics) |
| v73 C12 wgmma GEMM, four T = 32 projections | d32 sliding 0.520x, 0.758x after rework; qkv 27.6 vs Lt 16.7 us; killed 2026-10-26 |
| Exception trailer + push (sass, m 1/8/16/32) | geomean x1.2591 -> x1.2792; judge-like +0.21%; trailer adds +1.6 us in an m128 wgmma mainloop vs +13.9 us for a serial epilogue loop |

vjeux caps the codec routes at T <= 32 (`BFP_MAX_T = 32`): +4-9% there, 10 us slower than cuBLAS at T = 256. The v73
diagnosis: start-up, cross-CTA arrive/wait and a latency-bound split-K reduction (~15 partials per row group, 3-4
dependent L2 trips per output) cost more than the 25% byte saving at 12-50 MB. Per-shape fixed cost dominates at small
m: each 0.1 us of fixed cost is about 1% of the bf16 board.

**Below 12 bits (rejected).** A 3-bit window covers 98.6% of judge weights; with 4-byte exceptions it averages ~11.45
bits, 4.6% fewer bytes. On the board's real weights the 3-bit window had 1.75% escapes, about 222 per warp against a
register cap of 32 in the pooler m16 kernel, predicted 0.8-0.9x. Even a free decode below 12 bits caps the gain at
+2.4%; realistic estimates were +0.5-1% on judge weights and about 0 on real weights, whose exponents spread wider.
Per-tile exponent bases gained nothing. Hopper's generic memory compression on the same weights measured 0.994-1.010x.

**Where the code pays (Muse decode layer, Nov 2-4, 2026).** At T=1 the lossless code wins: reading raw 37.75 MB BF16 scalar-QKV weights instead of the 28.31 MB compressed stream lost .838/.833/.834 (+2.14-2.22 us) on full decode-1, and raw O1 (16 vs 12 MB) and U1 (8 vs 6 MB) lost .66%/.65%. At T128 the decode instructions dominate. A 12-bit bulk pooler decoded by the existing four producer warps cut HBM from 69.11 to 53.51 MB but raised warp instructions from 2.85M to 11.75M and ran .356/.353 against raw cuBLASLt 25.5 us; decoding in the QBIG producer ran .268 (24.8 -> 92.5 us). 11-bit packets with exact corrections lost .7807 on the small FPR path (NCU 20.704 us/4.02M instructions vs 52.8 us/10.05M after the fix) and .534 on the pooler, where real corrections added about 15 us.

## Tradeoffs and pitfalls

- **Only for weight-bound shapes.** Route by m; above ~32 tokens use cuBLAS(Lt) on plain BF16.
- **Escape handling is the hard part.** A serial dependent-load epilogue with shared CAS atomics cost 8-14 us at
  pooler m128; one warp running two runtime divisions and a CAS loop (~3 trips) left ~13% of samples parked at
  epilogue barriers. The trailer fixed the fold but made the stream finish 0.6-1.2 us later on long shapes from its
  per-step broadcast LDS and branch.
- **Escape warps and mbarrier phases.** In vjeux's sk2 kernel each escape warp must observe every ring stage in order
  and hand each slot back, or a parity wait aliases two phases ahead and wedges the ring (reproduced with a delayed
  escape warp).
- **Real weights differ from generated ones.** Real checkpoints had 1-7x the generated escape rate; re-check escape
  counts on the deployed weights and keep the uncompressed fallback.
- **Exactness gate.** Assert in prepare that every correction is exact in FP32 and test round trips bit for bit; the
  router error with the trailer matched base (2.58e-6) and rose to 4.5e-5 with the trailer zeroed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](<https://arxiv.org/abs/2504.11651>)
- [Unweight: how we compressed an LLM 22% without sacrificing quality](<https://blog.cloudflare.com/unweight-tensor-compression>)
- [HPMLL/ZipServ_ASPLOS26](<https://github.com/HPMLL/ZipServ_ASPLOS26>)
- [LeanModels/DFloat11](<https://github.com/LeanModels/DFloat11>)
- [cloudflareresearch/unweight-kernels](<https://github.com/cloudflareresearch/unweight-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Unweight: Lossless MLP Weight Compression for LLM Inference](<https://research.cloudflare.com/papers/unweight-2026.pdf>)
- [Post by @AdiverseK](<https://x.com/AdiverseK/status/2116519029494149293>)

## Related techniques

- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<../gemm-gemv/lossless-bf16-in-gemm-large-m.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<../gemm-gemv/coded-weight-exception-correction.md>)
- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<./entropy-coded-lossless-weights.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Hopper generic compressible memory for weights](<../hardware-os/hardware-generic-memory-compression.md>)
- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<../gemm-gemv/full-k-per-cta-small-m-gemv.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)

<!-- END GENERATED REFERENCES -->
