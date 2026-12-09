---
id: periodic-fp32-fold-low-precision-accumulator
name: Periodic FP32 fold of a reduced-precision accumulator
category: numerics
secondary_categories:
  - attention-kernels
  - gemm-gemv
summary: Accumulate a short run of MMA tiles in the fast low-precision accumulator (FP16 on GeForce
  Ampere, or the reduced-width internal accumulator of FP8 wgmma), then add it into an FP32 total
  and zero it, every 4 or 16 tiles, so long reductions keep their low bits while most MMAs run at
  the fast rate.
hardware:
  - RTX 3090 (sm_86)
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16 f16.f16.f16.f16 (full rate on GeForce Ampere; FP32 accumulate is half rate)
  - FP8 E4M3 wgmma accumulation behaviour
  - __ldcs streaming loads
model_features:
  - EXL3 trellis codebook weights with Hadamard rotation (q38x)
  - long-context FP8 PV in verify attention (Muse)
models:
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge)
  - Muse Spark challenge model
bottleneck: memory bandwidth
related:
  - exl3-trellis-mma-decode-gemv
  - reduced-precision-partials-and-attention-accumulation
  - fp8-wgmma-attention-sm90
  - split-kv-flash-decoding
  - packed-f16x2-softmax-exponentials
  - trellis-int8-dot-product-gemv
projects:
  - project: q38x
    status: default
    date: 2026-12-07
    result: "2x RTX 3090, decode GEMV T <= 8, isolated: down_proj 759 GB/s (93.3% of an 813.5 GB/s copy
      ceiling), gate/up 685 GB/s, in_proj_qkv 674 GB/s; parity unchanged vs FP32 accumulation (mean
      KL 0.001844, top-1 97.25%); +22.4% baseline decode for the whole __ldcs + FP16-MMA kernel, not
      the fold alone"
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "ZhimaoL: rel L2 vs FP32 0.20-0.31 -> 0.025 with a fold every 16 tiles; our kernel's
      split-KV chains are shorter and pass without it"
lineage:
  origin: "Promoting a low-precision tensor-core accumulator into FP32 at a fixed interval is a known
    FP8 practice: DeepSeek-V3's FP8 GEMMs promote to CUDA-core FP32 every 128 elements, and
    SageAttention2 uses two-level accumulation for FP8 PV. In our sources ZhimaoL applied it to FP8
    wgmma PV (the tested revision, every 16 tiles). q38x's use, folding FP16-accumulate mma.sync
    every 4 K-tiles to get the 2x GeForce tensor rate in a trellis GEMV, is original to the
    project's q38x work."
  credit:
    - ZhimaoL (86ecf515)
    - thu-ml (SageAttention2 two-level accumulation)
    - DeepSeek-AI (DeepSeek-V3 FP8 accumulation promotion)
    - turboderp (ExLlamaV3 EXL3 format)
    - project contributors (q38x)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2411.10958
    - https://arxiv.org/abs/2412.19437
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/thu-ml/sageattention
    - https://github.com/turboderp-org/exllamav3
---

## What it does

Tensor-core MMAs sometimes run faster, or only exist, with an accumulator narrower than FP32:

- On GeForce Ampere (RTX 3090, sm_86) `mma.sync` with an FP16 accumulator runs at full rate (~142 TFLOPS), while
  FP32 accumulation runs at half rate.
- On Hopper, FP8 wgmma writes FP32 registers, but the hardware's internal accumulation is narrower than FP32
  (SageAttention2 and others describe it as about FP22; our notes mark the exact width uncertain). Adding many
  small tile products into an already large accumulator drops their low bits.

Both are fine for a short sum and bad for a long one. The fix is to give the fast accumulator only a few tiles at a
time: after every F tiles, convert it to FP32, add it into a separate FP32 total, and zero it.

## How it works

**q38x EXL3 trellis GEMV (`trellis_ldcs_fp16mma_wnt4_impl`).** Each CTA has WK = 8 warps splitting K, each warp
covering WNT = 4 adjacent 16-column N tiles (64 columns). Weights stream through `__ldcs` (evict-first) into a
2-stage register prefetch ring, are trellis-decoded in registers into FP16 B fragments, and feed
`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` with the FP16 accumulator `ch[wt][0..1]` (two half2 registers per
N tile). After every FOLD = 4 K-tiles, and on the last tile:

```
if ((i & (FOLD-1)) == FOLD-1 || i + 1 == myn)
  for wt: f0 = half22float2(ch[wt][0]); f1 = half22float2(ch[wt][1]);
          acc[wt][0..3] += f0.x, f0.y, f1.x, f1.y;  ch[wt][0] = ch[wt][1] = 0;
```

The warps' FP32 partials are then reduced through shared memory and written as split-K FP32 output. The input is
Hadamard-rotated and laid out as [K/16, 8, 16] FP16 (`had128_f32_to_f16_tiled8`), so the activations are already
small and centred, which keeps a 4-tile FP16 sum in range.

**ZhimaoL FP8 PV (86ecf515).** In verify attention with FP8 wgmma PV over long balanced split chains, ZhimaoL found
the accumulator "lost low bits of each tile against a grown accumulator". Every 16 key tiles the PV accumulator is
added into an FP32 copy in shared memory and reset.

## Why it fits the hardware and the model

For q38x the GEMV is memory-bound at T <= 8, but at speculative-verify widths (T = 5-6) the MMA rate starts to
matter, and on GeForce cards FP32 accumulation halves it. The fold adds only a convert and 4 FADDs per N tile every
4 K-tiles, so the cost is small next to the MMAs it speeds up. On data-centre GPUs (A100, H100) FP16 and FP32
accumulation run at the same rate, so the FP16 half of this trick buys nothing there.

For FP8 attention the issue is accuracy, not speed. The fold only matters when one CTA's chain is long: many keys
per split, or no split-KV at all. The Muse kernel's split-KV chains were short enough that it passed without one.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| q38x | RTX 3090, isolated, unthrottled, T <= 8 | down_proj (6 bpw) 759 GB/s (93.3% of 813.5 GB/s copy ceiling), gate/up 685 GB/s (84.2%), in_proj_qkv 674 GB/s (82.8%); 64-layer backbone ~12.2 ms |
| q38x | parity eval vs FP32 accumulation | mean KL 0.001844, top-1 97.25%, unchanged |
| q38x | end to end, 2x RTX 3090 | +22.4% on baseline decode, ~+24% end to end, for the __ldcs + FP16-MMA kernel as a whole (the fold was not measured separately) |
| ZhimaoL (external) | H200 FP8 PV, long-context balanced chains | rel L2 vs FP32 0.20-0.31 -> 0.025 |
| muse-kernel | H200 | not adopted; recommended check: a long-context v32f rel L2 test against FP32 |

## Tradeoffs and pitfalls

- FP16 accumulator range: a few tiles of dot products must stay under 65504. q38x relies on Hadamard-rotated inputs
  and trellis codebook weights of bounded magnitude; a model with outlier activations would need a shorter fold or
  pre-scaling.
- The fold interval is a tuning knob between accuracy and overhead: 4 for FP16 in q38x, 16 for FP8 PV in ZhimaoL's
  kernel. Check both against an FP32 reference on the longest chain you will run, not on short test shapes; the FP8
  error only shows on long balanced chains.
- On q38x an early profile showed the GPUs at 1,935 MHz and 144-154 W, so early losses were kernel-bound, not power
  (the box runs a 230 W cap).
- The FP32 total costs registers (q38x keeps 4 floats per N tile per lane in addition to the half2 accumulators) or
  shared memory (ZhimaoL's smem copy).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](<https://arxiv.org/abs/2411.10958>)
- [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [thu-ml/SageAttention](<https://github.com/thu-ml/sageattention>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)

<!-- END GENERATED REFERENCES -->
