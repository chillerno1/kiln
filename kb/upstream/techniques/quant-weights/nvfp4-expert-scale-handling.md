---
id: nvfp4-expert-scale-handling
name: NVFP4 expert scale application tricks
category: quant-weights
secondary_categories:
  - moe
  - gemm-gemv
  - numerics
summary: "Apply NVFP4's E4M3 block scales cheaply in a W4A16 MoE on Hopper: multiply them into the
  decoded BF16 weights with HMUL2 (pre-scaled by 2^100 or a similar power of two so subnormal
  products stay exact), pair blocks so one scale register serves a whole word, load scales with one
  cp.async.cg per lane, and apply the per-expert global scale only after the FP32 reduce."
hardware:
  - H200 (sm_90a)
  - H100 SXM (sm_90a)
hardware_features:
  - HMUL2.BF16_V2
  - cp.async.cg 16-byte copies
  - mma.sync m16n8k16
  - 2 CTAs per SM occupancy
  - __grid_constant__ kernel parameters (constant bank)
model_features:
  - NVFP4 routed experts (E2M1 + E4M3 scale per 16 + per-expert FP32 global scale)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
bottleneck: compute
related:
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-scale-reencode-exponent-fold
  - lossless-6bit-nvfp4-block-scales
  - smem-lut-fp4-decode
  - dequant-to-smem-ss-wgmma
  - k-permuted-nvfp4-scale-layout-wgmma
  - nvfp4-entropy-no-repack-lever
  - marlin-moe-tuning
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: scale applied to decoded weights by 4 HMUL2 per 8 weights (0.25 per weight); passing global
      scales as __grid_constant__ Params removed 4-6 LDGs but was flat (1.000005 / 1.000093); FP32
      group scales in Params -0.05% to -0.6%
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: prebuilt BF16-pair WGS block scales (+14.3% bytes) .897/.903; expert-global scales as kernel
      params LDG 81->78, flat/.9958; compile-time uniform M1 scale bits LDG 80->77, .99966
lineage:
  origin: Ladder of scale placements from Kushagrabainsla's public Open Kernel Challenge MoE kernel
    (EXPERIMENTS.md M1-M22); product-LUT variant from chenwainuo's public OKC repo;
    constant-parameter scales tried by the project's Muse Codex lanes.
  credit:
    - Kushagrabainsla (KB, OKC team)
    - chenwainuo (OKC team)
    - the project's Muse team (Codex hill-climb lanes cta2 / bytes / alygg / d16moe)
  confidence: high
  source_urls:
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md
---

## What it does

NVFP4 stores every 16 weights with one E4M3 scale byte, and each expert also has an FP32 global scale. A W4A16 MoE kernel on Hopper has no hardware block-scaled MMA, so it has to apply the scales in software, and at small token counts the scale handling competes with the E2M1 decode for the same integer and FMA issue slots. This entry collects the choices that decide that cost: where the scale multiply goes, how to keep the arithmetic exact when the decoded weights are subnormal, how to load the scale bytes, and where to apply the global scale.

## How it works

### Where to multiply the block scale

There are four places, measured in this order of preference:

1. **On the decoded weights, in BF16, before the MMA.** After the bit-placement decode ([nvfp4-e2m1-bf16-shift-mask-decode](../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md)) each 32-bit word gives four bf16x2 registers. One HMUL2 per register by a bf16x2 scale costs 4 HMUL2 per 8 weights (0.25 per weight), independent of how many tokens the MMA serves. This is what Muse's kernels and KB's final kernel do.
2. **On the FP32 accumulator after each MMA.** If each m16n8k16 covers exactly one 16-wide scale block, the scale can multiply the MMA's FP32 result. That costs 4 FMAs per MMA, and the count grows with the token tile N. KB's M1 did this; moving the scale onto the weights (M7) removed those FMAs and raised KB's board score from 0.728 to 0.825.
3. **After an unscaled k16 MMA over raw codes.** Muse Research costed this at 0.5 FFMA per weight at N = 8, twice the HMUL2 route.
4. **In a code x scale product lookup table.** chenwainuo's kernel kept a shared table of 16 E2M1 codes x 256 E4M3 bytes = 4,096 BF16 products (8 KB); 128 producer threads looked up (code, scale byte) and wrote finished BF16 operands to shared memory for SS wgmma. The LUT made that kernel 1.49x faster than itself without it, but the whole design still ran at about 0.27x of Marlin. See [smem-lut-fp4-decode](../quant-weights/smem-lut-fp4-decode.md) and [dequant-to-smem-ss-wgmma](../gemm-gemv/dequant-to-smem-ss-wgmma.md).

### Keeping subnormal products exact

The cheap decode yields e2m1 x 2^-126, which for the 0.5 code is a BF16 subnormal. Multiplying by a small E4M3 scale could then underflow. The fix is to carry a large power of two through the scale and remove it once in the FP32 epilogue:

- KB scaled x by 2^100 in registers in M1 so FP32 products stay normal, and in M7 applied E4M3 x 2^100 to the weights: "E2M1 x E4M3 x 2^100 is exact in BF16 and stays normal."
- Muse's integer scale decode builds the power of two into the conversion itself: `byte*16 + 0x7780` gives bf16(scale x 2^119), or `(byte<<4) + 0x5c00` gives bf16(scale x 2^64), with the leftover factor applied in the FP32 epilogue together with the global scale.
- KB's M4 converted E4M3 to FP32 by `bfe + imad`, after `prepare()` checked that all scales are positive normal and otherwise used the exact hardware path.

### Sharing one scale register across a word (mixed-block pairs)

KB's M12 permuted the weights so that each BF16 pair holds position 4q+i of two adjacent scale blocks 2w and 2w+1. One scale register (the two blocks' scales in its two halves) then serves a whole 32-bit word, which halves the scale building. The activations were staged interleaved to match (`x[16(2w)+4q+i], x[16(2w+1)+4q+i]`), so one 16-byte shared read feeds both MMAs of a word, halving the x reads too. Board 1.497 -> 1.602.

### Loading scale bytes

The 8 slots of a pipeline stage have contiguous 64-byte scale blocks, so KB's M16 loads a stage's scales with one `cp.async.cg` of 16 bytes per lane instead of eight predicated 8-byte copies, and loads the x fragments of a word once before the row-tile loop. Board 1.654 -> 1.730. (M11's earlier compact scale ring, one 64-byte copy per slot, let 3 CTAs per SM fit but gave no gain: 1.497 -> 1.478.)

### Where the global scale goes

Apply the per-expert FP32 global scale after the FP32 reduction and the BF16 cast, not inside a LUT or the block scale. chenwainuo found that folding it into the product LUT is wrong at BF16 precision: 1.5 became 1.5078125. In Muse's kernels it rides with the epilogue's power-of-two factor (`gsc = p.gsA[ce] * TWO62`).

Muse also tried passing the exact global scales through `__grid_constant__` kernel Params (constant bank) instead of loading them: it removed 4-6 LDGs per CTA, but timing was flat (1.000005 and 1.000093; M1 0.9958). Embedding FP32 group scales per state in Params lost 0.05% at M128/M256 and 0.6% at M1/M8 (full screen -0.25%, 64 random cases, no spills).

## Why it fits the hardware and the model

On sm_90 the decode-and-scale loop is issue-bound once the memory pipeline is good: KB's SASS count at M11 was about 520 instructions per 2 KB step, of which about 150 E2M1 decode, about 60 scale building, 64 HMUL2 and only 16 HMMA. Every scale instruction that scales with N, or with the number of blocks per word, comes straight out of throughput. NVFP4's per-16 block size means one scale per two bf16x2 registers, so pairing blocks and applying scales on the weights side keeps the cost fixed per weight. On Blackwell, block-scaled MMA applies the scales in hardware and none of this is needed ([native-fp4-block-scaled-mma](../quant-weights/native-fp4-block-scaled-mma.md)).

## Results

KB's ladder, H200 pod, board score (multiple of the challenge reference), each step keeping two CTAs per SM:

| Step | Change | Board |
|---|---|---|
| M5 | norm kernel fix (before scale work) | 0.728 |
| M7 | block scale applied to weights in BF16 by HMUL2, x unscaled, E4M3 x 2^100 | 0.825 |
| M10 -> M12 | mixed-block BF16 pairs, 16-byte interleaved x reads | 1.497 -> 1.602 |
| M14 -> M16 | one 16-byte `cp.async.cg` scale copy per lane | 1.654 -> 1.730 |
| M16 -> M22 | routing computed inside the GEMM CTAs | 1.736 -> 1.797 |

KB's submitted MoE scored 1.704 officially. Muse's Params experiment: flat. chenwainuo's product LUT: 1.49x faster than the same kernel without it, about 0.27x of Marlin overall; a register-A transposed routed down-projection ran 0.50-0.57x of Marlin.

**Decode layer (Muse hj, Nov 2-3, 2026).** Prebuilding BF16 scale pairs for the WGS path cut instructions from 95.2M to 89.6M but added 14.3% bytes (DRAM 696.9 -> 795.2 MB) and lost .897/.903. Passing exact uniform per-expert global scales as kernel parameters really removed loads (LDG 81 -> 78; 80 -> 77 for compiled constants) and was flat (.99966, .9958).

## Tradeoffs and pitfalls

- **Anything that costs the second CTA per SM loses.** In KB's kernel a wgmma inner loop scored 1.640 against mma.sync's 1.730 even though registers fell 112 -> 88, and 16-byte vector `red.add` atomics for split-K partials won on an H100 but lost on an H200.
- **Do not fold the global scale into a BF16 LUT or block scale.** 1.5 became 1.5078125 in chenwainuo's kernel; apply it after the FP32 reduce.
- **A HALF(sf * 128) scale transform corrupts FP8 subnormal scale 0x01** (chenwainuo's old transform). Range-check scales at prepare time and fall back to an exact path when any is subnormal or zero.
- **LUT variants that lost** in chenwainuo's kernel: a rolled loop (-101.9 us even though registers fell 59 -> 48 and CTA capacity rose 4 -> 5), pair2 (-44/-47 us), two-value scatter (-82 us).
- **Constant-bank scales do not help when the LDGs are not on the critical path.** Removing 4-6 global loads per CTA changed nothing measurable.
- **Measurement venue.** KB's ncu was blocked on RunPod (ERR_NVGPUCTRPERM), so their diagnosis used debug switches (skip math, skip atomics) and nsys kernel times; H100 results did not carry over to H200.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md>)

## Related techniques

- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<./k-permuted-nvfp4-scale-layout-wgmma.md>)
- [NVFP4 expert entropy bound: no lossless repack lever](<./nvfp4-entropy-no-repack-lever.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)

<!-- END GENERATED REFERENCES -->
