---
id: lossless-6bit-nvfp4-block-scales
name: Lossless 6-bit NVFP4 block scales (SC6)
category: quant-weights
secondary_categories:
  - moe
  - low-level-gpu
summary: NVFP4 expert tensors use only about 33 distinct E4M3 scale bytes, all inside one 64-code
  range, so store each block scale as a 6-bit offset (range-checked at prepare) and rebuild the BF16
  scale with the same PRMT + IMAD the raw path uses; it saves 25% of scale bytes, while every
  sub-6-bit and table-based variant lost to decode cost.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PRMT byte permute
  - IMAD into bf16x2
  - wgmma RS consumer
  - cp.async / TMA weight stream
model_features:
  - NVFP4 E2M1 experts with one E4M3 scale per 16 weights (1/9 of weight bytes)
models:
  - Muse Spark challenge model (Muse Spark Open 816B-A42B NVFP4)
bottleneck: memory bandwidth
related:
  - k-permuted-nvfp4-scale-layout-wgmma
  - nvfp4-expert-scale-handling
  - nvfp4-entropy-no-repack-lever
  - fp4-scale-reencode-exponent-fold
  - lossless-12bit-bf16-weight-codec
  - byte-permute-register-lut-decode
  - lossless-codec-exactness-gates
  - nvfp4-e2m1-bf16-shift-mask-decode
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: "keell0renz ~+2% on the MoE at 32-256 tokens; ours: kept at T128/256 and verify-32 in the
      glue and smallt lanes (~18.8 MB fewer reads at T256), T256 and M1 skinny standalone closed,
      composed bundles failed the 0.30% floor; est. +0.1-0.17% for T128 / skinny T8 alone"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "M16 SC6 packets + static FP32 reader norm + CA stack full +.41493%, fresh +.428%; exact
      per-expert 5-bit packets: 28 of 32 experts, reads -.78% but instructions +.58%, no gain"
lineage:
  origin: keell0renz's team (muse-open-kernel-challenge, LESSONS.md section 3) published the 6-bit
    form; our Dev 4 had independently analysed a 5-bit offset index for the same scales on
    2026-10-23.
  credit:
    - keell0renz
    - "@vanderseele (surfaced the release)"
    - Muse Dev 4 (5-bit study)
    - Muse hj Codex loop lanes
  confidence: high
  source_urls:
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md
    - https://x.com/bitcoinduke/status/2116908882119319734
    - https://x.com/vanderseele/status/2116790780924751998
---

## What it does

An NVFP4 expert weight costs 4 bits of E2M1 code plus one E4M3 scale byte per 16 weights: 0.5625 bytes per weight,
of which the scales are one ninth. The E2M1 codes are incompressible (4.000 bits of entropy), but the scales are not:
per tensor they take only about 33 distinct byte values (3.71 bits of entropy), packed into a narrow band of
consecutive E4M3 codes. Storing each scale as a 6-bit offset is lossless whenever every byte of the tensor falls in a
64-code window, and it cuts the scale bytes by 25% (2.8% of all weight bytes).

The whole question is whether the bytes saved pay for the extra decode instructions. They do only where the MoE is
still stream-bound and the decode has slack; on issue-bound paths even this small change can lose.

## How it works

**keell0renz's SC6.** At prepare, check that every scale byte of the expert tensors is in 0x40..0x7F (otherwise keep
raw scales) and store `v = byte - 0x40` in 6 bits. The packing keeps each 6-bit value in the top six bits of a byte
(`v << 2`), so a masked byte is `4v`, and the low two bits of three bytes together carry a fourth value:

```
// skinny unit: a lane's 16 scale bytes rebuilt from 3 words (3072 B per unit instead of 4096 B)
r.x = w0 & 0xFCFCFCFC;  r.y = w1 & 0xFCFCFCFC;  r.z = w2 & 0xFCFCFCFC;
r.w = ((w0 << 2) & 0x0C0C0C0C) | ((w1 << 4) & 0x30303030) | ((w2 << 6) & 0xC0C0C0C0);
```

The raw path turns two E4M3 bytes into a bf16x2 scale pair with one PRMT and one IMAD:
`prmt(word, 0, 0x4040 | b * 0x0101) * 16 + 0x5C005C00`. With SC6 the bytes hold `4v`, so the multiplier becomes 4 and
the constant 0x60006000: `4v * 4 + 0x6000 == (0x40 + v) * 16 + 0x5C00`. The scale-pair build costs the same two
instructions; only the reassembly of the fourth word adds a few LOP3/shifts. The multiplier is kept as an opaque
register (`16 + p.zero`) so the multiply stays an IMAD on the FMA pipe, not shifts on the ALU pipe the FP4 decode
already saturates. In the WGS (warpgroup RS-wgmma) stages a warpgroup piece carries 768 B of scales instead of 1,024
(8,960 B per piece): a u32 plane and a u16 plane per thread, 6 bytes for the 8 scales (4 pairs) of a stage, built once
per stage together with KPERM3's one-load-per-stage layout.

**Our 5-bit study (Dev 4, 2026-10-23).** The judge's generator draws log2(scale) ~ N(7, 0.4), clamped to [8, 448] and
cast to E4M3. On 4 W13 experts (8192 x 256 scales each) that gave 31 distinct bytes, consecutive codes 96..126. Positive
E4M3 bytes are monotone in value, so `idx = byte - base` is lossless in 5 bits; the base folds into the decode
constant (`(idx + base) * 16 + 0x7780 = idx * 16 + (0x7780 + 16 base)`). Three scale pairs per 32-bit word at bits
[s, s+4] and [16+s, 20+s] for s = 0, 5, 10 decode as `((w >> s) & 0x001F001F) * 16 + C`: 5.33 bits per scale, bytes
per weight 0.5625 -> 0.5417 (-3.7%). A 4-bit window covers only 45% from the minimum and 98.7% centred, so 4 bits is
not lossless.

## Why it fits the hardware and the model

Scales come from a QAT-like process whose block amax varies little, so the exponents of the E4M3 scales cluster; that
is a property of the checkpoint, not of NVFP4. On H200 the W4A16 MoE at 32-256 tokens is co-bound by bytes and by
decode issue (decode is 72-80% of issue slots at full bandwidth). A lossless scale code helps only if it removes
bytes without adding instructions on the bound pipe, which is why SC6 reuses the raw path's IMAD and why it lands at
6 bits, the byte-friendly width, rather than at the 5-bit entropy-optimal width.

## Results

| Variant (H200, judge or judge-like) | Result |
|---|---|
| keell0renz SC6 in the wgmma MoE builds | ~+2% on the MoE at 32-256 tokens |
| Ours, first trial | -0.03 to -0.36% at v32, instructions +3.08% |
| Ours, later lanes (glue1101-110312, smallt1102-024239) | kept at T128/256 and verify-32; ~18.8 MB fewer reads at T256; six-bit gate/up packets kept at T16 (d16moe1102-030641) |
| SC6 G1-only reader scale packing | M16 +1.4% |
| Standalone T256 and M1 skinny | closed (compress1101-092653, compose1101-093345, alygg1101-094303) |
| Composed bundles H, K, U with T128 / skinny T8 SC6 | failed the 0.30% qualification floor; standalone estimate +0.1-0.17% |

**Rejected variants** (all bit-exact, from the Nov 1-3 traps file):

| Variant | Result |
|---|---|
| Five-bit packets with arithmetic pair scatter (WGS M256 G1-only) | -1.17% |
| Adaptive and fixed five-bit WGS headers | 0.989-0.997 (reads -1.2%, instructions +2.3%, ICC stalls up) |
| Tiny8 five-bit fallback | -1.9% on its first case; per-expert five-bit T16 packets flat (reads -0.8%, instructions +0.6%) |
| Packed 7-bit scale words with BF16 bias 2^72 | M1 / M8 / M16 -0.600 / -0.179 / -0.372% |
| Six-bit scale-pair shared-memory LUT (4,096 entries, 16 KiB) | flat (M128 / M256 1.0004 / 0.9972) |
| Contiguous twelve-bit scale-pair packing with scatter multiply | M128 / M256 -0.57 / -1.49% (+352 / +176 SASS instructions) |
| SC6 expansion on independent helper warps | M16 / M32 0.9645 / 0.9625; two WGS helpers M128 / M256 0.9807 / 0.9719 |
| Six-bit scales on down-reader jobs | ~-0.3% M16, ~-1.3% M32 |
| Prebuilt BF16 scale operand bitfields (L4) | M128 / M256 -7.329 / -6.443% (two fewer instructions, 11.11% more bytes) |

**Where to decode SC6 (Muse decode layer, Nov 1-3, 2026).** Decoding stays in the consumer. Expanding SC6 scales in the activation producer ran .573/.599/.591 (NCU eligible warps 1.44 -> .80, instructions +5.75%, HBM unchanged), a third producer warp .666, and independent helper warps through a three-slot shared ring .909/.913 (instructions 95.2M -> 100.8M). Moving SC6 mask ops to IMAD by subtraction added 16 instructions and was flat. Exact per-expert 5-bit packets fit 28 of 32 experts and cut reads .78% but added .58% instructions with no gain; mixed 5/6-bit WGS packets lost .9883. At T256 SC6 first lost -.03..-.36% (instructions +3.08% against 18.8 MB fewer reads) before glue's range-checked version was kept at 128/256.

## Tradeoffs and pitfalls

- **Range-check every tensor.** The 6-bit window must hold every scale byte; real checkpoints have 28-56 distinct
  scale bytes per tensor and in down_proj 0.01-0.03% of blocks fall outside any 32-code window, so the 5-bit form is
  not lossless on real weights and a fallback to raw scales is required. Zero or subnormal scales also force the
  fallback.
- **Instruction count decides it, not bytes.** Several variants with identical bytes lost because extraction added
  SASS; check emitted instructions and spills before timing a new layout.
- **Do not move scale expansion to helper warps or shared LUTs.** The added shared writes, reads and ready handshakes
  cost more than the bit-unpack they removed.
- **Keep both layouts if needed.** The 5-bit study suggested holding raw E4M3 for the issue-bound T128/256 paths and
  the compact copy for stream-bound T1-16 (about 2.5% more memory).
- **Gains below the floor need their own run.** A sub-0.3% lever bundled with others failed qualification even where
  each part was positive; qualify it alone.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>) — [Citation 1](<https://github.com/keell0renz/muse-open-kernel-challenge>), [Citation 2](<https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md>)
- [Post by @bitcoinduke](<https://x.com/bitcoinduke/status/2116908882119319734>)
- [Post by @vanderseele](<https://x.com/vanderseele/status/2116790780924751998>)

## Related techniques

- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<./k-permuted-nvfp4-scale-layout-wgmma.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [NVFP4 expert entropy bound: no lossless repack lever](<./nvfp4-entropy-no-repack-lever.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [Lossless fixed-length 12-bit BF16 weight codec](<./lossless-12bit-bf16-weight-codec.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)

<!-- END GENERATED REFERENCES -->
