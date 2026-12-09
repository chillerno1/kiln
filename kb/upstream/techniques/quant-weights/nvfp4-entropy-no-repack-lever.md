---
id: nvfp4-entropy-no-repack-lever
name: "NVFP4 expert entropy bound: no lossless repack lever"
category: quant-weights
secondary_categories:
  - methodology
summary: "Measure the byte entropy of NVFP4 expert weights before building a lossless codec: E2M1
  codes carry 4.000 bits and E4M3 scales 3.71 bits, so lossless recompression of the codes saves at
  most about 5%, and only the block scales have exploitable structure."
hardware:
  - H200 (sm_90a)
hardware_features:
  - no block-scaled MMA on sm_90
model_features:
  - NVFP4 routed experts (E2M1 codes + E4M3 scale per 16)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
bottleneck: memory bandwidth
related:
  - lossless-6bit-nvfp4-block-scales
  - entropy-coded-lossless-weights
  - lossless-12bit-bf16-weight-codec
  - e2m1-to-e4m3-exact-upconvert
  - nvfp4-e2m1-bf16-shift-mask-decode
  - nvfp4-expert-scale-handling
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "codes uniform over 16 patterns (3.875 bits by value): entropy coding saves <= 3%; 5-bit
      scale index dropped (escapes in nearly every 128-row block); no repack lever"
lineage:
  origin: Muse team's own analysis (Research pass, 2026-10-26), independently matching alygg77's
    measured negative result (#6 in their NEGATIVE_RESULTS.md); keell0renz found the one exception,
    lossless 6-bit block scales.
  credit:
    - the project's Muse team (Research)
    - alygg77
    - keell0renz
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/keell0renz/muse-open-kernel-challenge
---

## What it does

When a decode kernel streams weights at HBM bandwidth, fewer bytes per weight means proportionally less time, so a lossless recompression of the weights looks attractive. This entry is the measurement that rules it out for NVFP4 experts: compute the empirical entropy of the 4-bit codes and of the E4M3 block scales over the real checkpoint and compare with their stored width. If the entropy equals the stored width, no codec, however clever, can shrink the bytes, and the kernel's speed has to come from somewhere else.

For the Muse Spark NVFP4 experts the answer was clear. The E2M1 codes use exactly 4.000 bits (uniform over all 16 bit patterns; 3.875 bits if +0 and -0 are counted as one value), and the E4M3 scales 3.71 bits against their 8 stored bits per 16 weights. The best practical code saves about 5% of the bytes in total.

## How it works

1. Histogram the 16 nibble values over all routed-expert weights, and the 256 scale byte values per tensor. Shannon entropy H = -sum p log2 p gives the lower bound on bits per symbol for an order-0 coder.
2. Check whether neighbouring symbols are independent (joint histograms of pairs). For these weights they are: the experts look like independent random draws.
3. Convert to a byte budget: codes are 4 bits of every 4.5 bits per weight, scales 0.5. Even compressing the scales from 8 to 3.71 bits only removes about 0.27 bits per weight, about 6% of the bytes, before decode overhead.
4. Weigh the bytes saved against the extra decode instructions. The Muse measurements showed the MoE was not purely byte-bound: adding 25% more MoE bytes cost only 2-6% time, so a 3-5% byte saving buys at most about 1%, and the variable-length decode would cost more than that in issue slots (the integer pipe was already the near-binding resource, see [nvfp4-e2m1-bf16-shift-mask-decode](../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md)).

The same Research pass also closed the other "repack" levers for NVFP4 on Hopper:

- **Block-scaled MMA:** sm_90 has none, so the scales must be applied in software either way.
- **Scale after an unscaled k16 MMA:** costs 0.5 FFMA per weight at N = 8, against 0.25 HMUL2 per weight for scaling the decoded weights.
- **E2M1 -> E4M3 upconvert:** exact, but it needs FP8 activations, which the challenge rules did not allow ([e2m1-to-e4m3-exact-upconvert](../quant-weights/e2m1-to-e4m3-exact-upconvert.md)).

## Why it fits the hardware and the model

NVFP4 codes come from a quantizer that already spreads values across the 16 levels, and the E4M3 scale per 16 normalizes each block, so the code distribution is close to flat by construction. That is the opposite of BF16 weights, where the same Research pass measured 10.46 bits of entropy per 16-bit weight (sign 1.00, exponent 2.54, mantissa 6.97) and a fixed 12-bit lossless code is practical ([lossless-12bit-bf16-weight-codec](../quant-weights/lossless-12bit-bf16-weight-codec.md)). Any well-designed low-bit format should be expected to sit near its entropy; the check is cheap and should come before building a codec.

## Results

| Measurement | Who | Result |
|---|---|---|
| E2M1 code entropy | alygg77; Muse Research | 4.000 bits (patterns); 3.875 bits by value; entropy coding saves <= 3% |
| E4M3 scale entropy | alygg77 | 3.71 bits |
| Best practical lossless code, whole expert | alygg77 | about 5% of bytes |
| 5-bit scale index with escapes | Muse | dropped: the real checkpoint escapes in nearly every 128-row block |
| Byte sensitivity of the MoE | Muse | +25% MoE bytes costs only 2-6% time |
| 6-bit per-tensor scale dictionary | keell0renz | lossless, about +2% on the MoE board at 32-256 tokens; each tensor has only 33 distinct E4M3 scale bytes |

alygg77's verdict in their negative results: "The weights behave like independent random draws. Kernels that beat our byte floor are faster for other reasons."

## Tradeoffs and pitfalls

- **Entropy of the scales is per tensor, not global.** keell0renz's win came from noticing that each tensor uses only about 33 distinct scale bytes, which a 6-bit range-checked index into a per-tensor dictionary covers exactly ([lossless-6bit-nvfp4-block-scales](../quant-weights/lossless-6bit-nvfp4-block-scales.md)). Muse's 5-bit index with escapes failed because real scales escape in nearly every 128-row block. A global histogram hides this; measure the distinct-value count per tensor.
- **Bytes are not time.** Check the kernel's byte sensitivity (add or remove a known fraction of bytes and time it) before forecasting a gain from compression.
- **Generated test weights mislead.** The Muse judge's synthetic weights (randn/sqrt(K)) have different statistics from real checkpoints; the BF16 analysis notes that real weights have a wider exponent spread, so gains measured on synthetic data may vanish.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)

## Related techniques

- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<./entropy-coded-lossless-weights.md>)
- [Lossless fixed-length 12-bit BF16 weight codec](<./lossless-12bit-bf16-weight-codec.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<./e2m1-to-e4m3-exact-upconvert.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)

<!-- END GENERATED REFERENCES -->
