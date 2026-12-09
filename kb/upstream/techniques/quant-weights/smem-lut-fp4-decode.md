---
id: smem-lut-fp4-decode
name: Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)
category: quant-weights
secondary_categories:
  - low-level-gpu
  - gemm-gemv
  - moe
summary: "Decode 4-bit (and 3-bit/2-bit codebook) weights through a table in shared memory: a
  256-entry half2/bf16x2 pair table, or a (code x scale byte) table holding pre-scaled BF16
  products; it lost to register mask/shift decode on Hopper (H200) in every Muse test but is the
  shipped decode for MXFP4, cb3 and cb2 experts on Volta (V100)."
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - shared-memory LUT
  - LDS.32 / LDS.128
  - half2 hmul2
  - fp16 exponent-bit construction
  - bank-duplicated tables
model_features:
  - NVFP4 (E2M1 + E4M3 scale per 16)
  - MXFP4 (E2M1 + E8M0 scale per 32) experts
  - non-uniform 3-bit and 2-bit expert codebooks
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse challenge prefill_layer)
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - nvfp4-e2m1-bf16-shift-mask-decode
  - byte-permute-register-lut-decode
  - hotness-split-native-mxfp4-cold-requant
  - on-gpu-codebook-requant-at-load-scale-search
  - per-expert-scalar-quant-tiers
  - nvfp4-expert-scale-handling
  - marlin-moe-tuning
  - nvfp4-dp4a-integer-gemv
  - emulate-reference-precision-without-native-format
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-24
    result: "REJECT_FIXED_LUT: T753 761.120 -> 812.230 us (+6.7%), T16384 9040.160 -> 9227.408 us
      (+2.1%) on H200, all 6 balanced observations lose"
  - project: volta
    status: default
    date: 2026-10-21
    result: "vlut_fp4 / cb3 / cb2: 813 / 826 / 633 GB/s for 48 experts x 8 tokens on V100; KL 0.175 at
      25 GB of experts per GPU"
lineage:
  origin: Two separate lines. FLUTE (Han Guo et al., HanGuo97/flute, arXiv 2407.10960) is the
    published shared-memory pair-LUT decoder with bank-duplicated tables; Muse surveyed it and
    chenwainuo's public OKC competitor repo tried a code x scale product LUT. The scaled byte-plane
    LUT (Muse) and the Volta half2 pair LUT tiers are original to the project's projects; Volta's
    formats came from dsx-amd's cb3/cb2 codebooks.
  credit:
    - Han Guo et al. (FLUTE)
    - chenwainuo (OKC public repo LUT experiment)
    - the project's Codex team (Muse kernel)
    - project contributors (Volta Main and Volta Scout sessions, dsx-amd)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.10960
    - https://github.com/HanGuo97/flute
---

## What it does

A 4-bit weight can be turned into a 16-bit float two ways: compute it in registers (mask, shift, build exponent
bits, multiply by the block scale) or look it up in a small table in shared memory. The lookup is the natural choice
for non-uniform codebooks, where there is no arithmetic shortcut, and it can fold the block scale into the table so
that one load replaces the scale multiply. This page collects every shared-memory LUT decoder the project's projects built
or measured: three variants for NVFP4 on Hopper, all rejected, and the pair-LUT tiers that Volta ships on V100.

## How it works

**Pair LUT (FLUTE).** A 256-entry bf16x2 (or half2) table `qmap2[i*16 + j] = (qmap[i], qmap[j])` gives two decoded
values per 32-bit LDS. To avoid bank conflicts the table is copied D times (D = 1, 8, 16 or 32) and lane l reads word
`i*D + l % D`; D = 32 is conflict-free. Per 8 values: 3 SHR + 4 AND + about 4 address calcs, 4 LDS.32, 4 HMUL2 for the
scale. It needs FLUTE's offline `_pack_4bit` (a tile-specific transpose plus pair swap). It is exact for E2M1,
including -0.

**Code x scale product LUT (chenwainuo, OKC repo).** An 8 KB shared table maps (16 FP4 codes x 256 E4M3 scale
bytes) to the BF16 product, so decode is one U16 lookup per weight and the scale multiply disappears. A 2 KB variant
stores 8 magnitudes x 128 scale magnitudes and restores the sign with XOR. The table is model-independent and shared
by every expert; each CTA copies it from global into shared memory once with all 256 threads before its existing
initialization barrier.

**Scaled byte-plane LUT (Muse, prefill-scaled-lut-v1).** The baseline path reads bit-permuted FP4 words, rebuilds
four BF16 pairs by masks and shifts, constructs biased E4M3 scale bits, and issues four packed BF16 multiplies per
eight values. The proposal kept standard CUTLASS-reordered nibbles and a universal 4 KiB table: each scale byte
selects eight positive FP4 magnitudes already multiplied by that scale (and divided by the native decoder's 128
bias). Two LDS.128 loads fetch the byte-plane codebooks for the two scale rows a lane needs, and PRMT plus sign
operations form the same four BF16 pairs. A CPU proof matched 42,768 word/scale cases, including signed zero and
every scale-bit pattern, against the existing decoder.

**Volta pair LUT (vlut_fp4 / cb3 / cb2).** Two adjacent weights form one table index: a byte for FP4, 6 bits for the
3-bit codebook (cb3), 4 bits for the 2-bit codebook (cb2). The block copies a 256 / 64 / 16-entry half2 table plus a
256-entry E4M3 -> half table into shared memory. `vlut_idx<FMT>(q, p)` extracts pair p from the unit's words (for
FP4: `(q[p >> 2] >> (8 * (p & 3))) & 255`), and decode is `v = hmul2(ts[idx], s2)` with `s2` = scale times a
per-matrix multiplier. Weight order inside a unit is natural, so the activation needs no permutation.

For the MXFP4 tier, each 32-weight unit is 4 u32 words of checkpoint nibbles plus one E8M0 byte. The E8M0 scale
2^(b-127) becomes an fp16 by writing its exponent bits directly:

```
fp16_bits = clamp(b - 112, 1, 30) << 10      // 2^(b-127), clamped to fp16's normal range
```

Every expert starts at this exact tier and is demoted to cb3 or cb2 by routing coldness under a byte budget.

## Why it fits the hardware and the model

On H200, register decode is cheap: E2M1 to BF16 is a few LOP3 and shifts, and the decode overlaps wgmma. A table
lookup costs shared-memory bandwidth and bank conflicts that compete with the MMA operand traffic, and the table and
its prologue copy cost shared memory and a little occupancy. All three Hopper attempts lost for those reasons.

On V100 there is no FP4 math and no native E4M3, and cb3/cb2 are non-uniform codebooks with no magic-number trick,
so a lookup is the only cheap decode. Once an expert sees more than one token, Volta's expert kernels are limited by
decode instruction count, and a pair lookup plus one `hmul2` per two weights is about as few instructions as the
format allows.

## Results

**Muse kernel, H200 (rejected).**

| Variant | Measurement | Result |
|---|---|---|
| Scaled byte-plane 4 KiB LUT, prefill_layer | T753 tokens | 761.120 -> 812.230 us (+6.7%) |
| Scaled byte-plane 4 KiB LUT, prefill_layer | T16384 tokens | 9040.160 -> 9227.408 us (+2.1%) |
| Folded LUT variant | same two shapes | +6.72% / +2.07% |
| FLUTE-style pair LUT for NVFP4 MoE | vs DQ7 register decode, nine bit-exact decode variants in a Muse decode micro-benchmark | 38-51% slower (the PRMT register LUT used by quack, Triton and TRT-LLM: 36% slower) |

The scaled-LUT receipt shows all 8 targeted canonical checks passing and all 6 balanced timing observations losing;
the existing best cohort was kept.

**chenwainuo, OKC public repo, H200 (rejected by its author).** The repo's HISTORY.md gives a whole MoE serving
comparison against Marlin: SS-wgmma with producer decode into shared memory plus the full 8 KB LUT ran at a
Marlin/LUT ratio of 0.270 (Marlin anchor 124.2 us vs LUT 497.1 us in one same-context measurement), 0/8 wins. The
LUT was 1.49x faster than the same SS kernel without it (8/8 wins), so the table helped that kernel but did not
close the gap. A rolled down-projection variant cut registers 59 -> 48 and raised active CTAs 4 -> 5 but lost
101.9 us. Offline codegen showed the full table cutting static instructions (up projection 1272 -> 944) while raising
registers (32 -> 40). Separately, a register-A transposed NVFP4 routed down-projection ran at 0.50-0.57x of Marlin
(the repo's reports/2026-10-25-wgmma-pipeline-development.json and -token16-development.json).

**Volta, V100-SXM2-32GB (shipped).** Commit [revision omitted]: vlut_fp4 / cb3 / cb2 reach 813 / 826 / 633 GB/s for 48 experts
x 8 tokens. Evaluated on the HF checkpoint at 25 GB of experts per GPU (0 MXFP4, 10,342 cb3, 5,018 cb2 experts): KL
0.175, top-1 81.7%, ppl 9.13, against 0.406 for the earlier v5 2-bit build. The MXFP4 exact tier is opt-in in practice:
the published 27.5 GB pack holds 0 MXFP4 experts because everything had to shrink.

**Volta Scout vlut2 (experimental, not integrated).** A reworked 1-token cb3 gate/up kernel: 4 warps per block
instead of 8 (the 90 x 8-warp grid put 2 blocks on 10 of the 80 SMs and those set the span), blocks walking real
task entries so empty blocks exit, all 16 lookups and 8 activation fragments of a unit issued before its 8 mma
(decode-only 17 -> 11.7 us per 32 units), and 16-byte staged weight loads. Bit-identical, gate/up 31.2 -> 18.6 us at
1 token, 31.9 -> 21.0 at 8, 40.1/40.5 -> 28.8/29.8 at 12/16; down got slower (10.4 -> 12.3 us), so the old down kernel
stays. In the engine it lost while the shared-expert slice ran beside it on the side stream, and a 2026-10-24
feasibility review did not schedule it.

## Tradeoffs and pitfalls

- Folding the NVFP4 per-tensor global scale into the LUT is wrong. chenwainuo's counterexample: a = [1, 1],
  w = [1, 2^-8], global 1.5 gives canonical 1.5 but folded 1.5078125. Apply the global scale after the FP32 reduce
  and BF16 cast; a correct table then needs no expert dimension.
- An earlier `HALF(sf * 128)` scale transform corrupted the FP8 subnormal scale 0x01. Tables must preserve signed
  zeros, negative scales and every FP8 subnormal.
- A per-CTA table copy costs shared memory (8 KB per CTA) and prologue traffic: about 2.16 MB of aggregate requests
  for 132 CTAs x 4 grouped launches in the Muse proposal. Bank conflicts and contention with MMA operand delivery
  were unpriced in that proposal and were what reversed the result.
- Constant memory is a poor home for these tables: random indexing serializes warp addresses.
- A register-resident full table would need 2048 32-bit registers per lane; distributing it needs shuffles and loses
  the free lookup.
- Volta bit identity limits the vlut2 floor: each output is one 256-mma chain in one warp at KC 1024 (about 10.5 us),
  and splitting across warps reassociates the K sum.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fast Matrix Multiplications for Lookup Table-Quantized LLMs](<https://arxiv.org/abs/2407.10960>)
- [HanGuo97/flute](<https://github.com/HanGuo97/flute>)

## Related techniques

- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [On-GPU codebook re-quantization at load with group-scale search](<./on-gpu-codebook-requant-at-load-scale-search.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<../numerics/emulate-reference-precision-without-native-format.md>)

<!-- END GENERATED REFERENCES -->
