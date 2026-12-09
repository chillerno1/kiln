---
id: k-permuted-nvfp4-scale-layout-wgmma
name: K-permuted NVFP4 layout so one scale load serves a whole wgmma stage
category: quant-weights
secondary_categories:
  - moe
  - low-level-gpu
  - gemm-gemv
summary: Losslessly permute NVFP4 codes along K inside each 256-K wgmma stage (KPERM3) so each
  lane's k16 steps across all four load groups fall in the same four scale blocks, letting one
  8-byte scale load build all four bf16x2 scale pairs once per stage.
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma RS (register A operand)
  - bf16x2 HMUL2
  - PRMT scale decode
  - vectorized 8-byte loads
model_features:
  - NVFP4 E2M1 expert weights with one E4M3 scale per 16 along K
models:
  - Muse Spark challenge model (Muse Spark Open 816B-A42B NVFP4)
bottleneck: compute
related:
  - nvfp4-expert-scale-handling
  - mixed-input-rs-wgmma-mainloop
  - decode-once-rs-wgmma-expert-weights
  - lossless-6bit-nvfp4-block-scales
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-scale-reencode-exponent-fold
  - early-smem-stage-release
  - wgmma-rs-vs-ss-small-n
  - warp-interleaved-weight-layout
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: MoE judge +1.25% (2.3791 / 2.3518 vs 2.3286 / 2.3439); d32 +2.6%, v16 +3.9%, v32 +3.1%;
      decode-layer judge d32s +3.1%, v16s +5.2%; decode 20.12 -> 18.44 instructions per weight word
lineage:
  origin: alygg77's public Open Kernel Challenge repo (okc-muse-spark-kernels), whose MoE kernel is a
    derivative of vjeux's okc-2026 base. Our board_c17 had an earlier K permutation inside 64-K
    chunks for its scale layout.
  credit:
    - alygg77
    - vjeux (Christopher Chedeau, base kernel)
    - trxphxle (also carries it)
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/trxphxle/okc-2026-muse-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

In a W4A16 MoE kernel on Hopper, the NVFP4 weights are decoded in registers into the A operand of register-sourced
wgmma (RS), with weights as M and tokens as N. Each row has one E4M3 scale per 16 K values. In the natural K order,
every k16 MMA step needs a fresh scale per row, so a lane loads and builds a new bf16x2 scale pair for every step:
16 per 256-K stage. At full HBM bandwidth on H200 the NVFP4 decode already takes 72-80% of issue slots
(about 17 SASS instructions per 8-weight word), and the scale handling is a large share of that.

KPERM3 reorders K inside each 256-K stage at prepare time, losslessly, so that the columns a given lane owns in step j
of each of the four load groups all come from the same scale block. A lane then needs only 4 scale blocks per row per
stage. It fetches them with one 8-byte load, builds the 4 scale pairs once, and reuses them across all four load
groups. The math is unchanged because the activations are read in the same permuted order.

## How it works

A stage covers 256 K = 16 k16 steps. Name a step `s = 4 lg + j` (load group lg = 0..3, step-in-group j = 0..3) and a
lane's fragment column `c` (0..15 inside the step), with lane column group `t = (c >> 1) & 3` and
`i = (c & 1) | ((c >> 3) << 1)`. Stage position `p = 16 s + c` holds original column

```
k = 16 * (4 t + j) + 4 lg + i        # _kperm_src(): a permutation of 0..255 (asserted)
```

So lane t's columns in step j of every load group are scale block `4 t + j`. Prepare applies this to the code
nibbles of every 256-K stage (`_kperm_codes`), then packs codes in the natural mma k order per stage as
`[unit][stage][warpgroup][grp][warp][lane][j]` (8 KB of codes per warpgroup piece) followed by scales laid out
`[stage][warpgroup][warp][g][t][j][h]` (1 KB): the 8 bytes a lane needs, `[j][h]` for its two rows g and g+8, are
contiguous.

The consumer loop (`muse_moe_w4a16.py:2204`):

```
scs = *(uint2*)(stage + 8192 + (warp * 32 + lane) * 8);   // one 8-byte load per stage
build 4 bf16x2 scale pairs from scs (PRMT + IMAD)          // once per stage
for lg in 0..3:  load 16 B of codes, decode E2M1 -> bf16x2, HMUL2 by pair[j], wgmma RS
```

The activation side gets the same order at no runtime cost:

- **gate/up (phase A):** x is K = hidden. The kernel already gathers each routed token's x into a staging buffer, and
  the gather reads the bf16 pairs at the permuted offsets (`B(G) = 8((G >> 1) & 3) + 2(G >> 3) + (G & 1)`).
- **down (phase B):** x is K = intermediate, produced by phase A. `_kperm_rows` reorders the gate/up weight rows so
  phase A's epilogue, storing at its usual positions, already writes the intermediate in the K order phase B reads.

KPERM2, the previous version, reached the same instruction count by holding the expanded pairs differently but
spilled 32 bytes. KPERM3 keeps the single 8-byte load, and the compiler builds the 4 pairs once per stage with no
spill.

Our own `board_c17` MoE file had an older permutation in the same spirit (`_kperm_index`: inside each 64-K chunk,
`k = 64 c + 16 t + 4 st + 2 h + e`) for its fat wgmma path; the team's knowledge brief notes it should be diffed stage
by stage against KPERM3 before porting.

## Why it fits the hardware and the model

The NVFP4 scale is shared by the 4 lanes of an mma A-fragment group, and RS wgmma makes the decode instruction count,
not bytes, the limit once the stream reaches ~4 TB/s. The permutation moves no bytes and removes scale loads and
scale-pair builds from the inner loop, so it only pays on paths where decode issue is the bottleneck: the WGS
(warpgroup RS-wgmma) builds used at 17-256 tokens. The skinny mma.sync paths at T = 1 and 16 do not run the WGS build
and see no gain. It needs a model where the expert weights are static and repacked once at prepare, and a kernel that
already stages activations through a gather or a producer epilogue, so the matching activation permutation is free.

## Results

Measured by alygg77 on H200 (judge, `sfo3` cluster, two runs per arm against a same-hour base), reported in their
`docs/H200_MEASURED_FACTS.md` section 7:

| Measurement | Result |
|---|---|
| Decode instructions per weight word | 20.12 -> 18.44 |
| MoE board score | +1.25% (2.3791, 2.3518 vs 2.3286, 2.3439) |
| Per load, judge | d32 +2.6%, v16 +3.9%, v32 +3.1%; d1 -1.4%, d16 -0.7%, v1 +0.2% (noise, no WGS build) |
| Per load, local kernel time | d32 -2.05 us, v16 -3.01 us, v32 -5.92 us |
| Decode layer | local +0.68%; judge d32s +3.1%, v16s +5.2%, other changed loads +0.5% to +1.2% |
| Prefill experts, T = 753 | KPERM-style one scale pair per lane per 64-K block plus a 2-CTA cluster split-merge: t1s -7.1 us, t1f -6.9 us (+0.35% of prefill board); costs 0.4-0.5% at T = 16,384, so kept only for T < 2,048 |

Permuting the codes alone, without changing the scale decode, gains about zero: the whole gain is the scale work.
A cross-cluster read of +2.46% was misleading; only the same-cluster comparison above counts. Our decode-layer
submissions built on alygg77's file carry KPERM3 as is.

## Tradeoffs and pitfalls

- **Prepare time.** The KPERM build took 273-275 s locally and once 311.9 s, against a 300 s untimed prepare() cap;
  a leaner build took 208-224 s.
- **Register pressure.** KPERM2 spilled 32 B and lost about 2 us at v16 and v32; check `-Xptxas -v` for spills.
- **Every consumer must agree on the permutation.** The codes, the scale layout, the x gather offsets and the gate/up
  row order are four places that have to match; a mismatch is silent garbage, so a bit-exact self-test is needed.
- Only helps decode-issue-bound wgmma paths; leave the natural order for skinny mma.sync paths.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Lossless 6-bit NVFP4 block scales (SC6)](<./lossless-6bit-nvfp4-block-scales.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<../gemm-gemv/early-smem-stage-release.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)

<!-- END GENERATED REFERENCES -->
