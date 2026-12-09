---
id: exhaustive-search-minimal-decoder
name: Exhaustive search proving a minimal dequant op count
category: methodology
secondary_categories:
  - quant-weights
  - low-level-gpu
  - numerics
summary: Before tuning a weight decoder further, enumerate every lossless bit layout and every op
  sequence in a stated instruction family (shift/rotate + LOP3 mask) on the CPU to prove the minimum
  integer-op count for a bit-exact NVFP4 -> BF16 decode; the bound tells you how much decoder work
  can still gain and when only a different packing or a new instruction family can beat it.
hardware:
  - H200 (sm_90a)
hardware_features:
  - LOP3
  - SHF / rotate
  - IMAD
  - HMUL2
  - PRMT
  - mma.sync BF16
model_features:
  - NVFP4 E2M1 weights with E4M3 per-16 scales
  - W4A16 MoE experts
models:
  - Muse Spark challenge model
bottleneck: compute
related:
  - nvfp4-e2m1-bf16-shift-mask-decode
  - per-weight-instruction-budget
  - byte-permute-register-lut-decode
  - smem-lut-fp4-decode
  - ncu-executed-instruction-census
  - perturbation-slope-binding-resource
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "11 integer ops + 4 HMUL2 per 8 values proven minimal for single-word shift/mask layouts
      (best of 1,680 tilings); integer multiply-spread then cut integer ops to 8: NT1 19.56 -> 16.56
      instr/tile, geomean only 1.010x faster"
  - project: muse-kernel
    status: rejected
    date: 2026-10-28
    result: no 4-translate tiling of Z32 exists; DQ7's 9 ops per word is the minimum in the rotate/shift
      + LOP3 family, so the hoped -2.00 instr/tile does not exist there; repack dead at gate (CPU
      only, no GPU job)
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: 31-op BREV-XOR decoder found (202,461,968 updates) but -1.165% at M256; no seven-op
      shifted-view decoder can read all 32 code bits (455 layouts, max 30 of 32 bits)
lineage:
  origin: "Original to the project's Muse kernel team: Dev 4 wrote decode_search.py at the
    Supervisor's request; the multiply-spread decode came from the team's Mechanism Lab (serving-010
    / moe-w4a16/006); the X1 search was written by decode-wf workflow agents."
  credit:
    - Muse kernel Dev 4
    - Mechanism Lab
    - decode-wf workflow agents
    - Supervisor session
  confidence: high
  source_urls: []
---

## What it does

In an issue-bound W4A16 MoE kernel each 32-bit word of packed NVFP4 codes must become BF16 operand registers for the
tensor core, bit-exactly equal to E2M1 x E4M3 (times a fixed power of two folded into the epilogue). Every
instruction in that decode costs issue slots. Instead of hand-trying layouts, the team wrote small CPU programs that
enumerate every lossless bit layout the prepare step could choose and every op sequence within a stated family, and
report the minimum. A proven floor ends a line of work or tells you which assumption to break.

## How it works

**Cost model.** Each BF16 half of an output register needs its magnitude bits at positions 6, 7, 8 (and +16 for the
upper half) and its sign at 15 (and 31): mask `0x81C081C0`. An extraction term is `(word shifted/rotated by s) &
submask`. Distinct nonzero shifts cost one op each and can be shared; per pair, magnitude and sign cost 1 op if they
come from the same shifted copy, else 2. Observed SASS matches this (a nonzero-shift term is shift + LOP3; the OR of a
second term fuses into its LOP3).

**Search 1, `decode_search.py` (Dev 4, 2026-10-23).** Enumerate every layout that places each pair's magnitude and
sign bits through shifted copies of the word. The best of 1,680 tilings costs 11, which was the layout already in
use. Folding signs into the scale with an XOR LOP3 is not cheaper (3 ops for an aligned pair instead of 2). Earlier
searches had shown byte moves (PRMT) and funnel shifts over two words don't tile either.

**The scale multiplies are irreducible too.** E4M3 has a 3-bit mantissa, so code x scale needs 4-6 significant bits
and cannot be folded into the 4-bit codes losslessly. The scale varies with the weight row, so it cannot move to the
activations. Applying it on FP32 accumulators takes 4 FFMA per tile at one token tile (the same count as 4 HMUL2) and
more at NT > 1. Floor for an exact BF16 A operand built in registers: 11 + 4 = 15 instructions per 8 values.

**Breaking the bound by leaving the family.** The Mechanism Lab found an integer multiply that spreads bits: pairs 1-2
are rotations, pair 3 is `((q & 0x001B001B) * 0x1084) & M`. That is 8 integer ops instead of 11, exact on all shapes.
The multiply was outside the search's instruction family.

**Search 2, `x1_search.py` (2026-10-28).** A later repack (dq4 r3) hoped to save 2 instructions per tile with a new
layout. The target set is O = {6,7,8,15,22,23,24,31}; a one-term register with shift s forces its 8 stored bits to the
cyclic translate O - s, and the four registers' stored sets must partition Z32. The script brute-forces (a)
partitions of Z32 into 4 translates of O (would give 7 or 8 ops) and (b) 3 disjoint translates plus a remainder
extractable in <= 3 ops (all 48 disjoint translate triples). Both are empty. The obstruction is mod 16: O = A u
(A + 16) with A = {6,7,8,15}, and A does not tile Z16. Minimum 9 ops per word, which is the shipped DQ7 layout
(1 + 2 + 2 + 4).

## Why it fits the hardware and the model

Hopper has no `cvt.rn.bf16x2.e2m1x2` (Blackwell does), so FP4 decode on H200 is integer ALU work competing with
address math, mbarrier waits and loop control for issue. The NVFP4 format fixes the bits, and the challenge rules
required exact BF16 operands, so the only free choices were the prepare-time bit layout and the instruction sequence:
a finite space that a CPU can enumerate in seconds.

## Results

| decode | integer ops per 8 values | other |
|---|---|---|
| Muse layout before v15 (proven floor for shift/mask single-word) | 11 (8 LOP3/SHF + 3 IMAD.SHL) | + 4 HMUL2 |
| v15 multiply-spread | 8 | + 4 HMUL2 |
| QuACK 0.6.5 `decode_e2m1x8_to_bf16x8` | 15 (10 PRMT LUT + 3 LOP3 + SHF + IMAD.SHL) | Marlin scheme costs the same plus 4 fixup HMUL2 |
| SGLang Marlin NVFP4 | ~12-14 | + 4 fixup HMUL2 (~18 per 8 total) |

v15 on H200, same process, 4 seeds x 40 reps (us, v15 vs HEAD): bs1 39.6 / 40.2, bs8 92.2 / 94.5, bs16 134.3 / 140.5,
bs32 198.7 / 199.3, bs128 265.7 / 263.7, bs256 343.8 / 336.9; geomean 1.010. SASS went from 19.56 to 16.56
instructions per tile at NT1 and 27.4 to 23.5 at NT4, no spills. 15% fewer instructions bought ~1% time: issue was
not the whole limit.

The X1 search killed the dq4 r3 repack at the gate with no GPU job spent.

**Muse decode-layer decoder searches (Nov 1-4, 2026).** The bytes and rw lanes ran a long series of exhaustive searches for an NVFP4-to-BF16 decoder shorter than the incumbent 28 ALU + 4 IMAD per four words. Results: 2,000 nonlinear IMAD/PRMT maps over all 65,536 inputs found no bijection (best 53,933 unique outputs); cross-word funnel-shift exact cover had no solution at 48/65/117/201 nodes; XOR-coded GF(2) and graphic-matroid rank searches stopped at 124-125 of 128 after 48-50M updates; affine IMAD c*q+d survived only c = 0x7ff0/0x8010 on the low nine bits and then failed. A BREV-XOR class finally produced a 31-op exact rank-128 decoder after 202,461,968 updates with passing inverse proofs, and it lost 1.165% at M256 because it moved work back onto the ALU pipe. Two proofs then closed the seven-op family without GPU time: over all nine disjoint raw/rotate/rotate field partitions and all 65,535 nonzero 16-bit multipliers no unmasked-multiply decoder passes the low-half bijection (the canonical rotate3/6 partition had 103 zero-background survivors, all failing 64 backgrounds), and 455 distinct four-view rotation layouts of the 0x81c081c0 masks inspect at most 30 of the 32 input bits, so no decoder built from at most three shift/rotate views and four masked LOP3 outputs can decode a full word. Search time is well spent on closing classes; a search hit still has to win on the pipe mix.

## Tradeoffs and pitfalls

- A minimality proof is only as wide as its family. The 11-op bound fell to an integer multiply; the 9-op X1 bound
  explicitly leaves IMAD bit-scatter and PRMT variants unsearched. State the family next to the number.
- Fewer instructions is not less time. Moving shifts onto IMAD / IMAD.HI (FMA pipe) cut ALU ops 9.1 -> 7.5 per tile
  yet every shape got 3-15% slower (bs256 388.6 vs 331.6 us), because the FMA pipe was at least as busy. Forcing shifts
  onto ALU was neutral.
- Perturbation knobs used to measure decode sensitivity (EXTRA_ALU / EXTRA_DEP) were defeated by ptxas cancelling
  repeated XORs; check the SASS of any synthetic-load knob.
- Once the decode is at its floor, the gap to leaders sits in the instructions around it (13.8 of 25.8 per tile:
  addressing, mbarrier waits, scale conversion, loop control) and in fixed costs.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<../quant-weights/byte-permute-register-lut-decode.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<../quant-weights/smem-lut-fp4-decode.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<./perturbation-slope-binding-resource.md>)

<!-- END GENERATED REFERENCES -->
