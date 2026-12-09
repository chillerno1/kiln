---
id: deepgemm-w4a8-decode-tricks
name: DeepGEMM W4A8 decode tricks (mul.hi, mad.lo LUT, sign-bit reorder, LDS immediates)
category: quant-weights
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: "Open DeepGEMM PRs decode FP4 weights straight into wgmma register-A fragments and
  rebalance pipes because the decode saturates the ALU: mul.hi replaces a shift-and-mask byte
  extract, the scaled LUT is built with mad.lo, sign bits are reordered offline to drop two PRMTs,
  and every LDS of a stage uses an immediate offset off one base register."
hardware:
  - H200 (sm_90a)
  - H20 (DeepGEMM PR numbers)
hardware_features:
  - IMAD / mul.hi on the FMA-heavy pipe
  - PRMT
  - LDS immediate offsets
  - wgmma RS (register A)
model_features:
  - NVFP4 / FP4 routed experts
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - fp4-bf16-converter-census
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-scale-reencode-exponent-fold
  - per-weight-instruction-budget
  - marlin-w4a8-int8-activation
  - k-permuted-nvfp4-scale-layout-wgmma
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: "Sign-reorder and LDS-immediate ideas judged portable to the BF16 decoder; the pipe-shift
      idea lost when tried: moving DQ7's two rotates onto IMAD made the consumer 14-16% slower on
      H200"
lineage:
  origin: "DeepGEMM PR #473, built on PR #411 (both open at the time, deepseek-ai/DeepGEMM)."
  credit:
    - deepseek-ai DeepGEMM contributors
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/deepseek-ai/DeepGEMM/pull/411
    - https://github.com/deepseek-ai/DeepGEMM/pull/473
---

## What it does

DeepGEMM PRs [#411](<https://github.com/deepseek-ai/DeepGEMM/pull/411>) and [#473](<https://github.com/deepseek-ai/DeepGEMM/pull/473>) add a Hopper W4A8 MoE path where FP4 weights are decoded in registers straight into the
A operand of wgmma (no expanded weight tile in shared memory). Their comments name the bottleneck: the register-A
decode saturates the integer ALU pipe. The PRs answer with four tricks that shift or remove ALU work. The output is
E4M3 (FP8 activations), so the Muse kernel team could not use the decoder itself, which had to produce exact BF16,
but studied the tricks as candidates for its own decode.

## How it works

From the PR survey (PRS.md, item 1):

- **Layout.** Each 256-row x K128 weight stage is one contiguous 16 KiB tile, decoded directly into wgmma register-A
  fragments.
- **mul.hi instead of shift + mask.** A byte extract that would be `SHF` + `LOP3` on the ALU becomes
  `mul.hi.u32 x, 0x100` (an IMAD on the FMA-heavy pipe).
- **Scaled LUT with mad.lo.** The per-block lookup table with the scale folded in is built with two
  `mad.lo.u32`, again on the FMA pipe.
- **Offline sign-bit reorder.** The 8 sign bits per 32-bit word are stored in the order `[s0,s4,s1,s5,s2,s6,s3,s7]`,
  which removes two sign-gather PRMTs per word.
- **LDS addressed by immediates.** Every shared-memory load of a stage uses an immediate offset from one address
  register, so no IADD / IMAD per load.

The result is 7 ALU ops per 8 weights with the scale folded in. The PR reports, on H20 with EP8, H 4096, I 2048 and
32 local experts, M = 1 at 46.4 us against 66.8 us.

## Why it fits the hardware and the model

The Muse team's budget arithmetic: on compute capability 9.0 the ALU pipe gives 64 integer / logic / shift results
per clock per SM. Decoding 9 ALU ops per 8 weights at 4 TB/s (about 8e12 weights/s) fills 55-60% of that pipe on
H200 before address and loop arithmetic. So for a decode-in-registers MoE kernel at HBM rate, ALU ops per weight is
the scarce resource, and any op moved to another pipe or removed raises the ceiling, as long as the other pipe has
room.

## Results

The Muse team did not port the PR. Its own BF16 decoder (DQ7, see [nvfp4-e2m1-bf16-shift-mask-decode](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)) was later
measured on H200 against variants built from this idea (fp4-decode-1101.md, 2026-11-01):

| Variant | Decode SASS per 8 weights | WGS replica B/clk (n8) | vs DQ7 |
|---|---|---:|---:|
| DQ7 (ours) | 7.25 ALU + 2.25 IMAD + 4 HMUL2 | 22.7 | - |
| dq7h: both rotates as IMAD.WIDE (`mul.lo` + `mul.hi`) | 5.25 ALU + 2 IMAD.WIDE + 2.25 IMAD + 4 HMUL2 | 19.1 | -16% |
| dq7m: one rotate as IMAD.WIDE | 6.25 ALU + 1 IMAD.WIDE + 2.25 IMAD + 4 HMUL2 | 19.4 | -14% |

The mul.hi trick lost for the BF16 decoder because on sm_90 HMUL2.BF16_V2, HFMA2.BF16_V2 and IMAD each take two
cycles on the same FMA-heavy pipe, and IMAD.WIDE takes four. DQ7 already put 6.25 of its 13.5 instructions per 8
weights on that pipe (the BF16 scale multiplies). dq7h removed 32 SHF per stage from the ALU but added 33 IMAD.WIDE
at 4 cycles each, so FMA-heavy became the bottleneck (ncu: ALU busy 67% -> 47%, FMA-heavy 58% -> 72%, replica time
542 -> 642 us). The W4A8 decoder in DeepGEMM has no BF16 scale multiplies on that pipe, which is why the trade works
there.

## Tradeoffs and pitfalls

- **Check which pipe the target op runs on, and how wide it is.** An early version of the Muse budget assumed IMAD
  ran on an idle double-rate FMA pipe. On sm_90, IMAD shares the 16-lane FMA-heavy pipe with HMUL2; the FMA-lite
  half is reachable only through FP32 FFMA / FMUL.
- **The output format decides portability.** The decoder emits E4M3 for FP8 wgmma (W4A8). Where activations must stay
  BF16 and the weights must decode exactly, only the layout tricks (sign reorder, LDS immediates) carry over.
- **Sign reorder is offline.** It needs the weight packer to change, which matters when the checkpoint format is
  fixed by a judge or a loader.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [feat: add SM90 FP8 x MXFP4 MegaMoE support](<https://github.com/deepseek-ai/DeepGEMM/pull/411>)
- [Add optimized fused FP8 x MXFP4 MegaMoE for SM90](<https://github.com/deepseek-ai/DeepGEMM/pull/473>)

## Related techniques

- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<./k-permuted-nvfp4-scale-layout-wgmma.md>)

<!-- END GENERATED REFERENCES -->
