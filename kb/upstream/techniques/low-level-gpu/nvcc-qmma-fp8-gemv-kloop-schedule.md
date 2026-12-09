---
id: nvcc-qmma-fp8-gemv-kloop-schedule
name: How nvcc schedules an FP8 QMMA GEMV K-loop on sm_120 (reference for hand SASS)
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: "cubit's annotated disassembly of nvcc's K-loop for a fused 4096x4096 FP8 QMMA GEMV on
  sm_120 shows the patterns a hand-written kernel has to match: one pointer advance with negative
  offsets for all weight loads, a 40-LDG burst split over four scoreboards, loop control hidden
  behind the load latency, FMUL/F2FP interleaving with non-sequential register allocation to space
  def-use pairs, and cascaded QMMA accumulation; third-party reference, not measured by us."
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - QMMA (mma.sync kind::f8f6f4)
  - F2FP pack
  - LDG.E.GPU.STRONG (L1 bypass)
  - scoreboards W2-W5
  - LDC constant-bank reload
model_features: []
models: []
bottleneck: memory bandwidth
related:
  - hand-written-sass-kernels
  - sm120-sass-control-code-hazard-model
  - sass-scheduler-mined-from-vendor-schedules
  - stop-ptxas-load-reordering
  - loop-invariant-address-hoisting
  - littles-law-bytes-in-flight-weight-streaming
  - load-cache-path-qualifiers
projects:
  - project: sass
    status: planned
    date: 2026-10-13
    result: "Third-party figures (cubit): 107 K-loop instructions, average stall 2.9, ~312 cycles per
      iteration x 32 iterations ~ 5 us of compute inside a 14.4 us kernel, so ~9.4 us is memory
      latency; tile compute 23 cycles x 4 tiles. Not reproduced in the project's projects."
lineage:
  origin: Annotated nvcc disassembly published by kacper-daftcode in the cubit SM120 assembler
    repository; the schedule itself is NVIDIA nvcc/ptxas output
  credit:
    - kacper-daftcode (cubit)
    - NVIDIA (nvcc/ptxas)
  confidence: high
  source_urls:
    - https://github.com/kacper-daftcode/cubit
---

## What it does

Before hand-writing an sm_120 FP8 GEMV in SASS, it helps to know what the compiler already does, because the
hand-SASS headroom on such kernels has proved small. cubit (kacper-daftcode) published the exact K-loop nvcc emits
for its `qmma_gemv_fused` kernel (4096x4096 FP8 weights) with every instruction's stall and scoreboard annotated.
This page records the reusable patterns in it. It is a third-party reference; the project's projects have not timed this
kernel.

## How it works

Each iteration has two phases.

**Phase 1, load burst.** One `IADD.64` advances the weight pointer once per iteration, and all weight loads use
negative offsets from the advanced pointer (`[R26.64+-0x608]`, `-0x408`, `-0x208`, `-0x8`, `+0`), so no address
arithmetic sits between loads. 8 weight `LDG.E.GPU.STRONG` (L1 bypass) and 32 activation `LDG.E` (cached) issue
back to back, tile t's 10 loads all signalling scoreboard W(2+t). The activation base pointer is reloaded from the
constant bank each iteration (`LDC.64` then `IMAD.WIDE.U32`) instead of being kept live, which frees a register
pair for activation data. The loop counter update (three `IADD3` and an `ISETP`) runs while the loads are in flight,
so loop control costs nothing visible.

**Phase 2, compute.** For each of four tiles: 8 `FMUL` apply the scale, 4 `F2FP` pack pairs to FP8, then one QMMA.
The first four FMULs of tile 0 each wait on one scoreboard (W2, W3, W4, W5), so all 40 loads are drained in four
cycles. FMULs and F2FPs interleave at stall 1 with small pads (stall 3) where a pack would otherwise read a value too
early; tile 0's compute is 23 cycles. Activation registers are allocated out of order (R64, R66, R62, R58 rather than
R40..R43) so that consecutive FMULs write registers whose F2FP consumer comes 4 or more instructions later. The four
QMMAs cascade: `QMMA R20, R20, R30, R4` writes its result over its own weight registers, and the next QMMA uses
that as its accumulator, ending back in R4.

## Why it fits the hardware and the model

The GEMV is weight-bandwidth-bound: compute is about 312 cycles per iteration (~5 us over 32 iterations) inside a
14.4 us kernel, so the rest is memory latency. The schedule therefore spends its effort on getting all 40 loads in
flight early and keeping everything else off the critical path. With 4 scoreboards for 40 loads, about 10 requests
share each barrier. The pattern applies to any sm_120 FP8 decode GEMV that dequantizes or scales activations on
the way into QMMA.

## Results

Third-party numbers from cubit's reference: 107 K-loop instructions, average stall 2.9 cycles, ~312 cycles per
iteration, 32 iterations, 14.4 us total of which ~9.4 us is memory latency rather than compute. No timing of a
hand-SASS alternative is given. the project's own sm_120 hand-SASS work (sass-gemm, SASS Lab) found at most 0.9% to 2.9%
over the best PTX kernels, consistent with the compiler already scheduling loops like this one well.

## Tradeoffs and pitfalls

- The cascaded QMMA (`Rd = Ra`) destroys the weight registers; a hand version that reuses weights across tokens
  cannot copy it.
- cubit's own SM120 tuning notes say ALU reads of QMMA accumulators need specific drains after the last QMMA
  (recorded on [sm120-sass-control-code-hazard-model](<./sm120-sass-control-code-hazard-model.md>)); nvcc sidesteps that here because the QMMA result only feeds the
  next QMMA and, after the loop, the store.
- Non-sequential register allocation is a scheduling device, not an accident; a hand allocator that assigns
  sequentially will need extra stalls between FMUL and F2FP.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)

## Related techniques

- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [SASS control-bit scheduler with per-pairing requirements mined from ptxas output](<./sass-scheduler-mined-from-vendor-schedules.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [SASS audit: hoist address math out of the hot loop's back-edge](<./loop-invariant-address-hoisting.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<./load-cache-path-qualifiers.md>)

<!-- END GENERATED REFERENCES -->
