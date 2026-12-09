---
id: decode-attention-instruction-diet
name: "Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows"
category: attention-kernels
secondary_categories:
  - numerics
summary: In q_len 1 decode attention, replace exp2f (MUFU plus a range fix) with one ex2.approx and
  skip the softmax on the MMA rows that only exist as padding; on the Muse H200 decode kernel it
  removed 20.1% of executed warp instructions but only 1.1% of time, which proved that decode was
  not issue-bound.
hardware:
  - H200 (sm_90a)
hardware_features:
  - MUFU.EX2
  - mma.sync m16n8k16 FP16 tiles
  - ex2.approx.f32
model_features:
  - GQA with 8 query heads per KV head
  - q_len 1 decode padded to 16-row MMA tiles
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode board)
bottleneck: memory bandwidth
related:
  - mufu-ex2-bound-hd64-attention
  - packed-f16x2-softmax-exponentials
  - fold-softmax-scale-log2e-into-scores
  - gqa-packed-decode-attention
  - fp8-wgmma-attention-sm90
  - hand-sass-headroom-gate
projects:
  - project: muse-kernel
    status: opt-in
    date: 2026-10-23
    result: "d32 full (decode, batch 32, full-attention layer), ncu on H200 NVL: 76.51M -> 61.12M warp
      instructions (-20.1%, with FA_OPAQUE), kernel 187.5 -> 185.3 us (-1.1%), graph replay 188.9 ->
      186.5 us; judge-like decode neutral"
lineage:
  origin: "Original to the project's projects: the SASS GEMM session's Muse Spark assignment from the
    Supervisor on 2026-10-23, written up in [local path] and cherry-picked by Muse Dev 1."
  credit:
    - the project's SASS GEMM agent session
    - Muse kernel team Dev 1 (decode owner)
    - Muse kernel team Dev 3 (verify owner)
  confidence: high
  source_urls: []
---

## What it does

The Muse decode attention kernel handles one new token (q_len 1) per request. With GQA, the 8 query heads that
share a KV head become the rows of the score tile. The kernel computes QK^T with FP16 `mma.sync m16n8k16`, whose
A operand has 16 rows, so rows 8-15 are padding that is never written out. The kernel still ran the full online
softmax (row max, exponentials, row sums) on those padding rows. Separately, every exponential was written as
`exp2f`, which compiles to more than one instruction.

The diet removes both: one MUFU instruction per exponential, and no softmax math for rows that will never be
stored. It is a pure instruction-count cut with no change to the result for real rows.

## How it works

1. **ex2 instead of exp2f.** `exp2f(x)` lowers to `MUFU.EX2` plus an `FSETP` and two predicated `FMUL`s that
   handle inputs outside MUFU's accurate range (the scale-by-2^k fix for denormal results). Online-softmax
   arguments are `s - m`, which are always <= 0 and in a safe range, so the kernel calls `ex2.approx.f32` through
   inline PTX (`ex2()`), which is one `MUFU.EX2`.
2. **No softmax on padding rows.** For L == 1 (template parameter for q_len 1), the row max, exponentials and row
   sums are guarded so only rows 0-7 compute. The P fragments for rows 8-15 are set to zero so the PV MMA still
   sees a well-formed A operand and adds nothing for them.

Both are compile-time switches. With `-DFA_NO_DIET -DFA_NO_OPAQUE` the SASS is byte-identical to the base
(dev3/ns), which the SASS session checked with nvcc 13.4.

The same note carried two sister changes. FA_OPAQUE passes loop invariants (loader offsets, cache base pointers,
smem base, Q/V^T wgmma descriptors) through an `asm volatile` mov so ptxas keeps them in registers instead of
recomputing them from SR_TID every stage under the 128-register cap. A third idea, removing duplicate f16x2
packs in the verify softmax, could not be done from source: forcing one copy left PRMT at 40, converting to E4M3
right after the exp raised it to 48, and ptxas kept both `MUFU.EX2.F16` halves live and re-packed at each use.

## Why it fits the hardware and the model

The trick needs two things: an MMA shape whose M is larger than the real row count (16 rows for 8 heads at
q_len 1), and an exponential whose input range is already known. Both hold for any GQA decode kernel built on
`mma.sync`. The payoff depends on whether the kernel is issue-bound. Muse decode full layers gather FP8 KV rows
from a page-size-1 cache at 80K context, so the kernel waits on DRAM latency, and fewer instructions barely help.
On an issue-bound loop (the Muse verify kernel, q_len 8) the same kind of cut moved time at about 0.8x the
instruction slope.

## Results

Static loop instruction counts (nvcc 13.4, judge flags):

| kernel | v7 base | FA_OPAQUE | FA_OPAQUE + FA_DIET |
|---|---:|---:|---:|
| decode `fused_attn<1,1,4,3,true>` | 786 | (691 with diet only) | 675 |
| verify `fused_attn<8,0,1,3,true>` | 923 | 912 | 912 |

Executed counts and time (ncu, CUDA 12.9, team H200 NVL VM, one launch, `--cache-control all`):

| shape | arm | warp instructions | kernel time | graph replay (mean of 200) |
|---|---|---:|---:|---:|
| d32 full | v7 | 76.51M | 187.5 us | 188.9 us |
| d32 full | opaque | 73.63M (-3.8%) | 190.7 us | 188.4 us |
| d32 full | opaque + diet | 61.12M (-20.1%) | 185.3 us (-1.1%) | 186.5 us (-1.3%) |
| v32 full | v7 | 139.24M | 326.1 us | 328.6 us |
| v32 full | opaque | 134.67M (-3.3%) | 324.9 us (-0.4%) | 323.3 us (-1.6%) |

The -20.1% is opaque and diet together; the diet alone is most of it (786 -> 691 static). The Muse ledger
records the result as "executed -20% instructions, time -1.1% on d32 full; judge-like decode neutral". Dev 1
shipped the decode diet default-off.

## Tradeoffs and pitfalls

- The main lesson is diagnostic: cutting a fifth of a kernel's instructions and getting 1% says the kernel is
  bound elsewhere (here gather/DRAM latency). Run this kind of cut as a cheap bound experiment before a larger
  issue-side redesign of a decode kernel.
- `ex2.approx` without a range fix is only safe when the argument is bounded (online softmax `s - m <= 0`).
  Do not swap it in for general `exp2f`.
- MMA rows are independent, so the padding rows' P values only reach padding rows of O. The diet still writes
  zeros into those P fragments so that nothing downstream (row sums, the split merge) can read stale registers;
  keep that if you copy the trick, and check every consumer of the padding rows before dropping it.
- Some duplicated work is ptxas's choice and cannot be removed from CUDA source (the f16x2 re-packs); only SASS
  patching that deletes instructions could, and an in-place patch cannot delete.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<./mufu-ex2-bound-hd64-attention.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<../numerics/packed-f16x2-softmax-exponentials.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<../numerics/fold-softmax-scale-log2e-into-scores.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)

<!-- END GENERATED REFERENCES -->
