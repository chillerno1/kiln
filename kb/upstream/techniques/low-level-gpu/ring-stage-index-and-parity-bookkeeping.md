---
id: ring-stage-index-and-parity-bookkeeping
name: Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - gemm-gemv
  - moe
summary: Make the ring stage index, mbarrier parity and alternating buffers compile-time (unroll by
  2) or loop-carried, keep invariants in uniform registers, and amortize mbarrier waits and arrives
  over bigger stages; replacing constant-divisor modulos with wrap counters alone buys nothing, and
  compile-time slot indices can backfire at tight register caps.
hardware:
  - H200 (sm_90a)
hardware_features:
  - mbarrier phase parity
  - uniform datapath (UR registers)
  - __shfl_sync broadcast
  - wgmma descriptors
  - LDS.128
  - ALU vs FMA pipe balance
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: compute
related:
  - mbarrier-ring-protocol
  - opaque-pins-and-warp-uniform-indices
  - decode-attention-instruction-diet
  - per-weight-instruction-budget
  - ncu-executed-instruction-census
  - launch-bounds-register-cap-occupancy
  - per-warpgroup-local-stage-sync
  - ptxas-wgmma-serialization-avoidance
  - software-grid-barrier-parity-counters
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: attention verify loop UNR8=2 -4.5% time (vjeux); ADDR on ~2%, INV2 on ~1-2% (verify16/32
      full); MoE v6 per-tile instructions 25.8 -> 19.6, bs1 51.6 -> 47.9 us, bs256 353 -> 319 us;
      carried wrap counters alone rejected (loop 545 -> 542 / 631 -> 634 SASS slots)
lineage:
  origin: "Unroll-by-2 parity constants and loop-carried stage/descriptor state: vjeux's public
    okc-2026 attention kernel (v298, flag comments record his measurements). Whole-stage
    amortization in the MoE v6 kernel and the wrap-counter negative result: our own Muse dev agents.
    Compile-time ring slot indices: aaln (aaln/codex-kernels, Guild thread t/18, +1.57%), with
    nikebp's rebuttal for 96-register bases in Guild thread t/42."
  credit:
    - vjeux (Christopher Chedeau)
    - Muse team Dev 4 (Claude)
    - Muse Codex bespoke-attention worker
    - aaln
    - nikebp
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

A TMA or cp.async pipeline keeps a ring of S shared-memory stages, each guarded by a full and an empty mbarrier.
Every tile of the main loop needs the current stage index (`i % S`), the mbarrier phase parity (`(i / S) & 1`), the
stage's shared-memory address, the wgmma descriptors that point into it, and in attention the alternating V^T buffer
(`i & 1`). In an issue-bound consumer loop this bookkeeping is a real fraction of the work: the Muse attention team
counted ~760 of 1,654 consumer warp instructions per tile as addressing, loop control and descriptors, and the MoE
W4A16 kernel spent 13.8 of 25.8 instructions per 16x16 weight tile on addressing, waits, scale conversion and loop
control.

This technique is a set of ways to shrink that overhead, with measurements of which ones pay:

1. Unroll the loop by the period of the alternating state (2 for parity and a double-buffered V^T), so each unrolled
   copy has its buffer and parity as constants.
2. Carry stage pointer, phase, descriptors and buffer address as loop-carried registers updated by adds, and
   broadcast per-tile invariants from lane 0 so ptxas keeps them in uniform registers.
3. Make each stage bigger so one mbarrier wait and one arrive are paid over more tiles.

## How it works

**Unroll by 2 (vjeux, `OKC_UNR8=2`).** The q_len 8 verify loop in the attention kernel has 4 ring stages and a
2-deep V^T buffer. Unrolling twice makes the V^T buffer choice and the stage parity bit constant within each copy;
only the stage pointer still advances. Per-request kernels have their own switch (`OKC_UNRN`). The source comment
notes that pragma arguments are not macro-expanded, so the unroll factor is passed through a `constexpr int`.

**Loop-carried state in uniform registers (vjeux, `OKC_ADDR`, `OKC_INV2`, `OKC_DSHFL`, `OKC_UARGS`, `OKC_UWARP`).**
`ADDR` replaces `(tb + i) % STAGES` derivations with incremented registers for stage pointer, mbarrier phase, wgmma
descriptors and V^T address. `INV2` turns head index, warp sub-partition and the all-rows flag into lane-0
broadcasts and computes the second V load offset as `vld_off0 ^ 32`. `DSHFL` broadcasts the wgmma descriptor base
with shuffles. `UARGS`/`UWARP` keep kernel arguments and warp ids uniform. The order mattered: `ADDR` was slower
while the carried values lived in vector registers and became a ~1% win only after `UARGS`/`UWARP` put them in
uniform registers. `ADDRN` extends it to the per-request kernels, where the source comment says the hoisting does
not pay because each CTA has few tiles.

**Amortize per-stage overhead (Dev 4, MoE W4A16 v6).** Each consumer warp processes one whole KC=512 stage (32
tiles of 16x16) instead of a slice of it, so the mbarrier wait, the empty arrive and the loop control are paid once
per 32 tiles. All shared-memory addresses are precomputed per lane as offsets; stage and phase are incremental
counters; B fragments load as 2 `LDS.128` per 4 tiles; and the scale conversion is forced to `IMAD` (FMA pipe)
instead of `LEA` (ALU pipe), because the integer ALU pipe was the one saturating.

**What does not work: wrap counters for constant modulos.** Dev 4 replaced `i % 3` and `i % 6` with counters that
increment and reset by select. ptxas already lowers a constant-divisor modulo to `IMAD.HI` plus a shift (the
bespoke audit shows the `UIMAD.WIDE.U32` by `-0x55555555` sequence), and the select costs as much.

## Why it fits the hardware and the model

On Hopper the consumer warpgroup issues wgmma, softmax or dequant math, and bookkeeping from one instruction
stream. At decode sizes (one to 32 query rows, 64-key tiles) the tensor-core work per tile is small, so the loop is
issue-bound and every integer instruction competes with the math. Uniform registers matter because the uniform
datapath issues alongside the vector pipes and does not use per-thread register space. The gains shrink when a CTA
handles only a few tiles (prologue dominates) or when the kernel is memory-bound.

## Results

| Change | Kernel, conditions | Measured |
|---|---|---|
| `OKC_UNR8=2` | vjeux attention, q_len 8 verify flat loop, H200 | -4.5% time (vjeux's own comment). Our `UNR8=4`: 0.993 / 0.968 speedup (slower). |
| per-request `OKC_UNRN` | b32 q8 sliding | -0.5 us |
| `OKC_ADDR` off | verify16 / verify32 full | 0.980 / 0.984 (so ADDR is worth ~2%) |
| `OKC_INV2` off | verify16 / verify32 full | 0.989 / 0.981 |
| `OKC_DSHFL` off | verify16 / verify32 full | 0.998 to 1.002 (neutral) |
| whole-stage amortization (v4 -> v6) | MoE W4A16, H200 pod, judge-like timing | SASS 25.8 -> 19.6 instructions per tile (ALU 12.1 -> 9.6); bs1 51.6 -> 47.9 us, bs8 110 -> 99.7, bs16 160 -> 145, bs128 279 -> 271, bs256 353 -> 319 us; judge 1.625x |
| carried wrap counters instead of `% 3` / `% 6` (Dev 4, 2026-10-23) | attention verify loop | SASS loop 545 -> 542 (v16), 631 -> 634 (v32), KH 543 -> 551: rejected |
| bespoke counter rewrite v4 (Codex) | attention full-verify case 9 | loop grew 507 -> 522 slots (modulo sequences left behind predicated fallback checks), registers 109 -> 104, mixed timing: not promoted |
| explicit slot arguments v5 (Codex) | same | hot loop has no modulo sequence, 502 vs 507 slots; small positive screen, not confirmed |

vjeux also noted that plain split-KV with many tiles per CTA gains from the unroll while one-tile cooperative grids
lose.

## Tradeoffs and pitfalls

- Compile-time ring slot indices can lose at a tight register cap. aaln reported on the Guild forum (t/18, Oct 24)
  that turning a fixed-depth consumer ring's stage indices into compile-time constants gave +1.57% on the MoE board
  at bs128 and bs256, with overlapping intervals. nikebp's autopsy (t/42, Oct 31) on a 96-register base found that
  ptxas folds the slot constants into the wgmma descriptor immediates and rematerializes about 3x16 extra ops per
  stage. Our MoE WGS kernel runs at 96 registers, so the team expected a loss and rejected it without shipping.
- A constant-divisor modulo is already cheap. Rewriting it into counters is only worth it if the SASS loop gets
  shorter; measure slots before timing.
- Loop-carried state helps only once it lives in uniform registers. Check the SASS for `UR` operands; in vector
  registers it costs registers and can be slower (ADDR before UARGS/UWARP).
- Unrolling beyond the state's period (UNR8=4) grew code and lost.
- Fallback paths for unusual shapes can keep the old modulo code alive inside the hot loop (bespoke v4). Specialize
  the slot logic per kernel instead.
- Bigger stages trade pipeline depth for fewer waits; size them against the shared-memory budget and the ring depth
  you need to hide load latency.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Per-warpgroup stage sync with named barriers (WG_LOCAL)](<./per-warpgroup-local-stage-sync.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<./software-grid-barrier-parity-counters.md>)

<!-- END GENERATED REFERENCES -->
