---
id: perturbation-slope-binding-resource
name: Perturbation slopes to find the binding resource (issue vs latency vs bytes)
category: methodology
secondary_categories:
  - low-level-gpu
summary: Add (or remove) a known number of independent instructions, MUFU ops, predicated-off
  instructions or HBM bytes inside a kernel and measure the slope of time against the added work, or
  solve latency and issue terms from runs with one and two dependency chains, to prove which
  resource binds before predicting a change's gain from instruction counts.
hardware:
  - H200 (sm_90a)
hardware_features:
  - warp scheduler issue slots
  - MUFU/SFU throughput
  - predicated-off instructions still consume issue slots
  - LDGSTS
  - fence.proxy.async MEMBAR
  - TMA latency
  - L2 prefetch
model_features: []
models:
  - Muse Spark challenge model (attention verify/decode, MoE W4A16, decode_layer boards)
bottleneck: other
related:
  - ncu-executed-instruction-census
  - timing-only-skeleton-bound-experiments
  - idle-dram-gap-map-knockout
  - decode-attention-instruction-diet
  - mufu-exp-offload-polynomial-lut
  - predict-confirm-kill-lever-budget
  - retro-prediction-ledger-assumption-citations
  - sass-listing-and-cubin-patching
  - per-weight-instruction-budget
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "Verify attention: +11.5% instructions -> +8-9% time (slope ~0.8, issue-bound); MoE: +25%
      HBM bytes -> +2-6%, -15% instructions -> ~-1% (per-SM latency chain binds); attention loop
      solved as I = 1,620 issue + L = 420 latency cycles"
  - project: muse-serving
    status: default
    date: 2026-10-26
    result: Rule adopted team-wide; decode norm/finalize fusions went 0 for 4 because each added more
      than the ~1.4 us dependency it removed
  - project: sass
    status: default
    date: 2026-10-23
    result: "14 extra predicated-off LDS per stage: v32 full 303.7 -> 311.6 us (+2.5%) for +3.8% issued
      instructions; deleting ptxas's fill estimated ~0.8% overall and rejected (not buildable as JIT
      source, hazard risk)"
lineage:
  origin: Original to the project's Muse team (attention Dev 1, Dev 3, Dev 4, Dev 6; MoE Dev 4) on
    2026-10-23, written up as Supervisor LESSONS 7b. The @!PT LDS fill pattern itself is discussed
    (with guesses only) in an NVIDIA developer forum thread.
  credit:
    - the project's Muse team (Dev 1, Dev 3, Dev 4, Dev 6, Dev A)
    - the project team Supervisor session
    - sass-gemm agent
  confidence: high
  source_urls:
    - https://forums.developer.nvidia.com/t/what-is-pt-lds-rz-rz-for/261301
---

## What it does

Instruction counts, ncu stall reasons and ablations all suggest what limits a kernel, and all three misled the project's Muse
team on H200. An ablation removes work and its instructions together, and a list of large ablation savings can be
read as a serialized chain when the kernel is really issue-bound. Counts look like issue-bound on a kernel whose
dependency latency binds.

The fix is to perturb instead of remove: add N instructions (or bytes) that do not change the result and are off the
critical dependency chain, measure time at several N, and read the slope. A slope near 1 (time grows in proportion to
issued instructions) means issue-bound; near 0 means something else binds and removing instructions will not pay.
The same trick prices a specific kind of instruction (MUFU vs FFMA), prices instructions you cannot easily delete
(predicated-off fill emitted by ptxas), and prices bytes (extra HBM reads). A related variant solves a kernel's
latency and issue terms from two configurations with different numbers of independent chains.

## How it works

**Independent dummy instructions (FA_DUMMY).** A compile-time flag inserts independent FFMAs into the attention verify
loop whose results feed a sink the compiler cannot drop. Check the SASS to confirm the count actually landed.
Measure at two or more N and compute (relative time change) / (relative issued-instruction change).

**Location-specific calibration.** Dev 4's slope calibration inserted known numbers at specific places: +32 FFMA
(+32 FMNMX) per warp-stage in the softmax; +30 IMAD in the consumer's address math; +30 IMAD in the loader. Each
location has its own slope, which says where removing instructions pays.

**Pricing a functional unit (FA_XMUFU vs FA_XFMA).** Add k independent `MUFU.EX2` per warp-stage (with k FMNMX sinks)
and, as a control, k FFMA with the same structure (SASS: +34/+35 in the loop at k = 16). Write the prediction first:
if the SFU binds, each extra MUFU costs ~8 cycles x warps per scheduler.

**Pricing undeletable instructions (FA_PERTURB14).** ptxas emits three `@!PT LDS RZ, [RZ]` before every LDGSTS group
and four before every `MEMBAR.ALL.CTA` from `fence.proxy.async`: 14.65 issue slots per verify warp-iteration (4% of
366). They never execute, but predicated-off instructions still take issue slots. Deleting them means patching the
cubin. Instead, add 14 more predicated-off LDS per stage and measure: the slowdown bounds what deleting them would buy.

**Bytes (EXTRA_BYTES) and removal slopes (NODECODE, NOCOMPUTE).** In the MoE W4A16 kernel, EXTRA_BYTES L2-prefetches
unused experts' weights to add +25/50/100% HBM traffic; NODECODE replaces the weight decode with a passthrough;
NOCOMPUTE skips all math. Synthetic extra ALU knobs (EXTRA_ALU/EXTRA_DEP) did not work: ptxas cancelled repeated XORs
and merged sink chains, so removal slopes were used for issue there.

**Two-chain solve (Dev 6's model fix).** Model a stage as max(latency, issue) instead of a pure dependency chain.
With one chain per SM a stage took 2,040 cycles = L + I; with two chains (two warpgroups per KV head on alternate
stages) 3,240 cycles = 2I. So I = 1,620 issue cycles and L = 420 latency cycles: more chains buy only the 420-cycle
part, and the remaining levers are fewer instructions per key or better IPC.

**Stub before fusing.** LESSONS 51 extends this to fusion: before fusing new work into a hot kernel, put a stub of the
work into it and measure, including on a shape that never takes the new branch.

## Why it fits the hardware and the model

The Muse challenge kernels on H200 were tuned to the point where no single resource was obviously saturated, and
different shapes of the same kernel were bound by different things (issue at v32 full, latency or sync at
few-stage shapes). Hopper hides latency with warps and async copies, so issue-bound and latency-bound regimes sit
close together and change with occupancy. Counting cannot tell them apart; a slope can, in one or two runs, without
building the optimization.

## Results

**Attention verify (issue-bound).**

| Perturbation | Measured | Reading |
|---|---|---|
| FA_DUMMY +11.5% / +23% instructions (v16/v32 full) | +8-9% / +18-19% time | slope ~0.8: issue-bound |
| +32 FFMA (+32 FMNMX) per warp-stage, v16 full | +8.7% (+4.5 us per +32 instructions) | ~0.37 of fully issue-bound |
| +30 IMAD in consumer address math | 0.75-0.9x of the FFMA cost | |
| +30 IMAD in the loader | 0.65-1x (v1/v32), 0.25x (v16) | |
| XMUFU vs XFMA k = 16/32, v16 full (base 126.5 us) | MUFU +8.5% / +30.7%, FFMA +3.5% / +8.7% | first 16 MUFU per warp-stage ~2.4x an FFMA pair (SFU not saturated); next 16 ~4.3x, ~8 SFU cycles per MUFU (saturated) |
| same, v32 full (base 252.2 us) | MUFU +8.7% / +25%, FFMA +4.1% / +8.8% | |
| FA_PERTURB14, v32 full (VM graph replay) | 303.7 -> 311.6 us (+2.5%) for +3.8% issued | ~0.65x of the 1:1 slope |

Consequences: the SASS "diet" (loop invariants made opaque, uniform warp indices) cut executed instructions per
warp-stage 414 -> 364 and verify full 288 -> 268 us (v32) and 149 -> 139 us (v16), +2.0% on the board, as the slope
predicted. A MUFU-to-FMA polynomial split for exp was priced at <= 0-0.5% and not built; the softmax has headroom of
~8-10 MUFU per warp-stage before the SFU binds. Instructions on dependency chains pay most; instructions in the shadow
of the MUFU chain pay ~0. Deleting the @!PT LDS fill was estimated at ~2.4% on verify full, ~0.8% overall, and
rejected: deletion changes the instruction count, so it needs a relinked cubin with `.nv.info` offset fixes and a
driver-API launch path in the submission, and it risks an unexplained hazard. The same perturbation method was later
reused across the Muse team (dev-b, and a MODE perturbation in the decode layer's gemv12 kernels). For decode attention, an instruction diet cut executed instructions 20% for only -1.1% time on d32 full,
showing decode is not issue-bound.

**Two-chain solve.** Dev 3's attempt C (two warpgroups per KV head, 512 threads, v1 full) was predicted by a pure-chain
model to take the loop 11.4 -> ~6 us; it measured 11.27 -> 9.15 us (x1.23). Solving L + I = 2,040 and 2I = 3,240 gave
the corrected model, which also explained a null result from 2 CTAs per SM via 256 splits (19.55 -> 19.60 us).

**MoE W4A16 (latency chain binds), pod sweep, 2 seeds x 20 reps:**

| Change | bs1 | bs32 | bs256 |
|---|---|---|---|
| baseline v15 | 46.2 us | 199.2 us | 313.4 us |
| +25% HBM bytes | 49.1 (+6%) | 202.5 (+2%) | 318.6 (+2%) |
| +50% bytes | 52.3 (+13%) | 216.1 (+8%) | 324.4 (+4%) |
| +100% bytes | 57.6 (+25%) | 250.6 (+26%) | 364.0 (+16%) |

Removal slopes: -3 instructions per tile (-15% issue) gave ~-1% time; passthrough decode -7% at bs8 and -12% at bs32;
no math -11.5% at bs8 and -26% at bs32. Neither issue nor HBM binds by itself; time follows the per-SM latency chain
(TMA latency ~2.2 us, 4.6 us at kernel start; ~1 us of compute per 45 KB stage; item boundaries; fixed prep,
finalize and ramps). That pointed the MoE work at structural changes that remove serialization, and it killed a
5-bit block-scale compression idea: 3.7% fewer bytes would buy well under 1% by the bytes slope.

**MoE W4A16 later source (8bdf, Dev B, 2026-10-26): instruction-bound at every shape.** On the scored cache-policy
source 8bdf047b (dab2 plus evict-first), Dev B added 4 instructions per weight tile to the consumer warps, paired
against the unmodified source on the fast path (18/18 checks each, prebuilt modules, a null arm first as a clean A/A
within 0.3%):

| Added per tile | Cost at bs256 | Cost at bs1 |
|---|---|---|
| 4 SHF (ALU pipe) | 12-14% | ~11% |
| 4 IMAD | ~9-10% | ~11% |
| 4 FFMA | ~8-9% | ~6.5% |

Dependent and independent chains cost the same, so the per-warp dependency chain does not bind, and bs1 has the same
slope, so it is not stream-bound either. The prediction was off by about 15x (dep8 cost +88 us at bs256 against a
predicted at most +6). With the NVFP4 decode at about 12-13 of the 17-23 instructions per tile and already at its known
floor, every remaining change to that loop priced at 1-2% or less; Dev B killed on CPU an IMAD repack of the decode's
rotations (no exact multiplier places the last 8 bits; a partial version is worth at most 0.9%), RS-wgmma inside dab2
(about -4% at bs256, worse at bs1-32), E2M1 -> E4M3 bytes plus the hardware cvt (13 SASS instructions per 8 weights,
the same as today) and KC = 512 at bs256 (does not fit at 2 CTAs per SM). The result differs from the v15 sweep above
because the kernel changed between them; re-run the slope on each new incumbent.

**Fusion (LESSONS 51, decode, Dev A, 2026-10-26).** Four norm and finalize fusions (v57c, v66, v66b, v68) each
removed a ~1.4 us dependency point and each lost, because the hot kernels were tuned to the edge and even a cold
branch slowed every call; v68 lost 4% at v1, a shape that never takes the branch. A PDL launch edge paid where
fusing did not.

**A cheaper first test: change the SM clock and watch the duration.** A kernel limited by DRAM bandwidth does not
slow down when only the SM clock drops; one limited by issue or latency slows in proportion. Two Muse profiles used
this before any perturbation build. On the shared H200 NVL, `ncu --set full` locks the SM at 1.24 GHz while
`--clock-control none` let it settle near 1.60 GHz; on the batch-32 attention shapes the locked/boost duration ratio
was 1.22-1.28 for every kernel (ours 232/190 and 569/455 us, FA3 684/534 and 665/526 us), so all four were SM-bound
even the one reading 76% of DRAM peak (`work/attention_decode/research_ncu.md`, 2026-10-23). On the MoE kernel
(fp4-decode-1101), lowering the SM clock from 1.70 to 1.31 GHz (-23%) lengthened it by only 16-19%, so most of its
time did not scale with instruction issue and the research pass turned to the memory and latency side instead of the
decode's instruction count. The clock test tells you which side binds; the perturbation slope then tells you how much
a specific cut buys.

## Tradeoffs and pitfalls

- Ablations mislead. Removing the V transpose (-37 us), exp (-37 us) and PV (-19 us) summed to -96 us and was read as
  a serialized latency chain; transpose-ahead then lost (304.7 -> 328.2 us), proving the kernel issue-bound.
- Verify the perturbation in SASS. ptxas cancels repeated XORs, merges sink chains and can drop dead work; an
  unverified dummy may not exist.
- **Dependent vs independent arms need a chain the compiler cannot fold.** Dev B's MoE probe at bs256 (Oct 26, on the
  scored source 8bdf047b) inherited Dev 4's version, whose dependent arm never compiled and whose chain of adds could
  be folded into one. Dev B replaced the adds with identity shift (SHF) instructions; a local compile showed both
  kernels gaining exactly 4 or 8 instructions per tile with no spills. The outcomes were written down before any run:
  8 added independent instructions per tile were predicted to cost 1-6 us, a dependent arm costing at least 3 us more
  would mean the per-warp dependency chain binds, and an independent arm costing at least 8 us would mean issue binds.
- Slopes are per location and per shape. The loader IMAD slope ranged 0.25x-1x across v16/v1/v32, and decode vs
  verify had different binding resources. Calibrate where you plan to cut.
- A slope measures marginal cost at today's operating point. Large removals can cross into another regime.
- Bytes slopes need real HBM traffic (L2 prefetch of genuinely unused data), not re-reads that hit L2.
- Predicated-off instructions are not free: they consume issue slots, so "never executed" code in SASS still costs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [What is `@!PT LDS RZ, \[RZ\]` for?](<https://forums.developer.nvidia.com/t/what-is-pt-lds-rz-rz-for/261301>)

## Related techniques

- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<./idle-dram-gap-map-knockout.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<../numerics/mufu-exp-offload-polynomial-lut.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [SASS control-field listing and in-place cubin patching](<../low-level-gpu/sass-listing-and-cubin-patching.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)

<!-- END GENERATED REFERENCES -->
