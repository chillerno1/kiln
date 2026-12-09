---
id: sm120-sass-control-code-hazard-model
name: Volta+/sm_120 SASS control-code and hazard model
category: low-level-gpu
secondary_categories:
  - methodology
summary: Fixed-latency SASS ops are protected only by the stall count (one cycle short silently
  corrupts), variable-latency ops by six scoreboards; MMA stalls are issue pacing rather than
  hazards, stall 0 means wait-for-everything, guard predicates need 13 cycles where data reads need
  5, and the yield bit is mostly a hint, so control bits are not a free tuning knob.
hardware:
  - RTX 5090 (sm_120a)
  - RTX 5070 Ti (sm_120)
  - B300 (sm_103a)
  - Volta/Turing/Ampere (model origin)
hardware_features:
  - 4-bit stall counter
  - scoreboards SB0-SB5 and DEPBAR
  - yield bit 109
  - reuse bits / register-file cache
  - no RAW interlock for fixed-latency pipes
  - uniform datapath (UR registers)
  - guard predicate issue timing
  - HMMA.16816 / QMMA.16832 accumulator interlock
model_features: []
models: []
bottleneck: other
related:
  - sass-listing-and-cubin-patching
  - sass-schedule-mutation-search
  - sass-assembler-construction
  - binary-image-parity-harness
  - hand-sass-headroom-gate
  - deepgemm-ffma-yield-reuse-interleave
  - hand-written-sass-kernels
  - sm120-instructions-nvcc-does-not-emit
  - stop-ptxas-load-reordering
  - fixed-clock-ncu-replay-timing
  - sass-scheduler-mined-from-vendor-schedules
  - nvcc-qmma-fp8-gemv-kloop-schedule
projects:
  - project: sass
    status: rejected
    date: 2026-10-13
    result: Every stall trim on ptxas's qtile_q4_k_32 broke correctness (ISETP 2->1 wrong, IADD 10->8
      fault, HMMA 8->7 wrong); yield_all faulted; the only gain was a greedy yield search, +2.6-2.9%
  - project: sass
    status: rejected
    date: 2026-10-13
    result: "QMMA S11 -> 8/6/4/2/1 (78 instr) bit-exact, 2628-2630 vs 2630 us; HMMA S11 -> 4/2/1 (96
      instr) bit-exact, 9712-9720 us: no effect on MMA->MMA chains, RTX 5090 fixed base clock,
      M=8192"
  - project: sass
    status: planned
    date: 2026-10-13
    result: reference model and third-party measurements used to plan and check SASS edits
lineage:
  origin: "Control-word layout and dependence model from Jia et al. (Volta/Turing microbenchmarking)
    and Huerta et al. (MICRO'25, Ampere: no RAW check for fixed-latency ops); sm_120 measurements of
    stall 0, guard predicates, MMA intervals and yield from sunnypatell's basalt; QMMA writeback and
    sm_103a stall floors from kacper-daftcode's cubit; the MMA-stall and single-edit experiments are
    the project's SASS Lab / sass-gemm work"
  credit:
    - Zhe Jia et al. (Citadel)
    - Rodrigo Huerta et al.
    - sunnypatell (basalt)
    - kacper-daftcode (cubit)
    - Weile Luo et al.
    - Aaron Jarmusch et al.
    - the project team SASS Lab agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1804.06826
    - https://arxiv.org/abs/1903.07486
    - https://arxiv.org/abs/2208.11174
    - https://arxiv.org/abs/2402.13499
    - https://arxiv.org/abs/2503.20481
    - https://arxiv.org/abs/2507.10789
    - https://arxiv.org/abs/2512.02189
    - https://arxiv.org/pdf/2501.12084
    - https://github.com/cicuvc/nvidia-sass-document
    - https://github.com/kacper-daftcode/cubit
    - https://github.com/sunnypatell/basalt
---

## What it does

Every SASS instruction on Volta and later carries a control word that tells the warp scheduler how long to wait
before issuing the next instruction from this warp and which outstanding results to wait for. ptxas writes those
fields. Anyone who edits SASS directly (to trim stalls, reorder instructions, toggle yield bits, or write a kernel
by hand) has to know exactly which of these fields guard correctness and which only affect speed. This page is
that model, as it applies to consumer Blackwell (sm_120a, RTX 5090), assembled from the published microbenchmark
papers, two third-party sm_120 tools (basalt and cubit) and the project's own SASS Lab experiments.

The practical result of the project's work was negative: on ptxas's own output, shortening control fields never produced
a usable speedup and almost always broke the kernel. The value of the model is in knowing what is safe to touch
and how to validate an edit.

## How it works

**Control word layout (Volta/Turing, per Jia et al.).** 4-bit stall count, 1-bit yield, 3-bit write barrier
index, 3-bit read barrier index, 6-bit wait mask, 4 operand reuse bits. Most of this carries over to sm_120.

**Fixed-latency ops (ALU, FP, IMAD, ISETP...).** These are protected only by the stall count. The compiler sets
it to the producer's latency minus the number of instructions issued in between. The hardware does not check RAW
hazards for these pipes (Huerta et al. on Ampere; basalt confirms on sm_120), so a stall one cycle too short reads
a stale register and gives silently wrong numbers, or a bad address and a fault.

**Variable-latency ops (memory, MUFU, etc.).** These use six per-warp 6-bit counters, SB0-SB5. An instruction
names a write barrier (incremented at issue, decremented at writeback) and/or a read barrier (decremented once its
source registers have been read, which protects WAR). Consumers list the barriers they wait on in their 6-bit wait
mask. `DEPBAR.LE SBx, n` waits until counter x is at most n, which lets a pipeline wait for "all but the newest n"
loads. basalt documents a third mode used by `cp.async`: `LDGSTS` signals nothing, `LDGDEPBAR` signals SB0, and
`DEPBAR.LE SB0` waits.

**Register file.** Two register banks per sub-core, each with one 1024-bit read port. A software-managed
register-file cache (one entry per bank, three operand slots) is controlled by the reuse bits.

**sm_120 specifics measured by basalt (sunnypatell) on an RTX 5070 Ti (sm_120a, 70 SMs):**

| Finding | Measurement |
|---|---|
| Stall 0 is "wait for everything", not "issue next cycle" | 128-link dependent IMAD chain: stall 0 = 36.85 cycles/instr, correct; stall 1-2 = 4.88, wrong; 3 = 5.88, wrong; 4 = 6.88, correct; 8 = 10.88; 15 = 18.02 |
| Guard predicates need a longer lead than data reads | ISETP -> `@P1 IMAD`: stalls 1-12 wrong (the value climbs monotonically toward correct), 13+ correct. Same predicate read as data (`SEL ..., P1`) or a GPR read needs 5. ptxas consistently leaves 13 before a guard and 5 before a data read |
| MMA dependent-accumulate interval is throughput, not latency | One warp: HMMA.16816 f16/bf16 ~34.4-34.5 cycles, TF32 34.37, IMMA.16832.S8 26.86, QMMA E4M3/E5M2/E3M2/E2M1 34.36-34.50. ptxas schedules the chain with stall 11 and shorter still computes correctly |
| Yield bit is a hint for correctness | 680 yield-bit inversions across six vendor kernels (fp64, transcendental, tensor, loop, barrier, shared atomics) gave identical results. ptxas's rule fits as "yield when 1 <= stall <= 11" (93.7% of 37,008 instructions) |

A consequence of stall 0: `ptxas -O0` emits all-zero control words and still computes correctly, about nine
times slower. Unscheduled output therefore teaches nothing about what a dependency needs, and a checker that reads
stall 0 as zero cycles reports correct programs as broken.

**sm_103a (B300) floors from cubit's stallfix notes (kacper-daftcode).** ISETP -> guard at distance 0 needs S07,
distance 2 S05; at distance 1 (one instruction between) it is flaky at every stall up to 8 under occupancy, so the
schedule must change rather than the stall. IMAD.X carry-out -> IADD3.X carry-in needs S05 at distance 0. Global
floor S04 for in-window instructions. Stalls of 12 or more hang on B300, so cubit caps policy at 11.

**Further sm_120 rules from basalt's scheduler work (third-party, RTX 5070 Ti, not reproduced by us).** basalt
found these while rescheduling its whole corpus from scratch and checking every kernel on the GPU (details on
[sass-scheduler-mined-from-vendor-schedules](<./sass-scheduler-mined-from-vendor-schedules.md>)):

| Rule | basalt's evidence |
|---|---|
| Required latency by fault injection: IMAD, IADD3, FFMA, FADD, FMUL, LOP3, SHF all 4 cycles | chain timing, ptxas's gap and fault injection agree; MUFU (44 cycles) and POPC (18) are scoreboarded, not stall-covered |
| fp64 is carried by the scoreboard but still owes a stall of at least 2 | ptxas pads a DFMA chain to 64 cycles with four stall-15 NOPs and also signals a scoreboard; cutting the stalls kept it correct, removing the scoreboard or cutting DADD's own stall 2 -> 1 gave 15.84 instead of 20.72 |
| Unsuffixed fp64 ops and `IMAD.WIDE` use register pairs | `DFMA R4, R4, R6, R4` writes R4-R5 and reads R6-R7; an operand model that widened only on `.64` saw half of every fp64 dependency |
| A read barrier on the last of several loads stands in for the earlier ones | four `LDG.E` from R4 with the barrier on the fourth: at 1 cycle apart the overwrite of R4 raced the first loads (wrong answer); 2+ correct, ptxas leaves 4 |
| Write-after-read needs time too | `ULEA ... UR4` then `UMOV UR4, URZ`: stall 1-2 wrong, 0 or 3+ correct |
| Uniform-predicate guards need 11 cycles, vector-predicate guards 13 | mined from shipped NVIDIA libraries; `ISETP -> @BRA` at 13 from 229,567 observations |
| `DEPBAR.LE SBx` names its scoreboard in the operand, not the wait mask | renumbering `LDGDEPBAR`'s scoreboard left `DEPBAR` waiting on nothing |
| Global/constant/local loads are always scoreboarded; shared loads often are not | across 1.3M dependent pairs `LDG` was never covered by spacing alone; `LDS` was in 734,837 of 2.7M |
| ptxas uses one schedule for the whole family | sm_120, 120a, 120f, 121, 121a, 121f give byte-identical code and control words across 1,323 kernels |

**QMMA writeback (cubit claim, unverified by us).** cubit's SM120 tuning guide says ALU instructions that read QMMA
accumulators get the pre-QMMA values even after 150+ cycles, unless the last QMMA is immediately followed by two
`@!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ` drains (stall 1, then stall 6; encoding lo=0x000000fffffff290, bit 15
set). STG can read QMMA output directly. Even one instruction between the QMMA and the drain breaks it, and drains
inside an accumulation loop reset the accumulator, so a looped kernel must be unrolled to drain after the last
QMMA. nvcc avoids the issue by unrolling 16x so hundreds of instructions separate the QMMA from the first ALU read.
cubit also notes its encoder ignores NOP stalls; pad with `MOV R_unused, RZ` at S15 instead.

## Why it fits the hardware and the model

The model matters on any NVIDIA GPU from Volta on, wherever someone edits or generates SASS: post-compile
schedule tweaks (DeepGEMM-style yield/reuse interleaving), a SASS mutation search, or a hand-written kernel. The
fields that matter for correctness are the stall count on fixed-latency producers, the barrier indices and the wait
masks. The MMA stall, the yield bit (on most opclasses) and the reuse bits mostly affect only speed. Nothing here
is model-specific.

## Results

**MMA stall trimming (sass-gemm, RTX 5090, fixed base clock, M=8192).** The agent rewrote the stall field of all 78
QMMA instructions in the MXFP8 256x128 GEMM (S11 -> 8/6/4/2/1) and all 96 HMMA instructions in the bf16 GEMM
(S11 -> 4/2/1) in place with `tools/set_stall.py`, then checked bit-exactness over 5 launches. Every variant was
bit-exact, and times did not move: 2628-2630 us against 2630 us for QMMA, 9712-9720 us (99.8-99.9% of HMMA peak)
for HMMA. Accumulator dependencies between MMAs are interlocked by the hardware, and ptxas's S11 only paces issue
into a full pipe. The same report found the bf16 kernel already at 99.9% of HMMA peak, so there was nothing to win.

**Single-edit probes (SASS Lab, `qtile_q4_k_32`, RTX 5090).** Each edit made alone on ptxas's own output:

| Edit | Result |
|---|---|
| ISETP before an independent IADD, stall 2 -> 1 | silently wrong results |
| IADD stall 10 -> 8 | fault |
| HMMA stall 8 -> 7 / 4 / 1 | wrong results |
| Trim ALU stalls with a dependency model, even assuming 13-cycle latency | faults / wrong results |
| Set the yield bit everywhere (`yield_all`) | illegal memory access, and nvdisasm rejects the image (`undefined value 0x1d for table opex`) |
| Clear every yield bit (`yield_none`) | +1.4-2.4% on q4_k_32, -7% on qmma_q5_k_32 |
| Greedy per-segment yield search, 16 segments | **+2.6-2.9%** on q4_k_32, +0.6-1.2% on q6_k_32, nothing accepted on qmma |

The HMMA case differs from the sass-gemm result because in qtile the HMMA result feeds an ALU consumer within the
stall window, not another MMA's accumulator. That matches the cubit QMMA claim: MMA -> MMA is interlocked, MMA ->
ALU is not.

**Uniform datapath hazard (sass-gemm).** Moving `MOV R184, UR19` one slot earlier at the loop top read the stage
index before the previous iteration's uniform-datapath update landed, giving an illegal address. basalt reported 0
errors; the bit-exact GPU gate caught it.

**Yield bit contradiction.** basalt found yield irrelevant to correctness across 680 inversions, while SASS Lab's
`yield_all` faulted. The explanation found in SASS Lab: for some opclasses the "yield" bit is part of an opex field
shared with the stall (for example S13 without yield is a distinct encoding), so setting it changes the
instruction. The practical rule: only toggle yield where ptxas already encodes a legal (stall, yield) pair of that
class, and confirm with nvdisasm decoding the whole image plus bit-exact runs.

## Tradeoffs and pitfalls

- **Stall counts encode more than RAW latency.** Pipe occupancy and opex constraints are folded in. A dependency
  model that gets latency right can still break a kernel when it trims stalls.
- **Static checkers miss real hazards.** basalt on stock ptxas output reported 32 "errors" (all in `gdn_prep`,
  IMAD.WIDE -> SHF at 4 cycles) plus 494 warnings, all false positives, so it is only usable differentially. It
  missed all three single-edit failures above and the UR19 hazard, though it caught the bulk stall trim (27 new RAW
  errors, e.g. FFMA -> F2FP at 3 of 4 cycles). It also does not model UTMALDG/UTMACCTL/NANOSLEEP/FENCE.
- **Validate on the GPU, every variant in its own process.** The gate used: bit-exact outputs on 8 inputs, each
  variant in a separate process because faults kill the CUDA context; nvdisasm decoding the full image; identical
  greedy completions end to end.
- **Do not generalize the MMA result.** MMA output read by ALU or F2FP still needs its stall or a scoreboard.
- **Stall 0 is not cheap.** It is safe but costs about 37 cycles; never use it as "no stall".
- **Third-party speedup claims.** sasskit's claimed 1.22x came from removing one over-stall, not from a general
  stall policy.
- **Guard predicates.** A predicate that is fine as a data operand at 5 cycles is wrong as a guard below 13.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](<https://arxiv.org/abs/1804.06826>)
- [Dissecting the NVidia Turing T4 GPU via Microbenchmarking](<https://arxiv.org/abs/1903.07486>)
- [Demystifying the Nvidia Ampere Architecture through Microbenchmarking and Instruction-level Analysis](<https://arxiv.org/abs/2208.11174>)
- [Benchmarking and Dissecting the Nvidia Hopper GPU Architecture](<https://arxiv.org/abs/2402.13499>)
- [Analyzing Modern NVIDIA GPU cores](<https://arxiv.org/abs/2503.20481>)
- [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](<https://arxiv.org/abs/2507.10789>)
- [Microbenchmarking NVIDIA's Blackwell Architecture: An in-depth Architectural Analysis](<https://arxiv.org/abs/2512.02189>)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/pdf/2501.12084>)
- [cicuvc/nvidia-sass-document](<https://github.com/cicuvc/nvidia-sass-document>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)

## Related techniques

- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<../methodology/binary-image-parity-harness.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [DeepGEMM-style post-compile FFMA yield/reuse bit interleave](<./deepgemm-ffma-yield-reuse-interleave.md>)
- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [sm_120 instructions said to be reachable only from hand SASS (FP8 pack, REDUX, MUFU.TANH)](<./sm120-instructions-nvcc-does-not-emit.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [SASS control-bit scheduler with per-pairing requirements mined from ptxas output](<./sass-scheduler-mined-from-vendor-schedules.md>)
- [How nvcc schedules an FP8 QMMA GEMV K-loop on sm_120 (reference for hand SASS)](<./nvcc-qmma-fp8-gemv-kloop-schedule.md>)

<!-- END GENERATED REFERENCES -->
