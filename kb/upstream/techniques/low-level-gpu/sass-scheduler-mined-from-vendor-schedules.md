---
id: sass-scheduler-mined-from-vendor-schedules
name: SASS control-bit scheduler with per-pairing requirements mined from ptxas output
category: low-level-gpu
secondary_categories:
  - methodology
summary: Compute stall counts, scoreboards, waits and read barriers for hand-written or rewritten
  SASS from a table of the tightest gap ptxas ever leaves for each producer/consumer pairing (RAW,
  anti-dependency, issue rate, scoreboard residue), checked by rescheduling a whole kernel corpus
  from scratch and requiring byte-identical GPU output; third-party basalt reports 439/439 kernels
  matching on sm_120 at 1.05x ptxas's issue cycles.
hardware:
  - RTX 5070 Ti (sm_120a, basalt's only measured card)
  - sm_120 / sm_120f / sm_121 family (byte-identical ptxas schedules)
hardware_features:
  - 4-bit stall field
  - scoreboards SB0-SB5 (counters)
  - read barrier field
  - 6-bit wait mask
  - yield bit
  - DEPBAR.LE naming a scoreboard in its operand
  - no interlock on fixed-latency pipes
model_features: []
models: []
bottleneck: other
related:
  - sm120-sass-control-code-hazard-model
  - sass-assembler-construction
  - sass-schedule-mutation-search
  - binary-image-parity-harness
  - hand-written-sass-kernels
  - sass-listing-and-cubin-patching
  - hand-sass-headroom-gate
projects:
  - project: sass
    status: planned
    date: 2026-10-13
    result: "Third-party claim (basalt, not reproduced by us): every comparable corpus kernel
      rescheduled from discarded control bits matches ptxas's output on the GPU, 439/439 at
      -O1/-O2/-O3; schedule cost 59,125 vs 56,441 issue cycles (1.05x); 0 misses in a 233-kernel
      shortened-dependency study. the project's projects used basalt only as a static checker and
      found it missed real hazards (see binary-image-parity-harness)."
lineage:
  origin: basalt by sunnypatell (Apache-2.0), a hazard checker, assembler and scheduler for sm_120;
    all measurements and rules on this page are basalt's, made on one RTX 5070 Ti with ptxas 13.3.73
  credit:
    - sunnypatell (basalt)
  confidence: high
  source_urls:
    - https://doi.org/10.5281/zenodo.22072811
    - https://github.com/sunnypatell/basalt
    - https://github.com/sunnypatell/basalt/blob/main/docs/FINDINGS.md
    - https://github.com/sunnypatell/basalt/blob/main/docs/METHOD.md
---

## What it does

Anyone who writes SASS by hand, or reorders ptxas's SASS, has to fill in the control word of every instruction:
stall count, yield, write scoreboard, read barrier, wait mask and reuse bits. On sm_120 the hardware checks none
of it for fixed-latency instructions, so a short stall reads a stale register and silently returns a wrong number.
basalt (sunnypatell, third-party) derives those fields automatically. It discards every control bit ptxas produced,
recomputes them from a dependence analysis plus a table of minimum gaps mined from ptxas's own schedules, and
proves the result by running both versions on the GPU and requiring identical output bytes.

Everything below is basalt's claim from its FINDINGS document. the project's SASS Lab and sass-gemm used basalt only as a
static checker before the bit-exact GPU gate; neither project used its scheduler, and the hazard-model page records
where basalt's checker missed real hazards in our kernels.

## How it works

**Requirements are per pairing, mined from the vendor.** For each (producer mnemonic, consumer mnemonic, how the
consumer reads the value) the scheduler uses the tightest gap ptxas was ever seen to leave, never below the
producer's measured latency. Separate tables hold read-after-write gaps, anti-dependency (write-after-read) gaps,
the issue rate between consecutive instructions of one unit, and the residual stall a producer still owes when a
scoreboard covers it. Keys use the full mnemonic: `I2F.RP` needs 1 cycle where other `I2F` need 2, and
`IMAD.WIDE.U32.X -> IADD` is scheduled at 3 where `IMAD -> IADD` is 5. Guarded reads get their own key
(`ISETP -> @IMAD` 13 cycles, `ISETP -> SEL` 5). A mined value needs at least eight observations to be trusted; below
that it is only a warning.

**Dependence analysis over the control-flow graph.** Live-out is computed as a backwards fixed point, and a value
consumed in another block is covered by a zero stall (the "wait for everything" encoding, about 37 cycles) on the
block's last instruction, only where something is actually live out. An instruction reaching itself around a back
edge is treated as a minimum over paths, not a straight-line distance. Predicated writes do not kill the previous
definition. `IMAD.WIDE` and unsuffixed fp64 instructions write and read register pairs. Calls require everything
outstanding to land first, and blocks unreachable from the entry (helper bodies such as the one `mma.b1` calls) keep
the vendor's words.

**Scoreboards.** A scoreboard is a counter, not a flag: a wait drains every producer sharing that number, so the
analysis must credit the wait to all of them. A variable-latency unit returns results in issue order, so waiting on
the later of two shuffles covers both. A seventh outstanding load shares a scoreboard instead of being refused.
`DEPBAR.LE SB0` names its scoreboard in the operand text, not the wait mask, so that number is pinned to the
vendor's value from the signalling `LDGDEPBAR` until the `DEPBAR`.

**Read barriers derived, not copied.** In 37,008 ptxas instructions there are 299 read barriers: 285 on
variable-latency instructions and 14 on stores, and every one sits on an instruction whose source register is later
overwritten. The rule: walk forward to a fixed point tracking, for each register, the latest variable-latency
instruction or store that read it; an overwrite opens a window unless it already waits on that reader's write
scoreboard; give the window a free scoreboard and put the wait on the overwriter. Inside a read-barrier window the
mined issue rate is a floor (`LDG` after `LDG` 4 cycles over 1,953 observations), because one barrier on the last of
four loads only covers the first three if they issued at least that far apart.

**Yield.** Set yield when 1 <= stall <= 11 (93.7% agreement with ptxas). A stall of 0 with yield set, or 1 with it
clear, is an encoding ptxas never emits; nvdisasm rejects it and the GPU runs it anyway.

**Cost recovery.** Placing stall only ever adds, so a walk-back pass removes cycles one at a time wherever the same
requirement function is still met.

## Why it fits the hardware and the model

sm_120 trusts the control word, so a scheduler is the piece that makes hand SASS safe at all. basalt also showed
that ptxas emits byte-identical code, control words included, for sm_120, sm_120a, sm_120f, sm_121, sm_121a and
sm_121f across 1,323 kernels, so a table mined from ptxas output holds for the whole family rather than one card.
Nothing here is model-specific.

## Results

All numbers are basalt's (third-party), RTX 5070 Ti, ptxas 13.3.73:

| Control | Result |
|---|---|
| Corpus kernels rescheduled from scratch and run on the GPU | 439/439 comparable kernels byte-identical to the vendor schedule at -O1, -O2 and -O3 (first run of this control: 246 matching) |
| Checker on ptxas output | 0 errors over 1,323 kernel/level pairs and 30,421 dependencies |
| Checker vs silicon, one dependency shortened per kernel | 233 kernels: 79 agreed broken, 90 over-strict, 0 missed, 64 unstable and excluded |
| Schedule cost (control-word issue cycles, not runtime) | basalt 59,125 vs ptxas 56,441 (1.05x); slower on 111 kernel/level pairs, cheaper on 842 |
| Checker on held-out NVIDIA libraries (nvjpeg, curand, cusolverMg) | first run 6,593 errors on 250 kernels; widened to 2,762 kernels / 5.2M instructions it found 940, all basalt's own model errors; after 13 corrections 0 errors, 395 warnings |

How the cost came down: placing the zero-stall block exit at every boundary cost 1.39x; restricting it to blocks
with something live out gave 1.29x; walking back unneeded stall gave 0.93x; charging anti-dependencies honestly
brought it to 1.06x, and mining them per pairing to 1.05x. `LDC` alone was half the excess before any of that.

Mined minimums disagree with narrow corpora: two-instruction kernels gave `FADD -> *` 5, `ULEA -> *` 9 and `CS2R ->
*` 16, where real tiled kernels show 4, 7 and 13. Mining 24,311 shipped library kernels confirmed `ISETP -> @BRA` at
13 from 229,567 observations, the same number fault injection gave for a guard predicate.

## Tradeoffs and pitfalls

These are the modelling errors basalt reports finding, each only by running rescheduled kernels on the card:

- **A checker that reads the same latency model as the scheduler cannot catch that model's mistakes.** Both agreed
  on every wrong entry; only the GPU round trip disagreed.
- **Waits cover the variable part, not all of it.** fp64 producers carry a scoreboard and still owe a stall of at
  least 2 cycles; cutting `DADD`'s own stall from 2 to 1 gave a wrong answer (15.84 instead of 20.72) with the wait
  intact.
- **Anti-dependencies exist.** `ULEA UR5, UR12, UR4` followed by `UMOV UR4, URZ` needs 3 cycles; 1 or 2 gave a wrong
  tiled matmul. A constant 3 everywhere is too strict (ptxas goes to 1-2 cycles 386 times); mine it per pairing.
- **A uniform predicate guard resolves in 11 cycles, a vector one in 13.** `DMMA` is fixed-latency like every
  other MMA. A load's destination lands when memory returns, not at issue.
- **A check that passes on nothing.** A program nvdisasm cannot decode came back empty and was reported
  hazard-free; compare instruction counts first.
- **Do not promote a symptom to a rule.** "Never wait on the scoreboard you signal" looked like the fix for one
  kernel; ptxas emits that shape 251 times, and the rule pushed one kernel from 20 to 57 scoreboards.
- **Rejected:** treating every scoreboarded instruction as a late reader of its sources dropped the corpus from 301
  to 293 matching and made eight kernels non-deterministic. SASS has a separate read-barrier field for that.
- **Loops in negative tests hang the GPU.** Shortening the stall before a loop's trip-count register can leave a
  stale bound and a kernel that never returns; on a display GPU that is a driver reset.
- **`cp.async` is a third wait mechanism** (`LDGSTS` signals nothing, `LDGDEPBAR` signals, `DEPBAR.LE` waits by
  operand). A scheduler that renumbers the signal without the operand breaks it.
- **One card.** Silicon latencies were measured on one RTX 5070 Ti; the mined half rests on ptxas, which treats the
  whole sm_120/121 family the same.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [basalt: a hazard checker, assembler and scheduler for NVIDIA consumer Blackwell (sm_120)](<https://doi.org/10.5281/zenodo.22072811>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>) — [Citation 1](<https://github.com/sunnypatell/basalt>), [Citation 2](<https://github.com/sunnypatell/basalt/blob/main/docs/FINDINGS.md>), [Citation 3](<https://github.com/sunnypatell/basalt/blob/main/docs/METHOD.md>)

## Related techniques

- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<../methodology/binary-image-parity-harness.md>)
- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)

<!-- END GENERATED REFERENCES -->
