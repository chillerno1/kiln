---
id: fast-remote-kernel-iteration-loop
name: One-command remote kernel experiment loop
category: methodology
secondary_categories:
  - low-level-gpu
summary: A single command snapshots an immutable, hashed kernel edit, uploads it to the rented GPU,
  reuses or compiles only the selected native kernel, statically rejects codegen that breaks the
  stated hypothesis, runs the organizer's correctness checks and paired graph timing against a
  frozen control, then dumps SASS, resources and an Nsight profile with stall-attributed source,
  returning a compact result in ~24 s.
hardware:
  - H200 (sm_90a)
  - rented VM
hardware_features:
  - cuobjdump resource usage and SASS
  - Nsight Compute sections and PC-sampling stall metrics
  - CUDA graphs for timing
model_features: []
models:
  - Muse Spark challenge model (attention decode kernel)
bottleneck: other
related:
  - ab-harness-build-isolation
  - judge-faithful-timing-replica
  - local-judge-replica
  - sass-resource-build-gate
  - verifier-gated-agent-hill-climb-harness
  - fixed-clock-ncu-replay-timing
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "routine iteration 24.35 s end to end (first run 34.30 s): binary import 1.08 s, correctness
      + paired timing 10.73 s, profile 7.87 s; selected-only compile ~1 s vs ~63 s for the full
      Torch extension"
lineage:
  origin: Original to the project's Muse kernel team (Codex Muse agents on the attention-clean-native
    lineage, 2026-10-25). No outside source cited.
  credit:
    - Codex Muse agents
    - the project team
  confidence: high
  source_urls: []
---

## What it does

Kernel experiments on a rented GPU were slow to turn around: a full Torch-extension build took about 63 s before any
check ran, and each agent assembled its own gate. `fast_loop.py` makes one experiment one command:

```sh
python fast_loop.py native-v17 --cases 11 --profile-case 11 --reps 24
```

It returns a small JSON summary locally and keeps every artifact under `results/fast-<UTC stamp>-<8-hex digest>`.

## How it works

`fast_loop.py` (local side):

1. Requires a candidate directory with `kernel.cu` and `submission.py` (`build_only()` / `mod()`).
2. Hashes every `.cu/.py/.h/.cuh` input with SHA-256, hashes the sorted map into a digest, and copies the files into
   an immutable `source/` snapshot with `request.json` (candidate, digest, per-file hashes, cases, tests, reps,
   profile case).
3. rsyncs the snapshot and the remote helpers to the GPU host and keeps a per-candidate build cache, so source-hashed
   binaries are reused while snapshots stay separate.
4. Takes the existing exclusive GPU lease and checks the existing $900 spending guard. It never stops or deletes the
   VM and never submits an official job.

`fast_remote.py` (GPU side), in order:

1. Compile only the selected native kernel (or import the cached binary) and check binary provenance: the cubin's
   SHA-256 must match the recorded `binary_sha256`.
2. Dump `cuobjdump --dump-resource-usage` and `--dump-sass`.
3. **Static reject.** If the candidate ships a `hypothesis.json` with `max_local_instructions`, count `LDL`/`STL` in
   the SASS. If codegen exceeds it, record `STATIC_REJECT` / `REJECT_LOCAL_TRAFFIC` and stop before any timing:
   the hypothesis said no local memory, so the run would measure the wrong thing.
4. Run `fast_judge.py`: the organizer's unchanged reference checks on the selected benchmark inputs, then fresh
   paired graph timing against the frozen control with the shared timing estimator. `--tests all` adds all sixteen
   canonical checks and control reference checks (needed before qualification); `--cases all` covers all twelve
   benchmark cases.
5. **Classify.** `REGRESSION` if any timed case has speedup < 0.98, else `LOCAL_SCREEN_ONLY`. Nothing is promoted
   by this loop; partial coverage never establishes the goal metric or an official score.
6. Profile one case under Nsight Compute (`--launch-count 1 --cache-control all`, sections LaunchStats,
   SpeedOfLight, SchedulerStats, WarpStateStats, MemoryWorkloadAnalysis, SourceCounters, Occupancy), export
   `profile.ncu-rep`, extract a fixed counter set (duration, clocks, DRAM bytes/s, registers/thread, occupancy
   limits, issue active, eligible warps, stall ratios), and print the top 5 SASS instructions by long- plus
   short-scoreboard PC samples.
7. Re-check correctness inside the profiled replay and snapshot the GPU state afterwards. Any compile, correctness or
   profiling error writes a `FAILED` summary; regressions are recorded, not deleted.

Each run directory holds the source, request, `summary.json`, `judge/receipt.json`, `profile.ncu-rep`,
`profile.json`, `counters.log`, `stall-source.log`, `resources.log` and `sass.log`. Results are mirrored into
`ITERATION-LEDGER.jsonl` with hypothesis, costs removed and added, baseline and candidate hashes.

## Why it fits the hardware and the model

A decode-attention kernel for one fixed model has a handful of benchmark shapes, so compiling only the specialized
native function (`head_attn`, loaded by its CUDA driver wrapper while other shapes fall back to the preserved
`full-tp8-v3`) cuts compile time to about a second. On a rented H200 billed by the hour, a 24 s loop lets many agents
screen ideas on one box under one lease.

## Results

Verified end to end with a known-correct, known-slower candidate (native-v17): first run 34.30 s, routine path
24.35 s (cached binary import 1.08 s, correctness + paired timing 10.73 s, profile 7.87 s, the rest disassembly,
export and transport). This is an execution-loop result, not a kernel improvement. Cycle time grows with the number
of cases, correctness cost, repetitions and profiler replay count.

## Tradeoffs and pitfalls

- Timing and the instrumented profile are separate evidence. The profile runs with `--clock-control none`, so its
  durations follow live clocks and are not comparable to the paired graph timings.
- Routine runs skip re-checking the already-qualified control; run `--tests all` before qualifying anything.
- A screen on one or two cases is a screen. The classification is deliberately never "improvement".
- Only the specialized shape is native; all other shapes still take the fallback, so a candidate's whole-board effect
  needs the full gate.
- No fleet scheduler, reviewer queue or daemon gates this command; it relies on the existing lease and spend guard.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
