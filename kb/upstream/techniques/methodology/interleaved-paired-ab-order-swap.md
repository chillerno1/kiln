---
id: interleaved-paired-ab-order-swap
name: Interleaved paired A/B with order swap and drift reporting
category: methodology
secondary_categories:
  - hardware-os
summary: Alternate base and candidate (A-B-B-A, B V V B) in the same job or on the same box, swap
  the order, repeat winners, use many reps and fresh processes where state leaks, and report
  baseline drift, because GPU timings drift ~0.5-2% over minutes and harnesses favour whichever arm
  runs first.
hardware:
  - RTX 3090 (sm_86)
  - H200 (sm_90a)
  - 8x V100-SXM2-32GB (sm_70)
  - RTX 5090 (sm_120)
  - any GPU
hardware_features:
  - power limit (nvidia-smi -pl 230)
  - CUDA graphs
  - L2 cache
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B (llama.cpp Q6_K)
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - gpu-power-cap-throttles-microbenchmarks
  - judge-faithful-timing-replica
  - memory-placement-timing-noise
  - box-vs-judge-hardware-parity
  - independent-critics-before-code
  - predict-confirm-kill-lever-budget
  - exclusive-gpu-lock-idle-check
  - runtime-kernel-image-swap
  - ab-harness-build-isolation
  - cuda-graph-lifetime-safety-rules
  - speculative-benchmark-normalization
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: a llama.cpp Q6_K matvec change read 4-6% faster sequentially; interleaved A-B-B-A it was
      1-2% slower (LM head base 1159/1170 us vs new 1193/1184 us, RTX 3090)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: A/A noise ~0.5% single job, +-1% null A/B floor; ratio score +0.21% was really +0.73-0.85%
      on our own times after SGLang baseline drifted 0.55-0.63% (H200)
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: noise floors ~0.5% single job, ~6% single 1-user run, ~+-2% judge checks; rented boxes read
      stock 3-5% off the judge
  - project: volta
    status: default
    date: 2026-10-24
    result: fresh-server A/B/B/A accepted GPU prefill sampling (+9.6-17.7%) and HP GPU sampling (+53.92%
      / +51.78% swapped fixed pairs), rejected theta 0.2 and others (8x V100)
  - project: qfnx
    status: default
    date: 2026-12-09
    result: 5-rep runs overstated GEMM throughput 10-20% and made a regression look like a 5-10% win;
      rule is 30+ interleaved reps (GPU not recorded in the harvest record)
  - project: sass
    status: default
    date: 2026-10-13
    result: images alternate which goes first and --reps R averages R back-to-back sequences, after
      identical code timed up to 18% apart (RTX 5090)
lineage:
  origin: "Original lessons inside the project's projects, each learned from a wrong conclusion: dsx
    Dev 3 on the test machine (2026-10-21), the Muse Supervisor's LESSONS list (2026-10-23 onward),
    Codex's Volta six-hour run (2026-10-24), qfnx's dense-kernel agent. Paired, interleaved timing
    is standard benchmarking practice; no project cites an outside source for adopting it."
  credit:
    - the project team
    - DSX Dev 3
    - Muse Supervisor and Dev 1-6 / Dev C
    - SASS GEMM session
    - Codex (Volta and Muse agents)
    - qfnx agent swarm
  confidence: high
  source_urls: []
---

## What it does

Running the baseline, then the candidate, then comparing, is the most common way to fool yourself about a kernel
change. GPU timings drift over seconds to minutes (power-cap throttling, thermals, other tenants, the baseline's own
re-measurement), and harnesses carry position effects (the first-listed module can run several percent faster).
The fix is to pair: time base and candidate alternately in the same process or on the same box, in both orders,
with enough reps, and compare per-pair ratios rather than two separately measured medians. Every project in this
library that measured sub-5% changes ended up with some version of this rule, usually right after it produced a
false win.

## How it works

1. **Interleave.** Alternate arms: A-B-B-A at minimum, or many B V V B blocks. In-process kits load both images
   (or both modules) and alternate per rep; per-pair ratio medians are the estimator. Muse's codex estimator was
   "median of adjacent balanced-pair geometric means".
2. **Swap order and repeat.** Run the A/B again with the arm order reversed before any call above ~1% (Muse LESSONS
   6e). Repeat a winner in a fresh run; a sweep's early candidates often win only because they ran first (Muse
   MODEL.md invariant 17: ~2% drift over minutes in a two-pass placement sweep).
3. **Measure the noise floor with A/A rows.** Put the identical source in both arms. Muse Dev C's A/A row read ~0.5%
   with a CI excluding 1 (LESSONS 38); Dev 6's null A/B (same SGLang kernel in every position, router m128, 40
   reps) gave ~+-1% per result. Any decision threshold comes from this floor (for example "beat twice the
   unchanged-control repeat variation").
4. **Report baseline drift.** When the score is a ratio against a baseline timed in each run (OKC divides by SGLang),
   print three numbers: our own time ratio (base/variant), the baseline's drift between the two runs, and the score.
   Rerun if drift exceeds about half the gain (LESSONS 24).
5. **Fresh processes where state leaks.** For serving-level A/Bs, give each arm a fresh server so graph caches and
   kept-prefix slots don't favour the first arm (Volta: four fresh `volta-server` processes in A/B/B/A order). For
   power-capped consumer GPUs, run each config in its own process after a short pause (dsx: 4 s).
6. **Enough reps.** 30+ interleaved reps per arm for GEMM throughput (qfnx), 30-40 for sub-1% kernel A/Bs (bf16_ab.py).
7. **Pre-declare the kill line.** Write the predicted gain and the threshold before running; don't relax them after
   seeing data (see [independent-critics-before-code](<./independent-critics-before-code.md>) and [predict-confirm-kill-lever-budget](<./predict-confirm-kill-lever-budget.md>)).
8. **Calibrate boxes, not pairs.** A paired A/B on one rented box is valid; an absolute prediction needs that box's
   calibration factor against recent judge results (LESSONS 6g, 92).
9. **Gate the expensive run on the cheap one.** Muse decode_layer screened each change as a paired in-job A/B
   (control and candidate alternating in one job, 74 checks), and an `okc check` had to beat the best previous check
   before one of the 10 scored runs per day was spent (LESSONS 46). Cross-run single-shape deltas under ~1.5 us were
   treated as noise, and decisions were made on paired ratios, not on cross-run numbers (LESSONS 24).
10. **Bind identity and gate resources first.** Codex's attention-clean-native lineage recorded every decision with
   source and ELF hashes in `LINEAGE-EXTENSION.jsonl`, required zero spill and zero stack at compile and CPU proofs
   before any GPU run, and reported a balanced-block bootstrap 95% CI; its frozen-control guard ran 0.35-0.66%, and
   the required signal was twice the guard. Volta's arms were hash-bound binaries, a CUDA fatbin hash proved when only
   Rust had changed, and CPU-only feasibility budgets ("eliminating all eligible work saves at most X%") rejected
   candidates before any build. Each Volta arm ran an identical 32-token smoke, two warmups, then fixed and mixed
   four-client traces generating exactly 2,048 tokens, and a gain had to clear the prewritten 5% gate in both B1/A1
   and B2/A2 with A2/A1 drift reported.

The Codex memory summary states the general rule these steps serve: logical bytes, static resources, skeleton
timing or capped-serial gains do not establish a production speedup; a claim needs fresh inputs, read-only flushes,
paired order-swapped A/Bs, graph timing, source and receipt identity, and correctness gates.

## Why it fits the hardware and the model

The drift sources are hardware: on the project's the test machine box, `dsx-serve.sh` caps both RTX 3090s at 230 W (default 350 W), and
back-to-back memory-bound GEMVs hit the cap within about a second, so the same kernel went from 44 to 65 us inside one
long process. Rented H200s differ from the judge's and from each other (one box ran bandwidth-bound attention ~3%
faster than the judge, v16 full 134.5 vs 142.9 us; Lium and Modal nodes read stock 3-5% below the judge). At batch
1, OKC decode shapes run 2-10 us, where a 0.3 us drift is several percent. Any change whose expected effect is
within a few percent needs pairing; a 2x change does not.

## Results

| Project | Hardware | Sequential / unpaired reading | Paired reading |
|---|---|---|---|
| dsx | RTX 3090, the test machine | llama.cpp Q6_K single-dp4a matvec change 4-6% faster | 1-2% slower on every shape (LM head 1159/1170 vs 1193/1184 us); llama-bench on Qwen3.8-27B-Q6_K agreed |
| dsx | RTX 3090 | GEMV 44 -> 65 us within one process (SW power cap) | Fresh process per config after a 4 s pause repeats to 0.1 us; the T16 vs IQ-quant GEMV comparisons were re-measured this way |
| muse-kernel (SASS GEMM, bf16) | H200 | TRAILER+PUSH score +0.21% | Our own times +0.73-0.85%; SGLang drifted 0.55-0.63% the same way |
| muse-kernel (MoE bench.py) | H200 | First-listed module up to ~7% faster at bs1 | Order-swapped repeats required |
| muse-kernel (decode_layer) | H200 | v38 predicted +0.5-0.9% | Measured +2.2%, then ~1-1.5% true after repeats |
| muse-kernel (attention, Codex) | H200 | paired-partial-fold point saving 0.133% (CI 0.013-0.567%) | Rejected: control guard 0.605% set required gain 1.209%; hundreds of candidates closed this way, after the earlier vjeux-base swarm repeatedly saw target-only wins vanish in the 12-case objective |
| muse-kernel (decode_layer judge) | H200 | judge noise ~+-1.5% CI, scored-run spread ~0.5-1.5% | 0.4% gains invisible to single scored runs; screen paired in-job, bundle small wins (LESSONS 58) |
| muse-kernel (fast path vs local judge) | H200 | gpu_adapter loop ~1% config-dependent bias on MoE (bs32 t118: 0.986) | Local judge equal; fast-path results of 1.5% or less are hypotheses until the local judge confirms (LESSONS 59) |
| volta | 8x V100, DGX-1 NVLink2 | n/a | GPU prefill sampling +9.6-17.7%; HP GPU sampling +53.92% / +51.78% fixed, +47.94% / +47.82% mixed in both swapped pairs; theta 0.2 (+2.45-3.88%) rejected under a 5% gate, as were graph-admission policies, strict8, last-row head and HP row compaction |
| qfnx | not recorded | 5 reps: GEMM throughput overstated 10-20%, a regression looked like a 5-10% win | 30+ interleaved reps |
| sass | RTX 5090 | Identical code up to 18% apart | Alternate first image + one flush value + `--reps` |
| muse-kernel (Codex dev1, bf16 pooler128) | H200, same cuBLASLt kernel in two captured graphs, 48 pairs | Median corrected first/second replay 1.031 for identical work; the first-scored replay of a pair is ~3% slower whichever graph it is | Classified MIXED: replay-position effect in all four blocks, no persistent graph identity effect. Giving the first replay an opposite-graph predecessor moved pooled first/second to 1.009 but the B-first stratum got worse, so the intervention failed its both-strata gate; balance order rather than trusting a warm-up |

Measured noise floors to plan against: Muse single in-job A/A ~0.5%; null A/B ~+-1%; OKC judge checks ~+-2% because
the in-run SGLang baseline is re-measured on whatever node the job lands on (LESSONS 44); serving single 1-user runs
~6%.

## Tradeoffs and pitfalls

- **Conservatism.** A strict guard rejects real 0.3-1% gains one at a time even when several would compose. Muse's
  fix (LESSONS 58): bank clean per-case wins, compose them into one package, and gate the package.
- **Fresh-process A/Bs are slow.** Volta's arms each needed a fresh model load; a rental deadline caps how many
  candidates fit.
- **Equal seeds are not equal outputs.** CPU and GPU samplers consume RNG differently, so Volta compared equal token
  work (2,048 output tokens, zero cache reuse, identical request JSON), not equal texts.
- **Keep every captured graph alive in one-process kits.** Freeing earlier CUDA graphs freed a cuBLAS workspace
  captured in their pool, and the next shape's graph faulted with an illegal address (bf16_ab.py, the tested revision).
- **Divide nothing.** Concurrent per-session decode rates must be measured per stream, not by dividing aggregate
  throughput (167 tok/s / 4 is not a per-session rate); keep each benchmark's denominators with its config (Codex
  memory summary).
- **Don't resubmit identical code to fish for judge noise.** The OKC judge dedups byte-identical submissions and the
  organizers rerun top entries (LESSONS 46).
- **Use the same L2 flush value in both arms**; see [judge-faithful-timing-replica](<./judge-faithful-timing-replica.md>).
- **Protect the box.** Volta ran a 1 Hz memory guard bound to the server PID that stopped a run below a 192 MiB
  reserve, so an A/B could not OOM a shared rental.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Independent critic review before implementation](<./independent-critics-before-code.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Runtime kernel image swap via env var for in-engine A/B](<./runtime-kernel-image-swap.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)

<!-- END GENERATED REFERENCES -->
