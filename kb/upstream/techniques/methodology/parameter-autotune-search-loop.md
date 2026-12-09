---
id: parameter-autotune-search-loop
name: Typed parameter autotuning loops over kernel knobs
category: methodology
secondary_categories: []
summary: Expose an already-tuned kernel's template and launch parameters as typed knobs (proved to
  compile to identical SASS at their defaults), search them per shape bucket with Optuna TPE and
  other proposers under a strict paired-timing protocol, and promote a config only after every
  correctness case passes; it finds a few percent in sweeps, not structural changes.
hardware:
  - H200 (sm_90a)
hardware_features:
  - CUDA graph replay timing
  - ptxas -v register/spill facts
  - SASS hash dedup
model_features: []
models:
  - Muse Spark challenge model (decode_layer, MoE W4A16, attention boards)
bottleneck: other
related:
  - pin-prepare-time-autotune-choices
  - interleaved-paired-ab-order-swap
  - aa-calibrated-keep-rule
  - verifier-gated-agent-hill-climb-harness
  - sass-schedule-mutation-search
  - cublaslt-offline-algorithm-search
  - golden-reference-kernel-parity-gates
  - binary-image-parity-harness
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "decode v77 = v76 + tune-loop configs: v1 sliding x1.0297, v1 full x1.0278, board-style
      +0.54% over v76; okc check 1.9700x (11.482 ms); one promoted config broke the ctx-10 sliding
      test and was dropped"
  - project: muse-kernel
    status: planned
    date: 2026-10-26
    result: "literature review: worth building as a sweep engine; will not find structural changes;
      gains under ~1.5% cannot be confirmed by one scored run"
lineage:
  origin: "The knob-template and promotion gate are original to the project's Muse team (Dev A, Dev C,
    Supervisor). The search machinery is borrowed: Optuna TPE ask-and-tell, ideas from Kernel Tuner,
    BaCO, MLKAPS and Helion's LLM-seeded LFBO autotuner. Competitors on the same challenge used
    related loops (a genetic-algorithm search by @RohanArun's team; per-shape Helion autotuning by
    bobrenjc93)."
  credit:
    - the project's Muse team (Dev A, Dev C, Supervisor)
    - Optuna developers
    - Kernel Tuner (van Werkhoven et al.)
    - BaCO (Hellsten et al.)
    - PyTorch Helion team
    - "@RohanArun"
    - bobrenjc93
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2212.11142
    - https://arxiv.org/abs/2501.05811
    - https://github.com/KernelTuner/kernel_tuner
    - https://github.com/automl/SMAC3
    - https://github.com/bobrenjc93/racetrack
    - https://github.com/pytorch/helion
    - https://optuna.org
    - https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/
    - https://x.com/RohanArun/status/2117446433716478226
---

## What it does

Late in a kernel campaign most kernels have dozens of launch and template choices (tile sizes, pipeline stages,
split counts, warps per CTA, cluster size, which cuBLASLt algorithm) that were set by hand once and never revisited
for every shape. A typed tuning loop turns those choices into a search space and lets a proposer pick configs, a
bench time them against the control, and a gate decide what gets baked into the source. the project's Muse team built one
(`kit/tune`) for the Muse Spark Open Kernel Challenge on H200 and ran it on the decode layer and the MoE board.

The literature review done first set the expectation, and the results matched it: on expert-tuned Hopper kernels the
loop is a cheap sweep engine that finds per-shape-bucket configs nobody tried, worth fractions of a percent to a
few percent per shape. It does not find fusion boundaries, pipeline redesigns or warp-role changes.

## How it works

**1. Knobs without changing the default build.** The production source is edited so each choice reads a macro or a
run-time table, with today's values as defaults. In decode v72_knobs:

- Compile time: the 24 attention dispatch sites `fa::launch<L, MT, KS, S, ...>` read `FA_Snn_MT` / `KS` / `S`
  macros; the boundary cluster kernel reads `BC_CL` / `BC_THREADS`.
- Run time (`_knob_set`): gemv12 plans keyed `"p2:<layer>:<m>:<n>"`, the cuBLASLt algorithm index
  `"lt:<layer>:<m>"`, attention split counts `"nsplit:<B>:<q_len>:<s|f>"`.
- Proof of no change: 8 of 11 modules were byte-identical sources; the other 3 compiled to identical SASS (attention
  42/42 kernels, boundary 3/3; Lt is host-only), checked with a SASS compare over `compile.py -Xptxas=-v`. Later
  cubin-mode markers (`// KIT_TUNE_DEVICE_END`, `KIT_TUNE_LAUNCH` / `KIT_TUNE_LAUNCH_EX`) let a config compile only
  its tuned instantiations to a cubin (~1.5 s instead of ~60 s per extension), again re-verified SASS-identical.

**2. Spaces.** `spaces_decode.py` defined 27 spaces, one per kernel x shape bucket: attention c0/2/4/6/8/10,
boundary c0/4/10, twelve gemv12 spaces (qkv, pooler, unpooler slice, router at m = 1/8/16/32) and six Lt spaces
(pooler 16/32/128/256, qkv 32/128). Each carries constraints (shared memory, threads, divisibility) checked before
any compile, so invalid configs cost nothing. `spaces_moe.py` did the same for the MoE kernel (nt, GEMM1/GEMM2 kc,
stages, ksw, minb, ksplit2, mbar_ns).

**3. Proposers.** `study.py` runs Optuna TPE (multivariate, grouped conditionals, constant liar) in ask-and-tell mode
beside LLM-backed proposers (Jev on TypeSafe; Cloudflare Clef models) that pick single-knob and two-knob moves from
the best config, score moves to skip likely losers before compiling, and say when to stop. A Thompson bandit on hit
rates shares each batch among proposers; after three batches without improvement a proposer picks a restart point.
Every LLM pick is enqueued into the Optuna study so TPE learns from every measurement. Failed or spilling builds are
told FAIL; configs with an already-measured SASS hash reuse the measurement.

**4. Measurement.** `bench.py` times candidates against the control in one process with judge-harness graph replay,
cache flush and fresh judge inputs per pair, in order-swapped pairs, until the bootstrap 95% interval is within
0.25% (64-1,000 pairs). Each batch also times a twin of the control (same code, its own module) and reports
(candidate/control) / (twin/control), because a second module of identical code reads ~0.3% slow (A/A 1.003). The
statistic is the judge's own: 1 / median of order-swapped pair geomeans. `fidelity.py` gates studies and promotions:
A/A 1.000 +- 0.25%, known pairs inside their intervals, rank transfer >= 0.8.

**5. Promotion.** `promote.py` bakes the chosen configs into a complete source (SASS identical to the tuned build) and
submits it through the fast-path grid. After the v77 incident (below) a promotion first runs the full 13 tests plus
the 12 scored shapes, not just the study's own case.

The literature review's recommended protocol, which the bench follows: clean build, CUDA graph replay, the judge's
read flush, unlocked clocks, interleaved A/B in one process, stop when the 95% CI on the difference is under 0.25%
(about 32 pairs per arm at 1% noise, ~130 at 2%, ~800 at 5%), and re-time winners with an order-swapped repeat.

## Why it fits the hardware and the model

The H200 kernels were already within a few percent of what their structure allows, and the challenge scores many
shapes (decode 1/16/32, verify 1/16/32, sliding and full attention). Per-shape choices left on defaults are exactly
what a typed search finds cheaply. Microsecond kernels need graph replay and paired timing to see sub-percent
differences at all; without that protocol the bench's own biases (first-captured graph ~0.15% faster, a second
module ~0.1% slower, placement +-0.1% per capture, second replay of a pair 0.6-2.1% faster on MoE) are larger than the
gains.

## Results

**Decode layer (v77, 2026-10-26).** Applied configs, ratio vs control: qkv m1 KW 8 (adjusted 0.9927); pooler m8 CH 2
(0.9905); unpooler m8 KC 4 R 2 KW 4 S 4 (0.9905); attention site 02 S 2 with d1 sliding nsplit 20 (0.9957); site 03
MT 2 KS 2 S 6 (0.9964). Not applied: router gemv12 plans and pooler m16 (not on v76's routes, so the knobs were
no-ops and their "gains" sat at the bench's ~0.995 bias), Lt picks (within bias), boundary spaces (failed to build).

| Stage | Measurement |
|---|---|
| v77 first screen | correctness FAIL on ctx-10 sliding ("a token routed to the same expert twice", NaN logits upstream) |
| cause | at ctx 10 attention runs one split, skips site 02 and lands on site 03, whose tuned MT 2 KS 2 S 6 template is broken at L 1; the study validated only d32 |
| v77 rescreen without site 03 (74/74 cases) | v1 sliding x1.0297 [1.022, 1.033], v1 full x1.0278 [1.025, 1.032]; others +-0.5%; board-style +0.54% over v76 |
| local judge | v77 1.9750 [1.945, 2.005] vs v76 1.9747; v1 sliding 121.73 -> 119.29 us, full 128.32 -> 126.29 us |
| okc check | 1.9700x (11.482 ms, CI 1.940-2.000), above v69's 1.950 and the board's 1.9466 |

The real gains came from two gemv12 configs (pooler and unpooler at m 8); the qkv m1 and attention split picks added
nothing measurable in the layer.

**MoE board study (kit/tune, Dev C, 2026-10-26/27).** Compiling only the GEMM instantiations a config changes, as
a standalone cubin, took 1.3-2.8 s per config against 59 s for the whole extension (Torch header parsing 19 s, ~24
template instantiations 32 s, ptxas 6 s, host compile of the Torch headers 34 s), with SASS identical to the full
build. That lifted the tune box to roughly 2,500 benched trials an hour across six batch buckets against a 300 target.
The first best-per-bucket table (bs32 0.921, bs8 0.952) was wrong: the bench timed every pair on one fixed routing
with the wrong weights seed, and its two best bs16 configs (0.974 and 0.983) ran 5.5% and 5.7% slower in the real
layer. After the bench drew the judge's fresh input for every pair and used the judge's weights, its ratios matched
the layer's in direction and order (1.034 / 1.011 / 1.003 against 1.055 / 1.015 / 1.009), Spearman rank agreement
with the fast-path layer A/B over 10 configs per bucket read bs1 0.842, bs8 0.988, bs32 0.988, bs128 0.879, bs256
1.000, and the real MoE headroom came out at about 1-2% (bs32 1.018 passed the gate; bs1 1.004 rejected). The
bundle of per-bucket winners (bundle4t) then lost to bundle3 on the fast path and was killed without an okc check.
On the bf16 board's M=128/256 kernel, Jev (the LLM-guided proposer) against plain random search over 50-100
iterations: random never beat its start config in three replicates (1.412, 1.382, 1.374 of cuBLAS); Jev improved in
two of three (1.408 -> 1.302 on muse-tune, 1.372 -> 1.047 by iteration 25 on gpu-2, no gain on gpu-1).

**Competitors, reported only.** @RohanArun's team (back at #16 on the BF16 board, 2026-11-02) credited about 5% to a
genetic-algorithm search over all kernels' parameters, steered by LLMs and the author, plus a small statistical
model that ranks billions of configs before benchmarking and a Lean-based pruner that rejects configs impossible
under memory and bandwidth bounds. No code was published; the team noted it and did not adopt it. A survey of a
top-5 prefill entrant (bobrenjc93, a PyTorch contributor) inferred from public repos: Helion kernels autotuned for each
exact shape and shipped as plain Triton, and a `racetrack` repo that rewrites layers through torch.compile, racing
Triton, CuTe-DSL and Helion versions of each fused op and routing a shape to cuDNN SDPA where faster, plus an
autonomous PR loop ("burner") that merged about 200 PRs to his helion-attention repo in a few days, each scored on
fixed evals. The same survey read other entrants the same way: luccabb (#1 on prefill in 2 attempts) probably worked
off-board with long agent loops or vendor-library routing (cuBLASLt, cuDNN); gavinkvx had an open FlashInfer PR for
CuTe-DSL W4A16 MoE kernels with an on-disk compile cache; sdrshn-nmbr ported the CAKE agent kernel loop (generate,
gate on correctness, measure, keep winners) and likely ran one on CUDA for MoE. All of this is inferred from public
repos, not stated by the authors, so it is low to medium confidence.

**Literature (from the 2026-10-26 review).** Helion's LLM-seeded tuner matched likelihood-free Bayesian optimization
(geomean 1.009x) with ~10x fewer configs (55 vs 546) on B200, LFBO still won by >5% on 8 of 33 cases, and LLM seeding
plus LFBO refinement closed 6 of those 8 at ~3x lower cost. BaCO reports 1.36-1.56x faster code than other autotuners
at tiny budgets. Ansor/TLP/Tenset-style learned cost models need thousands of records the team did not have.

## Tradeoffs and pitfalls

- Validate a promoted config on every test case, not only the study's shape. The v77 site-03 config passed its d32
  study and produced NaN at ctx 10, because a different context length dispatched the same template site with L 1.
- A knob that is not on the live route is a no-op, and its "gain" is bench bias. Check that the tuned kernel is the
  one the production dispatch actually runs for that shape.
- Prove the knob build is SASS-identical to the base at defaults; otherwise the "control" is a different program.
- Divide by a twin of the control in the same batch: identical code in a second module reads ~0.3% slow.
- Use the judge's statistic (median of order-swapped pair geomeans). A pooled median of per-rep ratios let a 0.986
  "win" through that the judge-style statistic read as 0.994 and the local judge as equal.
- **The bench objective must draw the judge's inputs.** A bench that reused one routing and the wrong weights seed
  ranked configs that were 5.5-5.7% slower as the best; a rank-transfer check (Spearman over ~10 configs against the
  real-layer A/B, gate at >= 0.8) caught it. Re-run that check whenever the bench's input generation changes.
- **Compare candidate and control on the same input.** A max-abs-vs-control column read large because both shared
  one input buffer that every timed pair overwrote; replay both on the same input and record the board's reference
  check per row.
- Wins under ~1.5% cannot be confirmed by one scored run (one run is about +-1.5%); batch several before submitting.
- The loop does not find structural changes; budget it as a sweep engine.
- Shared-symbol trap when loading many candidate .so files: template function statics are GNU-unique symbols that
  glibc binds to one copy across all loaded modules even under RTLD_LOCAL, so a second arm skipped its own
  `cudaFuncSetAttribute` and inherited the first arm's occupancy. Build with `-fvisibility=hidden -fno-gnu-unique`.
- Operational: killing the bench's tmux session leaves the in-container process running, and two bench servers
  stall the loop; stop it with an explicit stop request.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [BaCO: A Fast and Portable Bayesian Compiler Optimization Framework](<https://arxiv.org/abs/2212.11142>)
- [MLKAPS: Machine Learning and Adaptive Sampling for HPC Kernel Auto-tuning](<https://arxiv.org/abs/2501.05811>)
- [KernelTuner/kernel_tuner](<https://github.com/KernelTuner/kernel_tuner>)
- [automl/SMAC3](<https://github.com/automl/SMAC3>)
- [bobrenjc93/racetrack](<https://github.com/bobrenjc93/racetrack>)
- [pytorch/helion](<https://github.com/pytorch/helion>)
- [Optuna - A hyperparameter optimization framework](<https://optuna.org>)
- [From Minutes to Seconds: LLM-Guided Autotuning for Helion Kernels - PyTorch](<https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/>)
- [Post by @RohanArun](<https://x.com/RohanArun/status/2117446433716478226>)

## Related techniques

- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Verified search over SASS schedules and control bits](<../low-level-gpu/sass-schedule-mutation-search.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)

<!-- END GENERATED REFERENCES -->
