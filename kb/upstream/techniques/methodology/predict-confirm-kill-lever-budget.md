---
id: predict-confirm-kill-lever-budget
name: Predicted gain, confirming measurement and kill line per lever
category: methodology
secondary_categories: []
summary: Before building any optimization, budget the measured resources of one token or call (DRAM
  bytes, link time, per-stage GPU time, CPU time, issue and latency), write down the lever's
  predicted gain derived from that budget, the cheapest measurement that confirms it and a numeric
  kill line, and book unmeasured gains as zero.
hardware:
  - 2x RTX 3090 (GPU0 x16 24.6 GB/s, GPU1 x4 3.3 GB/s) + i7-12700K + 128 GB DDR4 (42.4 GB/s measured)
  - H200 SXM (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - perf uncore_imc_free_running DRAM counters
  - CUDA event stage profiling
  - nsys
  - ncu
model_features:
  - MoE with CPU-resident experts
  - expert deferral
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: other
related:
  - roofline-bytes-per-token-decode-model
  - step-decomposition-vs-floors
  - dead-end-map-of-killed-levers
  - retro-prediction-ledger-assumption-citations
  - independent-critics-before-code
  - lab-to-engine-transfer-pitfalls
  - teacher-forced-ab-decode-timing
  - predictive-expert-prefetch
  - expert-deferral-one-layer-late
  - speed-of-light-ceiling-audit
  - per-weight-instruction-budget
  - perturbation-slope-binding-resource
  - env-toggled-per-phase-engine-profiler
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: Measured 412 / 496 MB DRAM per token (no deferral / DEFER=3); explained the DSX_PREFETCH
      loss (33.1 -> 25.3 / 22.2 tok/s) against the budget; ranked 12 levers by predicted ms with
      kill lines; killed DSX_DEFER=2 on KL and parked engram E2 at +0.49% under a 0.5% line
  - project: volta
    status: default
    date: 2026-10-23
    result: Routing-chain fusion predicted ~12 us, measured 6.3 us (passed the 5 us line);
      attention-chain fusion 3 us in the lab (below the 5 us line) but 0.29 ms/step in the engine
      (11.34 -> 11.05 ms); LL quad sums predicted ~1.5-2 us, measured 2.65 us
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: Every Mechanism Lab proposal carried measured-now, floor, mechanism, prediction, confirming
      measurement and kill line; structural builds required a full-call budget and reproduction of
      past wins and failures
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: Registered bars killed router004642 (-8.448 / -24.880 us vs a >= 3 us bar), K-split, QKV
      prefetch and AE transport without scored runs; normalization fusion parked after regressing
      every load (wall geomean stack/control 1.0487)
lineage:
  origin: Original to the project's projects. the project team asked for a post-mortem after
    DSX_PREFETCH looked good on idle utilization and lost 25-45%, and asked for 'an accurate model
    of the ISA, hardware, parallelism and caches ... without guessing'; the Supervisor session
    turned it into a standing rule (LESSONS 4/6). the project's Volta directive ('revert to first
    principles ... perform timing analysis, read manuals, ISAs, research papers') and the Mechanism
    Lab brief applied the same contract elsewhere.
  credit:
    - the project team
    - DSX Dev 1
    - DSX Dev 4
    - the project team Supervisor session
    - Volta Main
    - Mechanism Lab (Codex analysts and judge)
    - Muse serving team
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2504.11651
    - https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
---

## What it does

Optimization work goes wrong in a predictable way: an idea looks promising from one metric (an idle link, a low
utilization number, a component microbenchmark), gets built, and loses in the full system. dsx's DSX_PREFETCH was the
case that started this rule: copying predicted CPU experts into GPU0 used a link that sat ~90% idle, and decode got
25-45% slower.

The method replaces guessing with a written budget and three numbers per idea. First measure where one token's time
and bytes go, per resource. Then, for each candidate lever, derive a predicted gain from that budget, name the
cheapest measurement that would confirm it, and set a kill line: the result that stops the work. Any gain nobody has
measured counts as zero. Results, including misses, go back into the budget doc so the next prediction is better.

## How it works

**1. Measure the inputs (dsx, the test machine, T16 IQ4_NL build, 3,000-token prompt, 600 decode tokens, greedy).**

| Quantity | No deferral | DSX_DEFER=3 (production) | Source |
|---|---:|---:|---|
| Token time | 30.8 ms (32.5 tok/s) | 27.9 ms (35.9 tok/s) | DSX_EVPROF |
| DRAM read | 13.4 GB/s = 412 MB/token | 17.8 GB/s = 496 MB/token | `perf` uncore_imc data_read, last 12 s |
| CPU share of picks | 19.9% (~48/token) | 22.4% | gen |
| CPU worker forward | 11.15 ms/token | 5.29 immediate + ~7.8 deferred | EVPROF |
| DRAM read rate while the CPU computes | ~37 GB/s | ~37 GB/s | uncore |
| RAM read ceiling, 14 threads | 42.4 GB/s | | cpubench |

DRAM bytes per token come from the free-running uncore IMC counters (`perf stat -e
uncore_imc_free_running/data_read/`), divided by tokens per second. GPU0 time per stage comes from DSX_EVPROF, an
env-toggled profiler with CUDA events around each stage: attention segment 13.09 / 13.41 ms (engram 1.12, hc + norm
0.80, q 3.23, kv 0.54, compress + indexer 0.69, sparse_attn 1.08, o 4.74, hc post/pre 0.89), router 0.77, publish +
GPU0 experts 3.08 / 3.33, shared expert 2.54, wait for CPU 8.01 / 4.34, wait for GPU1 0.56, combine 0.30 + 0.16, and
~2.3 ms outside the layers.

**2. Budget per resource and find what binds.** For each resource: capacity, use per token, idle time, and when it is
idle. In production GPU0 binds (~21.2 ms busy in the layers + ~2.4 outside, ceiling ~42 tok/s even with zero CPU
wait); without deferral the CPU binds (8.0 ms of wait). The CPU's bytes alone need 496 MB / 42.4 GB/s = 11.7 ms,
hidden under GPU0 if overlapped. The GPU0 link is ~90% idle, but every byte it moves from the RAM arena is also a DRAM
read.

**3. Write the critical path.** One layer: attention (0.335 ms) -> router -> publish -> [GPU0 experts + shared expert,
0.148 ms] in parallel with [CPU immediate picks ~0.235 ms per expert] -> wait -> combine. Consequences: attention,
router and combine count one for one; a stage that overlaps the CPU only shortens the token on layers with no
immediate CPU pick (probability ~0.78^3 = 0.47), so count roughly half of any saving there.

**4. Per lever: prediction, confirming measurement, kill line.** Examples from budget-102 section 5:

| Lever | Predicted gain | Confirming measurement | Kill line |
|---|---|---|---|
| q_b / o_b weights below Q8_0 (8.0 ms of critical path at 84% of bandwidth) | -25% bytes = ~2.0 ms (7%) | decode eval KL / top-1, then EVPROF q + o | KL up > 0.005 over 0.2082, or q + o < 1.5 ms faster |
| DSX_DEFER=2 | wait 4.34 -> ~3.0 ms: ~1.3 ms (~5%) | interleaved A/B, 2 rounds, plus decode eval | < 2% faster in both rounds, or KL up > 0.01 |
| Engram rows fetched at token start | up to ~1.1 ms (4%) | nsys of the engram stage | engram kernels' own time >= 80% of the stage |
| hc / norm / rope small-kernel fusion | 0.5-1.0 ms | nsys gaps and redundant reads | < 0.4 ms to remove |
| GPU0 expert chain (120 GEMVs at ~45% of bandwidth) | ~0.6 ms on the token (half, by overlap) | EVPROF stages 2 and 4 | stage 4's wait grows by the same amount |
| Split q_b / o_b across GPU0 and GPU1 | 40 x (100 - 2R) us minus ~0.9 ms CPU wait: at R ~ 90 us, -4.1 ms (loses); break-even R ~ 39 us | measure round trip R over the x4 link | R >= 40 us |

**5. Book outcomes, hits and misses.** Section 8 of the doc records each lever's state (done, killed, pending a
window with the exact script, waiting on the project team).

The same contract in other projects:

- **Volta (V100 lab).** Each lab report opens with a node table (grid, engine time, bytes, floor and what bounds
  it), then Prediction, Confirming measurement and Kill criterion written before measuring (e.g. < 5 us saved per
  layer at t = 1). Labs build against snapshots of the engine's `volta.cuh` so outputs compare bit for bit, run on a
  dedicated GPU under `flock [local path]`, record two runs, and append misses with the reason.
- **Mechanism Lab (Muse, Codex analysts).** A proposal must state: target; measured now with its source ("never
  invent a number"); a first-principles floor (bytes / bandwidth, FLOPs / peak, launches x launch cost, Little's-law
  bytes in flight); the mechanism from ncu / SASS / traces, or else the proposal is the measurement; the idea and why
  it relieves that limit; the prediction derived from those; the cheapest confirming measurement and a kill line; a
  rule check. Ideas under 3% are bundled per owner. A judge agent approves or rejects before workers build.
- **Muse structural review.** Before a structural build: a full-call budget with bytes, precision, issue, latency,
  occupancy, launch and inter-stage contention terms; reproduce relevant historical wins and failures; name the
  missing term; one discriminating measurement and a numeric kill line. Do not extrapolate standalone floors through
  the layer without charging routing, SM and HBM contention. Claims about leaders' architectures need code evidence.
- **Muse serving (8-GPU track).** Every new design states a registered saving bar (">= 3 us per layer", "0.15 ms per
  call", "8 ms per chunk") and a whole-machine net-win price (active weight-streaming SMs, sustainable per-SM
  bandwidth, load balance, extra traffic, registers / shared memory / occupancy) before implementation. One named
  owner reads a result. Component savings are not additive: after each landing, matched native quick walls at 1 / 4
  / 16 / 32 users.
- **dsx stop rule (the project team, 2026-10-21).** For each slow path, state the hardware bound in numbers and stop when within
  reach: "If you fully understand the reasons behind a performance degradation and are certain you can't make it
  faster, drop the work and tell me exactly where you can't gain more."

## Why it fits the hardware and the model

The dsx box is a hybrid where one resource's gain is another's loss: the CPU's expert reads and PCIe copies from the
RAM arena share the same ~42 GB/s of DRAM, GPU1 sits idle ~31 ms of a ~35 ms token, and half the GPU0 stages overlap
CPU work. In that setting utilization numbers point the wrong way, and only a budget with the overlap written down
predicts correctly. The Muse kernels were tuned to within a few percent of their structure, where most ideas are
worth under 1% and one scored run is +-1.5%; a written bar is the only way to stop spending scored runs on noise.

## Results

**DSX_PREFETCH against the budget (negative result).** Copying layer L+1's predicted CPU experts into GPU0 slowed decode
in every configuration: no deferral 33.1 -> 25.3 / 22.2 tok/s at 1 / 2 copies per layer, DEFER=3 37.4 -> 28.3 / 20.7.
Quality was unchanged (KL 0.2048 vs 0.2082). The budget explains it: one copy per layer adds ~35 x 8.5 = ~300 MB per
token of DRAM reads (about half wasted on predictions not picked) to a 412-496 MB budget already read at ~37 GB/s
whenever the CPU runs, so each remaining CPU expert ran ~20% slower (~32% with deferral); 300 MB at ~23 GB/s is ~13 ms
of link time, the whole attention segment; and the repack and copy kernels took SMs from attention. The literature
agrees at batch 1 with a CPU that computes experts (KTransformers, Fiddler, Pre-gated MoE, MoE-Infinity, ProMoE,
HOBBIT, AdapMoE), though none models the DRAM contention this setup hits.

**dsx lever outcomes at the 2026-10-23 pause.**

| Lever | Outcome |
|---|---|
| DSX_DEFER=2 | killed: decode eval KL defer 3 0.2370, 2 0.2600, 1 0.3062 vs none ~0.208. An earlier +2.2% speed reading came from free-running gen, not valid for numeric changes |
| Engram wkv as FP8 (E1) | +1.6% tok/s (28.99 -> 29.48) but KL 0.139519 -> 0.141207, traced to gemv_fp8b32's summation order; fixed variant gives 0 of 25,600 outputs differing in any bit, 104 vs 198 us on the 5090; pending one the test machine window |
| Persistent engram gather (E2) | join wait 0.77 ms -> 0, +0.49% over E1, under the 0.5% kill line: parked |
| T16 decode GEMV | 5090 layer call 95.4 -> 54.2 us; decode gain predicted +0-2% because GPU0 waits ~4.3 ms on the CPU under DEFER=3 |
| q / o split onto GPU1 | not proposed: break-even round trip ~39 us vs an estimated 80-110 us |
| DSX_PREFETCH | killed (above) |
| gpu-unlock (section 6, the tested revision) | budgeted as a prefill / server-turn lever only: FP32-accumulate HMMA time on GPU0 is 1.43 s of 3.67 s in a 3,000-token prefill (0.38 s with the link idle), bounded at 1.5x / 2x; decode unaffected, since only sparse_attn_tc* use HMMA.F32 and experts are int8 IMMA |

The same budget-first rule was then written into the AMD MI325X runner's notes (amd/RUNNER.md "Next items: budgets"):
every item carries a budget, and no format change was proposed there because none passed it.

An earlier ranked menu for single-stream 2x3090 decode (DSX Dev 1, 2026-10-20, estimates only, not built) used the same
reasoning: GPU1 idle ~31 ms of a 35 ms token (copy-in 1.2 ms, compute 2.5 ms, copy-out 0.6 ms) means only more work per
step uses it; a 2-token step cost 55 ms vs 35 ms for one. Estimates: prompt-lookup drafts +20-40% on code and agent
text, batching 2-3 streams +25% / +45% total, a faster memory-bound 6-bit dense kernel +5-8% (cut ~2-3 ms and free
~2 GB for ~200 more cached experts), late layers' dense weights moved to GPU1 ~+5% (uncertain), CUDA graphs +7-9%
(KTransformers measured 1.23x), BIOS DDR4 timings (tRFC, maybe DDR4-3466) +5-8%, a routing-bias fast mode +14% for -2
points top-1, tensor parallel ~0-10%, and skipping or pruning the weakest CPU expert +8-12% (inexact). The same
analysis ruled out moving whole dense layers to GPU1: layers still run in sequence, so the work only moves.

A later pass of the dsx budget (Dev 4 with the Supervisor rule, 2026-10-22) ranked the next levers in ms: q_b / o_b
below Q8_0 ~2.0 ms; DSX_DEFER=2 ~1.3 ms; the engram stage up to 1.1 ms (FP8 key/value storage and no per-token thread
spawns, ~0.75 ms); hc / norm fusion 0.5-1.0 ms; and the CPU expert forward, which read only ~31 GB/s on small calls
(about 1.3 per layer) because of thread wake and barrier overhead against 36.5 GB/s in cpubench, worth 2.5-3 ms if
fixed. With deferral GPU0 work (~20.6 ms) dominated and the CPU wait was 4.3 ms; DRAM read ran 13.4 GB/s without
deferral and 17.8 with it.

**Volta lab predictions vs measurements (V100).**

| Lab | Prediction | Kill line | Measured | Verdict |
|---|---|---|---|---|
| Routing-chain fusion (4 nodes, ~23 us serial at t = 1) | ~12 us saved per layer | < 5 us | 12.5 -> 6.2 us, 6.3 saved | kept; the lab's 4-node chain cost less than the engine's. In the engine (vroute_hp), one HP session's pass was 11.06 ms with it off vs 10.66 ms with it and the LL quad exchange on (base 11.12 ms), so it saved ~0.4 ms per pass on its own |
| Attention-chain fusion (5 nodes -> 2) | ~13 us fused, saving ~15-20 us per layer in the engine | < 5 us in the lab | lab 3.2 / 3.0 us saved at t = 1 / 2 | below the line in the lab; in the engine 0.29 ms per step saved at t = 1 (11.34 -> 11.05 ms, ~7 us per layer x 40), engine the tested revision per the report |
| LL quad sums | ~1.5-2 us per exchange | < 2 us | 2.65 us (7.44 -> 4.80 us) | kept |

**Muse.** The serving team's registered bars killed dozens of late-campaign items without scored runs, e.g. router004642
(passed numerics, top-8, replay and counter gates; complete paired savings -8.448 / -24.880 us at 16 / 32 rows, i.e. a
loss, against a >= 3 us bar). A normalization fusion kept a paired component saving of 0.046688 ms per layer and still
regressed every load once stacked (native walls 11.66 -> 12.86 s at 1 user, 117.22 -> 121.17 s at 32; geomean
stack/control 1.0487) and was parked. A strategist's lever pricing for the kernel boards found most data-property ideas
did not pay: an 11-bit fixed code for the judge's BF16 weights (10.46 bits of entropy per weight; DFloat11 measures
10.81-11.12 on real models; an 11-bit code with 1.4% exceptions averages ~11.45 bits) would give ~+2.5% on the judge
weights and ~0 on real ones, NVFP4 codes looked near-random, MoE time barely depended on bytes (+25% bytes cost 2-6%)
and 0.1 us of fixed cost per shape was ~1% of the BF16 board. Scheduling levers ranked first (all estimates): fuse MoE
GEMM1 + GEMM2 per I-slice at T <= 32 with a last-arriver finalize (+3-5% MoE); a dynamic tail on weight streams
(+1-3% BF16); fold the router's hi+lo rows into the coded pooler; wider token groups for hot experts (at bs256,
32-token groups make 29.5 groups decode weights for 24.8 experts, ~19% extra decode); a cluster DSMEM merge for small
attention; and the m1 GEMV at the 1.98 GHz boost clock rather than 1.80. The remaining Hopper features (multicast,
setmaxnreg, 16-CTA clusters, green contexts, conditional nodes) were each priced under ~1%.

## Tradeoffs and pitfalls

- Lab kill lines can drop real wins. Node-count fusions saved about twice as much in the Volta engine as in the lab,
  because the engine pays more per graph node (~1.9x per-kernel gap); the 5 us lab line would have killed a 7 us
  engine win. Set kill lines for fusions in the engine, or scale for the known gap.
- Component wins are not additive. Muse's normalization fusion and many others saved microseconds alone and lost in
  the stack; re-measure the whole system after each landing.
- **Discount predictions by where the idea came from (Muse LESSONS 37).** On the decode_layer board, Dev A's own
  overlap and PDL ideas (such as o with PDL at <= 8 tokens and weight loads issued before the PDL wait)
  realized a median 17% of their predicted gain, while ports of kernels already proven on another board (Dev B's
  evict-first hint and MoE tiles, Codex's attention v23) realized 89%. The Supervisor added it as LESSONS 37 with Dev
  A's caveat: a ported kernel that shares the GPU with concurrent work should be priced like the overlap ideas (the
  bf16 board's faster pooler was slower in the layer because it starved the router running beside it). Dev D later
  applied the x0.17 discount to own-mechanism prefill fusions (+5-8% undiscounted -> about +1-1.5% expected) and x0.5
  to a published technique.
- **Know the noise of one comparison job.** Dev C's A/A on the Muse fast path read about 0.5% with a CI that excluded
  1 on an identical source, so deltas under ~0.5% need a repeat before they count.
- Free-running greedy decode A/Bs drift into different text and different CPU pick shares (24.7% vs 15.5% in one dsx
  pair); use teacher-forced decode on identical tokens for speed A/Bs of numeric changes.
- Instrumentation costs time: the EVPROF token was 27.9 ms against 26.8 ms uninstrumented. Apply gains in ms to the
  production token.
- Thermal and power state invalidate cross-time comparisons: the CPU at 96-97 C during decode evals tripped the
  watchdog (use 8 threads and cool-downs), and power-limit changes mid-session change every rate.
- Equal additive dirty-flush overhead does not preserve A/B ratios; debug timestamp arrays must be cleared per call
  (stale suffix); stale-object builds need provenance guards; a wait loop's instruction share is not exposed time
  (Mechanism Lab notes).
- Pinning CPU expert threads one per physical P-core (no hyperthread siblings) measured +3-6 GB/s in a RAM benchmark,
  a reminder that the budget's ceilings themselves need measuring under the real thread layout.
- Lever pricing must respect contest rules. The Muse strategist left gray areas unproposed: per-node autotuning in
  prepare(), persisting L2 access-policy windows across the flush, biasing routing ties, predicting routing from the
  generator, FP8 hi+lo activation splits and conditional graph nodes.
- Unmeasured gains book as zero, which can under-rank speculative structural ideas. The Muse structural review exists
  for that case: it allows a structural build if it names the missing term and one discriminating measurement.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](<https://arxiv.org/abs/2504.11651>)
- [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](<https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf>)

## Related techniques

- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Independent critic review before implementation](<./independent-critics-before-code.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<./perturbation-slope-binding-resource.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)

<!-- END GENERATED REFERENCES -->
