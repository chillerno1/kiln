---
id: local-judge-replica
name: Private local judge replica
category: methodology
secondary_categories:
  - serving-system
  - moe
summary: Rebuild the competition's judge locally (same worker, workloads, scorer, flush, seeds and
  gates), keep it out of the workers' reach, calibrate it against official scores, and rerun
  candidates on held-out seeds and router draws so gains are ranked without spending scarce official
  runs and are not specific to published inputs.
hardware:
  - H200 (sm_90a)
  - Nebius spot VMs muse-hj-1/2
  - 8xH200 rented nodes (Lium, Modal)
hardware_features:
  - L2 flush between replays
  - memory placement sensitivity
model_features:
  - MoE routing drawn from a judge-side router_seed
  - speculative decoding with DFlash2 drafter (serving)
models:
  - Muse Spark challenge model (kernel boards decode_layer, prefill_layer, MoE, BF16 projections,
    attention)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (serving)
bottleneck: other
related:
  - judge-faithful-timing-replica
  - judge-contract-model
  - box-vs-judge-hardware-parity
  - memory-placement-timing-noise
  - aa-calibrated-keep-rule
  - verifier-gated-agent-hill-climb-harness
  - agent-coding-gauntlet-e2e
  - l2-cold-weight-rotation-benchmarks
  - server-reuse-persistent-jit-caches
  - ledger-audit-against-receipts
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-30
    result: A/A within +-0.25% in 5 of 6 runs after re-placement; decoder local 2.2266 vs official
      2.2257 for one file; one file predicted 2.246, scored 2.249; MoE predicted 2.447, scored 2.442
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "Held-out seeds + router_seed 4242: prefill v43 1.5607 -> 1.6497 (x1.057), decode v69 1.9503
      -> 1.8867 (x0.967), MoE bundle3 2.1688 -> 2.1701"
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: Calibration within ~1% of official on stock; Lium and Modal boxes read stock 3-5% below the
      judge, so each box gets its own factor
lineage:
  origin: Original to the project's Muse kernel and serving teams. The kernel judge's design is in
    research/harness-choice-20261030.md; the serving gauntlet in serve/DESIGN.md. No outside source
    cited.
  credit:
    - the project team
    - Claude and Codex Muse teams
    - Dev C (replica.py)
  confidence: high
  source_urls: []
---

## What it does

In both Muse challenges (the kernel challenge and the later serving challenge) the official judge was the only number
that counted, it ran far fewer times than the team could build candidates, and local timings at first did not
predict its scores. The team rebuilt the judge locally, as faithfully as they could measure, and used it as the
single arbiter for what gets kept. Two properties make it work: workers (the Codex or Claude agents writing kernels)
can neither run nor change it, so they cannot overfit a self-run benchmark, and it is calibrated against official
scores, so a local number converts into a predicted official one.

A held-out variant reruns a candidate on fresh case seeds and a different router draw, because the final rankings
used medians of organizer reruns on held-out data.

## How it works

**Kernel judge (`hj/judge.py`, Oct 30).** It runs on a dedicated H200 box inside the judge's container image. For each
verdict it imports the candidate, the incumbent and SGLang's baseline into three `worker.py` child processes (the
official evaluator's worker), so each gets a fresh memory placement. It checks the board's tests and every scored
shape, then times all three with the worker's gate protocol, a 256 MB flush before each replay, and rotated child
order. Each source's board score is computed as the official geometric or weighted mean, and the candidate's gain
over the incumbent is reported with a bootstrap interval in `verdict.json`. `judge_inproc.py` does the same in one
process for weightless boards (attention), with each version built under its own extension tag, because the worker
gate deadlocked there. `judge_runs.sh` runs N independent judge processes back to back, each with fresh children and
the next recovered router draw.

Two fixes made it match the official judge:

- **Re-place each child's state 4 times per shape from 16 copies.** One placement per shape moved a single shape by
  +-2% in A/A runs, because physical placement changes L2-slice and DRAM-channel mapping (see
  [memory-placement-timing-noise](<./memory-placement-timing-noise.md>)).
- **Use the judge's own router draws.** `fields/<board>.json` holds the per-run `router_seed` draws recovered from
  official runs (three for the decoder layer). Without them the local judge timed a different routing.

**Keep rule on top of the judge.** A candidate becomes the incumbent only after a static gate (source under 1,000,000
bytes, no `exec`/`eval` of encoded code, guarded patterns no more frequent than in all incumbents together), a speed
test (median of 3 judge runs beats 1 + floor and every run shows a gain; otherwise 3 more and 5 of 6 must gain), a
confirmation (3 fresh runs, median above 1 + floor/2), a cold-prepare test (compiles from empty caches in at most 270
s on the team's box, which is about 7% slower than the judge's 300 s limit) and an A/A stability test (every run of the
candidate against a copy of itself within +-1%). Floors come from A/A runs: BF16 0.5%, decoder layer 0.3%, MoE 0.3%,
attention 0.34%.

**Held-out robustness (`exp/heldout_judge.py`, Oct 26).** Three arms: the published case seeds (1001-1010), fresh
seeds (+7919), and fresh seeds plus `router_seed` 4242. Compare factors like for like against the same-seed local run,
since the local judge read about 4% under official on prefill at the time.

**Serving gauntlet (Nov 12).** The serving judge scores throughput per GPU at stock SGLang's per-user speed, read off a
frontier by interpolation and combined as a geometric mean over 1, 4, 16 and 32 users, with quality, TTFT and memory
gates. The team's `gauntlet.sh` replays the same OpenHands replay workloads: content, shape and held-out conversation sets (13
turns, a 74K-token first turn, 753 new tokens and 220 output tokens per turn). `final_check.py` computes the frontier
ratio and the gates; it implements both linear and log-log interpolation until a scored run showed which the judge
uses. `replica.py --stock-judge` calibrates each box with its own stock ladder against official records. A patch
climbs six stages, each costlier: static gate (`gate.py`: diff only under `python/sglang/`, never
`srt/model_loader/`, under 400 KB), kernel bench on a 1xH200 VM, a 20-30 minute screen on an 8xH200 node, a 35-55
minute full gauntlet, an official check (about 3 a day) and a scored run (about 1 a day). Local gates are tighter
than the judge's (TTFT at most 1.8x stock's against a 2x limit; memory at most 1.5 GB over stock's peak against 2 GB)
to absorb node variance.

## Why it fits the hardware and the model

H200 timing of small kernels is sensitive to memory placement and L2 state, so a judge replica that does not
re-place state and flush the same way reads different numbers. MoE boards depend on routing, which the judge drew
from its own seed per run; timing the wrong routing changes expert loads and therefore the score. In serving, each
rented node measures stock differently, so a fixed conversion factor per box is required.

## Results

| Check | Measured |
|---|---|
| Re-placement (kernel judge) | 5 of 6 A/A runs within +-0.25% |
| Router draws, decoder layer | local 2.2266 vs official 2.2257 for the same file; one file predicted 2.246, scored 2.249 |
| MoE board | local reads about 1.4% above official; predicted 2.447, scored 2.442 |
| BF16 route pinning | unpinned files scattered +-4-7% per shape between official and local; the first stable file (A/A within +-0.6%, cold prepare 72 s) scored 1.581, as predicted |
| Official run-to-run noise | about +-1.5% per run; gains under about 1% are a coin flip per submission |
| Serving calibration | within about 1% of official on stock; Lium node and Modal containers read stock 3-5% below the judge |

Held-out robustness (local judge, H200):

| Entry | Same seeds | Fresh seeds (+7919) | Fresh seeds + router_seed 4242 |
|---|---|---|---|
| prefill v43 | 1.5607 | 1.5690 (x1.005) | 1.6497 (x1.057) |
| decode v69 | 1.9503 | 1.9554 (x1.003) | 1.8867 (x0.967) |
| MoE bundle3 | 2.1688 | 2.1701 (x1.001) | n/a (routing comes from the input seed) |

Prefill v43 scored 1.6291 officially. Its per-shape speedups on fresh seeds stayed within +-1.7% of the published
seeds'; under the other router, SGLang slowed more than v43 did. Decode v69 dropped 3.3% under router_seed 4242, in
verify 16/32, because its cost follows rows per expert in 32-row groups. That gave a lever: use larger token groups
when mean rows per expert exceed about 16 at M >= 128.

## Tradeoffs and pitfalls

- The official judge's private parent (`eval.py`) was not available. The flush size, seeds and pads were copied from
  the kit's `kit/fast/gpu_adapter.py` as assumptions, so the replica is only as good as those guesses plus the
  measured calibration.
- Attention timing in-process (`judge_inproc.py`) is not the official worker's measurement; treat its factor
  separately.
- The judge box must stay out of the workers' reach. A self-run benchmark lets an agent optimize the benchmark.
- A file that picks routes by timing in `prepare()` fails the A/A stability test by design: autotuning on allocation
  luck is not a gain.
- Server start dominated serving validation containers (677 s cold per job). Reusing servers per (patch, flags) and
  keeping JIT caches cut it to 409 s on Modal and 284 s on the Lium node; group a build's quality, latency and
  teacher-forced checks on one server in the same order for every arm.
- A 32-user judge check should only be compared with another 32-user check: eplb's one-shot rebalance pauses serving
  for 1.06 s, and a 32u-only check pays it inside 32u.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<./agent-coding-gauntlet-e2e.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Server reuse per build and persistent JIT caches in validation](<./server-reuse-persistent-jit-caches.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)

<!-- END GENERATED REFERENCES -->
