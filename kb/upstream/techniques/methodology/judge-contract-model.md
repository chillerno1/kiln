---
id: judge-contract-model
name: "Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks"
category: methodology
secondary_categories:
  - serving-system
summary: Write down exactly what the scorer times and allows (untimed prepare(), SOL = max(bytes,
  flops), cloned prepared state, canonical correctness checks, rerun-based final review) and move
  all permitted work outside the timed region while gating prototypes on the task's own checks.
hardware:
  - H200 (sm_90a)
hardware_features:
  - CUDA graphs
  - L2 cache (50 MB)
  - FP8 wgmma
  - TMA
model_features:
  - MoE NVFP4 experts
  - sliding-window + full gated attention
  - FP8 KV cache
  - FP32 router
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model kernel boards)
bottleneck: other
related:
  - judge-faithful-timing-replica
  - judge-clone-safe-prepared-state
  - speed-of-light-ceiling-audit
  - score-priced-per-shape-targets
  - contest-rules-gray-area-review
  - local-judge-replica
  - pin-prepare-time-autotune-choices
  - golden-reference-kernel-parity-gates
  - box-vs-judge-hardware-parity
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: per-board headroom tables (e.g. decode_layer sliding D1 SGLang 171.9 vs SOL 40.0 us; MoE D1
      77.4 vs 11.4 us); geomean ceiling ~4.38x vs leader 2.62x of 919 entries; prototype gating
      fixed after a run stopped on a stricter-than-judge equality check
lineage:
  origin: The rules and reference code are the OKC organizers' (Paradigm with Meta and Andromeda); the
    judge internals came from msaroufim/openkernelchallenge-audit; per-shape SOL tables were
    cross-checked against competitor docs (KingCobra52 TASK.md, ScrashOff judge-profile.txt,
    GiulianoIntelligence RESULTS.md). Writing it all into one contract model and the acceptance
    policy is the project's team's practice.
  credit:
    - Paradigm / Meta / Andromeda (OKC organizers)
    - msaroufim (Mark Saroufim)
    - Lurrobert
    - emeraldant
    - KingCobra52
    - ScrashOff
    - GiulianoIntelligence
    - the project's Muse kernel team
    - the project's Codex kernel team
  confidence: high
  source_urls:
    - https://github.com/msaroufim/openkernelchallenge-audit
    - https://openkernelchallenge.dev/llms.txt
    - https://openkernelchallenge.dev/rules
---

## What it does

Contest and benchmark scores reward whatever the scorer measures, and a team that guesses at the scorer wastes work
in two directions: optimizing things the judge never times, and paying in the timed region for work the rules let
you do for free. For the Muse Spark Open Kernel Challenge (OKC) on one H200, the project's teams wrote the judge's contract
down as a model: what is timed, how the floor (speed of light, SOL) is computed, what state the judge clones, which
correctness checks are canonical, and which levers the rules allow. Every board's headroom and every proposal was
then priced against that model.

## How it works

**What is timed.** Each case is a CUDA-graph replay of `kernel_fn`, after a ~300 us gate kernel queued ahead and a
read-only 256 MB L2 flush, so every call starts with cold L2. The judge subtracts a fixed cost measured as
`2*one - two` (one- and two-kernel graphs, ~4.06 us median). Scored time is first-kernel start to last-kernel end;
each extra graph node costs ~1.0-1.1 us, and same-stream gaps without PDL ~0.3 us. The score is a geometric mean of
weighted per-load speedups against SGLang's own kernel timed in the same run, from medians of order-swapped paired
ratios; the CI is about +-1.5%. Details and the harness copy are in [judge-faithful-timing-replica](<./judge-faithful-timing-replica.md>).

**What is free.** `prepare()` runs once, untimed, for up to 300 s, with the weights: any lossless repacking,
re-layout or compression is allowed there. The rules-reading pass ranked the allowed levers: (1) FP8 attention (the
rules let queries round to FP8 E4M3 with the FP8 cache; SOL charges attention at 989 TFLOP/s and FP8 wgmma is ~2x
BF16); (2) wgmma/TMA-native weight re-layout in `prepare()` (pre-swizzled tiles, scales next to codes, experts
grouped); (3) whole-layer fusion with PDL and persistent grouped GEMMs; (4) lossless compression of randn-generated
BF16 weights (25-30% fewer bytes); (5) cluster TMA multicast and L2 eviction hints within one call.

**What is forbidden.** No precision changes to weights (NVFP4 stays NVFP4, BF16 stays BF16 or smaller losslessly;
the FP32 router may run as BF16 hi + lo with FP32 accumulation), activations stay BF16 where SGLang keeps them BF16,
attention covers every key (no top-k, sparse or block skipping), no host syncs or value-dependent control flow
(graph-capturable), no work outside the timed calls beyond weight-only prepare, no cached or replayed outputs, no
L2 residency across calls, no clock or power changes, no seed or routing tuning. So "do not build": pre-expanded W4
weights, FP8/FP4 activations in GEMMs, folded norm weights, L2 persistence between calls.

**SOL.** From `reference.py`: `speed_of_light_ns = 1e9 * max(bytes_moved / 4.8 TB/s, flops / 989 TFLOP/s)`. Per
shape, the team tabulated SGLang time against SOL to size headroom, for example decode_layer sliding D1 171.9 vs
40.0 us up to full V32 1074.9 vs 267.2 us (context 80,000 +-7.5%), and MoE D1 77.4 vs 11.4 us up to V256 615 vs
109 us. Each (token, expert) pair streams ~28.3 MB of NVFP4. The MoE board's synthetic routing per bucket (routes,
distinct local experts) runs from 1: (3, 3) to 256: (600, 21). The geomean ceiling was ~4.38x while the leader sat
at 2.62x of 919 entries.

**State cloning.** The judge times cases on several copies of `prepare()`'s return value behind random pads; only
tensors inside plain dict/list/tuple are copied. The originals stay alive, so TMA descriptors built in `prepare()`
stay valid (they just keep pointing at the originals). See [judge-clone-safe-prepared-state](<./judge-clone-safe-prepared-state.md>).

**Canonical correctness.** Prototype harnesses call the task's unchanged `check_implementation` and
`check_routing` with their literal thresholds. The decode layer's `check_routing` accepts expert choices within
score, retention and local-load bounds, and `check_implementation` evaluates the output against each submission's
own accepted expert IDs, so different expert sets are not a failure. Stricter cross-arm equality (route IDs, expert
sets, output bits) is recorded as a diagnostic, never as a failure. Backend and source identity, real candidate
dispatch, fresh inputs, complete outputs and capture correctness stay required, and noise criteria are fixed before
results arrive.

**Final review.** Organizers rerun top entries several times, on scored and nearby shapes and held-out data, and
rank by the median of reruns. An entry much slower on nearby shapes gets a closer look, so don't overfit dispatch to
the exact scored shapes (dispatch by exact m, and keep nearby m sane).

## Why it fits the hardware and the model

The contract decides which hardware features are worth using. Because L2 is flushed per call and persistence is
banned, every call is HBM-bound from cold, so byte reduction and prologue latency dominate at small batch. Because
`prepare()` is free, any layout the hardware prefers (TMA boxes, wgmma swizzles, scale interleaving) costs nothing at
score time. Because the SOL charges FP8-eligible attention at the BF16 dense rate, FP8 attention can beat the floor's
own assumption.

## Results

The contract model was used to size every board's headroom and to reject levers before building (the "do not build"
list above). The acceptance policy fixed one concrete process failure: a Codex "seesaw" decode-layer run had stopped
on a stricter local equality rule without proving any incorrectness; under the policy its receipt stays, but it does
not count as a correctness failure. Peer data folded into the model, from the Guild forum: emeraldant's NVFP4 ->
BF16 decode costs ~8 integer ops + 4 HMUL2 per 8 weights, decode ALU and tensor-core work did not overlap even across
warp-specialized warpgroups, and HBM reached 4.49 TB/s with `cp.async.bulk` (>= 72 KB in flight per SM) vs
4.39-4.44 TB/s with LDG.128. emeraldant's own correctness gate ran in `prepare()` on fresh routings and odd batch
sizes, required bitwise repeatability, and demanded a 2% win over the incumbent.

## Tradeoffs and pitfalls

- The contract changes: the rules page was versioned (2026-10-22.1) and organizers ruled on gray areas over time;
  re-read before relying on an old reading.
- Prepare time is capped at 300 s and the judge's prepare ran 105-120 s where the box took 35 s; one scored run
  silently skipped an in-prepare bake (RS128) and scored 3361 instead of 3294. Check that prepare finished all its
  work.
- Growing prepare memory changes placement and timing (+3 MB scratch slowed unchanged kernels 2.43 us).
- Byte-identical resubmits return the cached result; they measure nothing. `okc check` likewise refused a second
  check of byte-identical content as "duplicate" (Dev 5, decode_layer v38, 2026-10-25), and the Supervisor ruled
  out editing a comment just to re-roll a lucky draw; Dev 5 submitted on the first check's CI lower bound (1.841,
  above the board's 1.8201) instead. The scored run came back at 1.8465, below the check's 1.869.
- The canonical checks accept outputs that differ bitwise from SGLang; a harness that demands bit equality rejects
  valid candidates.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [msaroufim/openkernelchallenge-audit](<https://github.com/msaroufim/openkernelchallenge-audit>)
- [openkernelchallenge.dev/llms.txt](<https://openkernelchallenge.dev/llms.txt>)
- [Muse Spark Open Kernel Challenge](<https://openkernelchallenge.dev/rules>)

## Related techniques

- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Clone-safe prepared state (__deepcopy__) for harness-copied kernel state](<./judge-clone-safe-prepared-state.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)

<!-- END GENERATED REFERENCES -->
