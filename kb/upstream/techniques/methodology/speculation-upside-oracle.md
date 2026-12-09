---
id: speculation-upside-oracle
name: Speculative-decoding upside oracles before building a drafter
category: methodology
secondary_categories:
  - speculative
summary: Before porting or training a drafter, bound what speculation could gain with cheap oracles
  - verify throughput with every draft force-accepted, causal prompt-lookup replay over logged
  traffic priced with measured verify costs, and a lattice-ceiling replay of tree verifies - and
  only build when the bound clears the cost.
hardware:
  - 2x RTX 3090 (24.6 + 3.3 GB/s host links, 230 W caps) + i7-12700K + 128 GB DDR4
  - 8x H200 SXM
hardware_features: []
model_features:
  - MoE 384 routed experts top-6 with CPU-resident experts
  - DFlash block drafter top-k lattice
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2
bottleneck: other
related:
  - prompt-lookup-ngram-drafting
  - dflash-block-diffusion-drafter
  - token-tree-verification
  - speculative-benchmark-normalization
  - cost-model-per-step-draft-length
  - reanchor-drafts-from-rejected-rows
  - rejected-drafter-alternatives-survey
  - exact-spec-batch-invariant-verify
projects:
  - project: dsx
    status: experimental
    date: 2026-10-25
    result: "forced-accept width 8: 51.53 vs 40.70 TPS scalar (needs > 6.32 committed tokens per ~155 ms
      round to win); real temperature-1 lookup lost (26.92-33.53 vs 35.93 TPS); DCOCO not ported, no
      drafter built"
  - project: dsx
    status: rejected
    date: 2026-10-24
    result: causal lookup replay on the successful task predicted only +0.35% (width 4, suffix 16); GPU
      drafter not built
  - project: dsx
    status: experimental
    date: 2026-10-24
    result: "2,031-token cube prompt, 128 fixed IDs, rank-3 deferral: cold static placement step 34.41
      vs perfect verify-4 36.61 / verify-8 42.52 tok/s; matched warm frozen placement 44.32 vs 53.36
      / 60.12; zero-cost break-even acceptance 87.7% (width 4) and 91.1% (width 8) warm, 95.9% /
      93.8% cold"
  - project: muse-serving
    status: planned
    date: 2026-11-16
    result: "unmeasured; kill line: stop if the ceiling is < 1.15x tree16 tokens per verify"
lineage:
  origin: Forced-accept and causal-replay oracles original to the dsx Codex sessions; prompt-lookup
    decoding itself is apoorvumang's; the lattice ceiling adapts DForkTree's re-anchoring oracle
    (arXiv 2611.12356); DCOCO (two-delta) was the drafter under consideration
  credit:
    - the project team
    - dsx Codex sessions
    - apoorvumang (prompt lookup decoding)
    - DForkTree authors (Perseus037)
    - DCOCO authors (two-delta)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2611.12356
    - https://arxiv.org/html/2610.12570v1
    - https://github.com/Perseus037/DForkTree
    - https://github.com/apoorvumang/prompt-lookup-decoding
    - https://github.com/two-delta/DCOCO
---

## What it does

A drafter is expensive to build: port or train it, wire rollback, place its weights, test exactness. Its payoff is
(tokens accepted per round) x (scalar step time) minus (verify cost + draft cost). Each oracle below measures or
bounds one factor of that product without a drafter, so the decision "build it or not" can be made from numbers.

- **Forced-accept verify throughput** measures the target side: how fast the engine can verify a block of k tokens if
  every proposed token were accepted. This is an upper bound on any drafter's gain on that target, and it yields the
  break-even acceptance per round.
- **Causal lookup replay** measures the draft side for the cheapest drafter (copy from context): replay logged
  generations, propose only from tokens already seen, count how many future tokens would have matched, and price
  them with measured verify and scalar step costs.
- **Lattice ceiling** bounds re-scoring ideas for an existing tree verifier: on saved captures, accept the longest
  greedy prefix whose every token appears in its slot's top-16, which no scoring change to that tree can beat.

## How it works

**Forced-accept (dsx, `spec-bench` on `codex/t16-speculative`).** Each arm consumes the same 64 continuation tokens
after a 3,000-token code prompt; two rounds alternate the arm order. TPS = total tokens / total elapsed time. Scalar
`step` is width 0; verify widths 1/2/4/8 count the consumed anchor plus draft positions. Timing includes output
readback and the `keep` (commit), excludes restoring the initial snapshot. Every proposed token is accepted, so the
number excludes draft cost and rejection losses. From the width-8 round time and the scalar rate, compute the
committed tokens per round needed to break even, with zero draft cost and with an assumed draft budget.

**Causal lookup replay (dsx gauntlet, `bench/geometry/analyze-lookup.py`).** An opt-in `DSX_LOOKUP_AUDIT=1` diagnostic
observes causal copy proposals during ordinary serial decoding without changing sampling or running verification
(about 8 us/token). Offline, the replay sweeps widths 4/8 and suffix lengths 8/12/16/24/32 over the saved
trajectories; width 4, suffix 8 reproduces every live attempt, completed block, matched-prefix histogram and token
count exactly, which validates the replay. Each proposal uses only tokens already present in the prompt and processed
output, and an unfinished proposal counts as not accepted. A conditional cost model combines the matched lengths with
historical warm verifier costs from the 2026-10-24 the test machine receipts (serial step 22.56 ms, verify cycle 74.97 ms) and
assumes zero drafting, communication, rollback and displaced-expert costs, excluding prefill and tools. That makes it
a generous estimate for this drafter. The README is explicit that these are conditional estimates, not measured
acceptance, delivered speedups, or upper bounds for another drafter, cache policy or verifier.

**Lattice ceiling (Muse serving, planned).** On saved DFlash captures, walk each verify boundary and accept the longest
prefix of the greedy output whose every token is in that slot selector's top-16, capped at 15 drafts. Compare with the
current tree16 verify (5.0-8.0 tokens per verify; hard bound 16). DForkTree reports the true token in the top-16 for
98% of spine nodes but about 75% after a fork, which is why a ceiling well below 16 is expected. Kill rule: if the
ceiling is under 1.15x tree16, no scoring change (PMI, a lookup branch, calibration) is worth patch bytes.

## Why it fits the hardware and the model

On the dsx desktop, decode is limited by CPU-resident experts (about 15 ms/token of CPU expert time) and a 3.3 GB/s
link to GPU1. A verify block of 8 tokens reuses some expert work (CPU expert busy time falls from 15.35 to 11.56
ms/token at width 8) but still pays the union of experts the block selects, so a block costs far more than one step:
about 155 ms for 8 tokens against 24.6 ms for one. Speculation only pays if acceptance is high, which is exactly what
the oracle quantifies. On Muse, the 16-token DFlash tree already accepts 5-8 tokens per verify, so the remaining
question is headroom above it, which the lattice bound answers on CPU from captures.

## Results

**dsx forced-accept (2x RTX 3090, 230 W caps, CPU PL1 125 W, 262,144 context, fixed expert placement):**

| Path | Deferral rank 3 | No deferral |
|---|---:|---:|
| Scalar decode | 40.70 TPS | 33.57 TPS |
| Verify 1 | 34.69 | 29.24 |
| Verify 2 | 38.18 | 38.08 |
| Verify 4 | 45.08 | 45.23 |
| Verify 8 | 51.53 | 51.42 |

Width 8 reaches 1.27x the scalar target before drafting. Its round costs about 155 ms, so at 40.70 TPS it needs more
than 6.32 committed tokens per round with zero draft cost, or 6.73 with an assumed 10 ms draft.

**dsx correctness window (2026-10-24, `oracle-bench`, branch `codex/dsx-correctness`).** A second fixture, the
original cube agent's 2,031-token prompt with 131,072 context, 14 CPU workers, 125 W CPU and 230 W GPU caps, ran one
128-token greedy continuation with deferral off and then fed those exact IDs to every arm, two rounds in reversed
path order. The forced-accept verifier includes the rewindable snapshot and commit cost but no draft model.

| Path | Deferral off, tok/s | Rank 3, tok/s |
|---|---:|---:|
| Ordinary step | 27.80 | 34.41 |
| Verify 1 | 24.73 | 30.84 |
| Verify 2 | 30.99 | 30.95 |
| Verify 4 | 36.60 | 36.61 |
| Verify 8 | 42.53 | 42.52 |

Under rank-3 deferral, perfect width 4 has only 6.4% headroom and width 8 has 23.6%; with a constant conditional
acceptance model they break even only above 95.9% and 93.8% acceptance before drafting costs, and widths 2-3 never do.
The same window added a **warm-cache oracle** (`--warm-cache-oracle`): warm the adaptive expert cache on the exact
continuation, flush pending swaps, freeze placement, regenerate the serial reference, then time all arms. That gave
44.32 tok/s ordinary, 53.36 at perfect width 4 and 60.12 at width 8 (CPU pick share 15.7%). Even there, at 90%
conditional acceptance width 8 already loses to ordinary decode and width 4 has 2.63 ms per cycle for all drafting,
communication and lost residency; zero-cost break-even acceptance is 87.7% (width 4) and 91.1% (width 8). The report
labels the warm number future-informed and says not to book it as production throughput. A capacity probe in the
same window moved GPU1 experts to RAM (23.3 -> 19.0 -> 17.0 GB on GPU1): ordinary decode 34.41 -> 32.98 -> 32.35, perfect
verify 8 42.52 -> 40.28 -> 39.25 tok/s, CPU pick share 38.8% -> 42.3% -> 44.0%, so freeing aux-GPU VRAM for a drafter
costs the target directly.

**dsx real temperature-1 lookup speculation** (3,060-token fixture, two seeds, 64 tokens per arm per seed, all
proposal, verify and rejection costs included):

| Max consumed block | Output TPS | Accepted / proposed |
|---|---:|---:|
| Scalar | 35.93 | - |
| 2 | 33.53 | 14 / 23 |
| 4 | 31.58 | 29 / 60 |
| 8 | 26.92 | 28 / 103 |

**dsx causal replay (2026-10-24).** On the successful no-deferral task the best configuration (width 4, suffix 16)
predicted a 0.35% decode gain; suffix 8 predicted a small loss (-0.15%). Failed, repetitive repair traces predicted up
to 2.17-4.64%, which does not help since those tasks failed anyway. Decision recorded in DECISIONS.md: do not implement
a GPU drafter based on idle utilization alone; measure causal acceptance and total added cost first.

**DCOCO decision.** Not ported or trained. Its released checkpoints target Qwen3-4B/8B, not DeepSeek-V4.1. The
README set a budget a future drafter must meet: at most 90 ms per eight-token verify, at most 10 ms drafting and at
least five committed tokens per round, which together give 50 TPS.

**Muse lattice ceiling:** planned, not run.

## Tradeoffs and pitfalls

- Forced-accept is a ceiling for the target only; it says nothing about the drafter's acceptance or latency.
- Block verify did not reproduce the scalar target: with deferral rank 3, width-8 verify changed the greedy top token
  on 6 of 64 forced positions, 5 of 64 without deferral. Batched arithmetic differs from scalar, so the lossless
  speculative-sampling theorem does not make the two implementations equivalent. `spec-bench --lookup` refuses
  scalar-path differences unless `--allow-path-differences` is given.
- Rollback integrity was checked separately: 33 paired rejected-suffix comparisons were bit-identical across two
  suffixes, covering every kept-prefix length at widths 2/4/8 and the following scalar step, including the 128-token
  sliding-window wrap. Do that before trusting any speculative timing.
- The replay's cost model assumes zero draft, communication and rollback cost; a negative or tiny result under those
  assumptions is decisive, a positive one is not.
- Do not mix fixture-specific rates: the lookup fixture's forced-accept width 8 gave 43.79 vs 34.18 scalar TPS, a
  different ratio from the first fixture.
- Repetitive or failed trajectories inflate copy acceptance; score the oracle on successful tasks.
- A cold static placement understates and a warm frozen placement overstates what speculation can deliver: the
  dsx correctness window measured 42.52 vs 60.12 tok/s at perfect width 8 for the two. Report both, and label the warm
  one as optimistic future-informed placement.
- Multi-position verify bypassed expert deferral, so with rank 3 configured the verify path did not keep the
  single-token execution semantics; verify changed 5 of 128 top-1 positions against the rank-3 serial reference
  (mean full-vocabulary KL about 0.0051) and 1 of 128 with deferral off (KL 0.0027 / 0.0024 at widths 4 / 8).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](<https://arxiv.org/abs/2611.12356>)
- [Contextual Correction of Parallel Drafts for Speculative Decoding](<https://arxiv.org/html/2610.12570v1>)
- [Perseus037/DForkTree](<https://github.com/Perseus037/DForkTree>)
- [apoorvumang/prompt-lookup-decoding](<https://github.com/apoorvumang/prompt-lookup-decoding>)
- [two-delta/DCOCO](<https://github.com/two-delta/DCOCO>)

## Related techniques

- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Token-tree verification over drafter top-k (DDTree)](<../speculative/token-tree-verification.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<../speculative/cost-model-per-step-draft-length.md>)
- [ReAnchor extra draft blocks from rejected verify rows](<../speculative/reanchor-drafts-from-rejected-rows.md>)
- [Layer-skip self-speculation, Medusa/Hydra, lookahead and REST (survey: not recommended)](<../speculative/rejected-drafter-alternatives-survey.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)

<!-- END GENERATED REFERENCES -->
