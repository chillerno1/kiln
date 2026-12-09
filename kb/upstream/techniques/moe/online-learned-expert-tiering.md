---
id: online-learned-expert-tiering
name: Online-learned expert tiering with persisted placement
category: moe
secondary_categories:
  - offload-memory
  - multi-gpu
  - serving-system
summary: A background thread learns per-expert usage from live traffic, times which tier the main
  GPU actually waits for with CUDA events, moves hot CPU experts onto fixed-set GPUs or exchanges
  experts between GPUs at run time without ever computing an expert twice, and saves the learned
  placement so the next start begins from it.
hardware:
  - RTX 3090 (main, adaptive) + CMP 170HX (aux, fixed)
  - 2x RTX 3090 (the test machine)
  - any CUDA GPUs + DDR4 host
hardware_features:
  - CUDA events for per-layer wait timing
  - side-stream expert copies
  - pinned prefetch slots
  - page cache
model_features:
  - MoE 384 routed + 1 shared per layer, top-6, 40 layers
  - workload-dependent expert hotness
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - multi-gpu-tiered-expert-placement
  - adaptive-gpu-expert-cache
  - expert-deferral-one-layer-late
  - overlapped-expert-cache-swap-timing
  - eplb-live-routing-placement-rebalance
  - background-page-cache-prewarm-mmapped-tables
  - miss-burst-adaptive-swap-budget
  - interleaved-paired-ab-order-swap
projects:
  - project: dsx
    status: default
    date: 2026-11-24
    result: "RTX 3090 + CMP 170HX, learned from about 82k tokens, A-B-A-B: DSX_TIER=0 38.0 vs on 42.2
      tok/s median (+10.9%); under --defer-rank 3 41.2 vs 42.0 (+1.9%, phases overlap)"
  - project: dsx
    status: rejected
    date: 2026-11-23
    result: "On the test machine's 3090s: 1.4% faster from a fresh start, 4.4% with learned state; sent
      back with change requests"
lineage:
  origin: "Outside contribution to the project team/dsx: PR #32 by butterwecksolutions (Christian
    Butterweck). Reviewed 2026-11-24, reworked, re-reviewed 2026-12-03; the reworked version is the
    tested revision."
  credit:
    - butterwecksolutions (Christian Butterweck)
    - the project team and dsx review agents
  confidence: high
  source_urls: []
---

## What it does

dsx places DeepSeek-V4.1-Flash's 15,360 routed experts across a fixed store on slow-link GPUs, an adaptive cache on
the main GPU and a CPU-computed RAM arena ([multi-gpu-tiered-expert-placement](<./multi-gpu-tiered-expert-placement.md>)). The startup order comes from a
calibration ranking shipped with the quant. Two things were left on the table: the shipped ranking does not match any
particular machine's traffic, and what the adaptive cache learns during a session is lost on restart, while fixed
stores never improve at all.

Automatic tiering (`nvidia/src/tier.rs`) closes both gaps. It learns which experts this machine's traffic uses,
measures which device the main GPU is actually waiting for, moves or exchanges experts between stores to shorten that
wait, and persists the learned scores so the next start places experts from them.

## How it works

| When | What |
|---|---|
| every layer | the CPU worker counts every pick (GPU-resident included) and which tier served it |
| every 10 s | a background thread folds counts into a long-term score per expert, half-life 200k decode tokens (`HALF_LIFE_TOKENS`) |
| every 64th decode token | one layer (rotating) is timed with CUDA events: each GPU's expert kernels, how long the main GPU waits for the CPU, then for each aux GPU (`SAMPLE_EVERY = 64`) |
| during a request | at most one move per 16 tokens (`WORK_MOVE_EVERY = 16`) |
| in pauses (2 s idle, `IDLE_MS`) | remaining moves, exchanges, and arena rewrites where file-side experts replace unread arena copies |
| every 2 min busy / 10 s into a pause | state saved atomically |

**Moves.** When the CPU finishes last by more than 20 us per layer (`WAIT_US`), hot experts the CPU computes go onto
fixed-set GPUs through the same begin_swap / commit_ready protocol the adaptive cache uses: the victim leaves the
store table first (writes ordered on the main stream) so the CPU computes it from the next token; the new expert's
bytes are copied on the side stream after the token's kernels and it enters the table at commit_ready. A candidate
needs a score of at least 8 (`MOVE_MIN_SCORE`) and the victim at most half of it (`MOVE_RATIO = 0.5`).

**Exchanges.** When an aux GPU finishes last, its hottest expert swaps with a colder one on a GPU that is not late.
Both experts leave their tables before either copy starts, and the CPU computes both meanwhile, so no expert is ever
resident twice and none is ever missing. Exchanged experts rest 15 minutes (`REST_SECS = 900`) before they can move
again.

**Under expert deferral.** With `--defer-rank R`, CPU picks at rank >= R enter the residual one layer late and cost
the main GPU no wait ([expert-deferral-one-layer-late](<./expert-deferral-one-layer-late.md>)). Tiering weights those picks 0.25 (`DEFERRED_WEIGHT`) in the
usage score, so GPU slots go to experts the main GPU would actually wait for. An aux GPU that is clearly late, by more
than 40 us per layer (`CLEAR_WAIT_US = 2 x WAIT_US`), may exchange its hottest expert with the coldest resident of the
adaptive main store. The expert first gets an arena copy in a pause, and the adaptive store does not hand an exchanged
expert back while it rests.

**Persistence.** State is written as `<model>.<fnv1a(path,size,mtime)>.tier.json` with a `.prev` backup, so a changed
model file gets a fresh state. The next start blends the learned score into the ranking (blend weight grows with
learned tokens: `ALPHA_FULL_TOKENS = 50,000`, `ALPHA_MAX = 0.8`). `--tier-reset` discards it; `DSX_TIER=0` makes the
whole feature inert and leaves state on disk untouched.

**Failure rule.** Any failure leaves every expert computed exactly once: half-started exchanges are cancelled
(`cancel_swap`) and the tables are reconciled from store state.

## Why it fits the hardware and the model

Expert hotness depends on the workload (code, prose and other languages call different experts), and on a box with a
CPU tier the main GPU's wait for the slowest device sets the token time. Timing waits directly with CUDA events, rather
than inferring them from hit rates, targets the only thing that matters: after the run on the 3090 + CMP box,
`token_ms` showed 26.1 ms per token, of which the main GPU waited 4.7 ms, computed experts for 1.1 ms and spent
20.3 ms on everything else. Tiering can only reach those 4.7 ms. On a box where the CPU tier is already small or
deferral already hides it, the ceiling is low.

## Results

| Conditions | Off | On | Note |
|---|---|---|---|
| RTX 3090 (main, adaptive) + CMP 170HX (aux, fixed), learned from about 82k tokens, A-B-A-B, 9 requests per phase | 38.0 tok/s median | 42.2 tok/s | +10.9%; both B phases above both A phases |
| same, CPU picks per token | 12.5 (shipped ranking) | 5.8-7.9 | run-time moves gave no further decode gain; the gain came from learned startup placement |
| `--defer-rank 3`, first version (unweighted usage, no exchanges into the adaptive store) | | 41.4 / 41.8 / 40.7 / 40.4 (A/B/A/B) | +1.0%, noise |
| `--defer-rank 3`, fixing the 3090's set (`DSX_ADAPT=0`) so exchanges can run | | 42.0 / 39.9 / 41.8 / 39.7 | 5% slower |
| `--defer-rank 3`, this version, 25 min load with 45 s pauses per phase | 41.2 | 42.0 | +1.9%, phases overlap, not established; 746 / 721 exchanges; CMP wait about 70 -> 31-36 us per layer |
| the test machine 2x RTX 3090, PR #32 first revision | | | +1.4% fresh start, +4.4% with learned state |

## Tradeoffs and pitfalls

From the review of the first revision ([revision omitted]), all addressed before `[revision omitted]` landed:

- A half-started exchange could silently drop an expert on error. Fixed by reconciling from store state and
  `cancel_swap`.
- A per-GPU T16 k-split autotune was bundled in, not gated by `DSX_TIER`, and noisy near its 3% threshold, which
  broke golden-output and KL comparisons.
- `DSX_TIER=0` was not fully inert.
- An SSD spill buffer was on by default, up to 512 GiB, with no checksums (`SSD_MAX_BYTES` is now opt-in via
  `DSX_TIER_SSD`).
- Page-cache warming undid the deliberate page-cache drop (now `DSX_TIER_WARM=1`, capped at 40 GiB).
- State files were keyed by file name only (now fnv1a of path, size and mtime).
- `Arena::get` took a `RwLock` on the CPU hot path; `Arena::replace` now runs only on the idle engine thread after
  syncing all streams. The engine thread wakes every 200 ms (`TICK_MS`).

Other costs:

- Moves change which device computes an expert, so the f32 summation order changes; outputs are not bit-stable
  across placements.
- Default-on means the default path writes state files next to the model.
- Exchanges into adaptive stores did not raise decode in tests; under deferral the work they move lands on the 3090,
  which is on the critical path anyway.
- Measuring this needs A-B-A-B phases with a restart per phase and the same requests; single A/B pairs were inside
  noise.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Overlapping expert-cache swaps with the decode step](<./overlapped-expert-cache-swap-timing.md>)
- [EPLB expert placement rebalance from live routing](<./eplb-live-routing-placement-rebalance.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
