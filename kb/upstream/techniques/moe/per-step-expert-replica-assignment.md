---
id: per-step-expert-replica-assignment
name: Per-step expert replica and token-split assignment
category: moe
secondary_categories:
  - multi-gpu
  - methodology
summary: When hot experts have replicas on several EP ranks, decide every step which replica serves
  each active expert, balancing the number of distinct activated experts per GPU (METRO, TEMPO)
  rather than tokens (SGLang dynamic dispatch, LPLB, LLEP), because decode latency tracks distinct
  experts read per GPU; the Muse serving team measured a 0.28-0.36 ms per-pass cut in replay but
  killed the lane on its source-byte budget.
hardware:
  - 8x H200 SXM (sm_90a), NVLink
  - 8x A100 and simulated B200 (METRO paper)
  - 16 Hopper GPUs (LPLB blog)
hardware_features:
  - CUDA graphs (planner inside the decode graph)
  - symmetric workspace / all-gather of top-k ids
model_features:
  - MoE with redundant expert replicas (EPLB)
  - expert parallelism EP8
  - "Muse Spark: 28.3 MB per NVFP4 expert, 60-62 MoE layers"
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Qwen3-30B-A3B, Qwen3-235B, DeepSeek-V3 (paper numbers)
bottleneck: memory bandwidth
related:
  - eplb-live-routing-placement-rebalance
  - deepep-low-latency-dispatch-combine
  - pad-aware-moe-reduce-under-ep
  - routing-precision-changes-expert-load
  - hot-expert-grid-split
  - multi-gpu-tiered-expert-placement
  - unique-expert-dedup-token-grouping
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "Replay on real next5l routes with one resident copy per rank (R1): wait cut 0.360 ms/pass
      at 4u, 0.31 at 16u, 0.28 at 32u; killed by the Supervisor on the 400 KB source-byte budget and
      thin margin, not on physics"
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "Not used for decode: splitting an expert's rows across replicas makes both GPUs read its
      weights; LPLB's +0.8 to +7.3% is prefill-like (DeepEP normal mode)"
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: Too slow for per-step use (about 1.9 ms in Python, out of process, about 200 ms table refresh)
lineage:
  origin: "METRO (NVIDIA, arXiv 2512.09277, Dec 2025, no code) for per-step whole-expert replica
    choice greedy on activated-expert count; TEMPO (KlingAI, arXiv 2608.13057, Aug 2026) for the
    per-replica cost model; SGLang/LMSYS LPLB (PR #24515, waterfill-LPLB blog) and LLEP (arXiv
    2601.17111) for token-split balancing; FlashInfer PR #7698 for the rank-identical in-kernel
    planner pattern. The deterministic, collective-free, rank-identical greedy is the Muse serving
    team's adaptation."
  credit:
    - NVIDIA (METRO authors)
    - KlingAI (TEMPO authors)
    - SGLang / LMSYS (LPLB)
    - LLEP authors
    - "FlashInfer (PR #7698)"
    - "Muse serving team: Dev B (wait model), Claude Worker 3 (lead 3 replay), Supervisor"
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2512.09277
    - https://arxiv.org/abs/2608.13057
    - https://github.com/flashinfer-ai/flashinfer/pull/7698
    - https://github.com/sgl-project/sglang/pull/24515
    - https://lmsys.org/blog/2026-06-26-waterfill-lplb
---

## What it does

Under expert parallelism each MoE layer waits for its slowest rank. At decode each rank's MoE time is set mostly by
how many distinct experts it must read, not how many tokens it computes: in the Muse serving engine each active
expert costs about 6.5 us to stream (28.3 MB at about 4.35 TB/s), plus a fixed 14 us. EPLB-style placement adds
redundant copies of hot experts, but something still has to decide, per step, which copy serves which work.

Two families exist:

- **Token-split.** Send each token (row) of a replicated expert to some replica: random per token (SGLang
  `--ep-dispatch-algorithm dynamic`), or solve a min-max token-load LP (LPLB, LLEP). Good for prefill.
- **Whole-expert, activated-count balanced.** Assign each active expert as a whole to one replica, choosing replicas
  to balance the number of distinct activated experts per GPU (METRO), optionally with a cost model that also counts
  tokens (TEMPO). Good for decode.

## How it works

**METRO** (arXiv [2512.09277](<https://arxiv.org/abs/2512.09277>)). Lemma 1: splitting an expert across replicas never lowers the maximum activated-expert
count, so each active expert goes whole to one replica. The greedy visits active experts and gives each to the hosting
GPU with the fewest activated experts so far. It runs as a one-SM CUDA kernel inside vLLM's decode graphs (up to 32
tokens per GPU) and replaces the all-to-all with an all-gather of top-k ids, after which every GPU knows the whole
routing. The kernel adds up to 26 us and saves up to 81 us in the FFN.

**TEMPO** (arXiv [2608.13057](<https://arxiv.org/abs/2608.13057>)). Per-GPU cost `t = max(a + b*G, c + beta*N)` with G activated replicas and N tokens. The
fitted per-replica cost b is 1.74 us (Qwen3-30B shape) to 14.8 us (DeepSeek-V3 shape), which brackets Muse's measured
6.5 us. The solver seeds with greedy longest-processing-time, then runs augmenting-chain rebalancing and local search,
and ensembles with token-LP. It may split experts but prefers whole-expert plans.

**Token-split (SGLang dynamic, LPLB, LLEP).** SGLang's dynamic dispatch samples a replica per token. LPLB (SGLang PR
[#24515](<https://github.com/sgl-project/sglang/pull/24515>), `lp`) solves the min-max token LP on GPU and samples per token. LLEP (arXiv 2601.17111) moves overflow tokens
plus weights to the least-loaded devices. Lynx (arXiv 2411.08982) measured that decode latency tracks distinct experts
in the batch, which is why these help prefill more than decode.

**The Muse adaptation (deterministic, no collective).** In the Muse SGLang layout every rank already sees all top-k
ids, so every rank can run the same greedy and reach the same plan with no communication:

1. Order active experts by replica count ascending (pinned, single-copy experts first), then by expert id.
2. Assign each to the least-loaded host by distinct-expert count; break ties by rank id.
3. Fix the top-k combine order by expert id so outputs stay bit-identical whichever replica computed an expert.

FlashInfer PR [#7698](<https://github.com/flashinfer-ai/flashinfer/pull/7698>) (dynamic expert load balancing for the SM90 MXFP4 MegaMoE kernel) shows the in-kernel form: each
rank writes per-expert token counts to a symmetric workspace, one CTA per rank runs the same deterministic greedy, and
the plan is three tables (`slot_expert`, `copies`, `expert_base`). Its greedy balances tokens, so for decode the count
must be swapped for METRO's activated-expert count. The planner must be fused into the router or route-pack kernel:
FlashInfer's 23 us planner launch, or METRO's 26 us kernel, times 60 layers is far more than the gain.

## Why it fits the hardware and the model

At decode the per-rank expert phase is a sum of weight streams, so the slowest rank is the one with the most distinct
experts. With D = 62-73 active experts per step drawn onto 8 ranks, Dev B's random-draw model reproduced the measured
last-rank wait (1.38-1.45 ms per cycle at uniform popularity vs measured 1.29 / 1.38 ms at bs2 / bs3), and showed that
placement alone cannot remove the spread of that draw: only per-step choice among copies can. Copies must be resident:
pulling a 28.3 MB expert over NVLink takes about 70 us against a 22 us per-layer window. Token-split dispatch is
actively harmful at decode, because alternating a replicated expert's rows between two GPUs makes both read its
weights.

## Results

| Source | Conditions | Result |
|---|---|---|
| METRO paper | 8x A100, vLLM, Qwen3-30B-A3B, 1.5x replication | decode latency -12.9%, throughput +15.9%; B200 simulator -1.9 to -21.8% |
| METRO paper | same | max activated experts per GPU up to 42.3% below EPLB, within 10.9% of exact ILP; token-balancing EPLB raised activated experts about 30% and decode latency about 14% |
| TEMPO paper | DeepSeek-V3 shape, EP8, B=32 | beats even-split EPLB by 11-14%, token-LP by 7%; Qwen3-235B EP8 end to end +5% throughput, -15.6% p99 TPOT; DeepSeek-V3 end to end no gain (communication dominates) |
| LPLB (LMSYS blog) | 16 Hopper GPUs, DeepEP normal mode (prefill-like) | +0.8 to +7.3% |
| FlashInfer [#7698](<https://github.com/flashinfer-ai/flashinfer/pull/7698>) | SM90, EP8, 1,024 tokens per rank | slowest rank 958-1,060 us fixed vs 722-754 us planned (1.31x incl. planner); planner 23 us per layer; empty redundant slots cost 2.7-4.8% at 1-8 tokens per rank |
| Muse model (INTEL.md) | 8x H200, R = 2 copies per rank per layer | modeled wait cut 0.19-0.51 ms (+0.45-1.0% geomean), 3.4 GB per GPU, KV pool -10.4% (3.66M -> 3.28M tokens) |
| Muse lead 3 replay | real next5l routes, R1, `route_replay.py --fit-routes --run-split --skip-boundary` | cut 0.360 ms/pass at 4u, 0.31 at 16u, 0.28 at 32u; 4u verdict R1 0.336 / 0.356 / 0.362 at bs2/3/4, R2 0.57-0.65, net of pick cost about 0.30-0.33: "GO, thin" |
| Muse pick bench | RTX 5090 | naive pick +0.9-1.5 us per layer; packed/overlapped +0.58-0.87 us; H200 rig cancelled |

The lane was killed by the Supervisor on 2026-11-15 22:16 on the challenge's 400 KB source-byte budget (20,496-25,196
bytes for the change) and thin margin, not on physics. The H200 pick-cost measurement never ran.

## Tradeoffs and pitfalls

- **METRO's parallel greedy is nondeterministic.** It has no fixed order or tie-break. A lossless engine needs a
  sequential, rank-identical version, plus a fixed combine order.
- **Do not just add `--ep-num-redundant-experts`.** SGLang's rank-invariant `dynamic` dispatch alternates copies by
  token row, which at decode makes both GPUs read the expert's weights. The Muse next5l build ran 0 redundant
  experts, so its EPLB was placement only.
- **Replication budget.** Muse's budget of about 2.5 extra experts per rank per layer is 1.08x replication, below
  METRO's smallest setting (1.125x), so expect less than METRO's gains.
- **Copies cost KV.** Resident copies take VRAM from the KV pool (10.4% at R = 2 for Muse).
- **Planner cost scales with layers.** A separate planner launch per layer (23-26 us) eats the gain; the pick must
  live inside the routing op at about 2 us per layer.
- **Ranking choice.** At 32 concurrent requests, ranking copies by activations saturated (0.06-0.11 ms cut); routed-row
  ranking kept 0.29-0.32 ms. Copies fitted on the first 25-400 passes held up, so one refit at EPLB's step suffices.
- **Lead 3 ran only for up to 384 routes (1u/4u) without a pre-pack pick.**
- TEMPO's planner is about 1.9 ms in Python, run out of process with about 200 ms table refresh, so it is not per
  step; its public repo (github.com/jeshxxx/TEMPO) returned 404.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens](<https://arxiv.org/abs/2512.09277>)
- [TEMPO: Makespan-Aware Expert-Parallel Load Balancing Across Memory- and Compute-Bound Regimes](<https://arxiv.org/abs/2608.13057>)
- [feat(megamoe): dynamic expert load balancing for the SM90 MXFP4 fused…](<https://github.com/flashinfer-ai/flashinfer/pull/7698>)
- [LPLB: linear-programming load balancer for MoE expert parallelism](<https://github.com/sgl-project/sglang/pull/24515>)
- [Improving DeepEP MoE Load Balance in SGLang with Waterfill and LPLB](<https://lmsys.org/blog/2026-06-26-waterfill-lplb>)

## Related techniques

- [EPLB expert placement rebalance from live routing](<./eplb-live-routing-placement-rebalance.md>)
- [DeepEP low-latency dispatch/combine mechanics (completion tags, hook-based two-phase receive)](<./deepep-low-latency-dispatch-combine.md>)
- [Pad-aware MoE reduce under expert parallelism](<./pad-aware-moe-reduce-under-ep.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)

<!-- END GENERATED REFERENCES -->
