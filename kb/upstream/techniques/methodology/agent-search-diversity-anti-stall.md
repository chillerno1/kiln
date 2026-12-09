---
id: agent-search-diversity-anti-stall
name: Search diversity and anti-stall mechanisms for agent kernel search
category: methodology
secondary_categories: []
summary: "Keep an agent kernel hill-climb from collapsing into one idea basin: scheduled fork rounds
  that restart every lane from the leader with an empty handoff, explore attempts without lineage
  context, a miss-count ambition ladder, a capped traps list, Pareto parent sampling, a standing
  share of structurally opposite bets, and parallel competing designs with a shared kill line."
hardware:
  - H200 (sm_90a)
  - any
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - agent-team-organization
  - dead-end-map-of-killed-levers
  - verifier-gated-agent-hill-climb-harness
  - adopt-compose-public-kernels-per-shape
  - speed-of-light-ceiling-audit
  - timing-only-skeleton-bound-experiments
  - predict-confirm-kill-lever-budget
  - idle-dram-gap-map-knockout
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-31
    result: "router three-way race: attempt A (wgmma) won, m128 12.4 -> 9.0-9.1 us; fork-round
      head-to-head caught a wrong leader (trunk +0.53% over the officially picked smallt); traps
      audit 221 entries -> 22 mechanism-level traps plus 124 reopenable"
lineage:
  origin: Fork rounds follow Fork-and-Flush (Cai et al., arXiv 2610.07447). Explore mode, the ambition
    ladder, traps and parent sampling come from X Digest's Oct 31 loop-structure survey of RSI-top,
    DGM, GEPA, ShinkaEvolve, KernelArc, AIRA-dojo, MANTIS, KernelAgent, infraax and others. The
    standing exploration share and the three-way parallel race are the project's directives to the
    Muse supervisor.
  credit:
    - Cai et al. (Fork-and-Flush)
    - RSI-top (@Mao_Yuzhen, @talaei_shayan)
    - Sakana AI (ShinkaEvolve)
    - DGM authors
    - GEPA authors
    - Meta KernelAgent
    - DeepMind (AlphaEvolve, FunSearch)
    - DeepReinforce (CUDA-L1)
    - Cognition (Kevin-32B)
    - METR
    - Stanford CRFM
    - infraax
    - Sankalp
    - ShangyinT (forgetting paper)
    - vjeux (structural changes)
    - the project team
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2610.07447
    - https://arxiv.org/html/2505.22954
    - https://arxiv.org/html/2506.13131
    - https://arxiv.org/html/2507.02554v2
    - https://arxiv.org/html/2507.14111v9
    - https://arxiv.org/html/2507.19457
    - https://arxiv.org/html/2509.19349
    - https://arxiv.org/html/2603.29010
    - https://cognition.com/blog/kevin-32b
    - https://crfm.stanford.edu/2025/05/28/fast-kernels.html
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/vjeux/okc-2026
    - https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering
    - https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/
    - https://rsi-top.github.io
    - https://sankalp.bearblog.dev/autoresearch/
    - https://x.com/ShangyinT/status/2110771398209863821
    - https://x.com/sezsaygili/status/2114919027592360295
---

## What it does

An agent loop with a strict keep rule is a greedy hill climber: every attempt starts from the incumbent, sees the
same lineage, and is rewarded for the cheapest measurable gain, usually a port or a stack of small tweaks. The Muse
kernel team saw the result directly. A day of measured incremental tuning gave about 0.5-1% per idea while the leaders
were 20-40% ahead, and the project team had to prompt every pivot by hand. On the decoder board, 17 of 27 attempts ended with no
candidate at all.

The mechanisms on this page add the divergent phase that the project team was supplying manually. They work on three axes:
**which parent** an attempt starts from (fork rounds, Pareto parents), **what context** it sees (explore attempts
without lineage, empty handoffs, a short traps list instead of a long history) and **how ambitious** it is told to be
(the miss-count ladder, a standing share of unconventional bets, parallel competing designs).

## How it works

**Fork rounds** (`hj.py fork BOARD LEADER`, automatic at 05:30 and 17:30 PT from Nov 1). Every refining decoder lane
restarts at its next attempt from the leader lane's incumbent, with an empty handoff; only the traps list carries
over. The restart note lists every keep the lane made since it was last seeded, so it can re-merge them onto the
leader's file. The provisional leader is the lane whose submitted file scored best officially in the last 12 hours
(else the highest local incumbent factor). Since Nov 2 06:06 every other lane's incumbent is then judged against it
with 3 paired runs, and a lane that wins every run by more than the floor leads instead. Lanes starting an attempt
during the ~7-minute head-to-heads wait. Consolidation lanes (lean) are excluded from reseeding.

**Explore mode** (`"mode": "explore"` in `family.json`). The attempt gets `EXPLORE_PROMPT` and one of four rotated views:
speed-of-light gap, leaders' code, profile, or the traps list inverted. Its context has no family table, no kept-change
digest and no port leads. It writes 8 directions with probabilities to `IDEAS.md`, ceiling-tests the best, prototypes
the survivor standalone in `wip/`, and records `MILESTONE.json` (a `MILESTONE` ledger row). Only a standalone win is
wired into the layer and judged.

**Ambition ladder.** The steer depends on misses since the family's last keep, counted from the ledger: fewer than 3,
tune; 3 to 5, a new kernel for the worst-weighted shape; 6 or more, a new layout or algorithm. An idea whose stated
falsifier fires twice is dead.

**Traps list** (`knowledge/<board>-traps.md`, one line per dead end, at most 30 lines). Every worker reads it, and a
trap may be retried only with a stated reason. Each line should name the direction, the measured loss, the cause and
the baseline it was measured on.

**Parent sampling.** A quarter of refining attempts start from a Pareto parent instead of the incumbent: any judged-OK
candidate from any family that beats the incumbent by more than 1% on at least one shape. Parents are weighted by that
advantage divided by 1 + the number of times each was already used. The judge still compares the result against the
incumbent, so the risk to the board is nil.

**Standing exploration share** (the project team, 2026-10-26). Each dev keeps about 1 job in 4 on its top unconventional hypothesis,
the supervisor keeps `[local path]` ("what would have to be true for the leader to be X% faster"), and the
hourly check asks "is everyone incremental right now?" and issues a divergent steer if so. the project's example of a good
steer: a register-capped, no-smem, maximum-occupancy GEMV aimed at the measured 12% occupancy, "directionally varied
enough to justify exploring" even if it fails.

**Parallel competing designs** (bf16 router, Oct 23, the project team via the supervisor, "breadth"). The same target (router m128
<= 8.0 us, m256 <= 9.5 us pod judge-like, exact to 1e-5 relative vs FP64) went to three designs in separate worktrees
with the same budget and kill line (kill if both miss by more than 10% after the first full round): (A) a DeepGEMM
SM90 wgmma mainloop with x as A and the hi and lo halves as two B tiles into the same accumulators; (B) the existing
router_mma restructured as a pipelined TMA ring; (C) cuBLASLt hybrids.

**Change the shape** (supervisor lesson 66). One failed attempt does not close a structural idea: name the weakest
part, fix it, try once more. "Library at 1.00x" is a target, not a floor. When a component board improves, compose
its winner into the layer the same day.

## Why it fits the hardware and the model

Nothing here depends on the GPU. It fits the cost structure of kernel search: a decoder candidate costs about an hour
of agent time plus minutes of judge time, about 6 attempts per hour across the whole loop. Population-scale methods
(FunSearch's ~10^6 samples, AlphaEvolve's thousands of programs) assume cheap evaluation, so diversity has to come
from which parent and which idea, not from volume. The Muse layer also has 12 weighted shapes with very different
bottlenecks, which makes per-shape Pareto parents meaningful: a candidate can lose overall and still hold the best
kernel for one shape.

## Results

| Mechanism | What was measured |
|---|---|
| Three-way router race | Attempt A (wgmma) won as `router_wg` (commit [revision omitted]): m128 12.4 -> 9.0 us in the harvest record (9.1 us in the bf16 knowledge file), m256 13.3 -> 12.1 us (record; a later note has router_wg at 11.18 us at m256, tying Triton); board file v21 judged 1.2297x |
| Fork-round leader choice | Nov 2 05:50 the official-score rule picked smallt; trunk measured +0.53% over smallt head-to-head; leader choice switched to head-to-head at 06:06 |
| Traps list | Grew to 83 numbered entries against its own cap of 30 by Nov 2; one (trap 3) proved conditional. The Nov 2 audit found 221 entries (83 numbered, 138 bullets, 71 duplicates): 22 rule out a mechanism, 124 only rejected one implementation and moved to "Attempted, mechanism open" with a reopen condition, 4 stale |
| Explore lane, first attempt | Spent its time confirming a port of attn's MoE stack (+0.62%) because it still received the generic prompt and port leads; this finding drove the separate explore prompt and context |
| Structural bet with no kill line | The struct lane's 2-warpgroup MoE core lost 11-17% twice before a human stopped it; explore replaced it at 13:45 Oct 31 |
| Whole harness | The hj harness took the Muse overall rank from #144 to #7 (+12.8%) by the end of the kernel track (Nov 4); the mechanisms are not separately attributed |

The survey also listed what hj already had: an evaluation cascade (static gate, quick screen, judge, confirmation, cold
build, A/A), strict anti-hack verification (CUDA-L1 had found 32.8% of its speedups were stream hacks), and the target
number visible in the prompt. Scheduled forgetting (reseed one lane with an empty narrative every ~6 hours) was its
fourth-ranked change; hj replaced it with fork rounds on Nov 1.

Results from the literature the survey used (not measured by us): Fork-and-Flush beat best-of-4 by 44% at equal
compute on 13 long-horizon tasks, while plateau triggers were unreliable and telling branches to "pick a different
approach" did not change which branch won. DGM's open archive reached 50.0% on SWE-bench vs 23.0% always extending the
latest agent. GEPA's per-instance Pareto parents gave +12.44% vs +6.05% for always-best. AIRA-dojo's escalating improve
prompt raised medal rate from 39.8% to 45.5%. "Scaling Discovery Requires Forgetting" reported up to +15% over
parallel agents and +39% over a single agent.

## Tradeoffs and pitfalls

- **A trap is a claim about the version tried, not the mechanism.** Most traps (124 of 221) rejected one
  implementation; treating them as closed mechanisms blocked reopenable ideas. Write the reopen condition.
- **Caps drift.** The 30-line traps cap was exceeded nearly threefold within a day; someone has to prune.
- **Explore needs its own reward.** An explore brief with the generic prompt and port leads still exploits; the
  harness rewards what it measures, whatever the brief says.
- **Leader by official score is noisy.** One official check carries about +-1.5%, so leader selection by head-to-head
  paired runs is more reliable.
- **Unchanged bundles.** A composition that failed the floor on its own parent may not be resampled there, but its
  components stay open (several were later kept individually).
- **One weak implementation closed a good idea.** The team's persistent one-kernel MoE (v22, mma.sync, one weight
  layout) was 13% slower and the whole idea was closed; vjeux's persistent MoE with wgmma and four weight layouts won.
- **A floor claim made the agents stop (LESSONS 61, Oct 27).** The Supervisor's retro on day one of the restart:
  every structural bet was killed correctly on measurement, but each kill sent the devs back to tweaks under 1%, and
  the floors they "proved" were properties of the team's own designs. The contestant ranked first had published
  their prompt ([@sezsaygili](https://x.com/sezsaygili/status/2114919027592360295)): "a solution to this challenge
  already exists. you are there to find it", start from "boring, troublesome foundationals and very simple areas",
  and launch many subagents running many small experiments, in plain Claude Code with no custom harness. The
  Supervisor gave every DeepSeek swarm developer that framing and added LESSONS 61: a floor claim is a reason to ask
  what the leader does differently, never a reason to stop; search open-source solutions before building. One bf16
  solution ahead of ours had been public on GitHub since Oct 24.
- **Unconventional bets cost GPU time.** The 1-in-4 share is a budget, not a guarantee; most such jobs lose.
- **Not adopted:** phased multi-role teams inside one attempt (more concurrent agents while Codex was returning
  "at capacity") and dropping technique hints from leads, both from EAT's supervisor design.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fork-and-Flush: Escaping Idea Basins in Autoresearch Agents](<https://arxiv.org/abs/2610.07447>)
- [Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents](<https://arxiv.org/html/2505.22954>)
- [AlphaEvolve: A coding agent for scientific and algorithmic discovery](<https://arxiv.org/html/2506.13131>)
- [AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench](<https://arxiv.org/html/2507.02554v2>)
- [CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning](<https://arxiv.org/html/2507.14111v9>)
- [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](<https://arxiv.org/html/2507.19457>)
- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](<https://arxiv.org/html/2509.19349>)
- [Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance](<https://arxiv.org/html/2603.29010>)
- [Kevin-32B: Multi-Turn RL for Writing CUDA Kernels](<https://cognition.com/blog/kevin-32b>)
- [Stanford CRFM](<https://crfm.stanford.edu/2025/05/28/fast-kernels.html>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Measuring Automated Kernel Engineering](<https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering>)
- [KernelAgent: Hardware-Guided GPU Kernel Optimization via Multi-Agent Orchestration - PyTorch](<https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/>)
- [RSI-top: Escaping exploration collapse in long-horizon autoresearch](<https://rsi-top.github.io>)
- [Auto-research with codex: How I achieved a 232x Faster Kernel over baseline with Codex in GPU Mode's qr_v2 problem](<https://sankalp.bearblog.dev/autoresearch/>)
- [Post by @ShangyinT](<https://x.com/ShangyinT/status/2110771398209863821>)
- [Post by @sezsaygili](<https://x.com/sezsaygili/status/2114919027592360295>)

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Adopt and compose public component kernels per shape](<./adopt-compose-public-kernels-per-shape.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<./idle-dram-gap-map-knockout.md>)

<!-- END GENERATED REFERENCES -->
