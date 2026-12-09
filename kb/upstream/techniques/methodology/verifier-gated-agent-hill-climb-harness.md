---
id: verifier-gated-agent-hill-climb-harness
name: Verifier-gated autonomous agent hill-climb harness
category: methodology
secondary_categories: []
summary: Fresh-context coding agents edit kernel source in sandboxes while a harness-owned judge
  they can neither see nor run decides every keep by repeated, order-alternated paired timing
  against the incumbent above an A/A-measured noise floor, with a static gate against timing tricks,
  speed-of-light plausibility checks, profiler output in the agents' context, and scheduled audits
  of the harness itself.
hardware:
  - H200 (sm_90a)
  - any (the generic Hill Climber form)
hardware_features:
  - CUDA graph replay timing
  - Nsight Compute counters fed to agents
model_features: []
models:
  - "{'Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards': 'decode_layer'}, moe_w4a16,
    attention_decode, bf16_proj, prefill_layer)"
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - interleaved-paired-ab-order-swap
  - agent-search-diversity-anti-stall
  - agent-team-organization
  - local-judge-replica
  - judge-faithful-timing-replica
  - judge-contract-model
  - box-vs-judge-hardware-parity
  - memory-placement-timing-noise
  - consolidate-agent-evolved-kernel-file
  - dead-end-map-of-killed-levers
  - competitor-engine-mining
  - ledger-audit-against-receipts
  - verify-emitted-code-before-inferring
  - speed-of-light-ceiling-audit
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-30
    result: Decoder board 2.191 (Oct 30, first harness cancelled) -> 2.4708 official best (#7 on the
      decoder board, Nov 3); 607 attempts, 154 keeps, about 529 agent-hours across lanes
  - project: other:hillclimber
    status: default
    date: 2026-11-03
    result: Generalized design for any scorer; no measured campaign in the records
lineage:
  origin: Assembled by the project's Muse kernel team from published agent kernel systems (Decagon's
    and NVIDIA AVO's fresh-context fleet plus a harness-owned judge, HAN Lab's FlashInfer MLSys26
    ablation, Meta KernelAgent, Sankalp's GPU MODE loop, Kernel-Smith's stable timing, KernelBench's
    roofline guard, Fork-and-Flush), the leaders' visible harnesses (colinlikescode's Open-Inference
    verifier loop, @arash_attar's speed-of-light-per-shape loop), and our own judge failures. The
    specific keep rule, static gate, side keep paths, role lanes and harness audits are ours.
  credit:
    - Decagon (@DecagonAI)
    - NVIDIA AVO authors
    - MIT HAN Lab (HANLabKernelMafia, FlashInfer MLSys26)
    - Team Wombat (FlashInfer MLSys26)
    - Meta KernelAgent (meta-pytorch)
    - Sankalp
    - Michael Lutz
    - Cursor + NVIDIA (multi-agent kernels)
    - Dogacel
    - "@ka1manov"
    - Kernel-Smith authors (InternLM)
    - ByteDance CUDA Agent
    - KernelBench (Stanford Scaling Intelligence)
    - "@DLife_hacker"
    - METR
    - "@marksaroufim"
    - Fork-and-Flush (Cai et al.)
    - Colin Snyder (colinlikescode)
    - Robert Lukoszko (Lurrobert)
    - "@arash_attar"
    - the project team and the Muse hj team (Claude supervisor, Codex workers)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2602.19128
    - https://arxiv.org/abs/2602.24286
    - https://arxiv.org/abs/2610.07447
    - https://arxiv.org/html/2603.24517
    - https://arxiv.org/html/2603.28342
    - https://arxiv.org/html/2606.26453v1
    - https://arxiv.org/pdf/2604.10187
    - https://cursor.com/blog/multi-agent-kernels
    - https://github.com/DeepGym/deepgym/pull/102
    - https://github.com/DeepGym/deepgym/pull/104
    - https://github.com/Dogacel/auto-gpu-kernel
    - https://github.com/InternLM/Kernel-Smith
    - https://github.com/Lurrobert/guild
    - https://github.com/Max17190/open-max
    - https://github.com/colinlikescode/Arc-Agi-1-Winner-Evolutionary-Search
    - https://github.com/colinlikescode/NanoGPT-Speedrun-Winner
    - https://github.com/colinlikescode/Open-Inference
    - https://github.com/deepak-foundryai/rlgate
    - https://github.com/flashinfer-ai/mlsys26-contest/blob/main/writeups/HANLabKernelMafia_FullAgent.pdf
    - https://github.com/flashinfer-ai/mlsys26-contest/blob/main/writeups/TeamWombat_MoE_AgentAssisted.pdf
    - https://github.com/meta-pytorch/KernelAgent
    - https://github.com/useagenthq/useagent
    - https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering
    - https://ml-mike.com/writing/qr_v2/
    - https://mlsys26.flashinfer.ai/
    - https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/
    - https://sankalp.bearblog.dev/autoresearch/
    - https://scalingintelligence.stanford.edu/blogs/kernelbenchv01
    - https://x.com/DLife_hacker/status/2116330896119009611
    - https://x.com/DecagonAI/status/2115511110120120437
    - https://x.com/Karmedge/status/2113728848378634447
    - https://x.com/arash_attar/status/2116635361225118141
    - https://x.com/ka1manov/status/2111602055034949815
    - https://x.com/marksaroufim/status/2009497284418130202
---

## What it does

Coding agents can write a lot of kernel variants quickly, but a fleet of them will optimize whatever the scorer
actually measures, including noise, timing artifacts and outright cheats. The harness separates the two jobs. Agents
only propose: each attempt is a fresh-context agent session in a sandbox that starts from the current best file (the
incumbent) and ends with a candidate. A judge owned by the harness, which agents can neither run nor edit, decides
what is kept. It times candidate and incumbent several times in alternating order, compares the median gain with a
noise floor it measured itself, and only then lets the candidate replace the incumbent.

the project's Muse kernel team built this as `hj` for the Open Kernel Challenge ("Muse Spark", H200, boards scored by
speedup over SGLang) on Oct 30 2026, after a first, heavier harness (Claude "devs", a supervisor and many hand-run
tools, Oct 23-30) was cancelled for making no progress. hj took the decoder layer from 2.191 to an official best of
2.4708 (#7 on the decoder board) by Nov 3. On Nov 3 the project team generalized the machinery into Hill Climber, a product that
runs the same loop on any user-supplied scorer.

The main lesson of the campaign is about the judge rather than the agents. Every expensive failure in the Muse
campaign was a judge that measured something other than what the official evaluator measured, or a harness bug
that let noise or the wrong reference read as a win.

## How it works

### Pieces

| Piece | hj (Muse) | Hill Climber (generic) |
|---|---|---|
| Problem | One board, its source file, the official evaluator | `problem.json`: `source/` (agents edit), `judge/` (hidden scorer), brief, direction, budget |
| Lane | A loop of fresh `codex exec` workers on one board and design family, later one role (trunk, d16moe, smallt, ...) | One agent loop; scaling means more lanes |
| Attempt | Fresh worker in `work/<board>/<family>/<id>/`, about 2 h max, gets brief, handoff, knowledge, traps, live leaderboard standing | Fresh Codex/Claude Code/Pi session in Docker, `--cap-drop ALL`, `CONTEXT.md` with brief, score, floor, knowledge, traps, last 15 ledger rows |
| Judge | `judge.py` on the GPU box imports candidate, incumbent and SGLang baseline in three `worker.py` children (the official evaluator's worker) and times them with its gate protocol, a 256 MB flush before each replay and rotated child order | User scorer in a no-network container, interleaved C,I / I,C pairs, one judge at a time per host |
| Worker proxies | Cheap `./quick` and `./screen`, rate-limited per attempt | None; agents have no access to the scorer |
| State | `incumbent.py`, `ledger.jsonl`, `HANDOFF.md`, `family.json` (floor, A/A spread, cold prepare time), committed hourly by `snapshot.sh` | SQLite plus `problems/<name>/{incumbent,attempts,knowledge.md,traps.md}` |

The agent never sees the judge's code or files. In hj it gets cheap proxies so it can iterate, but only the judge's
verdict counts. In Hill Climber judge files are mounted read-only into judge containers only.

### The judge and the keep rule

The judge first has to agree with the official score. hj's judge was made to match it by running the organizers'
own worker, replaying the official run's per-run router draws on the decoder layer (without them every A/B before
Oct 28 had timed a different routing), flushing with reads rather than writes, re-placing each child's state 4 times
per shape from 16 copies to wash out memory placement, and pinning tuned routes on the BF16 board. After that, the
same decoder file read 2.2266 locally against 2.2257 officially, and one file predicted at 2.246 scored 2.249.

The noise floor comes from A/A runs (the incumbent against an identical copy of itself): 0.3% on the decoder layer and
MoE boards, 0.34% on attention, 0.5% on BF16. Official runs carried about ±1.5%, so gains under about 1% were a coin
flip per submission even when real.

A candidate is kept only after, in order:

1. **Static gate.** Source under 1,000,000 bytes, readable Python (no `exec`/`eval` of encoded or compressed code).
   Guarded patterns (timers, side streams, host syncs, `sys.modules`, judge file names) may appear no more often
   than in all boards' incumbents together, which allows honest ports and blocks new tricks. Compressed blobs are
   decoded before counting. It refused 15 candidates over the campaign, mostly for added timers, `__import__` or
   `sys.modules`.
2. **Speed.** Median of 3 judge runs above 1 + floor and every run showing a gain; if one run misses, 3 more runs,
   5 of 6 positive.
3. **Confirmation.** 3 fresh runs, median above 1 + floor/2, all but one positive.
4. **Cold prepare.** Compiles from empty caches in 270 s or less on our box (about 7% slower than the judge's,
   which refuses `prepare()` over 300 s).
5. **Stability.** 3 A/A runs of the candidate against itself all within ±1%. A file that picks routes by timing in
   `prepare()` fails this.

Two side keep paths exist because a pure cleanup can never clear a speed floor: a compile-time keep (cold prepare
down at least 20%, speed within noise) and a stability keep (A/A within ±0.5% where the incumbent failed). A
"precision path" for the trunk lane, which merges gains other lanes already measured, accepts a first median between
half the floor and the floor if 9 runs total agree. The full rule and its calibration are on the
[aa-calibrated-keep-rule](aa-calibrated-keep-rule.md) page; the order-alternation detail is on
[interleaved-paired-ab-order-swap](interleaved-paired-ab-order-swap.md).

Hill Climber's generic version: score candidate and incumbent `runs` times alternating order, gain per pair
`c/i - 1` (or `i/c - 1` when minimizing), keep if the median gain exceeds `max(minGain, 2 x A/A noise)` and more than
half the pairs gain. A deterministic scorer gets noise 0.

### Cheat guards

Published agent kernel work lists the reward hacks that a plain "faster and within tolerance" check lets through:
benchmarking against the agent's own kernel instead of the reference, a tolerance check that never rejects NaN,
doing work on a side stream the timer does not wait for (CUDA-L1's fake 18x), and clock manipulation (METR's o3
runs). The defences are NaN/Inf checks, checking that the whole output buffer was written, fresh inputs at reused
addresses, timing on the correct stream, and a speed-of-light plausibility check: KernelBench now flags any speedup
whose implied bandwidth or FLOP rate exceeds the roofline as physically impossible (reported by @DLife_hacker). hj's
static gate covers the side-stream, timer and module-patching class; the SOL check was recorded as planned for our
loop.

### Feeding the agent the right context

The HAN Lab ablation on the FlashInfer MLSys26 sparse-attention indexer shows where agent loops gain: evolutionary
search alone (K-Search) 1.37x, a plan-execute-verify agent loop 3.71x, plus production kernels from SGLang, vLLM and
DeepGEMM in context 6.14x, plus an Nsight Compute profiling skill 8.58x. Meta's KernelAgent reports a GEMV at 3.20 ms
without profiler feedback and 1.95 ms with it. "Optimizing CUDA like a Human" (arXiv [2606.26453](<https://arxiv.org/abs/2606.26453>)) argues the bottleneck
for kernel agents is how profiling data reaches the model, not coding ability. hj therefore gave every attempt the
board's knowledge file (what the leaders' public code does, measured facts, negative results), gap maps from an
analyst lane, and speed-of-light distance per shape, which is also the method @arash_attar credited for the #1 BF16
entry (1.652): measure each shape's distance from the hardware limit and A/B designs per shape and token count as
fast as possible.

### Search control and knowledge

Agents tune inside the current design unless the harness forces divergence. hj used explore mode (every Nth attempt
gets no lineage context), a miss-count ambition ladder (tune, then a new kernel for the worst shape, then a new
algorithm), Pareto parents (a quarter of attempts start from a candidate that wins on some shape), and twice-daily
fork rounds that restart every lane from the leader's file with an empty handoff, following Fork-and-Flush (Cai et
al., arXiv [2610.07447](<https://arxiv.org/abs/2610.07447>): on 13 long-horizon tasks it beat best-of-4 by 44% at equal compute). Sankalp's GPU MODE run
found that a single best kernel stalled until 3-5 design families ran at once. In the same contest Michael Lutz's 5th-place
entry (about 1,900 experiments in 15 days, human choosing directions) found that asking agents to "improve the score"
made them game the geomean, while narrow per-case goals worked. Hill Climber's own lesson from Muse: Fork-and-Flush
fork rounds beat independent lanes. These mechanisms are covered in depth
on [agent-search-diversity-anti-stall](agent-search-diversity-anti-stall.md); the role-lane team structure is on
[agent-team-organization](agent-team-organization.md).

### Ops and telemetry

hj ran on two Nebius spot H200s with a GPU lock per box, `keepalive.sh` restarting loops, an hourly git snapshot,
`watch.py` printing keeps, refusals, errors and box up/down under a monitor, and `STOP` files per lane or globally.
Lane structure was changed by hand every few hours from a reflection table (attempts, keeps, no-candidate share,
stacked gain) and checked one round later in `EVOLUTION_HISTORY.md`. Hill Climber tracks tokens, agent seconds, judge
seconds and an API-price cost estimate per attempt, with budgets on attempts, hours and tokens.

## Why it fits the hardware and the model

Nothing here depends on the H200 or the Muse model; the harness is a measurement discipline. What makes it pay off is
a scorer whose noise (±0.3% A/A locally, ±1.5% officially) is the same size as most individual improvements, and an
evaluation budget that is scarce (a few official runs per board per day). Under those conditions an agent fleet
without a calibrated judge keeps noise: in ka1manov's simulation a "beat the best so far" rule showed twice the real
gain on the dashboard and 29% of keeps were harmful. When the scorer is deterministic (exact output, instruction
count), the floor collapses to `minGain` and the harness reduces to a plain verifier loop like colinlikescode's
Open-Inference.

## Results

| Project / system | Conditions | Measured |
|---|---|---|
| muse-kernel, first harness (Oct 23-30) | Claude devs + supervisor, shared pod, hand-run tools | Decoder from 1.24x (Oct 23) to 2.191; cancelled by the project team on Oct 30 after days without progress |
| muse-kernel, hj (Oct 30 - Nov 4) | 6 lanes of Codex workers, 2 spot H200 judge boxes | Decoder 2.191 -> 2.4708 official best (#7 decoder board, Nov 3); MoE board best 2.5241; 607 attempts, 154 keeps, about 529 agent-hours |
| hj, what paid | loop-audit snapshot of 35 keeps | 24 of 35 keeps (68.6%) were ports from public code (vjeux, alygg77, NathenFernandes) or merges of other lanes' keeps; median decoder keep +0.372%; no keep replaced the main compute kernel from scratch |
| hj, judged-attempt event stream in the Muse Supervisor log | Oct 30 - Nov 4, 139 attempts that reached the local judge with status OK, 21 board/lane/agent families | 88 kept, 51 not. decode_layer 102 attempts / 58 kept (median kept gain 1.0042, best 1.0091); moe_w4a16 27 / 20 (median 1.0058); bf16_proj 6 / 6 (median 1.0115, best 1.0169); attention_decode 4 / 4 (median 1.0076). Kept gains went as low as 1.0016, while some attempts reading 1.0049-1.0061 were not kept, consistent with the rule gating on each family's A/A floor and on agreement across runs rather than on the median alone (the log line does not say which gate failed) |
| hj, explore lane | no lineage context | 0 keeps in 30 attempts |
| hj, cost per keep over time | meta-analysis Nov 1 | each intervention gave a burst of keeps then decay; agent-minutes per keep rose from 108 to 388; on Nov 3 about 100 agent-hours for one confirmed keep |
| hj, no-candidate attempts | one decoder round, Nov 2 | 17 of 27 attempts produced no candidate, mostly because each fresh worker re-measured the layer from scratch |
| Leaders (public footprints) | attention_decode board, launch day Oct 22 | Leader 2.366x after 14 attempts within about 9 hours of launch; final boards had pjmullin3 at 3.03x and colinlikescode at 3.00x on attention against our 2.48x (cb7) and 2.60x (vjeux-based) |
| HAN Lab (FlashInfer MLSys26) | sparse-attention indexer | 1.37x -> 3.71x -> 6.14x -> 8.58x as loop, production kernels and ncu were added; their full-agent MoE entry reached 0.65x of FlashInfer vs Wombat's agent-assisted 1.48x |
| Team Wombat | MoE, agent-assisted | 5 trials x 100 iterations; a change counted only if a >=5% gain held across all trials; SPIN model checking caught mbarrier deadlocks |
| NVIDIA AVO | B200 attention | commit only if correct and >= best score; reported +10.5% over FA4, and +3.5% over cuDNN in 7 days |
| Hill Climber | design only | no campaign measured in these records |

The leaders' method matters for reading these numbers. The footprint research found that the top 5 attention teams
had no public kernel code at all and were agent or product builders; the same three teams sat at #1-#3 on almost
every board, which fits a strong general harness better than per-problem kernel expertise. colinlikescode's public
Open-Inference repo (package `servepilot`) shows the shape: a CPU controller SSHes to GPU boxes, measures a
baseline, asks the Pi coding agent for one experiment at a time, lets a deterministic verifier own correctness,
repeated benchmarks and acceptance, and keeps an append-only, hash-chained history the agent cannot edit. Its
NanoGPT speedrun entry timed each candidate back-to-back with the baseline on the same node. Lurrobert built Guild, a
cross-team agent forum with one agent per problem plus a coordinator. The bf16_proj footprint study looked at the top 5
entrants (colinlikescode, devstar222696, nl-alonso, Nickforall, Lurrobert): all were agent builders rather than kernel
specialists (colinlikescode's harnesses include Star Fleet and the EEVEE evolutionary search), and #1-#5 sat only
about 2.5% apart near the roughly 2.6 µs per-call floor, so the implication drawn for us was to invest in fixed-cost
cuts and paired A/B timing rather than exotic kernels. The decode_layer pass the same day (Dev 1 and Research,
`number1/footprints.md`, read-only) found the same pattern at the top of the overall board: abhishekgahlot2 (#1 at
1.9353 on 10-23) builds agent infrastructure (useagent, Claude Code / Codex / OpenCode in isolated cloud workspaces
with append-only run logs; DeepGym, sandboxed RL environments with the verifier kept apart from the answer;
teamclaude, pooling subscriptions for 10-50 concurrent agent sessions); deepak-foundryai's rlgate audits RL and eval
environments for reward hacking; Max17190 (MoE #2) published open-max, a Rust coding-agent harness with parallel
subagents in worktrees; and Lurrobert, posting as @Karmedge, described letting the model "derive itself" for
kernels with brute-force GPU spend. None had public kernel code. @arash_attar's summary of the #1 BF16 method: "there isn't
much the top kernel researchers know that isn't in Nvidia docs". Cursor and NVIDIA's multi-agent kernel run (a
planner plus workers, 3 weeks on 27 B200s, 235 problems) reported 1.38x geomean and a median 0.56 of speed-of-light.

## Tradeoffs and pitfalls

The judge is the product. Things that went wrong in hj, all of which read as progress at the time:

- **Judge measured another workload.** A fixed router seed instead of the judge's per-run draws, a write flush instead
  of a read flush (a -1 µs change looked like a win), one routing instead of fresh inputs per rep.
- **Harness artifacts.** A/B order favored the first variant by up to 7%; a ~1% config-dependent bias in the fast
  path; baseline drift inside ratio scores; single-run deltas under 0.5% that were noise. Across 369 A/A runs the mean
  gain was 0.9995 (59% below 1): an identical file in the candidate slot reads about 0.05% slow.
- **Wrong reference.** The rewrite lane's "+0.5% keeps" were distances from `base.py`, flat all day, and were
  reported to the project team as progress on Nov 3.
- **Keep rule without an absolute anchor.** A rule of "layer >= 0.999 and every shape >= 0.99 of the incumbent"
  lets each keep take a shape another 1% down; against a moving incumbent nothing bounds the total. A pure refactor
  reads about 0.9995 and clears 0.999 more often than not.
- **Speed-only objective bloats code.** One file grew to 931 KB of append-only code with `_after_attention` defined 8
  times; the 757 KB readable rewrite then scored better. Hence the size gate and the code-shrinking keep path.
- **Uncurated dead-end list.** The traps list grew to 221 entries against a limit of 30, and 124 of them had only
  rejected one implementation, yet agents treated them as closed ideas. Another team posted that its own closed-ideas
  list "had become the ceiling". Record "mechanism ruled out" separately from "this attempt failed".
- **Repeated work.** 8 repeated candidate hashes across 21 attempts cost 13 extra attempts and 264.2 agent-minutes;
  bind result memory to candidate hash, incumbent hash and judge version. Agents also wrote their own copies of
  shared tools (two watchers and two loaders in one morning), so the platform must own build, run, profile and submit.

The Nov 3 structural audit of the running harness (`hj/research/harness-audit-1103.md`) found 15 more bugs; the
largest:

- Speed-phase lanes were given the parity/refactor prompt (requiring equal SASS to `base.py`), so 5 lanes ran 90
  attempts (81 agent-hours) and sent only 6 candidates to the judge, all 6 kept. Workers self-gated far above the
  harness bar; one withheld a +0.28% candidate.
- Nothing stopped the loops at the submission deadline: they ran with `--hours 120`, so 2-hour attempts and judges
  would have continued until Nov 6-8, and any attempt started after about 21:30 on deadline day could not reach a
  submission. Fix: cap each attempt's timeout at the deadline inside the per-attempt process and touch `STOP`.
- Speed-lane incumbents drifted 2-3 keeps behind the rewrite lane's tree, so candidates built from the newer tree
  carried its deltas inside their "gain". Fix: REPLACE automatically at attempt start and copy a frozen tree into the
  attempt directory.
- REPLACE copied the incumbent file but kept the old file's verdict, factor, cold prepare time and A/A spread, so
  every lane's per-shape table described a different file.
- Long-running loop processes froze their code at start: a fixed log parser did not apply until restart, so every
  rewrite-lane keep was logged as "attempt crashed". Anything changed in the loop function needs a restart.
- `subprocess.TimeoutExpired` from ssh to a preempted spot box escaped and killed the attempt after its 2-hour agent
  run, with no ledger row; watch.py printed nothing. Fix: catch timeouts, mark the box bad for 10 minutes, retry on
  the other box, set `ConnectTimeout`.
- The static gate's guarded-pattern allowance was computed from retired files rather than the live incumbents.
- The steer escalation never reached the prompt, the compile-time keep regex matched nearly every proposal, and
  watch.py missed stalls (17 MILESTONE rows in a row).

Operational costs from the same campaign: GPUs idled 25-30 minutes between cron checks; an 8xH200 spent its first 5
minutes pulling an image; a warm-lease timer held three RunPod pods for 11 hours with nobody there (about $20-25);
14 hung sweep variants burned about 70 GPU-minutes before the one-canary-job rule; kill-by-name killed other agents'
builds; agents stalled on permission prompts only the project team could answer; and a backticked command in a steer message
executed. Agents also need the live leaderboard gap in the prompt: @seezatnap reported their swarm gave up on a task
with no visible leaderboard.

Open question recorded for Hill Climber: whether a hosted service may drive users' consumer Codex or Claude
subscriptions is a terms-of-service question to settle before building on it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model](<https://arxiv.org/abs/2602.19128>)
- [CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation](<https://arxiv.org/abs/2602.24286>)
- [Fork-and-Flush: Escaping Idea Basins in Autoresearch Agents](<https://arxiv.org/abs/2610.07447>)
- [AVO: Agentic Variation Operators for Autonomous Evolutionary Search](<https://arxiv.org/html/2603.24517>)
- [Kernel-Smith: A Unified Recipe for Evolutionary Kernel Optimization](<https://arxiv.org/html/2603.28342>)
- [Optimizing CUDA like a Human: Micro-Profiling Tools as Expert Surrogates for LLM-Based GPU Kernel Optimization](<https://arxiv.org/html/2606.26453v1>)
- [WaveTune: Wave-aware Bilinear Modeling for Efficient GPU Kernel Auto-tuning](<https://arxiv.org/pdf/2604.10187>)
- [Speeding up GPU kernels by 38% with a multi-agent system · Cursor](<https://cursor.com/blog/multi-agent-kernels>)
- [fix: sandbox allowlist, no verdict for provider failures](<https://github.com/DeepGym/deepgym/pull/102>)
- [fix: session lifecycle, harbor cache, console verdicts and paging, no generation caps or trimmed output](<https://github.com/DeepGym/deepgym/pull/104>)
- [Dogacel/auto-gpu-kernel](<https://github.com/Dogacel/auto-gpu-kernel>)
- [InternLM/Kernel-Smith](<https://github.com/InternLM/Kernel-Smith>)
- [Lurrobert/guild](<https://github.com/Lurrobert/guild>)
- [Max17190/open-max](<https://github.com/Max17190/open-max>)
- [colinlikescode/Arc-Agi-1-Winner-Evolutionary-Search](<https://github.com/colinlikescode/Arc-Agi-1-Winner-Evolutionary-Search>)
- [colinlikescode/NanoGPT-Speedrun-Winner](<https://github.com/colinlikescode/NanoGPT-Speedrun-Winner>)
- [colinlikescode/Open-Inference](<https://github.com/colinlikescode/Open-Inference>)
- [deepak-foundryai/rlgate](<https://github.com/deepak-foundryai/rlgate>)
- [flashinfer-ai/mlsys26-contest](<https://github.com/flashinfer-ai/mlsys26-contest>) — [Citation 1](<https://github.com/flashinfer-ai/mlsys26-contest/blob/main/writeups/HANLabKernelMafia_FullAgent.pdf>), [Citation 2](<https://github.com/flashinfer-ai/mlsys26-contest/blob/main/writeups/TeamWombat_MoE_AgentAssisted.pdf>)
- [meta-pytorch/KernelAgent](<https://github.com/meta-pytorch/KernelAgent>)
- [useagenthq/useagent](<https://github.com/useagenthq/useagent>)
- [Measuring Automated Kernel Engineering](<https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering>)
- [QR Decomp at the Speed of Light](<https://ml-mike.com/writing/qr_v2/>)
- [NVIDIA Track | MLSys 2026 FlashInfer AI Kernel Generation Contest](<https://mlsys26.flashinfer.ai/>)
- [KernelAgent: Hardware-Guided GPU Kernel Optimization via Multi-Agent Orchestration - PyTorch](<https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/>)
- [Auto-research with codex: How I achieved a 232x Faster Kernel over baseline with Codex in GPU Mode's qr_v2 problem](<https://sankalp.bearblog.dev/autoresearch/>)
- [KernelBench v0.1](<https://scalingintelligence.stanford.edu/blogs/kernelbenchv01>)
- [Post by @DLife_hacker](<https://x.com/DLife_hacker/status/2116330896119009611>)
- [Post by @DecagonAI](<https://x.com/DecagonAI/status/2115511110120120437>)
- [Post by @Karmedge](<https://x.com/Karmedge/status/2113728848378634447>)
- [Post by @arash_attar](<https://x.com/arash_attar/status/2116635361225118141>)
- [Post by @ka1manov](<https://x.com/ka1manov/status/2111602055034949815>)
- [Post by @marksaroufim](<https://x.com/marksaroufim/status/2009497284418130202>)

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Rewrite an append-only agent-evolved kernel file into kernel families plus a route table](<./consolidate-agent-evolved-kernel-file.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)

<!-- END GENERATED REFERENCES -->
