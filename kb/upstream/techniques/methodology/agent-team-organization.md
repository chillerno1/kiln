---
id: agent-team-organization
name: Agent team organization by owned measured gap
category: methodology
secondary_categories: []
summary: Organize parallel coding-agent lanes by the part of the problem they own, measured in
  microseconds or milliseconds of the critical path, with disjoint file ownership, one integrator,
  an analyst that maps where the time goes, an anomaly owner, scheduled GPU windows and no
  single-owner job admission; then audit the team for paperwork and stale-stop failure modes.
hardware:
  - H200 (sm_90a)
  - 8x H200
  - RTX 5090
  - 2x RTX 3090 (the test machine)
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (kernel and serving tracks)
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - agent-search-diversity-anti-stall
  - aa-calibrated-keep-rule
  - idle-dram-gap-map-knockout
  - step-decomposition-vs-floors
  - consolidate-agent-evolved-kernel-file
  - exclusive-gpu-lock-idle-check
  - ledger-audit-against-receipts
  - predict-confirm-kill-lever-budget
  - verifier-gated-agent-hill-climb-harness
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: "Nov 1 16:27 - Nov 2 06:50 role lanes: trunk 4 keeps in 11 attempts (+2.35%), smallt 4 in 7
      (+1.47%), d16moe 1 in 9 (+0.91%); official decoder 2.3162 -> 2.3651; analyst's first map (38
      min) led to a +0.55% keep"
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "official serving score 1.00 -> 2.7972x stock (Nov 12-17); Nov 18-19 audit: rig busy 3.7 h
      of 29.6 h (12%) after a stale stop froze job admission"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: engine from design contract to live 177B serving that beat Strata in about one day
lineage:
  origin: the project's workflow, refined from measured failures. The reflect/evolve log, the
    analyst-first structure and the anomaly lane were adapted from the EAT supervisor (Evolving
    Agent Teams, Shiyi Cao et al., Berkeley Sky, github.com/caoshiyi/EAT) on Nov 2-3 2026;
    lane-per-gap ownership, disjoint file ownership with GPU leases and the failure-mode audits are
    original to the project's projects.
  credit:
    - the project team
    - Shiyi Cao / EAT team (@shiyi_c98)
    - Muse hj supervisor (Claude) and Codex workers
    - Muse serving review and forensic subagents
  confidence: high
  source_urls:
    - https://github.com/caoshiyi/EAT
    - https://x.com/RohanArun/status/2114558502018433366
    - https://x.com/shiyi_c98/status/2117240310736515510
    - https://x.com/shiyi_c98/status/2117693762705203228
---

## What it does

When several coding agents work on one engine at once, how they are divided decides whether their work stacks or
collides. the project's projects tried several divisions and kept one principle: **give each agent a measured piece of the
time budget to own**, not a file or an artifact type, and make ownership disjoint so changes compose. Around that
sit a few roles that no gap-owner fills by itself (an integrator, an analyst, an anomaly owner) and a few rules for
the shared GPU. The same projects also documented how such teams fail: paperwork crowding out experiments, and one
stale instruction idling the GPU rig overnight.

## How it works

**Lanes own gaps, sized by a measured map** (Muse hj, kernel track). Before Nov 1, six lanes were design families on
separate lineages, so a win in one competed with the others instead of adding to them. On Nov 1 16:00 they became role
lanes over separate parts of the decoder layer: trunk (holds the best file, merges other lanes' keeps, does stability
fixes, submits), d16moe (the 16-token MoE path, the largest measured gap), smallt (the batch-1/8 chain outside
attention), plus MoE-board and attention-board lanes. On Nov 2 ownership moved to shapes, from the analyst's map:
smallt decode 1 and verify 1; d16moe decode 16 and 32; bytes the 128/256-token MoE; trunk the rest of verify 16/32;
dattn attention everywhere. Each lane's role is its `BRIEF.md`, shown first in every attempt; open leads with owners
live in a leads file that lanes claim from.

**Analyst lane.** A lane in `mode: analyst` is never judged. Each attempt measures the current leader file and writes
`knowledge/muse_decode_layer-breakdown-<mmdd-HHMM>.md`, a per-phase breakdown every worker's knowledge list names.
Its first map (38 minutes) showed three top-10 gaps with no owner or the wrong one; ownership was fixed at 08:30.

**Anomaly lane** (Nov 3). Trunk was given `knowledge/muse_decode_layer-anomalies.md` (A1-A8): results nobody could
explain, starting with identical device code that timed differently (likely buffer placement).

**Integrator and consolidation.** One lane merges; a lean lane (Nov 2 13:15) shrank the 974,811-byte merged file
toward 600 KB through cleanup keeps while porting trunk's speed keeps, and fork rounds never reseeded it.

**Reflect/evolve log.** Every structural change goes into `hj/EVOLUTION_HISTORY.md` with the measured reason and a
check for the next round: share of decoder attempts ending with no candidate, keeps per attempt, local gain stacked
into the leader file, then the official score at the 5 PM submission. If none improves, revert.

**Serving-track team** (Muse serving, Nov 12-19, 8x H200). A Supervisor coordinated; a Human Interface thread talked
to the project team; Claude devs owned areas (Dev A decode, Dev B MoE, Dev C host, tooling and output gate, Dev D prefill and
comms); claude-w1..w4 did tree and rig work; Codex a-d integrated and qualified; Kimi a-c did NCU/SASS attribution;
Astra ran transfers; a Research lane watched public sources. Each dev kept `NOTES.md`, candidate diffs with sha16s, and
`LINEAGE.md` recorded every trial with its disposition, next to `LESSONS.md` and `UNKNOWNS.md` registers, 30- and
15-minute supervisor checks, a pigeonhole "what is each GPU doing" review with a never-idle-GPU rule, and a daily
16:01 PT build selection. On Nov 18 (~10:20 PT) the project team moved the whole serving stack to Codex: the Codex supervisor
became both Supervisor and Human Interface, the Claude research, advisor and Lium-infra sessions stopped, and the
Codex (a-d, astra) and Kimi workers stayed (`HANDOFF-human-interface-to-codex-1118.md`).

**Assign by measured milliseconds** (Nov 17 review). Research's accounting of one 16K prefill chunk (503 ms) found
every compute kernel within about 0-12 ms of its floor; the room was about 106 ms of exposed communication, about 13 ms
of reduce-scatter rank skew (35.7 ms vs about 23 ms run alone; the slowest expert rank entered last in 85% of calls,
mean spread 492 us), 10.4 ms of barriers and 10.6 ms idle. The fix: a lever sheet with one line per worker, each with
a ms-per-chunk target and a two-hour prototype deadline; one owner reads each result, with a second review only for
the build being armed; setup failures fixed and rerun without receipts; BOARD entries three plain-English lines; an
8xH200 structural screen slot reserved every two hours; stop qualifying sub-1% flag changes.

**Disjoint file ownership and GPU windows** (qfnx, Dec 8). `docs/DESIGN.md` section 4 gives Claude (tmux `qfn-claude`)
`Cargo.toml`, `crates/qfnx-core`, `qfnx-cuda`, `qfnx-cpu`, `qfnx-server` and `scripts/`, and Codex (tmux `qfn-codex`)
`docs/QFN_SPEC.md`, `quant/` and calibration/benchmark scripts. q4x, q38x, dsx and Strata are read-only references.
The engine agent never edits the spec; spec findings go into `ENGINE_STATUS`. `scripts/gpu-lock-102.sh` refuses GPU
work on the test machine while q38x answers on :8091 unless `QFNX_GPU_WINDOW=1` is set by the window's owner, then runs the
command under `flock [local path]`; `scripts/sync-build-102.sh` cross-compiles and tests on the test machine without GPU
tests. The engine agent spawned one subagent per kernel family (dense, GDN, QSA, HC, lm_head, vision, T16Fast), each
porting from q4x/q38x and testing on the local 5090.

## Why it fits the hardware and the model

A decoder layer or a serving step is a critical path of phases whose costs can be measured and summed; owning a
phase gives an agent a number to move and a clear boundary with its neighbours. The scarce resource is GPU time (one
or two H200s for the kernel track, one 8xH200 rig for serving, one the test machine box shared with a live server), so the
structure must keep the GPU busy with experiments, not with re-verification, and must never make GPU admission
depend on a single agent.

## Results

**Muse kernel track, first round of role lanes** (Nov 1 16:27 to Nov 2 06:50 ledgers):

| Lane | Attempts | Keeps | Stacked local gain | No candidate |
|---|---|---|---|---|
| trunk | 11 | 4 | +2.35% | 7 |
| smallt | 7 | 4 | +1.47% | 3 |
| d16moe | 9 | 1 | +0.91% | 7 |
| bytes (MoE board) | 11 | 3 | +1.34% | 1 |
| cta2 (MoE board) | 11 | 1 | +0.76% | 1 |
| vjeux (attention board) | 12 | 1 | +0.68% | 10 |

The official decoder score went from 2.3162 to 2.3651. 17 of 27 decoder attempts ended with no candidate, mostly
because workers re-measured the layer from scratch, which is what the analyst lane was created to stop. Its first map
led straight to d16moe's +0.55% residual-norm keep; after that it mostly waited for the leader to change and was
replaced by the lean lane. On Nov 3 the ledgers showed about 100 agent-hours across six lanes for one confirmed speed
keep (d16moe, +0.45%), and lanes were cut to three (rw, smallt, d16moe) to save Codex credits.

**Muse serving**: official score from 1.00 to 2.7972x stock in about six days (judge run 72c9f502ee344db5 on Nov 17:
frontier ratios 2.8248 / 2.7561 / 2.8458 / 2.7633 at 1 / 4 / 16 / 32 users).

**qfnx**: from the design contract (commit [revision omitted], Dec 8 09:49) to live Qwen3.8-Flash-Next 177B serving that beat
Strata within about a day.

## Tradeoffs and pitfalls

- **Paperwork instead of experiments** (Nov 17 review of six serving agents, 04:30-07:35 PT). About 65-90% of effort
  went to receipts, hashes, reader versions and re-verification; the whole team ran two new structural GPU timings in
  three hours, both slower, and two more failed in setup, while the shared BOARD grew by 204 KB.
- **Stale stop plus single-owner admission** (Nov 18-19 forensic audit). A stop meant only for old tmux sessions was
  sent to all 8 tmux agents, including Codex-c, which alone admitted jobs on the Lium rig. The rig sat idle 8.6 h
  (Nov 18 11:26-20:00) and 8.9 h overnight (21:37 to 06:30), about 17 h in all; it was busy 3.7 h of 29.6 h (12%)
  across 39 jobs. 189 commits, a third of them ledger bookkeeping; 166 heartbeats, 111 saying the rig was idle. Both
  scored slots went to an identical build that the deduping judge returned as `duplicate`.
- **Missing evidence became waiting, not a task.** The supervisor's own words: "I treated a missing piece of evidence
  as a reason to wait when it should have become someone's task." Gates that demanded decision-grade bounds before
  any measurement kept leads on hold.
- **Rules from those audits:** no single-owner job admission; convert missing evidence into an owned task; never
  resubmit identical code to a deduping judge; scope stop instructions to the sessions they name.
- **Roles need a check.** Each structural change in EVOLUTION_HISTORY carries a revert condition; the analyst lane
  paid off once and then idled, so it was replaced within six hours.
- **Ownership gaps hide.** Three top-10 gaps had no owner until the analyst's map; ownership by shape fixed it.
- **Cost.** Six Codex lanes for a day burned enough credits that the project team cut to three; more lanes did not mean more keeps.
- **Reported gains need their baseline.** On Nov 3 one lane's keeps were judged against `base.py`, not its own
  incumbent, and were misreported as step gains (see [aa-calibrated-keep-rule](<./aa-calibrated-keep-rule.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [caoshiyi/EAT](<https://github.com/caoshiyi/EAT>)
- [Post by @RohanArun](<https://x.com/RohanArun/status/2114558502018433366>)
- [Post by @shiyi_c98](<https://x.com/shiyi_c98/status/2117240310736515510>)
- [Post by @shiyi_c98](<https://x.com/shiyi_c98/status/2117693762705203228>)

## Related techniques

- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<./idle-dram-gap-map-knockout.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Rewrite an append-only agent-evolved kernel file into kernel families plus a route table](<./consolidate-agent-evolved-kernel-file.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)

<!-- END GENERATED REFERENCES -->
