---
id: speculative-benchmark-normalization
name: Normalize speculative-decoding benchmarks for acceptance luck
category: methodology
secondary_categories:
  - speculative
summary: Rank speculative builds by verify-cycle time (cycle_ms_p50), per-request cycle counts and
  tokens per unit of acceptance, on fixed real-prompt token files, because acceptance varies run to
  run and swings raw tok/s by several percent - more than most kernel changes are worth.
hardware:
  - 8x H200 SXM (Muse serving)
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P (q4x)"
hardware_features: []
model_features:
  - speculative decoding whose acceptance depends on content and sampling (DFlash2 block drafter,
    MTP)
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2
  - Qwen4-35B-A3B
bottleneck: other
related:
  - interleaved-paired-ab-order-swap
  - aa-calibrated-keep-rule
  - early-eot-output-gate
  - speculation-upside-oracle
  - fair-cross-engine-benchmark-config
  - teacher-forced-ab-decode-timing
  - eplb-live-routing-placement-rebalance
  - perf-regression-check-per-gpu-baselines
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: per accepted token, the 1-user leader next-sp (53.4) was the slowest of five builds (next5l
      58.5); EPLB settled as +0.1% raw / +1.0% per accepted token, inside noise; normalization fix
      moved stack-final 2.716 -> 2.705
  - project: q4x
    status: default
    date: 2026-12-05
    result: replaced a synthetic bench prompt whose acceptance swung 2.6-7.7 tokens/step across builds;
      live 3-run means code_rust ~245, code_python ~236, prose ~205 tok/s
lineage:
  origin: Original to the project's projects (Muse serving supervisor lessons 80, 94, 100, 105-107,
    110; q4x wave-4 Claude session); no outside source cited
  credit:
    - the project team
    - Muse serving team (Codex lanes, Dev B, Claude W2)
    - q4x Claude session
  confidence: high
  source_urls: []
---

## What it does

With speculative decoding, wall-clock speed = (tokens accepted per verify) / (time per verify cycle). The first factor
depends on the text being generated and on the sampling draw; the second is what an engine change actually affects.
A raw tok/s number mixes both, and the acceptance part is noisy: on the Muse serving stack one later-turn trajectory
that copied itself accepted 7.5 tokens per step against 4.2 in another run of the same code. So builds are ranked by
the per-cycle part, on inputs that hold the acceptance part fixed.

## How it works

**1. Cycle time instead of score.** Server logs give the time of every verify cycle (draft graph + verify graph +
accept). Compare `cycle_ms_p50` at each load against the incumbent on the same node. Cycle time repeated to 0.3%
across three fresh servers while acceptance moved 3.775 / 4.114 / 3.803.

**2. Per-request cycles for normalization.** To turn a wall into "what this build would do at a fixed acceptance",
count each request's cycles as sum(tokens / acceptance) per request. The first `final_check` used 2,860 / mean
acceptance, which undercounts when acceptance varies across requests (one 1-user run ranged 2.62-13.75 tokens per
verify). Fixing it moved stack-final from 2.716 to 2.705 and a2 from 2.657 to 2.697.

**3. Normalize against what sets the wall.** At 4 users the wall is set by the slowest slot. `final_check` had
subtracted the mean slot's cycles, so a run with lucky acceptance read 1.4% slower at an equal cycle time (speed3).
If a prediction disagrees with both the cycle p50s and the raw walls, check the model first.

**4. Occupancy-aware accounting.** Separate cycles where the batch was full from cycles that included prefill stalls:
at 32 users the next5l controls had all-cycle medians of 30.0-32.4 ms but full-occupancy medians of 28.8-29.3 ms.

**5. Per accepted token for 1-user judge checks.** Divide tok/s/user by the judge-reported mean acceptance before
ranking. A 0.1 change in the judge's rounded acceptance moves 1u by about 2.5%.

**6. Fixed inputs.** On Muse, a fixed-history token-ID native client replays identical histories for controls. In q4x,
`Q4X_BENCH_TOKENS=<file>` makes the built-in bench read whitespace-separated token ids produced with the model's
tokenizer and chat template (token counts matched the live server) instead of the synthetic prompt
`((i*7919 + 17) % (min(vocab, 65536) - 32) + 16)`. Live HTTP suites (code_rust, code_python at T=0 and T=1, prose,
cold 1.7K, needle 5.75K / 11.5K) run three times each to get a spread.

**7. Screen for environment faults.** `late_slow_scan.py` checks every 1u wall for an intermittent per-server slowdown
on Lium where turns 3+ of a conversation run 30-55% slower than turns 0-2.

## Why it fits the hardware and the model

DFlash2 and MTP acceptance depend on how repetitive the output is, which varies by prompt, turn and seed. On 8x H200
the decode changes under test moved the cycle by fractions of a millisecond to about 11 ms (pooler split -0.94 ms,
verify window 6 -10.8 ms at 32 users), while the resolution between two single 1u runs of one build was about 6%.
Speed2's 1-user cycle was 6.8% faster than its control, yet its acceptance was 4.24 against the control's 7.50, so
LINEAGE.md keeps wall, cycle and acceptance as three separate numbers. On q4x's
2x RTX 3090 the synthetic prompt made acceptance range 2.6-7.7 tokens/step across builds, so per-step tok/s from
the built-in bench compared how predictable the generated text was, not the kernels.

## Results

| Finding | Numbers |
|---|---|
| Raw 1u walls follow luck | same code accepted 7.5 vs 4.2 tokens/step on a later turn |
| 1u resolution between two single runs | about 6% (acceptance 3.775 / 4.114 / 3.803 on three fresh servers, cycle within 0.3%) |
| Per accepted token ranking (Nov 15 judge 1u checks) | next-sp 53.4 (acceptance 4.4) slowest; bhsda 57.0, speed3 56.8, next5l 58.5, prod2-coarse 58.4; the raw ratios had ranked next-sp first |
| EPLB settled (lesson 106) | next5l without EPLB 10,617 tok/s/GPU, 230.4 tok/s/user at acceptance 3.9 (59.1 per unit) vs with EPLB 10,609 / 234.0 at 4.0 (58.5): +0.1% raw, +1.0% per accepted token, inside run-to-run noise (3.78 vs 4.11 acceptance on two fresh servers); EPLB kept, at a cost of 0.7 GB memory headroom |
| Judge 1u checks vs stock (lesson 103) | next-sp 1.695, speed3 1.577, next5l 1.642, prod2-coarse 1.588; single 24-turn samples with acceptance 3.8-4.4 |
| Late-turn slowdown screen (lesson 110) | absent in all 12 stored next5l runs, present in 9 runs of other builds; the same patch can run clean on another server; cause unknown |
| Lane verdicts reversed (Nov 12-13) | lanes judged by 1-run score rejected real cycle cuts (pooler split -0.94 ms; verify window 6 -10.8 ms at 32 users) and passed a slower HiCache write_back on acceptance 5.18 |
| q4x live baseline, 3-run means | code_rust ~245, code_python ~236, prose ~205 tok/s |
| What sets the luck on Lium (research pass Nov 16 06:30) | same next5l build, six 1-user full runs: share of replies >= 50% copied from earlier turns 11.5 / 21.8 / 25.6 / 33.3 / 33.3 / 38.5% gave mean acceptance 3.98 / 4.37 / 4.34 / 4.84 / 4.97 / 5.18, while fresh replies (< 20% copied) stayed at 3.33-3.50; Form A read 7.03 at a 53.8% copy share and 5.13 at 32.1% |

The mechanism behind the luck on the Muse workload was measured on 2026-11-16 (`research/live/2026-11-16-0630.md`,
scripts in `research/live/accept-1116/`). In own-history later turns the model often re-emits its previous turn's
reasoning almost verbatim, because the next user message is a replayed tool output that never answers it. Replies
whose words fall >= 50% inside an 8-word span already in the conversation accepted 5.4-9.3 tokens per verify; replies
under 20% copied accepted 3.2-4.2. Each fresh server's trajectory draws its own copy share, and that share alone
moves the 1-user mean. Replaying block-16 histograms at a 7-draft cap, fresh replies lost only 4.2-6.0% of tokens per
verify and copied replies 25-39%, so draft depth past 8 mostly pays on copied text. The same pass first concluded
that the judge behaved like a low-copy workload; at 9:00 AM it withdrew that claim after finding the judge's
acceptance fits SGLang's server-side accept length (tokens / verify steps), not the harness's per-request mean
(`research/live/INTEL.md`, Nov 16 ~9:00 entry). The run-to-run copy share stands; compare drafter changes on fixed
histories or per accepted token, and report the copy share next to any acceptance number.

## Tradeoffs and pitfalls

- Cycle time is a proxy: it ignores changes that alter acceptance itself. If acceptance differs systematically by
  build, that is a separate question from per-step speed and needs its own test (lesson 105).
- **How large acceptance luck is, per load (Muse, Dev D, Nov 13).** Over 261 recorded loads the mean accept length
  per run had an SD across runs of 0.49 at 1 user on stock (mean 4.43), 0.35 at 4 users and 0.16 at 16 and 32 users.
  One run's acceptance is uncertain by about 10% at 1 and 4 users and about 5% at 16 and 32, so an official score can
  move that much on acceptance alone, and two checks of the same build can differ by it. The workload is greedy
  (temperature 0), so equal outputs give equal accept lengths, but two stock runs gave different text for the same
  first-turn prompt in 95% of pairs: every run draws different conversations. An apparent 3% later-turn acceptance
  loss on one stack shrank to within 2% (under 2 standard errors) once two more runs per load were added; the 1-user
  load is a single conversation, whose later turns read 4.48 on stock and 3.93 on every stack together.
- **Do not quote a cycle gain as a score gain without equal acceptance.** Dev A's run 6 readings of 1.173 (1 user)
  and 1.043 (4 users) also carried 4.58 accepted tokens per cycle against stock's 3.72; at equal acceptance the same
  cycle cut was worth about 7% of wall at 1 user and 2% at 4.
- Below about 6%, a 1u claim needs a fixed-history control or the cycle proxy, never a raw single-run wall or a single
  judge check (lesson 107).
- Different measurement setups disagreed: Lium full ladders called EPLB and the helpers big 1u wins (+51.9% wall for
  noeplb) while judge checks did not; until a same-patch judge A/B settles it, trust the judge over Lium for 1u.
- Check that a lane is running at all: one Muse lane failed every start for 11 hours ("Argument list too long") and
  nobody looked (lesson 80).
- q4x remote-run gotchas found while building the live bench: background servers launched over ssh hold ssh's pipes
  (use tmux or setsid with every fd redirected); background jobs of non-interactive shells ignore SIGINT (use
  SIGTERM); `pgrep -f` matches the ssh command itself (use `pgrep -x`). Test servers ran on port 8091 so untested
  binaries never served production traffic.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Per-request early-EOT output gate vs stock](<./early-eot-output-gate.md>)
- [Speculative-decoding upside oracles before building a drafter](<./speculation-upside-oracle.md>)
- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Quick perf regression check against per-GPU baselines](<./perf-regression-check-per-gpu-baselines.md>)

<!-- END GENERATED REFERENCES -->
