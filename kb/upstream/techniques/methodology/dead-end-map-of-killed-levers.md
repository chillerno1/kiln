---
id: dead-end-map-of-killed-levers
name: Dead-end map of measured and killed levers
category: methodology
secondary_categories:
  - gemm-gemv
  - launch-fusion
summary: Keep one consolidated, capped list of levers that were measured below their bar, each with
  its numbers, the base it was measured on, and the reason it died, so agents and engineers don't
  retry them unless they can say why that reason no longer holds.
hardware:
  - AMD MI325X (gfx942)
  - H200 SXM (sm_90a) 8x NVLink
hardware_features:
  - PDL
  - L2 prefetch
  - instruction cache
  - __grid_constant__
  - HIP graphs
  - VGPR pressure
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - predict-confirm-kill-lever-budget
  - retro-prediction-ledger-assumption-citations
  - ledger-audit-against-receipts
  - agent-team-organization
  - agent-search-diversity-anti-stall
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "dense-GEMV restructurings killed: best 2.94 TB/s (q_b) and 2.53 TB/s (wo_b) at 8 tokens vs
      3.5 TB/s kill line; most AMD runner levers below their 1-3% whole-step bars"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: decode-layer traps list distilled from ~789 measured leads; e.g. side streams 2.1-35 us
      slower, route-node deletion lost 13-22 us
  - project: muse-serving
    status: default
    date: 2026-11-18
    result: "Nov 17-19 component kills on the AF base: router cast+top8 -8.448/-24.880 us vs >=3 us bar;
      FlashInfer 0.7.2 BF16 QKV slower (M16 20.576 -> 29.120 us)"
lineage:
  origin: Original to the project's projects. The traps/leads files and their retry rule were written
    by the project's Muse kernel team; the dsx kill lines come from the predict-then-confirm budget
    practice in dsx's AMD runner notes and a Codex six-hour optimization session.
  credit:
    - the project team
    - Muse kernel team agents
    - Muse serving team agents
    - Codex dsx AMD session
  confidence: high
  source_urls: []
---

## What it does

When many agents (or engineers) optimize the same code for weeks, the same tempting ideas come back: fuse the router,
add a side stream, prefetch into L2, deepen the ring. Each one was already measured and lost. A dead-end map is the
file that stops the rerun. Every entry names the lever, the base it was measured on, the measured cost against its
bar, and why it died. The map is read before each attempt.

## How it works

The Muse kernel team's version is the most developed. `hj/knowledge/muse_decode_layer-traps.md` is headed
"mechanism-level dead ends with their measured cost; at most 30". Its rules:

- Each line gives the base file it was measured on (a SHA prefix, attempt or candidate name) and the source line.
- "A trap can be retried only by naming the reason it died and why that reason no longer holds."
- Per-entry evidence is audited (`hj/research/traps-audit-1102.md`).
- The companion `-leads.md` file holds open leads, ranked. Agents claim a lead by adding "(claimed: <family> <date
  time>)" and replace the claim with the measured result. When a lead is built and kept, or measured dead, it moves
  out of leads and into traps.

The cap at 30 entries forces consolidation: entries describe mechanisms ("side streams of any kind"), not single
candidates.

dsx's version lives in its runner notes as budget items. Each item states the measured cost, the bottleneck, a
predicted gain, a confirming microbenchmark and a kill line, then records the result in place. The Codex AMD session
wrote each experiment (E5-E25) with its prediction and a reject threshold before running it.

## Why it fits the hardware and the model

The map is hardware-specific by design: a trap measured on H200 with PDL and 132 SMs does not transfer to an MI325X.
Each entry therefore carries its base and machine. The method pays off most where many small levers each promise
under 1-3% and noise is close to that size, which is the late stage of every decode-optimization campaign here.

## Results

**dsx on MI325X (2026-10-23).** Dense products for 1-16 tokens took 4.75 ms of a 22.1 ms B=8 step (~8.0 GB at
~1.7 TB/s; floor at 5 TB/s 1.6 ms). The budget predicted 2.5-3 ms/step (~12%) from a kernel that keeps >= 40 KB per
CU in flight, and set the kill line at 3.5 TB/s on a standalone wo_b microbenchmark (5120 x 8192 FP8, 8 tokens).
Result: killed. At 8 tokens the best variants reached 2.94 TB/s (q_b, 2 tiles per wave sharing activation loads) and
2.53 TB/s (wo_b), against 2.77 / 2.41 for the current structure. Loading whole k-slices first or partial sums without
atomics did no better. wo_b fell to 3.78 / 2.41 / 1.47 TB/s at 1 / 8 / 16 tokens, and small products (wq_a 6.5 MB,
sh_w1 11.8 MB) stayed at 1-1.7 TB/s, which only fusing products would fix.

**dsx AMD six-hour session (Codex, 2026-10-24/25).** B4 baseline ~16.1 ms/step (expert gate/up 2.89 ms, down
1.72 ms). Rejected: BF16 BLAS at 4 tokens (E5, `DSXA_BBLAS_MIN=4`), batch graph replay (E6, regressed the speculative
workload), expert k-split sweep (E7), separate single-token expert entry (E8, `DSXA_XG_SPLIT=1`, adds 80 launches per
step), the performance governor (E10: clocks already ~2042 of 2100 MHz, at most ~3% possible), dense prefetch U1/U4/U8
(65.7 / 64.4 / 62.1 vs 65.6 / 65.4 TPS), and CPU sampling micro-tweaks (preallocation ~778 vs ~780 us native exp;
degree-9 exp approximation ~888 us). Later screens the same night also died: higher native-FP4 target placement
(5186 native / 10174 CB3 experts) gave 377.90 / 360.17 aggregate TPS with TTFT 6.83 / 6.74 s against the baseline
placement's ~365-424 and ~5.3-5.9 s, so more FP4 was rejected for the prefill loss; a BF16 draft observe boundary
(altered draft rounding) replayed at 374.31 aggregate vs 393.37 / 379.36 baseline; MTP graph capture regressed to
148.12; and a longer trained draft block (K7) fell to 119.21 aggregate TPS against native K5's 390.06. One budgeted
item was a bound, not a loss: `batch_verify` cloned every slot's whole Engram history to use only its last n-gram
tokens (~16 MB per verify step at B=8 x 256K, estimated 0.3-1 ms CPU), and E3 bounded the copy to the n-gram tail.

**Muse kernel decode-layer traps (H200).** Measured losses include deleting the route node with a serial top-8 in a
neighbour (13-22 us, 5.5-7.5% at d1), native top-8 replacement (0.5-8% worse), static cyclic MoE items (-2.09%),
head-owned decode1 without split merge (7.2-35.2 us worse), row-TMA KV gathers (+26.5-74.1 us), entry-PDL O32 prewait
(QKV end 8.86 -> 9.30 us), prewait deeper than 2 stages (+0.5-8 us), side streams (2.1-35 us slower, each join >= 2
us; the harness also forbids them), L2 prefetch from inside attention (2.6-5.1 us slower), stream-K saturating near
96 CTAs, an unfenced one-kernel layer that crashed, and persistent-kernel edges within 1.4-2.7% (a last-arriver
global edge costs 1.35 us against 0.56 us for an empty PDL boundary). Early PDL triggers at T<=8 saved <=0.74 us, and
running the T1 unpooler co-resident with the MoE tail lost (.948-.990). The same map records
small keeps: post-QKV attention PDL (+0.746% sliding v1), an evict-last 6 MiB unpooler prefetch (+0.557% d1),
`__grid_constant__` cutting the route stub 4.2 -> 0.6 us, and an instruction-cache cold-start cost of ~18 ns per line
(38.6 KB of dead code cost +7.4 / +8.6 us on big kernels). Exp throughput was not the limit at small T (XU 1.74-17.34%
active).

**Muse serving (Nov 17-19, H200 TP8, exact AF base).** Router004642 cast+top8 fusion saved -8.448 / -24.880 us at
16 / 32 rows against a >= 3 us requirement (kill). Plain-BF16 QKV via FlashInfer 0.7.2 was slower at every pair (M16
20.576 -> 29.120 us, M32 21.168 -> 41.120 us). QKV prefetch saved 1.568 / 1.840 and 2.128 / 1.552 us against a 2.5 us
bar. The independent KV-head graph failed raw BF16 output checks. Original-prefix prefetch moved walls +2.25 / -0.06 /
-0.71 / +0.31% (excluded). Normalization fusion saved 0.0467 ms per layer as a component but regressed the stack at
every load (parked). Astra's seven-case skinny GEMM saved 1.312 / 1.520 us (M24 pooler / unpooler), below its 0.200 ms and +0.5%
release gates. An unpooler-only replacement was held: even a complete 5 us replacement modeled only 0.137 / 0.143 ms,
below the 0.200 ms gate. Stopping the WGS sync was also measured below its bar.

## Tradeoffs and pitfalls

- Component savings are not additive. Matched whole-stack walls after each landing are the arbiter (Muse serving
  normalization: component win, stack loss at every load).
- Kernel microbenchmark gains rarely matched end-to-end coding replays on the AMD runner.
- An entry without its base goes stale silently: a trap measured before a big restructure may no longer hold, which is
  why the retry rule asks for the reason it died, not a ban.
- An uncapped list stops being read. The 30-entry cap keeps it to mechanisms.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)

<!-- END GENERATED REFERENCES -->
