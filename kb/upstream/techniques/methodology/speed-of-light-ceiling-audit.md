---
id: speed-of-light-ceiling-audit
name: Independent ceiling audit against the judge's speed of light
category: methodology
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: A read-only skeptical reviewer checks every "at the floor / no headroom" claim against the
  whole-problem speed of light the judge itself computes, labels each cost term measured or inferred
  and each floor piece hardware or design, and shows when summed per-kernel floors are properties of
  the current kernel split rather than of the problem.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PDL (griddepcontrol)
  - TMA bulk reads
  - wgmma tensor cores
model_features:
  - decoder layer of a MoE model with pooler/unpooler around the experts
  - sliding and full attention
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - score-priced-per-shape-targets
  - step-decomposition-vs-floors
  - independent-critics-before-code
  - ledger-audit-against-receipts
  - judge-contract-model
  - fixed-cost-decomposition-streaming-kernel
  - pdl-chain-vs-megakernel
  - megakernel-launch-gap-headroom-bound
  - sync-primitive-edge-cost-microbenchmarks
  - ncu-executed-instruction-census
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: showed decode-1 sliding class floors summing to 56.1 us against a judge SOL of 40.0 us, and
      the MoE floor alone (155.2 us) above the whole verify-32 layer's SOL (143.8); ours ran
      1.5-2.7x SOL vs leaders ~1.6x; ranked five levers worth +1-5% board each
lineage:
  origin: Original to the Muse kernel team (an independent read-only reviewer agent commissioned by
    the supervisor)
  credit:
    - the project team
    - Muse kernel supervisor and reviewer agents
  confidence: high
  source_urls: []
---

## What it does

Agent teams that have worked a kernel for days tend to write a floor table, find themselves near it, and stop. The
floor is often their own decomposition: each kernel's byte floor plus a cold ramp, summed in series, with a discount
factor applied to every new idea. This technique is a separate, read-only review that tests those claims against a
floor the team did not choose, the judge's `speed_of_light_ns` (max of bytes and FLOPs over the whole layer), and
against the team's own receipts.

## How it works

The reviewer reads the notes, ledgers and toy sources, runs no GPU jobs, and checks five things:

1. **Kind of floor.** Compare (a) per-class floors summed in series, each with its 2.6 us cold ramp at 4.6 TB/s,
   with (b) the judge's SOL for the whole layer. If (a) > (b), the "floor" is a floor of the split, and fusing or
   overlapping classes is the lever.
2. **Clock and peak assumptions.** The prefill team used the 989 TF/s spec value (at 1.83 GHz); the judge logs a
   1,980 MHz max and nobody had measured the clock under load.
3. **Idle resources, not idle gaps.** "1.4% idle" counted gaps between kernels. Memory-bound kernels (about 1.56 ms of
   boundaries, SwiGLU, routing_concat, combine, gather, rmsnorm per prefill case) leave the tensor cores idle; GEMMs
   leave HBM idle. Count which resource is idle during each kernel.
4. **Statistics behind discounts and slopes.** Check n, units and noise. The x0.17 "realization" discount was a median
   of n = 8 mixed-unit predictions of 0.1-0.4% against +-0.1-0.3% noise (one row was one build in two harnesses, not a
   prediction), all small PDL/eviction tweaks; applied to a structural +3% idea it yields +0.5%, under the 1% bar by
   construction. The MoE "instruction count is binding" claim rested on +4 SHF per tile costing 12-14%, but those
   arms reshuffled the loop (op-order similarity 0.11-0.20); measured removals said otherwise (15% fewer instructions
   moved time +1.0%; removing polling gave x1.002), and ncu showed 38-59% issue active with no saturated pipe.
5. **Measured vs inferred terms.** For each term in an "explained cost" ladder, label it measured (and on what:
   in-layer, alone, or on a toy) or inferred (a residual), and label each floor piece hardware/judge or design.

The output is a ranked list of the weakest claims, each with the cheapest measurement that would settle it.

**Explained-cost audit of decode-1 sliding** (77.6 us judged, 78.6 graph-cold, floor 34.1):

| piece | status |
|---|---|
| layer time, per-phase alone/ring times, the 17.6 us excess | measured |
| attention +4.3 split (release 0.8, q/k/v trip 0.8, tile 1.3, publish 1.2, merge 3.0) | measured (per-CTA globaltimer stamps) |
| ~5 us cold intercept per kernel | measured for a single cold kernel alone (3-point fit at 6.3 / 28 / 50 MB) |
| ~1.4-1.7 us per dependency point | measured on the toy only (ring probe, 11 / 6 / 3 phases: 57.5 / 49.0 / 44.0 vs one pass 42.9) |
| "~26 us is structure" | inferred residual (43.5 gap minus 17.6 excess) |
| "PDL recovers ~23 us" | accounting that mixes PDL with every other overlap |

Two terms were mislabelled. About 9.3 us of the gap is the HBM read curve: the best one-pass cold read of the same
167.5 MB takes 43.4 us (TMA ring, S=8), against a 34.1 floor that assumes about 4.9 TB/s; no design reaches that under
the judge's cold start, so it is the closest thing to a hardware term. The remaining 14-17 us behaves like phase count
(toy: 11 phases +14.6 us over one pass, 3 phases +1.1), which is a design property. The cold intercept and the
per-point cost overlap inside a PDL chain, so quoting both double-counts. Of the 11 dependency points only 4 are true
all-to-all; tail skew comes from static per-CTA byte ownership with uneven per-SM bandwidth (MoE probe exits 14.7 us
median, 18.0 max).

Terms that do hold as hardware or judge: cold L2 after the flush, the read curve below nominal, the first graph node
not refunded (about 1.1 us), `griddepcontrol.wait` meaning the whole predecessor grid is done and flushed, and real
data dependencies.

## Why it fits the hardware and the model

On H200 with a cold L2 per call, small-batch decode is dominated by fixed costs (ramps, edges, tails), and those are
exactly the costs a per-kernel floor table bakes in. The judge's SOL is computed once per shape over the whole layer,
so it is the only floor that does not depend on how the work was split.

## Results

| board / claim | team's view | audit |
|---|---|---|
| prefill, "~80% of floor" | series floor 6.84 ms | judge SOL 5,663 us; ours 1.7-2.4x SOL (turn 1 2.44x, turn 4 1.87x, first turn 1.74x), leaders 1.4-2.0x |
| decode layer, "+24% bound" | class floors | decode-1 sliding floors sum to 56.1 us vs SOL 40.0; verify-32 sliding MoE floor alone 155.2 > layer SOL 143.8; ours 1.5-2.7x SOL, leaders ~1.6x |
| MoE, "instruction floor" | instruction slope | slope was a scheduling artifact; ncu 38-59% issue active |
| MoE bs1 | "no single lever > 2.7 us" | the pieces are not independent; overlapping compute with the stream removes dependency, math and decode exposure together (up to ~7 us) |

Top five levers named (estimates, not results): turn-1 prefill MoE as one persistent grouped launch over its 13
experts (296 us for 107 GFLOP, 2.7x floor; board +2.7-4.7%); overlapping first-turn memory-bound kernels with GEMMs on
two streams (+1.2-3.0%); tracing the never-traced turn 4 (19.8% padding, router at about 207 TF/s; +1.4-2.2%); MoE
bs256/128 scheduling terms in moe_rs (tails, permute, routing; MoE board +3-4%); decode-layer fixed costs via one
persistent pass or next-kernel L2 prefetch under PDL (+3-6% layer). Untested mechanisms named by the second audit:
the persistent toy (sub_ring.py mode 2) lost 13.5 us that its design says should not happen (56.9 vs 43.4) and had no
stamps; a deferred-scalar RMSNorm (producer writes x*g plus one atomic partial sum of squares per CTA, consumer
applies rstd in its epilogue) was never built; the captured graph's node count was never taken; the in-call
warm-weight ceiling per boundary was never measured for decode. The Oct 26 NOTES record the follow-up probe: v72's
captured d1 sliding graph has 13 nodes, all kernels.

## Tradeoffs and pitfalls

- An audit only helps if the reviewer is independent of the team and limited to reading; the value is in refusing
  the team's framing.
- "Megakernel lost" referred to a toy with grid-wide barriers; no real-kernel megakernel had been built. Check what a
  kill was actually tested on.
- Efficiency depends on the box: one prefill replay on the fast-path box took 8,863 us where the judge timed 9,697,
  and the gap was never reconciled.
- Rules questions are not levers: the routing tolerance (8% fewer local routes allowed) would cut MoE FLOPs, but
  biasing ties on purpose was left for the project team to decide.
- The audit's board-% estimates are bounds from arithmetic on receipts, not measured gains.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Independent critic review before implementation](<./independent-critics-before-code.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<./fixed-cost-decomposition-streaming-kernel.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<./sync-primitive-edge-cost-microbenchmarks.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)

<!-- END GENERATED REFERENCES -->
