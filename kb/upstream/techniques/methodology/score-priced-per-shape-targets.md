---
id: score-priced-per-shape-targets
name: Board-price model and water-filled per-shape targets
category: methodology
secondary_categories: []
summary: Price each microsecond on each scored shape with the board's own geometric-mean formula,
  turn the leader's score into per-shape target times by water-filling against byte floors, and work
  on the shapes whose priced gap (gap to floor times board % per microsecond) is largest.
hardware:
  - H200 (sm_90a)
hardware_features: []
model_features:
  - weighted multi-shape benchmark (sliding/full layers, decode/verify, batch 1-256)
models:
  - Muse Spark challenge model
bottleneck: other
related:
  - speed-of-light-ceiling-audit
  - step-decomposition-vs-floors
  - judge-contract-model
  - hardware-fixed-cost-constant-tables
  - price-moe-floor-from-timed-routing-bytes
  - dead-end-map-of-killed-levers
  - megakernel-launch-gap-headroom-bound
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "MoE: leader's 2.326x = every shape at 1.28x floor, so bs1 (34.6 us ours vs 24.6 implied)
      and bs256 (262.3 vs 199.2) are the must-win shapes; Nov 3 gap map stopped two lanes (route
      selector, ceiling ~1.6%; MoE end balance, ~0.4%)"
lineage:
  origin: Original to the Muse kernel team (the project's directive of 2026-10-23 named the method;
    the Research agent wrote leader-feasibility.md; no outside source cited)
  credit:
    - the project team
    - Muse kernel team (Research, Dev 4, Dev 6, Dev 1)
  confidence: high
  source_urls: []
---

## What it does

The Muse Spark kernel challenge (the Open Kernel Challenge boards: MoE W4A16, attention decode, bf16 projections,
the whole decoder layer, prefill) scores a submission as a geometric mean of weighted speedups over SGLang across
several loads, each made of several shapes. A microsecond saved on one shape is therefore worth a different amount
of score than a microsecond saved on another, and the exchange rate changes as our own times change. This technique
makes that exchange rate explicit and uses it twice:

1. **Pricing.** Derive "board % per microsecond saved" for every scored shape from the board formula and our
   current judged times. Multiply by each shape's gap to its floor to get a priced gap, and rank work by it.
2. **Targets.** Take the leader's score and solve for the per-shape times that would reach it, assuming the leader
   is no faster than us where we are already near the floor (water-filling). The shapes where the implied leader
   time is far below ours are the ones that must move, and by how many microseconds.

## How it works

**The board formula.** For the decoder-layer board the Nov 3 gap map writes it as

```
board = geomean over 6 loads L of  (46*S_s + 16*S_f) / (46*Y_s + 16*Y_f)
```

with S = SGLang's time and Y = ours, for the sliding (s, weight 46) and full (f, weight 16) layer of each load. It
reproduced the 20:36 official run's 2.410275 exactly, which is the check that the formula is right before any
price is trusted. The derivative gives the price: one microsecond saved on shape i of load L is worth

```
100/6 * w_i / (46*Y_s + 16*Y_f)   board %
```

Nov 3 prices (board % per us): d1s 0.194, d1f 0.068, v1s 0.125, v1f 0.044, d16s 0.095, d16f 0.033, d32s 0.073,
d32f 0.025, v16s 0.050, v16f 0.017, v32s 0.037, v32f 0.013 (d = decode, v = verify, number = tokens). On Oct 23,
with slower times, the table (hj/knowledge/muse_decode_layer.md) read d1s 0.175, v1s 0.110, d16s 0.083, d32s 0.065,
d1f 0.061, v16s 0.047, v1f 0.038, v32s 0.036, d16f 0.029, d32f 0.023, v16f 0.016, v32f 0.012; prices drift as you
win, so recompute them after every keep. The same note worked out the best public file's (alygg77) per-load
speedups, d1 2.482, d16 2.081, d32 1.864, v1 2.431, v16 2.146, v32 2.292: d32 was the weakest load, and the sliding
layer was 58-73% of every load's time.

**Priced gap by component.** The gap map split every shape's span into disjoint pieces (attention, QKV, MoE body,
O + boundary, MoE tail, pooler + router, finish, route node, finalize, unpooler, MoE ramp), took each piece's span
increment minus its byte floor (cold ncu bytes / 4.3 TB/s), and multiplied by the shape price. Summed across shapes:
attention at T <= 32 3.59 board %, QKV 2.74, MoE body 2.60, O + boundary 1 2.34, MoE tail 1.93, pooler + router
1.61, finish 1.52, route node 1.44, finalize 1.28. The whole board at speed of light would be 3.88; the twelve
gap x price products sum to 37%.

**Floors.** The leader-feasibility v3 floor for a weight stream of S bytes is a judge-scale cold read:
c = 2.6 us + S / 4.6 TB/s for S >= 32 MB (Dev 6's measurement: 1D bulk TMA on 132 CTAs, 50 MB in 13.9 us, 64 MB in
17.0), about 3.5 us at 8 MB for every access style, linear in between. Attention full layers use the measured
128-byte-row page-size-1 gather ceiling of 3.69 TB/s; sliding layers add an inferred 1.4 us for two dependent cold
loads. The MoE research also kept an issue floor: executed warp-instructions / (132 SMs x 4 schedulers x 1.9 GHz),
quoted at 100% and at a realistic 73% issue rate.

**Three ways to read the leader's score** (leader-feasibility.md, script `feas/feasibility.py`):

- *Uniform efficiency*: the single multiple of floor the leader would need on every load. MoE leader 2.326x means
  every shape at 1.28x floor; attention 2.366x means 1.46x; bf16 1.447x means 1.06x of the BF16 floor, which is
  unrealistic, or 1.26x of a 12-bit floor, which says the leader must be coding weights.
- *Water-filling*: the leader is at min(ours, e x floor) per shape, with e chosen so the board reaches the leader's
  score. Shapes already under the line need not move.
- *Class tests*: only one class of shapes improves and the rest stay at our times. If even a class at its floor
  cannot reach the leader, the leader must be ahead on several classes at once.

MoE example from v3:

| shape | floor (us) | ours | leader, water-filled | leader faster by |
|---|---|---|---|---|
| bs1 | 19.2 | 34.6 | 24.6 | 1.40x |
| bs256 | 155.2 | 262.3 | 199.2 | 1.32x |
| bs128 | 143.5 | 202.4 | 184.1 | 1.10x |
| bs8 | 54.3 | 73.7 | 69.6 | 1.06x |
| bs16 / bs32 | 76.4 / 101.1 | 100.3 / 130.3 | 98.1 / 129.7 | <= 1.02x |

Class tests: bs1 alone tops out at 2.25 even at its floor and bs256 alone at 2.22; bs1 and bs256 together reach
the leader up to about 1.15x floor. So the leader must be ahead on both.

The earlier MoE gap decomposition in `work/moe_w4a16/RESEARCH.md` (v11 judge run b396085a, 1.734x) used a
different floor, the touched experts' weight bytes at 4.8 TB/s with no cold-read intercept. Under that floor all
six shapes at floor would score 3.31x, and the leader's 2.33x is 70% of it, the same as every shape at 1.42x its
floor (bs1 target 22.6 us against our 36.2, a needed 1.60x). The multiple of floor the leader "needs" therefore
depends on the floor model: 1.42x under the pure-byte floor, 1.28x under the v3 judge-scale floor.

**The per-board write-up.** the project's directive required each board owner, within about 45 minutes, to write to
`[local path]<board>.md`: the score #1 needs and the per-shape times that reach it (water-filled from our
judged times), the public footprints of the top 3-5 entrants (read-only), and one design priced shape by shape in
the team model whose prediction clears #1, with the cheapest decisive test and its kill line. Research produced
`number1/targets-*.md` for every board (for example, decode_layer: all shapes at floor would score 2.658x; the #1
score of 1.9353x equals every load at 1.373x floor; water-fill at 1.465x floor).

## Why it fits the hardware and the model

The score is a weighted geomean, so batch-1 decode shapes (short times, weight 46) are priced up to 15 times higher
per microsecond than verify-32 full shapes. On H200 the decode shapes are mostly fixed cost (cold ramps, dependency
edges, idle DRAM windows), so the cheap microseconds sit exactly where kernel-count and latency tricks pay, while
the big T = 128/256 shapes need compute-side work for a small price. Without the price table, teams spend days on
the shapes with the most raw microseconds.

## Results

- **Leader feasibility (Oct 23).** Named the must-win shapes per board: MoE bs1 and bs256; attention sliding verify
  b1/b16/b32 (leader 2.0-2.6x faster than us) and full v1 (2.1x); bf16 needs 12-bit coding on every shape plus the
  router (1.4-2.25x) and qkv/pooler at m128 (1.3-1.4x). The MoE gap decomposition in `work/moe_w4a16/RESEARCH.md`
  likewise put the gap to the leader at bs1 (+40%) and bs256 (+32%), with bs8-128 within 10%.
- **Gap map (Nov 3).** Stopped S3, the parallel route selector (its bound had been 2.1%; today's ceiling was about
  1.6%, and both selectors built that day lost). Stopped S7, balancing the WGS MoE end at T >= 128 (perfect balance
  recovers about half the tail, about 0.4%). Kept S4a (boundary 1 folded into O at T = 8-32) to one more paired run:
  its bound held at 0.87%, but the measured realization was a fixed-three median of 1.0005. Pointed new work at S8,
  prefetching the pooler's weights into L2 during the idle DRAM windows before it (ceiling 4.2 board %).
- It also showed PDL hiding 13-53 us per shape, and none at v32s/v32f because the cuBLASLt nodes use
  full-dependency edges.

## Tradeoffs and pitfalls

- The price depends on our current times; a table from last week overprices the shapes we have since sped up.
- The floor constant decides everything downstream. v1 of leader-feasibility calibrated the cold-read intercept at
  about 0.7 us on a kernel that streams 12-bit codes, which was wrong and retracted; v2 used 4.3 us; v3 uses the
  judge-scale 2.6 us + S/4.6 TB/s. A floor taken from one access style misprices every shape.
- Water-filling is a scenario, not an observation of how the leader built its kernels. The file now carries a
  correction (Oct 23): its shape-necessity and architecture claims are superseded by a later architecture review.
- Bounds are not realizations. The gap map applied a "x0.17 realization rate" to ceilings; the later
  [ceiling audit](speed-of-light-ceiling-audit.md) showed that factor rested on n = 8 small PDL tweaks inside noise.
- MoE rows move with the router draw (which experts are local), not with code. Under draw 2, d1s carried 2 distinct
  local experts instead of 4 and its span fell from 72.6 to 59.9 us; match the draw to the judge before pricing.
- Summing per-kernel floors in series overstates the floor; price against the judge's whole-problem speed of light
  where it exists.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<./price-moe-floor-from-timed-routing-bytes.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)

<!-- END GENERATED REFERENCES -->
