---
id: memory-placement-timing-noise
name: Memory-placement (L2 slice / pad) noise model for small-shape timing
category: methodology
secondary_categories:
  - low-level-gpu
summary: Identical code reads 1.6-3.6% apart on latency-bound shapes because its buffers land on
  different physical L2 slices and DRAM channels, so model noise per placement, cluster and layout
  pad, randomize placement across arms, run A/A controls, and treat gains under about 1.5% at a
  single layout as no result.
hardware:
  - H200 (sm_90a)
hardware_features:
  - L2 slice hashing by physical address
  - DRAM channel interleave
  - 2 MB pages
model_features:
  - split-KV attention merge counters and accumulators
  - MoE expert regions
models:
  - Muse Spark challenge model (decode_layer, attention, MoE, BF16 projection boards)
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - interleaved-paired-ab-order-swap
  - local-judge-replica
  - judge-faithful-timing-replica
  - l2-cold-weight-rotation-benchmarks
  - pin-prepare-time-autotune-choices
  - contest-rules-gray-area-review
  - cuda-graph-lifetime-safety-rules
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-28
    result: "Six workspace allocations of one module: decode 1 full 13.09-13.41 us (2.2-2.4% spread,
      ranking repeats); explained WSPF/FINWARM 'gains' of 1.02-1.035 and vjeux v2 small-shape
      'gains' of 1.4-2.9% as bias"
  - project: muse-kernel
    status: experimental
    date: 2026-11-03
    result: +3 MB of prepare scratch made the layer 0.5-1.3 us slower with identical SASS; official runs
      of one file span 2.40-2.47 (sd ~1.1%); open, parked
  - project: muse-kernel
    status: experimental
    result: Unchanged file 1.4866-1.5201 over 4.5 h; 4 submits in 50 min spread 1.6%; cluster offset
      +0.9 to +1.8%; random 0-32 MiB pad moves paired results 1.5-2.5 us at v32
lineage:
  origin: Two independent sources. the project's Muse kernel team found the workspace-placement effect
    in attn-prof on 2026-10-28 and logged the +3 MB scratch anomaly on 2026-11-03. The judge noise
    model with random layout pads and same-cluster A/Bs is from the alygg77 team's public
    okc-muse-spark-kernels repo (H200_MEASURED_FACTS.md).
  credit:
    - the project's Muse kernel team (attn-prof, hj Codex lanes)
    - alygg77 team
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

On H200, a kernel's time on small, latency-bound shapes depends on where its buffers physically sit. The L2 is split
into slices addressed by a hash of the physical address, and DRAM channels interleave by address too. A workspace
whose atomic counters land on a slice far from the SMs that hit it, or two hot buffers that collide on one channel,
make the same code slower. The virtual address does not show it, and every new process or allocation order gets a
different placement. Small A/B differences can therefore be placement luck. This page is the noise model and the A/B
discipline that follows from it.

## How it works

**A/A test of placement (attn-prof, Oct 28).** One module, one input set, six workspace allocations, one CUDA graph
each, timed round-robin in two passes. Decode 1 full read 13.09 / 13.30 / 13.23 / 13.17 / 13.41 / 13.15 us, then 13.09
/ 13.25 / 13.17 / 13.15 / 13.38 / 13.12 us: a 2.2-2.4% spread with the same ranking both passes. Decode 1 sliding
spread 2.3-2.5%. All six counters sat at the same offset inside their 2 MB page (0x020800), so the difference came
from physical-address bits above the page offset, which pick the DRAM channel or L2 slice of the merge's counter and
accumulator lines. That explained the per-arm bias in the team's `ab` and `abm` harnesses, where each arm keeps its
own workspace for the whole run: two arms of identical code read 1.6-3.6% apart, and even the order-symmetric `abs`
mode read 1.006-1.018 on an A/A. Big-shape A/A stayed within +-0.3%.

A second test (`scratch_place.py`) re-allocated the workspace 8 times with fresh inputs and graphs: decode 1 sliding
medians spread 3.1% and decode 1 full 3.8%, but the same counter address recurred with different times (0xe0620800
read 7.36 and 7.14 us). So with fresh inputs the spread followed the inputs' and graph's placement, not the
workspace's. Since the judge allocates the inputs, that part is not a lever; it is the per-arm noise floor of any
single-process A/B on these shapes. Until it was controlled, the team treated small-shape differences under about 2%
as unmeasurable in that harness. The judge's own noise was larger still: identical v298 code checked at 1,432.0,
1,459.8 and 1,472.6 us.

**Judge noise model (alygg77 team, H200_MEASURED_FACTS.md).** Measured against the official judge:

- An unchanged `muse_bf16_proj` file read 1.5201, 1.5115, 1.5065 and 1.4866 over 4.5 hours, a 2.2% spread.
- Four submits of one unchanged file in about 50 minutes spread 1.6% (1.5443, 1.5410, 1.5502, 1.5259), about 0.8%
  single-run noise.
- The judge's two clusters (`sfo3`, `sfo3c`) differ by a common offset: on the MoE board, loads a candidate did not
  change moved +0.9% (d1), +1.8% (d16) and +1.2% (v1) across clusters. A cross-cluster comparison showed +4.19% for a
  BF16 candidate whose same-cluster gain was about +2.4%.
- The judge records a different layout pad each run (`prepare_pad` from 0.85 to 30.5 MB in 512-byte steps). With a
  random 0-32 MiB pad before each arm's `prepare()` over 4 pad seeds, one candidate's paired result moved by up to
  1.5-2.5 us at v32 and 0.6-0.9 us at d1, v1 and d32, while A/A noise inside one process stayed within 0.65 us.
  Their conclusion: a single-layout result smaller than about 1.5 us at v32 (0.7 us at d1, v1, d32) is not a result.
- Growing one `prepare()`-time scratch buffer by 3 MB made d1 and v1 slower by 0.5-1.3 us with identical SASS;
  putting the same data into unused rows of an existing buffer removed the loss.

**Resulting A/B discipline.** Randomize placement per arm (random pad before `prepare()`, several pad seeds, or
re-place each child's state several times from many copies as the team's `hj/judge.py` does), compare only within one
cluster or box, interleave arms in symmetric order, and run A/A controls with the same harness to set the floor.
The team's keep floors from A/A runs were 0.3-0.5% per board on the replica judge after re-placement (see
[local-judge-replica](<./local-judge-replica.md>)).

## Why it fits the hardware and the model

The effect is largest where a kernel's time is dominated by a few latency-bound accesses: split-KV merge atomics,
small-shape decode at batch 1, MoE regions with few rows per expert. Bandwidth-bound large shapes average over many
slices and channels and show much less spread. The team's own anomaly log (A1, A2) on the decode layer and the alygg77
team's same effect on MoE and BF16 boards suggest it is a property of H200 and the judge's allocation, not of one
kernel.

## Results

| Measurement | Value |
|---|---|
| Six workspaces, decode 1 full (team) | 13.09-13.41 us, 2.2-2.4% spread, ranking repeats |
| A/A between arms in `ab` (team) | 1.6-3.6% apart; order-symmetric `abs` still 1.006-1.018 |
| Small "gains" explained as placement bias (team) | WSPF/FINWARM 1.02-1.035; vjeux v2 small-shape 1.4-2.9% |
| +3 MB prepare scratch, identical SASS (team A2; alygg77) | layer 0.5-1.3 us slower |
| Official runs of one decode file (team) | 2.40-2.47, sd about 1.1% |
| SGLang's own baseline time on verify-16 shapes | moves up to 10% between runs, from the router draw |
| Unchanged file over 4.5 h (alygg77) | 1.4866-1.5201 (2.2%) |
| Layout pad effect on paired results (alygg77) | up to 1.5-2.5 us at v32, 0.6-0.9 us at d1/v1/d32 |

Measured bias-free, WSPF + FINWARM read 0.995-1.000, so their earlier "gains" were placement. Decode 1 sliding in the
six-workspace test spread 7.07-7.26 us (2.3-2.5%).

Anomaly A1 (a word-exact composition that ran decode-1 full at 0.975-1.0007 against base) was not reproduced over 4
placements and 2 router draws. A2 was parked because the grown tensor and source pair could not be recovered.

## Tradeoffs and pitfalls

- The team considered exploiting placement: time K candidate workspaces at startup and keep the fastest, worth roughly
  +0.4-0.6% of score on small shapes only. It is autotuning on allocation luck, a gray area under the rules, and was
  left for the project team to decide and not done. The replica judge's A/A stability test fails any file that picks routes by
  timing in `prepare()`.
- A related harness bug inflated small-shape numbers the same night: graphs captured on a temporary input dict that
  was freed on return replayed reused or unmapped memory. Results from `sweep`, `prof` and `fileab.py` before the fix
  were suspect near parity; `ab` compared outputs before replay and was safe. Keep graph inputs alive for the graph's
  lifetime.
- Cross-cluster or cross-box comparisons can fake a gain of several percent. Compare like with like.
- Moving data into an existing buffer instead of allocating a new one can recover a placement loss, but the mechanism
  (allocation layout, TLB, L2 set placement) was never isolated. The anomaly log's open hypothesis for A1 and A2 is
  that identical device code times differently with buffer placement (L2 set or slice conflicts, DRAM channel
  mapping, TLB reach, page alignment); if so, `prepare()`, which is untimed and may repack and place weights freely,
  could choose placement on purpose. That idea was logged as the place to start, not tried.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
