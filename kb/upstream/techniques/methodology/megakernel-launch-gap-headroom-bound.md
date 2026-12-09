---
id: megakernel-launch-gap-headroom-bound
name: Megakernel / launch-gap headroom bound before building one
category: methodology
secondary_categories:
  - launch-fusion
summary: Before committing to a persistent megakernel, price what removing kernel boundaries could
  gain, using the sum of measured launch gaps (nsys), an empty-stage megakernel with no math, and an
  inserted empty PDL node that measures the exposed cost of one boundary; in dsx and the Muse kernel
  work these bounds came out at about 3% and closed the route.
hardware:
  - RTX 3090 (sm_86) + i7-12700K AVX-VNNI (dsx)
  - H200 (sm_90a) (Muse)
hardware_features:
  - PDL (programmatic dependent launch)
  - CUDA graphs
  - grid barrier
  - nsys timelines
model_features:
  - decode layer as a serial chain of 13 kernels
  - CPU-executed experts (dsx)
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model (decode_layer)
bottleneck: latency/launch
related:
  - pdl-chain-vs-megakernel
  - hazy-paged-smem-megakernel
  - mirage-mpk-persistent-runtime
  - in-house-persistent-megakernel-attempts
  - whole-block-persistent-layer-kernels
  - pdl-trigger-wait-placement
  - sync-primitive-edge-cost-microbenchmarks
  - timing-only-skeleton-bound-experiments
  - host-launch-bound-diagnosis
  - nsys-graph-node-hotspot-ranking
  - lab-to-engine-transfer-pitfalls
projects:
  - project: dsx
    status: rejected
    date: 2026-10-22
    result: ~1,700 kernels/token on GPU0; 1.4 ms of 26.9 ms/token in ~1,630 launch gaps under 3 us;
      megakernel headroom ~3% (Volta's all-GPU step had 12%)
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "Exposed cost per extra boundary: decode 1 ~1.03 us, decode 16/32 1.15-1.38, verify 1
      0.72-0.85, verify 16/32 0.38-0.63 us; below the 2 us megakernel line, megakernel route killed"
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Stage-0 megakernel with no math: 43.5 us per pass, 57-58 us with a grid barrier per phase;
      an in-kernel edge costs >= 1.1 us vs ~0.65 us for a PDL boundary"
lineage:
  origin: The pricing method is original to the project's projects (dsx FINDINGS; Muse Research and
    Dev 5). The megakernel idea it prices comes from Hazy Research's 'No Bubbles' megakernel and
    Mirage MPK; tie-pilot-qxw's public pdl-megakernel-reconstruction gave the prior that a
    megakernel beats a tuned PDL chain by only 2.7% on H100.
  credit:
    - the project team
    - dsx sessions
    - Muse Research and Dev 5
    - Hazy Research (Stanford)
    - tie-pilot-qxw
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2512.22219
    - https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
---

## What it does

A persistent megakernel runs a whole layer (or forward pass) as one launch, removing the gaps and ramp/tail costs at
every kernel boundary. It is expensive to build and hard to tune: it takes the union of every phase's registers and
shared memory, and it replaces launch edges with in-kernel synchronization that has its own cost. This method bounds
the possible gain with cheap measurements first, so the megakernel is built only if the bound clears a threshold.

Three bounds were used:

1. **Launch-gap sum (dsx).** Sum the idle gaps between kernels in an nsys timeline and divide by step time. That is
   the most a megakernel can recover from launch overhead.
2. **Empty-stage megakernel (Muse).** Build the persistent skeleton with all of the layer's phases but no math, and
   time it with and without a grid barrier per phase. That is the megakernel's own fixed cost.
3. **Exposed cost per boundary, s (Muse).** Insert one extra empty PDL-chained node into the real layer (or split one
   streaming kernel into two launches) and A/B the layer. Gain from a megakernel is about (boundaries removed) x s,
   minus the cost of the in-kernel syncs that replace them.

## How it works

**dsx (RTX 3090 + CPU experts, Oct 22).** With `DSX_EVPROF` and nsys on the test machine box, GPU0 ran about 1,700 kernels
per token. In the window-25 build, a token took 26.9 ms: GPU0 busy 19.5 ms and idle 7.6 ms, of which about 3.9 ms was
waiting for the CPU's experts, 1.4 ms was spread over about 1,630 launch gaps under 3 us, and 0.65 ms fell between
tokens (logits copy 86 us, adaptive-cache scan 154 us, 8 swap launches about 120 us, prologue). An earlier read at
31.8 ms/token had about 1 ms of gaps inside active stages. Either way the headroom was about 3%, against about 12%
for Volta's all-GPU step, and dsx did not build one. The host enqueued ahead (5 us per launch) and spent the rest
blocked in `cuStreamSynchronize`, so the gaps were not host-bound.

**Muse decode_layer pricing (H200, Oct 25).** The layer ran 13 kernels per shape on an almost fully serial chain (qkv
-> attention -> o -> norm -> pooler -> routing -> GEMM1 -> GEMM2 -> finalize -> unpooler -> norm) plus a side-stream
router, already PDL-chained, so kernel durations summed to 30-50 us more than the span. Research modeled the gain per
removed boundary as the previous kernel's tail plus the next one's cold first-byte ramp, minus the replacing sync,
with model terms: single-wave ramp/tail 4.6 us, node 1.0 us, PDL -0.35 us, `grid.sync` 0.97 us, flag handoff about
0.3 us. For 6 streaming and 6 small-kernel boundaries:

| Scenario (per-boundary saving) | Gross | Net of 12 flag handoffs | Net of 12 grid.syncs |
|---|---|---|---|
| low: 1.0 / 0.5 us | x1.054 | ~x1.03 | ~x1.00 |
| mid: 2.0 / 1.0 us | x1.114 | x1.089 | x1.037 |
| high: 3.0 / 1.5 us | x1.184 | ~x1.155 | ~x1.11 |

The unknown that decided which row applied was s, the exposed in-layer cost of one boundary. Prior art from
tie-pilot-qxw's H100 code: 81 kernels in one CUDA graph took 1169 us with default edges, 1010 us with PDL (about 2.0
us per boundary), and 983 us as one persistent megakernel, only 2.7% better than the tuned PDL chain. The PDL details
that mattered there: trigger right after the producer issues its last weight TMA (not after the data lands), which
saved 34 us (about 0.4 us per boundary), and have the consumer issue its own weight loads before waiting.

**The falsification test (Dev 5, Oct 26).** In v41, insert one empty PDL-chained node (or split the unpooler into two
N-halves with the same PDL settings), then run a layer A/B with the judge harness and read flush at decode 1, decode
32 and verify 32. Pre-registered lines: megakernel-worthy if s >= 2 us at decode 1; kill if s < 1 us at every shape.
Cost: one build plus one layer A/B, about 20 minutes on the pod, no new kernel.

**Stage-0 megakernel (Oct 29).** A persistent kernel with the layer's phases and no math: 43.5 us for one pass, 57-58
us with a grid barrier per phase. That puts an edge inside a kernel at >= 1.1 us against about 0.65 us for a PDL
boundary, which became MODEL.md invariant 4: "A cross-CTA dependency costs ~1.1-1.6 us of release latency, whatever
the polling or fence."

## Why it fits the hardware and the model

Megakernels pay off when launches are a large share of step time: many tiny kernels, no CUDA graphs or PDL, or a GPU
with slow launch. In dsx the GPU spends far more time waiting on CPU experts than on launch gaps. In the Muse layer
PDL already overlaps most launch cost, and H200 cross-CTA release latency is about as large as the boundary it
replaces. Both make the megakernel's ceiling small. On Volta's 8xV100 all-GPU step, gaps were about 12% of the step,
a better case, and megakernels still lost there in practice.

## Results

| Project | Bound | Measured | Decision |
|---|---|---|---|
| dsx | launch-gap sum | 1.4 of 26.9 ms/token (~3%) | not built |
| muse-kernel | exposed cost per boundary s | decode 1 ~1.03 us; decode 16/32 1.15-1.38; verify 1 0.72-0.85; verify 16/32 0.38-0.63 | megakernel route (a) killed; cross-kernel fusions became the lever (b1 predicted x1.018, skip bound x1.023) |
| muse-kernel | stage-0 megakernel | 43.5 us/pass; 57-58 us with grid barriers | megakernel route closed |

The Muse model put megakernel scenarios at x1.03 to x1.155 net of flag handoffs before the measurement; s at about
1 us placed it at the low end.

## Tradeoffs and pitfalls

- A megakernel takes the union of every phase's registers and shared memory, so phases with conflicting configs (MoE
  at 2 CTAs/SM, attention's own layout) lose occupancy.
- In-kernel syncs are not free. Price each new edge (counter, flag, barrier) at >= 1.1 us on H200; a gpu-scope fence
  after every CTA's stores was worse (4.4 us in one fold over 132 CTAs).
- Hazy's B200 megakernel reportedly spends about 23 us per layer on sync and setup (per Muse Research's notes).
- Check PDL trigger placement first: an audit of each kernel's trigger and wait against the "trigger after the last
  weight TMA issue" pattern was predicted to recover about 0.4 us per late boundary without any megakernel.
- Earlier precedents for the risk: a persistent all-SM pooler blocked the side-stream router (v26), and an overlap
  that looked good in isolation lost in-layer (LESSONS 31).
- The gap sum only bounds launch overhead. It misses ramp/tail overlap a megakernel could add by streaming the next
  phase's weights during the current phase's tail; the per-boundary A/B captures both.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](<https://arxiv.org/abs/2512.22219>)
- [tie-pilot-qxw/pdl-megakernel-reconstruction](<https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)

## Related techniques

- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<../launch-fusion/hazy-paged-smem-megakernel.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<../launch-fusion/mirage-mpk-persistent-runtime.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<../launch-fusion/whole-block-persistent-layer-kernels.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<./sync-primitive-edge-cost-microbenchmarks.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Host launch-bound step diagnosis](<./host-launch-bound-diagnosis.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
