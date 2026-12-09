---
id: pdl-chain-vs-megakernel
name: PDL-chained kernels in a graph instead of a persistent megakernel
category: launch-fusion
secondary_categories:
  - methodology
  - low-level-gpu
summary: Measured and reconstructed evidence that a CUDA graph of separate kernels connected by
  programmatic dependent launch (early trigger, weights loaded before griddepcontrol.wait) lands
  within about 1-5% of a persistent megakernel at batch 1, and can beat it when each successor needs
  its full CTA footprint; on H200 an in-kernel global-memory edge costs more than an empty PDL
  boundary, so the Muse team kept PDL chains and did not build a megakernel.
hardware:
  - H100 SXM (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - GB300 (sm_103)
hardware_features:
  - PDL griddepcontrol.launch_dependents / wait
  - CUDA graphs
  - persistent kernels
  - TMA weight streams
  - global-memory counters / flags
  - cluster-scope barriers
model_features:
  - batch-1 decode of dense and MoE decoder layers
models:
  - Llama-3.2-1B
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - DeepSeek-V4.1
  - Kimi K3
  - Qwen3-30B-A3B
  - Cohere 30B MoE
bottleneck: latency/launch
related:
  - mirage-mpk-persistent-runtime
  - hazy-paged-smem-megakernel
  - cohere-moe-megakernel
  - kimi-k3-gb300-specialized-decode
  - vllm-dsv4-hopper-specialized-decode
  - deepinfer-layer-fusion
  - whole-block-persistent-layer-kernels
  - in-house-persistent-megakernel-attempts
  - megakernel-launch-gap-headroom-bound
  - sync-primitive-edge-cost-microbenchmarks
  - pdl-edge-selection-co-residency
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - pdl-library-kernel-coverage
  - async-pdl-race-bug-classes
  - cuda-graph-per-decode-step-shape
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "kept as the design; ring probe on H200 at d1 (167.5 MB stream, 11 phases): PDL chain 57.5
      us vs persistent 57.0 us; leader reconstruction shows the board leaders also chain component
      kernels"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: "H200, 132 blocks: global-memory edge 0.73-1.35 us vs 0.56 us empty PDL boundary; no-math
      stage-0 skeleton 43.5 us; megakernel priced at ~1% (at most 5-8 us at d1, unverified)"
lineage:
  origin: "External evidence: tie-pilot-qxw's PDL reconstruction of the HazyResearch Llama-1B
    megakernel (Xinwei Qiang, Ziyi Xu, Zhongkai Yu, Yue Guan, Yufei Ding); arXiv 2611.00495 (Qiang
    et al.); megabake; Mark Saroufim's megakernels-vs-cuda-graphs; Event Tensor (arXiv 2604.13327);
    vLLM PR 64893 and the vLLM Kimi K3 blog; Cohere's megakernel blog. The H200 edge-cost
    microbenchmarks, ring probe and leader reconstruction are original to the Muse project."
  credit:
    - tie-pilot-qxw (Xinwei Qiang et al.)
    - HazyResearch (Stanford)
    - Mark Saroufim
    - megabake authors
    - vLLM
    - Cohere
    - PyTorch Helion team
    - the project's Muse team (decode_layer devs, hj Codex loop, decode-wf agents)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.13327
    - https://arxiv.org/abs/2611.00495
    - https://cohere.com/blog/megakernels
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
    - https://github.com/HazyResearch/Megakernels.git
    - https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction
    - https://github.com/vllm-project/vllm/pull/64893
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
    - https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel
---

## What it does

A persistent megakernel keeps one CTA resident per SM for the whole forward pass and runs every operator as an
instruction inside it, so there are no kernel boundaries at all. The alternative is to keep ordinary kernels, capture
them in a CUDA graph, and connect each pair with programmatic dependent launch (PDL): the predecessor calls
`griddepcontrol.launch_dependents` (or `cudaTriggerProgrammaticLaunchCompletion`) early, the successor's CTAs are
admitted onto SMs as they free up, issue their own weight loads, and only block in `griddepcontrol.wait`
(`cudaGridDependencySynchronize`) at the first read of the predecessor's output.

This page collects the evidence on how close the second approach gets to the first, and when it wins. For the project's Muse
kernel-challenge work on H200 the conclusion was to keep PDL-chained graphs and not build a megakernel: an in-kernel
dependency edge through global memory costs more than an empty PDL boundary, the board leaders were themselves
chaining component kernels, and every external reconstruction put a correct PDL chain within a few percent of a
persistent kernel.

## How it works

The best write-up of how to make a PDL chain behave like a megakernel is tie-pilot-qxw's reconstruction of the
HazyResearch Llama-3.2-1B megakernel on one H100 SXM. They kept Hazy's ThunderKittens operator bodies and model
geometry and replaced the resident interpreter with an 81-kernel CUDA graph per decode position (80 programmatic
edges). Two rules recovered most of the gap:

1. **Trigger after the producer has issued, not completed, its own weight loads.** Moving the trigger from "final
   weight TMA arrived" to "final weight TMA issued" saved 34.0 us over 79 edges by itself (~0.43 us per edge). Early
   release does not mean release at kernel entry: issue the producer's independent traffic, then release the next grid.
2. **The consumer issues its independent weight or KV loads, then waits only at the first read of the producer's
   activation.**

With those, PDL works as a **rolling tail wave**, not as two big CTAs sharing an SM. The kernels use 208 KiB of shared
memory and ~90 registers per thread in 640-thread CTAs, so two cannot co-reside on an H100 SM. Instrumented with
`%globaltimer` and `%smid` at CTA entry, load issue, trigger, wait and exit: all 240 observed boundaries admitted at
least one successor CTA before the predecessor's last CTA exited; no successor CTA entered an SM before that SM's
predecessor CTA exited; the shortest same-SM retire-to-admit delay was 0.256 us; 63-75 of 80 boundaries per run issued
a successor weight or KV load before the predecessor grid ended; and no wait returned early. As predecessor CTAs
retire unevenly, the successor fills the vacated SMs and its loaders stream weights while the stragglers finish.

What PDL cannot recover is what persistence recycles inside one CTA: registers, shared memory, barriers and
loader/consumer roles die at each boundary, are held for the whole CTA lifetime even after a phase is done with them,
and every grid repeats CTA admission and initialization. tie-pilot names the missing primitive "phase-scoped resource
lifetime": releasing a finished shared-memory stage or register range so the successor's loader can be admitted early.

**Megakernel-side costs on H200 (Muse team).** At one token every dependency covers the whole token, so a megakernel's
internal edges are grid-wide. Measured with 132 blocks: a counter barrier 0.92 us, a last-arriver edge 1.35 us, a
one-CTA flag 0.73 us, against 0.56 us for an empty PDL boundary; cluster-scope edges cost 0.21-0.25 us but only cover
work inside a cluster. A no-math stage-0 skeleton took 43.5 us, and the no-math whole-layer skeleton was 57 us, equal to
one streaming pass (43.5 us) plus about 10 edges at ~1.35 us.

## Why it fits the hardware and the model

Batch-1 decode on Hopper is HBM-bound per operator but dominated by fixed costs between operators. PDL attacks exactly
those fixed costs (launch admission, prologue, the weight-stream ramp) while keeping each kernel's full register file
and shared memory for its own pipeline. A megakernel must size its resources for the largest stage and pays a
device-scope fence or atomic at every internal edge (a few hundred nanoseconds each, see
[mirage-mpk-persistent-runtime](<./mirage-mpk-persistent-runtime.md>) for B200 numbers), which is no cheaper than a PDL boundary.

The megakernel still has an edge when it can overlap one phase's cold start with the previous phase on the same SM
and recycle resources mid-CTA; that is the residual 1-5% in the reconstructions. When successors need their full CTA
footprint and cannot co-reside anyway, the chain can win outright (arXiv [2611.00495](<https://arxiv.org/abs/2611.00495>)).

## Results

External reconstructions and comparisons (published, not run by us):

| Source | Hardware, model | Result |
|---|---|---|
| tie-pilot-qxw reconstruction | H100 SXM, Llama-3.2-1B, P32/D128, real weights | persistent 983.1 us; PDL chain 1009.7 us (+2.70%); default graph dependencies 1169.1 us (+18.9%); SGLang 1210.4 us (different timing scope) |
| same, paired body measurement | H100 | default deps 967.2 vs persistent 776.9 us (190.2 us gap); PDL 809.6 vs 777.1 us (32.5 us gap): PDL recovers 82.8% of the boundary loss |
| same, single PDL edge class | H100 | QKV->attn 20.5, attn->O 32.7, O->up/gate 22.4, up/gate->down 40.6, down->next QKV 42.2 us saved; all 79 edges 154.0 us (not additive) |
| arXiv [2611.00495](<https://arxiv.org/abs/2611.00495>) (Qiang et al.) | H100, ThunderKittens and VDCores megakernels rebuilt as PDL chains | PDL chain 5.7% lower decode-step latency than the ThunderKittens megakernel |
| msaroufim/megakernels-vs-cuda-graphs | single H200, Llama 1B | megakernel 4.6% faster than CUDA graphs + PDL |
| megabake | H100, Llama-1B | cooperative kernel with grid barriers (~0.7 us each at 60 CTAs) 1784 us vs Hazy megakernel 966 us vs graphs + PDL 980 us |
| Event Tensor (arXiv [2604.13327](<https://arxiv.org/abs/2604.13327>)) | 8x B200, Qwen3-30B-A3B, 1 token | static megakernel 1.02-1.04x, dynamic 0.95x over unfused |
| vLLM PR 64893 | DeepSeek-V4.1, H200 TP4 | PDL chain in a full graph plus a persistent MoE: ITL 8.76 -> 5.40 ms; "each kernel boundary costs ~0.7-1.8 us" |
| vLLM Kimi K3 blog | GB300 | 23 -> 13 kernels per layer, 130 -> 69 us per layer |
| Cohere megakernel blog | H100, 30B MoE top-8 of 128, batch 1 | 292 vs 185 tok/s (1.58x vLLM), 62% of speed-of-light |
| Helion (SGLang PR #44798) | GB300, Muse Spark verify | fusing router, pooler, top-8 and quant: 13.4 -> 12.7 us; its o-proj megakernel lost to stock kernels and was removed |
| HazyResearch Megakernels | B200, Llama-1B | 250 of ~600 us was activation store/check/load; ~23 us per layer in sync and setup |

Muse team measurements (H200, decode_layer board):

| Measurement | Conditions | Result |
|---|---|---|
| Ring probe, same bytes, S = 8 | d1, 167.5 MB; 11 / 6 / 3 phases | one pass 42.9 us; PDL chain 57.5 / 49.0 / 44.0 us; persistent 57.0 / 50.7 / 45.3 us |
| same | v1, 337.4 MB | one pass 80.5 us; PDL chain 94.8 / 84.9 / 82.6 us; persistent 93.9 / 87.5 / 83.6 us |
| Edge costs, 132 blocks | T <= 8 | counter barrier 0.92, last arriver 1.35, one-CTA flag 0.73, empty PDL boundary 0.56, cluster scope 0.21-0.25 us |
| Megakernel pricing (STRATEGIES-20261029) | d1 | in-kernel phase edges >= 1.1 us vs ~0.65 us per PDL'd boundary, so removing boundaries alone loses ~0.5 us per edge; net at most 12.9 - ~4 - contention = ~5-8 us (7-11%), only if overlapping each phase's 3.3 us cold start beside a latency-bound phase were free, which measurements contradict |
| Leader reconstruction | decode_layer board | the leaders' layer is their component kernels chained as graph nodes, not a megakernel; layer-level levers (fold, norm clusters, attention merge, megakernel) each bounded at ~1%; our gaps to the board leaders (mpeng19, dolanzhao, LeshengJin, naklecha) at the time: decode_layer +11.3%, moe +15.9%, attention +16.1%, bf16_proj +10.5% |

The Nov 2 traps audit summarized the external reconstructions as "a PDL chain lands within 1.4-2.7% of a persistent
kernel" and noted that cluster-scope edges (0.21-0.25 us) fall outside the megakernel ban.

The ring probe is the cleanest internal result: at the same bytes and phase count, the persistent kernel and the
PDL chain are within ~1.7 us of each other in both directions, and both pay ~1.4-1.7 us per dependency point over a
single pass. Removing a phase entirely (running dependent work redundantly per CTA in the next kernel) is what saves
time, not changing how the edge is expressed.

## Tradeoffs and pitfalls

- **Early release plus real co-residency can break correctness.** In tie-pilot's micro-tiled variant, once reduced
  resources let adjacent grids truly co-reside, the early PDL release became incorrect: pairwise tests passed while
  the 16-layer chain failed, and consumer-wide waits, loader waits and CTA-local gating did not fix it. The correct
  version releases only after the last output store, which gives up the early cross-kernel load overlap. Test PDL
  changes on the full chain, never on kernel pairs alone (see [async-pdl-race-bug-classes](<../low-level-gpu/async-pdl-race-bug-classes.md>)).
- **Shrinking kernels to co-reside does not pay.** tie-pilot cut the O-projection kernel from 88 to 37 registers
  (bit-exact, no spills) so two CTAs fit per SM and co-residency really happened (1,714 of 1,792 possible same-SM
  entries), but the 16-node PDL chain got slower: 71.0 us original, 78.6 us co-resident, 75.2 us same SASS with
  co-residency blocked by padding. The smaller tile alone cost 3.42%. Every knob that makes a correct kernel
  co-residable also changes its throughput.
- **Finer-grained readiness lost.** Per-shard counters for the MLP edge ("virtual tensor parallelism", four 2048-wide
  shards) instead of the whole-grid PDL wait made the body 4.9 us slower (810.1 -> 814.9 us).
- **Evaluate on the full chain.** PDL's gain lives in the handoff between grids, which a standalone kernel benchmark
  does not see.
- **Default graph dependencies are expensive**: about 2.4 us per boundary in tie-pilot's chain vs ~0.4 us with PDL.
- **Don't extrapolate a no-math skeleton.** The Muse team's invariant 6: a skeleton without math does not predict a
  real megakernel, because streaming beside a latency-bound phase slows that phase (norm 1 +1.2 us with six pre-wait
  stages).
- **A megakernel inherits the instruction-cache problem.** Fusing phases into one kernel re-schedules every phase's
  hot loop and grows hot code; TileRT's Blackwell megakernels are 82-163 KiB of SASS (see
  `instruction-cache-hot-code-budget`).
- **Published numbers vary in scope.** Saroufim's 4.6% and arXiv [2611.00495](<https://arxiv.org/abs/2611.00495>)'s -5.7% point in opposite directions on
  similar models; both are close enough that the per-model answer depends on kernel footprints and trigger placement.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Event Tensor: A Unified Abstraction for Compiling Dynamic Megakernel](<https://arxiv.org/abs/2604.13327>)
- [Understanding GPU Megakernels: Why Residency Can Mislead](<https://arxiv.org/abs/2611.00495>)
- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>)
- [HazyResearch/Megakernels](<https://github.com/HazyResearch/Megakernels.git>)
- [tie-pilot-qxw/pdl-megakernel-reconstruction](<https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction>)
- [\[Perf\]\[DSv4.1\] DeepSeek-V4.1-Flash specialized decode on Hopper (H200 TP4)](<https://github.com/vllm-project/vllm/pull/64893>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)
- [Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly](<https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel>)

## Related techniques

- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [vLLM Kimi K3 GB300 and sgl-nvidia-mega specialized decode](<./kimi-k3-gb300-specialized-decode.md>)
- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)
- [DeepInfer layer fusion: fold tiny steps into neighbours, chain with PDL, no persistent scheduler](<./deepinfer-layer-fusion.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<./whole-block-persistent-layer-kernels.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<./pdl-library-kernel-coverage.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
