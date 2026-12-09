---
id: sync-primitive-edge-cost-microbenchmarks
name: Dependency-edge and sync-primitive cost microbenchmarks
category: methodology
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Before designing a megakernel, a persistent kernel or fine-grained readiness signalling,
  measure what one dependency edge costs on the target GPU - grid barrier, last-arriver hand-off,
  one-CTA flag broadcast, cluster barrier, an empty kernel boundary with and without PDL, per-expert
  ready counters - and price every design with that table.
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
  - H800-PCIe (literature)
hardware_features:
  - red.release.gpu / ld.acquire.gpu
  - atom.acq_rel
  - st.release
  - barrier.cluster arrive.release / wait.acquire
  - DSMEM
  - PDL (griddepcontrol)
  - CUDA graphs
  - __threadfence + global atomics (sm_70)
model_features:
  - batch-1 decoder layer with ~11 dependency points
  - MoE finalize/readiness
  - split-KV attention merge
models:
  - Muse Spark challenge model
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - pdl-chain-vs-megakernel
  - megakernel-launch-gap-headroom-bound
  - in-house-persistent-megakernel-attempts
  - hazy-paged-smem-megakernel
  - mirage-mpk-persistent-runtime
  - cluster-dsmem-split-merge
  - cluster-dsmem-boundary-norm
  - software-grid-barrier-parity-counters
  - graph-replay-safe-flags-and-dependency-counters
  - hardware-fixed-cost-constant-tables
  - cooperative-finalize-grid-barrier
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "H200, 132 CTAs: counter barrier 0.92 us, last arriver 1.35, one-CTA flag 0.73, cluster
      barrier 0.21/0.24/0.25 (2/4/8 CTAs), empty kernel boundary 0.56 with PDL / 0.60 without; kept
      the PDL chain, used cluster DSMEM for merges"
  - project: volta
    status: default
    date: 2026-10-22
    result: "V100: grid barrier 0.66 us at 80 blocks (1/SM), 1.0 us at 160; counter hand-off 0.42 us one
      way; empty kernel boundary in a graph 1.16 us; the megakernel executor (VOLTA_MEGA=1) was
      built, matched outputs, and was slower than the graph, so it stayed opt-in"
lineage:
  origin: Original to the project's Muse hj lane and volta engine; compared with published numbers
    from the Mirage MPK paper (Cheng et al.), Hazy Research's megakernel blog, alygg77's public OKC
    repo (protocol costs) and Luo et al.'s Hopper microbenchmarks
  credit:
    - the project team
    - Muse hj Codex lanes
    - Volta Main Claude session
    - alygg77
    - Cheng et al. (Mirage MPK)
    - Hazy Research
    - Weile Luo et al. (HKUST-GZ)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2402.13499
    - https://arxiv.org/abs/2501.12084
    - https://arxiv.org/abs/2512.22219
    - https://github.com/HPMLL/NVIDIA-Hopper-Benchmark
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
---

## What it does

Fusing a chain of small kernels into one persistent kernel removes kernel boundaries but replaces each with an
in-kernel dependency edge: some CTAs publish, others wait. Whether that wins depends on one number per mechanism:
what an edge costs compared with a kernel boundary. This technique measures that table on the target GPU with empty
work, so a megakernel, readiness-counter or split-merge design can be priced by counting its edges before anyone
builds it.

## How it works

**H200 (`edge_cost.cu`, Muse hj lane).** 132 CTAs x 256 threads (one wave), 64-128 back-to-back phases, cost per
edge = (T(n) - T(0)) / n, median of 51 cold launches. In each phase thread 0 of every CTA does one of:

```cuda
// barrier: everyone adds, everyone spins until the count reaches the grid size
red.release.gpu.global.add.u32 [ctr+ph], 1;   while (ld.acquire.gpu(ctr+ph) < gridDim.x) {/*opt. __nanosleep*/}
// lastarr: atom.acq_rel add; the last arriver st.release-s a flag; the rest spin on the flag
// bcast:   one CTA (rotating, ph*37 % grid) st.release-s a flag; 131 CTAs spin on it
```

bracketed by `__syncthreads()`. Further variants: `barrier.cluster.arrive.release.aligned` +
`barrier.cluster.wait.acquire.aligned` at cluster sizes 2/4/8; and a graph of N empty 132-CTA kernels linked by PDL
(`griddepcontrol.wait` then `launch_dependents`) vs plain graph edges.

**V100 (`bench/v100-persistent.cu`, volta).** sm_70 has no PDL, cp.async or TMA, so dependencies go through global
counters: a grid barrier with B resident blocks bumping one generation counter, a counter hand-off from block 0 to
block B-1, N empty "ops" separated by barriers vs N empty kernels in a graph, and a dependent chain through L2 with
`__threadfence`.

**Published comparisons** collected next to the measurements: alygg77's H200 protocol costs (ready publish + acquire
0.9 us; memset-node reset 3.2 us; last-consumer self-reset 5.0 us; grid barrier 1.0-1.7 us; `launch_dependents` at
kernel end 1.1 us; side-stream root branches starting 21-33 us late and each side-stream join >= 2 us; starting the
pooler before attention lost 2.1-7.7 us; the same notes put Marlin's NVFP4 loop at 2.75-2.83 lane-instructions per
FP4 value against 2.48 for their d1 kernel, and SIMT FP32 bodies for 1-2-token groups 52-149 us slower); Mirage MPK's
B200 atomics (312/596 ns) and `ld.acquire` (149-220 ns); Luo et al.'s Hopper memory constants (partitioned L2 near hit
258, far hit 414, near miss 556, far miss 744 cycles; DSMEM peer access 181-213 cycles vs 1,110 through global; DSMEM
bandwidth 3.28 TB/s at cluster 2 and 2.78 at 4; TMA about 170 cycles above a plain load (issue + expect_tx +
mbarrier wait) and bypassing L1, reaching > 1,800 GB/s only with copies of >= 4-8 KB and 2-4 CTAs per SM; 1-D tensor
maps are capped by a 256-element box, so plain bulk copies are faster for 1-D data; a 128x256x64-tile GEMM ran about
600 TFLOPS with TMA vs 450 without).

## Why it fits the hardware and the model

A batch-1 decoder layer on H200 has about 11 dependency points and a total budget of 40-90 us, so an edge cost of
0.5 us vs 1.35 us is several percent of the layer. A global edge needs a release fence, an L2 atomic and a polling
round trip through the partitioned L2, which takes longer than the hardware's own grid launch hand-off under PDL;
inside a cluster the signal stays in the GPC (DSMEM), hence the 4-6x lower cost.

## Results

| Edge | H200 (us) | V100 (us) |
|---|---:|---:|
| empty kernel boundary in a graph, with PDL / without | 0.56 / 0.60 | 1.16 (no PDL) |
| one CTA publishes a flag, the rest spin | 0.73 | 0.42 (one-way hand-off) |
| counter barrier, every CTA adds and spins | 0.92 (0.98 with 32-ns nanosleep) | 0.66 at 80 blocks, 1.0 at 160 |
| last arriver hand-off | 1.35 | |
| cluster barrier, 2 / 4 / 8 CTAs | 0.21 / 0.24 / 0.25 | n/a |

Decisions that followed:

- **Muse decode layer:** a global in-kernel edge costs more than a PDL kernel boundary, so the PDL chain stays;
  persistent megakernel and grid-wide in-kernel edges at T <= 8 became trap 2 ("a PDL chain lands within 1.4-2.7% of
  a persistent kernel; a no-math stage-0 skeleton took 43.5 us"). Cluster-scope edges stayed open: replacing the
  global last-arriver merge of sliding-attention split-KV with a 16-CTA cluster merge was priced at about 1.1 us per
  sliding shape (1.35 vs 0.21-0.25 us), a 0.5-0.75 board % ceiling and a realistic 0.3-0.5% (gap map option A2,
built only if merge-wait plus finalize is at least 1 us at d1s).
- **Muse MoE:** any producer-to-consumer edge across CTAs costs at least 1.1-1.6 us whatever the polling scheme
  (invariant 4), and atomics on a lockstep path stall the whole CTA (invariant 5), so counters go off the lockstep
  path. alygg77's numbers put per-expert ready counters at about zero ceiling at decode 1.
- **volta:** the barrier (0.66 us) looked cheaper than a boundary (1.16 us plus ramp and tail), so the megakernel
  executor was built (`VOLTA_MEGA=1`, identical outputs). It was slower than the CUDA graph: ops still ran one after
  another through counters, and a 1-token matmul as an op took longer than as its own kernel (qkv_a 18.0 vs 11.7 us,
  q_b/8 13.5 vs 8.1 us). It stayed opt-in and the time was found in fewer, shorter, overlapped kernels instead.

## Tradeoffs and pitfalls

- Empty-work numbers are lower bounds. With real work around it an in-kernel edge cost at least 1.1 us on H200 (trap
  5) against about 0.65 us for a PDL boundary; measure once inside the real kernel too.
- The edge is not the whole story: on V100 the op bodies themselves got slower inside the persistent kernel (fewer
  threads per body, shared-memory sized for the largest op, no early returns before `__syncthreads`).
- Flag/counter resets have their own cost (memset node 3.2 us, self-reset 5.0 us in alygg77's data); use parity or
  generation counters.
- Launching all phases at once with flag waits can deadlock without guaranteed co-residency; size grids to one wave.
- Spinning without `__nanosleep` is slightly faster in isolation (0.92 vs 0.98 us) but can starve co-resident work.
- Cross-GPU-generation numbers differ by 2x or more; never reuse another GPU's table.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Benchmarking and Dissecting the Nvidia Hopper GPU Architecture](<https://arxiv.org/abs/2402.13499>)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](<https://arxiv.org/abs/2512.22219>)
- [HPMLL/NVIDIA-Hopper-Benchmark](<https://github.com/HPMLL/NVIDIA-Hopper-Benchmark>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>) — [Citation 1](<https://github.com/alygg77/okc-muse-spark-kernels>), [Citation 2](<https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)

## Related techniques

- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<../launch-fusion/hazy-paged-smem-megakernel.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<../launch-fusion/mirage-mpk-persistent-runtime.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<../launch-fusion/cluster-dsmem-boundary-norm.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)

<!-- END GENERATED REFERENCES -->
