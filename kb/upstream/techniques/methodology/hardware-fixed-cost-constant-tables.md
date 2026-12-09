---
id: hardware-fixed-cost-constant-tables
name: Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)
category: methodology
secondary_categories:
  - hardware-os
  - launch-fusion
  - low-level-gpu
summary: Before designing kernels for a box, microbenchmark its fixed costs (empty kernel in a graph
  and on a stream, per-node and per-boundary cost, dependent-load latency, fences and flags, cluster
  residency) and its achievable rates (host RAM, H2D, PCIe, HBM by transfer size and bytes in
  flight, L2->SM, tensor peaks), and use that table as the inputs of every cost model and design
  rule.
hardware:
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4 (the test machine)
  - MI325X (gfx942)
  - H200 (sm_90a)
  - H100 (sm_90)
  - RTX 5090 (sm_120a)
  - 8x V100-SXM2-32GB (DGX-1 NVLink2)
hardware_features:
  - CUDA/HIP graphs
  - PDL
  - thread block clusters
  - DSMEM
  - mbarrier
  - cp.async.bulk / TMA
  - grid.sync
  - fences by scope
  - mapped-memory flags and cuStreamWaitValue32
  - IOMMU
  - hugepage pinned memory
  - NVLink2
  - nontemporal loads
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - roofline-bytes-per-token-decode-model
  - achievable-rate-reference-microbenchmarks
  - sync-primitive-edge-cost-microbenchmarks
  - tensor-core-mma-microbenchmarks
  - hugepage-pinned-host-arena
  - amd-xcd-l2-coherence-and-fence-cost
  - cross-gpu-pingpong-topology-probe
  - fixed-cost-decomposition-streaming-kernel
  - pdl-chain-vs-megakernel
  - hand-sass-headroom-gate
  - step-decomposition-vs-floors
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "the test machine: RAM 39.5 GB/s, H2D 24.7 GB/s from hugepages vs 13 from 4 KiB pages, GPU1
      x4 3.3 GB/s, launch 1.17 / 0.58 (graph) us, flag round trip 5.3 / 8.5 us. MI325X: HIP graph
      node 1.53 us, per-block agent fence 80 us per 1,216-block launch; roofline 3.5-4.5 ms/token vs
      actual 8.8-9.1 ms"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200: empty graph replay 2.78 us, extra node 0.54-1.31 us, kernel boundary 0.77 us (PDL
      saves 0.31-0.37), cold stream 3.3 us + S/4.36 TB/s, DSMEM push 16-18 B/clk/SM vs pull 5-8"
  - project: sass
    status: default
    date: 2026-10-13
    result: "RTX 5090: bf16 mma.sync 252 TFLOP/s (half rate), QMMA.SF 1000 TFLOP/s, DRAM 1.68 TB/s, TMA
      L2->SM about 12.4 B/clk/SM, 575 W cap drops clocks 2.9 -> 2.2-2.5 GHz"
  - project: volta
    status: default
    date: 2026-10-21
    result: "V100: HBM 868 GB/s, NVLink 48.5 / 24.3 / 10 GB/s by link count, NCCL 64 KB all-reduce 56
      us, graph node 0.9 us, NVLink flag one way 1.0-1.26 us"
lineage:
  origin: "Original measurements in each project. Competitor tables credited separately: alygg77's
    H200_MEASURED_FACTS.md (with numbers from other OKC teams: lee101, infraax, chenwainuo),
    AshishKumar4's OKC entry (the tested revision), chenwainuo's OKC repo. Literature cross-checks:
    Jia et al. (Volta), Jarmusch et al. (Blackwell sm_120), Luo et al. (Hopper)"
  credit:
    - the project team
    - dsx sessions
    - Muse Dev 6
    - sass-gemm agent
    - Volta Main session
    - alygg77
    - lee101
    - infraax
    - AshishKumar4
    - chenwainuo
    - Jia, Maggioni, Staiger, Scarpazza (Citadel)
    - Zhang et al.
    - Raihan, Goli, Aamodt
    - Li et al.
    - Matsumura et al.
    - Jarmusch et al.
    - Luo et al.
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1804.06826
    - https://arxiv.org/abs/1811.08309
    - https://arxiv.org/abs/1903.04611
    - https://arxiv.org/abs/2004.05371
    - https://arxiv.org/abs/2301.11389
    - https://arxiv.org/abs/2501.12084
    - https://arxiv.org/abs/2507.10789
    - https://github.com/AshishKumar4/open-kernel-challenge
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

Every new box in the project's projects started with a probe suite: small standalone CUDA or HIP programs that measure the
costs no kernel can avoid and the rates a kernel can actually reach. The results go into one table at the top of the
design doc, and the per-token cost model ([roofline-bytes-per-token-decode-model](<./roofline-bytes-per-token-decode-model.md>)) and the design rules are built
from that table instead of from datasheet numbers. The table answers questions such as: is a graph of 500 small
kernels affordable, should a reduction across CTAs push or pull, how many bytes per SM must be in flight to reach
peak HBM bandwidth, and does the host arena need hugepages.

## How it works

The probes, grouped by what they measure:

- **Launch and node costs.** N empty kernels chained in a CUDA/HIP graph versus on a stream, at 1 block and at the
  grid sizes the real kernels use; graph replay floor; kernel boundary (last CTA of one kernel to first CTA of the
  next) with and without PDL.
- **Latency.** Dependent pointer chases over working sets sized to fit L2 and to miss it; cross-SM and cross-GPU flag
  ping-pong (mapped host memory, NVLink peer stores); fences and atomics by scope; mbarrier rounds; grid.sync versus a
  hand atomic barrier; DSMEM local versus remote.
- **Rates.** Host RAM read by thread count (`membw.c`); H2D from 4 KiB pinned pages versus hugepage memory with
  `cudaHostRegister`, per GPU and both at once (`pcie.cu`); HBM streaming read by transfer size, load width and bytes
  in flight per SM; L2->SM via LDG and via TMA; tensor-core peaks per instruction kind (`mma_peak.cu`); cuBLAS GEMM at
  the model's shapes; NCCL collective floors at small sizes.
- **Engine-shaped kernels.** The engine's own kernels streaming from RAM on the CPU (`cpubench.rs`) and low-bit GEMV
  at batch 1-8 on the GPU, so the table already contains the format's real cost.

Each number is used. Examples from the projects:

| Measured fact | Rule it set |
|---|---|
| the test machine H2D 24.7 GB/s from hugepages, 13 GB/s from 4 KiB pinned pages (IOMMU on) | the RAM expert arena must be hugepage-backed ([hugepage-pinned-host-arena](<../offload-memory/hugepage-pinned-host-arena.md>)) |
| the test machine GPU1 on PCIe 3.0 x4: 3.3 GB/s | GPU1 holds a fixed expert set, no streaming |
| the test machine GPU->CPU->GPU flag round trip 5.3 us (GPU0), 8.5 us (GPU1) with `cuStreamWaitValue32` | a per-layer CPU handoff is cheap enough for CPU experts |
| the test machine RAM 39.5-42.6 GB/s, 2 threads already 38.5 GB/s | the CPU expert path is RAM-bound; more threads do not help |
| MI325X agent-scope fence + atomic per block: 80 us per 1,216-block launch vs 2.2 us without | never fence per block; no acquire/release handoffs between blocks (gfx942 flushes L2); issue every load before any branch |
| MI325X empty kernel in a HIP graph 1.53 us up to 1,216 blocks, 3.3 us at 4,864 | size grids so no CU runs a second block; budget about 1.5 us per node |
| H200 DSMEM remote stores 16-18 B/clk/SM vs remote loads 5-8 | cross-CTA reductions push partials |
| H200 PDL saves 0.31-0.37 us of a 0.77 us boundary | PDL recovers about a third of a boundary; fusion recovers all of it |
| H200 HBM 1.82 TB/s at 8 KB in flight per SM, 4.28 at 32 KB, 4.58 at 48 KB (AshishKumar4) | keep 32-48 KB in flight per SM |
| RTX 5090 MXFP8 256x128 tile needs about 11.9 B/clk/SM, TMA delivers about 12.4 | MXFP8 large-M GEMM is at the TMA limit; SASS cannot help ([hand-sass-headroom-gate](<./hand-sass-headroom-gate.md>)) |
| V100 cudaMemcpyPeer small copy about 8 us, in-kernel NVLink flag about 1 us one way | multi-GPU sync uses in-kernel peer stores, not copies |

## Why it fits the hardware and the model

Batch-1 and small-batch decode on these models is a chain of hundreds of microsecond-scale kernels. A
DeepSeek-V4.1-Flash token on MI325X is about 11 GB of weights (2.3 ms at about 4.8 TB/s) plus about 12 kernels per
layer x 40 layers x 1.5-2.5 us of fixed cost, so the fixed costs are the same order as the bytes. On the Muse
decode layer one microsecond was worth 0.194% of the d1s board score. At that scale, datasheet bandwidths and
launch costs are off by enough to change the design: H200's read ceiling depends on transfer size (66 MiB 3.63-3.81
TB/s, 512 MiB 4.52 TB/s), and the GPU runs about 1.5 GHz under tensor load against 1,980 MHz reported.

## Results

The tables, per box (all measured by the project unless credited):

**the test machine: 2x RTX 3090 + i7-12700K + 128 GB DDR4-3200 (dsx, 2026-10-17).** RAM read 39.5 GB/s (the controller moves
about 42.6 GB/s in a plain read: DDR4-3200 Gear 1, but 4 dual-rank DIMMs run 2N command rate and slow refresh;
E-cores slow the CPU matvec to 33-35 vs 38.9 GB/s). H2D GPU0 24.7 GB/s from hugepage memory, 13 GB/s from 4 KiB
pinned pages; GPU1 (PCIe 3.0 x4) 3.3 GB/s. Kernel launch back-to-back 1.17 us, in a CUDA graph 0.58 us, launch plus
sync 3.8-5.2 us. Flag round trip 5.3 us (GPU0) and 8.5 us (GPU1). A dual-x16 X299 host (i9-10900X) did 12.4 + 12.4
GB/s concurrently.

**MI325X (dsx-amd, 2026-10-18 to 10-20).** Empty kernel in a HIP graph 1.53 us (grids up to 1,216 blocks), 3.3 us at
4,864 blocks, 10 us at 19,456; stream launch 2.28 us; dependent load 290 ns (32 MB working set) to 340 ns (2 GB);
streaming read with 16-byte nontemporal loads 5.45 TB/s (91% of 6 TB/s) at 304 x 256 threads with 4 loads in
flight; NVMe page-fault reads 1.7-2.4 GB/s; agent-scope fence + atomic per block 80 us per 1,216-block launch.

**H200 (Muse Dev 6 microbenchmarks).** Empty graph replay 2.78 us; each extra kernel node 0.54 us (1 CTA), 0.99 us
(132 CTAs), 1.31 us (1,024 CTAs), about 1.1 us per kernel after the judge's subtraction; kernel boundary 0.61 us at 1 CTA, 0.77 us at 132 CTAs and 1.28 us at 1,024 CTAs; PDL shortens the gap by
about 0.3 us at <= 132 CTAs and not at all at 1,024 CTAs, and saves 0.31-0.37 us per boundary between streaming
kernels of 2-64 MB. Cold streaming read
about 3.3 us + S / 4.36 TB/s with 32 warps/SM (64 warps/SM only 3.7 TB/s); first bytes about 1.3 us after launch; the
last 10% of bytes at half rate (2-5 us on 66-256 MB). Clusters: with 1 CTA/SM only 30 clusters of 4 or 15 of 8 fit (12 SMs idle), 7 of 16
leave 20 idle; the occupancy API predicts this exactly. grid.sync 0.97 us at 132 CTAs vs 1.35 us for a hand atomic
barrier; mbarrier round 51 cycles vs 14 for `__syncthreads`; bulk copy 340 cycles from L2, 720 from HBM; dependent
atomic 305 cycles; DSMEM remote latency about 200 cycles vs 23 local.

**H200 constants from competitors (read-only, credited).** From alygg77's `H200_MEASURED_FACTS.md`: read ceiling
4.60 TB/s (TMA ring, 2 GiB), size-dependent (66 MiB 3.63-3.81, 128 MiB 4.19, 512 MiB 4.52 TB/s); LDG.128 reaches
4.55 TB/s only with >= 1,024 threads/SM; 4.0 TB/s needs 8 KB in flight per warp; 1D bulk copies >= 16 KB 4.29-4.43
TB/s, 2D TMA 3.96-4.02; per-SM HBM 111-207 GB/s, a ring consumed before refill 60-64 GB/s, L2 write 40-50 GB/s
(a 128 KB partial 2.6-4.1 us), DSMEM about 30 GB/s; `red.global.add.v4.f32` 2.5 TB/s; L2->SM in cuBLAS 10.7 TB/s;
clock 1.5-1.83 GHz under tensor/dequant load; MUFU ex2 16/clk/SM (an f16x2 exp is 2 MUFU ops); graph replay 4.70-4.74 us; about 1-2 us fixed per cluster launch;
cluster residency at about 200 KB smem 66 of 2, 30 of 4, 17 of 6, 15 of 7-8. From AshishKumar4's OKC entry (the tested revision): fence.acq_rel +23 / +274 / +1,155 cycles
at CTA / GPU / system scope; kernel boundary 0.77 us plain, 0.51 us with PDL; cross-SM flag hop 443 ns idle, 1.4-1.6
us while HBM streams; clustered grids hold at most 120 of 132 SMs; a cluster release arrive compiles to
`MEMBAR.ALL.GPU`. From chenwainuo's OKC repo (proj_rsi audits, handover_folder): graph replay floor about 4 us on the judge (empty
launch 4.9 us in-prepare; 9-13 us on an H100 box); 1D bulk HBM ring 3.70-3.83 TB/s on a first probe and 4.15-4.4
TB/s with a ring of >= 64K; a 6 MB read in 3.4 us with about 2.5 us fixed; their weight stream reached 2.7 TB/s
against about 3.4 achievable; 28.3 MB streamed in 10.43 us on H100 (about 1 us fixed + 3.2 TB/s); cluster launch
about 1-2 us fixed, each cluster-size step 4 -> 8 costs 10+ us, and clusters of 4 or 8 co-schedule only 120 of 128
CTAs.

**RTX 5090 (sass-gemm, 2026-10-13).** bf16 `mma.sync` m16n8k16 f32-accumulate 252 TFLOP/s at 2.9 GHz = 512
flop/clk/SM (half rate on GeForce; f16 accumulate 500 TFLOP/s per sass-lab); e4m3 `kind::f8f6f4` 503 TFLOP/s;
`QMMA.SF` (block-scaled) 1,000 TFLOP/s, 977-996 with varied operands and LDSM reloads; DRAM read 1.68 TB/s (LDG and
TMA alike; sass-lab measured about 1.70 TB/s weight streaming); L2->SM via LDG about 7 TB/s, via TMA about 12.4 B/clk/SM (4.2 TB/s at 2.0 GHz, 5.6 at default clocks), the same with 2-6 stages in flight, so
it is a throughput limit;
sustained GEMM hits the 575 W cap and clocks fall from 2.9 to 2.2-2.5 GHz.

**8x V100-SXM2-32GB (Volta, 2026-10-21 and 10-22).** HBM 868 GB/s per card; cuBLAS FP16 GEMM 100 TFLOPS at
M=8192, 82 at 512, 40 at 128, 15 at 32; NVLink copies 48.5 GB/s on double-link pairs ((0,3), (1,2), (4,7), (5,6)),
24.3 single-link, 10 GB/s with no link (4 pairs have none; twins are g^4), about 8 us per small copy; NCCL 2.25 at 64 KB: all-gather 38 us, all-reduce
56 us, reduce-scatter 59 us; launch 1.8 us plain, 1.24 us in a graph; H2D 12.4 GB/s; 4-bit GEMV 746/638/465/305 GB/s
at batch 1/2/4/8, 2-bit 627/383/212/124. Fixed-cost probes: graph node with an empty 1-block kernel 0.9 us; empty
kernel of 640/5,000 blocks 1.8/7.9 us; dependent load 145 ns (L2) and 285 ns (DRAM), dependent L2 about 270 cycles; NVLink flag one way 1.0 us
(neighbours), 1.26 us (routed far quad); 7.2 MB stream 10.4 us (690 GB/s); per-SM L2 read about 20-24 B/cycle;
m8n8k4 f32 dependent chain 15 cycles, throughput one per about 3.1 cycles per SM.

**What the tables predicted, and where they missed.** dsx-amd's roofline from its table estimated 3.5-4.5 ms/token
(220-280 tok/s) for DeepSeek-V4.1-Flash on one MI325X. The engine reached 8.8-9.1 ms/token (110-114 tok/s), because
each of about 540 kernels cost 10-25 us instead of about 5: the small kernels with dependent memory and cross-lane
steps ran with too few waves to hide latency. Volta's table showed the single-session step (about 29 ms) was almost
all fixed cost, which set what could be removed.

## Tradeoffs and pitfalls

- **Empty-kernel costs are floors, not estimates.** The MI325X miss above came from assuming real small kernels cost
  about the empty-kernel number. Measure per-kernel time of the real kernels early (`gtime`/`prof` in dsx-amd).
- **Measure what the kernel will actually do.** cudaMemcpy-based P2P latency (about 8 us on V100) overstates in-kernel
  peer-store latency (about 1 us one-way flag).
- **The numbers belong to one box.** The Volta probes cost about an hour of rental. A later Vast V100 box had all
  NVLinks inactive, so the probe suite reruns on every new rental. H200 NVL VMs and the judge's SXM parts also differ
  (ratios, not microseconds, transfer between them).
- **Clock state changes the numbers.** Rates under a power cap or under tensor load are lower than at idle boost
  (5090: 2.9 vs 2.2-2.5 GHz; H200: about 1.5 GHz under tensor load vs 1,980 MHz reported). Record the clock and power
  limit with each number (see `gpu-power-cap-throttles-microbenchmarks`).
- **Competitor tables need provenance.** Numbers copied from other teams' repos are labelled with their source and
  were not all re-measured here.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](<https://arxiv.org/abs/1804.06826>)
- [Modeling Deep Learning Accelerator Enabled GPUs](<https://arxiv.org/abs/1811.08309>)
- [Evaluating Modern GPU Interconnect: PCIe, NVLink, NV-SLI, NVSwitch and GPUDirect](<https://arxiv.org/abs/1903.04611>)
- [A Study of Single and Multi-device Synchronization Methods in Nvidia GPUs](<https://arxiv.org/abs/2004.05371>)
- [A Symbolic Emulator for Shuffle Synthesis on the NVIDIA PTX Code](<https://arxiv.org/abs/2301.11389>)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](<https://arxiv.org/abs/2507.10789>)
- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<./sync-primitive-edge-cost-microbenchmarks.md>)
- [mma.sync and wgmma throughput/latency microbenchmarks](<./tensor-core-mma-microbenchmarks.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)
- [Cross-GPU ping-pong probe as a topology gate](<./cross-gpu-pingpong-topology-probe.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<./fixed-cost-decomposition-streaming-kernel.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)

<!-- END GENERATED REFERENCES -->
