---
id: dram-contention-ceiling-host-expert-streaming
name: Measured DRAM-contention ceiling for RAM-to-GPU expert streaming
category: offload-memory
secondary_categories:
  - methodology
  - cpu-kernels
summary: A copy-only bench showed that when CPU expert threads read the same RAM arena that the GPU
  streams experts from, host-to-device copies are bound by DRAM bandwidth, not by pinning, hugepages
  or the number of copy streams, so the lever is the CPU/stream split of expert work.
hardware:
  - RTX 3090 (sm_86) x2 on the test machine
  - i7-12700K
  - 128 GB DDR4-3200 dual channel
  - local RTX 5090 workstation
hardware_features:
  - DDR4-3200 dual channel (~36-42 GB/s)
  - PCIe 4.0 x16 to GPU0
  - copy engines
  - pinned host memory
model_features:
  - MoE experts in a pinned RAM arena
  - computed by CPU threads in place and streamed to GPU0 over PCIe
models:
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - hugepage-pinned-host-arena
  - cpu-gpu-split-of-ram-resident-experts
  - pcie-streaming-of-missed-experts-to-gpu
  - prefill-expert-streaming-across-multiple-host-links
  - dram-refresh-frequency-tuning-cpu-experts
  - hardware-tuned-cpu-expert-host-avx512-ddr5
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: GPU0 pinned H2D 12.4 GB/s alone, 4.1-7.3 GB/s with 2-16 arena-reading CPU threads (readers
      26.6-30 GB/s); locally 28-29 GB/s with the CPU tier on, 43 GB/s with it off
lineage:
  origin: "Original measurement in qfnx (the project's Qwen3.8-Flash-Next engine): an h2d bench
    written by the qfnx engine agent and run by the project team on the test machine."
  credit:
    - the project team
    - qfnx Claude engine agent
  confidence: high
  source_urls: []
---

## What it does

qfnx keeps every Qwen3.8-Flash-Next expert in a pinned RAM arena. CPU threads compute non-resident experts in place
from that arena while GPU0 also streams some of them over PCIe to run on the GPU. Both consumers read the same DRAM.
Before tuning pinning, hugepages or the number of copy streams, qfnx measured what bounds the copies. The answer was
DRAM bandwidth: with the CPU tier reading, the copy engine gets what is left. That moved the work to balancing the
CPU/stream split and shrinking what each side must read.

## How it works

The method is a copy-only bench in three configurations:

1. **Copies alone.** Pinned host to GPU0, no other load. On the test machine this measured 12.4 GB/s.
2. **Copies with arena readers.** The same copies while 2, 4, 8 or 16 CPU threads stream through the arena the way
   the CPU expert kernels do. On the test machine the copies fell to 4.1-7.3 GB/s while the readers took 26.6-30 GB/s. The
   two together sit at about the box's DRAM bandwidth (~36 GB/s in ENGINE_STATUS; dsx measured 39.5-42.4 GB/s
   peak reads on the same box).
3. **Allocator A/B.** Locally, a hugepage arena (`QFNX_ARENA_HUGEPAGE=1`, anonymous mmap with `MADV_HUGEPAGE`, then
   `cuMemHostRegister`) and a `cuMemHostAlloc` arena both copied at 28-29 GB/s with the CPU tier on. With the CPU
   tier switched off the copies reached 43 GB/s.

The bench also checked link state: `nvidia-smi` showed GPU0 idling at P8 / PCIe Gen1 and ramping to P2 / Gen4 x16
within a moment of live prefill, so a low link state did not explain the low number.

The conclusion recorded in qfnx: copy bandwidth is DRAM-bound, not a pinning problem. More copy streams cannot help
because they draw on the same DRAM. The adaptive CPU/stream split is the control, and on the test machine, whose DDR4 is slower
than the local box's memory, it should settle at a different share.

## Why it fits the hardware and the model

A consumer desktop with dual-channel DDR4-3200 has about 40 GB/s of DRAM bandwidth in total, while a PCIe 4.0 x16
link can pull about 25 GB/s on its own. A CPU expert tier that streams weights at 27-30 GB/s therefore leaves very
little for DMA. On server hosts with 8-12 memory channels the same split would look very different (dsx's rented
EPYC twin read RAM at 101 GB/s). The finding applies whenever CPU compute and H2D streaming share one memory
system.

## Results

| Condition (the test machine unless noted) | GPU0 H2D | CPU readers |
|---|---:|---:|
| Copies alone | 12.4 GB/s | none |
| Copies + 2-16 arena-reading threads | 4.1-7.3 GB/s | 26.6-30 GB/s |
| Local box, hugepage arena, CPU tier on | 28-29 GB/s | (CPU tier running) |
| Local box, cuMemHostAlloc arena, CPU tier on | 28-29 GB/s | (CPU tier running) |
| Local box, CPU tier off | 43 GB/s | none |

In the earlier Prefill v3 profile at 8192 tokens, GPU0's expert H2D ran at only 8-10 GB/s, which is what prompted the
bench. In Round 2 at 8192 tokens the CPU tier's submit-to-done time was 1,552.5 ms (driving a 507.9 ms wait for
partials), which put it on the critical path. qfnx's next steps came from this: shift experts from the CPU to
the GPU0 stream when the CPU lags, a many-row CPU kernel that decodes each tile once for all rows, and smaller
partials.

## Tradeoffs and pitfalls

- The 12.4 GB/s copy-only figure on the test machine is close to the 13-13.5 GB/s dsx measured from 4 KiB-page pinned memory
  under the test machine's IOMMU, against 24.6-24.7 GB/s from hugepages (see
  [hugepage-pinned-host-arena](hugepage-pinned-host-arena.md)). qfnx's default arena is `cuMemHostAlloc`, so the
  copy-only number on the test machine may include the IOMMU 4 KiB penalty, which the local box does not show. This is an
  inference from the two projects' numbers, not a measurement. Run the hugepage A/B on the target host before you
  call hugepages neutral.
- the project's Round 2 message in the qfnx transcript called the 12.4 GB/s "PCIe 3.0 x16" speed. The live `nvidia-smi` check showed Gen4 x16
  under load. Check the link state during the workload, not at idle.
- Budget expert streaming at about 10-12 GB/s on the test machine when the CPU tier is active, not the link's rated speed.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Hugepage-backed pinned host arena for full-speed H2D DMA](<./hugepage-pinned-host-arena.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<./pcie-streaming-of-missed-experts-to-gpu.md>)
- [Prefill expert streaming split across every fast host link](<./prefill-expert-streaming-across-multiple-host-links.md>)
- [DDR4 frequency and refresh (tRFC/tREFI) tuning for RAM-bound CPU experts](<../hardware-os/dram-refresh-frequency-tuning-cpu-experts.md>)
- [Hardware-tuned CPU-expert host: AVX-512 kernels, overclocked DDR5, O_DIRECT hugepage arena](<../cpu-kernels/hardware-tuned-cpu-expert-host-avx512-ddr5.md>)

<!-- END GENERATED REFERENCES -->
