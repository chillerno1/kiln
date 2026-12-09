---
id: cross-gpu-pingpong-topology-probe
name: Cross-GPU ping-pong probe as a topology gate
category: methodology
secondary_categories:
  - multi-gpu
  - hardware-os
summary: Before writing any multi-GPU engine code, measure the real GPU-to-GPU round trip on the
  actual motherboard (flag-only floor and per-payload cost at the activation sizes you will
  exchange, zero-copy vs cudaMemcpy, single hop and a 40-hop chain), and use a decision rule written
  in advance to pick between expert-split, pipeline and tensor parallelism.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via the chipset (PCH), no NVLink or
    P2P"
hardware_features:
  - cuStreamWaitValue32 / cuStreamWriteValue32 stream memory ops
  - write-combined mapped pinned host memory (CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED)
  - 128-bit vectorized mapped loads/stores
model_features:
  - MoE 256 experts per layer (expert-split candidate)
  - 40 layers (pp2 candidate)
  - hidden 2048 activations (4 KB per token in BF16)
models:
  - Qwen4-35B-A3B
bottleneck: PCIe
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - moe-expert-split-across-gpus
  - tensor-parallel-tp2-over-pcie
  - slow-pcie-slot-second-gpu-options
  - compressed-activation-exchange-over-pcie
  - write-combined-host-store-coalescing
  - hardware-fixed-cost-constant-tables
  - multi-gpu-topology-porting-map
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: "40-hop chain, per hop: flag-only floor 12.4 us; 4 KB (M=1) 24.2 us zero-copy vs 38.6 us
      cuMemcpyAsync; 32 KB (M=8) 37.5 us vs 60.1 us; R under the 35 us bar, so expert-split became
      the default topology"
lineage:
  origin: Original to the project's projects. The q4x blueprint (Antigravity research doc, Phase 0)
    made it a day-1 gate; the measurement pattern follows dsx's earlier host/PCIe characterization
    of the same the test machine box, which timed a GPU -> CPU -> GPU flag round trip over mapped
    memory with cuStreamWaitValue32.
  credit:
    - the project team
    - q4x agents (Antigravity / Gemini sessions)
    - dsx (bench/pcie.cu, bench/RESULTS.md)
  confidence: high
  source_urls: []
---

## What it does

How to split a model across two GPUs depends on one number more than any other: how long a small activation takes to
go from one GPU to the other and back. On the project's the test machine box the two RTX 3090s are badly mismatched (GPU0 on PCIe 4.0 x16
from the CPU, GPU1 on PCIe 3.0 x4 through the chipset, no NVLink and no peer-to-peer), so datasheet bandwidth says
little about latency at 4-32 KB, which is what a decode or verify step exchanges. The probe measures that round trip
on the real hardware, with the exact mechanism the engine would use, before any engine code is written. A decision rule
fixed in the blueprint then turns the number into a topology choice.

## How it works

`probes/pcie_pingpong.cu` (CUDA driver + runtime API, built with `nvcc -O3 -arch=sm_86 ... -lcuda`, run under the GPU
lock with GPUs otherwise idle and no CPU workers contending):

1. **Report the platform.** Device count, `cudaDeviceCanAccessPeer` both ways (0 on this box),
   `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1` per GPU, and 64 MB pinned H2D/D2H bandwidth per GPU (best of 5).
2. **Allocate the exchange buffers** as mapped pinned host memory, in two modes: write-combined
   (`CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED`) and cacheable write-back (`PORTABLE | DEVICEMAP`).
3. **Time one round trip R** exactly as the engine's handoff would work:
   - GPU0 writes the payload X into mapped host memory with a 128-bit vectorized kernel, then
     `cuStreamWriteValue32(ROUTE, seq)`.
   - GPU1's stream `cuStreamWaitValue32(ROUTE, seq, GEQ)`, a relay kernel reads X, writes Y to mapped host memory,
     then `cuStreamWriteValue32(GPU1, seq)`.
   - GPU0's stream waits on `GPU1 >= seq`, then a combine kernel reads Y into a device buffer.
   The kernels XOR or add a per-iteration salt into the data so nothing can be elided, and the relay writes a device
   scratch copy to force read completion.
4. **Sizes and variants.** 0 B (flag only), 4 KB (one token's 2048-wide BF16 activation, M=1) and 32 KB (M=8 verify)
   as zero-copy; 4 KB and 32 KB again with `cuMemcpyAsync` for comparison. Single hop: 50 warmup + 500 iterations,
   reporting GPU-event min/p50/mean/p95/p99 and wall p50/p95. A 40-hop chain (40 layers enqueued asynchronously, 20
   warmup + 100 iterations) gives the per-hop cost when hops are pipelined like a real step.
5. **Decide.** The blueprint's rule: if R <= 35 us, asymmetric expert-split dominates speculative verify and prefill;
   if R > 60 us, also build a `--topology pp2` mode with micro-batched prefill.

## Why it fits the hardware and the model

Without P2P, every byte between the cards crosses host memory, and the x4 chipset link adds latency and caps bandwidth
at about 3.3 GB/s (dsx measured H2D to GPU1 at 3.3 GB/s on the same box). Stream memory operations let each GPU wait on
a flag in host memory without the CPU in the loop, and write-combined mapping lets a kernel push its payload as full
bursts. A small-active MoE (Qwen4-35B-A3B: 256 experts, about 3B active) moves only a few KB per token per layer, so
the per-hop floor, not bandwidth, decides whether splitting experts across GPUs (two hops per MoE layer) beats a
pipeline split (one hop per token for the whole model) or tensor parallelism (an all-reduce per layer).

## Results

q4x, the test machine (2x RTX 3090, CUDA 13.5), write-combined mapped memory, per hop. The session reports these R values from
the 40-hop chain (per-hop cost with hops enqueued back to back); the single-hop numbers were not written down:

| Payload | Zero-copy (WC mapped + stream memops), per hop in 40-hop chain | cuMemcpyAsync |
|---|---|---|
| 0 B (flag only) | 12.4 us | n/a |
| 4 KB (M=1) | 24.2 us | 38.6 us |
| 32 KB (M=8) | 37.5 us | 60.1 us |

R landed at 24.2 us for M=1 and 37.5 us for M=8, at or under the 35 us expert-split bar for decode and close to it for
verify, and far below the 60 us pp2 threshold. q4x made `expert-split` the default topology: each layer's 256 experts
are partitioned between the GPUs by calibrated routing frequency into equal expected traffic; GPU0 publishes the BF16
input plus router picks into mapped WC memory and bumps a ROUTE flag; GPU1 wakes on `cuStreamWaitValue32_v2`, runs its
resident experts and writes partial sums; GPU0 overlaps the shared expert and its own experts with GPU1's round trip
(measured `wait_gpu1` 3.1 us at M=8 verify). `pp2` (layers 0-19 on GPU0, 20-39 on GPU1, one hop per token) was kept as
an option: slightly faster at raw M=1 (110.3 vs 102.4 tok/s) but slower on prefill (560.7 vs 626.3 tok/s). The
blueprint's pre-build model had predicted, for MTP-4 decode, pp2 228 tok/s (12.43 ms), expert-split 276 / 253 tok/s at
R = 25 / 50 us, and TP=2 288 tok/s at R = 40 us; TP=2 over this link was later rejected
([tensor-parallel-tp2-over-pcie](<../multi-gpu/tensor-parallel-tp2-over-pcie.md>)).

For comparison, dsx's earlier characterization of the same box measured a GPU -> CPU -> GPU flag round trip over
mapped memory with `cuStreamWaitValue32` at 5.3 us for GPU0 and 8.5 us for GPU1, and kernel launch at 1.17 us back to
back, 0.58 us in a CUDA graph and 3.8-5.2 us with a sync (`dsx-pr-review/dsx/bench/RESULTS.md`). The q4x 12.4 us floor
is a full GPU0 -> GPU1 -> GPU0 ping-pong, so the two numbers measure different paths.

## Tradeoffs and pitfalls

- Run the probe with the GPUs idle and no CPU expert workers contending for DRAM; host-memory contention moves the
  numbers.
- Measure at the payload sizes the engine will actually exchange. The floor (12.4 us) is half of the 4 KB cost, so
  shrinking payloads (Q8 instead of BF16 exchange) helps only down to the floor. q4x later tested Q8_0 exchange on
  decode: -0.24 ms/step (12.69 -> 12.45 ms) at a cost of +0.0039 KL and -0.51% top-1 on its T=8 eval, kept opt-in at
  first and made default in Wave 5.
- Measure the pipelined chain as well as the single hop; a real step enqueues many hops back to back.
- Probe both WC and cacheable mappings; WC is for GPU-written, GPU-read buffers and is slow for CPU reads.
- Check `CAN_USE_STREAM_MEM_OPS` first; without it the wait-value mechanism is unavailable.
- The probe answers latency, not the whole topology question: the later route-gap fix in Wave 5 (149 us -> 3.8 us by
  publishing router picks from parallel CTAs with an atomic done counter) shows that kernel-side publication can cost
  far more than the link.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<../multi-gpu/tensor-parallel-tp2-over-pcie.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<../multi-gpu/slow-pcie-slot-second-gpu-options.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<../multi-gpu/compressed-activation-exchange-over-pcie.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<./multi-gpu-topology-porting-map.md>)

<!-- END GENERATED REFERENCES -->
