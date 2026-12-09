---
id: lock-free-cross-gpu-handoff-mapped-host-wait-value
name: Lock-free cross-device handoff via flags in mapped write-combined host memory
  (cuStreamWaitValue32/WriteValue32)
category: multi-gpu
secondary_categories:
  - moe
  - offload-memory
  - launch-fusion
  - low-level-gpu
summary: Publish each layer's routing and activations into zero-copy mapped pinned host memory with
  a sequence-numbered ready flag that other GPUs' streams wait on with cuStreamWaitValue32 (or a
  one-thread spin kernel) and CPU workers spin on, so GPUs without P2P and CPU expert workers
  exchange per-layer data with no host synchronization or cudaMemcpy and the exchange stays
  CUDA-graph compatible; 5.3 us GPU-CPU-GPU flag round trip in dsx, 24.2 us per 4 KB hop vs 38.6 us
  for cuMemcpyAsync in q4x.
hardware:
  - 2x RTX 3090 (sm_86) without P2P (the test machine box, GPU0 PCIe 4.0 x16 CPU lanes, GPU1 PCIe
    3.0 x4 via the PCH)
  - i7-12700K + 128 GB DDR4-3200
  - RTX 5090 (sm_120)
hardware_features:
  - cuMemHostAlloc PORTABLE|DEVICEMAP|WRITECOMBINED zero-copy mapped memory
  - cuStreamWaitValue32_v2 / cuStreamWriteValue32_v2 stream memory ops
  - __threadfence_system
  - PCIe posted writes
  - 16-byte coalesced stores into WC memory
  - "%globaltimer + __nanosleep spin kernel"
  - CUDA graphs
model_features:
  - MoE routed experts split across GPU0
  - GPU1 and CPU every layer
  - shared expert computed on GPU0 while others run
  - small per-token activation vectors at decode
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - nccl-free-allreduce-via-mapped-host-memory
  - cross-gpu-pingpong-topology-probe
  - dual-gpu-per-token-bubble-scheduling
  - shared-expert-overlap-with-cross-gpu-hop
  - graph-replay-safe-flags-and-dependency-counters
  - spinning-threads-own-physical-core
  - pinned-spin-then-park-cpu-expert-pool
  - compressed-activation-exchange-over-pcie
  - moe-expert-split-across-gpus
  - multi-gpu-tiered-expert-placement
  - slow-pcie-slot-second-gpu-options
  - cpu-gpu-split-of-ram-resident-experts
  - adaptive-gpu-expert-cache
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: GPU -> CPU -> GPU flag round trip 5.3 us on GPU0 and 8.5 us on GPU1 (bench/RESULTS.md, 2x
      RTX 3090 + i7-12700K); no host sync inside a token across 40 layers
  - project: q4x
    status: default
    date: 2026-12-03
    result: "40-hop ping-pong on the test machine: 0 B 12.4 us/hop p50 (p95 13.8), 4 KB 24.2 us/hop vs
      38.6 us for cuMemcpyAsync, 32 KB 37.5 vs 60.1 us; passed the R <= 35 us gate for expert-split;
      GPU1 wait 3.1 us in steady state"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 3-way GPU0/GPU1/CPU exchange in one CUDA graph per step, bit-identical to the host path;
      graphed decode T=1 12.69-15.04 ms and verify T=5 ~20-23.6 ms on the test machine for a 177B
      model; spin kernel instead of cuStreamWaitValue32 saves 40-55 us per CPU-tier slot (local
      decode T=1 4.07 -> 3.42 ms, verify T=5 8.08 -> 6.22 ms with other fixes)
lineage:
  origin: "Original to the project's dsx engine: design the tested revision 'Design: zero-copy decode
    orchestration across GPU0, GPU1 and the CPU' and implementation 4e0748e / eddb7cd in [local
    path] on 2026-10-17, built from pocket-engine experience with the cudarc driver API. The stream
    memory ops themselves are a CUDA driver API feature. q4x carried the primitive over
    (BLUEPRINT.md reuse table) and added write-combining and the ping-pong probe; qfnx ported q4x's
    version and added the spin-wait kernel."
  credit:
    - project contributors (dsx / DeepSeek Quant session)
    - q4x agent sessions
    - qfnx Claude agent
    - NVIDIA (CUDA stream memory operations)
  confidence: high
  source_urls: []
---

## What it does

On the project's the test machine box the two RTX 3090s cannot talk directly: GPU0 sits on CPU PCIe 4.0 x16 lanes, GPU1 on a PCIe 3.0
x4 slot behind the chipset, and there is no P2P or NVLink. The MoE engines on that box (dsx for DeepSeek-V4.1, q4x
for Qwen4-35B-A3B, qfnx for Qwen3.8-Flash-Next) split each layer's routed experts between GPU0, GPU1 and CPU threads,
so every layer needs a round trip: GPU0 sends the routing picks and the expert input out, GPU1 and the CPU compute
their experts and send partial sums back. With 40 to 48 layers per token, a host synchronization or a `cudaMemcpy`
per hop costs too much.

The handoff puts one buffer in pinned host memory that is mapped into both GPUs and visible to the CPU. Producers
write data straight into it from kernels and then bump a 32-bit flag; consumers wait on the flag without involving
the host thread that launches work. GPU streams wait with `cuStreamWaitValue32` (the GPU front end polls the host
word) or, in qfnx, with a one-thread spin kernel; CPU workers spin on the same word. No driver call or host wait sits
on the critical path, and since the waits are stream operations they can be captured in a CUDA graph.

## How it works

**Buffer.** `cuMemHostAlloc(PORTABLE | DEVICEMAP | WRITECOMBINED)` (q4x, q38x) or `DEVICEMAP` without WC (dsx, and
qfnx's cached mapped buffer). It holds forward slots (activation x, the expert ids, weights and token count), return
slots (each device's summed expert partial) and the u32 flags. Each flag sits on its own 64-byte line (dsx offsets
ROUTE 0, CPU 64, GPU1 128, NTOK 192, SEL 256, WTS 512, X 1024; q4x OFF_FLAG_ROUTE 0, OFF_FLAG_GPU1 64, ...) so a
producer's write never shares a line with another flag.

**Per layer, dsx (DeepSeek-V4.1, top-6 of 384 experts + 1 shared).**

1. GPU0 runs attention and the router, writes the 6 expert ids, weights and x into mapped memory, and raises the
   `route` flag with a stream write-value memop after a system fence.
2. The CPU coordinator thread (on its own core, 16) spins on `route`; its pool threads compute the RAM-resident experts
   and write one partial sum plus their flag.
3. Each aux GPU's stream was pre-enqueued with `cuStreamWaitValue32(route, seq, GEQ)`; it reads x zero-copy, runs its
   resident experts, writes its partial into its own slot and raises its flag.
4. Meanwhile GPU0 runs its own cached experts and the shared expert, then stream-waits on every flag and adds the
   partials. Each expert is computed in exactly one place per token.

Flags are sequence numbers: token k, visit v gives `k * visits + v + 1` (a visit is a layer, or with the loop adapter
a layer on one pass). They never rewind (`seq_base` is monotonic), so a stale flag from an earlier token can never
satisfy a GEQ wait. Up to `MAXT = 8` tokens go through one handoff for verify passes, and up to `MAX_AUX = 5` aux GPUs
have flags and slots.

**q4x additions (WC and the probe).** The producing kernel writes data with plain coalesced 16-byte (`float4` /
`uint4`) stores into the WC mapping, issues `__threadfence_system`, and the last CTA writes the sequence number into
the flag (or the stream does `cuStreamWriteValue32_v2`). The consumer stream issues `cuStreamWaitValue32_v2(flag, seq,
GEQ)` before its kernels and then loads the rows zero-copy. Before any engine code, the probe `probes/pcie_pingpong.cu`
built a 40-hop chain on the real x16 + x4 topology and set a gate (R <= 35 us per hop at M=8) that the expert-split
topology had to pass.

**qfnx: a 3-way exchange inside one graph per step (Qwen3.8-Flash-Next, top-10 + shared).** Per MoE layer slot i:

1. GPU0 runs `router_logits` + top-k; `eng_moe_jobs` classifies each pick by the device owner table (slot >= 0 GPU0,
   -1 GPU1, -2 CPU), builds GPU0's job tables on device, publishes {expert, weight bits, class} and x, then
   `cuStreamWriteValue32(route_flag[i], 1)` after a system fence.
2. GPU1's stream waits on `route_flag[i]`, copies x in, builds its job tables from the published picks and a static
   `g1_off` table, runs its experts, writes its merged partial and sets `g1_flag[i]`.
3. The CPU worker polls `route_flag[i]`, runs `CpuMoe` on the CPU picks from the pinned arena, writes its partial and
   sets `cpu_flag[i]`. If the owner table shows no CPU picks in that layer, GPU0's `eng_wait_cpu` skips the wait.
4. GPU0 runs the shared expert and its own experts, waits both flags and merges deterministically
   `((g0 + g1) + cpu) + shared`, each device summing its experts in ascending expert id.

Flags here are static per slot (value 1) and zeroed by GPU0 at the end of the step; the host synchronizes once per
step. Jobs beyond `njobs` get m = 0 so grids stay fixed for capture. The host-synchronous path is kept as the
`--no-graphs` fallback and is bit-identical.

**qfnx spin-wait kernel.** `eng_wait_flag<<<1,1>>>` reads `%globaltimer`, loops while `*(volatile u32*)flag < value`
with `__nanosleep(32)`, gives up after `timeout_ns` (60 s for the CPU exchange flags, so a dead producer cannot hang the GPU; the host reports it), and
ends with `__threadfence_system`. It is graph-capturable and replaced `cuStreamWaitValue32` for CPU-written flags.

## Why it fits the hardware and the model

At decode the activation per token is one small vector (DeepSeek-V4.1 hidden 5120; Qwen4-35B-A3B 2048), so even the
3.3 GB/s x4 link moves it in microseconds; what kills performance is per-hop software overhead, not bytes. Mapped
memory removes the copy-engine setup (cuMemcpyAsync was 14-23 us slower per hop), stream memops remove the host
thread, and write-combining lets GPU stores stream out as full PCIe bursts. MoE makes the split natural: each device
owns a disjoint set of experts and returns one summed partial, so the return traffic is also one vector per token.
GPU0 hides the round trip by computing the shared expert and its own experts while GPU1 and the CPU work.

## Results

| Project | Measurement | Conditions | Result |
|---|---|---|---|
| dsx | GPU -> CPU -> GPU flag round trip, mapped memory + cuStreamWaitValue32 | 2x RTX 3090 + i7-12700K (the test machine) | 5.3 us on GPU0, 8.5 us on GPU1 (DESIGN.md rounds to ~6 us) |
| q4x | 40-hop chain, p50 per hop | the test machine, CUDA 13.5 | 0 B 12.4 us (p95 13.8); 4 KB (M=1) 24.2 us; 32 KB (M=8) 37.5 us; single cold hop 22.4 / 28.7 / 39.9 us |
| q4x | zero-copy kernel store/load vs cuMemcpyAsync | same | 24.2 vs 38.6 us at 4 KB, 37.5 vs 60.1 us at 32 KB |
| q4x | WC vs write-back mapping | 32 KB | WC ~0.8 us faster |
| q4x | engine steady state | expert-split | GPU1 wait 3.1 us |
| qfnx | cuStreamWaitValue32 vs spin kernel on CPU-written flags | step profiler | stream wait 40-55 us per slot; with the spin kernel exchange latency each direction 4-60 -> about 1-6 us, and GPU0 resumes ~5 us after the CPU draft step |
| qfnx | end to end | the test machine, 177B model | decode T=1 12.69-15.04 ms, verify T=5 ~20-23.6 ms, bit-identical to the host path |
| qfnx | with spin kernel and other fixes | local box | decode T=1 4.07 -> 3.42 ms, verify T=5 8.08 -> 6.22 ms |

dsx's estimate was that GPU1 is busy only ~2-3% of the token, yet removing its experts from the CPU's RAM reads is
what pays.

The 40-55 us stream-wait cost qfnx measured is far above dsx's 5.3 us round trip and q4x's 3.1 us GPU1 wait with the
same API on the same box. The records do not explain the gap; qfnx's flags were CPU-written in a cached (non-WC)
mapped buffer and its waits were inside graphs, which differ from the other two setups.

## Tradeoffs and pitfalls

- Flags must be 64 bytes apart, and sequence numbers must be monotone (dsx, q4x). Graph replays cannot bake in a
  changing seq, so q4x uses static per-graph flag slots reset in-graph by `zero_u32_buf`; qfnx uses static value-1
  flags zeroed at step end.
- qfnx hit a real race: GPU0 cleared the flags at step end before a descheduled CPU worker had read them, giving a
  30 s "timed out waiting for route flag". Fix: GPU0 waits for the CPU flag of the step's last slot (the worker sets
  every slot's flag in order) before zeroing. It showed up only under CPU load from other processes.
- `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1` reports 0 on CUDA 13.5, but the `_v2` functions work; probe the
  call, not the attribute.
- Scalar or 1-byte writes into WC host memory waste the link; use 16-byte coalesced stores. Reads from WC memory are
  uncached and slow, so each consumer should read each slot once (and many threads reading the same address is
  worse).
- dsx: an `htod_sync` copy on the NULL stream raced queued kernels; copies must be in stream order (22ef7a8).
- Spinning CPU threads each need their own physical core, off the GPU launch thread's core
  ([spinning-threads-own-physical-core](<../cpu-kernels/spinning-threads-own-physical-core.md>)).
- nvidia-smi shows GPU1 nearly idle because time spent in a stream wait counts as idle; that is expected.
- The spin-wait kernel occupies one thread / SM slot while waiting, and needs a timeout so a dead producer surfaces as
  an error rather than a hang.
- **Count the system fences.** `__threadfence_system` is expensive when every CTA issues it: qfnx measured about 10 us
  for a per-block system fence in its router kernel on the RTX 3090 and removed it, because the consumer there is
  signalled by a stream write after the kernel completes, which already orders the stores (the copy kernel in
  `dense.cuh` carries the same note). Keep the system fence only where a kernel itself publishes a flag, and only in
  the last CTA. q4x shapes the publishing kernel for it: GPU1's MoE down-reduce, which writes its partial into the WC
  mapping and raises the flag inline, runs as 32 CTAs of 4 warps instead of the 128 one-warp CTAs used for GPU0's
  local reduce, giving 4x fewer `__threadfence_system` stalls on the inline-flag path.
- One-kernel designs that need every block resident at once (a fully fused hyper-connection site, for example) risk
  deadlock next to the engine's spin-wait kernels, which hold SM slots while they poll; the qfnx dense agent left that
  fusion undone for this reason.
- All traffic crosses the slow x4 link; the pattern hides latency, not bandwidth. For large prefill exchanges see
  [compressed-activation-exchange-over-pcie](<./compressed-activation-exchange-over-pcie.md>).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Cross-GPU ping-pong probe as a topology gate](<../methodology/cross-gpu-pingpong-topology-probe.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<./dual-gpu-per-token-bubble-scheduling.md>)
- [Early ROUTE signal to overlap the shared expert with the cross-GPU expert hop](<./shared-expert-overlap-with-cross-gpu-hop.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<../cpu-kernels/spinning-threads-own-physical-core.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<../cpu-kernels/pinned-spin-then-park-cpu-expert-pool.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)

<!-- END GENERATED REFERENCES -->
