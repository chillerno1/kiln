---
id: symmetric-memory-epoch-flag-barriers
name: Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags
category: multi-gpu
secondary_categories:
  - low-level-gpu
  - prefill-batching
summary: Replace torch's lockstep per-step matmul + reduce-scatter pipeline (16 symmetric-memory
  barriers per o_proj call at TP8) with per-destination staging slots announced by
  cuStreamWriteValue32 flags and pulled after cuStreamWaitValue32, then one end barrier and the same
  reduction order; on 8x H200 Muse Spark prefill this cut barriers from 18 to 2 per layer,
  bit-identical, 290.8 -> 247.0 us per call at 4K rows (TP4 graph replay). A planned follow-up
  replaces the remaining barriers with epoch-numbered ready/drained flags waited on with >= so they
  never need zeroing.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
hardware_features:
  - cuStreamWriteValue32 / cuStreamWaitValue32 stream memory operations
  - torch symmetric memory peer access
  - copy engines (cuMemcpyDtoDAsync)
  - NVLink
  - CUDA graphs
model_features:
  - TP8 attention output projection (o_proj) with reduce-scatter in sequence-parallel prefill
  - hidden 8192
  - 16K-token chunks
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - fused-matmul-reduce-scatter
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - symmetric-buffers-without-multicast
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - graph-replay-safe-flags-and-dependency-counters
  - cuda-graph-lifetime-safety-rules
  - software-grid-barrier-parity-counters
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "TP4 graph replay per call, torch -> ours: 290.8 -> 247.0 us at 4K rows, 517.3 -> 470.9 at
      8K, 998.2 -> 936.4 at 16K; bit-identical over 200 eager + 50 graph replays on all ranks;
      barriers 18 -> 2 per layer; priced 14-19 ms per 581 ms chunk (+1.4-1.9% geomean)"
  - project: muse-serving
    status: planned
    date: 2026-11-16
    result: Priced 4-8 ms of the remaining 12 ms per chunk, +0.5 to +1.0% geomean; not built
lineage:
  origin: "Original to the Muse serving team: Dev A designed and built the per-peer staging version
    from a trace of Dev D's run 23; a serving research teammate proposed the epoch-flag extension on
    2026-11-16 and found no prior art addressing these barriers. Epoch / sequence-number flags are a
    standard synchronization idiom (q4x uses monotonic ROUTE counters the same way)."
  credit:
    - Muse serving Dev A (design, build, rig proof)
    - Muse serving Dev D (run 23 trace)
    - Muse serving research teammate (epoch-flag design)
    - PyTorch (fused_matmul_reduce_scatter being replaced)
  confidence: medium
  source_urls: []
---

## What it does

With sequence parallelism, the Muse Spark stack ran the attention output projection as a fused matmul + reduce-scatter
(torch's `fused_matmul_reduce_scatter`) and the QKV input as a per-shard all-gather matmul, both on PyTorch symmetric
memory. Torch's implementation is a lockstep pipeline: at each of the world-1 steps every rank computes a partial,
pushes it to one peer, and then all ranks hit a symmetric-memory barrier before reusing buffers. A trace of 10
first-turn 16K chunks on all 8 ranks found 1,116 `c10d::symmetric_memory::barrier_kernel` launches per chunk, 18 per
layer, costing 33.7 ms per 581 ms chunk.

The barriers were uniform across ranks (per-rank means 50.1-54.1 us and 17.5-18.2 us for the two long kinds), so no
rank was systematically late. Most of the time was lockstep waiting on per-step jitter. The fix keeps every data
dependency but replaces step-by-step barriers with targeted flags and one barrier at the end.

## How it works

**Where the 18 barriers per layer were:**

| Count | Mean us | ms per chunk | Op | Role |
|---|---|---|---|---|
| 6 | 54.0 | 20.1 | torch fused matmul-RS (o_proj, >= 4096 rows) | after a step's push, before the flag memset |
| 7 | 17.8 | 7.7 | same | after the step's GEMM, before its push |
| 2 | 6.5 | 0.8 | same | before `reduce_partials` |
| 1 | 34.9 | 2.2 | same | entry barrier after norm_gate |
| 1 | 41.6 | 2.3 | qkv per-shard all-gather | barrier 1: previous call's peer reads of `storage` |
| 1 | 5.3 | 0.3 | same | barrier 2: publish the new shard |

**Per-peer staging (built, `matmul_reduce_scatter_p2p`):**

1. Allocate one staging slot per destination in symmetric memory: (world-1) x ceil(chunked_prefill_size / world) x
   8192 BF16, 235 MB at TP8 (192 MiB in the TP4 rig: "3 slots of 4096 x 8192"). No step ever reuses a buffer a peer
   may still be reading.
2. For each destination, compute the partial `A_shards[dst] @ W^T` with `aten.mm.out` straight into that destination's
   slot, alternating main and backend streams as torch does (including its 100-cycle sleep).
3. Announce each slot with one `cuStreamWriteValue32` into the destination's flag.
4. On the destination, a copy stream waits with `cuStreamWaitValue32` and pulls the partial with a device-to-device
   copy (copy engines, no SMs).
5. Compute this rank's own chunk, zero the flags, run one end barrier.
6. Sum with the same `reduce_partials` in the same order, so the result is bit-identical to torch's op.

The qkv all-gather's barrier 1 can go by double-buffering `storage` and flags by call parity: a rank passes call n-1's
barrier 1 only after its call n-2 copies have finished (main waits on the copy stream at the end of each call), so call
n's barrier 1 is redundant. Dev A proposed this in the pricing note, but it was not part of the built diff; the
Nov 16 research report says this "double-buffer idea 2 was never built".

**Allocation and fallback.** Slots and flags are allocated once, on the first eligible call, outside graph capture,
after all ranks agree over the CPU group (free-memory check plus a success all-reduce). Any failure, a first call
during capture, or a pass larger than the slot capacity uses torch's op on every rank (shapes are identical across
ranks, so all ranks make the same choice).

**Epoch flags (planned).** The Nov 16 research report counts three barriers per layer remaining: two in the qkv
all-gather (`sp_collective_gemm.py` L122, L125) and the end barrier of the reduce-scatter (which exists only to zero
the flags with `flags.zero_()`). LINEAGE.md records the built change as "18 to two per layer"; the sources do not
reconcile the two counts. The design:

- Ready flags carry a per-call number (an epoch) and consumers wait with "greater or equal", so flags are never reset.
- After pulling, each consumer's copy stream writes a "drained" epoch back to the producer.
- The producer's stream waits on the drained epoch only before it next overwrites that slot, one layer later, when the
  wait is normally already satisfied.

That removes the barrier kernels and keeps every dependency; only synchronization changes, so outputs stay
bit-identical. Estimated size: 2-4 KB of code, flags only, no new memory. Kill test: bit-identical on TP4 with 0
barrier kernels per layer in the trace, and at least 4 ms saved per chunk on 8 GPUs (a lat+q pair).

## Why it fits the hardware and the model

`cuStreamWriteValue32` / `cuStreamWaitValue32` let one GPU stream signal another through peer-mapped memory without
an SM-side barrier kernel, and copy engines move the partials without taking SMs from the GEMMs. The win scales with
the number of steps (world size) and with jitter between ranks. At TP8 torch's pipeline runs 16 barriers per o_proj
call against 1 for the staged version; at TP4 it is 8 against 1. The cost is symmetric memory proportional to the
chunk size, which a 16K-chunk prefill on 141 GB GPUs can afford.

## Results

| Test | Result |
|---|---|
| TP4 rig (Modal H200:4), `bench/sprs/rs_check.py` | Bit-identical to torch's op at 4K / 8K / 16K rows over 200 eager calls and 50 graph replays each, all 4 ranks, 0 mismatches |
| TP4 graph replay per call, torch -> ours | 290.8 -> 247.0 us (4K), 517.3 -> 470.9 (8K), 998.2 -> 936.4 (16K) |
| Threshold e2e, tiny Muse TP4, prompts 10,000-20,000 tokens, concurrency 1/4/8, graph and eager | All requests served; logprob differences 0.86-1.02, within rig noise |
| Priced on 8 GPUs | 14-19 ms per 581 ms chunk (2.4-3.3% of prefill); +1.4 to +1.9% geomean |
| Final stack | Barriers 18 -> 2 per layer; kept in speed3 (official 2.569x) |
| Epoch flags (planned) | Priced 4-8 ms of the remaining 12 ms per chunk, +0.5 to +1.0% geomean |

Rig cost for the build was about $21.6.

## Tradeoffs and pitfalls

- **Memory.** +192-235 MB of symmetric memory per GPU; slot reuse every two steps guarded by flags would halve it.
- **Never reallocate a captured buffer.** Symmetric-memory slots captured in CUDA graphs must never be reallocated
  after capture (LESSONS 87: the SP collective-GEMM workspace once grew on an oversized eager pass, freed the old one,
  and the next graph replay read freed memory, surfacing two syncs later in FA3). Allocate at the largest size once.
- **The first eligible call must not happen during capture.** Allocation needs a CPU-group agreement, which cannot
  run inside graph capture; in graph mode the warm-up allocates before capture.
- **Keep the reduction order.** Bit-identity depends on `reduce_partials` summing in torch's order. A different order
  would be a numerics change needing the full quality gate.
- **Flags that are zeroed need a barrier.** The remaining end barrier exists only to zero the flags safely; that is the
  reason for epoch numbering in the follow-up.
- **All ranks must take the same path.** Fallback decisions use shapes that are identical across ranks, or an
  all-reduce of a success bit, so no rank enters the custom path alone.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)

<!-- END GENERATED REFERENCES -->
