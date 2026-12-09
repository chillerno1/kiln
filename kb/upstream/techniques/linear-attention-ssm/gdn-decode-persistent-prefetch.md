---
id: gdn-decode-persistent-prefetch
name: Persistent prefetching GDN decode kernel
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: Keep decode blocks resident and let each walk (sequence, value head) work items, staging
  the next one or two items' 32 KB bf16 states and their q/k/v/gate inputs into shared memory with
  cp.async while the current item computes, and fold the delta-rule update into one pass so the
  kernel keeps HBM busy instead of alternating load, compute, store.
hardware:
  - B200 (sm_100a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - cp.async 16-byte copies completing on an mbarrier
  - persistent blocks (2 per SM)
  - shared-memory double/triple buffering
  - CUDA graphs
model_features:
  - Gated DeltaNet linear attention, 128x128 bf16 state per value head
  - 16 key heads, 32 (9B) or 48 (27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - gdn-decode-register-resident-state
  - gdn-decode-amd-gfx942-layouts
  - gdn-gated-rmsnorm-half-warp
  - gdn-state-half-precision-storage-fp32-math
  - mbarrier-ring-protocol
  - cuda-graph-per-decode-step-shape
  - littles-law-bytes-in-flight-weight-streaming
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200, 64 sequences x 48 heads (27B): 115 -> 78 us (be7ef26), then 78 -> 69 us with input
      staging (2681ca0); 128 seqs 232 -> 150 -> 131 us; 27B at 64 in flight 1,583 -> 1,646-1,672
      tok/s; RTX 5090 parity"
lineage:
  origin: Original design in pocket-engine; measured against FlashInfer's bf16-state GDN decode on
    B200 (one CTA of 128 rows per head, 16-byte loads, state loads issued before q/k normalization),
    which is still faster
  credit:
    - project contributors (pocket-engine sessions)
    - flashinfer-ai (reference point)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer
---

## What it does

At decode every token reads and writes its sequence's whole recurrent state: on Qwen3.8-27B that is 48 value heads
x 32 KB (bf16) per GDN layer, about 201 MB per step for 64 sequences. The earlier kernel (`gdn_recurrent`, one
block per (sequence, value head), state in registers; see [gdn-decode-register-resident-state](<./gdn-decode-register-resident-state.md>)) loads a state,
computes, and stores, in strict sequence. Two blocks per SM do that in lockstep, so HBM is idle while they compute.
On a B200 it moved state at 1.75 TB/s, the same rate as on an RTX 5090 with a quarter of the bandwidth.

`gdn_decode` keeps blocks resident and pipelines: while a block computes item n, the states for items n+1 (and
n+2) are already landing in shared memory.

## How it works

- **Work items.** Items are (sequence, value head) pairs, `items = seqs * Hv`. Block b takes items
  `b, b + gridDim.x, b + 2 gridDim.x, ...`. 256 threads per block, 2 blocks per SM (`__launch_bounds__(256, 2)`).
- **Buffers.** `nbuf` = 2 or 3 shared-memory buffers of one state each (32 KB in bf16, contiguous in global
  memory). Every thread issues its share of an item's state as 16-byte `cp.async` copies that arrive on that buffer's
  mbarrier (`full[b]`), skipping the load for a fresh sequence. Compute on item n waits on `full[n % nbuf]` with
  `mbarrier.try_wait.parity`.
- **Inputs staged with the state (`[revision omitted]`).** The item's first-token q, k, v, gate input z, and the words
  holding a and b travel in the same cp.async group into `sin[nbuf][4][128]` and `sba[nbuf][2]`, so the math never
  waits on a global load. The key head for value head h is `tiled ? h % Hk : h / (Hv / Hk)` (GGUF tiled vs HF
  grouped order).
- **Thread layout.** Thread (warp w, lane l) holds columns `8 (l % 16) .. +7` of rows `l / 16 + 2w + 16i`,
  `i < 8`, so each warp reads two whole 128-wide rows per step with 16-byte accesses.
- **One-pass update.** With `kS = k^T S` and `qS = q^T S` of the decayed state, both computed in one sweep:

  ```
  delta = (v - kS) * beta
  o     = qS + delta * (q . k)
  S    += k delta^T
  ```

  `o` no longer needs a second pass over the updated state. `q.q`, `k.k` and `q.k` share one block reduction (for
  fresh states with rounded q/k they keep their own).
- **Fused epilogue.** The gated RMSNorm with silu(z) (and the optional FP8 copy for out_proj) stays in the kernel,
  as in `gdn_recurrent`.
- **Shape and tuning.** `gdn_decode_shape` in `model.rs` picks grid and `nbuf`; `pocket-engine tune` sweeps buffers
  and blocks per SM. The kernel compiles only for sm_90 and up; AMD keeps `gdn_recurrent`.

## Why it fits the hardware and the model

Decode GDN is pure state streaming: tiny math per byte. On a B200 one block's load-compute-store cannot keep enough
bytes in flight to cover HBM latency; overlapping the next item's 32 KB load with the current item's compute raises
bytes in flight without raising occupancy. On an RTX 5090 the old kernel already ran at memory bandwidth (about
1.8 TB/s), so both kernels tie there. The design depends on the state being bf16: two f32 states (64 KB each) would
not fit two buffers per block at 2 blocks per SM.

## Results

| Hardware | Workload | Before | After |
|---|---|---|---|
| B200 | 64 sequences x 48 heads (27B), gdn_recurrent -> gdn_decode (`be7ef26`) | 115 us | 78 us |
| B200 | 128 sequences x 48 heads | 232 us | 150 us |
| B200 | 64 seqs, + inputs staged with the state (`[revision omitted]`) | 78 us | 69 us |
| B200 | 128 seqs, + inputs staged | 150 us | 131 us |
| B200 | 27B end to end, 64 requests in flight | 1,583 tok/s | 1,646 tok/s (1,672 on a second pod) |
| RTX 5090 | both kernels | at memory bandwidth | parity |

Outputs and states match gdn_recurrent and the chunked kernels (`bench-gdn --check`).

Effective bandwidth is still well below the B200's: 201 MB in 78 us is 2.6 TB/s, and a no-graphs profile of 27B at
64 in flight later measured gdn_decode at 56 us per call (about 3.6 TB/s). FlashInfer's bf16-state decode on B200 does
64 x 64 heads in 48 us, about 5.6 TB/s, using one CTA of 128 rows per head, 16-byte loads, and state loads issued
before the q/k normalization. Closing that gap was left open; DeltaLog (arXiv 2608.15533, deferred state writes,
1.34-1.60x on H200 at batch 64-512) was noted as an option.

## Tradeoffs and pitfalls

- **TMA would be simpler and is a trap under CUDA graphs.** A bulk copy could stage a state in one instruction,
  but a kernel that uses TMA cost about 14 MB of device memory per CUDA graph node: 3.4 GB across Qwen3.5-9B's decode
  graphs. cp.async per thread was chosen instead.
- Two 32 KB buffers do not fit AMD's 64 KB LDS per block, so the kernel is NVIDIA-only.
- The one-pass output formula relies on `S_new = S_decayed + k delta^T`, so `q^T S_new = qS + (q . k) delta`;
  any change to the update order (for example applying the decay after the update) breaks it.
- With few sequences, persistent blocks have few items each and the prefetch has nothing to overlap; that regime is
  where the earlier one-block-per-item kernel and splits matter (see gdn-decode-value-column-split).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<./gdn-decode-amd-gfx942-layouts.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)

<!-- END GENERATED REFERENCES -->
