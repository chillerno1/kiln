---
id: deepep-low-latency-dispatch-combine
name: DeepEP low-latency dispatch/combine mechanics (completion tags, hook-based two-phase receive)
category: moe
secondary_categories:
  - multi-gpu
  - launch-fusion
summary: DeepEP v1.2.1's low-latency expert-parallel path detects that all sends finished with tag
  arithmetic on one counter (expected count and completions both land on it; done at exactly 2*TAG),
  publishes receive counts as -n-1 so 0 means 'not arrived', writes a packed per-expert receive
  buffer whose counts are DeepGEMM's masked_m, and splits send and receive into separate launches
  via a returned hook so RDMA proceeds with no SMs held; combine is zero-copy from the GEMM and
  weights in FP32.
hardware:
  - H800 / H100 multi-node (NVLink + InfiniBand)
  - H200 (sm_90a) single-GPU mapping studied
hardware_features:
  - NVLink st_release_sys stores
  - IBGDA (GPU-initiated RDMA via NVSHMEM)
  - atomic counters with release/acquire
  - TMA 1-D bulk load/store
  - cooperative-groups grid sync
model_features:
  - MoE expert parallelism with top-k routing
  - FP8 dispatch with per-128 amax scales
models:
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - deepgemm-masked-grouped-gemm-topk-slots
  - ep-all-to-all-vs-allgather
  - flag-in-data-small-allreduce-ll-lamport
  - gemm-epilogue-writes-into-peer-comm-buffers
  - symmetric-memory-epoch-flag-barriers
  - gemm1-gemm2-readiness-signaling
  - in-gemm-routing-no-prep-kernel
  - dp-attention-ep-moe-allgather-alltoall
  - moe-expert-output-transport-on-copy-engines
  - green-context-dispatch-partition
  - pad-aware-moe-reduce-under-ep
  - bulk-reduce-topk-combine
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: Pattern reference only, nothing run. Mapped onto the single-GPU H200 kernel as ideas for
      prep-free counting and per-block combine signals
lineage:
  origin: DeepSeek's DeepEP (v1.2.1, csrc/kernels/internode_ll.cu; MIT except ibgda_device.cuh and the
    NVSHMEM patch, which fall under the NVSHMEM SLA). The per-expert-block comp_signal overlap is
    from DeepEP's antgroup-opt branch (Ant Group). DeepEP main (V2, f6aa38f) dropped the low-latency
    kernels and NVSHMEM in favor of NCCL Gin.
  credit:
    - DeepSeek (deepseek-ai/DeepEP)
    - Ant Group (DeepEP antgroup-opt branch)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepEP
    - https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md
---

## What it does

Expert parallelism (EP) sends each token's hidden state to the ranks that own its top-k experts (dispatch), runs the
experts, and sends the outputs back to be summed (combine). At decode the messages are tiny and latency is
everything, so DeepEP's low-latency (LL) kernels avoid every barrier they can. Three ideas are reusable even on a
single GPU:

1. **Barrier-free completion detection** by tag arithmetic: the receiver learns both "how many to expect" and "all
   of them are done" from one counter's value.
2. **Signed count publishing**: writing `-n-1` instead of `n` so zero means "not arrived yet" and an empty expert is
   still signalled.
3. **Hook-based two-phase launch**: the host launches only the send phase and gets back a hook that launches the
   receive phase later, so the network transfer proceeds with zero SMs held while other work (the other
   micro-batch's GEMM) runs.

## How it works

All line numbers refer to DeepEP v1.2.1 `csrc/kernels/internode_ll.cu` as recorded in the study notes.

**Dispatch send (lines 91-178).** One CTA per token (`token_idx += num_sms`). All warps but the last cast the token
to FP8 with per-128 amax scaling; then warp `w < num_topk` sends to expert `topk_idx[token][w]`:

```
slot = atomicAdd(atomic_counter_per_expert[dst_expert], 1)        # claim a slot in the receiver's buffer
copy over NVLink (warp copy) or nvshmemi_ibgda_put_nbi_warp (RDMA)
atomic_add_release(atomic_finish_counter_per_expert[dst_expert], 1)
```

**Completion tag (lines 179-227).** The last warp of each SM counts `topk_idx` for its slice of experts and adds
`FINISHED_SUM_TAG - sum` to that expert's finish counter; SM0 adds `FINISHED_SUM_TAG` to every expert
(`FINISHED_SUM_TAG = 1024`, `configs.cuh:9`). Every completed send adds 1. The counter therefore reaches exactly
`2 * TAG` only when the expected count is known and every send has finished:

```
TAG (from SM0) + (TAG - expected) (from the counting warp) + expected (from sends) = 2 * TAG
```

No separate barrier is needed, and the order of the three contributions does not matter.

**Count publish (lines 220-244).** The responsible warp writes `-num_tokens_sent - 1` into the receiver's
`rdma_recv_count[local_expert][src_rank]` (NVLink `st_release_sys`, or an IBGDA atomic add).

**Dispatch receive (lines 247-334).** One warp group per (local expert, source rank). Sub-warp 1 spins on
`rdma_recv_count`, decodes `n = -v - 1`, and claims a begin offset with `atomicAdd(packed_recv_count[expert], n)`,
recording `packed_recv_layout_range[expert][src_rank] = pack(n, begin)`. Warps copy tokens into
`packed_recv_x[local_expert][begin + i]`, shape `[num_local_experts, num_ranks * num_max_tokens, hidden]`, with FP8
scales transposed into DeepGEMM's scale-factor layout. `packed_recv_count` is exactly DeepGEMM's `masked_m`, so the
masked grouped GEMM consumes the buffer directly. When send and receive run in the same launch, a
`cg::this_grid().sync()` (line 252) separates them.

**Two-phase hook (configs.cuh:20-21; deep_ep.cpp:1091-1202).** Phases are `LOW_LATENCY_SEND_PHASE = 1` and
`RECV = 2`; the kernel `goto`s past the disabled phase. With `return_recv_hook`, `Buffer::low_latency_dispatch`
launches only the send phase on the compute stream (line 1134), with no comm-stream event, and returns
`recv_hook = [=]{ launcher(LOW_LATENCY_RECV_PHASE); }` (lines 1197-1199). Combine works the same way (lines
1287-1302).

**Combine (lines 554-919).** Send: one warp group per (local expert, destination rank) reads `layout_range` and
sends each expert-output row back to `rdma_recv_x[global_expert][src_token]` on the source rank through a 3-stage
TMA smem pipeline, then NVLink `tma_store_1d` or an RDMA put, optionally LogFMT-compressed. With `zero_copy` (lines
675-677) the GEMM writes directly into the RDMA send buffer (`get_next_low_latency_combine_buffer`,
deep_ep.cpp:1313). Each finished (expert, rank) bumps `rdma_recv_flag[global_expert]`. Receive: spin on each expert's
flag, grid sync, then per token a TMA load warp streams the top-k rows through a 3-stage ring and reduction warps do
`accum += float(bf16) * topk_weight` in FP32, cast to BF16 and TMA-store `combined_x`. v1 LL applies the routing
weight in combine (DeepGEMM Mega MoE applies it in the GEMM1 epilogue instead).

**Per-block overlap (antgroup-opt 76f0271, internode_ll.cu:925-1140).** `comp_signal` holds one int32 per (local
expert, m-block of 64 rows). The combine kernel builds a smem prefix sum over experts of
`max(1, ceil(packed_recv_count[e] / block_m))` (empty experts take one slot), CTAs stride over the flattened
(expert, m-block) list, and each spins `ld_acquire(comp_signal[e][mb]) == threshold` before sending that block. So
combine starts per expert block as GEMM2 tiles finish rather than after the whole GEMM. It requires
`return_recv_hook`. The signal producer (a GEMM that increments the counter per finished N-tile) is not in upstream
DeepGEMM; the study inferred it lives in a fork such as sgl-project's DeepGEMM.

## Why it fits the hardware and the model

The mechanisms exploit release/acquire atomics that are visible across NVLink and, through IBGDA, across nodes,
so a GPU can learn completion from a value instead of a collective. The two-phase hook exists because RDMA engines
move data without SMs: holding a kernel resident while waiting for packets wastes compute that the other
micro-batch could use. MoE top-k routing makes per-expert counts variable and often zero, which is why the `-n-1`
encoding and the masked layout matter.

On a single GPU (the Muse H200 kernel, 1-32 tokens, 32 local experts) the transport is irrelevant but the counting
patterns carry over: a `TAG - expected` plus `+1` per item counter can replace a prep launch, and per-block readiness
signals can replace a grid barrier between GEMM2 and combine.

## Results

No measurements in our projects. The DeepEP v1.2.1 README, as quoted in our sources, reports 153 GB/s dispatch
(FP8) and 158 GB/s combine (BF16) on H800 (about 160 GB/s link) with `set_num_sms(24)`, for its normal
(high-throughput) kernels, not the LL path.

## Tradeoffs and pitfalls

- **License.** v1.2.1 is MIT except `csrc/kernels/ibgda_device.cuh` and `third-party/nvshmem.patch`, which fall under
  the non-permissive NVSHMEM SLA. `internode_ll.cu` itself is MIT but calls `nvshmemi_ibgda_*` and
  `nvshmemx_barrier_all_block`. The single-GPU counting mechanisms do not depend on NVSHMEM.
- **Nondeterministic order.** Token order within an expert's packed buffer is set by the atomicAdd race across source
  ranks; the GEMM must not depend on row order for determinism of anything but the combine.
- **zero_copy is incompatible with LogFMT** (assert at deep_ep.cpp:947).
- **Readiness is per peer rank, not per expert** in v1 combine; on a single GPU it reduces to one grid sync, which is
  what antgroup's `comp_signal` removes.
- **Moving target.** DeepEP main (V2) removed the LL kernels, packed receive and recv hook; it emits an
  expert-contiguous layout padded to `expert_alignment` for DeepGEMM's `MGroupedContiguousWithPsumLayout`. Pin
  v1.2.1 when reading these patterns.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepEP](<https://github.com/deepseek-ai/deepep>) — [Citation 1](<https://github.com/deepseek-ai/DeepEP>), [Citation 2](<https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md>)

## Related techniques

- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<../multi-gpu/ep-all-to-all-vs-allgather.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<../multi-gpu/flag-in-data-small-allreduce-ll-lamport.md>)
- [GEMM epilogue stores straight into peer or all-reduce buffers](<../multi-gpu/gemm-epilogue-writes-into-peer-comm-buffers.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<../multi-gpu/symmetric-memory-epoch-flag-barriers.md>)
- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<../multi-gpu/dp-attention-ep-moe-allgather-alltoall.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<./moe-expert-output-transport-on-copy-engines.md>)
- [Green-context SM partition for MoE token dispatch](<../multi-gpu/green-context-dispatch-partition.md>)
- [Pad-aware MoE reduce under expert parallelism](<./pad-aware-moe-reduce-under-ep.md>)
- [TMA bulk-reduce top-k combine](<./bulk-reduce-topk-combine.md>)

<!-- END GENERATED REFERENCES -->
