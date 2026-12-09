---
id: moe-expert-output-transport-on-copy-engines
name: MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining
category: moe
secondary_categories:
  - multi-gpu
  - prefill-batching
summary: Hide or shrink the MoE layer's activation collectives in sequence-parallel prefill by
  pushing expert partials to their owner ranks with copy-engine peer copies gated by
  stream-wait-value flags and summed in fixed-order FP32, or by splitting the expert call into
  halves and reduce-scattering half 1 while half 2 computes; every screen on 8xH200 failed its bar
  because NCCL already ran near the NVLink floor and the overlap found no idle link time.
hardware:
  - 8x H200 SXM (sm_90a)
  - NVSwitch / NVLink node
hardware_features:
  - copy engines (cudaMemcpyAsync / cudaMemcpyPeerAsync peer copies, 0 SMs)
  - cuStreamWaitValue32 gating
  - symmetric memory
model_features:
  - MoE with EP8 and sequence-parallel (SP) prefill
  - hidden 4096
  - per-layer all-gather of inputs and reduce-scatter of expert outputs
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: other
related:
  - comm-compute-overlap-prior-art
  - fused-matmul-reduce-scatter
  - copy-engine-allgather-overlapped-with-shard-gemm
  - allgather-weight-shards-instead-of-reduce-scatter
  - symmetric-memory-epoch-flag-barriers
  - gemm-epilogue-writes-into-peer-comm-buffers
  - sequence-parallel-layernorm-rs-ag
  - ep-all-to-all-vs-allgather
  - dp-attention-ep-moe-allgather-alltoall
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "Peer-copy RS of expert outputs (E): +0.072 ms/layer on the slowest rank vs a required
      -0.100; split halves: 0.322 ms/layer extra split cost vs 0.150 limit; sparse expert transport
      (AE): 5.46% best TP8 transport gain vs 17% bar; copy-engine AG/RS around serialized
      half-layers: +4.89 ms/layer and changed outputs; tile gating on copy-engine arrival: stopped
      on a publish assertion"
  - project: muse-serving
    status: rejected
    date: unknown
    result: CE two-half 13.64 vs 18.50 ms with 0.00 ms overlapped; in-GEMM 8-chunk 13.84 vs 16.27 ms
      (each chunk re-reads the 906 MB expert bank); tile/epilogue v3 13.656 vs 14.385 ms
  - project: muse-serving
    status: planned
    date: 2026-11-16
    result: Split-halves plan estimated at net ~12 ms per 16K-token chunk (2.4%), ~+1.5% geomean (range
      +0.8 to +2.0%), 70-140 MB symmetric memory; destination-rank-major upgrade ~10-15 KB of CUDA,
      estimate only; neither built as designed (the split-halves screen later failed, see above)
lineage:
  origin: "Prior art: ByteDance FLUX (fused GEMM + reduce-scatter) and Comet (MoE token sorting by
    destination rank, in bytedance/flux), and Triton-distributed / TileLink. The Muse serving team's
    own adaptations (copy-engine pushes gated by cuStreamWaitValue, FP32 fixed-order sum, two-half
    split above the grouped-kernel crossover) and all measurements are original."
  credit:
    - ByteDance (FLUX, Comet)
    - Triton-distributed / TileLink authors
    - Muse serving team (codex-b, codex-d, Dev B, Dev D)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.06858
    - https://arxiv.org/abs/2502.19811
    - https://arxiv.org/abs/2503.20313
    - https://github.com/bytedance/flux
---

## What it does

In the Muse Spark serving track (8xH200, TP8 attention with sequence-parallel prefill plus EP8 experts), each MoE
layer in prefill all-gathers the token activations to every expert rank and reduce-scatters the expert outputs back
to the token-owning ranks. Per 16,384-token prefill chunk (~510 ms) about 104 ms was exposed communication: 31 ms of
MoE reduce-scatter and 24 ms of all-gather among it. This family of techniques tries to take those collectives off the
critical path: by moving them to the copy engines (no SMs used), by starting them per block as soon as each block of
expert output is ready, or by pipelining two halves of the MoE.

## How it works

**Destination-rank-major push (designed, not built).** Order the down-projection work queue by destination rank,
the way Comet sorts tokens. As tiles finish, the expert kernel bumps a counter per destination row block. A copy
stream waits on each counter with `cuStreamWaitValue32` and `cudaMemcpyAsync`'s the [T/8, 4096] BF16 partial to the
destination rank's buffer. Each rank then sums the 8 received partials (8 x 16.8 MB) in FP32 in a fixed rank order
(~40 us), which is lossless relative to NCCL's BF16 ring and uses no SMs for transport. The all-gather side mirrors
it: chunk the pooler GEMM by rows, push chunks by copy engine with a flag, and start the expert work queue on
local-rank tokens, waiting per source rank (as FLUX and Comet do).

**MoE-boundary split halves.** Split the expert call into two halves and push the first half's partial over
symmetric memory with copy-engine peer copies while the second half computes. Split only when both halves stay above
the grouped kernel's 3,072-route crossover (`GROUPED_MIN_ROUTES`), since below it the grouped W4A16 kernel is not
used. The second expert call costs ~0.1 ms x 60 layers = 6 ms. Reduce in fixed order at >= NCCL BF16 ring precision.

**Other variants screened.** Sparse expert transport (AE): send only routed rows to owning ranks. Peer-copy
reduce-scatter (E) of expert outputs. Copy-engine AG/RS around serialized half-layers. Expert tiles gated on
copy-engine arrival flags. In-GEMM chunking (8 chunks). A tile/epilogue push (v3). Resident next-layer o_proj by peer
copy plus all-to-all plus full-K GEMM (AF).

## Why it fits the hardware and the model

Copy engines move data without occupying SMs, and on NVSwitch they reached ~354 GB/s at 16K x 4096 against NCCL
RS RING_LL's ~230 GB/s in one counter-measurement, so in principle they free both SMs and time. But the overlap only
pays if the link is idle while the other work runs. In SP prefill the MoE's own transfers and the neighbouring
collectives already keep NVLink busy: NCCL measured 390-417 GB/s for these collectives, ~117 MB per rank per layer
at ~290-300 GB/s is ~0.39 ms, and the bound on what hand-written collectives could save was ~0.3 ms per layer.

## Results

| variant | measured | bar | outcome |
|---|---|---|---|
| E: peer-copy reduce-scatter of expert outputs | +0.072 ms/layer on the slowest rank | -0.100 ms/layer | killed at transport |
| split halves (repaired fixture) | 0.322 ms/layer extra split cost | 0.150 ms/layer | killed before the TP8 overlap trial |
| AE: sparse expert transport | 5.46% best TP8 transport gain | 17% | killed before route-ready overhead |
| copy-engine AG/RS around serialized half-layers | +4.89 ms/layer, outputs changed (KV preserved) | - | killed; serialized half scheduling/restoration cost |
| expert tiles gated on copy-engine arrival | stopped on a publish assertion | - | inconclusive; reduce-scatter twin parked |
| CE two-half (owner-ordered routes) | 13.64 vs 18.50 ms; 0.00 ms of FA3/MoE actually overlapped | - | negative |
| in-GEMM 8-chunk | 13.84 vs 16.27 ms; 8 calls x 517 us, each re-reading the 906 MB expert bank | - | negative |
| tile/epilogue push v3 | 13.656 vs 14.385 ms; overlap 0.383 ms but fused producer +0.413 ms, seven FP32 add launches 0.226 ms vs NCCL RS 0.443 | - | negative |
| hand-written collectives (Dev D) | not built: NCCL 390-417 GB/s, bound 0.3 ms/layer | - | not built |
| AF: resident next-layer o_proj by peer copy + all-to-all | saved 16.75 ms isolated | - | held on TP4 quality failures |
| full DP attention | +31 GB per GPU | - | killed |

Before the screens, the split-halves plan was estimated at net ~12 ms per chunk (2.4%), ~+1.5% geomean (range +0.8
to +2.0%), using 70-140 MB of symmetric memory. Its upgrade path, the destination-rank-major push (~10-15 KB of
CUDA), had no number of its own; its open risk was the tail after the last destination block. Neither was built as
designed once the screens above came back negative.

## Tradeoffs and pitfalls

- **Lesson 112 (serving lineage):** a link-bound transfer cannot be hidden under compute that also uses the link;
  overlap wins need idle link time. Check link utilization before designing an overlap.
- Splitting the MoE re-reads weights: each extra expert call re-streams the expert bank (906 MB here), so chunking
  inside the GEMM costs more than it hides.
- Comet's comm-CTA carve-out costs ~20% of SMs for the whole expert kernel, which can exceed the time it hides.
- FLUX's fused reduce-scatter uses BF16 `red.add` (nondeterministic order) and Triton-distributed accumulates top-k in
  BF16; under a lossless rule the sum must be FP32 in a fixed order.
- Splits must keep both halves above the grouped kernel's route crossover or one half falls back to a slower path.
- Symmetric-memory buffers cost 70-140 MB per GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](<https://arxiv.org/abs/2406.06858>)
- [Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts](<https://arxiv.org/abs/2502.19811>)
- [TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives](<https://arxiv.org/abs/2503.20313>)
- [bytedance/flux](<https://github.com/bytedance/flux>)

## Related techniques

- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<../multi-gpu/comm-compute-overlap-prior-art.md>)
- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<../multi-gpu/fused-matmul-reduce-scatter.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<../multi-gpu/copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<../multi-gpu/allgather-weight-shards-instead-of-reduce-scatter.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<../multi-gpu/symmetric-memory-epoch-flag-barriers.md>)
- [GEMM epilogue stores straight into peer or all-reduce buffers](<../multi-gpu/gemm-epilogue-writes-into-peer-comm-buffers.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<../multi-gpu/sequence-parallel-layernorm-rs-ag.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<../multi-gpu/ep-all-to-all-vs-allgather.md>)
- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<../multi-gpu/dp-attention-ep-moe-allgather-alltoall.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)

<!-- END GENERATED REFERENCES -->
