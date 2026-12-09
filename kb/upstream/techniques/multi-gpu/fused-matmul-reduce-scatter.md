---
id: fused-matmul-reduce-scatter
name: Fused matmul + reduce-scatter for the output projection (torch symm_mem)
category: multi-gpu
secondary_categories:
  - launch-fusion
  - gemm-gemv
  - prefill-batching
summary: In sequence-parallel prefill, run o_proj through
  torch.ops.symm_mem.fused_matmul_reduce_scatter above 4,096 padded rows so each partial GEMM chunk
  is pushed to its peer while the next chunk computes; it saved 0.29 ms per 16K layer on H200, but
  the reduce-scatter stayed NVLink-volume bound (235 MB per layer at ~356 GB/s outlasts the GEMM)
  and was later superseded by gathering the weights instead.
hardware:
  - 8x H200 SXM (sm_90a) NVLink 4 / NVSwitch
  - H200:4 Modal test rig
hardware_features:
  - PyTorch symmetric memory (symm_mem) workspaces
  - NVLink P2P push
  - copy engines
  - CUDA graph replay
model_features:
  - sequence-parallel prefill with a per-rank TP8 o_proj shard of 8192 x 1024
  - hidden 8192
  - 62 layers
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: other
related:
  - allgather-weight-shards-instead-of-reduce-scatter
  - symmetric-memory-epoch-flag-barriers
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - gemm-epilogue-writes-into-peer-comm-buffers
  - comm-compute-overlap-prior-art
  - vmm-symmetric-memory-not-legacy-ipc
  - nvls-multimem-collectives
projects:
  - project: muse-serving
    status: superseded
    date: 2026-11-13
    result: "Per call, H200:4 graph replay, x[T,1024] by o_proj[8192,1024]: T=16384 1.054 -> 0.764 ms,
      8192 0.547 -> 0.418, 4096 0.289 -> 0.237, 2048 equal, 1024 loses 0.04 ms; 0.29 ms per 16K
      layer (~18 ms per 16K chunk over 62 layers); kept in next2 (official 2.527x, not isolated);
      later superseded on large passes by the weight all-gather (AF)"
lineage:
  origin: PyTorch distributed's symmetric memory op fused_matmul_reduce_scatter (torch.ops.symm_mem);
    the threshold, graph integration and pricing are the Muse serving team's (Dev B, item O).
  credit:
    - PyTorch distributed (symm_mem) authors
    - Muse serving Dev B
  confidence: high
  source_urls:
    - https://github.com/pytorch/pytorch/issues/188005
    - https://github.com/pytorch/pytorch/issues/192581
    - https://github.com/pytorch/pytorch/issues/196082
    - https://github.com/pytorch/pytorch/issues/201307
    - https://github.com/pytorch/pytorch/pull/185359
---

## What it does

In tensor-parallel attention with sequence-parallel (SP) prefill, each rank computes the output projection o_proj
on its slice of heads, producing a full-width partial for every row. A reduce-scatter then sums the partials and
leaves each rank with its own row block. Run as two steps (F.linear, then NCCL reduce-scatter), the transfer only
starts once the whole GEMM has finished. PyTorch's `torch.ops.symm_mem.fused_matmul_reduce_scatter` splits the GEMM
into chunks by destination rank and pushes each finished chunk into the peer's symmetric-memory workspace while the
next chunk computes, so most of the transfer hides under the GEMM.

## How it works

Dev B's item O (branch `devb-ors`, Nov 13):

- On non-Blackwell GPUs, o_proj in SP prefill takes the fused op when the padded pass has at least 4,096 rows
  (`_sp_torch_fused_rs_min_rows`, set in the Muse SP setup next to Dev D's qkv flag). Smaller passes keep F.linear +
  NCCL reduce-scatter. Every rank sees the same pass size, so all ranks take the same path.
- The op replays from the breakable prefill CUDA graphs. Graph replay equals the eager result and repeats
  bit-exactly. It is not bit-equal to NCCL's reduce-scatter, because torch sums the rank partials in one reduction
  kernel (one rounding) where NCCL's ring adds in another order.
- Torch keeps one symmetric workspace per group, 2 x (rows / ranks) x 8192 x 2 B: 134 MB at TP4, 67 MB at TP8 for a
  16K pass. The 16,384-row bucket is warmed and captured first so the largest workspace is allocated before capture.

## Why it fits the hardware and the model

The fused op helps only when there is GEMM time to hide the transfer under, so it is a large-pass optimization: at
1,024 rows the op's overhead makes it 0.04 ms slower than NCCL, and it breaks even at 2,048. Above that, the gain grows
with rows. But the ceiling is the link. Muse's later prefill profile (PREFILL-NOTES.md, 16K first-turn chunk on 8x
H200) found that the o_proj reduce-scatter moves 235 MB per layer at ~356 GB/s, about 660 us, while the 8 o_proj GEMM
chunks take about 510 us. Even with perfect overlap the copies outlast the GEMM, leaving 34.8 ms exposed per chunk. A
reduce-scatter that is volume bound cannot be fixed by better overlap; only fewer bytes (the weight all-gather, AF)
removes it.

## Results

Microbench `bench/ors_bench.py` on Modal H200:4, torch 2.14.1, NCCL 2.30.7, x [T, 1024] by o_proj [8192, 1024] (the
per-rank TP8 shapes), per call, replayed from a CUDA graph:

| rows T | NCCL ms | fused ms | saved ms |
|---|---|---|---|
| 16384 | 1.054 | 0.764 | 0.29 |
| 12288 | 0.790 | 0.588 | 0.20 |
| 8192 | 0.547 | 0.418 | 0.13 |
| 6144 | 0.413 | 0.323 | 0.09 |
| 4096 | 0.289 | 0.237 | 0.05 |
| 3072 | 0.221 | 0.199 | 0.02 |
| 2048 | 0.155 | 0.156 | 0.00 |
| 1024 | 0.090 | 0.125 | -0.04 |

Numerics against the exact FP64 sum of the four BF16 partials, relative L2: NCCL 0.00268, fused 0.00169, stock's
all-reduce path 0.00268. Fused vs NCCL 0.00297, below stock's own spread between its reduce-scatter and all-reduce
paths (0.00311).

End to end (dflash_e2e, tiny Muse TP4/EP4, `--enable-layernorm-sp`, `--long-context 20000`): both arms served all
requests; top-1 logprob differences at concurrency 1 median 0.013, p90 0.038 against each server's own 0.011 / 0.030.
Memory: prefill capture 9.45 vs 9.29 GB per GPU, about +0.1 GB expected at TP8.

Price: 0.29 ms per layer x 62 layers is about 18 ms per 16K chunk. With prefill's share of wall time at 1 / 4 / 16 /
32 users (20 / 37 / 55 / 57%) that predicted +0.6 / +1.1 / +1.7 / +1.8%, geomean +1.3%: 2.356 -> about 2.39. It shipped
in the next2 stack (official 2.527x), where the full comparison did not isolate it. Dev B noted that item B hides the
same time, so item O was B's fallback, not an addition.

## Tradeoffs and pitfalls

- Eager timings lose up to 4,096 rows to the op's Python and stream setup; the threshold assumes graph replay.
- Torch's op runs 16 symmetric-memory barriers per call at TP8. The team later replaced these with per-peer staging
  slots and epoch flags ([symmetric-memory-epoch-flag-barriers](<./symmetric-memory-epoch-flag-barriers.md>)).
- Workspace growth during capture raises (it does not hang), but a later eager pass larger than 16,384 rows would
  grow the workspace and free the buffer the graphs point to; `--chunked-prefill-size 16384` rules that out.
- Rendezvous hang list (research/live/deep-collective-overlap-20261113.md): the workspace rendezvous is on the TP group
  only ([#196082](<https://github.com/pytorch/pytorch/issues/196082>)); keep it a separate allocation from SGLang's SP workspace and the custom all-reduce so no signal pad
  is shared across groups ([#192581](<https://github.com/pytorch/pytorch/issues/192581>)); channels 0 and 1 are used inside one op on that allocation only ([#188005](<https://github.com/pytorch/pytorch/issues/188005>)); a
  failed rendezvous stalls peers about 300 s ([#201307](<https://github.com/pytorch/pytorch/issues/201307>)), a startup risk.
- The same prefill profile found a related limit in the sharded qkv pipeline: at ~254 rows per rank in batched later
  passes, the 8-shard qkv GEMM re-reads its 37.7 MB weight 8 times per layer (9.2 ms vs a 4.8 ms floor, 18.7 GB per
  pass); one GEMM after the all-gather, or 2 shards, would recover 3-4 ms, and the qkv peer copies carry 512 rows when
  ~310 are needed (1.19 ms per pass). Shard pipelines that win at 2,048 rows per rank can lose at a few hundred.
  The same profile priced the later-pass NVFP4 expert kernel (`moe_wgs`) at 31.1 ms against a 12.6 ms HBM floor
  (18.5 ms gap), because it re-reads an expert's weights for every 64-token job.
- Superseded on large passes by gathering the o_proj weight shards instead of reduce-scattering activations
  ([allgather-weight-shards-instead-of-reduce-scatter](<./allgather-weight-shards-instead-of-reduce-scatter.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[RFC\] Protect SymmetricMemory signal pads against cross-stream races](<https://github.com/pytorch/pytorch/issues/188005>)
- [\[symm_mem\] Signal-pad slots collide across process groups where a signal sent in one group completes a wait in another](<https://github.com/pytorch/pytorch/issues/192581>)
- [\[symm_mem\]: rendezvous on a subgroup hangs a later rendezvous on a larger group](<https://github.com/pytorch/pytorch/issues/196082>)
- [CUDA SymmetricMemory: rank-local rendezvous failure leaves peer resources and stalls other ranks](<https://github.com/pytorch/pytorch/issues/201307>)
- [Add CE multicast low-contention all-gather](<https://github.com/pytorch/pytorch/pull/185359>)

## Related techniques

- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<./allgather-weight-shards-instead-of-reduce-scatter.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [GEMM epilogue stores straight into peer or all-reduce buffers](<./gemm-epilogue-writes-into-peer-comm-buffers.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory](<./vmm-symmetric-memory-not-legacy-ipc.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)

<!-- END GENERATED REFERENCES -->
