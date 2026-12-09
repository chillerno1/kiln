---
id: copy-engine-allgather-overlapped-with-shard-gemm
name: Copy-engine all-gather overlapped with per-shard GEMMs
category: multi-gpu
secondary_categories:
  - launch-fusion
  - gemm-gemv
summary: Instead of an NCCL all-gather followed by one GEMM, move each peer's row shard with
  copy-engine peer copies into a symmetric workspace, signal each shard with a flag, and run the
  GEMM on each shard as it lands, so the gather uses no SMs and hides behind the matmul; on Hopper
  one copy-engine write to an NVLS multicast address overlaps far better than serial peer pulls.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch
  - 4x H200 (microbench)
  - 8x H100 (published PyTorch numbers)
hardware_features:
  - copy engines (DMA) peer copies over NVLink
  - cuStreamWaitValue32 / wait-value flags
  - torch symmetric memory
  - NVLS multicast
  - cudaMemcpyBatchAsync
  - CUDA graphs
model_features:
  - TP8 attention with sequence-parallel prefill rows
  - qkv projection whose input is all-gathered
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - comm-compute-overlap-prior-art
  - sequence-parallel-layernorm-rs-ag
  - fused-matmul-reduce-scatter
  - allgather-weight-shards-instead-of-reduce-scatter
  - nvls-multimem-collectives
  - vmm-symmetric-memory-not-legacy-ipc
  - moe-expert-output-transport-on-copy-engines
  - cuda-graph-lifetime-safety-rules
  - graph-replay-safe-flags-and-dependency-counters
  - early-allgather-on-comm-stream
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "4x H200 per rank at 16K tokens: NCCL all-gather + GEMM 1.102 ms -> per-shard path 0.738 ms
      (torch fused 0.742), bit-equal; 8x H200 serving +4.0% at both 16 and 32 users over stack-next"
  - project: muse-serving
    status: rejected
    date: unknown
    result: Gained 2 us; existing copies already ran near 354 GB/s; killed
  - project: muse-serving
    status: planned
    date: unknown
    result: "Motivated by our pull-based CE all-gather dropping from 319 to 147 GB/s under concurrent
      GEMMs; PyTorch PR #185359 reports about 11x lower exposed all-gather time with CE multicast"
lineage:
  origin: "PyTorch symmetric-memory fused all-gather-matmul (async-TP) and SGLang's
    _all_gather_matmul_cublas helper, which ships Blackwell-gated; the Muse team (Dev D) relaxed the
    gate for Hopper. The CE-multicast refinement is from PyTorch symmetric memory
    (_low_contention_all_gather_ce_multicast, PRs #185359, #182850, #192530); bandwidth baselines
    from NCCL's ce_model.cc, HazyResearch ParallelKittens and gpu004/napkin-math-gpu; push-style CE
    copies from Transformer Engine userbuffers."
  credit:
    - PyTorch symmetric memory authors
    - SGLang (sp_collective_gemm)
    - NVIDIA (NCCL, Transformer Engine, DWDP)
    - HazyResearch (ParallelKittens)
    - gpu004 (napkin-math-gpu)
    - Dev D (Muse serving)
  confidence: high
  source_urls:
    - https://arxiv.org/html/2406.06858
    - https://arxiv.org/pdf/2504.19442
    - https://arxiv.org/pdf/2604.01621
    - https://github.com/NVIDIA/nccl/blob/master/src/tuning/ce_model.cc
    - https://github.com/gpu004/napkin-math-gpu
    - https://github.com/pytorch/pytorch/pull/182850
    - https://github.com/pytorch/pytorch/pull/185359
    - https://github.com/pytorch/pytorch/pull/192530
    - https://hazyresearch.stanford.edu/static/posts/2025-11-17-pk/ParallelKittens.pdf
---

## What it does

Under sequence-parallel prefill each rank holds T/8 rows of the attention input, but the TP qkv GEMM needs all T rows.
The stock path runs an NCCL all-gather (268 MB per layer at 16K tokens), waits, then runs one GEMM. NCCL runs on SMs
and the GEMM cannot start until the gather ends, so the gather is fully exposed.

The overlapped version splits the work by source shard. Copy engines (the GPU's DMA units, which use no SMs) pull each
peer's shard into a symmetric workspace and set a flag per shard. The main stream waits on each flag and runs a GEMM
on that shard's rows as soon as it arrives, starting with the local shard. By the time the last shard lands, most of
the GEMM work is done.

## How it works

On Muse, Dev D used SGLang's own `_all_gather_matmul_cublas` (`sp_collective_gemm`), which was gated to Blackwell, and
relaxed its entry check for Hopper:

1. A copy stream issues `cudaMemcpyPeer`-style copies of each peer's shard into a symmetric workspace (torch symmetric
   memory) and writes a wait-value flag per shard after each copy.
2. The main stream waits on each shard's flag (`cuStreamWaitValue32`-style) and runs one cuBLAS GEMM per shard into
   the matching output rows.
3. Only qkv uses it. Passes below the helper's 2,048-row bound and the reduce-scatter side keep the group
   collectives.

The copy-stream flag pipeline survives CUDA-graph capture: 5 of 5 replays on fresh inputs were correct for wait-value
flags and for events (an earlier failure was a test bug, the main stream bound at module level). The output is
bit-equal to NCCL + GEMM, because each output row is produced by the same GEMM math; only the order of shard arrival
changes.

### The Hopper refinement: push to a multicast address

The research that followed found why pulls degrade. A source copy engine serializes concurrent pulls (NVIDIA's DWDP
notes slice round-robin), and our pull-based CE all-gather fell from 319 to 147 GB/s when GEMMs ran beside it. Public
data says a single copy-engine write to an NVLS multicast address, signalled per shard, overlaps much better:

- PyTorch symmetric memory's `_low_contention_all_gather_ce_multicast` issues one `memcpy_to_multicast_`. PR [#185359](<https://github.com/pytorch/pytorch/pull/185359>) (8x
  H100, 16 MiB, overlapped with an 8192^3 matmul) reports exposed all-gather throughput of 289.7 GB/s for CE pulls vs
  3,322.9 GB/s for CE multicast, about 11x less exposed time.
- PR [#182850](<https://github.com/pytorch/pytorch/pull/182850>): under matmul, NCCL exposed 0.420 ms, CE multicast 0.070 ms, a multimem kernel 0.337 ms.
- Transformer Engine userbuffers push with `cudaMemcpyAsync` to the peer plus a 1-thread flag kernel, and need
  `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- NCCL 2.28 copy-engine collectives need symmetric windows and `NCCL_CTA_POLICY=ZERO`; NCCL 2.30.7 has a zero-SM
  AllGather using `cudaMemcpyBatchAsync` with `cudaMemcpyFlagPreferOverlapWithCompute` and 8 MiB chunks.
- On GB200 (PR [#192530](<https://github.com/pytorch/pytorch/pull/192530>)), a natively created multicast handle schedules as a local D2D copy on the HtoD/DtoH engines,
  while an imported handle takes the peer path.

## Why it fits the hardware and the model

Hopper has several copy engines per GPU that sit idle during compute, and NVLink copy-engine bandwidth is close to
the SM-copy rate: H100 CE peer copy about 368-395 GB/s (napkin-math-gpu; ParallelKittens Table 1 at 1 GB: CE 368.82,
TMA 350.01, register 342.68 GB/s). NCCL's `ce_model.cc` uses CE_NVLINK_BW 392 GB/s for sm_90 and 779 for sm_100, with a
latency floor of 17.5 us + 1.957 us per rank outside graphs and 9.98 + 6.16 us per rank inside a graph. That floor is
why the helper is bounded to 2,048+ rows: copy engines need large transfers (ParallelKittens: at least 256 MB for
above 80% efficiency), and decode-sized gathers stay on SM-based custom collectives.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| qkv side microbench | 4x H200, per rank, 16K tokens | NCCL all-gather + GEMM 1.102 ms; per-shard path 0.738 ms; torch fused op 0.742 ms; bit-equal |
| o side (not changed) | same | GEMM + NCCL reduce-scatter 1.071 ms; torch fused 0.783 ms but not bit-equal (rank terms summed in another order) |
| Prediction | 8x H200 | about 0.6 ms per layer, 37 ms per 16K chunk, about +2% geomean |
| Serving pair | 8x H200, stack-next vs stack-next + agmm | +4.0% at both 16 and 32 users; kept |
| Memory | TP8 | peak 130.57 vs 130.48 GB; an unexplained 1.7 GB per-GPU increase seen on TP4 (20.8 vs 19.1 GB) did not appear at TP8 |
| Second qkv copy stream | 8x H200 | 2 us gain, copies already near 354 GB/s; killed |
| TP4 functional run | tiny Muse model, graphs on | logprob difference vs base within the rig's run-to-run noise (median 0.0015 vs own 0.003 at concurrency 1) |

## Tradeoffs and pitfalls

- Never reallocate a captured buffer. A captured SP collective-GEMM workspace that grows on an oversized eager pass
  frees the old buffer; the next graph replay reads freed memory and the crash surfaces later in FA3 (Muse LESSONS
  87). A fix that kept old workspaces alive passed 126K graph-replay prompts but was held outside the submission
  because the affected graph size was unused.
- Copies issued from different streams cannot overlap on the same copy engine (PyTorch comment), so extra copy streams
  add nothing; Muse's second copy stream confirmed it (2 us).
- `cudaMemcpyBatchAsync` is not graph-capturable before CUDA 13.5, and stream priority is not documented to affect
  copy engines.
- Pull-based CE all-gathers degrade badly under concurrent GEMMs (319 -> 147 GB/s measured); prefer push or one
  multicast write.
- The workspace was expected at about 0.3 GB at TP8 (32 MiB storage, 256 MiB gathered copy); the 1.7 GB jump on TP4
  was never explained (allocator granularity of symmetric allocations or the copy stream's cuBLAS workspace are the
  suspects). Check memory per variant against the cap.
- Only the all-gather side was overlapped. The reduce-scatter side's fused version was faster but not bit-equal.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](<https://arxiv.org/html/2406.06858>)
- [Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems with the Triton Compiler](<https://arxiv.org/pdf/2504.19442>)
- [DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72](<https://arxiv.org/pdf/2604.01621>)
- [NVIDIA/nccl](<https://github.com/NVIDIA/nccl/blob/master/src/tuning/ce_model.cc>)
- [gpu004/napkin-math-gpu](<https://github.com/gpu004/napkin-math-gpu>)
- [\[inductor\]\[symm_mem\] Add low-contention allgather variants](<https://github.com/pytorch/pytorch/pull/182850>)
- [Add CE multicast low-contention all-gather](<https://github.com/pytorch/pytorch/pull/185359>)
- [\[symm_mem\] Self-import the multicast handle on rank 0](<https://github.com/pytorch/pytorch/pull/192530>)
- [ParallelKittens: Systematic and Practical Simplification of Multi-GPU AI Kernels](<https://hazyresearch.stanford.edu/static/posts/2025-11-17-pk/ParallelKittens.pdf>)

## Related techniques

- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<./allgather-weight-shards-instead-of-reduce-scatter.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory](<./vmm-symmetric-memory-not-legacy-ipc.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)
- [Early expert-input all-gather on a side communication stream](<./early-allgather-on-comm-stream.md>)

<!-- END GENERATED REFERENCES -->
