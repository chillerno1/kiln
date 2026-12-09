---
id: comm-compute-overlap-prior-art
name: "Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed,
  FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA"
category: multi-gpu
secondary_categories:
  - methodology
  - prefill-batching
summary: A source-level survey of published schemes for hiding tensor-parallel collectives behind
  compute (SM partitions, comm CTAs, copy-engine all-gather with tile flags, two-batch overlap,
  multimem fused all-reduce, zero-CTA NCCL), screened against an 8x H200 MoE prefill; the main
  finding is that SM interference eats most of the hidden time on Hopper unless communication stays
  off the SMs.
hardware:
  - 8x H200 SXM (sm_90a) NVSwitch
  - 8x H800 / H100 (published numbers)
  - MI355X (published numbers)
  - A100 (NanoFlow paper)
hardware_features:
  - CUDA green contexts / cublasSetSmCountTarget
  - copy engines
  - NVSwitch multicast (NVLS / multimem)
  - TMA
  - CUStreamWriteValue flags
  - NCCL symmetric windows
model_features:
  - TP8 attention with sequence-parallel prefill
  - MoE with all-gather/reduce-scatter expert collectives
  - persistent expert kernel that needs all 132 CTAs resident
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - two-stream-prefill-microbatch-overlap
  - green-context-dispatch-partition
  - copy-engine-allgather-overlapped-with-shard-gemm
  - fused-matmul-reduce-scatter
  - allgather-weight-shards-instead-of-reduce-scatter
  - nvls-multimem-collectives
  - fused-allreduce-residual-rmsnorm
  - moe-expert-output-transport-on-copy-engines
  - gemm-epilogue-writes-into-peer-comm-buffers
  - early-allgather-on-comm-stream
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-17
    result: No external scheme adopted as-is; planning range set to hiding 25-60% of the ~106 ms exposed
      communication per 16K prefill chunk (25-65 ms), not 100%
lineage:
  origin: "Survey of external work by the Muse serving research agents (read-only source and paper
    reads, no runs). Each scheme belongs to its authors: NanoFlow (efeslab), FLUX and Comet
    (ByteDance), Triton-distributed / TileLink, FlashOverlap (infinigence), MegaScale-Infer
    (ByteDance), SGLang TBO/SBO, vLLM DBO, TokenWeave (Microsoft), mKernel (uccl-project), NCCL 2.28
    copy-engine collectives (NVIDIA)."
  credit:
    - efeslab (NanoFlow)
    - ByteDance (FLUX, Comet, MegaScale-Infer)
    - Triton-distributed / TileLink authors
    - infinigence (FlashOverlap)
    - uccl-project (mKernel)
    - "SGLang team (TBO, SBO, PR #29362 by AMD)"
    - "vLLM team (DBO, PR #63483, #44677)"
    - Microsoft (TokenWeave)
    - NVIDIA (NCCL, Transformer Engine)
    - LMSYS (large-scale EP blog)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.06858
    - https://arxiv.org/abs/2408.12757
    - https://arxiv.org/abs/2503.20313
    - https://arxiv.org/abs/2504.02263
    - https://arxiv.org/abs/2505.11329
    - https://arxiv.org/abs/2605.21603
    - https://arxiv.org/abs/2609.13585
    - https://arxiv.org/html/2502.19811
    - https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/
    - https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html
    - https://github.com/bytedance/flux
    - https://github.com/efeslab/Nanoflow
    - https://github.com/infinigence/FlashOverlap
    - https://github.com/microsoft/tokenweave
    - https://github.com/sgl-project/sglang/pull/29362
    - https://github.com/uccl-project/mKernel
    - https://github.com/vllm-project/vllm/pull/44677
    - https://github.com/vllm-project/vllm/pull/63483
    - https://lmsys.org/blog/2025-05-05-large-scale-ep/
---

## What it does

This page records what is published about hiding tensor-parallel collectives (all-gather, reduce-scatter,
all-reduce) behind compute, what each system actually does at the kernel level, what it measured and on which
hardware, and why each did or did not fit the Muse Spark serving stack. The target was a 16K-token first-turn prefill
chunk on 8x H200: about 503 ms per GPU, of which about 106 ms was exposed communication and about 16 ms idle. It is a
methodology entry: the value is the screening, so a new engine does not re-read the same ten papers.

## How it works: the schemes

| Scheme | Mechanism | Published result (conditions) |
|---|---|---|
| NanoFlow (efeslab, arXiv [2408.12757](<https://arxiv.org/abs/2408.12757>)) | Nano-batches (minimum 128 rows); GEMM, attention/GEMV and network ops run concurrently; ILP picks thread-block counts (GEMV/network kernels get 8-128 CTAs); rewrite uses `cublasSetSmCountTarget` and FlashInfer green contexts, all-reduces get 8-40 SMs, plain NCCL | 8x A100, Llama-2-70B: 1.91x over TensorRT-LLM 0.8; overlapping network kernels alone only 1.07x; 20% of resources gives network kernels 50% of full speed |
| Comet (ByteDance, arXiv [2502.19811](<https://arxiv.org/abs/2502.19811>)) | Tokens sorted by source rank (local first), GEMM waits on a per-source-rank flag; 28 comm CTAs (32 for FP8) sum top-k in FP32; optimal 18-26 of 132 blocks for comm at TP8 | hides 86.5% of MoE comm at EP8, M=16384, 8x H800 |
| FLUX (ByteDance, arXiv [2406.06858](<https://arxiv.org/abs/2406.06858>)) | All-gather by `cudaMemcpyAsync` on a high-priority stream with `CUStreamWriteValue` flags, GEMM tile scheduler spins on flags starting with the local shard; reduce-scatter by spare producer warps pulling peer tiles with TMA | hides 37-93% (72% average) for m = 1024-8192 on 8x H800; negative at m = 64; prefill 1.66x over vLLM/Megatron, no decode gain |
| Triton-distributed / TileLink (arXiv [2503.20313](<https://arxiv.org/abs/2503.20313>)) | Copy-engine all-gather with signals; `moe_reduce_rs` with NUM_COMM_SM=32, GEMM on 100 SMs | 1.51x / 1.31x over vLLM on 8x H800 |
| FlashOverlap (infinigence) | GEMM epilogue counter gates NCCL per wave group | sm80/86/89 only |
| MegaScale-Infer (ByteDance, arXiv [2504.02263](<https://arxiv.org/abs/2504.02263>)) | Attention/expert disaggregation across nodes with micro-batch ping-pong | n/a for one node |
| SGLang TBO / SBO | One CPU thread interleaves two micro-batch generators at `YieldOperation`s; DeepGEMM capped at total SMs minus DeepEP SMs; SBO gives the combine 3 SMs on Hopper; only TP-collective path is DSV4 non-EP DP TP-MoE (PR [#29362](<https://github.com/sgl-project/sglang/pull/29362>)) | MI355X DSV4-Pro TP8/DP8: +8.5% throughput; LMSYS H100 EP32 prefill +27-35% |
| vLLM DBO | Two CPU ubatch threads ping-pong; comm on its own stream; pure-TP all-reduce overlap merged in PR [#63483](<https://github.com/vllm-project/vllm/pull/63483>) with one PyNcclCommunicator per microbatch, split steps eager | MI355X TP4 16K TTFT 468 -> 304 ms; 4x H200 Qwen3-32B (PR [#44677](<https://github.com/vllm-project/vllm/pull/44677>)): prefill +5.0-8.1% but compute kernel time 838 -> 987 ms and NCCL AR time 248 -> 541 ms, net about 25% of exposed AR recovered |
| TokenWeave (Microsoft, arXiv [2505.11329](<https://arxiv.org/abs/2505.11329>)) | Splits a batch into two token halves; one half computes while the other's fused AllReduce+residual+RMSNorm via multimem runs on 2-8 SMs | 8x H100: prefill latency up to 1.28x vs vLLM 0.8.5 |
| PyTorch async-TP / TE userbuffers | Remote shards fetched by `copy_` (copy engine) and consumed by per-shard matmuls; TE AG+GEMM `ring_exchange` with `use_ce=True`, GEMM+RS with a 16-SM margin | TorchTitan 8x H100: up to 29% faster forward (Llama3-8B) |
| mKernel (uccl-project, arXiv [2609.13585](<https://arxiv.org/abs/2609.13585>)) | NVSwitch multicast all-gather, TMA atomic-add reduce-scatter (H200) | unverified precision |
| NCCL 2.28+ zero-CTA collectives | Copy-engine collectives on symmetric `ncclCommWindowRegister` VMM buffers with `NCCL_CTA_POLICY_ZERO`, driver >= 12.5; AllGather / AlltoAll / Gather / Scatter only | no zero-SM ReduceScatter; Blackwell AllGather about 780 vs 620 GB/s |

## Why it fits the hardware and the model

The survey's conclusion for Hopper: SM interference is the main tax. SM-based NCCL running beside GEMMs slows both
(the vLLM H200 accounting: compute +18%, NCCL kernels 2.2x longer, net about 25% recovered). The schemes with good
numbers keep communication off the SMs: copy engines (TE all-gather, PyTorch async-TP, FLUX all-gather), multimem with
2-8 SMs (TokenWeave), or a small fixed SM margin. Any scheme that carves out 18-32 SMs for comm (Comet,
Triton-distributed, NanoFlow) costs roughly what it hides on a prefill that is already compute-bound.

Muse-specific constraint: its persistent MoE kernel (`moe_wgs`) needs all 132 CTAs resident. Two of them side by side,
or one beside the other micro-batch's peer-spinning collectives, can each stay partly resident and wait forever. That
caused the mb2 hang.

## Results

Why each was rejected for the Muse 8x H200 prefill:

- Comet and Triton-distributed: an 18-32 SM carve-out roughly equals what it hides.
- NanoFlow: same carve-out cost, no copy-engine path.
- FlashOverlap: no Hopper support, hardcodes FP16 for NCCL.
- FLUX fused reduce-scatter: BF16 `red.add` atomics are nondeterministic and need spare producer warps.
- MegaScale-Infer: splits attention and experts across nodes.
- mKernel: TMA atomic adds at unstated precision, and the multicast all-gather does not reduce per-GPU ingress bytes.
- `NCCL_LAUNCH_ORDER_IMPLICIT`: a safety setting, not a speedup.
- SGLang TBO: its only TP-collective path requires DP attention, which Muse does not run; no dense or Muse strategy exists.
- Internal history: mb2 (two micro-batches per SP chunk, Dev D) hung at 32 users on the persistent expert kernel and
  was shelved on Nov 14; a repaired version raised 16/32-user wall 5.50% / 4.34% at 137.47 GB peak and was killed.
  Two requests' chunks on two streams (Dev B) was killed for deadlock risk against the same kernel.

What the team did adopt came from the same principle (keep comm off SMs, or move fewer bytes): copy-engine per-shard
all-gather + GEMM, weight all-gather instead of reduce-scatter, and the read-once all-reduce.

## Tradeoffs and pitfalls

- Plan for 25-60% of exposed communication hidden on Hopper (25-65 ms of the 106 ms per chunk), not 100%.
- Use a separate communicator per micro-batch (as vLLM [#63483](<https://github.com/vllm-project/vllm/pull/63483>) and mb2 did), and give each signal pad its own
  allocation (torch issues #192581 and #188005).
- No TP-overlap implementation found keeps prefill split steps inside CUDA graphs on Hopper; vLLM and SGLang run them
  eagerly.
- `record_stream` caused reserved-memory fragmentation and OOM in SGLang's DSV4 path; it uses persistent events plus a
  Python reference instead.
- Never co-schedule two persistent kernels that each need the whole GPU resident.
- Not verified: any Hopper measurement of vLLM [#63483](<https://github.com/vllm-project/vllm/pull/63483>) or SGLang's DSV4 non-EP TBO, TE userbuffers' hidden fraction in
  inference, TileLink's per-operator Hopper numbers, NanoFlow on H100.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](<https://arxiv.org/abs/2406.06858>)
- [NanoFlow: Towards Optimal Large Language Model Serving Throughput](<https://arxiv.org/abs/2408.12757>)
- [TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives](<https://arxiv.org/abs/2503.20313>)
- [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](<https://arxiv.org/abs/2504.02263>)
- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](<https://arxiv.org/abs/2505.11329>)
- [DynaFlow: Transparent and Flexible Intra-Device Parallelism via Programmable Operator Scheduling](<https://arxiv.org/abs/2605.21603>)
- [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](<https://arxiv.org/abs/2609.13585>)
- [Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts](<https://arxiv.org/html/2502.19811>)
- [Fusing Communication and Compute with New Device API and Copy Engine Collectives in NVIDIA NCCL 2.28 | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/>)
- [User Buffer Registration — NCCL 2.32.3 documentation](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html>)
- [bytedance/flux](<https://github.com/bytedance/flux>)
- [efeslab/Nanoflow](<https://github.com/efeslab/Nanoflow>)
- [infinigence/FlashOverlap](<https://github.com/infinigence/FlashOverlap>)
- [microsoft/tokenweave](<https://github.com/microsoft/tokenweave>)
- [\[AMD \]Feat/dsv4 ep tbo prefill](<https://github.com/sgl-project/sglang/pull/29362>)
- [uccl-project/mKernel](<https://github.com/uccl-project/mKernel>)
- [\[Core\] DBO ++: Overlap TP all-reduce with compute](<https://github.com/vllm-project/vllm/pull/44677>)
- [\[Core\]\[DBO\] Dual batch overlap under pure tensor parallelism (split PR of M3.1)](<https://github.com/vllm-project/vllm/pull/63483>)
- [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](<https://lmsys.org/blog/2025-05-05-large-scale-ep/>)

## Related techniques

- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)
- [Green-context SM partition for MoE token dispatch](<./green-context-dispatch-partition.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<./allgather-weight-shards-instead-of-reduce-scatter.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [GEMM epilogue stores straight into peer or all-reduce buffers](<./gemm-epilogue-writes-into-peer-comm-buffers.md>)
- [Early expert-input all-gather on a side communication stream](<./early-allgather-on-comm-stream.md>)

<!-- END GENERATED REFERENCES -->
