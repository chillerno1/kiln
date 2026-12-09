---
id: dp-attention-ep-moe-allgather-alltoall
name: Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all
  per layer)
category: multi-gpu
secondary_categories:
  - moe
  - prefill-batching
summary: Each GPU owns its sessions' KV cache and runs their attention and dense layers, while the
  experts are spread over all GPUs; per layer one all-gather sends every token's hidden state
  (packed with its expert picks and weights) to every GPU and one all-to-all returns the partial
  sums to each token's home GPU, so there are no tensor-parallel collectives in attention.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - DGX-1 hybrid cube-mesh NVLink2
hardware_features:
  - NVLink2 peer memory (UVA)
  - custom in-kernel-flag collectives (vx_allgather, vx_alltoall)
  - one CUDA graph per step
model_features:
  - MQA with a single 512-dim KV head (KV cannot be split by heads usefully)
  - MoE 384 routed experts top-6 + shared expert
  - 40 layers
  - hidden 5120
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - dgx1-hybrid-cube-topology-collectives
  - expert-tensor-parallelism
  - head-parallel-attention-mode
  - equalize-verify-tokens-across-dp-gpus
  - ep-all-to-all-vs-allgather
  - moe-expert-split-across-gpus
  - prefill-helper-experts-p2p
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "volta bench, 8x V100, one token per session per step: 64 sessions 41.7 ms/step 1,536 tok/s;
      128 sessions 69 ms 1,850 tok/s; 256 sessions 105 ms 2,440 tok/s; 512 sessions 167 ms 3,070
      tok/s"
  - project: volta
    status: superseded
    date: 2026-10-21
    result: Replaced by pure DP attention after measurement; never benchmarked as a full engine
  - project: volta
    status: planned
    date: 2026-10-21
    result: Unmeasured; became moot once every expert was split 8 ways (every GPU needs every token)
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: "Never ran; priced to lose at every load: DP attention flags only -10% to -35% at 1/4 users
      and -10% to -25% at 16/32; best hybrid layout about +1% geomean; queued flags-dp (round-robin
      routing) predicted to fail the TTFT rule at every load"
lineage:
  origin: DeepSeek's DeepInfer decode layout (attention data-parallel, MoE expert-parallel, often
    called wide EP); volta's DESIGN calls its phase-1 layout 'DeepInfer's decode layout'. The NVLink
    collectives and the 8-way expert split are volta's own.
  credit:
    - DeepSeek (DeepInfer)
    - project contributors (Volta Main session)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
---

## What it does

volta serves DeepSeek-V4.1-Flash to hundreds of concurrent sessions on one 8x V100 DGX-1. The experts (about 220 GB
in volta's packed formats) must be spread over all 8 GPUs, but attention KV is per session and the model's attention
is MQA with a single 512-dim KV head, so splitting attention by heads across GPUs gains little and would copy KV
traffic. The layout that fits: each GPU owns a set of sessions and runs their attention, router, shared expert and
dense layers locally (data parallel); the routed experts span all GPUs. Per layer, one all-gather sends every token's
hidden state to every GPU, each GPU applies its share of the experts, and one all-to-all sends the partial sums back to
each token's home GPU.

## How it works

- **Session placement.** Every request takes a session slot on the least loaded GPU, and its KV lives there.
- **Dense half.** Phase 1 replicated the dense weights on every GPU (about 8 GB at Q8, later 4-bit with an FP16 scale
  per 16 weights). Every GPU reads the whole dense half each step (about 9 ms at Q8); that is the price of having no
  tensor-parallel collectives.
- **Expert split.** Phase 1 put 1/8 of the whole experts on each GPU. The GPU that drew the most active experts in a
  layer then set the pace and the others waited about 180 us per layer at the exchange. The final engine splits every
  routed expert 8 ways (`VOLTA_EXPERT_TP`): each GPU holds 1/8 of every expert's intermediate dimension (gate/up rows
  and down columns) and 1/8 of the shared expert, so every GPU does the same work.
- **Exchange packing.** `vpack_xf` packs each token's row as x + expert picks + routing weights, so one all-gather
  carries everything a GPU needs to run its expert slices. Partial outputs return as fp16.
- **Collectives.** Both are volta's own NVLink kernels with in-kernel flags (`vx_allgather`, `vx_alltoall`), routed
  in two stages over the hybrid cube to avoid PCIe (see [dgx1-hybrid-cube-topology-collectives](<./dgx1-hybrid-cube-topology-collectives.md>)). About 20-30 us each
  initially, 13-17 us after tuning.
- **One CUDA graph per step**, keyed by tokens per GPU and a context bucket; routing lists are built on the device
  (count, scan, fill).

## Why it fits the hardware and the model

DP attention avoids TP collectives in the attention half entirely and keeps each session's KV on one GPU, which suits
a single-KV-head MQA model and a session-heavy workload. Spreading experts across all 8 GPUs gives each GPU 1/8 of
the expert bytes to read per step, which is what makes decode fast on V100's HBM2. The cost moves to two collectives
per layer whose size grows with the total token count (about 2.6 MB per layer at 256 tokens), which is why custom
low-latency collectives were needed.

The original DESIGN proposed 4 groups of TP2 attention (one per double-link NVLink pair, halving attention weights per
card and copying KV only twice) with EP8 MoE and a reduce-scatter. Measurements changed it to pure DP: replicating the
dense half fit in memory, and DP removed all attention-side collectives.

## Results

volta bench on one 8x V100-SXM2-32GB, real text, one token per session per step:

| Sessions | Step | Total throughput |
|---|---|---|
| 64 | 41.7 ms | 1,536 tok/s |
| 128 | 69 ms | 1,850 tok/s |
| 256 | 105 ms | 2,440 tok/s |
| 512 | 167 ms | 3,070 tok/s |

With the DSpark draft (`volta spec --adaptive`, greedy, 64 sessions): 28.4 tok/s per session on code and 18.2 on
prose. Collectives took 2.2 ms of a 58.7 ms 64-session step at the time they were measured.

The planned "two easy cuts" for the all-gather (send each token only to the GPUs holding its experts, about 4.4 of 8 on
average; send int8 activations with a per-token scale) were never built: once every expert was split 8 ways, every
GPU needs every token, and the first cut no longer applies.

**Where it does not fit (Muse serving, Nov 12-14).** The Muse serving team priced the same layout on Muse Spark Open
(8x H200, SGLang v0.5.23) and rejected it without a run. Dev C's model: SGLang's DP attention gives each GPU its own
scheduler, KV pool and prefix cache with full attention weights, sends requests round-robin with no routing that
follows the conversation (a replay of the stock request order made later turns land on a rank without the
conversation, raising prefill tokens x7.8 at 1 user and x6.1-12 at 4-32 users), and divides the 16K prefill chunk by
8; only the attention-output all-reduce is replaced (by an all-gather into the shared expert batch), while the
expert-output reduce stays. Dev B's structural review found no layout that beats TP8 attention with EP8 experts at
any load: about 26.5 GB of dense non-expert weights per GPU means DP2 / DP4 / DP8 add about 3.3 / 10 / 23 GB per GPU
of weights that decode must stream, the KV pool shrinks, and Muse has no DeepEP path for its W4A16 expert kernels.
The reasons DeepSeek-style deployments use DP attention do not hold: their MLA has a single latent KV head, so TP must
replicate the KV cache, and thousands of tokens per rank make an all-reduce expensive; Muse has 16 KV heads that
shard cleanly over 8 ranks, and decode runs at most 256 rows, where the all-reduce costs about 10-16 us per layer.
The volta case above fits for the first reason: a single 512-dim KV head.

## Tradeoffs and pitfalls

- Every step waits for the slowest GPU, because the expert exchange spans all 8. One session prefilling 64 tokens
  (about a 94 ms step) slows every decoding session. In a mixed test (3 decoding, 1 prefilling about 8K tokens),
  `--chunk` 16 / 32 / 64 gave prefill 280 / 383 / 476 tok/s while the decoders got 63 / 60 / 47 tok/s. Keep prefill
  chunks small or balance tokens across GPUs.
- Whole-expert placement creates load imbalance per layer (about 180 us of waiting); splitting experts by the
  intermediate dimension fixes it at the cost of smaller GEMMs per GPU.
- Replicated dense weights cost memory on every GPU and a full dense read per GPU per step.
- Token-targeted exchange only pays when experts are whole; decide the expert split before optimizing the exchange.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/deepinfer>) — [Citation 1](<https://github.com/deepseek-ai/DeepInfer>), [Citation 2](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)

## Related techniques

- [Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)](<./dgx1-hybrid-cube-topology-collectives.md>)
- [Expert tensor parallelism instead of expert parallelism](<./expert-tensor-parallelism.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [Equalize and round verify-token counts across data-parallel GPUs](<./equalize-verify-tokens-across-dp-gpus.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)

<!-- END GENERATED REFERENCES -->
