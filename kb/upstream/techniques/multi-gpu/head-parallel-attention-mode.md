---
id: head-parallel-attention-mode
name: "Head-parallel mode: every GPU runs every session with a slice of attention heads"
category: multi-gpu
secondary_categories:
  - attention-kernels
  - moe
summary: For few concurrent sessions, shard attention by head across the 8 GPUs (each GPU owns one
  output group of 8 of the 64 heads and keeps its own copy of the session's single-head KV), sum the
  attention output by all-reduce and send MoE partials to every GPU, so a token's dense attention
  weights are read once across 8 GPUs instead of whole by one GPU while 7 wait; one-session decode
  went 17.8 -> 10.7 ms per step on 8x V100.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - DGX-1 hybrid cube-mesh NVLink2
hardware_features:
  - NVLink peer stores for small all-reduces (LL words)
  - cube all-gather with twin relay
model_features:
  - 64 query heads in 8 output groups (grouped low-rank o_a / o_b)
  - single shared KV head (MQA-like)
  - compressed KV
  - MoE with shared expert
  - Engram projection
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - flag-in-data-small-allreduce-ll-lamport
  - dgx1-hybrid-cube-topology-collectives
  - dp-attention-ep-moe-allgather-alltoall
  - expert-tensor-parallelism
  - deterministic-fixed-order-reductions
  - vocab-sharded-sampling-across-gpus
  - column-split-small-projections-across-tp-ranks
projects:
  - project: volta
    status: opt-in
    date: 2026-10-22
    result: "8x V100, one session: 20.9 -> 18.1 ms/step at introduction (47.5 -> 55 tok/s; 191 with
      drafts on code); final 10.7 ms (94 tok/s; 277 with draft on code) vs data-parallel 17.8 ms (56
      tok/s; 200); 4 sessions with draft 114 tok/s each; KL 0.1295 HP vs 0.1267 DP"
lineage:
  origin: "Prompted by Project Maya (mw00 / @PeasantSmith: DeepSeek-V4.1 on 3x V100 + DDR4 at 71.7
    tok/s), which made the single-session gap visible; Claude suggested 'a low-batch mode ... with
    fewer exchanges' and the project team answered 'Let's figure out the low batch thing.'
    DeepSeek's DeepInfer deployment Q&A, summarized by a research subagent on 2026-10-21, had
    recommended TP8 attention mapping the 8 output groups one per GPU with an all-reduce for MoE.
    The implementation is volta's."
  credit:
    - "@PeasantSmith / mw00 (Project Maya)"
    - DeepSeek (DeepInfer)
    - project contributors (Volta Main session)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://github.com/mw00/project-maya
    - https://x.com/PeasantSmith/status/2113394326126420270
---

## What it does

Volta's default layout is data-parallel attention: each GPU owns its sessions, runs their attention and dense layers
alone, and joins the other GPUs only in the MoE exchange. That is right for many sessions, but at one session one GPU
reads the whole dense attention weights for every token while the other 7 sit idle until the MoE exchange. The
single-session step is that one GPU's time plus fixed costs.

Head-parallel (HP) mode turns attention into tensor parallelism by head. Every GPU runs every session, each with 8 of
the 64 attention heads, so each GPU reads 1/8 of the attention weights. All GPUs end each layer with the same
residual stream, and the engine then behaves like one GPU holding `--slots` sessions in total.

## How it works

Per layer, with GPU `gi` (0..7):

1. **Attention slice.** GPU `gi` owns output group `gi`: its rows of `q_b` (the 8 heads' queries), its group of the
   grouped low-rank `o_a`, and its columns of `o_b`. The model has a single shared KV head, so each GPU keeps a full
   copy of each session's (compressed) KV cache and computes its 8 heads against it. The engine checks
   `n_heads % ngpu == 0` and `o_groups == ngpu` at load.
2. **Attention all-reduce.** Each GPU leaves its heads' share of the `o_b` output in its exchange block, and
   `hp_reduce` sums the 8 blocks so every GPU holds the same bits: for small steps (`t * dim * 4 <= LL_MAX`, 48 KB) an
   LL-word reduce (quad sums, mode 2, unless `VOLTA_LLQ=0`); otherwise the cube all-gather of the f32 blocks
   (`vx_allgather`) followed by a fixed-order sum (`vsum_parts_f`).
3. **MoE.** With activations already replicated, there is nothing to dispatch: every GPU runs its expert slices
   (expert TP) on all tokens and the MoE partials go to every GPU as fp16 pairs via the LL reduce (mode 1, rounded
   to bf16). Both per-layer exchanges become all-reduces instead of an all-gather plus an all-to-all, which on the
   DGX-1 cube avoids relays for far-quad pairs.
4. **Identical routing.** The router and Engram's projection add their chunk sums in a fixed order, so every GPU picks
   the same experts from the same bits.
5. **Shared expert.** With every GPU holding the same t <= 8 tokens, the shared expert's 1/8 slice runs straight
   from the fp16 exchange rows on the 1-token dense kernel `vmoe_b4_n1_r1` instead of the 32-row tile kernel over a
   source list (the tested revision).
6. **Sampling.** The output head is split by vocabulary; `VOLTA_HP_GPU_SAMPLE=1` collects the 8 vocabulary slices on
   GPU0 and uses the GPU sampler instead of CPU sampling.

## Why it fits the hardware and the model

Three model properties make this cheap. The single shared KV head means replicating KV 8x costs little memory (the
compressed cache is ~0.9 KB per token per session as FP4), where a model with many KV heads would split KV instead.
The 64 heads come in exactly 8 output groups, so the o_a / o_b low-rank output projection splits cleanly one group
per GPU. And a 1-session step is dominated by weight reads and fixed costs, not compute, so dividing the attention
weight read by 8 cuts the step directly. On the hardware side, small NVLink all-reduces had to be fast first: the
LL-word exchange (5.6 us at 10 KB in the lab) keeps two all-reduces per layer affordable where NCCL's 38-59 us floor
would not.

## Results

All on 8x V100-SXM2-32GB, DeepSeek-V4.1-Flash-1017:

| Measurement | Data-parallel | Head-parallel |
|---|---|---|
| one session at introduction ([revision omitted]) | 20.9 ms/step (47.5 tok/s) | 18.1 ms (55 tok/s; 191 with drafts on code); 4 sessions with drafts 89 tok/s each; KL 0.131 |
| one session, engine bench, final (README) | 17.8 ms (56 tok/s; 200 with draft on code) | 10.7 ms (94 tok/s; 277 with draft on code) |
| 4 sessions with draft on code (README) | | 114 tok/s each |
| quality (teacher KL top-256, 8 x 1,024 tokens; docs/benchmarks/2026-10-24-v100) | 0.1267 (top-1 84.32%) | 0.1295 (top-1 84.08%) |

Later HP-specific steps on the one-session path: LL-word exchanges 15.94 -> 14.95 ms; shared-expert slice on the
1-token kernel 14.32 -> 13.20 ms (75.8 tok/s; 233 with drafts on code). The README headline line quotes 76 tok/s for a
single HP session (~230 on code with the draft) while its table gives 94; they are from different stages and
benchmarks. In four-client 256K-capacity A/B/B/A tests, GPU sampling for HP gave 51.8-53.9% higher fixed-workload
throughput and 47.8-47.9% higher mixed prefill/decode throughput than CPU HP sampling.

## Tradeoffs and pitfalls

- HP holds `--slots` sessions in total instead of `--slots` per GPU, so its capacity is 1/8 of data-parallel's.
- For four short-task agents, the data-parallel 128K profile (165.2-169.3 aggregate whole-request tok/s for four cold
  4K-input / 1,024-output requests) remained the measured throughput choice; HP wins on per-session latency.
- KV is replicated 8x; fine for a single KV head, costly for models with many KV heads.
- Every cross-GPU sum must be fixed-order so all GPUs hold the same bits; otherwise routers can diverge and pick
  different experts on different GPUs.
- Small HP steps are dominated by exchange latency; HP only paid off fully once the LL-word all-reduce replaced the
  flag-and-fence exchange.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [Post by @PeasantSmith](<https://x.com/PeasantSmith/status/2113394326126420270>)

## Related techniques

- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<./flag-in-data-small-allreduce-ll-lamport.md>)
- [Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)](<./dgx1-hybrid-cube-topology-collectives.md>)
- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<./dp-attention-ep-moe-allgather-alltoall.md>)
- [Expert tensor parallelism instead of expert parallelism](<./expert-tensor-parallelism.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)
- [Column-split replicated small projections across TP ranks with an all-gather](<./column-split-small-projections-across-tp-ranks.md>)

<!-- END GENERATED REFERENCES -->
