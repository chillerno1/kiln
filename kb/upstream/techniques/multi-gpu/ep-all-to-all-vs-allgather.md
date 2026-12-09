---
id: ep-all-to-all-vs-allgather
name: All-to-all dispatch/combine vs all-gather + reduce-scatter for EP
category: multi-gpu
secondary_categories:
  - moe
summary: For expert parallelism inside one node, all-to-all token dispatch and combine moves about
  0.66x the bytes of all-gather plus reduce-scatter at top-8 over 8 ranks, but the Muse serving team
  rejected it because no intranode BF16 all-to-all backend was SM-free, current DeepEP needed a
  newer NCCL than the judge image, and no SGLang all-to-all backend ran its W4A16/Marlin experts.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
  - H800 and H100 (published DeepEP numbers)
hardware_features:
  - NVLink peer stores
  - copy engines (zero-SM NCCL CE collectives)
  - SM-driven all-to-all kernels (DeepEP)
model_features:
  - MoE top-8 of 256 routed experts
  - expert parallelism with one expert group per rank
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - dp-attention-ep-moe-allgather-alltoall
  - head-parallel-attention-mode
  - nvls-multimem-collectives
  - lossless-activation-compression-for-collectives
  - moe-expert-output-transport-on-copy-engines
  - green-context-dispatch-partition
  - expert-tensor-parallelism
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "Not built: about 0.66x the MoE bytes in theory (uniform routing), but every intranode BF16
      all-to-all needed SMs (DeepEP 24 SMs) or padded to equal splits (NCCL CE AlltoAll), and no
      SGLang a2a backend ran W4A16/Marlin experts"
lineage:
  origin: All-to-all expert dispatch/combine is the standard EP pattern from GShard-era MoE systems;
    the numbers and backend facts here came from DeepEP (deepseek-ai) v1.2.1 and V2.5 READMEs,
    Microsoft Azure HPC's DeepEP blog, FEPLB (arXiv 2604.19654) and the SGLang v0.5.23 source. The
    bytes comparison against our all-gather + reduce-scatter is the Muse serving team's own.
  credit:
    - DeepSeek (DeepEP)
    - Microsoft Azure HPC
    - FEPLB authors
    - SGLang contributors
    - Muse serving research teammate
  confidence: high
  source_urls:
    - https://arxiv.org/html/2604.19654
    - https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md
    - https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/achieving-optimal-performance-for-deepseek-expert-parallelism-deepep-on-azure/4414699
---

## What it does

With expert parallelism (EP) each rank holds a subset of the routed experts. There are two ways to get tokens to
their experts and the results back:

- **All-gather + reduce-scatter.** Every rank gathers every token's expert input, runs its local experts on the rows
  routed to it, and a reduce-scatter sums the partial outputs back to the token's owner. Each token row travels to
  all 7 peers whether or not they own one of its experts.
- **All-to-all dispatch + combine.** Each token row is sent only to the ranks that own at least one of its experts,
  and the combine sends each expert result back to the owner.

The Muse serving stack on 8x H200 used the first. This entry records the analysis of switching to the second, and why
it was not built.

## How it works

The bytes argument: with top-8 routing over 8 ranks and uniform load, the number of distinct ranks a token touches is
8 x (1 - (7/8)^8), about 5.25, of which about 4.6 are remote. All-gather sends the row to 7 remote ranks, so dispatch
plus combine moves about 4.6/7, roughly 0.66x the bytes of all-gather plus reduce-scatter. Routing skew toward hot
ranks reduces the saving, because hot ranks receive more rows than average.

What a working intranode all-to-all would need, and what existed in November 2026:

| Option | What it does | Why it did not fit |
|---|---|---|
| DeepEP V1 | SM-driven dispatch/combine; H800 153 GB/s dispatch (FP8) and 158 GB/s combine (BF16) with `set_num_sms(24)` | Uses 24 SMs that the expert GEMM would lose |
| DeepEP V2.5 | README: "EP dispatch and combine require GPU SMs"; only its bucket all-gather runs on copy engines (`num_sms=0`) | Needs NCCL 2.32.3; the judge image had 2.30.7 |
| NCCL CE AlltoAll | Zero-SM copy-engine all-to-all | Equal-size splits only, so every pair pads to the worst-case token count |
| FEPLB (arXiv [2604.19654](<https://arxiv.org/abs/2604.19654>)) | Moves tokens on copy engines | For load balancing only |
| SGLang v0.5.23 `--moe-a2a-backend` | none, deepep, mooncake, nixl, mori, ascend_fuseep, flashinfer, megamoe, deepep_v2, pplx, ascend_tp, flashinfer_megamoe | Marlin pairs only with the standard dispatcher (`@register_fused_func("none", "marlin")`); pplx needs the deep_gemm runner, attention DP >= 2 and 128 tokens per rank; megamoe needs block-FP8 experts; humming (weight-only) is the only weight-only runner with DeepEP permute hooks; mori is AMD, mooncake and nixl are network backends |

Azure's DeepEP blog reports BF16 dispatch 196.89 GB/s and combine 200.22 GB/s on H100 in a multi-node run; the
teammate found no clean H200 intranode number.

## Why it fits the hardware and the model

The saving comes from top-k being smaller than the rank count in effect: a token with 8 experts across 8 ranks
still misses about a third of the ranks. On a fully connected NVSwitch node every byte saved is link time saved, but
the Muse stack already moved its all-gather on copy engines, which costs zero SMs. Swapping that for an SM-driven
all-to-all turns free bytes into SM work that competes with the W4A16 expert GEMMs. All-to-all pays more when the
link is slower relative to compute, when experts are FP8/FP4 (so DeepEP and megamoe backends apply), or when ranks
exceed top-k by more.

## Results

Not built, so no measurements of our own. The numbers above are published ones (DeepEP README, Azure blog) and the
bytes ratio is analytic.

## Tradeoffs and pitfalls

- An all-to-all that needs SMs is not free even when it moves fewer bytes: price the SMs taken from the GEMMs that
  overlap it.
- Equal-split all-to-all (NCCL CE) pads to the busiest pair, which erases the bytes saving under skewed routing.
- Check the NCCL version in the deployment image before planning on a backend; DeepEP V2.5's NCCL 2.32.3
  requirement ruled it out by itself.
- Check that the expert kernel you run (here W4A16/Marlin) is wired to the backend's permute/unpermute hooks;
  in SGLang v0.5.23 none of the a2a backends were.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FEPLB: Exploiting Copy Engines for Nearly Free MoE Load Balancing in Distributed Training](<https://arxiv.org/html/2604.19654>)
- [deepseek-ai/DeepEP](<https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md>)
- [Achieving Optimal Performance for DeepSeek Expert Parallelism (DeepEP) on Azure | Microsoft Community Hub](<https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/achieving-optimal-performance-for-deepseek-expert-parallelism-deepep-on-azure/4414699>)

## Related techniques

- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<./dp-attention-ep-moe-allgather-alltoall.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Lossless BF16 activation compression for NVLink collectives (rejected)](<./lossless-activation-compression-for-collectives.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [Green-context SM partition for MoE token dispatch](<./green-context-dispatch-partition.md>)
- [Expert tensor parallelism instead of expert parallelism](<./expert-tensor-parallelism.md>)

<!-- END GENERATED REFERENCES -->
