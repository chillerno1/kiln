---
id: rejected-drafter-alternatives-survey
name: "Layer-skip self-speculation, Medusa/Hydra, lookahead and REST (survey: not recommended)"
category: speculative
secondary_categories:
  - methodology
  - linear-attention-ssm
summary: "Literature verdict from pocket-engine's 2026-10-13 speculative-decoding survey for hybrid
  Gated-DeltaNet Qwen models at batch 1-64: layer-skip self-drafting, Medusa/Hydra heads, lookahead
  decoding, REST and draft adapters on the target do not pay against chain verification of MTP or
  lookup drafts, and trees should be flattened into chains because GDN state snapshots cannot be
  shared across branches."
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
hardware_features: []
model_features:
  - hybrid Gated DeltaNet + attention layers (recurrent state per verify row)
  - native MTP head
  - tied large-vocab lm_head on small models
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: other
related:
  - native-mtp-chained-self-speculation
  - prompt-lookup-ngram-drafting
  - token-tree-verification
  - replay-ssm-verify-rollback
  - snapshot-recurrent-state-rollback
  - cross-request-suffix-decoding
  - mtp-head-finetuning-and-adapter-alignment
  - dflash-block-diffusion-drafter
projects:
  - project: pocket-engine
    status: rejected
    date: 2026-10-13
    result: literature-based rejection, no local measurement; layer-skip linear-only drafting acceptance
      0.038 at k=2 on Qwen3.5-0.8B vs MTP head acceptance 0.8-0.9
lineage:
  origin: "pocket-engine's own survey (project contributors, 2026-10-13), drawing on: Component-aware
    self-speculative decoding in hybrid LMs (arXiv 2605.01106), TreeWY (2608.20961), SpecLA
    (2607.16673), Lookahead decoding (2402.02057), REST (2311.08252), plus EAGLE, Medusa/Hydra,
    LayerSkip and SGLang's n-gram design as cited in the survey."
  credit:
    - project contributors (pocket-engine sessions)
    - authors of arXiv 2605.01106, 2608.20961, 2607.16673, 2402.02057, 2311.08252
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2311.08252
    - https://arxiv.org/abs/2401.10774
    - https://arxiv.org/abs/2402.02057
    - https://arxiv.org/abs/2402.05109
    - https://arxiv.org/abs/2404.16710
    - https://arxiv.org/abs/2605.01106
    - https://arxiv.org/abs/2607.12422
    - https://arxiv.org/abs/2607.16673
    - https://arxiv.org/abs/2608.20961
    - https://arxiv.org/abs/2610.13778
    - https://github.com/brntech/vllm-uno
    - https://github.com/sgl-project/sglang/issues/2772
---

## What it does

This entry records which speculative-decoding families were judged not worth building for pocket-engine's targets
(Qwen3.5 0.8B-9B and Qwen3.8-27B, hybrid Gated DeltaNet models served at batch 1-64), and why, so a new engine does
not re-run the same search. The survey was literature-based; none of these was implemented or measured locally. The
families it kept were native MTP (see [native-mtp-chained-self-speculation](<./native-mtp-chained-self-speculation.md>)), prompt lookup
([prompt-lookup-ngram-drafting](<./prompt-lookup-ngram-drafting.md>)), a cross-request suffix cache ([cross-request-suffix-decoding](<./cross-request-suffix-decoding.md>)), adapter-aligned MTP and
a load-aware per-step draft budget.

## How it works

The verdicts and the evidence behind each:

| family | verdict | reason |
|---|---|---|
| Layer-skip self-speculation | no | On Qwen3.5-0.8B, drafting with only the linear-attention layers gave acceptance 0.038 at k=2; uniform layer skipping ~0.46 (arXiv [2605.01106](<https://arxiv.org/abs/2605.01106>)), far below the MTP head's 0.8-0.9. LayerSkip needs special training, and skipped GDN layers complicate the recurrent state. |
| Medusa / Hydra heads | no | Superseded by EAGLE-style and MTP heads; need per-target training; depend on tree verification. |
| Lookahead decoding | no | Spends extra FLOPs every step (arXiv [2402.02057](<https://arxiv.org/abs/2402.02057>)), the slack that batching removes; SGLang chose a trie n-gram drafter instead. |
| REST | no | A static retrieval datastore; a runtime suffix tree over the server's own outputs covers the same need with no curation (arXiv [2311.08252](<https://arxiv.org/abs/2311.08252>)). |
| PEFT-BD-style draft adapters on the target | no | Negative result on Qwen3-0.6B; a related "Uno" result was a single-project claim. |
| Tree verification | stay chain | See below. |

**Tree vs chain.** Trees win at batch 1 when compute is idle (EAGLE-2 dynamic trees; SpecLA +13% on GDN; DDTree on
DFlash), and lose value as batch grows: SGLang defaults to chain (topk=1) for most models, and its overlap scheduler
v2 supports only topk=1. On Gated DeltaNet, every tree node needs its own recurrent-state snapshot, and snapshots
cannot be shared across branches (TreeWY, arXiv [2608.20961](<https://arxiv.org/abs/2608.20961>)). Doing trees properly needs TreeWY- or SpecLA-style
kernels (arXiv [2607.16673](<https://arxiv.org/abs/2607.16673>)), and TreeWY itself reported no throughput win from tree width yet. The rule adopted: for
suffix-tree and multi-candidate drafters, pick the best path into a chain, as vLLM's suffix integration does.

## Why it fits the hardware and the model

The verdicts depend on two properties. First, the Qwen checkpoints already include an MTP head with 0.8-0.9 accept
rate, which sets a high bar for any self-drafting method. Second, hybrid GDN layers carry recurrent state per verify
row, which makes extra verify rows (trees, lookahead's parallel branches) more expensive than on pure-attention
models, since each row needs rollback state (see [replay-ssm-verify-rollback](<../linear-attention-ssm/replay-ssm-verify-rollback.md>), [snapshot-recurrent-state-rollback](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)).
At batch 16-64 on H100/B200 the step is no longer purely weight-bound, so methods that spend extra compute per step
lose their free slack. On a model without an MTP head, or a pure-attention model at batch 1, some of these verdicts
(trees especially) could flip.

## Results

No local measurement. Later work partly tested the tree verdict in a different regime: Muse serving on 8x H200
verified a 16-node DFlash2 tree (see [token-tree-verification](<./token-tree-verification.md>)) on the Muse Spark MoE target with spare compute at 1-4
users, which is the batch-1, idle-compute case where the survey itself says trees win.

## Tradeoffs and pitfalls

- A literature verdict is only as good as the setting the papers measured; recheck when the target lacks an MTP
  head, is not hybrid, or runs at batch 1 with idle compute.
- Do not judge a drafter by acceptance alone: layer-skip's 0.46 acceptance with uniform skipping would still cost a
  large fraction of a full forward per draft.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [REST: Retrieval-Based Speculative Decoding](<https://arxiv.org/abs/2311.08252>)
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](<https://arxiv.org/abs/2401.10774>)
- [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](<https://arxiv.org/abs/2402.02057>)
- [Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding](<https://arxiv.org/abs/2402.05109>)
- [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](<https://arxiv.org/abs/2404.16710>)
- [Component-Aware Self-Speculative Decoding in Hybrid Language Models](<https://arxiv.org/abs/2605.01106>)
- [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](<https://arxiv.org/abs/2607.12422>)
- [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](<https://arxiv.org/abs/2607.16673>)
- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](<https://arxiv.org/abs/2608.20961>)
- [ReplaySSM: Cache SSM Inputs, Not State](<https://arxiv.org/abs/2610.13778>)
- [brntech/vllm-uno](<https://github.com/brntech/vllm-uno>)
- [\[willing to PR\] Add Lookahead speculative decoding](<https://github.com/sgl-project/sglang/issues/2772>)

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [SuffixDecoding: cross-request suffix tree of prior outputs](<./cross-request-suffix-decoding.md>)
- [Fine-tuning or LoRA-aligning the MTP draft head](<./mtp-head-finetuning-and-adapter-alignment.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)

<!-- END GENERATED REFERENCES -->
