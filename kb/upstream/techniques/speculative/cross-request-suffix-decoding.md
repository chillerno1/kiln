---
id: cross-request-suffix-decoding
name: "SuffixDecoding: cross-request suffix tree of prior outputs"
category: speculative
secondary_categories:
  - serving-system
summary: Keep a global suffix tree over previous outputs (keyed by adapter or eval job) beside the
  per-request prompt index, scale the draft length with the match length, and pick the suffix draft
  only when its score beats the model drafter, for repetitive agent and extraction traffic.
hardware:
  - H100/H200/B200 (sm_90a/sm_100a), RTX 5090 (sm_120a) (pocket-engine targets)
  - 8x H200 SXM (Muse serving)
hardware_features:
  - CPU-side suffix tree
  - chain verify
model_features:
  - repeated output structure across requests (same system prompt, same JSON schema and keys)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - prompt-lookup-ngram-drafting
  - hybrid-lookup-plus-model-drafter
  - suffix-automaton-shadow-view-drafting
  - burst-edit-predicted-outputs
  - cost-model-per-step-draft-length
  - token-tree-verification
projects:
  - project: pocket-engine
    status: planned
    date: 2026-10-13
    result: unmeasured; ranked
  - project: muse-serving
    status: experimental
    date: 2026-10-23
    result: the related within-conversation lookup hybrid added only ~1% (a held-out tree replay gained
      1.13% acceptance on top of tree16); parked, out of the final union
lineage:
  origin: SuffixDecoding (Snowflake AI Research, arXiv 2411.04975, NeurIPS 2025), shipped in
    Snowflake's Arctic Inference vLLM plugin and vLLM's suffix proposer
  credit:
    - Snowflake AI Research (SuffixDecoding, Arctic Inference)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.04975
    - https://github.com/sgl-project/sglang/pull/37237
    - https://github.com/sgl-project/sglang/pull/45054
    - https://github.com/snowflakedb/ArcticInference
    - https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/suffix_decoding.py
    - https://proceedings.neurips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf
    - https://www.snowflake.com/en/blog/engineering/suffixdecoding-arctic-inference-vllm/
    - https://www.snowflake.com/en/engineering-blog/fast-speculative-decoding-vllm-arctic/
---

## What it does

Prompt lookup drafts from the current request's own context. Many serving workloads repeat across requests
instead: an eval job sends thousands of prompts with the same system prompt and expects outputs with the same JSON
keys in the same order; an agent emits the same tool-call scaffolding every turn. SuffixDecoding keeps a suffix
tree over previous outputs, shared across requests, so the drafter can propose the continuation that followed the
same suffix last time. Our projects have this as a plan (pocket-engine) and a literature lead (Muse serving); no
project has built it.

## How it works

From the SuffixDecoding paper and Snowflake's Arctic Inference integration, as summarized in the pocket-engine
survey:

- **Two trees.** A per-request tree over the prompt and the output so far (pocket-engine's existing 2-4-gram
  `--ngram` index plays this role), and a global tree over outputs of earlier requests. Pocket-engine's plan keys
  the global tree by adapter or eval job, so a LoRA's or job's repeated structure is learned automatically at
  runtime and does not leak into another adapter's drafts. The global tree needs an eviction policy.
- **Matching.** At each step, find the longest suffix of the recent tokens that appears in either tree and walk
  forward to get candidate continuations, with frequency counts at each node.
- **Adaptive length.** Draft up to `MAX_SPEC = alpha * match_len` tokens: a long match predicts a long copy. vLLM's
  default draft cap is 16-32 tokens, far longer than the 3-5 of an MTP head.
- **Tree or chain.** The paper also has a tree-verify variant; vLLM's integration takes the best path into a chain.
  The pocket-engine survey chose chain, because tree verify is hard on Gated DeltaNet models (the recurrent state
  would have to branch).
- **Combine with a model drafter.** Arctic's rule: use the suffix draft when its score beats the model drafter,
  else the model draft. The score comes from match length and node frequency.

## Why it fits the hardware and the model

It costs CPU time, not GPU time: vLLM measured about 10% CPU overhead at concurrency 64. The draft itself is free
on the GPU, so the only GPU cost is the verify rows. It wins on workloads with low output entropy across
requests (structured extraction, agent traces, SWE-bench style edits) and loses to model drafters on open-ended
text, so it must sit next to MTP or a block drafter, not replace it.

## Results

No in-project measurement of the cross-request tree. Literature numbers recorded in our sources:

| Source | Conditions | Result |
|---|---|---|
| SuffixDecoding paper | Llama-3.1-8B, batch 1, H100, AgenticSQL | 5.3x; 6.3 accepted tokens/step vs EAGLE-3 3.6 |
| SuffixDecoding paper | SWE-Bench | 2.5x; on OpenHands traces 7.82 tokens/step vs prompt lookup 3.17 (EAGLE failed beyond 8K tokens) |
| SuffixDecoding paper | Spec-Bench (open-ended) | loses to EAGLE; hybrid with EAGLE-3 2.5x vs 2.4x |
| vLLM integration | SpecBench, concurrency 1-64 | 1.11-1.17x over the best tuned n-gram, ~10% CPU at c=64 |
| Arctic hybrid | Llama-3.1-70B, 8x H100 | LSTM speculator + suffix 209 tok/s vs 154 / 155 alone |
| SGLang [#45054](<https://github.com/sgl-project/sglang/pull/45054>) (n-gram, related) | H100 | acceptance 1.35 -> 3.60, 160 -> 408 tok/s |
| SGLang [#37237](<https://github.com/sgl-project/sglang/pull/37237>) (hybrid n-gram + EAGLE3) | InstructCoder | lost 3-8% |

Muse serving's nearest attempt was within-conversation lookup combined with DFlash2. An earlier hybrid replay
estimated about 3% less 1-user decode time, but a later held-out tree replay gained only 1.13% acceptance on top of
the 16-node tree drafter, and the chain-fill path added nothing measurable where the tree ran. Lookup stayed out
of the final build.

The same Oct 23 Muse PLAN.md literature list that named SuffixDecoding also recorded an unrelated latency lead,
LMSYS's GB300 low-latency mode for DeepSeek-V4.1 (earlier PDL triggers, RoPE applied on query load, sends from the
GEMM epilogue, bitmap routing, skipping all-zero tiles: one layer 96.8 -> 68.4 us, +12-38% at concurrency 1-8). It
belongs to launch and kernel fusion, not to suffix drafting, and is noted here only because it shares the raw record.

## Tradeoffs and pitfalls

- Loses on open-ended text; needs a score-based switch to a model drafter.
- A global tree is shared state: it needs eviction and per-adapter keys, or one tenant's outputs become another's
  drafts (also a privacy concern on a multi-tenant server).
- Hybrid lookup on top of a strong block drafter can add almost nothing (Muse: 1.13% acceptance) or lose (SGLang
  [#37237](<https://github.com/sgl-project/sglang/pull/37237>): -3 to -8% on InstructCoder). Measure on the real workload before shipping.
- Tree verify is hard on linear-attention / GDN models; flatten to the best chain.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](<https://arxiv.org/abs/2411.04975>)
- [\[Feature\] Batch-level hybrid speculative decoding](<https://github.com/sgl-project/sglang/pull/37237>)
- [\[Feat\] ngram: let each request draft from its own prompt](<https://github.com/sgl-project/sglang/pull/45054>)
- [snowflakedb/ArcticInference](<https://github.com/snowflakedb/ArcticInference>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/suffix_decoding.py>)
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](<https://proceedings.neurips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf>)
- [SuffixDecoding at Production Scale with Arctic Inference and vLLM](<https://www.snowflake.com/en/blog/engineering/suffixdecoding-arctic-inference-vllm/>)
- [Fastest Speculative Decoding in vLLM with Arctic Inference and Arctic Training](<https://www.snowflake.com/en/engineering-blog/fast-speculative-decoding-vllm-arctic/>)

## Related techniques

- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)
- [BurstEdit: predicted-output burst drafting for edits](<./burst-edit-predicted-outputs.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)

<!-- END GENERATED REFERENCES -->
