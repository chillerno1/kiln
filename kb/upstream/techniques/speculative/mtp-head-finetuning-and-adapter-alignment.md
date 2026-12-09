---
id: mtp-head-finetuning-and-adapter-alignment
name: Fine-tuning or LoRA-aligning the MTP draft head
category: speculative
secondary_categories:
  - model-specific
summary: Retrain the checkpoint's MTP draft head, either by distilling the base model's own outputs
  into it or by training a LoRA slice of the MTP layer alongside each customer adapter, so draft
  acceptance tracks the served target; HyperQwen measured own-output distillation as no gain (KL
  halved, response-token top-1 unchanged at 0.685), and adapter alignment is planned in
  pocket-engine but unmeasured.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
hardware_features: []
model_features:
  - MTP head (one-layer next-n module)
  - LoRA adapters that shift hidden states
  - draft vocabulary subset
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-Twin-Turbo-709 (AWQ)
  - Qwen3.5 0.8B-9B
bottleneck: other
related:
  - native-mtp-chained-self-speculation
  - retrained-mtp-head-override
  - truncated-draft-vocabulary-head
  - batched-unmerged-multi-lora
  - drafter-only-changes-under-greedy-verify
  - speculation-on-off-governor
projects:
  - project: other:hyperqwen
    status: rejected
    date: unknown
    result: "Qwen3.8-27B on one RTX 3090: distilling the target into the MTP head (7M tokens, one epoch,
      unrolled depth-2) halved KL but response-token top-1 agreement stayed 0.685 -> 0.685 and vLLM
      acceptance moved within noise; going from 4 to 5 drafts lost (106 / 105 tok/s)"
  - project: pocket-engine
    status: planned
    date: 2026-10-13
    result: "unmeasured on our adapters; external evidence: a private Qwen3.5 fine-tune ran 0.58-0.65x
      with the base MTP head (position-2 acceptance 15%); FastMTP retuned a 9B head in ~443 s on 2x
      H200 (position-2 acceptance 0.476 -> 0.616)"
lineage:
  origin: "The own-output distillation attempt is HyperQwen's (syv-ai). The adapter-alignment proposal
    is pocket-engine's, motivated by vLLM RFC #44826 (Qwen3.5 LoRA losing MTP acceptance) and Red
    Hat's FastMTP heads; ms-swift and Megatron already train MTP for Qwen3.5."
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - Red Hat (FastMTP heads)
    - "vLLM contributors (RFC #44826)"
    - ms-swift (MTP training)
    - project contributors (pocket-engine survey)
  confidence: high
  source_urls:
    - https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/vllm-project/vllm/issues/44826
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

The MTP head that ships with a Qwen checkpoint was trained with the base model. Two situations suggest training it
further:

1. **The base model itself.** Distil the target's own output distribution into the MTP head, hoping to raise
   acceptance beyond Qwen's training. HyperQwen tried this on Qwen3.8-27B and it did not help.
2. **A fine-tuned target.** A LoRA adapter or full fine-tune shifts the hidden states the MTP head reads, and the
   base head's acceptance collapses. The proposal is to include the MTP layer in the adapter's LoRA target modules,
   train it with an MTP loss in the same job, and apply that adapter slice in the draft step.

Under greedy verification any change to the drafter moves speed only, never the target's output (see
[drafter-only-changes-under-greedy-verify](<../methodology/drafter-only-changes-under-greedy-verify.md>)), so this is a safe lever to try.

## How it works

**HyperQwen's own-output distillation** (`drafter/train_mtp.py`): collect the target's distribution over the draft
vocabulary on 7M tokens of self-generated data; train the MTP head with KL to that distribution over unrolled depth-2
chains (`--depths 2 --depth-weights 1,0.5`), one epoch. `train_mtp.py --eval-only --depths 4` prints a greedy chain
simulation that matches vLLM's measured tokens per step (2.5 simulated vs 2.6 measured for the original head), so
candidate heads can be scored offline.

**Adapter-aligned MTP** (pocket-engine plan):

- In the trainer, add the MTP layer's projections to the customer's LoRA target modules and add the MTP loss.
- In the engine, apply that adapter's MTP slice in the draft step, the same way the main-model slices are applied
  in the verify step (see [batched-unmerged-multi-lora](<../serving-system/batched-unmerged-multi-lora.md>)).
- Before building, measure acceptance per adapter from existing serving logs, since the size of the loss on our
  adapters was unknown.
- Build the draft vocabulary from served outputs, ideally per adapter, and fall back to the full vocabulary for the
  first draft position if coverage is poor (see [truncated-draft-vocabulary-head](<./truncated-draft-vocabulary-head.md>)).

## Why it fits the hardware and the model

The MTP head is one layer, so retuning it is cheap: FastMTP retuned a 9B model's head from 5k samples in about 443 s
on 2x H200. The model property that defeats own-output distillation is that Qwen's head is already at the ceiling a
single-layer chain drafter can reach for greedy top-1 on this data. The property that makes adapter alignment
promising is the opposite: a fine-tune moves the target away from what the head learned, so there is real lost
acceptance to recover.

## Results

| project | conditions | result |
|---|---|---|
| HyperQwen (rejected) | Qwen3.8-27B W4A16, one RTX 3090 250 W, distil target into MTP head | KL halved; response-token top-1 agreement 0.685 -> 0.685; vLLM acceptance within noise; no measurable gain |
| HyperQwen | same, draft depth | 4 drafts is the knee; 5 drafts lost (106 / 105 tok/s) |
| HyperQwen | vLLM 0.28.0 FlashInfer backend (needed for fp8 KV, 150k context) | 4 drafts crash with an illegal memory access when one request finishes while another is mid-generation, so `CTX=long` drafts 3 and gives up ~7%; `CTX=fast` (FlashAttention, bf16 KV, ~64k) keeps 4 |
| HyperQwen (rejected, same section) | Marlin tile retune for M <= 16 on sm_86 | 3-7% per GEMM in isolation, nothing measurable end to end; the remaining gap to peak bandwidth is the memory system's ramp on 16-92 MB reads, not the kernel |
| external report (survey [P2]) | private fine-tuned Qwen3.5 with base MTP head | 0.58-0.65x with MTP on, position-2 acceptance collapsed to 15% on repetitive output |
| FastMTP (Red Hat, survey [P3]) | 9B, 2x H200, 5k samples, ~443 s | position-2 acceptance 0.476 -> 0.616 |
| pocket-engine | planned | not built, unmeasured |

What did help in HyperQwen's drafter work was quantization care, not training: a calibrated int4 requant of lm_head halved
its KL to the BF16 head (0.0029, +0.6% perplexity, GSM8K 96.5% unchanged), and requantizing the MTP layer with GPTQ
using Hessians dumped by `train_mtp.py --dump-hessians` (`requant_mtp_gptq.py`) kept acceptance intact. Together
they gave -1.8 ms per decode step (108.6 -> 118.8 tok/s greedy).

## Tradeoffs and pitfalls

- **Measure on response tokens against the actual next token.** HyperQwen's KL gains were on prompt tokens and on
  positions whose true token is outside the draft vocabulary; the naive metric looked great while acceptance did not
  move. Score candidate heads with a greedy chain simulation over response tokens only.
- **Acceptance is position-weighted.** The visible failure of an unaligned head on a fine-tune is at position 2 and
  beyond, so report per-position acceptance, not only top-1.
- **Per-adapter state.** Adapter-aligned MTP means one extra LoRA slice per adapter and a draft step that knows
  which adapter a request uses; the draft vocabulary may also need to be per adapter.
- **The vLLM RFC had no numbers** and was closed as stale, so the size of the problem on our adapters must be
  measured before building.
- **Draft depth interacts with the attention backend.** HyperQwen's 4-draft setting crashed vLLM 0.28.0's
  FlashInfer path (club-3090 reported the same "n=4 eventually dies, n=3 stable" pattern), so the long-context
  profile runs 3 drafts.
- For loading a separately retrained head over an existing quantized checkpoint, see [retrained-mtp-head-override](<./retrained-mtp-head-override.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Optimize vLLM speculative decoding with FastMTP heads](<https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [\[RFC\]: MTP Routing for Qwen3.5 Series Multi-LoRA Deployments](<https://github.com/vllm-project/vllm/issues/44826>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Override the native MTP head with retrained multi-step-rollout weights](<./retrained-mtp-head-override.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<../serving-system/batched-unmerged-multi-lora.md>)
- [Drafter-only changes are lossless under greedy verification](<../methodology/drafter-only-changes-under-greedy-verify.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)

<!-- END GENERATED REFERENCES -->
