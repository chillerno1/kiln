---
id: draft-model-compatibility-audit
name: Draft-model availability search and tokenizer compatibility audit
category: methodology
secondary_categories:
  - speculative
summary: Before building a speculative-decoding path, search the hub for an MTP head or a published
  drafter for the exact target, then audit any candidate draft model's tokenizer against the target
  field by field (vocab, added tokens, normalizer, pre-tokenizer, decoder), because a draft that
  tokenizes differently cannot share token ids with the verifier.
hardware:
  - RTX 5090 (sm_120)
hardware_features: []
model_features:
  - no MTP head in checkpoint
  - shared tokenizer family across model sizes
models:
  - Nanbeige4.3-33B (target)
  - Nanbeige4.2-3B (candidate draft)
  - Nanbeige4.2-3B-DSpark
bottleneck: other
related:
  - dflash-block-diffusion-drafter
  - dspark-builtin-block-draft-layers
  - prompt-lookup-ngram-drafting
  - quantized-draft-model
  - rejected-drafter-alternatives-survey
projects:
  - project: other:nanbeige
    status: planned
    date: 2026-10-25
    result: no MTP head and no Nanbeige4.3 DFlash draft found; Nanbeige4.2-3B tokenizer matched the
      target on all five fields (166,100 entries); draft path never integrated, so speed unmeasured
lineage:
  origin: The audit procedure is original to the Nanbeige runner session (Codex, 2026-10-25). The
    drafter families searched for are z-lab's DFlash and Nanbeige's own DSpark block drafter.
  credit:
    - z-lab (DFlash)
    - Nanbeige (DSpark drafter, Nanbeige4.2-3B)
    - Codex Nanbeige session
  confidence: high
  source_urls:
    - https://github.com/z-lab/dflash
    - https://huggingface.co/Nanbeige/Nanbeige4.2-3B-DSpark/raw/main/config.json
    - https://huggingface.co/Nanbeige/Nanbeige4.2-3B/raw/main/config.json
---

## What it does

A speculative path needs a drafter whose tokens the target can verify id for id. For a new model the first question
is whether one exists at all: an MTP head inside the checkpoint, a published DFlash or EAGLE-style drafter trained for
this target, or a small sibling model from the same family. This audit answers that before anyone writes draft code,
and then proves a sibling model's tokenizer is identical rather than assuming it from the model name.

## How it works

1. **Check the checkpoint for an MTP head.** Read the safetensors index for MTP / next-n layers. Nanbeige4.3-33B had
   none.
2. **Search the hub API for drafters.** The agent queried
   `https://huggingface.co/api/models<q>&limit=100&full=true` for "Nanbeige" and "Nanbeige DFlash", saved the
   raw JSON (`nanbeige-drafts.json`, `dflash-nanbeige.json`) and filtered ids for `4.3`, `dflash`, `draft`, `eagle`,
   `mtp`. The DFlash search returned an empty list. The only drafter found was Nanbeige4.2-3B-DSpark, a 5-layer
   `Qwen3DSparkModel` with `block_size` 7 built for Nanbeige4.2-3B, not for the 4.3-33B target.
3. **Pick the nearest same-family small model as a separate draft** (Nanbeige4.2-3B, the tested revision, 22 layers,
   hidden 3072) and diff its `tokenizer.json` against the target's, field by field. The result file records booleans
   for each field:

   ```json
   {"draft_model": "Nanbeige/Nanbeige4.2-3B", "draft_revision": "b82e54bd...",
    "model_vocab_equal": true, "added_tokens_equal": true, "normalizer_equal": true,
    "pre_tokenizer_equal": true, "decoder_equal": true,
    "draft_vocab_entries": 166100, "target_vocab_entries": 166100}
   ```
4. **Fetch the drafter configs** (`Nanbeige4.2-3B-config.json`, `Nanbeige4.2-3B-DSpark-config.json`) so the
   integration step knows layer counts, block size and hidden size.
5. **Fall back to model-free drafting** when no drafter fits. The agent planned dsx's prompt-lookup speculation as
   the fallback, since it reuses repeated text without a draft model. The same session then measured it at about
   46 tok/s without speculation, 49 tok/s on a coding sample (output differed) and 152 tok/s on a copy-heavy sample
   (output matched exactly) (rollout line 1193).

## Why it fits the hardware and the model

On a single RTX 5090 a 33B dense target leaves little VRAM for a second model, and the 256K-context target already
needed KV compression (a BF16 attention cache alone would take 52 GiB). A 3B draft is only worth loading if its
tokens are verifiable one for one, so the cheap CPU-side audit comes first.

## Results

The audit itself was the result: no MTP head, no DFlash draft for Nanbeige4.3, and one tokenizer-compatible sibling
(Nanbeige4.2-3B). The draft path was never integrated, so there is no acceptance or speed number.

## Tradeoffs and pitfalls

- `config.json` `vocab_size` (166,144 for both models) is the padded embedding size and differs from the tokenizer's
  166,100 entries. Compare tokenizer contents, not `vocab_size`.
- Equal vocab maps are not enough: added tokens, normalizer, pre-tokenizer and decoder each change how text splits,
  so the audit checks all five.
- A published block drafter (DSpark, DFlash) is trained against one target's hidden states. A sibling target's
  drafter does not transfer, even inside one family.
- Pin the draft revision (a SHA) in the result; a later re-upload can change the tokenizer.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [z-lab/dflash](<https://github.com/z-lab/dflash>)
- [Nanbeige/Nanbeige4.2-3B-DSpark](<https://huggingface.co/Nanbeige/Nanbeige4.2-3B-DSpark/raw/main/config.json>)
- [Nanbeige/Nanbeige4.2-3B](<https://huggingface.co/Nanbeige/Nanbeige4.2-3B/raw/main/config.json>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [Quantizing the draft model (INT8, INT4 and codebook drafters)](<../quant-weights/quantized-draft-model.md>)
- [Layer-skip self-speculation, Medusa/Hydra, lookahead and REST (survey: not recommended)](<../speculative/rejected-drafter-alternatives-survey.md>)

<!-- END GENERATED REFERENCES -->
