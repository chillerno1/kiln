---
id: adapter-overlay-reference-parity
name: Reference parity for LoRA adapters and runtime weight overlays
category: methodology
secondary_categories:
  - model-specific
  - quant-calibration
summary: Check runtime LoRA serving against the adapter applied unmerged in f32 (as PEFT and vLLM
  run it), not against a merged bf16 checkpoint, and check runtime weight overlays against the full
  merged fine-tuned checkpoint's logits and behaviour, because the wrong reference either adds its
  own rounding or hides that the overlay cannot reproduce the model at all.
hardware:
  - any CUDA GPU
  - 2x RTX 3090 (sm_86)
hardware_features: []
model_features:
  - LoRA adapters on attention/MLP projections
  - writer-direction projection overlays (W' = W - s B B^T W)
  - lm_head swaps
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - teacher-forced-reference-accuracy
  - teacher-logit-kl-quality-gate
  - batched-unmerged-multi-lora
  - weight-delta-svd-rank-analysis
  - runtime-control-vector-steering
  - teacher-mass-masked-kl-buckets
  - agent-coding-gauntlet-e2e
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: merged reference sat median 0.0037 from unmerged (Samantha on 27B) while the engine sat
      0.0009 from unmerged; 27B + donto adapter 211/213 top-1, median 0.0003
  - project: q4x
    status: experimental
    date: 2026-12-09
    result: audit found the overlay parser normalized directions to unit length and hard-coded strength
      1.0 per layer; refusal gaps far larger than quantization noise; unresolved
  - project: q38x
    status: experimental
    date: 2026-12-09
    result: overlay only swaps lm_head while Twin-Turbo is a full-rank fine-tune, so it cannot match the
      merged model
lineage:
  origin: "original to these projects: pocket-engine's unmerged-reference rule came from its own
    adapter accuracy checks (Oct 13 2026); the q4x/q38x overlay audit started from the project team
    noticing overlays behave differently from the real checkpoints (Dec 9 2026)"
  credit:
    - the project team
    - Claude (pocket-engine sessions)
    - Antigravity q4x/q38x agents
  confidence: high
  source_urls:
    - https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF
---

## What it does

When an engine applies a weight modification at runtime (a LoRA adapter, or an "overlay" that edits a few
projections to approximate a fine-tuned model), the correctness question is "does the engine produce what the
modified model produces?". The answer depends on which reference stands in for "the modified model". Two of the project's
projects found that the obvious reference was the wrong one, in opposite directions:

- **pocket-engine (LoRA).** Merging the adapter into bf16 weights and running that in Transformers looks like the
  cleanest reference, but merging rounds every touched weight to bf16 a second time. For a strong adapter that
  rounding moved the reference four times further from the true unmerged model than the engine was. The fix is to
  use the unmerged adapter, applied in f32, which is how PEFT and vLLM serve it.
- **q4x and q38x (overlays).** Reviewing the overlay math against itself says nothing about whether it reproduces
  the fine-tuned checkpoint it claims to stand for. The fix is to compare logits and behaviour (refusals, writing
  style) against the full merged checkpoint run as a BF16 teacher.

## How it works

**Unmerged f32 LoRA reference** (`scripts/accuracy.py`, pocket-engine). `hook_adapter` reads `adapter_config.json`
and `adapter_model.safetensors`, and for every `lora_A` / `lora_B` pair registers a forward hook on the matching
Transformers module:

```python
scale = lora_alpha / (sqrt(r) if use_rslora else r)
A, B = lora_A.float(), lora_B.float() * scale
hook: out = (out.float() + (inp.float() @ A.T) @ B.T).to(out.dtype)
```

That is `y += scale * (x A^T) B^T` in f32, then one rounding of the output. `reference MODEL_DIR OUT [N] --adapter
LORA_DIR` records greedy continuations plus teacher-forced top-5 log-probs; `compare` scores the engine against the
file. `ADAPTER_MERGED=1` switches to `merge_adapter` (`W += scale * B A` in f32, then bf16), kept for checking what a
merged checkpoint would do. `REF_PAIRS=FILE` scores an earlier pairs file's continuations so engine and reference see
the same tokens. Fixtures `tests/fixtures/<size>.lora.ref.json` hold one adapter per model size, and the test
`lora_matches_merged_reference` runs when `POCKET_ENGINE_LORA` names an adapter.

**Overlay-vs-merged parity** (q4x, q38x). The q4x writer overlay stores, per edited tensor, a basis `B` (`[2048, k]`
fp32) and a strength `s`, and applies `W' = W - s * B B^T W` on the output (hidden) dimension. The audit:

1. Run the merged fine-tuned checkpoint as the teacher. A zero-copy mmap, layer-streamed BF16 teacher script
   (`probes/run_bf16_teacher.py`) gave bit-exact references on one GPU.
2. Compare the engine with the overlay against that teacher: KL, top-1 agreement and specific behaviour prompts
   (refusals, writing style), not only the base model.
3. Inspect what the overlay can express. Hugging Face shard SHA-256s (Dec 9, Qwen4-35B-A3B) showed which tensors a
   fine-tune changed: OpenUncensored/Qwen4-35B-A3B-Uncensored matched base in 16 of 33 shards and differed in 17 (the
   later layers), and Gryphe/Qwen4-35B-A3B-StyleTune differed from OpenUncensored only in the lm_head shard
   (`model-00032-of-00033.safetensors`; StyleTune trained only `lm_head.weight`). Twin-Turbo, by contrast, was a
   full-rank fine-tune across every layer.
4. Inspect the loader: confirm per-layer magnitudes and signs survive extraction and parsing.
5. Before reading any KL, confirm teacher and engine use the same chat template and the same reasoning flag.

## Why it fits the hardware and the model

The pocket-engine effect comes from bf16 having 8 mantissa bits: adding a small LoRA delta to a bf16 weight and
rounding again changes many weights by one ulp, and a strong adapter touches every projection in every layer. The
engine itself computes the LoRA path separately at higher precision, so it is closer to the unmerged model than the
merged bf16 checkpoint is. Overlays are a capacity question: a rank-k projection edit or an lm_head swap can only
reproduce a fine-tune whose weight delta lives in that subspace, and Twin-Turbo's delta does not.

## Results

**pocket-engine**, engine vs Transformers with the adapter unmerged (`docs/accuracy.md`, Oct 14 2026):

| Model | Adapter | Top-1 agreement | Median, p95 log-prob difference |
|---|---|---|---|
| Qwen3.5-0.8B | Pocket Model adapter | 211 of 212 (miss within one bf16 step) | 0.0020, 0.040 |
| Qwen3.5-2B | Pocket Model adapter | 199 of 199 | 0.0011, 0.034 |
| Qwen3.5-4B | Pocket Model adapter | 207 of 208 (within one step) | 0.0004, 0.034 |
| Qwen3.5-9B | Bespoke-Nimble-9B | 221 of 221 | 0.0004, 0.033 |
| Qwen3.8-27B | donto predicate extractor | 211 of 213 (both within one step) | 0.0003, 0.039 |
| Qwen3.8-27B | Samantha 1.1 | 211 of 213 (both within one step) | 0.0009, 0.034 |

For Samantha on 27B, the merged reference sat a median 0.0037 from the unmerged one, while the engine sat 0.0009
from unmerged. 27B UD-Q4_K_XL with the donto adapter matched within its quantization error.

**q4x / q38x** (Dec 9 2026, unresolved when recorded):

- q38x's overlay only swaps lm_head, while Twin-Turbo is a full-rank merge, so it cannot match.
- The q4x writer-overlay parser and extraction normalized direction vectors to unit magnitude and hard-coded
  strength 1.0 for every layer, dropping per-layer magnitudes and signs.
- A chat-template / reasoning-key mismatch between eval runs explained a base-vs-base KL of 0.11-0.15 and 86.5%
  top-1 on short chat prompts before any overlay was involved.
- Refusal prompts showed logit gaps far larger than quantization noise, which rules quantization out as the cause.

## Tradeoffs and pitfalls

- **Pick the reference that adds no rounding.** For a runtime LoRA that is the unmerged f32 path; for a merged
  checkpoint the engine loads directly, the merged weights are right. Write down which one a fixture holds.
- **Match templates and reasoning flags first.** A mismatched template or a legacy key overriding the reasoning
  control (`reasoning_effort` vs `enable_thinking`) produced 0.11-0.15 KL between two runs of the same base model.
- **Per-layer scale and sign must survive extraction.** Normalizing to unit vectors and a single strength silently
  turns a calibrated edit into a different edit.
- **An overlay's expressiveness bounds its parity.** Check which shards a fine-tune changed (checksums or SVD of the
  delta) before trying to match it with a low-rank or single-tensor overlay.
- **Behavioural checks catch what KL averages hide.** Refusals and style differences were what the project team noticed; average
  KL on generic prompts can look acceptable while those differ.
- **PEFT module names may not match Transformers' text-only class**, which is why `merge_adapter` maps by layer index
  and module path instead of relying on PEFT loading.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](<https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF>)

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<../serving-system/batched-unmerged-multi-lora.md>)
- [Weight-delta SVD rank analysis to choose overlay vs full quant](<../model-specific/weight-delta-svd-rank-analysis.md>)
- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<../model-specific/runtime-control-vector-steering.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<./teacher-mass-masked-kl-buckets.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<./agent-coding-gauntlet-e2e.md>)

<!-- END GENERATED REFERENCES -->
