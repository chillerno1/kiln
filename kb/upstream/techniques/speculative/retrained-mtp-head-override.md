---
id: retrained-mtp-head-override
name: Override the native MTP head with retrained multi-step-rollout weights
category: speculative
secondary_categories:
  - model-specific
summary: Load a newer, multi-step-rollout-trained MTP head as a standalone ~463 MiB override file on
  top of an existing quantized checkpoint (fetched by HTTP Range requests, never re-downloading the
  backbone), and draft with an adaptive K=5 cumulative-confidence early stop; on 2x RTX 3090 with
  Qwen4-35B-A3B it beat the tuned DFlash2 drafter by 275.1 -> 319.2 tok/s averaged over four
  prompts.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
hardware_features:
  - CUDA graphs
  - single-pass online-softmax argmax with 8-byte DtoH of (token, p_max)
model_features:
  - native 1-layer MTP head (full attention + 256 routed experts + QSA indexer)
  - shared lm_head
models:
  - Qwen4-35B-A3B
bottleneck: other
related:
  - native-mtp-chained-self-speculation
  - confidence-early-stop-drafting
  - mtp-head-expert-placement
  - dflash-block-diffusion-drafter
  - truncated-draft-vocabulary-head
  - speculative-state-in-prefix-cache
  - temperature-matched-stochastic-drafting
  - mtp-head-finetuning-and-adapter-alignment
  - cuda-graph-draft-loop
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: 4-prompt average 275.1 tok/s (DFlash2 W4-Sel4) -> 319.2 tok/s (MTP-1207 INT4 experts + Q8_0
      dense, K=5, tau 0.25), 2x RTX 3090, qwen4-best.q4x, NVFP4 KV, SuffixDrafter on, 256 generated
      tokens
lineage:
  origin: Qwen team (Alibaba) retrained the Qwen4-35B-A3B MTP head with multi-step rollout and pushed
    it as Hugging Face the tested revision 'Update MTP weights (1207)'; MTP heads themselves come
    from DeepSeek-V3 and Qwen's own releases. The standalone override file, Range-request extractor,
    ExpertSplit placement fix and cumulative-confidence early stop are q4x's.
  credit:
    - Alibaba Qwen team
    - r/LocalLLaMA poster of the 1207 MTP update
    - Unsloth (reported the d2/d3 acceptance jump)
    - the project team and the q4x Antigravity agents
  confidence: high
  source_urls:
    - https://huggingface.co/Qwen/Qwen4-35B-A3B
    - https://www.reddit.com/r/LocalLLaMA/comments/1yf212f/qwen435ba3b_was_updated_with_an_improved_mtp/
    - https://www.reddit.com/r/LocalLLaMA/s/xampcVNfHW
---

## What it does

Many models ship a small multi-token-prediction (MTP) head next to the backbone: one extra transformer layer that
takes the backbone's last hidden state plus the embedding of the token just emitted and predicts the token after.
Run it autoregressively and it becomes a cheap built-in drafter for speculative decoding. The quality of that head
decides how many tokens each verify step keeps.

On 2026-12-07 the Qwen team pushed new MTP weights for Qwen4-35B-A3B (HF the tested revision, "Update MTP weights
(1207)"). The architecture and the 31 `mtp.*` tensor names were unchanged; only the training changed, from
single-step to multi-step rollout, so the head learned to predict from its own earlier draft rather than only from
the true previous token. That is exactly the case that matters when the head drafts token 2, 3 and beyond.

q4x treats the new head as a standalone override file: it pulls only the MTP tensors, quantizes them, and loads them
on top of the existing backbone quant (`qwen4-best.q4x`) with `--mtp <path>`. Nothing about the backbone or its
quantization is touched, so the change can be tried and rolled back in minutes.

## How it works

**Extraction without the backbone.** `quant/extract_mtp.py` reads the safetensors index of
`Qwen/Qwen4-35B-A3B@e45bb9529f`, finds the 31 `mtp.*` tensors, and fetches only their byte ranges with HTTP Range
requests: 1.63 GiB of BF16 instead of the whole checkpoint. It then packs override files in q4x's own format:

| File | Routed experts | Dense MTP weights | Size |
|---|---|---|---|
| `qwen4-mtp-1207-q8.q4x` | Q8_0 | BF16 | 917.7 MiB |
| `qwen4-mtp-1207-int4.q4x` | INT4_G128 | BF16 | 497.7 MiB |
| `qwen4-mtp-1207-int4-q8d.q4x` (kept) | INT4_G128 | Q8_0 | 463.0 MiB |

**Loading.** In `weights.rs` a `--mtp` file takes precedence over any `mtp.*` tensors embedded in the main
checkpoint. All 256 MTP experts are placed on GPU0, because `draft_mtp` runs the MTP layer's MoE with
`run_moe_single_gpu` on GPU0. Before this change the loader applied the backbone's ExpertSplit rule to the MTP layer
too and put half its experts on GPU1, where the draft never looked for them.

**Drafting.** `draft_mtp` runs one MTP layer per draft token on GPU0, reusing the target's last hidden state for the
first draft and its own output after that. Greedy drafting uses a single-pass online-softmax argmax kernel
(`sampler_argmax_conf_p1/p2` in `sampler.cuh`) that returns `(token, p_max)` in one 8-byte device-to-host copy. The
loop multiplies the per-step confidences and stops when the product falls under a threshold:

```
cum_p = 1
for step in 0..K:                 # K = Q4X_MTP_K, default 5 (clamped 1..7)
    tok, p_max = mtp_step(...)
    drafts.push(tok)
    cum_p *= p_max
    if cum_p < tau: break         # tau = Q4X_MTP_TAU, default 0.25
```

Confident code and math reach the full K=5; uncertain prose stops after one or two drafts and so verifies a narrower
block. The threshold sweep tried tau 0.25, 0.35 and 0.45 and kept 0.25. The MTP layer also keeps its own KV (and QSA
indexer state), which the MTPQ prefix-cache snapshot saves and restores across turns so a follow-up turn does not
re-prefill the MTP cache.

## Why it fits the hardware and the model

The draft is latency-bound: each draft token is one sequential pass through one layer. Quantizing the MTP experts
to INT4 and the dense weights to Q8_0 brought a draft token to 0.38 ms on a 3090 (1.14-1.30 ms for K=3). Because
the MTP head is a single layer with the same MoE shape as the backbone, the verify width it needs is small. The
transcript notes MTP-1 verifying at M=4 in about 9.5 ms against DFlash2's M=8 in about 11.6 ms on this rig, since
fewer verify rows activate fewer distinct experts.

What made the override pay was acceptance at depth. Measured on q4x's `teacher_eval.bin` prompts, the per-depth
acceptance of drafts 2 and 3 went from 0.29 / 0.07 to 0.60 / 0.47 on prose and from 0.46 / 0.11 to 0.85 / 0.78 on
math. Unsloth's MTP-GGUF README reported a similar jump in llama.cpp on one B200 (3 draft tokens): drafts 2 / 3 went
from 0.49 / 0.16 to 0.68 / 0.54 (0.68 / 0.55 for the standalone Q8_0 head), with mean accepted length 2.51 -> 3.07
and 192.1 -> 220.8 tok/s against 146.6 without MTP. A
head trained on single-step targets falls off a cliff after the first draft; multi-step rollout removes the cliff,
which is what lets K=5 with early stop beat a dedicated drafter.

This only applies when the vendor ships a better head with the same tensor contract. If the architecture or tensor
names change, the override becomes a new model integration.

## Results

All numbers from q4x on 2x RTX 3090, `qwen4-best.q4x` (5.20 bpw trellis), NVFP4 KV, greedy, 256 generated tokens.

| Configuration | Chat/code | Math | Prose | Long QSA | 4-prompt average |
|---|---:|---:|---:|---:|---:|
| Pure drafter, no SuffixDrafter: DFlash2 W4-Sel4, K=7 | 234.2 | 302.3 | 195.3 | 204.7 | 234.1 |
| Pure drafter: old MTP, K=3 | 216.2 | 235.7 | 192.9 | 186.4 | 207.8 |
| Pure drafter: MTP-1207 Q8, K=3 | 255.6 | 307.2-355.9 | 241.0 | 239.4 | 260.8 |
| Pure drafter: MTP-1207 INT4, K=3 | 336.7 | 341.6-367.0 | 279.5 | 232.3 | 297.5 |
| Production (SuffixDrafter on): DFlash2 W4-Sel4 + VL1 | 287.4 | 314.4 | 280.2 | 218.3 | 275.1 |
| Production: MTP-1207 INT4+Q8d, K=5, tau 0.25 | 321.6 | 375.4 | 309.4 | 270.2 | 319.2 |

All columns are tok/s. Pure-drafter runs were checked bit-exact against plain greedy decode. On the live server
(`:8090`, 1M NVFP4 KV, four LoRA overlays loaded, `--gpu0-expert-frac 0.42`), a fresh Rust coding turn decoded at
398.4 tok/s and the follow-up turn, with an MTPQ prefix-cache hit on 293 of 316 tokens, at 887.3 tok/s. A
DFlash2-vs-MTP cost comparison in the benchmark card put DFlash2 W4 at 12.5 ms per 3.1 accepted tokens against MTP
K=3 at 10.8 ms per 3.4 and K=5 at 12.6 ms per 4.0. Fixed K=4 without early stop was the best on chat/code (400.2
tok/s) but the worst on prose (220.3), which is what pushed the design to a confidence-gated K.

## Tradeoffs and pitfalls

- **Why switch at all.** DFlash2's acceptance fell off on fresh generation (no prompt overlap for the
  SuffixDrafter to lean on), and its M=8 verify was the expensive part of each step; the native head is cheaper and
  more accurate at depth 1.
- **Expert placement must follow the code that runs them.** The first attempt reused the backbone's ExpertSplit and
  split the MTP layer's 256 experts across both GPUs, while `draft_mtp` runs MoE on GPU0 only. Pin every MTP expert
  to the GPU that executes the draft.
- **VRAM.** The MTP layer carries its own QSA KV (about 768 MiB at 1M context in NVFP4). Fitting it pushed
  `--gpu0-expert-frac` down to 0.42, leaving 854 MiB free on GPU0.
- **Fixed K is the wrong knob.** K=3 was the best fixed setting without early stop, K=4 helped code and hurt prose,
  and K=5 only won once the cumulative-confidence stop was in place.
- **Quantization of the head is cheap to try.** INT4 experts beat Q8 experts on average (297.5 vs 260.8 tok/s pure
  drafter) because draft latency fell more than acceptance did; Q8 was still better on the long-context prompt.
- **Stochastic sampling is a separate step.** The 1207 gain was measured at T=0. Making drafts pay at T>0 needed
  temperature-matched stochastic drafting with lossless rejection, which the transcript reports as a separate +37%
  on T=1 thinking traffic.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen/Qwen4-35B-A3B](<https://huggingface.co/Qwen/Qwen4-35B-A3B>)
- [Reddit](<https://www.reddit.com/r/LocalLLaMA/comments/1yf212f/qwen435ba3b_was_updated_with_an_improved_mtp>) — [Citation 1](<https://www.reddit.com/r/LocalLLaMA/comments/1yf212f/qwen435ba3b_was_updated_with_an_improved_mtp/>), [Citation 2](<https://www.reddit.com/r/LocalLLaMA/s/xampcVNfHW>)

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Temperature-matched probabilistic draft sampling](<../sampling/temperature-matched-stochastic-drafting.md>)
- [Fine-tuning or LoRA-aligning the MTP draft head](<./mtp-head-finetuning-and-adapter-alignment.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)

<!-- END GENERATED REFERENCES -->
