---
id: cross-publisher-eval-scale-normalization
name: Cross-score published quants on one eval scale
category: methodology
secondary_categories:
  - quant-calibration
summary: Quality numbers that quant publishers print come from different eval sets (Lucebox's set
  reads 7-10 points lower top-1 than Unsloth's own sets for the same file), so every competitor file
  is re-scored on one eval, in one engine build, before anyone sets a target against it.
hardware:
  - any (measurement practice)
  - rented RTX PRO 6000 pod for the competitor runs
  - 2x RTX 3090 (sm_86) on the test machine
hardware_features: []
model_features:
  - Engram n-gram table counted inside published file sizes
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - position-bucketed-long-context-kl
  - teacher-forced-reference-accuracy
  - head-to-head-baseline-engines
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: Unsloth UD-IQ1_M scored 78.8% top-1 / KL 0.275 / ppl 10.11 on Lucebox vs the 88.2% Unsloth
      prints on its own long17k set; dsx v4b 74.4% Lucebox sits next to UD-IQ1_S 75.1%
lineage:
  origin: The practice is dsx's own (a research subagent in the project's deepseek-quant session,
    2026-10-20). The shared yardstick is Lucebox's eval set (8 x 1024 held-out tokens scored against
    the FP8 model's top-256 log-probs); the claims being normalized are Unsloth's published KL /
    top-1 tables.
  credit:
    - Lucebox (eval set)
    - Unsloth (published tables and GGUFs)
    - "@PeasantSmith (Maya, 92.6% claim)"
    - dsx sessions
  confidence: high
  source_urls:
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://unsloth.ai/docs/models/deepseek-v4.1-flash
    - https://x.com/UnslothAI/status/2112212605930778830
---

## What it does

Before setting a quality target against someone else's quant, run their file through your own eval. Publishers
print KL, perplexity and "same top token" numbers on their own text sets, and those sets differ enough that two
numbers for the same file can sit 7-10 points apart. In dsx the trigger was the project team reading Unsloth's claim that its
1-bit DeepSeek-V4.1-Flash-1017 GGUF "retains ~88.2% accuracy" while dsx's own 2-bit build (v4b) read 74.4% top-1.
The gap turned out to be mostly the eval set, with a smaller real gap in quality per byte underneath it.

## How it works

1. **Find what the headline number measures.** Unsloth's 88.2% is UD-IQ1_M (not the UD-IQ1_S dsx had tested), top-1
   token agreement with the official weights on Unsloth's own "long17k" set. The same file scores 87.1% on their
   "wiki1100" set. It is not benchmark accuracy. The page gives no token counts or context length for either set.
2. **Re-score every competitor file on one eval in one engine build.** dsx uses Lucebox's eval set: 8 sequences of
   1,024 held-out tokens against the FP8 model's top-256 log-probs (`amd/tools/lucebox-eval`), with a same-pod
   control rerun so pod-to-pod drift is visible.
3. **Use files scored on both scales to estimate the offset.** Two Unsloth files had numbers on both:

   | file | Unsloth wiki1100 / long17k top-1 | Lucebox top-1 | Lucebox KL |
   |---|---|---|---|
   | UD-IQ1_S (233.0 GB) | 82.8% / 85.1% | 75.1% | 0.361 |
   | UD-IQ1_M (250.4 GB) | 87.1% / 88.2% | 78.8% (measured later) | 0.275 |
   | UD-Q2_K_XL (334.8 GB) | 91.5% / 93.3% | 85.7% | 0.114 |
   | dsx v4b | not measured | 74.4% | 0.373 |

   So v4b's 74.4% on Lucebox would read roughly 82-85% on Unsloth's sets (an estimate, not a measurement).
4. **Match scored positions when comparing against llama.cpp.** `llama-perplexity` scores only the second half of
   each chunk. dsx added `dsx eval --from N` (score only predictions of positions >= N) and reran with `--from 512`
   on 1,024-token chunks so the perplexities line up.

## Why it fits the hardware and the model

Nothing here is hardware-specific. It matters most for very low-bit MoE quants, where the target ("82% top-1") is
set from a competitor's card and a 7-10 point scale offset is larger than most recipe changes. DeepSeek-V4.1-Flash
files also bundle the Engram n-gram table (110.6 GB of UD-IQ1_M's 250.4 GB), so file size alone misleads about
weight bytes too.

## Results

- dsx (2026-10-20, rented RTX PRO 6000 pod): UD-IQ1_M on Lucebox gave KL 0.275, top-1 78.8%, ppl 10.11, for $0.38
  of pod time. The 82% top-1 goal the project team had set was on Unsloth's scale; on Lucebox the comparable bar is near 75-79%.
- The comparison also exposed a real per-byte gap: UD-IQ1_S matches v4b with ~122 GB of non-Engram weights against
  dsx's ~148 GB, which the research agent attributed mostly to IQ1_S/IQ2_XXS lattice codebooks (8 weights quantized
  jointly) versus dsx's scalar grids.

## Tradeoffs and pitfalls

- Always rerun competitors on your own eval; never compare your number with their printed number.
- Name versus content: UD-IQ1_M contains no IQ1_M tensors. Its experts are ~1.69 bpw in layers 0-19 and ~2.20 bpw in
  20-39, with down projections +0.5 bpw. Read tensor headers, not file names.
- Chat-formatted text inflates agreement. Maya's (@PeasantSmith) 92.6% is on chat-formatted held-out text close to
  its calibration data, where template and thinking tokens are near-certain.
- Unsloth's wiki1100 / long17k sets are not published as far as the agent found, and making FP8 teacher logits for
  new text needs the full model, so the reverse direction (scoring dsx on Unsloth's sets) was not done.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [DeepSeek-V4.1-Flash: Run Locally Guide | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4.1-flash>)
- [Post by @UnslothAI](<https://x.com/UnslothAI/status/2112212605930778830>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)

<!-- END GENERATED REFERENCES -->
