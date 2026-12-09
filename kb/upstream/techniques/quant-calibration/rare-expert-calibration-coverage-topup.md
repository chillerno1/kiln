---
id: rare-expert-calibration-coverage-topup
name: Routing-aware calibration top-up for rare experts
category: quant-calibration
secondary_categories:
  - moe
  - methodology
summary: After a routing-only pass over the calibration set plus a candidate pool, greedily add the
  candidate rows that fill the most per-expert token deficit until every (layer, expert) has a
  minimum number of calibration tokens, as Unsloth's imatrix recipe does with probe rows for experts
  under 128 tokens.
hardware:
  - rented RTX PRO 6000 pods (Vast.ai, RunPod)
  - 2x RTX 3090 (the test machine)
hardware_features: []
model_features:
  - skewed MoE routing (384 experts x 40 layers = 15, 360 experts, top-6)
  - rare experts that fire on specific languages or tokens
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - agent-session-calibration-corpus
  - calibration-with-model-own-reasoning-traces
  - disjoint-calibration-heldout-corpora
  - held-out-calibration-transfer-diagnostics
  - per-expert-hessian-shrinkage-to-layer-hessian
  - layer-streamed-calibration-forward
  - multi-pod-layer-block-quantization
  - mse-shrinkage-output-gain-correction
projects:
  - project: dsx
    status: rejected
    date: 2026-10-22
    result: "calib5 T16 v2 Lucebox KL 0.2015 / top-1 81.3% vs T16 v1 0.1960 / 80.9% with the same gains:
      did not replace v1; requant 6.3 h and $33.20 (two layer blocks on two pods, per the T16
      paper)"
  - project: other:unsloth
    status: default
    date: 2026-10-21
    result: 558 chunks x 4,096 tokens including probe rows for experts under 128 tokens; median ~10K
      tokens per expert, minimum ~700-1,000; expert eval/calib error ratio 1.0-1.14x vs dsx's
      1.2-1.7x
lineage:
  origin: "Unsloth's imatrix calibration for DeepSeek-V4.1 adds probe rows written for experts that
    received fewer than 128 tokens (read from their published imatrix file metadata). Related papers
    in our sources: MoEQuant (expert-balanced self-sampling) and EAQuant (oversampling
    under-activated experts). The greedy deficit-fill selector over a routing pass is dsx's."
  credit:
    - Unsloth (Daniel and Michael Han)
    - MoEQuant authors
    - EAQuant authors
    - antirez (ds4 calibration prompts, the base set)
    - dsx (DSX Dev 1, DSX Dev 3)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2505.03804
    - https://arxiv.org/abs/2506.13329
    - https://github.com/antirez/ds4
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

Routing in a large MoE is skewed, so a calibration set that looks big in total leaves the long tail of experts with
almost nothing. dsx's calib4 gave its rarest expert 12 tokens (layer 22, almost all on the character "分"), and any
per-expert Hessian or importance estimate from 12 tokens is noise. The top-up finds which experts are starved by
actually routing the calibration text, then adds text chosen for those experts until each has a floor of tokens.

## How it works

dsx's calib5 pipeline (DSX Dev 3, 2026-10-22):

1. Build a candidate pool weighted toward what rare experts fire on: for DeepSeek-V4.1 that was Chinese and Japanese
   Wikipedia and code (428K tokens).
2. Run a routing-only pass of `v41_calib.py` (`layer L --no-gptq` for every layer, no dumps) over the calibration rows
   plus the pool rows (pool rows flagged in `meta.json`). This is cheap enough to shard across pods: each pod routes its
   rows, and the counts are merged locally.
3. `probe_select.py PASS_DIR OUT_DIR --min 256 --cap-tokens 160000` reads `route/LNN.npz` (6 experts per token),
   counts each (layer, expert)'s tokens over the non-pool rows, then repeatedly adds the pool row that fills the most
   remaining deficit, `sum over (layer, expert) of min(row's tokens for that expert, MIN - count)`, until no expert is
   under MIN or the added rows reach the cap. It writes the selected `tokens.npy` / `hashes.npy` (sliced from the pass
   directory, not recomputed), `meta.json`, and `coverage_report.json` (per layer: experts under MIN and the minimum
   count, before and after).
4. Requantize on the topped-up set (see [multi-pod-layer-block-quantization](<./multi-pod-layer-block-quantization.md>)).

The calib5 set around the top-up: 1.04M tokens in 506 rows with no web text, every sequence used for fitting: the project's
scrubbed Claude Code sessions (116 rows / 253K tokens), DeepSeek-R1-0528 reasoning traces (71), SWE-smith agent
trajectories rendered as tool calls (57), code (53), the model's own thinking generated with dsx (53), chat (43), calib3
agent/reasoning (66), Wikipedia in 10 languages (35), aya multilingual chat (12). Any document sharing a 50-character
stretch with the eval sets was dropped (`calib5_public.py`). `probe_select.py` added 69 rows, giving 575 x 2,048 =
1,177,600 fit tokens (the production run, by DSX Dev 4, used `--min 256 --cap-tokens 212992` under a 1,249,280-token
total cap). Over the whole model, experts under 256 tokens went 24 -> 8 and the per-layer minimum went 60 -> 91. The
selector stopped at 69 rows because the pool had nothing for the last 8 experts; covering them would need text
written for them, as Unsloth's probe rows are. The selector had earlier been tested on calib4 routing of L19 and L22.

Unsloth's recipe, from its imatrix metadata: a conversation set, a supplementary conversation set, and probe rows
written specifically for experts that received fewer than 128 tokens, 558 chunks of 4,096 tokens in all, for a median
of ~10K tokens per expert and a minimum of ~700-1,000. For comparison, dsx's original set was 160 x 2,048 = 327K tokens
(~5K per expert on average) and Project Maya's 128 x 2,048 = 262K (~4K per expert).

## Why it fits the hardware and the model

A routing pass costs a fraction of a full calibration (no Hessians, no GPTQ), and the greedy selector runs on the CPU
over saved routes, so targeting coverage is cheap compared with doubling the corpus blindly. It only matters for MoE
models with skewed routing and per-expert statistics; dense models do not have starved parameters in this sense.

## Results

| Build | Calibration | Lucebox KL | Top-1 |
|---|---|---|---|
| T16 v1 | calib4, ~635K tokens used | 0.1960 | 80.9% |
| T16 v2 | calib5 with top-up, 1,177,600 fit tokens, v1's gains reused | 0.2015 | 81.3% |

Decode speed did not change. The coverage-topped set did not beat v1 on Lucebox and did not replace it; the requant
took 6.3 hours and $33.20 (see [multi-pod-layer-block-quantization](<./multi-pod-layer-block-quantization.md>)). The working hypothesis was domain shift: v2's calibration is more agentic and code-heavy while
Lucebox is general prose, so it may help agentic use, but no agentic eval (the proposed eval2 of held-out
agentic/code/chat) was run. v2 also reused gains tuned for v1 on the same eval, which favors v1.

Unsloth's experts transfer from calibration to general text with error ratios of 1.0-1.14x against dsx's 1.2-1.7x,
but dsx also found that calibration content mattered little (Hessians from web sequences alone changed error by under
2%), so Unsloth's advantage is more likely tokens per estimated parameter and its quantizer than the mix.

## Tradeoffs and pitfalls

- More tokens, more cost: calib5 doubled calibration size and pod cost for no measured gain on the standard eval.
- Calibration content may matter less than estimator variance; check whether the quantizer overfits (error feedback
  on starved Hessians) before paying for coverage.
- Infrastructure: dumps need backpressure (a pod disk filled during the calib5 requant, and dsx lowered the cap on
  pending dump files to 400); restarted uploaders must skip layers already flagged as uploaded.
- Personal transcripts in calibration need explicit consent before they leave the machine that holds them; dsx
  scrubbed them on that machine (`sessions_extract.py`, `sessions_scan.py`) and never published the set.
- The calib4 audit that motivated calib5 found its own problems worth checking in any corpus: little of the model's
  own voice, thin agentic assistant output (11K of 103K tokens), 37K tokens of junk web text, and Wikipedia sampled
  alphabetically instead of at random.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance](<https://arxiv.org/abs/2505.03804>)
- [EAQuant: Enhancing Post-Training Quantization for MoE Models via Expert-Aware Optimization](<https://arxiv.org/abs/2506.13329>)
- [antirez/ds4](<https://github.com/antirez/ds4>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [Calibration corpus from real agent sessions and own code, rendered with the model's chat template](<./agent-session-calibration-corpus.md>)
- [Calibration on the full model's own reasoning traces](<./calibration-with-model-own-reasoning-traces.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<./disjoint-calibration-heldout-corpora.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)

<!-- END GENERATED REFERENCES -->
