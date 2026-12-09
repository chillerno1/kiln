---
id: hybrid-gguf-mixed-tensor-recipes
name: Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)
category: quant-calibration
secondary_categories:
  - quant-weights
  - serving-system
  - moe
summary: Build one GGUF from low-bit codebook routed experts (copied byte-for-byte from a better
  publisher, or an imatrix-weighted IQ mix) plus Q8_0 dense weights and a Q6_K or FP8 Engram table,
  because in a large MoE the experts are ~96% of the bytes while the dense half is cheap to keep
  precise.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4
  - RTX PRO 6000 96 GB (Maya eval pod)
hardware_features:
  - ggml IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S codebook formats on CPU and GPU
  - GGUF multi-shard files
model_features:
  - MoE with routed experts ~96% of weights (dense ~8B, experts ~544B)
  - Engram n-gram embedding table
  - shared expert
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - ggml-iq-codebook-expert-kernels
  - ngram-embedding-table-quantization
  - t16-trellis-codebook
  - held-out-calibration-transfer-diagnostics
  - depth-and-down-proj-weighted-expert-bit-layout
  - requant-from-published-lowbit-double-rounding
  - cross-publisher-eval-scale-normalization
  - expert-deferral-one-layer-late
  - rare-expert-calibration-coverage-topup
  - noise-injection-kl-sensitivity-bit-allocation
projects:
  - project: dsx
    status: superseded
    date: 2026-10-21
    result: dsx-ud KL 0.270 / top-1 79.0% / ppl 10.13 at 142 GB vs UD-IQ1_M in llama.cpp 0.275 / 78.8%;
      decode 28.5 tok/s vs llama.cpp 12.3 on 2x3090; superseded by T16 v1 (KL 0.196)
  - project: other:unsloth
    status: default
    date: 2026-10-17
    result: ~1.95 bpw, 142 GB; KL 0.272-0.277 when run in dsx, 0.275 in llama.cpp (Lucebox eval)
  - project: other:project-maya
    status: default
    date: 2026-10-21
    result: Lucebox KL 0.195 at 178 GB model (339.5 GB with the 161 GB Q6_K Engram); too big for the
      test machine
lineage:
  origin: The expert bytes and the per-tensor IQ mix are Unsloth's dynamic quants (UD) built on
    ikawrakow's llama.cpp i-quant codebooks; the Maya-S recipe is Peasant Smith's (Project Maya).
    Splicing another release's experts with dsx's own Q8_0 dense half into one file is dsx's (the
    project's DeepSeek engine sessions, 2026-10-21).
  credit:
    - Unsloth (Daniel and Michael Han)
    - ikawrakow (llama.cpp IQ formats)
    - Georgi Gerganov / ggml-org
    - Peasant Smith (@PeasantSmith / mw00, Project Maya)
    - dsx
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/mw00/project-maya
    - https://github.com/unslothai/unsloth
    - https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://unsloth.ai/docs/models/deepseek-v4.1-flash
    - https://x.com/peasantsmith/status/2113269229654769862
---

## What it does

A GGUF file is a bag of named tensors, each with its own quantization type, so nothing forces one recipe across a
model. In DeepSeek-V4.1-Flash-1017 the routed experts are about 96% of the weights (roughly 544B of 552B), the dense
half (attention, shared expert, router, embeddings) is about 8B, and the Engram n-gram table is a separate 200 GB
class object read one row per token. A mixed recipe spends almost nothing to keep the dense half at Q8_0, picks a
near-lossless but compact type for Engram (Q6_K), and puts all the compression into the experts, where the format and
the calibration that produced them decide quality.

dsx took this one step further: when its own expert quantizer kept losing to Unsloth's on quality per byte, it copied
Unsloth UD-IQ1_M's routed-expert tensors byte for byte into a file whose dense half came from dsx's own build
(`dsx-ud`). That gave a better model than Unsloth's release in llama.cpp, at the same size, and let dsx's placement
and kernels run it.

## How it works

`quant/hybrid_gguf.py OUT BASE_SHARDS... -- EXPERT_SHARDS...` (dsx commit `[revision omitted]`) parses both GGUFs' headers and
writes one file with every tensor and metadata key of BASE (the dsx build) except its routed experts, plus EXPERT's
`blk.N.ffn_{gate,up,down}_exps.weight` tensors in llama.cpp layout. It maps llama.cpp tensor names to dsx's, carries
a block-size table for every ggml type it may copy, and drops `split.*` keys and `dsx.expert_rot`: dsx's own experts
are Hadamard-rotated and the engine rotates expert inputs to match, but UD's experts are unrotated, so leaving the
rotation flag in would silently corrupt every expert. The engine needed CPU and GPU kernels for all four IQ types UD
uses (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S) before this could run.

The published `dsx-ud` package (HF `the project team/DeepSeek-V4.1-Flash-1017-dsx-ud`, 2026-10-22) has UD-IQ1_M experts, dsx Q8_0
dense, the Engram table at Q6_K in its own 161 GB shard (a GGUF tensor cannot be split across files), an embedded
`tokenizer.json`, five shards totalling 304.6 GB with `vision.safetensors` and `expert-rank.json`. The engine can also
run Unsloth's file fully as-is (its Q6_K/Q5_K dense and IQ4_NL Engram).

The reference recipes behind it:

| Recipe | Experts | Dense / other | Calibration |
|---|---|---|---|
| Unsloth UD-IQ1_M | per-tensor mix of IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S, ~1.95 bpw overall; more bits in late layers and down projections | Q6_K / Q5_K dense, IQ4_NL Engram | imatrix from 558 chunks of 4,096 tokens of conversation data plus probe rows written for experts that got fewer than 128 tokens |
| Project Maya Maya-S | gate/up IQ2_XXS and down IQ3_XXS; IQ2_S / IQ3_S in the first and last 4 layers; GPTQ-style sequential calibration | Q8_0 dense, shared expert, embeddings, output; F32 router, norms, hyper-connections; BF16 indexer; Q6_K Engram | 262K tokens (128 x 2,048) in DeepSeek's chat template with thinking |
| dsx-ud | UD-IQ1_M's expert bytes unchanged | dsx Q8_0 dense; Q6_K (or DeepSeek's FP8) Engram | none of its own for experts |

The 558 x 4,096 imatrix figure is 2.29M token positions by arithmetic; one dsx session note says ~800K tokens, so the
exact count Unsloth used is uncertain.

## Why it fits the hardware and the model

On a 2x RTX 3090 + 128 GB DDR4 box the experts live mostly in RAM and stream to whichever device computes them, so
their byte count sets decode speed and RAM fit. The dense half runs every token on GPU0 and is small enough that Q8_0
(relative error ~5e-3) costs a few GB. Engram rows are fetched per token from host memory, so its size matters for
page cache and download, not bandwidth, which makes Q6_K the right trade (203 -> 161 GB with no measurable loss).

The splice only pays when someone else's experts are better than yours at the same bytes. dsx found that UD's experts
transfer from calibration text to general text with almost no loss (held-out error ratio 0.99-1.14x on Lucebox text)
while dsx's own GPTQ scalar experts lost 1.2-1.7x, so the better expert bytes were worth more than owning the
pipeline.

## Results

All KL numbers are Lucebox's DeepSeek-V4.1-Flash-1017 eval (8 x 1,024 tokens against the FP8 model's top-256
log-probs) on the test machine (2x RTX 3090, i7-12700K, 128 GB DDR4) unless noted.

| Build | Size | KL | Top-1 | Decode |
|---|---|---|---|---|
| dsx-2bit v4b (dsx's own GPTQ scalar experts) | 148 GB | 0.373 | 74.2% | 29.5 tok/s |
| UD-IQ1_M in llama.cpp | 142 GB | 0.275 | 78.8% | 12.3 tok/s |
| UD-IQ1_M file as-is in dsx | 142 GB | 0.277 | - | 27.1 -> 30.7-31.7 tok/s (Q6_K dense kernel + deferral) |
| dsx-ud (UD experts + dsx Q8_0 dense) | 142 GB (345 GB with FP8 Engram) | 0.270 (0.269 with Q6_K Engram) | 78.9-79.0% | 28.5 tok/s; 32.4 with `--defer-rank 3` at KL 0.284 |
| Maya-S (independent Lucebox eval) | 178 GB model | 0.195 | - | not run on the test machine |
| dsx T16 v1 (dsx's own trellis experts, which replaced dsx-ud) | 141 GB | 0.194-0.196 | 80.9-81.4% | 34.9 tok/s (36.8 with deferral) |

Prefill on dsx-ud was 261 tok/s against llama.cpp's 109 tok/s; Q6_K Engram prefill ran ~370 tok/s against 355 with
FP8 Engram. The same expert bytes scored KL 0.270 in dsx and 0.275 in llama.cpp because dsx's dense half was Q8_0
against Unsloth's Q6_K/Q5_K.

Two negative results show that the recipe (layout) and the bytes are not the same thing. Copying UD-IQ1_M's per-layer
and per-projection layout into dsx's scalar formats (v6: layers 0-19 mostly ternary, more bits in 20-39 and down
projections) scored KL 0.400 / top-1 73.7%, worse than v4b's 0.3746. And ggml's stock quantizers with UD's exact
layout and either dsx's or Unsloth's published imatrix scored 9-33% worse than UD on Lucebox text; their IQ2_XXS blocks
shared only 6% of the fp16 scales and 71% of the grid indices with UD's, and UD's weight-space error is slightly
larger than stock ggml's (L32 gate 0.131 vs 0.124). Unsloth's quantization optimizes something other than weight
error, and the published imatrix does not reproduce it.

## Tradeoffs and pitfalls

- Codebook formats are slower on GPU: IQ tiles took 1.6-2.5x the time of dsx's Q2_0 tiles on a 3090, so Unsloth's
  file as-is became GPU-bound with the CPU doing only 9% of expert work.
- Drop any rotation or layout flag that belongs to the base build's experts when splicing in unrotated experts.
- A prefill change that computed some experts on the CPU with coarser int8 activations raised KL 0.277 -> 0.285;
  activation precision on the CPU path is part of the recipe.
- The first run of a 250 GB file from a cold disk ran at 2.9 tok/s. Exclude first runs, and expect run-to-run spread
  while the page cache settles (17-23% of picks on the CPU).
- Vendor quality claims are on their own evals (Maya claims top-1 92.6% / KL 0.120 on a different eval than the 0.195
  Lucebox measured). Measure every candidate on your own eval before comparing.
- A spliced file depends on another publisher's license and release; dsx credits Unsloth (MIT) in `CREDITS.md`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [unslothai/unsloth](<https://github.com/unslothai/unsloth>)
- [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](<https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [DeepSeek-V4.1-Flash: Run Locally Guide | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4.1-flash>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Requantizing a published low-bit quant (double rounding) - rejected](<./requant-from-published-lowbit-double-rounding.md>)
- [Cross-score published quants on one eval scale](<../methodology/cross-publisher-eval-scale-normalization.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<./noise-injection-kl-sensitivity-bit-allocation.md>)

<!-- END GENERATED REFERENCES -->
