---
id: native-mtp-chained-self-speculation
name: Native MTP-layer self-speculation chained for multiple drafts
category: speculative
secondary_categories:
  - launch-fusion
summary: Use the checkpoint's own one-layer multi-token-prediction (MTP) head recursively, feeding
  its output back in and keeping its own KV cache in sync with every main step, to draft K tokens
  that the full model verifies in one CUDA-graphed step; on Qwen3.5/3.8/4 models it gave 1.6x to 3x
  single-stream decode across five engines.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata)
hardware_features:
  - CUDA graphs
  - device-side draft chaining
  - INT8 mma.sync for verify widths up to 16
model_features:
  - MTP head (DeepSeek-V3-style next-n layer) shipped in Qwen3.5 / Qwen3.8 / Qwen4 checkpoints
  - post-norm final hidden state
  - hybrid GDN or QSA attention
  - MoE in the MTP layer (Qwen3.8-Flash-Next, Qwen4-35B-A3B)
  - hyper-connection streams (Qwen3.8-Flash-Next)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge)
  - Qwen3.8-Flash-Next
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - truncated-draft-vocabulary-head
  - exact-speculative-rejection-sampling
  - temperature-matched-stochastic-drafting
  - cuda-graphs-per-verify-width
  - cuda-graph-draft-loop
  - replay-ssm-verify-rollback
  - snapshot-recurrent-state-rollback
  - mtp-input-contract-oracle-check
  - mtp-head-expert-placement
  - mtp-head-finetuning-and-adapter-alignment
  - retrained-mtp-head-override
  - speculation-on-off-governor
  - verify-rows-in-weight-bound-regime
  - confidence-early-stop-drafting
  - hybrid-lookup-plus-model-drafter
  - prompt-lookup-ngram-drafting
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-13
    result: "RTX 5090 Qwen3.5-9B: 1 request 85 -> 152 tok/s, 16 in flight 917 -> 1,274; H100 9B, 2
      drafts: 1 stream 293 tok/s vs vLLM MTP 253 (plain 150); MI325X 27B --mtp 3: 74 -> 168 tok/s at
      1; RTX 5090 27B UD-Q4_K_XL GGUF: 64 -> 98 (1 draft) -> 112 tok/s (2 drafts)"
  - project: q4x
    status: opt-in
    date: 2026-12-04
    result: "Qwen4-35B-A3B on 2x RTX 3090: native MTP 152.0 / 147.6 tok/s at 15.0 ms per M=5 step,
      previously broken; baseline Q8 run measured 3.12 tokens/step"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Qwen3.8-Flash-Next on 2x RTX 3090: teacher-forced MTP-1 acceptance 89.16%; live MTP-4
      3.15-3.43 tokens/step; live median 133.88 tok/s vs Strata 82.97; verify T=5 20.04-23.64 ms vs
      plain T=1 12.69-15.04 ms"
  - project: q38x
    status: default
    date: 2026-12-07
    result: "Qwen3.8-27B Twin-Turbo-709 on 2x RTX 3090 (230 W cap), q38x bench pp=2048: 43.4 tok/s plain
      -> 113.2 tok/s at 3.59 accepted/step with MTP-5; vanilla 27B 120.8 tok/s at 3.81/step; 6 steps
      slower than 5"
  - project: other:strata
    status: default
    date: unknown
    result: "Qwen3.8-Flash-Next on consumer GPUs: 2.4-3.2 tokens per pass, answers 1.6-1.8x sooner;
      alesha-pro's 4x3090 case: --spec-min-p 0.5 vs 0.35 +8-15%, Cyrillic draft vocab acceptance 32%
      -> 54% and 78-81 -> 94-101 tok/s"
lineage:
  origin: Multi-token prediction as a training objective with a sequential next-n module is
    DeepSeek-V3's (arXiv 2412.19437); the Qwen team ships one such MTP layer in Qwen3.5/3.8/4
    checkpoints. Chaining it for several drafts with its own KV cache follows Strata (Niko1221),
    which qfnx copied from core/mtp.cpp, and HyperQwen (syv-ai), whose 40,960-row calibrated draft
    head q38x adopted. Exact sampled verification is Leviathan et al. and Chen et al. speculative
    sampling.
  credit:
    - DeepSeek (MTP, DeepSeek-V3 report)
    - Qwen team (MTP layer in checkpoints)
    - q4x (graphed draft_mtp, 4 drafts, reused by qfnx)
    - Niko1221 / @coldniko (Strata)
    - alesha-pro (Strata 4x3090 tuning)
    - syv-ai / mhenrichsen (HyperQwen)
    - Unsloth (GGUF with nextn layer)
    - "@oluwaphilemon1 (tweet that surfaced HyperQwen)"
    - Leviathan, Kalman, Matias
    - Chen et al. (DeepMind)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2211.17192
    - https://arxiv.org/abs/2302.01318
    - https://arxiv.org/abs/2412.19437
    - https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_XL.gguf
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

Qwen3.5, Qwen3.8 and Qwen4 checkpoints ship one extra transformer layer, the MTP (multi-token prediction) layer,
trained to predict the token after next from the main model's final hidden state and the next token's embedding.
Used as a drafter it costs one layer instead of a separate draft model, it needs no training, and its hidden
input lives in the target's own representation space, so acceptance is high (Qwen3.8-Flash-Next: 89.16% at depth 1,
teacher-forced).

Decode at low concurrency streams every weight once per token and leaves the tensor cores idle. Verifying 1 + K
tokens in one forward reads the weights once for all of them, so each accepted draft is close to free. The
technique chains the MTP layer K times (each draft feeds the next), verifies the K drafts plus the anchor token in
one step, keeps the prefix up to the first mismatch, and repeats. With greedy verification the output equals
plain decoding up to verify-shape rounding; at temperature > 0 exact rejection sampling keeps the output
distribution.

## How it works

**Draft input.** For position p the MTP layer takes the pair (h_p, x_{p+1}): the main model's final hidden state
at p (post final norm in Qwen3.8-27B; q38x confirmed this from vLLM's compiled graph) and the embedding of the
next token. It forms `[rms(embed(x_{p+1})) * (1 + enorm) | rms(h_p) * (1 + hnorm)]` (embedding first), projects
it with `eh_proj` (Qwen3.8-Flash-Next: `fc_embedding` and `fc_hidden`, summed per hyper-connection stream), runs
one attention layer plus MLP or MoE with its own KV cache at RoPE position p, applies `shared_head_norm`, and
reads the lm_head (often only a draft-vocabulary subset of its rows) to produce the draft for p + 2.

**Chaining.** Draft j + 1 takes draft j's token as x and the MTP layer's own output (post-layer, pre-final-mixer
streams in qfnx) as h. The first draft reads the main model's final residual. pocket-engine's `mtp_next` and
q38x's device-side embedding copy keep the whole chain on the GPU so it fits inside a CUDA graph.

**Keeping the MTP KV cache complete.** This is the part every engine got wrong at least once. The MTP layer's
attention needs a KV entry for every position, not only for positions it drafted from. Two working designs:

- pocket-engine runs the draft layer over every token row of every step, so its KV follows the model's.
- q4x (`mtp_ingest_kv`, commit [revision omitted]) and qfnx compute only the MTP layer's K/V (qfnx also the indexer keys) for
  each prefill token and each accepted token, no MLP or head. qfnx's rule: every main step over tokens
  x_n..x_{n+t-1} ingests pairs (h_{n-1+i}, x_{n+i}) at positions n-1+i, so the cache is complete up to pos - 2
  whichever path (prefill, plain decode, verify) absorbed the tokens, and draft step 0 writes pos - 1. Because plain
  steps keep it current, switching between speculative and plain decode at any token is exact.

**Verify and accept.** Each sequence feeds [last token, d_1..d_K]. pocket-engine's `mtp_accept` keeps drafts while
the target's pick at row j equals d_{j+1}, then drafts the next round from the last accepted row. Verify widths
are CUDA-graphed per width (q4x M=5, q38x one graph per verify size; see [cuda-graphs-per-verify-width](<../launch-fusion/cuda-graphs-per-verify-width.md>)). Sampled
requests stay exact via shared Gumbel noise (pocket-engine) or Leviathan/Chen rejection sampling over GPU top-k
candidates or full [M, V] logits (q38x).

**Draft-depth control.**

| engine | depth | gate |
|---|---|---|
| pocket-engine | `--mtp N`, measured with 2-3 | per-step row cap: a sequence verifies only while the step stays weight-bound |
| q4x | 4 drafts (M=5 graph) | none recorded |
| qfnx | `--mtp-steps 4` (1..15) | speculation governor (see [speculation-on-off-governor](<./speculation-on-off-governor.md>)) |
| q38x | `--mtp-steps` (CLI default 4; `serve-q38x.sh` uses 5), swept 3-6 | none; 5 is the measured peak |
| Strata | `--spec 4` | `--spec-min-p 0.5`: add a draft only if its probability is at least 0.5 |

**GPU0 graph modes (q38x).** The MTP graph on GPU0 has three output modes, HiddenOnly (KV ingest), DraftLogits
(sampled drafting) and DraftArgmax (greedy), keyed by the backbone head and flags.

**Quantized checkpoints.** Unsloth's Qwen3.8-27B GGUF stores the MTP layer as block 64 with `nextn.*` names
(eh_proj, enorm, hnorm, shared_head_norm and an attention layer). pocket-engine the tested revision maps them onto
`mtp.*`; before that, GGUF files loaded by skipping the layer, so 4-bit consumer setups had no drafter. The
pocket-engine session also noted that the ggml-org GGUF repo ships separate `mtp-*.gguf` files.

**Other knobs.** q38x's `mtp_norm_concat_f32` kernel (`kernels/tp2_q38.cuh`) does both RMSNorms and the concat in
one launch (a harvest record calls it `mtp_input_fuse`, a name not in the q38x tree), and the draft path returns
(token, q_dist) per draft so sampled verification has the draft distribution. Strata adds `--mtp-draft-vocab FILE`
for a custom draft subset and `--mtp-hnorm stream` for per-stream hidden norms (qfnx's equivalent is
`--mtp-per-stream-norm`). In vLLM and SGLang the same layer runs through their EAGLE / NEXTN speculative
frameworks.

## Why it fits the hardware and the model

The hardware condition is weight-bandwidth-bound decode: a 3090, 5090, H100 or MI325X at 1-16 streams has idle
compute, and a 5-row verify costs much less than five 1-row steps (qfnx: T=5 verify 20.04-23.64 ms vs T=1 12.69-15.04
ms). The model condition is the shipped MTP layer: it is one layer, it was trained jointly with the target, and it
sees the target's real hidden state, so it beats an external drafter on a merged fine-tune where generic drafters
mismatch (q38x: base DFlash2 accepted poorly on Twin-Turbo-709, a full-rank merge).

It pays less when:

- Load is high. pocket-engine lost a few percent at high load; 27B with 3 drafts at 32 in flight fell back to plain
  when free state slots ran out (827 tok/s vs vLLM 999). GGUF 27B on a 5090: +35-45% up to 8 in flight, -2-4% from 16 on.
- The MTP layer is expensive. In Qwen3.8-Flash-Next and Qwen4-35B-A3B it contains a full MoE (512 or 256 experts),
  whose experts compete with the main model's for the GPU0 cache; qfnx places the MTP layer as a 49th layer whose
  experts never go to GPU1's fixed store (see [mtp-head-expert-placement](<../moe/mtp-head-expert-placement.md>)).
- The draft chain runs long: acceptance decays with depth (Unsloth reported ~89% / 68% / 48-51% at depth 1 / 2 / 3
  on Qwen4), and in q38x six steps were slower than five.

## Results

| project | hardware, model | conditions | result |
|---|---|---|---|
| pocket-engine | RTX 5090, Qwen3.5-9B | load test | 1 request 85 -> 152 tok/s; 16 in flight 917 -> 1,274 |
| pocket-engine | H100, Qwen3.5-9B, 2 drafts | vs vLLM MTP | 1 stream 293 vs vLLM 253 (plain 150); 64 in flight 4,155 vs 2,882; acceptance ~62-63%, same as vLLM |
| pocket-engine | H100, Qwen3.8-27B | 1 stream | 111 vs vLLM 100 tok/s |
| pocket-engine | MI325X, Qwen3.8-27B, --mtp 3 | 1 stream | 74 -> 168 tok/s |
| pocket-engine | RTX 5090, 27B UD-Q4_K_XL GGUF | 1 stream | 64 plain, 98 with 1 draft (82% accepted), 112 with 2 (71%) |
| q4x | 2x RTX 3090, Qwen4-35B-A3B | M=5 graph | 152.0 / 147.6 tok/s, 15.0 ms/step after the KV-ingest fix (before: broken, eager only) |
| q4x | same, Q8 baseline bench | vs other drafters | MTP 3.12 tokens/step (87/164); prompt lookup 1.98 (q4x's later speed waves were built around the DFlash2 drafter) |
| qfnx | 2x RTX 3090, Qwen3.8-Flash-Next | teacher-forced / live | MTP-1 acceptance 89.16%; MTP-4 3.15-3.43 tokens/step; 118.8 tok/s in the 64-token profile (v3); live median 133.88 vs Strata 82.97 |
| q38x | 2x RTX 3090 230 W, Twin-Turbo-709 | q38x bench pp=2048 | 43.4 -> 113.2 tok/s at 3.59 accepted/step (MTP-5); vanilla 27B 120.8 at 3.81/step; first MTP-1 K=4 pass 3.31/step; 5 draft passes add ~6-8 ms to a 23.1 ms step |
| q38x | same, serve log | 508-token reply | 137.2 tok/s vs 44-47 on short replies; HyperQwen golden profile 77-104 |
| Strata | consumer GPUs, Qwen3.8-Flash-Next | --spec 4 --spec-min-p 0.5 | 2.4-3.2 tokens/pass, answers 1.6-1.8x sooner; `--draft-vocab en` saves ~110 MiB and is 1-2% faster on English |
| Strata (alesha-pro) | 4x RTX 3090 | Russian text | min-p 0.5 vs 0.35 +8-15%; Cyrillic draft vocab acceptance 32% -> 54%, 78-81 -> 94-101 tok/s |

## Tradeoffs and pitfalls

- **Stale MTP KV.** q4x's MTP was broken until it ingested K/V for every prefill and accepted token using the last
  stream row (the `last_stream_row` fix). q38x's long-context throughput loss was traced to the MTP cache holding
  chained approximate states: about 80% of the entries for accepted positions came from the MTP's own output, not
  the backbone's exact hidden. The planned fix is a refresh with the exact backbone hidden (~0.35 ms, estimated
  +5-10% accepted per step).
- **In-place aliasing.** In q38x, `mtp_norm_concat` read `hid_f32` while `residual_add_rmsnorm` overwrote it at
  step 1. Check buffer lifetimes when the draft reads the backbone's final hidden.
- **No reference forward.** HF Transformers 5.27 ignores `mtp.*` weights and has no MTP forward class. qfnx settled
  the norm grouping (whole 10,240 width vs per 2,560 stream) against Strata's implementation and checked that the
  gammas are exactly 1 + the BF16 weight (see [mtp-input-contract-oracle-check](<../methodology/mtp-input-contract-oracle-check.md>)).
- **Draft vocabulary.** A draft head over a token subset (40,960 rows in q38x; per-script subsets in Strata) saves
  VRAM and time but tokens outside it can never be drafted: Strata's default subset keeps CJK, `en` gives CJK
  almost no drafts. Build the subset from the model's own outputs (see [truncated-draft-vocabulary-head](<./truncated-draft-vocabulary-head.md>)).
- **Prompt-lookup interference.** In q38x, coincidental 3-gram lookup hits hijacked the MTP graph and lowered
  throughput on ordinary code (see [hybrid-lookup-plus-model-drafter](<./hybrid-lookup-plus-model-drafter.md>)).
- **State slots.** On hybrid GDN models every verify row needs rollback state; pocket-engine falls back to plain
  decode when spare state slots run out (see [snapshot-recurrent-state-rollback](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>), [replay-ssm-verify-rollback](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)).
- **Greedy is lossless only up to shape.** Verify rows use different GEMM shapes than decode, so greedy output can
  differ from plain decode by rounding (see exact-spec-batch-invariant-verify).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fast Inference from Transformers via Speculative Decoding](<https://arxiv.org/abs/2211.17192>)
- [Accelerating Large Language Model Decoding with Speculative Sampling](<https://arxiv.org/abs/2302.01318>)
- [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>)
- [Accelerating Gemma 4: faster inference with multi-token prediction drafters](<https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [unsloth/Qwen3.8-27B-GGUF](<https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_XL.gguf>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Temperature-matched probabilistic draft sampling](<../sampling/temperature-matched-stochastic-drafting.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [MTP input-contract oracle verification against byte ranges and other packs](<../methodology/mtp-input-contract-oracle-check.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [Fine-tuning or LoRA-aligning the MTP draft head](<./mtp-head-finetuning-and-adapter-alignment.md>)
- [Override the native MTP head with retrained multi-step-rollout weights](<./retrained-mtp-head-override.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)

<!-- END GENERATED REFERENCES -->
