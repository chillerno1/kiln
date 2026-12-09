---
id: teacher-mass-masked-kl-buckets
name: Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)
category: methodology
secondary_categories:
  - quant-calibration
summary: "Report teacher-logit KL separately on text where the teacher is confident (teacher top-256
  mass > 0.995: prose, long context, assistant spans) because chat-templated system/user prompt
  tokens were loss-masked in post-training, have chaotic high-entropy teachers, and dominate the
  all-positions mean enough to misrank quants."
hardware:
  - any; measured on 2x RTX 3090 (the test machine)
hardware_features: []
model_features:
  - post-training loss masking of system/user chat-template tokens
  - per-layer n-gram embedding (PLE) with sqrt(|gate|) gate at layer 1
models:
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - rco-riemannian-bit-allocation-teacher-kl
  - noise-injection-error-probes
  - noise-injection-kl-sensitivity-bit-allocation
  - position-bucketed-long-context-kl
  - hyper-connection-q8-weight-only
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: profile_a_q8 Prose+Long KL 0.01637 vs All-6 0.13258; qwen4-best 0.01941 vs 0.14785 (live
      0.02049 vs 0.14987); All-6 ranked BF16-dense/Q8-experts worse than all-Q8 (0.14077 vs 0.13258)
      while Prose+Long ranked it better (0.01405 vs 0.01637)
lineage:
  origin: "Original to q4x: the orchestrator flagged a KL spike on code and tool sequences even under
    Q8_0, and the quant-lab agent root-caused it to loss-masked chat-template tokens (no outside
    source cited in repo or transcripts)."
  credit:
    - the project team
    - q4x orchestrator and quant-lab agents (Antigravity swarm)
    - probe-teacher agent (fixture)
  confidence: high
  source_urls: []
---

## What it does

The q4x teacher fixture (`teacher_eval.bin`, 6 sequences, 7,418 scored positions) mixes plain text with
chat-templated conversations. On the chat-templated sequences even a near-lossless Q8_0 build showed KL 0.20-0.37,
ten to twenty times the KL on prose. The cause was not quantization. Qwen4's post-training masks the loss on the
`<|im_start|>system` and `<|im_start|>user` prompt tokens, so the model was never trained to predict those positions;
its distribution there is high-entropy and very sensitive to any perturbation. Averaged over all positions, those
tokens swamp the signal from the positions that matter. The fix is to report two numbers: "All-6" over every
position, and "Prose+Long" over the text where the teacher is confident (mean teacher top-256 mass > 0.995).

## How it works

**Measure the teacher's confidence.** For each position the offline scorer (`quant/qwen4_stream.py`) records the
teacher's top-256 mass, `sum(exp(teacher_topk_logprobs))`, alongside KL, top-1 and NLL, and averages it per
sequence. On the BF16 sanity run:

| Sequence | Positions | Teacher top-256 mass | Teacher NLL |
|---|---|---|---|
| code_rust | 1,023 | 0.902 | 0.495 |
| agentic_tools | 1,023 | 0.890 | 0.711 |
| math_proof | 1,023 | 0.962 | 0.396 |
| factual_recall | 1,023 | 0.996 | 0.329 |
| code_python | 1,023 | 0.918 | 0.502 |
| long_qsa_2304 | 2,303 | 0.995 | 0.289 |

Inside the chat-templated sequences, the masked prefix (positions 0 to about 256) has mean mass 0.655 (minimum 0.047),
while assistant spans (`<think>...</think><tool_call>`) sit at 0.996. Perplexity on the stripped code and tool
segments read 29-90 against 2.52-3.06 on prose.

**Confirm with a noise probe.** A 1e-4 Gaussian perturbation on layer 0's `down_proj` alone gave KL 0.313 on
`agentic_tools` but 0.0139 on `factual_recall`, while perturbing only layer 39 (`q8_only_L39`) gave KL 0.00033 /
99.58% top-1. Early-position error is amplified by layer 1's `sqrt(|gate|)` PLE gate (about 35x, per the Pareto
report), and the masked tokens sit exactly at the early positions.

**Two buckets.** q4x reports both columns everywhere (README, `PARETO_REPORT.md`, `QUANTIZATION.md`):

- *All-6:* position-weighted mean KL over all 7,418 positions, masked prompts included;
- *Prose+Long (mass > 0.995):* position-weighted mean over the sequences whose mean teacher mass exceeds 0.995,
  which are `factual_recall` and `long_qsa_2304` (3,326 positions). Recomputing from `ablation_pareto.json`'s
  `per_seq` entries reproduces the published Prose+Long values exactly, so in this version the bucket is selected per
  sequence, not per position.

**Filter calibration the same way.** The RCO bit-allocation calibration was redone on positions with mass >= 0.99.

## Why it fits the hardware and the model

Two model properties make the effect large on Qwen4-35B-A3B: chat-template loss masking (common to instruction-tuned
models, so expect it on any chat-templated eval set) and the PLE gate at layer 1, which amplifies small early
perturbations. A model without the amplifying gate would show a smaller but still real effect, since a high-entropy
teacher gives large KL for small logit changes. The technique is free: it reuses the stored top-k log-probs.

## Results

From `quant/ablation_pareto.json` and `PARETO_REPORT.md` (q4x, 2026-12-03):

| Config | All-6 KL | Prose+Long KL |
|---|---|---|
| dense_q8_all (BF16 experts) | 0.13143 | 0.01606 |
| dense_q8_with_ab (in_proj_a/b Q8_0) | 0.13546 | 0.01488 |
| profile_a_bf16dense_q8exp | 0.14077 | 0.01405 |
| profile_a_q8 (qwen4-q8.q4x) | 0.13258 | 0.01637 |
| trellis_backhalf_int5.2 (qwen4-best) | 0.14785 | 0.01941 |
| trellis_5.0 | 0.15704 | 0.02017 |
| gptq_had_int4 | 0.22385 | 0.04324 |
| qwen4-best live in q4x-cuda (kv=int8) | 0.14987 | 0.02049 |
| qwen4-best live (kv=nvfp4) | 0.19481 | 0.02431 |

The two columns disagree on order. All-6 ranks BF16 dense + Q8 experts (0.14077) below all-Q8 (0.13258), which cannot
be a real quality ordering since the first build has strictly more precision; Prose+Long ranks it above (0.01405 vs
0.01637). On the masked sequences, per-sequence KL for the same configs moves by 0.02-0.07 in directions unrelated to
precision (agentic_tools 0.355 for dense_q8_all, 0.374 for profile_a_q8, 0.370 for the BF16-dense build).

The first ablation printout in the transcript gave profile_a_q8 Prose+Long 0.01589 (All-6 0.13258, top-1 92.42%);
the published table reads 0.01637 for the same config, so quote the published value. On the confident bucket small
dense changes become visible: `lm_head` in Q8_0 instead of BF16 measured a 0.00001 KL delta while halving head
bandwidth, and keeping `in_proj_a/b` and the hyper-connections in BF16 was worth -0.004 / -0.0026 All-6 KL.

Against Unsloth's published Qwen4-35B-A3B GGUFs, the Prose+Long scale gave qwen4-best (24.51 GB) KL 0.01941 vs
UD-Q6_K_XL's 0.0247 at 30.45 GB and UD-Q4_K_XL's 0.0375 at 24.72 GB.

## Tradeoffs and pitfalls

- Unfiltered masked positions poisoned the first RCO calibration: evaluating teacher KL on `all_tseqs[:3]`
  (including `agentic_tools`) produced a fake ~17x front-heavy sensitivity gradient (L00-L14 vs L30-L39), which
  starved L30-L39 down to 3-4 bpw to pay for 6 bpw early. Filtering to mass >= 0.99 fixed the profile; the resulting
  `qwen4-rco-iso52` then beat qwen4-best offline (All-6 0.1236 vs 0.1298) and still degraded live agentic coding, so
  the bucket fixes the metric, not the need for live task tests.
- Per-sequence selection with only two qualifying sequences gives a small sample (3,326 positions); a per-position
  mask on teacher mass, or a loss-mask derived from the chat template, would keep the assistant spans of the chat
  sequences too.
- Two KL numbers confuse readers: the project team later asked whether quality had degraded with every perf wave when the All-6
  number moved. Say which bucket a gate uses.
- Gotcha in q4x: the offline PyTorch scorer (`qwen4_stream.py`) divides each position's truncated KL by the teacher's
  top-256 mass, while the live Rust scorer (`crates/q4x-server/src/eval.rs`) does not. At mass ~0.996 the difference is
  negligible, but at the masked positions (mass 0.655) the two estimators differ by about 1.5x, so ref-vs-live All-6
  gaps are partly estimator differences. Compare ref and live on Prose+Long. (Observed in the code while writing this
  page; not discussed in the q4x docs.)
- qfnx's fixture (49 held-out sequences, mean teacher mass 0.9926) was built without masked chat prefixes and writes
  `teacher_mass` per row in its TSV, so the same bucketing can be done per position there.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [Noise/error injection probes for KL resolution and error character](<./noise-injection-error-probes.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<../quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA](<../quant-weights/hyper-connection-q8-weight-only.md>)

<!-- END GENERATED REFERENCES -->
