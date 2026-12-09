---
id: position-bucketed-long-context-kl
name: Per-position / long-window KL with domain breakdown and bootstrap CIs
category: methodology
secondary_categories:
  - quant-calibration
summary: Score a quantized engine's KL against full-vocabulary teacher logits per token position,
  aggregated into position buckets and per domain, on long windows and on fresh short cuts of the
  same tokens, so you can tell whether long-context degradation comes from an engine bug, a setting,
  or the low-bit weights themselves.
hardware:
  - 2x RTX 3090 (sm_86)
  - any
hardware_features: []
model_features:
  - reasoning effort control
  - long agentic contexts
  - hybrid linear/sparse attention
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - teacher-mass-masked-kl-buckets
  - reasoning-length-overthinking-metric
  - hesitation-token-logit-penalty
  - sampling-defaults-against-quant-overthinking
  - disjoint-calibration-heldout-corpora
  - teacher-forced-reference-accuracy
  - cross-publisher-eval-scale-normalization
  - golden-reference-kernel-parity-gates
projects:
  - project: dsx
    status: default
    date: 2026-12-03
    result: "Same last 2,047 tokens: agentic KL 1.318 inside the 8K window vs 0.436 as a fresh 2K cut,
      SWE 0.986 vs 0.242; no engine setting removed it; brandonmusic's K2 quant shows the same
      pattern (2.26x / 2.33x) in DeepSeek's reference engine, so the growth is low-bit expert
      quantization"
  - project: q4x
    status: default
    date: 2026-12-03
    result: "Q8 q4x, INT8 KV, 1,023 positions per domain: agentic_tools bucket 64..256 KL 1.1059 vs
      0.08-0.24 elsewhere; math_proof 16..64 0.3775; spikes in mid-range buckets pointed to kernel
      indexing bugs, not context length"
  - project: other:trellismx
    status: default
    date: 2026-11-02
    result: 512 fresh 2,048-token sequences + 128 x 8,192-token windows, per-domain KLD with BCa 95%
      intervals; at 8K the median KLD falls (0.0132 vs 0.0201) but the tail grows; agentic domain
      highest (0.341)
lineage:
  origin: The long-window teacher-logit set, per-domain KLD and bootstrap intervals are brandonmusic's
    (Hugging Face Teacher-Logits dataset and TrellisMX-K2 evaluation). Per-position output, the
    hesitation watch list and the window-vs-fresh-cut comparison with engine-setting ablations are
    dsx's. q4x's position buckets were its own diagnostic.
  credit:
    - brandonmusic
    - the project team
    - dsx Claude sessions
    - q4x Antigravity agents
  confidence: high
  source_urls:
    - https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2
    - https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix
    - https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits
---

## What it does

A single mean KL over a short eval hides two things: where in the context a quant goes wrong, and which kinds of
text it goes wrong on. Users of dsx (the project's DeepSeek-V4.1-Flash engine on 2x3090 with T16 low-bit experts) reported
very long reasoning and degraded agentic sessions. Three explanations were open: an engine bug that accumulates
with context, an engine setting (deferral, FP8 Engram, the LoRA overlay), or the low-bit weights. Per-position KL
against full-vocabulary teacher logits, bucketed by position and split by domain, on long windows and on fresh short
cuts of the very same tokens, separates them: an engine bug shows up the same way in every domain and moves when a
setting changes; quantization damage tracks the domain and reproduces in another engine running another low-bit quant.

## How it works

**Teacher data.** brandonmusic's Hugging Face dataset holds full-vocabulary logits from DeepSeek's reference
implementation of the FP8 checkpoint: 128 windows of 8,192 tokens plus 512 fresh 2,048-token sequences, where some
cuts are the last 2K tokens of a window (dsx's README: cut C = 4w + 3 for window w). A window is 4.24 GB of logits and
a cut 1.06 GB. dsx's `convert.py` keeps the teacher's top 256 log-probs per position.

**Per-position eval.** `dsx eval --per-pos FILE --watch IDS` writes, for every position: NLL, KL against the teacher,
top-1 agreement, and the probability mass on a watch list of token ids (the server's 52 hesitation tokens such as
"Wait", "But", "Alternatively"). Run teacher-forced decode at the serving settings, e.g.

```bash
DSX_DEFER=3 DSX_ENGRAM_FP8=1 DSX_TIER=0 dsx eval --model T16.gguf --eval t8k/win --seqs 4 --len 8192 \
  --decode --per-pos t8k/win.pp --watch t8k/win/hes_ids.i32
```

then the same on `t8k/cut` with `--len 2048`, and `analyze.py` aggregates by position range and domain.

**Comparisons that discriminate.**

1. Same tokens, two contexts: KL on the last 2,047 tokens inside the 8K window vs on the fresh 2K cut. Growth means
   the long context itself hurts.
2. Ablate engine settings one at a time on the worst window (prefill instead of decode, deferral off, FP8 Engram off,
   official Engram tables, no LoRA overlay). If none removes the growth, it is not those settings.
3. Compare with another quant scored in another engine (brandonmusic's 2-bit K2 in DeepSeek's reference engine).
   The same per-window pattern at a scaled level means the cause is low-bit quantization, not the engine.
4. Watch-list mass: compare the quant's probability on hesitation tokens with the teacher's, overall and at
   positions where the teacher itself is likely to hesitate.

**Position buckets for kernel bugs (q4x).** q4x's `q4x-verify kl` accumulates KL into five buckets (positions 0..16,
16..64, 64..256, 256..512, 512+) per domain against its teacher fixture. A spike in one middle bucket for one domain,
with clean neighbours, points at an indexing or state bug that a specific context triggers, not at a smooth
context-length effect.

**Interval estimates (brandonmusic).** Per-domain mean KLD with BCa bootstrap 95% intervals, teacher-vs-itself checks
that must read zero, a bit-identical canary window, and eval windows that share at most 5% with calibration data
(as reported by dsx's research subagents from the model cards).

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash runs long reasoning and agent sessions, and dsx serves it with ~1.5-2.5 bpw experts, sparse
attention and compressed KV, all of which can behave differently at 8K than at 2K. Short-cut evals (the usual 2K
teacher set) cannot see that. Qwen4-35B-A3B in q4x mixes Gated DeltaNet recurrence with sparse attention whose
indexer switches from dense to top-512 blocks past 2,048 tokens, so position-dependent bugs are plausible and buckets
locate them.

## Results

**dsx, four windows at serving settings** (deferral rank 3, FP8 Engram projections, looped LoRA overlay; KL vs FP8,
NLL in parentheses):

| Window | 0-1K | 1-2K | 2-4K | 4-6K | 6-8K |
|---|---|---|---|---|---|
| math 31 (thinking) | 0.372 (1.69) | 0.047 (0.57) | 0.123 (0.55) | 0.029 (0.48) | 0.034 (0.56) |
| math 32 (thinking) | 0.369 (1.55) | 0.032 (0.31) | 0.020 (0.27) | 0.085 (0.86) | 0.105 (0.80) |
| agentic 0 (web search) | 0.445 (2.51) | 1.133 (4.55) | 1.404 (5.23) | 1.162 (4.50) | 1.318 (5.34) |
| SWE agent 22 | 0.153 (0.52) | 0.208 (0.92) | 0.541 (1.36) | 0.956 (2.27) | 0.986 (1.86) |

On the same last 2,047 tokens dsx's KL is 1.318 inside the agentic window and 0.436 in the fresh cut; SWE 0.986 vs
0.242. Ablations on agentic window 0 (whole-window KL): serving settings 1.168; prefill instead of decode 1.166;
deferral off 1.321; FP8 Engram off 1.164; official FP8 Engram tables 1.178; no looped LoRA overlay 0.916. None removed
the growth. brandonmusic's K2 in DeepSeek's reference engine: agentic window 0 0.802 vs 0.305 on its last 2K cut, SWE
22 0.469 vs 0.248; over all 128 windows K2's agentic windows run 2.26x and SWE 2.33x their fresh cuts, math 1.00x,
most other domains below 1. dsx follows the same pattern at about 1.4x K2's KL, consistent with T16's lower bit width.
Conclusion: the long-agentic growth comes from low-bit expert quantization, not the dsx engine.

Hesitation: the 52 hesitation tokens get 0.0072 of dsx's probability on average vs 0.0075 from FP8; at the 163
positions where FP8 is more than 50% likely to hesitate, dsx gives 0.72 vs FP8's 0.80. The quant does not add
hesitation, and long reasoning is the model's own (hosted FP8 thinks as long). This also explained why
`--hesitation-penalty` mostly made the model rephrase: it pushes away from FP8, not toward it. The looped LoRA overlay
lowers NLL on web text but moves agentic window 0 0.25 nats further from FP8 (it was trained on code-heavy math).

**q4x (Qwen4-35B-A3B Q8 build, INT8 KV, expert-split on 2x3090, 1,023 positions per domain):**

| Domain | Mean KL | 0..16 | 16..64 | 64..256 | 256..512 | 512+ |
|---|---:|---:|---:|---:|---:|---:|
| code_rust | 0.2339 | 0.1283 | 0.1078 | 0.1821 | 0.2496 | 0.2606 |
| agentic_tools | 0.3895 | 0.1379 | 0.0785 | 1.1059 | 0.2277 | 0.2385 |
| math_proof | 0.0827 | 0.0764 | 0.3775 | 0.2190 | 0.0431 | 0.0237 |
| factual_recall | 0.0146 | 0.0224 | 0.0173 | 0.0194 | 0.0185 | 0.0104 |
| code_python | 0.2544 | 0.1885 | 0.1452 | 0.3350 | 0.1876 | 0.2699 |
| long_qsa_2304 (2,303 positions) | 0.0178 | 0.0104 | 0.0442 | 0.0236 | 0.0206 | 0.0161 |

The agent read the isolated mid-range spikes (agentic 64..256, math 16..64) as layout or indexing errors rather than a
context-length effect and went looking in the recurrence and normalization kernels. An FP16-KV run to rule out the
INT8 KV cache was started and cancelled; the sources read do not record the final fix.

**brandonmusic's TrellisMX-K2 evaluation** (reported from the model card by dsx research subagents): at 8,192 tokens the
median KLD falls (0.0132 vs 0.0201 at 2K) but the tail grows; agentic is the highest domain (0.341) and long-context
transduction the lowest (0.020). The dataset gave dsx an eval its T16 gains were not tuned on (T16's output gains had
been tuned on the Lucebox eval). The same research pass also noted other published-quant ideas to try on T16:
sequential calibration (Maya-XS), per-row output gains fit on activations (JANGHT), and re-measuring Unsloth's
2026-10-28 "Better versions" uploads; those belong to the calibration pages, not this method.

## Tradeoffs and pitfalls

- Size: one 8K window is 4.24 GB of logits; keep only the teacher's top-k (dsx keeps 256) and treat KL as top-k KL.
- Compare like with like. Window-vs-cut on the same tokens isolates context; window-vs-different-text does not.
- Per-domain behavior differs in sign: math windows are flat or improve with context while agentic and SWE grow, so
  an all-domain mean can show nothing.
- Logit penalties chosen from watch-list mass can backfire: `--hesitation-penalty` moved the model away from the
  teacher.
- Free-running decode diverges into different text and is not a fair quality A/B; use teacher-forced decode.
- Naming trap: qfnx has a metric called `kl_bucketed` (crates/qfnx-core/src/teacher.rs), which is the top-k KL plus one
  "everything else" tail bucket, a lower bound on the full KL. It is a vocabulary bucket, not a position bucket. A
  harvest record filed it here; it belongs with [teacher-mass-masked-kl-buckets](<./teacher-mass-masked-kl-buckets.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2](<https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2>)
- [brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix](<https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1017-TrellisMX-K2-Mix>)
- [brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits](<https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<./teacher-mass-masked-kl-buckets.md>)
- [Reasoning length (overthinking) as a quant quality metric](<./reasoning-length-overthinking-metric.md>)
- [Hesitation-token logit penalty inside the reasoning block](<../sampling/hesitation-token-logit-penalty.md>)
- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<../sampling/sampling-defaults-against-quant-overthinking.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<../quant-calibration/disjoint-calibration-heldout-corpora.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Cross-score published quants on one eval scale](<./cross-publisher-eval-scale-normalization.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)

<!-- END GENERATED REFERENCES -->
