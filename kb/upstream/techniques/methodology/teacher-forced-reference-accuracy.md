---
id: teacher-forced-reference-accuracy
name: Teacher-forced accuracy against a reference implementation
category: methodology
secondary_categories:
  - numerics
summary: Replay one fixed prompt + continuation through both the engine and a reference
  (Transformers BF16, or the stock server) and compare the top-1 pick and log-probabilities at every
  position, with ties and A/A noise bands made explicit, instead of comparing generated text that
  diverges after the first harmless flip.
hardware:
  - RTX 5090 (sm_120a)
  - H100 SXM (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - 8x H200 (Muse serving)
hardware_features: []
model_features:
  - Gated DeltaNet recurrent state
  - vision inputs
  - LoRA adapters
  - FP8 KV cache
  - speculative tree verify
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: quality
related:
  - batch-invariance-score-test
  - adapter-overlay-reference-parity
  - teacher-logit-kl-quality-gate
  - teacher-forced-ab-decode-timing
  - golden-reference-kernel-parity-gates
  - deterministic-fixed-order-reductions
  - exact-spec-batch-invariant-verify
  - aa-calibrated-keep-rule
  - early-eot-output-gate
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "bf16 vs Transformers: 0.8B 213/222 (all misses within one bf16 step), 9B 219/220 median
      0.0003, 27B 211/213; images 62/62 to 91/91 per model (0.8B 85/87); MI325X 9B 219/220"
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: "Qwen3.5-2B, 5 prompts, 217 positions: 214 (5090 eager / graph / 64-token chunks), 215
      (H100); median 0.0014-0.0016, p95 0.042-0.045; every miss an exact tie. Engine moved to
      pocket-engine"
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: "70 conversations, 910 requests, 200,200 positions per arm: AF agreement 0.96733 / NLL
      0.19326 vs Form A 0.96589 / 0.19923; Form A2 killed at -0.0039 vs a 0.0019 A/A allowance"
lineage:
  origin: "Original to the project's engines: pocket-engine (and its predecessor switchyard-cuda)
    built it during bring-up on 2026-10-12; the Muse serving team built the stock70 lossless pair in
    Nov 2026. Hugging Face Transformers is the reference implementation; no outside source for the
    method is cited in commits or notes."
  credit:
    - project contributors (pocket-engine / switchyard sessions)
    - Muse serving team (Claude and Codex devs, Supervisor)
    - Hugging Face Transformers and PEFT (reference implementations)
  confidence: high
  source_urls: []
---

## What it does

Comparing an engine's greedy output with a reference's greedy output is a poor accuracy test. The first time two
near-equal logits round the other way, the texts diverge and every later position compares different contexts, so a
harmless tie looks like a failure and a real numeric bug can hide behind the noise. Teacher forcing fixes the
context: both implementations score the same token sequence, position by position, and the test compares their
predictions at each position. The report is top-1 agreement plus the distribution (median, p95) of the log-prob
difference on the reference's pick, with ties separated from real misses. The same comparison works against an
external reference (Transformers in BF16) or against the stock serving stack (stock SGLang for Muse).

## How it works

**Reference generation.** `scripts/accuracy.py reference MODEL_DIR OUT [N]` runs Transformers in BF16, generates a
greedy continuation for each prompt and records the top-5 log-probabilities at every position (prompt + forced
continuation are saved as a pairs file). `long` does the same over ~3,300-token prompts drawn from all the repo's docs,
so most of the context comes from the KV cache. With `--adapter`, the PEFT adapter runs unmerged
(`y += scale * (x A^T) B^T` in f32, as PEFT and vLLM run it); merging it into BF16 weights would round every touched
weight again.

**Engine scoring.** `pocket-engine score` (earlier `switchyard-cuda score`) feeds the same tokens through the engine:
prompt as prefill, continuation as decode steps, so prefill, decode, CUDA graph replay and chunked prefill are each
exercised. switchyard ran eager steps, graph decode and 64-token prompt chunks as separate arms.

**Comparison with ties.** `compare` (and `agree()` in `tests/gpu.rs`, which runs on every test run) walks positions:

```rust
const TIE_GAP: f32 = 0.126;            // one bf16 step in log-prob
let tied = r.top[0].1 - r.top[1].1 <= TIE_GAP;
assert!(tied || r.argmax == g.argmax); // a miss is allowed only at a reference near-tie
diffs.push((our_logprob_of(r.argmax) - r.top[0].1).abs());
// return the median of diffs; tests also bound p95
```

A miss counts as a tie when the reference's own top two are within one BF16 rounding step. Quantized formats are
scored against the same BF16 reference, so each row shows the format's own error. A separate check scores prefix-cache
snapshots taken mid-step (the tested revision).

**Against stock, with an A/A band (Muse serving, "stock70" / lossless pair).** The Muse challenge required a
speculative-decoding build to be lossless relative to stock SGLang on 8x H200. Its fused verify attention adds split
partials with atomics in arrival order, so two passes of the same build diverge at tokens 5-44 and pass-to-pass token
identity can never be a gate. The bar itself came from the challenge judge: outputs must agree with stock nearly as
well as stock agrees with itself, with official bounds of first-turn agreement >= 0.85, later turns >= 0.92, matching
prefix >= 0.05, prefill top-1 >= 0.62, prefill KL <= 0.11, decode KL <= 0.035 and NLL rise <= 0.07. Instead stock teacher-forces each build's own outputs over 70 conversations (910
requests, about 200,200 positions per arm) and reports agreement (stock's true argmax equals the build's token) and
stock NLL. The acceptance band comes from an even/odd split-half A/A of the incumbent against itself: out if
agreement < incumbent - 0.001898 or NLL > incumbent + 0.014814, or if a damaged case's first end-of-turn is not
stock's top-1 with a gap > 1.59 logits, or a case is unscored.

## Why it fits the hardware and the model

The same scorer ran unchanged on NVIDIA (sm_90a, sm_100a, sm_120a) and AMD (gfx942), so a port's numerics are
checked against one reference. Qwen3.5 / 3.8 are hybrid models with Gated DeltaNet recurrent state; their state
precision (BF16 vs f32) and FP8 KV are exactly the changes where a few ULPs matter and greedy text would diverge. For
Muse, non-deterministic atomics in the fused attention made a statistical, teacher-forced gate the only workable
definition of lossless.

## Results

pocket-engine, BF16 vs Transformers BF16 (`docs/accuracy.md`):

| Model | Top-1 agreement | Median, p95 log-prob diff |
|---|---|---|
| Qwen3.5-0.8B | 213 of 222 (all misses within one bf16 step) | 0.0032, 0.056 |
| Qwen3.5-2B | 214 of 217 | 0.0015, 0.043 |
| Qwen3.5-4B | 209 of 210 | 0.0004, 0.032 |
| Qwen3.5-9B | 219 of 220 | 0.0003, 0.032 |
| Qwen3.8-27B | 211 of 213 | 0.0004, 0.035 |

Other rows from the same harness: images 85/87 (0.8B), 87/87 (2B), 62/62 (4B), 85/85 (9B), 91/91 (27B); MI325X 9B 219/220 and 27B 213/213 in BF16.
Formats against the BF16 reference: 9B `--fp8` 213/220 (0.0011, 0.16); 27B Q4_K_M GGUF 207/213 (0.0018, 0.18);
27B NVFP4 as MXFP4 197/213 (0.0053, 0.42); 0.8B Q4_K_M 199/222 (0.039, 0.58). Long prompts with FP8 KV: 9B 281/288
vs 284/288 BF16 KV. BF16 recurrent state vs f32: 9B 1,291 of 1,293 both, so BF16 state became the default.

switchyard-cuda (Qwen3.5-2B, 217 positions): 214 on the 5090 in eager, graph and chunked modes, 215 on H100; every
disagreement at a position where the reference's top two are exactly equal.

Muse serving (Nov 16-17 2026): AF passed with agreement 0.96733 / NLL 0.19326 against Form A's 0.96589 / 0.19923;
the claude-w1 tree pair read 0.966314 vs 0.966100 (NLL 0.1963 vs 0.1985), clean. Form A2 (Form A plus a tree mask in next5l's FLAT full-attention layout) read 0.962652 against the incumbent's
0.966553, 0.0039 below it against a 0.0019 allowance, and was killed despite passing NLL and having better walls; A1's repaired tree8 failed both
stock70 bars.

## Tradeoffs and pitfalls

- A rounding change that looks harmless can double the median error; the pocket-engine record notes that replacing a
  divide with `rsqrt` in q/k normalization moved the median 0.0054 -> 0.011 and the metric caught it (from the session
  record; not re-verified in the repo).
- 200-odd positions per model resolve medians and gross bugs, not tail behaviour; long prompts and FP8 KV needed their
  own 3,300-token set.
- Merged-adapter references are wrong references: merging rounds the BF16 weights again and moves a strong adapter's
  reference more than the engine differs from it.
- Exactly tied reference logits can be picked either way; the tie rule must use the reference's gap, not the engine's.
- For non-deterministic builds, the A/A band must come from the incumbent's own split-half variation; a fixed
  threshold either passes regressions or fails noise.
- Early end-of-turn ("damaged" answers) needs a separate check: test whether stock's own top-1 at that position is
  also end-of-turn.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<./adapter-overlay-reference-parity.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Per-request early-EOT output gate vs stock](<./early-eot-output-gate.md>)

<!-- END GENERATED REFERENCES -->
