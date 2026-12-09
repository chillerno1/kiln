---
id: server-side-eval-endpoints
name: Server-side KL eval, metrics and short-read endpoints
category: methodology
secondary_categories:
  - serving-system
summary: Build the teacher-KL quality eval, per-tier expert telemetry (/metrics, /health) and a
  short-prompt fast path into the serving binary itself, so quality numbers, placement hit rates and
  TTFT all come from the exact engine configuration that serves traffic.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K (the test machine)
  - RTX 5090 (sm_120) for local tests
hardware_features:
  - CUDA graphs (batched verify steps of 16)
model_features:
  - MoE routed experts placed on three tiers (GPU0, GPU1, CPU)
  - MTP head
models:
  - Qwen3.8-Flash-Next (177B)
bottleneck: other
related:
  - teacher-logit-kl-quality-gate
  - teacher-mass-masked-kl-buckets
  - speculation-on-off-governor
  - position-bucketed-long-context-kl
  - lazy-prompt-decode
  - env-toggled-per-phase-engine-profiler
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "eval over 49 sequences (21,115 tokens) vs the BF16 teacher: q8 KV KL 0.00849, top-1 98.56%;
      live 21-request suite: median TTFT 0.492 s vs Strata 1.216 s; /metrics tier split GPU1 67.3% /
      GPU0 27.3% / CPU 5.4% exposed the speculative-fallback bug"
lineage:
  origin: Short-read path borrowed from Basalt's --short-read (prompts of <= 64 tokens through decode
    windows), by jesdga95; the in-binary KL eval and tier metrics are original to qfnx, reusing the
    Q4XTEVAL teacher fixture format from the project's q4x engine
  credit:
    - jesdga95 (Basalt)
    - the project team
    - qfnx Claude sessions
  confidence: medium
  source_urls:
    - https://github.com/jesdga95/basalt
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
    - https://x.com/k375u/status/2123778158914949446
---

## What it does

qfnx is the project's Rust + CUDA + CPU hybrid engine for the 177B Qwen3.8-Flash-Next MoE on the 2x RTX 3090 box (the test machine).
Its server binary carries three things that are usually separate tools:

- **`qfnx eval`**, a teacher-forced quality run against a BF16 teacher fixture, using the same `EngineArgs` (KV dtype,
  expert placement, context) as `qfnx serve`;
- **`/metrics`** (Prometheus text) and **`/health`** (JSON) with engine telemetry: expert evaluations and hit ratio per
  placement tier, adaptive-cache swaps, MTP drafting and acceptance;
- a **short-read** prefill path for prompts of at most 64 tokens.

The point is that the numbers used to judge a change (KL, where experts were served from, TTFT) come from the
serving engine with its production flags, not from a separate harness that may drift from it.

## How it works

**KL eval.** `qfnx eval --teacher teacher_eval_qfn.bin [--limit N] [--per-pos file.tsv] [--json-out ...]` reads a
`Q4XTEVAL` v1 fixture (the teacher-logit format from the q4x engine, read by `qfnx_core::teacher`). For each sequence
the first L-1 tokens go through `InferenceEngine::eval_logits_cb`; row t's full-vocabulary logits are scored against
the teacher's stored top-k for token t+1. It reports:

- `kl_topk`: KL(teacher || model) restricted to the teacher's top-k support, printed next to `teacher_mass`, the
  probability that support holds. It is not the full KL.
- `kl_bucketed`: the same plus one tail bucket for the remaining mass; a lower bound on the full KL.
- top-1 agreement, teacher top-1 inside the model's top-5, NLL, and per-position rows in the TSV.
- MTP acceptance from the engine's `spec_drafted` / `spec_accepted_draft` counter deltas over the run (null if the
  engine drafted nothing).

**Metrics.** `metrics.rs` builds `/metrics` from the engine's last stats: `qfnx_expert_evaluations_total{tier=gpu0|gpu1|cpu}`
(routed-expert evaluations, token x expert) and `qfnx_expert_hit_ratio{tier}`, plus adaptive-cache swaps and MTP
counters; `/health` returns status, model, queue and the same telemetry as JSON.

**Short read.** In `QfnEngine::prefill`, a text prompt with `tokens.len() <= short_read_max` (default 64) skips
chunked prefill. It runs as batched verify steps of `MAXT` = 16 tokens (already captured as CUDA graphs), computes
logits only for the last token, and is accounted as prefill. Longer prompts and prompts with images go through
`prefill_chunks`. A unit test compares all-decode, short-read and chunked prefill over the same 24 tokens, and the
speculative-greedy test runs with both a short-read prompt and a chunked one.

## Why it fits the hardware and the model

On the test machine the experts live on three tiers (GPU1's spare VRAM, a GPU0 cache, CPU RAM), so speed depends on which tier
serves each pick; without per-tier counters a slowdown looks like a kernel problem when it is a placement problem.
Short prompts are common in chat turns: chunked prefill pays setup per chunk, while the verify path already exists as
graphs for 16 tokens at a time, so a <= 64-token prompt costs at most four graph replays.

## Results

All numbers from the 2026-12-08 qfnx session on the test machine (2x RTX 3090), measured against Strata, the comparison engine.

| Measurement | Result |
|---|---|
| `qfnx eval`, 49 sequences, 21,115 tokens, q8 KV | KL 0.00849, top-1 98.56%, teacher top-1 in model top-5 99.99%, MTP-1 acceptance 89.10% |
| same, nvfp4 KV | KL 0.01209, top-1 98.34%, MTP-1 88.50% (q8 stayed the default) |
| v2, int8 GPU experts, q8 KV | KL 0.00783 |
| live 21-request suite TTFT (median) | 0.492-0.496 s vs Strata 1.216 s |
| tier split from the server telemetry | GPU1 67.3%, GPU0 27.3%, CPU 5.4% |

The telemetry found a server-side bug in the first live run: the speculation governor (`spec_policy`) had paused MTP
for 67% of tokens (1,172 speculative steps covering 4,023 of 12,095 generated tokens) because it averaged per-step
ms/token. With the governor forced on (`--no-spec-fallback`) median decode rose from 69.97 to 96.19 tok/s against
Strata's 82.97. The final v2 run reported 142.95 tok/s engine decode; note that this is an engine-mean figure while
Strata's 82.97 is a median, so the two are not the same statistic. The TTFT gain is whole-engine and was not
isolated to the short-read path.

## Tradeoffs and pitfalls

- `kl_topk` is not the full KL; always read it with `teacher_mass` and `kl_bucketed`, which bound it from below.
- MTP acceptance in the eval is only meaningful if the engine drafts during the teacher-forced pass; the field is
  null otherwise.
- The eval shares the serving binary, so it competes for the GPUs and the CPU expert tier with a live server: on the test machine
  the session was told never to run it (or the sync-build script) while `qfnx serve` was live on :8092.
- Short-read counts its work as prefill and restores the decode counters, so decode tok/s stays clean; any new fast
  path needs the same accounting or the metrics lie.
- Images bypass short-read; a short prompt with an image still goes through chunked prefill.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [jesdga95/basalt](<https://github.com/jesdga95/basalt>) — [Citation 1](<https://github.com/jesdga95/basalt>), [Citation 2](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)
- [Post by @k375u](<https://x.com/k375u/status/2123778158914949446>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<./teacher-mass-masked-kl-buckets.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<../speculative/speculation-on-off-governor.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Lazy decode of the prompt text for text-only chat requests](<../serving-system/lazy-prompt-decode.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)

<!-- END GENERATED REFERENCES -->
