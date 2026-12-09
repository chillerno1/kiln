---
id: agent-coding-gauntlet-e2e
name: Agentic coding gauntlet as the end-to-end engine gate
category: methodology
secondary_categories:
  - speculative
summary: Run real coding agents (the Pi agent) on fixed tasks against the engine with the model
  card's sampling settings, record exact requests and per-task throughput, and promote a quant or
  decoding change only if it wins live; real multi-turn agent traffic also exposes
  speculative-decoding and sampler bugs that short benchmarks and teacher-forced KL miss.
hardware:
  - 2x RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - AMD MI325X (gfx942)
hardware_features:
  - CUDA graphs
model_features:
  - DFlash2 block drafter with 2
  - 048-slot KV ring
  - device-side adaptive verify length (VL1)
  - reasoning/thinking modes
  - tool calling
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
  - Nanbeige4.3-33B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - rco-riemannian-bit-allocation-teacher-kl
  - runtime-control-vector-steering
  - dflash-block-diffusion-drafter
  - cost-model-per-step-draft-length
  - prompt-lookup-ngram-drafting
  - higher-bpw-vs-faster-lowbpw-matched-comparison
  - head-to-head-baseline-engines
  - reasoning-length-overthinking-metric
  - speculative-benchmark-normalization
  - fair-cross-engine-benchmark-config
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "Pi cube task: RCO quant 79.7 s with broken geometry vs control 37.4 s first-try on the same
      binary; DFlash2 ring fix found from gauntlet profiling took cube Turn 1 from 151.2 to 328.9
      tok/s"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "21-request suite vs Strata 0.1.44.1 IQ3_S: median decode 133.88 vs 82.97 tok/s, TTFT 0.351
      vs 1.216 s; Pi cube live 155-162 tok/s median"
  - project: dsx
    status: default
    date: 2026-10-25
    result: gauntlet made the primary quality and performance gate on MI325X; KL and numerical checks
      diagnostic only
  - project: volta
    status: default
    date: 2026-10-25
    result: "2x3090 the test machine 07-snake: 2.5 min, 3,909 tokens at 35.1 tok/s decode, prefill 206
      tok/s, final context 5,774"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: Q6_K run spent its whole 16,384-token response cap reasoning (394.35 s) without writing
      code; rerun at Q5_K_M with 96K context and 65,536-token output budget
lineage:
  origin: "the project's practice: he set the gauntlet as the decision criterion for dsx on 2026-10-24
    (17:11 PT, logged as 00:11 UTC Oct 25) and asked on 2026-12-07 (q4x step 9286) that all
    optimization be benchmarked on the Pi cube bench with model-card sampling. The agent is Pi by
    Mario Zechner (badlogic/pi-mono)."
  credit:
    - the project team
    - badlogic (Pi coding agent)
    - q4x/qfnx Antigravity agents
    - DSX Codex agents
  confidence: high
  source_urls:
    - https://github.com/badlogic/pi-mono
---

## What it does

Teacher-forced KL, top-1 agreement and short greedy prompts measure one-step error under fixed context. A coding
agent depends on more: sampled multi-step generation at the card's temperature, tool-call formatting, knowing when
to stop, long contexts that grow over turns, and the speculative decoder's behaviour once the context passes its
buffers. the project's engines use a gauntlet of real agent tasks as the last gate: the Pi coding agent, a fixed task file,
the real server, the model card's sampling, and measurements of whether the task got done, how long it took, how
many repair loops it needed and how fast the engine decoded during it.

It caught regressions that every offline metric passed (a quant with lower KL that broke code generation, a
steering vector that made the agent loop 100-200 times), and its profiling found a speculative-decoding bug that
cut agent decode speed in half.

## How it works

**Tasks and agents.** `[local path]` lays out an 8-pane tmux session and launches one Pi agent per pane on
tasks 01-tetris, 02-website, 03-rust-todo, 04-raytracer, 05-markdown, 06-go-api, 07-snake and 08-chess:

```bash
pi --offline --provider volta --model deepseek-v4.1-flash:off \
   --tools read,bash,edit,write --no-extensions --no-skills --no-prompt-templates "$(cat TASK.md)"
```

The dsx MI325X gauntlet uses four Pi agents building braille terminal animations (cube, pyramid, torus, sphere),
judged on completion, completion time, repairs and runtime checks (resize sizes, clean exit, ~30 fps). The q4x cube
task is a 2-turn braille 3D spinning wireframe cube plus inner octahedron plus orbiting ring at T=0.7. Other
variants: a terminal Doom task, a pelican SVG.

**Sampling from the model card.** Pi's `models.json` carries the card's settings per mode, e.g. Qwen3.8 Thinking
T=1.0, top_p 0.95, top_k 20; Instruct T=0.7, top_p 0.80, top_k 20, presence_penalty 1.5. Nanbeige got T=1, top_p 0.95,
thinking on, preserved reasoning, XML tool calls and the card's 65,536-token output budget.

**Recording.** A pass-through proxy (`record_proxy.py`, e.g. on 127.0.0.1:8097) saves exact request bodies and the raw
streamed responses without rewriting them, so sampling parameters, chat template, reasoning replay and tool-call
format can be verified after the fact. A smoke session (run bash, write a marker, read it back) precedes scored runs.
Screen capture: asciinema with `agg` produced 21.99 fps variable-rate GIFs with centisecond jitter and 256-colour
quantization, which made the engine look jittery; `wf-recorder` gives 60 fps constant-rate truecolor (with Kitty
`background_opacity=1.0` and ANSI resets removed).

**Speed metrics.** Per task: wall time, requests, tokens generated, decode tok/s, new prompt tokens, prefill tok/s,
final context. The dsx gauntlet reports decode only over windows where all requested sessions decode and none
prefill, since EWMA rates are polluted by prefill. The q4x HUD weights decode tok/s by server decode time, not by the
last request. A fixed replay corpus of real first-code requests (~3K-token prompts, 2,048-token cap) gives repeatable
A/Bs between full gauntlets, which are kept for promotion; raw JSON receipts keep the windows, per-session rates
and counters.

**Promotion.** A change ships only when it wins (or ties) the live task on the same binary with only that change
varied. q4x's `live_task_eval.py` runs the actual server with tools at T=0.7 and records first-try success, wall
time, tool-loop count and token-weighted decode speed.

**Profiling the live run.** When cube-gauntlet decode speed varied from 80 to 464 tok/s, the project team asked why (q4x step
4272). Per-step counters during agent runs (acceptance-0 step rate, longest acc=0 streak, eager graph misses,
gibberish draft count) pointed at the DFlash2 drafter.

## Why it fits the hardware and the model

Agent traffic is what these engines serve: 2-6K contexts growing across turns, tool calls, T=0.7 to 1.0 sampling. Two
model properties make offline metrics miss failures. Reasoning models spend output tokens thinking, so a too-small
output budget fails the task without any numeric error. Speculative decoding with a ring-buffered drafter KV
behaves differently once the position passes the ring size, which short benches never reach.

## Results

**q4x, quant promotion** (docs/RCO_POSTMORTEM.md, Dec 6). The Trellis-RCO checkpoint `qwen4-rco-iso52.q4x` beat the
default on offline teacher KL (0.1236 All-6 KL / 91.25% top-1 vs 0.1298 / 90.82%) and scored 12/12 on greedy
`live_task_eval.py`. On the Pi cube task at T=0.7:

| Take | Config | Outcome |
|---|---|---|
| 1, 4, 5 | rco-iso52 + control vector 1.0 or 0.6 | 100x-200x bash verification loops (144-148 s or cancelled) |
| 2, 3 | rco-iso52 + control vector 1.0 | broken Bresenham loop (blank pane); solid blocks instead of braille sub-pixels |
| 6 | rco-iso52, control vector off | 31.0 s, no loops, but missing `else` branch, garbled output |
| 7 | rco-iso52 floor=5.0, masked KL, control vector off | 79.7 s, extra self-check rounds, crossed wireframe edges |
| control | qwen4-best.q4x (trellis_backhalf_int5.2, 5.20 bpw, 24.51 GB), same v0.2.1 binary | first try, 37.4 s, 323-338 tok/s sustained, 855.1 tok/s peak |

RCO was archived to branch `exp/gsq-rco-quant` and `--control-vector` kept strictly opt-in.

**q4x, DFlash2 ring poisoning** (commit [revision omitted], v0.1.5, Dec 5). `dflash2_ingest_context_body` wrote all 8 verify
rows into `k_ring/v_ring[(pos0 + r) % 2048]` even when VL1 had shrunk the active width (rows `r >= active_t`
uninitialized, possibly NaN) or rows were rejected. Once `pos0 >= 2048` those writes clobbered live prompt context,
the drafter produced gibberish, VL1 shrank `active_t` further and more slots were poisoned: self-sustaining acc=0
streaks of 28-73 steps. Fix: guard `r >= active_t` in `df2_norm_rope` / `df2_store_v_ring`, reserve 8 guard slots
(`ring_cap - 8 = 2040` live), guard `sel == -1` in `moe_group_unique_csr` and other MoE helpers, and cap prompt-lookup
drafts at 7 so M <= 8 stays inside CUDA graphs instead of a 19.4 ms eager verify.

| Metric (2x RTX 3090, Qwen4-35B-A3B) | Before | After |
|---|---|---|
| acc=0 step rate | 52.9% | 19.3% |
| max acc=0 streak | 73 | 2 |
| 2.8K context cold, T=0 | 162.9 tok/s | 453.7 tok/s |
| 3.5K context, T=0.7 | 110.8 tok/s | 377.0 tok/s |
| cube Turn 1 sustained | 151.2 tok/s | 328.9 tok/s |

**qfnx vs Strata** (Dec 8, `bench_compare.py --repeats 3 --max-tokens 1024`, 21 coding/reasoning/vision requests):
qfnx v3 median decode 133.88 vs Strata 0.1.44.1 IQ3_S 82.97 tok/s; end-to-end 121.16 vs 69.81 tok/s; TTFT 0.351 vs
1.216 s. Pi cube live: 155-162 tok/s median, 184.8-186.3 peak, prefill 1,088-1,355.6 tok/s.

**volta on the test machine** (2x RTX 3090, DeepSeek V4.1 Flash): 07-snake took 2.5 min, 3 requests, 3,909 tokens at 35.1 tok/s
decode, 1,865 new prompt tokens at 206 tok/s prefill, final context 5,774.

**dsx on MI325X**: the project's decision criteria of 2026-10-24 (17:11 PT) made the four-shape gauntlet decide quality and performance
choices (completion, time, repairs, rendered behaviour), with KL and numerical checks diagnostic only, modest
prefill slowdown acceptable for decode gains, and four concurrent sessions as the primary load. Kernel opt-ins such
as `DSXA_ATTN_FINE=1` were screened with paired runs, then gated by the gauntlet.

## Tradeoffs and pitfalls

- **Stochastic.** Sampled agent runs vary; one take proves little. Repeat, and vary only one thing (the RCO verdict
  came from changing only the quant file on the identical binary).
- **Workflow comparisons conflate variables.** Changing temperature, tool schema or output length between runs
  confounds the comparison with the engine change.
- **Reasoning budgets.** Nanbeige Q6_K spent its whole 16,384-token response cap reasoning (394.35 s) and wrote no
  code. Use the card's recommended output budget; the rerun also changed quant (Q5_K_M), so it could not isolate a
  budget-only effect.
- **Graph splits change the run.** A mixed Q8-key/Q4-value KV preflight fell back to CPU attention (106 graph splits);
  matching Q4 caches restored GPU attention with 2 splits.
- **KL is necessary, never sufficient.** A lower aggregate KL plus 12/12 short greedy prompts coexisted with visibly
  worse sampled multi-turn coding. The postmortem also notes teacher-forced KL weights early layers, while the
  failures pointed to late-layer down_proj precision.
- **Steering vectors change stop calibration.** Projecting a refusal vector out of all 39 layers pushed the agent
  into 100-200 repeated `bash` checks; keep such features opt-in and per-request.
- **Ring buffers written by speculative rows** must write only accepted or active rows and reserve guard slots equal
  to the maximum verify width.
- **Recording artefacts look like engine jitter.** Variable-frame-rate GIF capture invented stutter; use constant
  frame rate.
- **Speed figures need the right window.** Average tok/s over a session mixes prefill and idle time; use
  all-decoding windows or decode-time weighting.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [earendil-works/pi](<https://github.com/badlogic/pi-mono>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<../model-specific/runtime-control-vector-steering.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<../speculative/cost-model-per-step-draft-length.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [Matched comparison: higher-bpw quant beats faster low-bpw quant for agent quality](<./higher-bpw-vs-faster-lowbpw-matched-comparison.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [Reasoning length (overthinking) as a quant quality metric](<./reasoning-length-overthinking-metric.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)

<!-- END GENERATED REFERENCES -->
