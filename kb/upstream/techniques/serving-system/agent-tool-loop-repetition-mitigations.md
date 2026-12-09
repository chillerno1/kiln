---
id: agent-tool-loop-repetition-mitigations
name: Breaking agent tool-call repetition loops (flat edit schema, repeat reminder, sampling temperature)
category: serving-system
secondary_categories:
  - sampling
  - methodology
summary: "Coding agents served by our engines got stuck repeating the same tool call; three
  client-side changes broke it: a flat path/oldText/newText edit tool instead of a nested edits
  array (0 parse/match errors over 42 edits vs 15 over 23), an advisory reminder at 3, 5 and 8
  identical consecutive calls, and sampling at temperature 0.7 (Volta) or 0.1 (dsx AMD) instead of
  greedy."
hardware:
  - AMD Instinct MI325X (gfx942)
  - 8x V100-SXM2-32GB (DGX-1 NVLink2)
hardware_features: []
model_features:
  - DSML tool-call format (non-string parameters carry raw JSON)
  - long agent contexts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - agent-coding-gauntlet-e2e
  - gpu-sampling-ids-only-readback
  - sampling-defaults-against-quant-overthinking
  - incremental-tool-call-streaming
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-25
    result: "four-shape gauntlet on one MI325X: 304.79 s baseline -> 198.20 s final with ~25% fewer
      output tokens (workflow change, several variables moved together)"
  - project: volta
    status: opt-in
    date: 2026-10-23
    result: "8x V100, 4 pi agents: greedy 122/152/458 tok/s median/mean/peak but one agent looped; temp
      0.7 141/163/428, no loops, fastest finish (259 s)"
lineage:
  origin: Original to the dsx and Volta agent gauntlets (Codex AMD session; Volta Main Claude
    session). Upstream reports that the original FP8 model also loops were found in DeepSeek's and
    vLLM's issue trackers.
  credit:
    - the project team
    - Codex dsx AMD six-hour session
    - Volta Main session
    - deepseek-ai (deepseek-recipe issue 24 reporters)
    - vLLM issue 62935 reporters
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/deepseek-recipe/issues/24
    - https://github.com/vllm-project/vllm/issues/62935
---

## What it does

When an LLM drives a coding agent (Pi here), a common failure is the loop: the model emits the same tool call again
and again, or rewrites the same turn until the context fills. Throughput numbers look fine while the task never
finishes. Two projects hit this with DeepSeek-V4.1-Flash and fixed it from the client side, without touching the
engine's kernels:

1. Flatten the edit tool's schema so the model never has to produce escaped JSON inside a tool parameter.
2. Inject an advisory reminder when the agent repeats an identical call 3, 5 and 8 times in a row.
3. Sample with a modest temperature instead of greedy decoding.

## How it works

**Flat edit adapter (dsx).** Pi 1.4's edit tool nests `oldText`/`newText` objects inside an `edits` array. In
DeepSeek's DSML tool format, non-string parameters carry raw JSON, so the model has to generate JSON with escaped
quotes and backslashes inside the call. Malformed edit JSON was captured in the server's SSE stream. The adapter
(`amd/demo/flat-edit.ts`) exposes `path`, `oldText` and `newText` as top-level string parameters and calls Pi's
existing exact-replacement executor. It was checked for installed-Pi loading, multiline quote/backslash equivalence,
ambiguity rejection and renderer output.

**Repeat-tool reminder (dsx).** `amd/demo/repeat-tool-reminder.ts` canonicalizes each tool call and counts identical
consecutive calls. At 3, 5 and 8 it adds an advisory message to the session (the messages stay in history, which also
keeps the prefix cacheable). The counter keeps its count across its own advisories and resets after a different call.

**Temperature (Volta).** A greedy agent that runs the same read-only check gets the same tool output back, and at
temperature 0 the next turn is a deterministic function of an unchanged context, so it writes the same turn again.
Any sampling noise breaks the fixed point. Volta made sampling cheap first: sampling on the host meant downloading every
row's 129K logits per pass, so sampled steps were moved to the GPU (`vspec_sample`, the tested revision), after which
sampled requests ran near greedy speed. The agents then ran at temperature 0.7.

## Why it fits the hardware and the model

DSML's raw-JSON parameters are what make nested schemas fragile for this model; a tool format that passes every
parameter as a string would not need the adapter. The temperature fix depends on sampling being nearly free: on
Volta's 8x V100 data-parallel setup, host sampling cost 81 ms per step versus 59 ms greedy, and GPU sampling removed
the gap.

## Results

dsx on one MI325X (Codex six-hour AMD session, 2026-10-24/25):

| round | setup | outcome |
|---|---|---|
| nested-schema round | Pi's nested `edits` | 3 parse errors and 12 match errors across 23 edits |
| flat round | flat adapter | 0 parse or match errors across 42 completed edits |
| T0.1, no adapter | | one successful pyramid tool call repeated 38 times |
| greedy, with adapters | | failed: the sphere agent ran an unbounded animation test in its own shell |
| T1 baseline | | 304.79 s, 52,204 output tokens, sphere aspect error |
| final (`final-keeper-t01-a`) | T0.1, thinking off, flat adapter, repeat reminder, measured terminal geometry | all four shapes in 198.20 s, 39,345 output tokens |

The final run is about 35% faster than the baseline with about 25% fewer output tokens, but temperature, tool schema,
terminal context and output length all changed together, so this is a workflow comparison, not an isolated gain. The
edit counts are compatibility evidence, not a controlled estimate of how often loops happen.

Volta on 8x V100, four pi agents drawing braille shapes against `volta-server --slots 1 --ctx 131072`:

| run | out tok/s median / mean / peak | step | per-request decode | note |
|---|---|---|---|---|
| temperature 1, host sampling | 89 / 99 / 220 | 81 ms | 45 tok/s | |
| greedy | 122 / 152 / 458 | 59 ms | 91 tok/s | one agent looped |
| greedy, `--chunk 64` | 224 / 209 / 459 | 49 ms | 106 tok/s | one agent looped |
| temperature 0.7, GPU sampling | 141 / 163 / 428 | 59 ms | 85 tok/s | fastest to finish (259 s) |
| same, final build | 136 / 156 / 442 | 53 ms | 92 tok/s | 421 s, 42K tokens out |

Temperature 0.7 broke the loop in every run.

## Tradeoffs and pitfalls

- The root cause of repetition is unresolved. The original FP8 model loops too, including with speculation disabled
  (deepseek-recipe issue 24, vLLM issue 62935), so the quant was not assumed to be the cause, but those reports do not
  explain the thinking-off failures either.
- The reminder does not catch alternating call cycles (A, B, A, B) or repeated text inside one response.
- Greedy rounds reached 107-112 tok/s four-active on AMD but produced shape errors and a repeated-quote loop; a raw
  speed win under greedy is not a usable result if agents loop.
- Temperature 0.05 did not give a repeatable gain over 0.1.
- An agent's own unbounded test (an infinite animation in its shell) looks like a loop but is a different failure;
  keep it separate from model repetition.
- The adapters are optional Pi extensions; global Pi settings were not changed, so other users of the same server do
  not get them automatically.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [V4.1-Flash native reasoning loops: prompt/history contract and model-team triage request](<https://github.com/deepseek-ai/deepseek-recipe/issues/24>)
- [\[Bug\]: DeepSeek-V4.1-Flash-1017 on GB300: long agent replies fall into repetition loops that another provider never shows on identical requests (persists with DSpark off, fp8 KV, FlashMLA, no decoder replay)](<https://github.com/vllm-project/vllm/issues/62935>)

## Related techniques

- [Agentic coding gauntlet as the end-to-end engine gate](<../methodology/agent-coding-gauntlet-e2e.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<../sampling/gpu-sampling-ids-only-readback.md>)
- [Thinking-mode sampling defaults (T=1.0, top_p 0.95, min-p 0.05) instead of greedy for low-bit quants](<../sampling/sampling-defaults-against-quant-overthinking.md>)
- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<./incremental-tool-call-streaming.md>)

<!-- END GENERATED REFERENCES -->
