---
id: reasoning-effort-mapping-and-prompt-parity
name: Reasoning-effort / thinking-budget control with reference-encoder prompt parity
category: serving-system
secondary_categories:
  - model-specific
  - methodology
  - sampling
summary: "Map API effort names onto the model's native effort number written into the prompt
  (DeepSeek: low=50, high=75, max=100), check that the server's prompt tokens match the model's
  reference encoder and hosted providers, and treat hard thinking-token budgets as an experiment
  rather than a default."
hardware:
  - RTX 3090 (sm_86) x2
  - i7-12700K
  - any
hardware_features: []
model_features:
  - "reasoning effort written into the prompt as 'Reasoning Effort: N'"
  - thinking/non-thinking modes
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - reasoning-length-overthinking-metric
  - tokenizer-parity-probe
  - segment-aware-chat-template-tokenization
  - agent-tool-loop-repetition-mitigations
  - chat-prompt-token-cache
projects:
  - project: dsx
    status: default
    date: 2026-12-03
    result: Prompt tokens equal DeepSeek encoding.py on 67/372/519-token prompts and five OpenRouter FP8
      providers; hosted FP8 S01 median 16.2K completion tokens vs dsx T16 11.3K, S02 17.3K vs 18.7K
      (same distribution); 2,048-token hard budget passed 2 of 3 render tasks, 512-token budget 0
      (kept experimental)
lineage:
  origin: DeepSeek defines the numeric effort levels and the prompt line (V4.1 tech report, API
    thinking-mode guide, the release's encoding/README.md and encoding.py); Unsloth's guide and
    vLLM's recipe document other mappings. The parity check and the budget pilots are dsx's own.
  credit:
    - DeepSeek
    - Unsloth
    - vLLM recipes
    - the project team / dsx agents
  confidence: high
  source_urls:
    - https://api-docs.deepseek.com/guides/thinking_mode/
    - https://arxiv.org/abs/2609.19969
    - https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash
    - https://unsloth.ai/docs/models/deepseek-v4.1-flash
---

## What it does

DeepSeek-V4.1-Flash thinks for a long time: 10K to 25K reasoning tokens on hard prompts. On a local 2x3090 box that is
minutes per agent turn. The question dsx had to answer was whether that length came from its quantization or from the
settings. This page covers the two serving-side controls that decide it, plus the check that makes any comparison
valid:

1. **Effort mapping.** V4.1 takes its reasoning effort as a number written into the prompt (`Reasoning Effort: N`).
   The server maps API effort names (`reasoning_effort` on OpenAI routes, `output_config.effort` on Anthropic routes)
   onto that number the same way DeepSeek's own API does.
2. **Prompt parity.** The server's rendered prompt must produce the same tokens as DeepSeek's reference `encoding.py`
   and as hosted providers. Otherwise a length or quality comparison is comparing different prompts.
3. **Thinking budgets.** Hard caps on the thinking section that force the close-of-thinking token at a set position.
   dsx piloted these and left them off.

## How it works

**Effort mapping.** dsx maps `minimal` and `low` to 50, `medium`, `high` and `xhigh` to 75 (the default), and `max`
to 100, matching DeepSeek's API and the release's `encoding/README.md`. Thinking is on by default; it turns off with
`"reasoning_effort": "none"` or `"thinking": {"type": "disabled"}`. vLLM's recipe maps `high` to 50 rather than 75, so
a request tuned on vLLM at `high` behaves like dsx at `low`. When comparing engines, compare the number, not the name.

The tech report measures responses 2.0-3.1x longer at effort 100 than at 25, and says efforts of 60-80 keep most of the
accuracy at under half the tokens of effort 100. For routine agent work dsx recommends `low` (50) first.

**Prompt parity check.** Count tokens for a fixed set of prompts through three paths and require equality:

- dsx's renderer and tokenizer;
- DeepSeek's reference `encoding.py` (the ground truth for the chat format);
- hosted providers' reported `prompt_tokens` (dsx used OpenRouter with the provider pinned).

dsx used a plain question (67 tokens), a first turn with two tools (372) and a multi-turn agent conversation with prior
reasoning, a tool call and a tool result (519). A provider that disagrees is diagnosable from the size of the
difference: InferenceNet counted 25 fewer tokens at effort `high`, which suggests it leaves out the effort line.

**Comparing length distributions.** Provider `seed` parameters do not reproduce samples (Parasail's two runs with seed
1 diverged at character 68), and hosted log-probs cover only the answer. So the comparison is between distributions of
completion length over several runs at identical settings (effort `high`, temperature 1.0, top-p 1.0, 32,768-token
cap).

**Thinking budgets (experimental).** A hard budget counts tokens inside the thinking section and, at the budget, forces
the closing tag so the model must answer. dsx's 2026-10-24 gauntlet ran this on 3D-rendering agent tasks with fresh
seeds and temperature/top-p 1.

## Why it fits the hardware and the model

The model, not the engine, decides how long it thinks, and V4.1 exposes that as a prompt-level number, so the control
has to live in the chat renderer. On a 3090 pair decoding a few dozen tokens per second, a 2x change in thinking length
is a 2x change in agent turn time, far bigger than any kernel win, which is why the setting and its parity check sit
next to the performance work.

## Results

Prompt parity (dsx, Dec 2026): dsx matched `encoding.py` on all three prompts and matched five FP8 providers on
OpenRouter (Parasail, Morph, Cohere, Makora, Pareto Inference).

Thinking length, hosted FP8 (Parasail and Morph via OpenRouter) vs dsx T16 quant with the looped LoRA overlay, effort
`high`, T=1.0, top-p 1.0, 32K cap, every finished answer correct:

| Problem | Hosted FP8 completion tokens | dsx T16 completion tokens |
|---|---|---|
| S01 | 10.0K-23.6K, median 16.2K (9 runs) | 8.7K-13.2K, median 11.3K (4 runs) |
| S02 | 10.6K-23.1K, median 17.3K (8 runs) | 14.9K-25.2K, median 18.7K (4 runs) |
| n^2 + n + 41 composite count | 6 of 8 runs hit the 32K cap; 2 answered at 23K and 30K | not run at 32K |

Conclusion: the quant thinks as long as the hosted FP8 model, and effort is the knob that controls length.

Thinking-budget pilots (dsx, 2026-10-24 gauntlet, DeepSeek-V4.1-Flash on 2x3090 + i7-12700K, 300 s task budgets):

| Setting | Outcome |
|---|---|
| Native "thinking score 10" alone | did not bound thinking: 11,615 tokens processed in 300 s, no renderer produced (recovered pilot; excluded from comparisons because proxy ownership failed) |
| 512-token hard budget | forced 11 closures at the intended position and produced code, but no passing cube before timeout |
| 2,048-token hard budget | tetrahedron in 225.366 s and cube in 179.386 s; octahedron timed out (2 of 3) |

The budgets stayed disabled/experimental: two fresh-seed successes do not isolate the cap or establish a success rate,
and the 2,048 run also changed other variables (compact guidance removed).

## Tradeoffs and pitfalls

- Lower effort trades accuracy for tokens. Use the tech report's guidance (60-80 keeps most accuracy) rather than
  assuming `low` is free.
- Engines disagree on what an effort name means (vLLM `high` = 50, dsx and DeepSeek `high` = 75). Normalize to the
  numeric value in any cross-engine comparison.
- A provider can silently drop the effort line from the prompt. Prompt-token counts expose this cheaply.
- Seeds do not reproduce hosted samples; compare distributions with enough runs.
- A hard budget changes the task, not just its length: the 512-token run closed thinking where asked and still failed.
- When a pilot changes several things at once (budget plus guidance), it cannot credit the budget.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Thinking Mode | DeepSeek API Docs](<https://api-docs.deepseek.com/guides/thinking_mode/>)
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](<https://arxiv.org/abs/2609.19969>)
- [DeepSeek-V4.1-Flash on vLLM — Serve command for H100, H200, B200, GB200 NVL4, GB300 NVL4, B300, MI300X, MI325X, MI350X, MI355X, DGX Station (GB300), Ascend 910B](<https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash>)
- [DeepSeek-V4.1-Flash: Run Locally Guide | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4.1-flash>)

## Related techniques

- [Reasoning length (overthinking) as a quant quality metric](<../methodology/reasoning-length-overthinking-metric.md>)
- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Breaking agent tool-call repetition loops (flat edit schema, repeat reminder, sampling temperature)](<./agent-tool-loop-repetition-mitigations.md>)
- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)

<!-- END GENERATED REFERENCES -->
