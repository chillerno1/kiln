---
id: gpu-hour-vs-per-token-break-even
name: Break-even between a rented GPU and per-token hosted inference, and hybrid routing by coverage
category: serving-system
secondary_categories:
  - methodology
summary: Compare a self-hosted model with hosted per-token pools by break-even tokens per warm
  GPU-hour (GPU $/h divided by the blended $/M price) and by cost per million from measured
  aggregate throughput ($/h x 1e6 / (tok/s x 3,600)); route models that hosted pools serve warm (the
  8B-and-up and MoE half of a catalog) to per-token providers to remove multi-minute cold starts,
  and self-host only models or LoRA adapters no provider offers, or long saturated batch jobs.
hardware:
  - RunPod 16 GB class ($0.58-0.74/h), A40 ($0.49/h), RTX 4090, RTX 5090, MI300X (quoted)
hardware_features: []
model_features:
  - LoRA adapters on small bases
models:
  - Qwen3.5-4B
  - Qwen3.5-2B
  - Qwen3.5-9B
  - Qwen3-VL-8B
  - gpt-oss-20b
  - gemma-4-26B-A4B
  - Qwen3.8-27B
  - GLM-4.7-Flash
bottleneck: other
related:
  - cross-provider-bridge-serving
  - announced-load-prewarm
  - idle-tail-from-request-spacing
  - batched-unmerged-multi-lora
  - gpu-memory-snapshot-restore
  - serving-throughput-accounting-rules
  - task-eval-vs-hosted-paired-significance
  - shared-gpu-host-multi-endpoint
projects:
  - project: other:podtrain
    status: planned
    date: 2026-10-01
    result: Qwen3.5-4B's only exact per-token price (Featherless $0.10/$0.20) breaks even with a
      $0.49-0.74/h 16 GB-class GPU only above about 907-1,370 tok/s every warm second (3.3-4.9M
      tok/h at a 1:1 mix); single-stream 4B decode on such a card is about 40-60 tok/s (estimate)
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "Qwen3.5-2B native engine: $1.52/M output tokens on a RunPod RTX 4090 burst (164 tok/s,
      $0.894/h incl. disk), $1.84/M for the accuracy-checked F32 run on an RTX 5090 (180 tok/s,
      $1.19/h), $0.45-0.60/M optimistic from older local BF16 bursts (551-739 tok/s); 50%
      utilization roughly doubles cost"
lineage:
  origin: Original analysis for Pocket Model's serving decisions (Claude research for podtrain on
    2026-10-01; Codex research spike and estimate in the Switchyard thread on 2026-10-10 and
    2026-10-12, both at the project's request). Prices and latencies come from the providers' public
    APIs and OpenRouter's stats endpoints.
  credit:
    - the project team
    - Claude Code session (podtrain research)
    - Codex agents (Switchyard thread)
    - OpenRouter
    - Featherless
    - DeepInfra
    - CoreWeave
  confidence: high
  source_urls:
    - https://api.deepinfra.com/models/list
    - https://api.featherless.ai/v1/models
    - https://artificialanalysis.ai/models/gpt-oss-120b/providers
    - https://docs.coreweave.com/products/inference/serverless/lora
    - https://docs.fireworks.ai/fine-tuning/deploying-loras
    - https://docs.together.ai/docs/lora-inference
    - https://featherless.ai/pricing
    - https://openrouter.ai/api/v1/models
    - https://openrouter.ai/docs/api-reference/limits
    - https://router.huggingface.co/v1/models
    - https://www.runpod.io/pricing
---

## What it does

A product that serves many small models faces a choice per model: rent a GPU and serve it yourself, paying for boot
and idle time, or pay a hosted provider per token from a pool that is already warm. The fastest cold start is the one
you never pay, so for models a hosted pool already serves, routing there removes the cold start entirely. The two
calculations below decide which models that applies to, and they show that the answer depends far more on which
exact models and adapters providers cover than on price.

## How it works

**Break-even tokens per warm GPU-hour.** Divide the GPU's hourly rent by the blended per-token price (input and
output prices weighted by the workload's input:output mix):

```
break-even tokens per warm hour = GPU $/h / blended $/M x 1e6
```

Divide by 3,600 to get the aggregate tokens per second the GPU must sustain during every warm second to beat the
per-token price. The comparison counts warm time only; scale-to-zero adds the idle timeout after each burst and the
boot, so the real cost per useful GPU-hour is higher.

**Cost per million from measured throughput.** For a self-hosted engine at full utilization:

```
$/M output tokens = hourly rent x 1,000,000 / (aggregate output tok/s x 3,600)
```

Use a measured aggregate rate for the same workload shape (see [serving-throughput-accounting-rules](<../methodology/serving-throughput-accounting-rules.md>)), not a single
stream rate, and scale by utilization: at 50% busy the cost roughly doubles.

**Hybrid routing by coverage.** The podtrain research split the catalog by what hosted pools actually serve:

1. Models hosted per token and warm (on 2026-10-01: Qwen3.5-9B, Qwen3-VL-8B, Ministral-3-14B, gpt-oss-20b,
   gemma-4-26B-A4B, gemma-4-31B, Qwen3.8-27B, GLM-4.7-Flash) go through OpenRouter, which gives provider fallback with
   one key and charges 5.5% on credit purchases and no token markup. These are also the models that need the biggest
   GPUs and had the worst cold starts.
2. Models no provider serves exactly (Qwen3.5-0.8B, Nemotron-3-Nano-4B, SmolLM3-3B, granite-4.1-3b, Olmo-3-7B, and
   Qwen3.5-4B except on Featherless with a 32K context) stay self-hosted if the product evaluates those exact
   checkpoints; substitutes are fine for a "try a small model" feature but not for an eval product that names its
   models.
3. LoRA adapters on ~4B bases stay self-hosted (one warm vLLM multi-LoRA GPU; see [batched-unmerged-multi-lora](<./batched-unmerged-multi-lora.md>)): no
   provider served per-token LoRA on any ~4B catalog base. Together ended serverless LoRA, Fireworks deploys LoRA only
   on dedicated endpoints, and CoreWeave's serverless LoRA covered gemma-4-26B-A4B and Qwen3.8-27B (rank 16 or less)
   at base token rates plus storage. Featherless runs merged fine-tunes (full fp16 safetensors) at the base class's
   per-token rate.

## Why it fits the hardware and the model

Shared per-token pools batch heavily, so their throughput per request is modest (OpenRouter's measured p50 for small
and mid models was often 15-60 tok/s) but they are always warm (TTFT 0.1-3 s). A dedicated 16 GB card running a 4B
bf16 model does roughly 40-60 tok/s for one stream (estimate: about 450 GB/s over about 8 GB of weights), far below the
1,000-1,400 tok/s it would need to beat the exact per-token price. Only heavy concurrent batching, such as a large
eval batch, gets there, and prompt-heavy mixes help because prefill tokens are cheaper to compute.

## Results

Break-even for a ~4B model, 1:1 input:output mix (podtrain research, prices seen 2026-10-01):

| Per-token option | Blended $/M | $0.49/h A40 | $0.58/h 16 GB | $0.74/h 16 GB |
|---|---:|---|---|---|
| Nscale Qwen3-4B-2507 (substitute) | 0.020 | 24.5M tok/h (6,800 tok/s) | 29.0M (8,060) | 37.0M (10,280) |
| DeepInfra granite-4.2-3b (substitute) | 0.075 | 6.5M (1,815) | 7.7M (2,150) | 9.9M (2,740) |
| DeepInfra Qwen3.5-9B | 0.125 | 3.9M (1,090) | 4.6M (1,290) | 5.9M (1,640) |
| Featherless Qwen3.5-4B (exact) | 0.150 | 3.3M (907) | 3.9M (1,074) | 4.9M (1,370) |
| Together Qwen3.5-9B | 0.210 | 2.3M (648) | 2.8M (767) | 3.5M (979) |

A 3:1 mix (long eval prompts, short answers) lowers the blended price and raises the break-even by about 20%. A worked
example from the note: 1,000 eval prompts of 1,500 tokens each is 1.5M tokens, about $0.23 at $0.15/M, while the GPU
costs $0.06-0.12 just to boot (6-9 min at $0.58-0.74/h) plus every warm minute after it.

Measured self-hosting cost for Qwen3.5-2B on switchyard's native engine (2026-10-12): $1.52 per million output tokens
on a RunPod RTX 4090 burst, $1.84 for the accuracy-checked F32 run on an RTX 5090, and an optimistic $0.45-0.60 from
older local BF16 bursts whose parity was only approximate; the agent advised budgeting $1.50-2.00 per million.

The Switchyard research spike (2026-10-10) applied the same arithmetic to judges and persistent hosts: with Haiku 5.5
or GPT-6 Luna at $0.10 input and $0.50 output per million, a judgment of 4,000 input and 400 output tokens costs $0.60
per 1,000; an MI300X at about $1,891 per month equals about 3.15 million such judgments, against about $431 per month
for an A6000. AMD's developer credits forbid serving third parties.

## Tradeoffs and pitfalls

- Pin providers when results must be comparable across runs. The same model is served at fp4, fp8 and bf16 by
  different hosts, and OpenRouter's default routing can mix them between runs; use `provider.order` and
  `quantizations`.
- Price is not the decider for small models; coverage is. Most ~4B focus models and every ~4B LoRA had no per-token
  host, so their cold starts must be fixed in your own serving path (pre-cached weights, snapshots, warm-ahead).
- Per-token throughput is modest unless you pick a fast specialist (Groq, Cerebras, CoreWeave); "warm" does not mean
  "fast".
- Featherless loads models on demand and publishes no load times, TTFT or uptime; measure cold-load time and its 32K
  context cap before relying on it. Prices on these sites changed weekly, and several small Qwen3.5 endpoints were
  deprecated (DeepInfra, 2026-06-11).
- A burst eval workload changes the calculation. the project's point in the Switchyard thread (2026-10-10): evals send huge
  parallel bursts, so a fast-starting high-throughput GPU for the burst beats a persistent slow one, while a small warm
  baseline serves turn-by-turn traffic. That is the planned-hybrid policy the Switchyard simulator compares (see
  drain-forecast-elastic-scaling).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [api.deepinfra.com/models/list](<https://api.deepinfra.com/models/list>)
- [api.featherless.ai/v1/models](<https://api.featherless.ai/v1/models>)
- [gpt-oss-120b: API Provider Performance Benchmarking & Price Analysis | Artificial Analysis](<https://artificialanalysis.ai/models/gpt-oss-120b/providers>)
- [Bring your own LoRA adapter - CoreWeave Docs](<https://docs.coreweave.com/products/inference/serverless/lora>)
- [Deploying trained models - Fireworks AI Docs](<https://docs.fireworks.ai/fine-tuning/deploying-loras>)
- [LoRA vs. full fine-tuning - Together AI docs](<https://docs.together.ai/docs/lora-inference>)
- [Pricing | Featherless](<https://featherless.ai/pricing>)
- [openrouter.ai/api/v1/models](<https://openrouter.ai/api/v1/models>)
- [API Credit & Rate Limits - Handle 402 and 429 Errors](<https://openrouter.ai/docs/api-reference/limits>)
- [router.huggingface.co/v1/models](<https://router.huggingface.co/v1/models>)
- [GPU Cloud Pricing | Per-Second H100, A100, RTX | Runpod](<https://www.runpod.io/pricing>)

## Related techniques

- [Bridge serving: fast-start provider answers first, sustained traffic moves to a cheaper node](<./cross-provider-bridge-serving.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<../methodology/serving-throughput-accounting-rules.md>)
- [Tiered task evals against the hosted model with paired significance](<../methodology/task-eval-vs-hosted-paired-significance.md>)
- [Several model endpoints and replicas resident on one GPU allocation](<./shared-gpu-host-multi-endpoint.md>)

<!-- END GENERATED REFERENCES -->
