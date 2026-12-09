---
id: reference-engine-numerics-and-byte-accounting
name: Study the model vendor's reference engine for exact numerics, KV formats and per-token
  byte/FLOP accounting
category: methodology
secondary_categories:
  - model-specific
  - numerics
  - kv-cache
summary: Read the reference serving engine (DeepSeek's DeepInfer, plus vLLM and SGLang) to get the
  numerics a reimplementation must match and the transferable serving choices, and build a per-token
  byte and FLOP budget of every model component before designing an engine.
hardware:
  - NVIDIA datacenter GPUs (SM90/SM100) as reference; 2x RTX 3090 and 8x V100 as targets
hardware_features:
  - FP4/FP8 block-scaled formats
model_features:
  - hyper-connections with Sinkhorn mixing
  - compressed sparse attention with an indexer
  - MQA compressed KV
  - Engram n-gram tables
  - MoE 384 experts top-6
  - DSpark draft layers
  - MXFP4 QAT experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - roofline-bytes-per-token-decode-model
  - eplb-live-routing-placement-rebalance
  - batch-invariance-score-test
  - deepinfer-layer-fusion
  - dspark-builtin-block-draft-layers
  - competitor-engine-mining
  - reasoning-effort-mapping-and-prompt-parity
  - golden-reference-kernel-parity-gates
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: validated host-resident Engram; EPLB objective proposed for choosing VRAM-cached experts;
      lower reasoning_effort identified as the model's native overthinking knob
  - project: volta
    status: default
    date: 2026-10-21
    result: "per-token budget: ~16B active params, ~32 GFLOP linear + ~3.4 GFLOP attention, ~8.3 MB KV
      read per token, 890 B/token stored KV; fed Volta's step-time roofline"
lineage:
  origin: DeepSeek's DeepInfer source (open-sourced October 2026, announced by Tianyi Cui), with vLLM
    and SGLang's DeepSeek-V4.1 implementations as secondary references; the practice of reading the
    reference engine before reimplementing is the project's projects' own.
  credit:
    - DeepSeek-AI (DeepInfer)
    - Tianyi Cui (@tianyi)
    - vLLM project
    - SGLang project
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://github.com/sgl-project/sglang
    - https://github.com/vllm-project/vllm
    - https://x.com/tianyi/status/2112471106426900677
---

## What it does

When a model vendor publishes its own serving engine, that engine is the most precise statement of how the model is
meant to run: where activations are quantized and to what, where bf16 rounding happens, how the router and the
hyper-connection mixing are computed, what format each KV stream uses. A reimplementation that wants to match the
vendor's outputs has to match those choices, and many of them are also good engineering choices that transfer. This
method reads the reference engine's source (not only its docs) for two outputs: a list of numerics the
reimplementation must match, and a per-token budget of bytes and FLOPs for every model component, which tells an
engine designer where the time will go before any kernel exists.

## How it works

1. **Clone the reference source and read it for numerics.** For each component, record the quantization points,
   formats, scale granularity and rounding, with file and line.
2. **Read the other serving engines for the same model** (vLLM, SGLang) to see which choices are hardware-driven and
   which are fixed by the model.
3. **Build the per-token budget.** For each component: parameters read per token, FLOPs per token, KV bytes read and
   stored. Total them and note which tier (VRAM, host RAM) each lives in.
4. **Map transferable choices** to the target hardware: what to copy, what the target cannot do (no FP8 on Ampere or
   Volta), and which production practices (expert replica placement, determinism modes) answer an open design
   question.

What the DeepInfer reading gave for DeepSeek-V4.1-Flash (dsx sub-agent, 2026-10-20):

- **Hyper-connections:** `hc_shifted=True`, so each sub-layer applies the previous sub-layer's pre-mix. The prenorm
  mix GEMM runs in TF32 split-K 16 with the norm weight folded in. Post-mix, pre-mix, Sinkhorn, RMSNorm and the FP8
  cast are fused in one kernel (`deep_gemm.mega_mhc`).
- **Activations:** quantized per token per 32 channels to e4m3 with ue8m0 scales. Top-k routing weights are
  multiplied inside SwiGLU, with a clamp before the FP8 cast. Router: `sqrtsoftplus` with `noaux_tc`.
- **KV:** main compressed KV in FP4 e2m1 with e4m3 scales per 16, all 512 dims, no bf16 RoPE tail. Sliding-window KV
  in e4m3 with ue8m0 per 32 (528 B/token). Prefill passes SWA KV through `cast_back`, a quantize round-trip, so
  prefill attention sees the same values decode will. The SWA ring holds window + nextn + 1 slots so speculative
  tokens can roll back.
- **Indexer:** `relu(q.k) * weights` with FP4 Q and K (per-32 ue8m0).
- **Engram:** tables in host memory, fetched per token by hash (by RDMA in production).
- **Determinism:** `DEEPINFER_BATCH_INVARIANT` turns on deterministic deep_gemm and tile kernels, batch-invariant
  FlashMLA, and disables multiple-reduction in DeepEP. Sampling uses an integer fixed-point CDF with RNG keyed by
  (seq_seed, position).
- **Eval settings:** temperature 1.0, top_p 1.0, `reasoning_effort` 1-100 passed to the checkpoint's own encoder.

The per-token budget (Volta research sub-agent, 2026-10-21):

| Component | Params per token | Bytes / notes |
|---|---|---|
| Hyper-connection mixing x80 sub-layers | 39M (FP32) | 20 Sinkhorn iterations each |
| Engram x2 | 2 x 157M projection | 48 host rows x 264 B ~ 12.7 KB |
| Attention x40 | 126.5M per layer, 5.06B total | window 128 x 528 B + top-512 x 288 B ~ 215 KB per layer; ~8.3 MB/token |
| Indexer x8 (layers 2, 8, 14, 20, 24, 28, 32, 36) | ~5.4M each | scans all compressed keys at 68 B: ~10 MB at 32K context, ~26 MB at 128K |
| Shared + routed MoE x40 | 1.42B + 8.49B | |
| Output head | 0.66B | |
| Total | ~16B active | ~32 GFLOP linear + ~3.4 GFLOP attention; KV stored 890 B/token plus ~2.8 MB window state per sequence |

Structure that changes cost: MQA with 64 query heads sharing one 512-dim KV head, low-rank Q (1280), grouped output
(8 x 1024), a 128-token window plus 512 compressed rows picked by the indexer; layers 24-36 score only within layer
20's top 2,048 blocks of 8; layers 20-39 take long-range KV from layer 20, so prefill runs them only on the prompt
tail (prefill ~15-16 GFLOP/token).

Production layouts read at the same time: DeepInfer prefill DP+EP 2-8 and decode DP+EP 64-128 ("wide EP"), hot-expert
replicas (4 per GPU in prefill, 1 in decode) placed greedily to minimize each step's peak rank load, measured balance
1.045-1.09 (slowest rank / mean). vLLM: TP+EP with DP attention, KV as `fp8_ds_mla` (584 B; 528 B on SM100) or
`nvfp4_ds_mla` (288 B, SM100 only). SGLang: TP4/EP4 with DP attention.

## Why it fits the hardware and the model

DeepSeek-V4.1 has many nonstandard parts (hyper-connections, compressed sparse attention, Engram, DSpark), each with
its own precision choices that papers and model cards describe loosely. A reimplementation on consumer or old GPUs
(2x RTX 3090 for dsx, 8x V100 for Volta) cannot use the reference kernels but must reproduce their numerics, so the
source is the spec. The byte budget matters because both targets are bandwidth-bound in decode.

## Results

- **dsx:** the reading validated keeping Engram in host RAM (DeepInfer does the same at datacenter scale), proposed
  EPLB's peak-load objective for choosing which experts to cache in VRAM, and identified lower `reasoning_effort` as
  the model's native knob against overthinking (see `reasoning-length-overthinking-metric`).
- **volta:** the budget and DeepInfer's deployment Q&A observation that step time stays flat up to ~256 tokens fed
  Volta's step-time model ([roofline-bytes-per-token-decode-model](<./roofline-bytes-per-token-decode-model.md>)): at 128-256 sessions a decode step reads the
  whole expert set once.

## Tradeoffs and pitfalls

- **Read the code, not only the docs.** Details such as `cast_back` on prefill SWA KV, `hc_shifted` and the clamp
  before the FP8 cast are visible only in source and change outputs.
- **Reference numerics assume reference hardware.** FP4/FP8 formats must be emulated or replaced on Ampere and Volta;
  record which of the vendor's choices the target can match bit for bit and which only approximately.
- **Per-token budgets are estimates.** The record's numbers came from a research agent's reading; measured kernel
  times still decide.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/deepinfer>) — [Citation 1](<https://github.com/deepseek-ai/DeepInfer>), [Citation 2](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [Post by @tianyi](<https://x.com/tianyi/status/2112471106426900677>)

## Related techniques

- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [DeepInfer layer fusion: fold tiny steps into neighbours, chain with PDL, no persistent scheduler](<../launch-fusion/deepinfer-layer-fusion.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Reasoning-effort / thinking-budget control with reference-encoder prompt parity](<../serving-system/reasoning-effort-mapping-and-prompt-parity.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)

<!-- END GENERATED REFERENCES -->
