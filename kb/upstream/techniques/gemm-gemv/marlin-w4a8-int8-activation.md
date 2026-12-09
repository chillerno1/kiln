---
id: marlin-w4a8-int8-activation
name: Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix
category: gemm-gemv
secondary_categories:
  - quant-weights
  - prefill-batching
summary: Quantize activations per token to int8 and run vLLM's Marlin int4 kernel on int8 tensor
  cores for batched decode and prefill GEMMs, after fixing the kernel reading int16-requantized
  group scales as unsigned (AutoRound symmetric exports have ~50% negative scales) by folding the
  sign into the int4 codes at load, and choosing per layer which linears get int8 activations.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - INT8 tensor cores (mma.sync s8, 4x the sm_86 FP16 rate)
  - Marlin int4 kernel
  - power cap / clock throttling
model_features:
  - W4A16 AutoRound symmetric checkpoint (int4 g128 with signed group scales)
  - zero-point uint4 AWQ exports
  - int8-weight lm_head
  - Gated DeltaNet + full-attention hybrid
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: compute
related:
  - mmq-int8-tensor-core-gguf-gemm
  - marlin-moe-tuning
  - gpu-power-cap-throttles-microbenchmarks
  - prefill-gemm-power-throttling
  - int8-qk-sageattention-prefill
  - pad-m-to-dodge-cublas-cliff
  - nvfp4-expert-scale-handling
  - int8-imma-q8-0-prefill-gemm
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-08-17
    result: "one 3090, 64 concurrent, 128 in / 512 out: 707 -> 942 e2e tok/s (int8 on MLP) -> 1,042 (all
      linears); single-user prefill 1,437 -> 1,845 tok/s at 1k and 1,200 -> 1,423 at 51k; tile
      retuning +0.4% e2e (rejected)"
lineage:
  origin: Marlin by IST-DASLab (Elias Frantar, Dan Alistarh); vLLM ships the W4A8-INT8 Marlin path
    (VLLM_MARLIN_INPUT_DTYPE=int8); the negative-scale fix, per-layer selection, asym-zp unlock and
    tile-table experiment are HyperQwen's (syv-ai), a vLLM patch series for Qwen3.8-27B on one RTX
    3090.
  credit:
    - syv-ai HyperQwen (Mads Henrichsen / mhenrichsen and contributors)
    - Nikita Davidchuk (asym-zp patch)
    - vLLM project
    - IST-DASLab (Marlin)
  confidence: high
  source_urls:
    - https://github.com/IST-DASLab/marlin
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/blob/main/docs/optimizations.md
    - https://github.com/vllm-project/vllm
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

Qwen3.8-27B with 4-bit weights on one RTX 3090 is memory-bound at batch 1, but at 40-64 concurrent sequences the
decode step becomes bound by FP16 tensor-core math: about 63 TFLOPS sustained at the card's 250 W cap. Prefill is
compute-bound at every concurrency. HyperQwen (syv-ai's vLLM patch series) moves the batched and prefill linears from
W4A16 to W4A8: weights stay int4, activations are quantized to int8 per token, and the MMA runs on int8 tensor cores
at 4x the FP16 rate. vLLM already had this path in Marlin (`VLLM_MARLIN_INPUT_DTYPE=int8`), but on the AutoRound
checkpoint it produced garbage "while benchmarking beautifully". HyperQwen found and fixed the cause and made the
int8 path selectable per layer.

## How it works

**The W4A8 Marlin path.** Each linear's input is quantized per token to int8 with one scale per token; Marlin's
int4 weights are unpacked to int8 operands and multiplied on `mma.sync` s8 tensor cores with int32 accumulation; the
result is scaled by the token scale and the weight's group scale. To run group scales inside the int8 kernel,
vLLM requantizes the FP16 group scales to int16.

**The negative-scale bug and fix** (`patches/marlin-int8-negative-scales.patch`). The CUDA kernel reads those int16
scales as unsigned (`marlin_template.h`, `reinterpret_cast<uint16_t*>`). AutoRound symmetric exports store roughly
half of all group scales negative, so every such group turned into garbage. The patch runs at load time, before
Marlin's repack, for int8-activation layers with a group size and no zero points:

```python
neg = scales < 0                          # per (group, out column)
# for weights in negative groups: s -> -s, q -> -q
# uint4b8 code v (q = v - 8) becomes 16 - v, clamped to 15
nib = (qweight >> shifts) & 0xF
nib = where(neg_rows, clamp(16 - nib, max=15), nib)
```

It is numerically identical except that the rare code -8 (v = 0) becomes -7, one LSB, in flipped groups.

**Layer selection** (`patches/marlin-int8-layer-select.patch`, `INT8_LAYERS` regex). Picks which linears get int8
activations and keeps the int8-weight lm_head off the path (it would otherwise refuse to load). Batch mode
defaults to `mlp` (74% of the FLOPs); `INT8_LAYERS=.` puts every linear on it. Single-user mode sets
`INT8_ACT=int8` with the default set `mlp|linear_attn|self_attn` for prefill only, excluding the lm_head, embedding
and MTP module, because int8 activations buy nothing for batch-1 decode.

**Asymmetric exports** (`patches/marlin-int8-asym-zp.patch`). Removes two asserts so zero-point uint4 AWQ exports
use the already-compiled `kS8 x kU4` kernel.

## Why it fits the hardware and the model

The RTX 3090's INT8 tensor-core rate is 4x its FP16-with-FP32-accumulate rate, and the card is power-capped at
250 W, so once a GEMM is math-bound the only lever left is a cheaper MMA. The weights are already 4-bit, so moving
to int8 activations changes only the activation side, and the per-token int8 quantization is cheap next to a GEMM
with 64 or more rows. It does not help batch-1 decode, which is weight-bandwidth bound.

## Results

All on one RTX 3090 (250 W cap), Qwen3.8-27B W4A16 AutoRound, HyperQwen's vLLM stack.

Batch mode, 64 concurrent, 128 in / 512 out, `vllm bench serve` random dataset, cumulative:

| Step | e2e output tok/s | steady-state decode tok/s |
|---|---|---|
| + fp16 recurrent state (before int8) | 707 | ~830 |
| + int8 activations, MLP (default) | 942 | ~1,094 |
| + int8 activations, every linear (`INT8_LAYERS=.`, needs `GPU_UTIL` below 0.972) | 1,042 | ~1,222 |

Single-user prefill, DFlash2 k = 15, prefix cache 1, seeded protocol, tok/s:

| Config | 1k | 4k | 16k | 51k |
|---|---|---|---|---|
| W4A16 (default) | 1,437 | 1,494 | 1,410 | 1,200 |
| `INT8_ACT=int8 INT8_LAYERS=mlp` | 1,638 | 1,696 | 1,587 | 1,320 |
| `INT8_ACT=int8` (all linears) | 1,845 | 1,937 | 1,791 | 1,423 |

Decode was unchanged (122 +- 5 vs 121 tok/s at one client, 3.2 tokens per step both ways). Quality is the int8
trade: GSM8K 95.0% against 96.5% for the fast variant, perplexity +4.1% (mostly prose, code flat), IFBench flat.
The 51k row gains least because the 16 full-attention layers grow to ~40% of prefill there. A torch profile of a
4k prefill was 79% Marlin GEMM time, which is why the GEMM dtype mattered most.

**Rejected: Marlin tile-table retuning** (`patches/marlin-tune-table.patch`, `VLLM_MARLIN_TUNE=1`, off by default).
A standalone sweep (min of rounds, burst clocks) showed +2-20% per GEMM over stock tiles at M = 2048 and 3-7% at
M <= 16, and exactly +0.4% end to end. Sustained 250 W throttling flattens the differences the bursts show, and
the rest of the gap is DRAM ramp on 16-92 MB reads. The wiring ships for cards running without a power cap.

## Tradeoffs and pitfalls

- **A kernel can benchmark well and compute garbage.** The unsigned-scale bug showed up only as nonsense output;
  always gate a new kernel path on output quality, not throughput.
- **Check the sign convention of your scales.** Any kernel that requantizes scales into an integer type must handle
  negative scales or fold the sign into the codes; symmetric GPTQ/AutoRound exports commonly have them.
- **Accuracy cost is real but small.** GSM8K -1.5 points and perplexity +4.1% for all-linear int8 prefill.
- **`INT8_LAYERS="mlp|linear_attn"` crashes** at the first forward, an inductor codegen bug with that mixed set on
  the pinned torch/vLLM; use `mlp` or the full default.
- **Memory headroom.** All-linear int8 in batch mode needs `GPU_UTIL` below 0.972.
- **Microbenchmarks at burst clocks lie under a power cap.** Tune and judge end to end, or with the clock pinned to
  the sustained rate (see [gpu-power-cap-throttles-microbenchmarks](../methodology/gpu-power-cap-throttles-microbenchmarks.md)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/hyperqwen>) — [Citation 1](<https://github.com/syv-ai/HyperQwen>), [Citation 2](<https://github.com/syv-ai/HyperQwen/blob/main/docs/optimizations.md>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<../hardware-os/prefill-gemm-power-throttling.md>)
- [SageAttention-style INT8 QK prefill attention](<../attention-kernels/int8-qk-sageattention-prefill.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<./pad-m-to-dodge-cublas-cliff.md>)
- [NVFP4 expert scale application tricks](<../quant-weights/nvfp4-expert-scale-handling.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)

<!-- END GENERATED REFERENCES -->
