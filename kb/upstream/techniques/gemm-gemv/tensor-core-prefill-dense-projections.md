---
id: tensor-core-prefill-dense-projections
name: Tensor-core GEMMs (INT8 or bf16) for prefill dense projections
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - numerics
summary: Prefill is compute-bound at every batch size, so route its dense projections, including the
  small router, shared-expert gate, GDN a/b and sparse-attention indexer matrices, to
  INT8-activation or bf16 tensor-core GEMMs instead of decode GEMVs or f32 SGEMM; keep the exact f32
  paths for decode.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - INT8 tensor cores (IMMA m16n8k32)
  - BF16 tensor cores via cuBLAS
  - W4A8 Marlin path in vLLM
model_features:
  - shared expert with sigmoid gate
  - MoE router over 512 experts
  - Gated DeltaNet in_proj a/b
  - QSA sparse-attention indexer
  - hyper-connections
  - W4A16 dense model
models:
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B (W4A16 AutoRound)
bottleneck: compute
related:
  - int8-imma-q8-0-prefill-gemm
  - exact-fp32-router-bf16-hi-lo-split
  - exact-fp32-router-ffma-tiny-m
  - dequant-then-cublas-prefill
  - token-count-kernel-dispatch
  - marlin-w4a8-int8-activation
  - mmq-int8-tensor-core-gguf-gemm
  - layer-major-whole-prompt-moe-prefill
  - gdn-chunked-wy-tensor-core-prefill
  - sparse-attention-tensor-core-prefill
  - prefill-gemm-power-throttling
  - q8-0-planar-dp4a-gemv
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "2x RTX 3090: router + shared expert 20% -> 4% of 8K prefill time; prefill 256 / 2048 / 8192
      tokens 1,014-1,059 / 2,125 / 2,161-2,223 tok/s (v2 ~336-521) with the rest of the prefill
      rework"
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: "1x RTX 3090 (250 W cap): prefill +27-30% (1,494 -> 1,937 tok/s at 4K), +19% at 51K (1,200
      -> 1,423); decode unchanged 122 vs 121 tok/s; GSM8K 95.0 vs 96.5, PPL +4.1%"
lineage:
  origin: The int8-activation prefill switch is HyperQwen's (syv-ai, a vLLM patch series for
    Qwen3.8-27B on one RTX 3090), reusing its batch mode's W4A8 path. The qfnx prefill projections
    (IMMA Q8_0 GEMMs, bf16 cuBLAS for the small projections, hi/lo split router) are original to
    qfnx, built by the project's agent sessions.
  credit:
    - syv-ai / Mads Henrichsen and HyperQwen contributors
    - qfnx sessions (project contributors Opus 'qfn-claude' + Codex 'qfn-codex', orchestrated from Antigravity)
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Decode runs each projection on one or a few token rows, so its kernels are weight-streaming GEMVs, often with exact
f32 activations. Prefill runs the same projections on hundreds or thousands of rows at once, which makes them
compute-bound. Once the big MoE or dense GEMMs in prefill are fast, the leftovers show up: small projections that
still go through decode-style kernels or f32 SGEMM, and big projections whose activation dtype keeps them on the
slower tensor-core rate. This technique moves every prefill projection onto tensor cores at the fastest dtype the
quality budget allows:

- **Large quantized projections**: INT8 activations against INT8 / 4-bit weights on INT8 tensor cores (qfnx's IMMA
  Q8_0 GEMMs; HyperQwen's `INT8_ACT=int8` W4A8 path).
- **Small bf16 projections** (router, shared-expert gate, GDN a/b, QSA indexer qk): round `x` to bf16 once and use
  cuBLAS bf16 tensor-core GEMMs with f32 accumulation, weights used as stored.
- **Router logits that must match decode's top-k**: split `x` into bf16 hi + lo parts and run two bf16 GEMMs, for
  near-f32 accuracy on tensor cores.

## How it works

**qfnx (`crates/qfnx-cuda/src/ops/dense.rs`), used for chunks of `t > 16` tokens:**

- `gemm_bf16_prefill(mats, x, t)`: one `f32_to_bf16` kernel rounds `x [t, 2560]` into scratch, then one cuBLAS bf16
  GEMM (f32 accumulate) per matrix `(w, y, rows, ldy)`. Used for the router + shared-expert gate, GDN `in_proj` a/b and
  the QSA indexer qk. Numerics: `x` rounded to bf16 (relative 2^-9 per element); decode keeps exact f32-activation
  kernels. The first version had converted bf16 weights to f32 and called SGEMM.
- `router_prefill`: `split_bf16` writes `x = hi + lo` (two bf16 parts, ~16 mantissa bits), then 4 cuBLAS GEMMs
  (hi and lo against the 512-expert router and against the shared gate) and 2 adds. Relative error ~1e-5 of the
  logit scale vs exact f32 `router_logits`, so top-10 selection matches decode except at near-exact ties. Follow with
  `router_topk`.
- `shared_expert_prefill`: Q8_0-quantize `x`, gate and up in one `gemm_q8_imma` launch into f32 scratch, SwiGLU fused
  with Q8_0 quantization of the hidden, then down with the `sigmoid(sh_logit[t])` scale in its epilogue: 4 launches.
  It reuses an idle prefill buffer (`gdn_qkv`) as gate/up scratch.
- `gemm_q8_imma`: INT8 tensor-core GEMM for Q8_0 weights, 64- or 128-row tiles (`imma_m64` / `imma_m128`), up to three
  matrices per launch sharing the activation, 3-stage shared-memory pipeline.
- Hyper-connection prefill sites use cuBLAS BF16 GEMMs with fused activation kernels.

**HyperQwen `INT8_ACT=int8`.** Single-user mode had stayed W4A16 because int8 activations buy nothing for batch-1
decode. A torch profile of a 4K prefill on the dflash2 stack was 79% Marlin GEMM time (15 ms of GPU idle in 2.05 s),
so the GEMM dtype decided prefill speed. The switch borrows batch mode's W4A8 tensor-core path for every linear in the
default set `mlp|linear_attn|self_attn`, except the int8-weight lm_head / embed and the MTP module. Decode keeps W4A16.

## Why it fits the hardware and the model

On the RTX 3090, dsx's ISA microbenchmarks (docs/t16.md, "Decode cost model") measured ~820 MACs per SM per clock
for int8 `mma m16n8k32` against ~205 for f16 `mma m16n8k16` with f32 accumulation (GeForce parts run f32-accumulate
half-precision MMA at half rate), so a prefill GEMM that can take int8 activations has up to 4x the math rate of an
f16/bf16 one with f32 accumulation. Small
projections like a 2560 x 512 router or a 2560 x 1 gate are trivial per token but sit on the critical path for every
prefill chunk; on CUDA cores in f32 they took a fifth of qfnx's 8K prefill.

The model features matter: Qwen3.8-Flash-Next has a 512-expert router, a sigmoid-gated shared expert, GDN gating
projections and a sparse-attention indexer, all small dense matrices beside the routed experts; Qwen3.8-27B is a
dense W4A16 model whose prefill is almost entirely GEMM.

Decode should not follow: at one row the kernels are bandwidth-bound and int8 activations only add error.

## Results

| Project | Setting | Measured |
|---|---|---|
| qfnx (2x RTX 3090, local profile) | router + shared expert share of 8K prefill | 20% -> 4% |
| qfnx (the test machine, no prefix cache, whole prefill rework incl. IMMA dense, bf16 small projections, fused HC, GDN scan, QSA 2.9x) | 256 / 512 / 2048 / 8192 tokens | 1,014-1,059 / 1,467 / 2,125 / 2,161-2,223 tok/s, vs v2 ~336-521 tok/s |
| qfnx (same round, decode side) | T=1, verify, MTP spec | T=1 15.04 ms; verify T=4 25.19 -> 23.64 ms; spec 112.4 -> 118.8 tok/s |
| HyperQwen (1x RTX 3090, dflash2 k=15, PC=1, seeded protocol) | prefill tok/s at 1K / 4K / 16K / 51K | W4A16 1,437 / 1,494 / 1,410 / 1,200; `INT8_LAYERS=mlp` 1,638 / 1,696 / 1,587 / 1,320; all linears 1,845 / 1,937 / 1,791 / 1,423 (+27-30%, +19% at 51K) |
| HyperQwen | decode, quality | 122 ± 5 vs 121 tok/s (3.2 tok/step both); GSM8K 95.0% vs 96.5, PPL +4.1% (mostly prose, code flat), IFBench flat |

The qfnx speedup numbers belong to a whole round of prefill changes (snap-prefill3, Round 3): direct INT8
tensor-core Q8_0 projections, a 2-wave GDN chunk scan tuned for the 3090's 82 SMs, a 2.9x faster QSA sparse-attention
prefill and a fused hyper-connection norm + down projection. Only the 20% -> 4% share is attributed to the projection
routing alone.

## Tradeoffs and pitfalls

- **Quality**: int8 activations are lossy. HyperQwen pays GSM8K -1.5 points and PPL +4.1%; keep it opt-in for
  single-user mode, and run a KL or task gate before making it default. qfnx limits int8 activations to Q8_0 matrices
  and keeps bf16 (2^-9 relative per element) for the small ones.
- **Router selection must match decode.** A plain bf16 router GEMM can flip top-k choices relative to decode's f32
  logits; qfnx's hi/lo split brings the error to ~1e-5 of the logit scale so prefill and decode route the same except at
  ties. This matters for prefix caching and for speculative verify, where prefill-computed KV must equal decode's.
- **Long context shifts the bottleneck**: HyperQwen's 51K row gains least because the 16 full-attention layers grow
  to ~40% of prefill there, which no GEMM dtype helps.
- **Benchmark honesty**: HyperQwen's prefill numbers needed a harness fix (seeded prompts) before they meant anything.
- **Q8_0 ceiling**: qfnx's Q8_0 prefill GEMMs reach ~36-40% of int8 peak; the per-32-element scale FMAs cap any Q8_0
  kernel near 45%.
- Scratch reuse (the idle `gdn_qkv` buffer) keeps VRAM flat but ties the shared-expert step to the buffer's lifetime
  in the layer; check sizes (`ensure!` on `w_f16.bytes`) when chunk sizes change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<./exact-fp32-router-bf16-hi-lo-split.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<./dequant-then-cublas-prefill.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<./marlin-w4a8-int8-activation.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<../attention-kernels/sparse-attention-tensor-core-prefill.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<../hardware-os/prefill-gemm-power-throttling.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)

<!-- END GENERATED REFERENCES -->
