---
id: native-fp4-block-scaled-mma
name: Native NVFP4/MXFP4 block-scaled tensor-core execution
category: quant-weights
secondary_categories:
  - gemm-gemv
summary: Run E2M1 weights directly on Blackwell's block-scaled FP4 tensor cores, either through
  cuBLASLt's NVFP4 W4A4 matmul with a load-time scale swizzle or through mma.sync kind::mxf8f6f4
  with NVFP4 checkpoints re-quantized to MXFP4 at load.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - mma.sync kind::mxf8f6f4.block_scale m16n8k32
  - cuBLASLt VEC16_UE4M3 block-scaled FP4 matmul
  - E2M1 x E4M3 / UE8M0 block scales
  - __nv_cvt_float2_to_fp4x2
model_features:
  - published NVFP4 (ModelOpt) checkpoints
  - dense decoder projections
  - MLP-only FP4 with FP8 elsewhere
models:
  - Qwen3.8-27B (nvidia/Qwen3.8-27B-NVFP4)
  - Qwen3.5-9B
  - Nanbeige4.3-33B (primitive-ai/Nanbeige4.3-33B-NVFP4)
  - Qwen4-35B-A3B
bottleneck: VRAM capacity
related:
  - per-tensor-fp8-via-block-scaled-mma
  - nvfp4-dp4a-integer-gemv
  - e2m1-to-e4m3-exact-upconvert
  - batch-invariant-gemm-numerics
  - two-bit-hadamard-scalar-ls-refit
  - tiled-gguf-mma-layout
  - hotness-split-native-mxfp4-cold-requant
  - exl3-qtip-trellis-quant
  - nvfp4-e2m1-bf16-shift-mask-decode
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-12
    result: "nvidia/Qwen3.8-27B-NVFP4 as MXFP4, RTX 5090: 304 tok/s at 8 in flight, 571 at 32 (Q4_K_M
      182, 321); top-1 agreement 197/213 vs Q4_K_M 207"
  - project: other:nanbeige
    status: superseded
    date: 2026-10-25
    result: ~45 tok/s on a 256-token greedy coding reply at short context, 43.86 tok/s live at 8K; no
      gain shown over the earlier llama.cpp Q5_K_M runner; later replaced as default by EXL3
  - project: q4x
    status: rejected
    date: 2026-12-03
    result: used RadixArk/Qwen4-35B-A3B-NVFP4 only as a reference (its modules_to_not_convert list);
      shipped trellis experts. No measured NVFP4-weight KL found (see Results)
lineage:
  origin: NVIDIA NVFP4 format and ModelOpt checkpoints; OCP Microscaling (MX) formats for MXFP4/UE8M0;
    cuBLASLt NVFP4 sample code from NVIDIA CUDALibrarySamples and Comfy-Org comfy-kitchen; SM120
    scale-layout notes from kekzl/imp. The NVFP4 -> MXFP4 power-of-two re-quant rule is original to
    pocket-engine.
  credit:
    - NVIDIA
    - Comfy-Org
    - kekzl (imp)
    - primitive-ai (Nanbeige NVFP4 pack)
    - RadixArk (Qwen4 NVFP4 pack)
    - project contributors (pocket-engine)
    - Codex agent (Nanbeige runner)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/v0.32.0/features/quantization/b12x/
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
    - https://huggingface.co/primitive-ai/Nanbeige4.3-33B-NVFP4
    - https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
    - https://raw.githubusercontent.com/Comfy-Org/comfy-kitchen/main/comfy_kitchen/backends/cuda/ops/cublas_gemm_nvfp4.cu
    - https://raw.githubusercontent.com/NVIDIA/CUDALibrarySamples/master/cuBLASLt/LtNvfp4Matmul/sample_cublasLt_LtNvfp4Matmul.cu
    - https://raw.githubusercontent.com/kekzl/imp/main/docs/internals/SM120.md
---

## What it does

Blackwell GPUs (here the consumer RTX 5090, sm_120a) have tensor-core instructions that take 4-bit E2M1 operands together with per-block scale factors and apply the scales inside the MMA. Running FP4 weights this way skips the software dequantization that Ampere and Hopper kernels need, and keeps 4.25-4.5 bits per weight in VRAM. That is what fits a 27B model at high batch, or a 33B dense model, on one 32 GB card.

Two of the project's projects used it, by two routes. pocket-engine wrote its own `mma.sync ... kind::mxf8f6f4.block_scale` kernel with FP4 weights times FP8 activations. The Nanbeige runner, a fork of DSX, called cuBLASLt's NVFP4 x NVFP4 (W4A4) matmul on the published checkpoint unchanged. The catch common to both: the instruction a hand-written kernel can most easily use wants MXFP4 (power-of-two UE8M0 scale per 32), while NVIDIA's published checkpoints are NVFP4 (E4M3 scale per 16 plus a per-tensor FP32 scale), so one side has to convert.

## How it works

### Route 1: E2M1 x MXFP8 through mma.sync (pocket-engine)

The instruction is `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`: A is E2M1 weights, B is E4M3 activations, each with one UE8M0 scale per 32 values along K.

- **Weight layout.** Weights reuse the tiled order of pocket-engine's 4-bit GGUF formats: chunks of 16 rows x 256 inputs, 8 k-steps of 32. Lane (g, t) holds inputs 32s + 8t .. 32s + 8t + 7 of rows g and g + 8 as one 32-bit word each. Inside a word, input i < 4 sits at bits 8i and input i >= 4 at bits 8(i - 4) + 4. Two masks then put four E2M1 codes into bits 5:2 of four bytes, the position where the instruction reads FP4 in its 8-bit operand slot. Decode costs two operations per four weights. After the 2,048 bytes of codes, each row stores 8 UE8M0 scales (one per k-step), giving 2,176-byte chunks (`FP4_CHUNK`) and 4.25 bits per weight.
- **Scale operands.** Each lane passes A's scale for row `g + 8 * (lane & 1)` and B's scale for its token `g`, the SM120 layout CUTLASS uses.
- **Activations.** B is the MXFP8 copy that pocket-engine's RMSNorm and activation kernels already write (row-major, scales in cuBLASLt's tiled layout), so no extra quantization pass is needed.
- **Prompt chunks.** Above 160 rows the kernel does not use mma.sync; tiles expand to MXFP8 and go to cuBLASLt. The expansion is exact because every E2M1 value under a power-of-two scale is representable in E4M3.
- **NVFP4 checkpoints.** This instruction cannot take E4M3 scales per 16, and the NVFP4-native `kind::mxf4nvf4` (m16n8k64) needs FP4 activations as well. So at load, `fp4_store32` re-quantizes each 32 values to MXFP4: compute amax, choose the smallest exponent `ex` with amax / 2^ex <= 6 (E2M1's maximum), then round each value to the nearest E2M1 code, ties to even. The OCP clipping rule (`floor(log2 amax) - 2`) was measured and came out worse. The checkpoint's per-tensor FP8 layers load like Qwen's FP8 ones, with the scalar spread over the block-scale grid. An FP4 output layer reads an FP8 copy of the final norm.
- **`--fp4` on a BF16 checkpoint** quantizes the MLP to FP4 and everything else to FP8.

### Route 2: NVFP4 W4A4 through cuBLASLt (Nanbeige runner)

The checkpoint `primitive-ai/Nanbeige4.3-33B-NVFP4` (22,070,410,112 bytes, 364 NVFP4 decoder matrices; embeddings, head and norms stay BF16) is used without re-quantization:

- **Scale swizzle at load.** `nb_swizzle` rewrites each [m, k/16] E4M3 scale tensor into the tiled block-scale layout that cuBLASLt's `VEC16_UE4M3` mode expects. The index function is `nb_sf(r, c, kc) = ((r/128)*(kc/4) + c/4)*512 + (r%32)*16 + ((r%128)/32)*4 + c%4`, which is CUTLASS's 128x4 SfAtom.
- **Activation quantization on the GPU.** `nb_quant` takes each 16-value group, stores `min(448, absmax * gs / 6)` as E4M3 into the swizzled position, and converts pairs with `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1, cudaRoundNearest)`.
- **Global scales.** The checkpoint's global scales are inverse scales. Each projection keeps its own weight and activation global scale and applies them as the cuBLASLt alpha.
- **Plans.** cuBLASLt descriptors, layouts and algorithms are built per row count and cached.
- A decode GEMV that dequantizes with `__nv_cvt_fp4x2_to_halfraw2` and an opt-in custom SIMT decode (`--simt-decode`) were also tried. The same branch carried an experimental 2-bit path (levels {-3,-1,1,3} per 128-weight block, least-squares scale refit, signed Hadamard on weights and activations), covered in [two-bit-hadamard-scalar-ls-refit](../quant-weights/two-bit-hadamard-scalar-ls-refit.md).

## Why it fits the hardware and the model

The RTX 5090 has 32 GB, and both target models only fit at around 4 bits: Qwen3.8-27B's NVFP4 weights take 19.8 GB, Nanbeige-33B's 22 GB. The block-scaled MMA applies the scales in hardware, so the per-weight decode cost drops to a couple of mask operations (route 1) or zero (route 2).

Route 1 runs at the FP8 tensor-core rate because B is E4M3; the faster FP4 x FP4 rate needs `kind::mxf4nvf4` with FP4 activations, which would matter only at large row counts (pocket-engine sends anything over 160 rows to cuBLASLt anyway). At decode batch sizes the kernel is memory-bound, so the weight bytes matter more than the MMA rate.

None of this exists before Blackwell. On sm_86 and sm_90, FP4 weights need a software decode ([nvfp4-e2m1-bf16-shift-mask-decode](../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md), [nvfp4-dp4a-integer-gemv](../gemm-gemv/nvfp4-dp4a-integer-gemv.md)) or an upconvert to FP8 ([e2m1-to-e4m3-exact-upconvert](../quant-weights/e2m1-to-e4m3-exact-upconvert.md)).

## Results

pocket-engine, Qwen3.8-27B on an RTX 5090 (`--memory-fraction 0.96`, the card also drives a desktop), accuracy on 213 picks against Transformers with ~3,300-token prompts:

| Qwen3.8-27B | Top-1 agreement (of 213) | Median, p95 log-prob difference |
|---|---|---|
| NVFP4 checkpoint, re-quantized to MXFP4 | 197 | 0.0053, 0.42 |
| Q4_K_M (GGUF) | 207 | 0.0019, 0.17 |
| Qwen3.8-27B-FP8 (on an H100) | 209 | 0.0009, 0.088 |

| Requests in flight | NVFP4 as MXFP4 (tok/s) | Q4_K_M (tok/s) |
|---:|---|---|
| 1 | 56 | 52 |
| 8 | 304 | 182 |
| 16 | 455 | 250 |
| 32 | 571 | 321 |
| 64 | 551 (1.9 s) | 335 (1.8 s) |

27 requests fit beside the NVFP4 weights and 41 beside Q4_K_M. Qwen3.5-9B with `--fp4` agrees on 201 of 220 picks and serves 149, 858, 1,337, 1,837 and 2,477 tok/s at 1, 8, 16, 32 and 64 in flight; with `--fp8` the same figures are 100, 684, 1,171, 1,785 and 2,457. FP4 is the fastest format in pocket-engine and the least accurate.

Nanbeige runner, Nanbeige4.3-33B on an RTX 5090: about 45 output tok/s on a 256-token greedy Python coding reply at short context, and 43.86 tok/s through the live API at 8K context. The README says plainly that this does not show an improvement over the prior llama.cpp Q5_K_M runner; the pack is 22.07 GB against 23.50 GB for Q5_K_M, so the smaller weights alone could not double decode speed. The custom SIMT decode measured about 39 tok/s and stayed opt-in. CUDA-graph and ordinary execution produced the same 256 output tokens. Later in the same repo, the NVFP4 path with a DP4A decode GEMV (`nvfp4-dp4a` in `cards/nanbeige-exl3-2.5bpw/benchmarks/goal-quant-release-summary.json`) measured 54.37 tok/s serial on the coding workload at PPL 10.36, against EXL3 2.5 bpw at 60.78 tok/s and PPL 12.76 (both with INT8 prefill, 3-bit KV and a 4-bit head). NVFP4 kept a large prefill lead: a cold 16,384-token retrieval prompt prefilled at 1,931.84 tok/s with NVFP4 against 920.93 tok/s with EXL3 (`README.nanbeige.md` at the tested revision). EXL3 became the default for decode speed.

q4x (Qwen4-35B-A3B on 2x RTX 3090) never ran native FP4, since sm_86 has none. It read `RadixArk/Qwen4-35B-A3B-NVFP4` for its sensitivity list (only routed experts are quantized) and chose Hadamard + trellis experts instead. **Correction to the harvest record q4x-repo#96:** it reported "live nvfp4 0.02431 Prose+Long KL vs 0.02049 for qwen4-best". In `docs/QUANTIZATION.md` the 0.02431 row is `qwen4-best.q4x` with `kv=nvfp4`, meaning trellis weights with an NVFP4 KV cache, not RadixArk's NVFP4 expert weights. No measured KL for NVFP4 expert weights was found in q4x, so the slug's one-liner claim that "official NVFP4 expert checkpoints measured worse KL than trellis" is not backed.

## Tradeoffs and pitfalls

- **Scale-format mismatch costs accuracy.** Forcing NVFP4's E4M3 scale per 16 onto a power-of-two scale per 32 loses precision; pocket-engine's 197/213 against Q4_K_M's 207/213 is that cost. A kernel using `kind::mxf4nvf4` with FP4 activations could keep NVFP4 scales exact, at the price of quantizing activations to FP4.
- **Smallest power of two, not OCP's rule.** Choosing the smallest exponent that keeps amax within 6 (no clipping) beat the OCP `floor(log2 amax) - 2` rule, which clips the block maximum.
- **cuBLASLt picks different algorithms for different M.** Batched and sequential prefill diverged, and the differences grew through the network, until the Nanbeige runner fixed the multiplication shape at 32 tokens. After that a 25-token and a 250-token prompt gave bit-identical final logits across all 166,912 vocabulary entries. See [batch-invariant-gemm-numerics](../numerics/batch-invariant-gemm-numerics.md).
- **Block-scaled heuristics need the scale pointers.** cuBLASLt returns INVALID_VALUE from the heuristic query unless the A and B scale pointers are set on the descriptor (from imp's SM120 notes).
- **Global scales in the published pack are inverse scales.** Treating them as forward scales gives silently wrong outputs; each projection needs its own weight and activation pair.
- **MXFP8 expansion VRAM.** pocket-engine's prompt path expands tiles to MXFP8; that expansion did not fit the 5090's VRAM for 27B when first tested.
- **No vendor quality numbers.** primitive-ai published no BF16 drift numbers for the Nanbeige pack, so local smoke checks established execution, not retained quality.
- **Profiling.** The Nanbeige host denied access to NVIDIA performance counters, so its kernels were tuned without ncu.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [b12x Linear and MoE Backends - vLLM](<https://docs.vllm.ai/en/v0.32.0/features/quantization/b12x/>)
- [RadixArk/Qwen4-35B-A3B-NVFP4](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>)
- [primitive-ai/Nanbeige4.3-33B-NVFP4](<https://huggingface.co/primitive-ai/Nanbeige4.3-33B-NVFP4>)
- [NVIDIA RTX BLACKWELL GPU ARCHITECTURE](<https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf>)
- [Comfy-Org/comfy-kitchen](<https://raw.githubusercontent.com/Comfy-Org/comfy-kitchen/main/comfy_kitchen/backends/cuda/ops/cublas_gemm_nvfp4.cu>)
- [NVIDIA/CUDALibrarySamples](<https://raw.githubusercontent.com/NVIDIA/CUDALibrarySamples/master/cuBLASLt/LtNvfp4Matmul/sample_cublasLt_LtNvfp4Matmul.cu>)
- [kekzl/imp](<https://raw.githubusercontent.com/kekzl/imp/main/docs/internals/SM120.md>)

## Related techniques

- [Per-tensor FP8 GEMM through the full-rate block-scaled MMA with unit scales](<../gemm-gemv/per-tensor-fp8-via-block-scaled-mma.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<./e2m1-to-e4m3-exact-upconvert.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<./two-bit-hadamard-scalar-ls-refit.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<./nvfp4-e2m1-bf16-shift-mask-decode.md>)

<!-- END GENERATED REFERENCES -->
