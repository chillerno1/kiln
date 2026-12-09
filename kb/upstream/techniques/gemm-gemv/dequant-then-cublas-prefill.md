---
id: dequant-then-cublas-prefill
name: Dequantize to F16 then run cuBLAS GEMM for large prefill chunks
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - quant-weights
  - low-level-gpu
summary: For prefill chunks of hundreds to thousands of tokens, expand each quantized weight matrix
  to F16 in a scratch buffer with a fast, wide-store dequant kernel and multiply with cuBLAS FP16
  tensor-core GEMMs (FP32 accumulate), so the quantized format needs no custom GEMM; the dequant
  kernel's store width decides whether this is fast.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU0 PCIe x16, GPU1 x4) + i7-12700K + 128 GB DDR4-3200
hardware_features:
  - HMMA.16816.F32 tensor cores via cuBLAS (ampere_s16816gemm_fp16)
  - coalesced 16-byte global stores
  - warp shuffles (__shfl_xor)
  - PCIe host-to-device streaming
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120"
  - Hadamard-128 rotated T16 trellis experts
  - IQ codebook GGUF experts (IQ1_S / IQ2_XS / IQ2_S)
  - experts streamed from host RAM during prefill
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - fused-dequant-tiled-prefill-gemm
  - int8-imma-q8-0-prefill-gemm
  - tensor-core-prefill-dense-projections
  - t16-trellis-codebook
  - hadamard-128-expert-rotation
  - prefill-expert-streaming-across-multiple-host-links
  - prefill-expert-streaming-staging-buffers
  - nsys-graph-node-hotspot-ranking
  - mmq-int8-tensor-core-gguf-gemm
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "IQ dequant rewrite: 3000-token prefill 10.5 -> 7.68 s, 50 tokens 2.81 -> 1.55 s on 2x RTX
      3090; T16 dequant 213-249 -> 611-660 GB/s, T16 prefill 388 -> 415-432 tok/s"
lineage:
  origin: original to dsx; dequantize-then-vendor-GEMM is the common fallback in GGUF engines, but no
    outside source was cited for dsx's kernels or routing, and the dequant fixes came from dsx's own
    nsys profiles
  credit:
    - DSX Dev 3 (prefill profiling and IQ dequant fix)
    - dsx agents (T16 dequant rewrite, the tested revision)
    - Codex prefill-1000 session (warp Hadamard, fixed-bit expansion)
    - the project team (flagged the ~6 s short-prompt prefill as a bug)
  confidence: high
  source_urls: []
---

## What it does

At prefill the matmuls have M in the hundreds or thousands of tokens and are compute-bound on a GPU, so the quantized
weight format no longer needs a bandwidth-optimized GEMV. dsx takes the simplest route: for each weight matrix it
expands the quantized bytes (Q8_0 or IQ GGUF blocks, or dsx's T16 trellis codes) to an F16 copy in a scratch buffer,
then calls `cublasGemmEx` with F16 inputs, FP32 accumulation and FP32 output. Any format gets tensor-core prefill
for the cost of one dequant kernel per format, and cuBLAS supplies the GEMM tuning.

The catch dsx found is that the dequant kernel itself can become the bottleneck and hide behind something else. In
DeepSeek-V4.1-Flash prefill, nearly every one of the 384 experts per layer is touched even by short prompts (6 picks
per token), so about 100 GB of non-resident experts stream to GPU0 and are expanded no matter how short the prompt.
A dequant kernel writing F16 at 130 GB/s looked like slow PCIe until nsys separated them.

## How it works

**Routing in prefill.** `nvidia/src/gpumodel/prefill.rs` documents the plan: dense weights are dequantized to F16 per
layer and multiplied with cuBLAS (FP32 accumulation); routed experts run as one grouped GEMM per expert over the
tokens routed to it. Experts that no GPU holds are copied in from the hugepage RAM arena (or the mmapped file),
split between GPU0 and any auxiliary GPUs whose links are as fast, in proportion to link bandwidth, then dequantized
and multiplied there. `Gpu::gemm_f16` computes `y[rows][ldy] (f32) = x[rows][inp] (f16) . W[out][inp]^T (f16)` as the
column-major `y^T = W . x^T` with `CUBLAS_OP_T, CUBLAS_OP_N`, which cuBLAS runs as `ampere_s16816gemm_fp16_*` or
`s1688gemm_fp16_*` (HMMA with FP32 accumulate).

**Dequant kernels, wide stores.** All three rewrites follow one rule: one thread decodes a whole group of weights and
writes it with 16-byte stores, instead of one thread per weight with 2-byte stores.

- `dequant_f16_iq8` (the tested revision) handles the IQ codebook types. One thread takes an 8-weight group, decodes the
  group's scale, grid entry and signs once, and does one 16-byte store. For GPU-resident repacked IQ1_S / IQ2_XS /
  IQ2_S the old path rebuilt the whole GGUF block per weight, 0.9-1.6 ms per 2304 x 5120 matrix; the new one takes
  50-78 us, and plain GGUF blocks went from 90-130 to 46-107 us.
- `dequant_t16_f16` (commit [revision omitted]) handles the T16 trellis experts. One thread owns one 16-weight tile row: three
  32-bit loads give the 64-bit window covering all 16 trellis states, the thread computes their codebook values and
  writes two 16-byte stores. A warp covers 32 tiles of one output row. The old kernel used one thread per weight with
  runtime-modulo window arithmetic. Launch grid `(ceil(kin / 512), nout / 16)`, block 512.
- `dequant_t16_f16_specialized` (`DSX_T16_SPECIALIZED_DQ=1`) is the same kernel templated on the bit width K, so
  shifts and masks are constants.

**Hadamard in the prefill path.** T16 experts are stored Hadamard-128 rotated, so prefill applies the rotation to
activations. `DSX_T16_WARP_HAD=1` does the 128-point transform with 4 values per lane and `__shfl_xor` butterflies
across the warp, with no `__syncthreads`, instead of a block-barrier version.

**The alternative it beat for few-token experts.** `DSX_PRE_DEV_NT` (off by default) sends GPU0-resident experts with
at most N tokens in a chunk through decode's T16 kernels instead. The cost model in its comment: at 6 tokens,
dequant + GEMM costs about 110 us per expert (three F16 copies of the weights at ~640 GB/s) plus ~10 launches, while
the decode kernels read the expert's ~7.4 MB once per token at about 15 us each. On the test machine at 60-1024 tokens it was no
faster, because the dequant overlaps the link's copies anyway, and its int8 activations cost KL 0.1965 -> 0.2010.

## Why it fits the hardware and the model

The RTX 3090 does FP16 tensor-core math with FP32 accumulation at half rate on GeForce (71 dense TFLOPS against 142 with
FP16 accumulate, from the GA102 whitepaper as quoted in `docs/budget-102.md`), which is still far above what an
int-dot GEMV reaches at M = 3000. Above about 76 FLOP per byte a 3090's FP32-accumulate GEMM turns compute-bound,
so a 60-token turn (M ~ 60) stays bandwidth-bound while a 3000-token chunk does not. The F16 expansion triples
weight bytes in VRAM traffic (the quantized read plus an F16 write plus the F16 read by cuBLAS), which is fine only
if the dequant kernel streams near peak: 611-660 GB/s out of the 3090's ~936 GB/s.

The model makes it matter. DeepSeek-V4.1-Flash prefill streams most experts through the GPU per layer, so the
dequant runs on nearly all expert bytes, roughly 28,000 calls per long prompt. Any per-weight inefficiency in it
multiplies across the whole model.

## Results

All on the test machine (2x RTX 3090, GPU0 on x16, GPU1 on x4, i7-12700K, 128 GB DDR4-3200).

| Change | Measurement | Before -> after |
|---|---|---|
| IQ dequant, one thread per 8-weight group (3f42d90) | Unsloth UD-IQ1_M, A-B-B-A prefill wall time | 50 tokens 2.81 -> 1.55 s; 340 tokens 6.28 -> 4.03 s; 1000 tokens 8.23 -> 5.68 s; 3000 tokens 10.5 -> 7.68 s (285 -> 390 tok/s) |
| same | logits and Lucebox KL | identical (KL 0.277178); decode unchanged |
| T16 dequant, one thread per 16-weight tile row ([revision omitted]) | bench/t16_dequant.cu, 4096 x 2048 | 213-249 -> 611-660 GB/s (2.5-3.0x), identical output at K 1.5 / 2 / 2.5 |
| same | engine T16 prefill | 388 -> 415-432 tok/s; 60-token turn 1.92 -> 1.62 s |
| DSX_T16_WARP_HAD + DSX_T16_SPECIALIZED_DQ (opt-in) | warm 8K-token prefill, 8K chunk | 981.32 -> 993.05 tok/s |

Before the T16 fix, nsys showed `dequant_t16_f16` taking 3.62 s of 6.60 s kernel time (28,440 calls at 127 us), writing
F16 at about 130 GB/s. Before the IQ fix, a 340-token prefill spent 8.4 s of GPU time in `dequant_f16` (25,260 calls at
333 us) with the host-to-device copies running underneath. The 130 GB/s figure is from the engine trace and the
213-249 GB/s figure from the isolated bench; both describe the old kernel. The session transcript that reported the IQ fix
quoted the long-prompt rate as 288 -> 383 tok/s (the commit message says 285 -> 390 tok/s at 3000 tokens) and put
the attainable F16 write rate near 900 GB/s. Before the T16 fix, T16 prefill trailed the dsx-ud (IQ) build by about
9%, which is what sent the profile back to `dequant_t16_f16`.

The cuBLAS GEMMs themselves are a large share of long prefills: in a 3000-token prefill trace, 1.43 s of GPU0's 3.67 s
busy time was FP32-accumulate HMMA (cuBLAS `s16816gemm_fp16` plus dsx's sparse attention), 0.38 s of it with the PCIe
link idle. That is what makes "gpu-unlock" (lifting GeForce's half-rate FP32-accumulate limit) a prefill-only lever,
bounded at 0.13-0.48 s (2.5-9%) at a 1.5x GEMM speedup.

In the opt-in profile, fixed-bit expansion added little beyond the warp Hadamard in a 3K screen; the 8K prefill
checkpoint stacked these with buffer reuse and fused gate/up post-processing to reach 1,007.84 tok/s.

qfnx uses the same split ("Q8 -> f16 + cuBLAS for prefill", `docs/ENGINE_STATUS.md`), with its own Q8_0 GEMVs for
T <= 16.

## Tradeoffs and pitfalls

- **A slow dequant masquerades as slow PCIe.** dsx carried a "~13 GB/s PCIe" figure for GPU0 prefill copies; it was
  the IQ dequant kernel. The link's real rate was 24.7 GB/s. Look at the kernel rows in nsys before blaming the link.
- **One thread per weight with 2-byte stores is the anti-pattern.** It hit twice: the IQ kernel, then the T16 kernel
  written the same way, named as the next fix in the same profile. Decode groups per thread and store 16 bytes.
- **Rebuilding a GGUF block per weight** (the old repacked-IQ path) cost 0.9-1.6 ms per expert matrix. Decode shared
  per-block state (scale, grid entry, signs) once per group.
- **Routing short prompts through the decode kernels was slower** and was dropped (`DSX_PRE_DEV_NT` stays 0), and its
  int8 activations cost KL.
- **VRAM cost.** The F16 scratch for an expert or a dense layer competes with resident experts; dsx's 8K-chunk
  profile had to reuse buffers to win back 1.91 GB of resident experts.
- **First-prefill benchmark trap.** A fresh `dsx gen` pays about 0.43 s of lazy CUDA module loading in its first
  prefill; server turns are the reference for short prompts.
- **When not to use it.** Small M (a 60-token turn) is bandwidth-bound and pays the F16 round trip for nothing; a fused
  dequant-in-GEMM kernel or the int8 path wins there (see [fused-dequant-tiled-prefill-gemm](<./fused-dequant-tiled-prefill-gemm.md>),
  [int8-imma-q8-0-prefill-gemm](<./int8-imma-q8-0-prefill-gemm.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<../prefill-batching/prefill-expert-streaming-staging-buffers.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)

<!-- END GENERATED REFERENCES -->
