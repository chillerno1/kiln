---
id: fused-dequant-tiled-prefill-gemm
name: Tiled prefill GEMM that decodes quantized weights into shared-memory tiles
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - moe
  - quant-weights
summary: Prefill MoE and dense GEMMs decode the stored weight format (T16/EXL3 trellis, FP8, MXFP4,
  codebooks) once per tile into shared memory, LDS or MMA fragments and reuse that tile across 64 or
  more tokens on tensor cores or MFMA, so no FP16 copy of the matrix is ever written to VRAM and the
  decode cost is amortized over many tokens.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - AMD Instinct MI325X (gfx942, CDNA3)
hardware_features:
  - mma.sync m16n8k16 f16
  - mma.sync m16n8k32 u8.s8 INT8
  - MFMA bf16
  - cp.async
  - LDS double buffering
  - __launch_bounds__ register cap
model_features:
  - MoE with uneven tokens per expert in prefill
  - experts stored as EXL3/T16 trellis
  - FP8 / MXFP4 / fitted codebook experts
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - dequant-then-cublas-prefill
  - hot-expert-grid-split
  - layer-major-whole-prompt-moe-prefill
  - int8-imma-q8-0-prefill-gemm
  - exl3-trellis-mma-decode-gemv
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - batch-invariant-gemm-numerics
  - noise-injection-error-probes
  - token-count-kernel-dispatch
  - int8-mma-small-batch-verify-gemm
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-25
    result: Warm 8K prefill 1004.4 -> 1050.0 tok/s (+4.6%), 2x RTX 3090 (the test machine), 8,000-token
      prompt; per matrix 1.5x (gate/up) and 2.0-2.3x (down) faster than dequant + cuBLAS at 8-32
      tokens, 0.92-0.97x at 1024
  - project: dsx (dsx-amd MI325X runner)
    status: default
    date: 2026-10-18
    result: Prefill 1,840 / 1,640 / 1,160 tok/s at 4K / 16K / 128K-token prompts on one MI325X
  - project: q4x
    status: default
    date: 2026-12-04
    result: 4K-prompt MoE prefill 348.4 -> 142.3 ms on GPU0 and -> 124.1 ms on GPU1 (2x RTX 3090); whole
      prefill 3.2K-3.6K tok/s
  - project: qfnx
    status: default
    date: 2026-12-08
    result: RTX 5090, 2048-token layer (200 experts, Zipf 1.0, 17,153 rows) 19.8 -> 1.28 ms; the test
      machine (2x 3090) 8192-token prefill 521 -> 1,520 tok/s, eval KL unchanged (0.00783)
lineage:
  origin: Decode-inside-the-GEMM for quantized weights is a common pattern (Marlin, ExLlamaV3 and
    llama.cpp's MMQ all avoid a dequantized copy). Each of these kernels was written in the
    project's projects; qfnx's direct INT8 version was also prompted by persano's Dangerous-Strata
    fork, which already ran an INT8 tensor-core expert GEMM for prefill on sm_86 (STRATA_I8_MMA=1,
    the tested revision).
  credit:
    - dsx sessions (project contributors)
    - dsx-amd session (project contributors)
    - q4x agents
    - qfnx agent team
    - persano (Dangerous-Strata)
    - Niko1221 (Strata)
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/persano/Dangerous-Strata
    - https://github.com/turboderp-org/exllamav3
---

## What it does

In prefill, each routed expert (or dense projection) sees many tokens at once. A decode-oriented kernel decodes
the compressed weights on every call and multiplies them with one or a few tokens. A prefill path built from
those kernels redoes the weight decode for every small group of tokens, and the decode ALU becomes the limit. The
other common fallback, used by dsx before this change, expands the whole expert to FP16 in VRAM
(`dequant_t16_f16`, about 34 us per matrix on a 3090) and calls cuBLAS. That writes and reads back an FP16 copy of
every matrix that is streamed in.

The tiled prefill GEMM keeps the weights in their stored format until they are inside the SM. A CTA takes a tile of
output columns and a block of tokens (64 x 64 in dsx and q4x, 64 rows x 128 tokens on AMD, up to 64 token rows in
qfnx), decodes its slice of the weights once into shared memory, LDS or MMA fragments, and multiplies it with every
token in the block on the tensor cores. The decode cost is paid once per tile and amortized over 64 or more tokens,
and the FP16 matrix never exists in global memory.

## How it works

The four implementations share one structure: token rows grouped per expert (CSR lists or flat expert-by-expert
batches), a CTA or warp owning a slab of output columns, an inner K loop that decodes one K slice of weights, and
tensor-core MMAs over all tokens of the block. They differ in operand precision and where the decoded tile lives.

**dsx, CUDA (`t16_gemm_f16`).** Each block covers 64 tokens x 64 outputs, or 32 outputs when 64 would leave most
SMs idle. Per step it decodes a 64-input slice of the T16 trellis into shared memory as FP16 and runs `mma.sync`
with FP16 inputs and FP32 sums. Experts with more than `DSX_T16_FUSED_GEMM_MAX` (768) tokens keep dequant + cuBLAS,
because at 1024 tokens cuBLAS is slightly faster.

**dsx-amd (`mm2`, MI325X).** A block is 64 weight rows x 128 tokens with 256 threads. Each of the four waves owns 16
weight rows across all 128 tokens (8 MFMA columns of 16). K advances 32 at a time through double-buffered LDS
(`Ws[2][64][32+8]`, `Xs[2][128][32+8]`, padded rows). Weights are decoded to bf16 together with their scales (FP8
with E8M0 blocks, MXFP4 with E8M0 rows, e4m3 codebook rows times a multiplier). The activations are bf16 copies of
the FP8-quantized activation values. FP8 values fit exactly in bf16, so the products are exact and accumulate in
FP32 with no per-K-block rescaling. Grouped MoE uses host-side token counts; each launch packs a job index, row
block and token block into one int per block.

**q4x (`trellis_n64_mma_prefill64_impl`).** For 2,048-token chunks, the CSR token list of each expert is processed
in M64 blocks. Four warps share a double-buffered FP16 activation tile `s_x[2][64][16]` (4 KB) staged with 16-byte
`cp.async`, and each decoded EXL3 fragment (`exl3_dq8`) feeds 8 MMAs (`mma.sync.m16n8k16`). The kernel has no
split-K and no shared-memory reduction barriers. Experts with many tokens are split along M across `grid.z = 4`
(see [hot-expert-grid-split](<../moe/hot-expert-grid-split.md>)). The CSR grouping kernel `moe_group_unique_csr` had a 2,048-slot shared-memory cap that
had to be removed for 2,048-token chunks.

**qfnx (`T16Prefill`, INT8).** This version goes further and keeps the decode path's numerics. Activations are
quantized to int8 per 128-group after the Hadamard rotation, exactly as the decode kernels (`t16f_prep`,
`t16f_post_gu`) do. Each warp decodes the A fragments of one 16-column tile once per 16-input step and multiplies
them with 8, 16, 32 or 64 token rows (NT = 1, 2, 4 or 8 token tiles, the smallest that covers m) using
`mma.m16n8k32` u8 x s8. Each 128-group is summed exactly in int32 and folded in group order
(`acc = fma(s_g, acc_g, acc)`), with epilogue `y = C0 * acc + OFF * sum_g sq_g`. Two kernels cover the row range:
`t16p_gemm` (m <= 32, 8 warps = 128 columns per block) and `t16p_gemm64` (33-64 rows, 4 warps = 64 columns, register
cap 168 = 3 blocks per SM). Experts with more than 64 rows split into 64-row blocks. Int8 rows are permuted inside
each 128-group so a lane loads its four inputs of four consecutive tiles with one 16-byte load. Prep (`t16p_prep`)
and SwiGLU (`t16p_post_gu`) are separate grid kernels. There are no float atomics: merging into the output is a
fixed FMA chain per token that continues across batches, so a token's expert output is bit-identical whatever the
chunk composition. Decoded tiles stay in registers, because decode is not the limit once it is amortized. Scratch
is fixed at construction (batch_rows x ~18.7 KB; the 4,096-row default is 76.8 MB). Job tables use three pinned
staging buffers with per-buffer events, so the host waits only when the GPU is two or more calls behind.

## Why it fits the hardware and the model

MoE prefill gives each expert tens to hundreds of tokens, which is enough to amortize a weight decode but not
always enough for a library GEMM to beat a fused kernel once the dequant pass is counted. The dsx per-matrix table
shows the crossover: the fused kernel wins most at 8-32 tokens per expert and loses slightly at 1,024. Trellis
formats (EXL3, T16) are ALU-heavy to decode, so amortizing the decode matters more for them than for simple block
formats. On a GeForce RTX 3090, FP16 MMA with FP32 accumulation runs at half rate (~71 TFLOPS dense) while INT8
MMA runs at full rate (~284 TOPS), which is why qfnx went to INT8 and Strata uses an INT8 codebook LUT for trellis
weights. On gfx942 there is no FP4 matrix instruction, so dsx-amd decodes everything
to bf16 and relies on exact FP8-in-bf16 products.

The technique does not pay when tokens per expert are large enough that cuBLAS or hipBLASLt on a dequantized copy
runs near peak and the dequant pass is a small fraction (dsx keeps cuBLAS above 768 tokens), or when the decoded
format is cheap and memory-bound anyway.

## Results

| Project | Hardware | Condition | Before -> after |
|---|---|---|---|
| dsx | RTX 3090 | gate/up 2304 x 5120, 8-32 tokens | 1.5x faster than dequant + cuBLAS |
| dsx | RTX 3090 | down 5120 x 2304, 8-32 tokens | 2.0-2.3x faster |
| dsx | RTX 3090 | 125 tokens | gate/up ~1.0x, down 1.7x |
| dsx | RTX 3090 | 1024 tokens | 0.97x / 0.92x (cuBLAS kept above 768) |
| dsx | 2x 3090 (the test machine) | warm 8K prefill, 8,000-token prompt, 256K context | 1004.4 -> 1050.0 tok/s (+4.6%); baseline repeat 1005.0 |
| dsx-amd | MI325X | prefill at 4K / 16K / 128K | 1,840 / 1,640 / 1,160 tok/s |
| q4x | 2x 3090 | MoE time on a 4K prompt | GPU0 348.4 -> 142.3 ms (2.45x), GPU1 -> 124.1 ms (2.81x) |
| q4x | 2x 3090 | whole prefill | 3,346-3,640 tok/s |
| qfnx | RTX 5090 | 2048-token layer, 200 experts, 17,153 rows | 19.8 -> 1.28 ms (15x); per expert 21x at 128-2048 rows (2048 rows 2372 -> 111 us) |
| qfnx | RTX 5090 | gate_up GEMM | ~315 TOPS (~38% of int8 peak) |
| qfnx | 2x 3090 (the test machine) | 8192-token prefill | 521 -> 1,520 tok/s, eval KL unchanged 0.00783 |
| qfnx | 2x 3090 (the test machine) | 256 / 512 / 2048 / 8192-token prefill, first run with T16Prefill | 834 / 1,137 / 1,407 / 1,520 tok/s (v2 was 336-521 tok/s); KL 0.007826, top-1 98.59% |
| qfnx | 2x 3090 (the test machine) | same prompts with layer-major whole-prompt prefill on top (README, ENGINE_STATUS) | 1,014-1,059 / 1,467 / 2,125 / 2,161-2,223 tok/s; KL 0.0078258, bit-identical |
| qfnx | 2x 3090 (the test machine) | effective rate in the engine | 48.6 TOPS for 2048-token groups, 22.8 TOPS for 4096-token groups |

The dsx fused kernel's quality check used the prefill-path Lucebox eval (8 x 1024): KL 0.195973 -> 0.198374. The
fused kernel changes each expert output by about 1e-5 relative (summation order). Injecting random noise of that
size into the baseline moved KL by 0.0015-0.006, so the +0.0024 is within what any reordering does and the eval
cannot resolve it.

qfnx's predicted 3090 rate from the 5090 measurement (scaled by SM count and clock) was 45-50 TOPS, which the
2048-token groups match. The 4096-token groups ran 2.1x slower per row on the test machine while the 5090 showed no such drop;
the session suspected contention or waits around the kernel in the "gpu0 cached" window, not the kernel itself.

## Tradeoffs and pitfalls

- dsx: at ~125 tokens per expert (typical encoder-layer load) gate/up is only even with cuBLAS, because 72 blocks
  cover 82 SMs and each walks 80 K steps. The suggested next step is a deterministic two-way K split (two partial
  outputs summed in the post kernel).
- dsx: judging a 1e-5 change by KL needs a noise floor. The session injected matched noise (`DSX_NOISE`) into the
  baseline to show the KL shift was inside it (see [noise-injection-error-probes](<../methodology/noise-injection-error-probes.md>)).
- dsx: the kernel was first committed on the `xlayer-prefetch` branch (the same branch as the rejected cross-layer
  expert prefetch for prefill); one harvest record lists it as experimental, the engine notes as opt-in
  (`DSX_T16_FUSED_GEMM=1`).
- dsx-amd: the block code first had only 8 bits for the job index, and an expert launch has up to 768 jobs. A
  13-token check never exceeded 255 jobs, so it passed; 512 tokens crashed. The encoding was widened to
  `job << 20 | rb << 8 | tb`.
- dsx-amd: a K chunk of 64 instead of 32 was slower because of lower occupancy and was reverted.
- qfnx: wider 128-column blocks with `cp.async`-staged activations were slower on the 5090 (1.69 vs 1.28 ms for a
  4096-token group). They give identical bits, so they stay opt-in (`QFNX_T16P_STAGED=1`) for testing on the 3090.
- qfnx: 40-56-row tile variants spilled on sm_86. `t16p_gemm64` needs 168 registers (12 warps per SM), and
  activation reads per column block take ~35% of its time.
- qfnx: a single table-staging buffer serialized the host behind slow GPU1 calls, so three buffers with per-buffer
  events replaced it.
- qfnx: `QFNX_T16_PREFILL=0` at first crashed ("rows per expert must be 1..=16") because the old fallback could not
  take the new call sizes. It was fixed later. Before T16Prefill, any job with more than 16 rows fell back to the scalar FP32 `T16Runner` (~3 us per
  row, at most 16 rows per job), which capped qfnx prefill at ~520 tok/s. The kernel handles k2 = 8 and 10.
- qfnx keeps ~80 MB of scratch per GPU for this path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [persano/Dangerous-Strata](<https://github.com/persano/Dangerous-Strata>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<./dequant-then-cublas-prefill.md>)
- [Hot-expert grid.z split for skewed prefill](<../moe/hot-expert-grid-split.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Noise/error injection probes for KL resolution and error character](<../methodology/noise-injection-error-probes.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)

<!-- END GENERATED REFERENCES -->
