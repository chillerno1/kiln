---
id: fp8-weight-only-pow2-row-scales-amd
name: FP8 weight-only with power-of-two per-row scales on AMD
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
summary: On MI325X, quantize BF16 weights to E4M3 FNUZ with one power-of-two scale per output row;
  decode batches of 1-4 rows read the FP8 bytes in a skinny GEMV (16 weights per 16-byte load), and
  larger batches read a BF16 copy holding exactly the same values, so every path computes on
  identical weights.
hardware:
  - MI325X (gfx942)
hardware_features:
  - E4M3 FNUZ (max 240)
  - __builtin_amdgcn_cvt_pk_fp8_f32 / cvt_pk_f32_fp8
  - 64-lane wavefronts
  - hipBLASLt BF16 for large batches
model_features: []
models:
  - Qwen3.5-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - amd-wvsplitk-gemv-decode-lessons
  - warp-per-row-full-k-skinny-gemv
  - fp8-block-scaled-cublaslt
  - token-count-kernel-dispatch
  - hipblaslt-tuning-override-table
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-15
    result: One-row products 1.6-2.2x bf16 speed (LM head 517 -> 238 us); Qwen3.8-27B at 1 request 74 ->
      108 tok/s, Qwen3.5-9B 225 -> 261 tok/s; no gain at 64 in flight (27B 1,269 -> 1,257)
lineage:
  origin: Original to pocket-engine's AMD port (project contributors sessions); no external source
    cited in the commit or the ROCm state summary. It replaces the NVIDIA path's cuBLASLt FP8 block
    scaling, which has no AMD equivalent in the engine.
  credit:
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine's `--fp8` flag on AMD turns BF16 Qwen weights into weight-only FP8. Each output row gets one f32
scale that is a power of two, chosen so the row's largest magnitude fits E4M3 FNUZ (gfx942's FP8 variant, maximum
240). Decode steps with 1 to 4 token rows read the FP8 bytes, which halves the bytes per weight against BF16 and
speeds up bandwidth-bound decode. Batches past 4 rows read a BF16 copy of the dequantized values through the normal
BF16 GEMM path. Because the scales are powers of two, `fp8 * scale` is exact in BF16, so the BF16 copy and the FP8
kernel compute on the same numbers.

## How it works

**Quantize (`fp8w_quantize`, one 256-thread block per row).** Each thread loads 8 BF16 values per 16-byte load;
a wave shuffle and a 4-entry shared array reduce `amax`. The scale is the smallest power of two with
`amax / scale <= 240`, computed with `frexpf` (not `log2f`, so exact powers of two land on the right side:
`m == 0.5` takes `e - 1`). Values times `1/scale` (exact, a power of two) are packed with
`__builtin_amdgcn_cvt_pk_fp8_f32`, then immediately decoded back with `cvt_pk_f32_fp8` and multiplied by the scale
to write the BF16 shadow row `dense`. The scale goes to `scales[row]`.

**Decode GEMV (`skinny_fp8_r1..r4`).** Same structure as the BF16 `skinny_bf16` kernel: each 64-lane wave owns two
output rows over all of K, now reading 16 weights per 16-byte load. `dot16_fp8` converts four packed FP8 words with
`cvt_pk_f32_fp8` and does FMAs against BF16 activations widened by shifting into the high half of an f32. The row
scale multiplies the final dot product.

**Dispatch (`Kind::Fp8Row` in `linear.rs`).** 1, 2 and 4 rows use r1, r2, r4. Three rows use the 4-row kernel:
`skinny_fp8_r3` compiled poorly (1.05-1.24x BF16 speed, where r4 reached 1.36-1.42x); the extra row reads stale
inputs and writes an unused output row, the same padding NVIDIA's `fp8_rows` uses. Past 4 rows the layer reads
`Part::dense` with hipBLASLt BF16.

## Why it fits the hardware and the model

Batch-1 decode on MI325X is HBM-bound for the dense Qwen3.5/3.8 projections and the LM head, so halving bytes
roughly halves the time of each matrix-vector product. gfx942 has packed FP8 convert instructions but no
`v_dot2c_f32_bf16`, so the kernel converts to f32 and uses FMA. Per-row power-of-two scales are the simplest choice
that keeps the BF16 copy exact; block or per-channel FP8 scaling of the cuBLASLt kind is not available on this path.
At large batch the work becomes compute-bound and the BF16 GEMM runs at full speed, which is why the FP8 bytes are
not used there.

## Results

Measured on one MI325X (ROCm 7.14), output tokens/s from `scripts/load.py` (`docs/benchmarks.md`, AMD section).
The BF16 column is the default build measured 2026-10-14; the `--fp8` column was measured 2026-10-15 with the
same prompts:

| Model | In flight | BF16 | `--fp8` |
|---|---:|---:|---:|
| Qwen3.8-27B | 1 | 74 | 108 |
| Qwen3.8-27B | 8 | 433 | 414 |
| Qwen3.8-27B | 64 | 1,269 | 1,257 |
| Qwen3.5-9B | 1 | 225 | 261 |
| Qwen3.5-9B | 8 | 1,212 | 1,140 |
| Qwen3.5-9B | 64 | 4,103 | 4,020 |

Per kernel, one-row products ran 1.6-2.2x as fast as BF16 (LM head 517 -> 238 us). `--fp8 --mtp 3` reached 193
tok/s at one request on 27B. The commit also reports "9B 213 of 220 and 27B 212 of 213 against Transformers", a
correctness comparison against the Transformers reference whose unit the commit does not state.

## Tradeoffs and pitfalls

- VRAM goes up, not down: `source.rs` allocates the FP8 bytes (`rows * cols`), the scales and a full BF16 copy
  (`rows * cols * 2`) and keeps all of them, about 1.5x the BF16 footprint. This is a speed option only.
- Batched throughput is flat to slightly lower (414 vs 433 at 8 in flight on 27B), so the flag helps
  single-stream latency, not server throughput.
- gfx942 FP8 is FNUZ, max 240, not OCP E4M3 (max 448); scales converted from OCP checkpoints may need a factor of 2.
- Per-row scales are coarse; accuracy rests on the reference comparison above, not on a KL measurement.
- `skinny_fp8_r3` compiled badly; route 3 rows to the 4-row kernel and pad.
- Not every matrix converts: `source.rs` takes the `Fp8Row` path only for BF16 checkpoint weights on the ROCm
  build with `cols` a multiple of 16 and not named by `keeps_bf16` (the Gated DeltaNet `in_proj_a` / `in_proj_b`
  and a separate `/lm_head.weight` stay BF16). The "LM head 517 -> 238 us" figure is the per-kernel comparison
  on that shape, not proof the served LM head reads FP8.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)
- [FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)](<./fp8-block-scaled-cublaslt.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<../gemm-gemv/token-count-kernel-dispatch.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)

<!-- END GENERATED REFERENCES -->
