---
id: token-count-kernel-dispatch
name: Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - speculative
  - serving-system
  - methodology
summary: "Pick each quantized matmul's kernel by the step's token count, the matrix shape and the
  GPU class: a weight-streaming GEMV for a few rows, a kernel that decodes weights straight into
  tensor-core fragments for mid counts, and dequantize-once plus cuBLAS above a measured crossover;
  short prompts and verify passes reuse the decode kernels."
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - AMD Instinct MI325X (gfx942)
hardware_features:
  - mma.sync m16n8k16
  - INT8 mma.sync m16n8k32
  - dp4a
  - cuBLAS bf16/fp16 tensor-core GEMM
  - CUDA graphs
  - bf16 vs int8 tensor-core rate ratio
model_features:
  - GGUF block formats (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS/NL, Q8_0)
  - EXL3 trellis weights
  - Q8_0 dense projections
  - MoE experts with few tokens in a prefill chunk
  - speculative verify at T = 2-16
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
bottleneck: other
related:
  - dequant-then-cublas-prefill
  - mmq-int8-tensor-core-gguf-gemm
  - swap-ab-mma-sync-tiny-token-tiles
  - tensor-cores-win-exact-gemv
  - tensor-core-prefill-dense-projections
  - int8-mma-small-batch-verify-gemm
  - exl3-trellis-mma-decode-gemv
  - fused-dequant-tiled-prefill-gemm
  - q8-0-planar-dp4a-gemv
  - interleaved-small-batch-mmvq-per-arch-tables
  - hipblaslt-tuning-override-table
  - deterministic-fixed-order-reductions
  - per-shape-dense-projection-partitioning
  - cublaslt-offline-algorithm-search
  - prefill-cpu-share-few-token-experts
  - cuda-graphs-per-verify-width
  - mixed-verify-prefill-step
  - trellis-int8-dot-product-gemv
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: RTX 5090 single-row GEMV 1.78 TB/s; qmma brought to near bf16 cuBLAS at 16-64 rows after
      split-K and wide loads; H100 int8 ~10% faster than cuBLAS at 8-32 rows, 2-4x slower past 160,
      so dequant+cuBLAS from 112 rows
  - project: q38x
    status: default
    date: 2026-12-07
    result: "2x RTX 3090: prefill pp=2048 951.7 tok/s vs vanilla 859.2; BurstEdit verify 140-143 tok/s"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: RTX 3090 per-shape picks, e.g. [2560, 640] MMA 7.9-8.3 us vs rows 9.2-17.7 at T>=4; out_proj
      [2560, 6144] split-K 26.95 us vs 34.8-36.8 at T=4..8; prompts <=64 tokens via graphed T<=16
      steps
  - project: dsx
    status: default
    date: 2026-10-20
    result: "2x RTX 3090: verify 2 tokens 101 -> 71 ms, 3 tokens 109 -> 87 ms (590ec51, with the other
      changes in that commit), then 71 -> 55 ms (459ff62, pinned async uploads + strided grouped
      output projection); DSX_PRE_DEV_NT no faster at 60-1024 tokens and KL 0.1965 -> 0.2010
      (rejected); short prompts through verify in blocks of 8 slower than chunked prefill
      (rejected)"
  - project: muse-kernel
    status: default
    date: 2026-10-30
    result: "H200 BF16 projection board: unchanged vjeux file 1.4866-1.5201, alygg77 1.5259-1.5502, ours
      (composed per (layer, m)) 1.534"
lineage:
  origin: "Size-based kernel selection is standard (llama.cpp's MMVQ / MMQ / dequant+cuBLAS split,
    cuBLAS heuristics). The specific forms here are mostly original to the project's engines:
    pocket-engine's three-tier GGUF dispatch with the K-order fragment trick and per-GPU-class
    thresholds, q38x's three-tier trellis dispatch, qfnx's measured sm_86 shape rules, dsx's verify
    reuse of decode GEMVs. qfnx's short-read path is from Basalt's --short-read (jesdga95). The
    per-(layer, m) route table with self-test fallback is vjeux's public OKC code."
  credit:
    - pocket-engine sessions (project contributors)
    - q38x / qfnx sessions (project contributors / Codex agents)
    - dsx sessions (project contributors)
    - jesdga95 (Basalt --short-read)
    - vjeux / Christopher Chedeau (okc-2026 route table)
    - ggml-org (GGUF formats)
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

A quantized matmul has three regimes. At 1-8 rows it is memory-bound: the best kernel streams each weight once,
decodes it in registers and reuses it for every row. At tens to a hundred-odd rows it becomes compute-relevant, and a
kernel that decodes weights straight into tensor-core fragments avoids both CUDA-core FMAs and a dequantized copy. At
hundreds of rows and more, dequantizing the matrix once to bf16/fp16 and calling cuBLAS wins, because the dequant
cost is amortized over many rows and cuBLAS's tensor-core GEMM is hard to beat. No single kernel is best in all
three, and where the crossovers fall depends on the GPU (its bf16 vs int8 tensor-core rate, its bandwidth) and on
the matrix shape.

Every engine in this library ended up with a dispatch on the step's row count `T`, refined by shape and GPU class,
plus a corollary for the serving loop: prompts and verify passes short enough to fit the decode kernels should run
through them rather than through prefill's fixed costs.

## How it works

**pocket-engine (GGUF, Qwen3.5 / Qwen3.8-27B; `src/linear.rs`, `src/kernels/quant.cuh`).** Three tiers per matrix:

1. **GEMV for 1 to `GEMV_ROWS` = 4 rows** (`POCKET_GEMV_ROWS`, capped at 8): one warp per output row, each weight
   decoded once in registers for all R rows of `x`.
2. **`qmma` tensor-core kernel up to `DENSE_ROWS` = 160 rows**: each warp owns 16 output features and MT rows of X over
   a slice of K, alone, with no shared memory and no block barriers. Inside each 32-wide K step the columns are
   assigned to `m16n8k16` fragment slots so lane (g, t) needs exactly weights 8t..8t+7 of rows g and g+8 (one
   decode of 8 consecutive weights each) and inputs 8t..8t+7 (one 16-byte load). This works because a dot product
   does not care about K order: permute K identically on both operands and the sum is unchanged. Small grids split K
   across blocks; partials go to an f32 workspace summed in fixed order by `qmma_finish` (deterministic).
3. **Dequantize to bf16 scratch and cuBLAS** above the dense threshold (largest dequantized slice
   `SCRATCH_WEIGHTS = 192 << 20` weights).

An int8 path (W4A8, MMQ-style) sits between tiers 2 and 3 with its own bounds. Commit [revision omitted] made the thresholds
per GPU class: H100 / H200 / B200 run bf16 at full tensor-core rate, so int8 stops at 48 rows and dequant+cuBLAS
starts at 112 rows there, while RTX parts keep int8 to 4096 rows and the dense threshold at 160. All are overridable
(`POCKET_INT8_MAX_ROWS`, `POCKET_DENSE_ROWS`, `POCKET_INT8_BIG_ROWS`) and per-GPU tuning tables, measured on the
model's own fused matrices, take precedence. On AMD gfx942 (MI325X, 9B's Q4_K and Q6_K matrices) dequantizing to
bf16 for hipBLASLt won from 16 rows (109 vs 288 us for the int8 MFMA tiles at 256 rows) and tied below (47 vs 50 us
at one row), so that branch uses one path for every batch, which also keeps activations bf16 as the prefix cache's
differently split runs need.

**q38x (EXL3 trellis, Qwen3.8-27B; `model.rs` `launch_trellis_proj`).**

- `T <= 8`: fused input Hadamard-128 writes a K-tile-contiguous `[K/16, 8, 16]` FP16 activation (zero-padded, 256 B
  coalesced per k-block), then a high-bandwidth `__ldcs` + FP16-MMA trellis GEMV with grid split-K (16 / 8 / 4 / 2 / 1
  splits as the number of 64-row blocks grows past 8 / 16 / 48 / 100), then a fused split-K reduce + output
  Hadamard-128.
- `9 <= T < 128` (the BurstEdit verify range): row-major FP16 activation, `trellis_dense_p64` decodes trellis codes
  straight into MMA tiles, with no FP16 dequant buffer (the dequantized matrix would be an 89 MB round trip).
- `T >= 128`: `trellis_dequant_nk` unpacks the EXL3 tiles once to `[N, K]` FP16 and cuBLAS runs the tensor-core GEMM.
  Prefill chunks go up to C = 1024.

**qfnx (Q8_0 dense projections, Qwen3.8-Flash-Next; `ops/dense.rs` `gemv_q8`, T = 1..16).** Default is the
batch-invariant dp4a "rows" family (one warp per row; `dp4a_t1` at T = 1). On sm_86 at T >= 2, measured rules from a
cold-L2 3090 bench override it:

| Condition | Kernel | RTX 3090 evidence (from code comments) |
|---|---|---|
| `cols <= 1024` and `T >= 4` | INT8 MMA | [2560, 640]: 7.9-8.3 us vs rows 9.2-17.7 |
| `T` in 4..8, `4096 < rows <= 10240`, `cols < 4096` | INT8 MMA | [6144 / 10240, 2560]: 27.1 / 42.3 vs 28.0 / 45.6 us |
| `T` in 4..8, `rows <= 1536`, `cols % 256 == 0`, `cols < 4096` | deterministic 4-way split-K INT8 MMA | [512..1280, 2560]: 8.3-11.5 vs 9.1-14.2 us |
| any arch, `T >= 2`, `cols >= 4096`, `rows <= 4096` (out_proj / o_proj [2560, 6144]) | deterministic split-K, T > 8 as two halves | 26.95 us vs 34.8-36.8 for MMA / dp4a at T = 4..8 |

Above T = 16 the prefill path takes over (IMMA GEMMs, Q8 -> f16 + cuBLAS). Separately, `short_read_max = 64`: text
prompts of up to 64 tokens skip prefill and run as graphed batched verify steps of 16 tokens, with logits for the last
token only.

**dsx (DeepSeek-V4.1-Flash, 2x RTX 3090).** Verify and other short passes of up to 8 rows send dense projections
(including the grouped output projection) through decode's strided GEMVs, run one LM-head pass for all verified rows,
and stage per-layer position/index uploads in pinned memory copied async, so verify needs no host sync per compressed
layer (459ff62, [revision omitted]).

**Muse BF16 projections (H200).** vjeux's public file picks a route per (layer, m) from a menu: `sk2` (m <= 32,
swapped operands, no cross-CTA reduce), `skinny` (TMA GEMV fallback), `cgemv` / `sgemv` / `rgemv` (m = 1),
`wide` / `gemm` / `gq` / `gqx` (TMA + wgmma, m33-256), `rk` (router split-K), CUTLASS ping-pong (pooler m256 only,
built in the background during prepare) and `torch` / `torchT` cuBLAS. `_static_choice` or `_autotune` choose, and a
route that fails `_selftest` at prepare time falls back to cuBLAS. The Muse board composed vjeux's routes with its own
(Fernandes o8 / o32, rk256, the decode layer's sk2 kernels) case by case.

## Why it fits the hardware and the model

The crossovers come from two ratios. Rows-per-weight-byte decides when a kernel stops being bandwidth-bound; and the
GPU's tensor-core rate for the dtype each tier uses decides which compute-bound tier wins. On RTX parts int8 tensor
cores run several times faster than bf16 with f32 accumulation, so an int8 path stays ahead up to thousands of rows.
On H100 / H200 / B200 bf16 runs at full rate, and pocket-engine's mma.sync int8 path (no wgmma) tops out near 1 TB/s
of the H100's 3.35, so cuBLAS bf16 wins much earlier.

Quantized formats make the middle tier worth having: a 4-bit or trellis matrix dequantized to fp16 is 4-8x its stored
size (89 MB for one q38x projection), and at verify-sized T that round trip costs more than the GEMM.

MoE and speculation create most of the mid-T traffic: speculative verify runs T = 2-16, and a prefill chunk spread
over hundreds of experts leaves many experts with 1-3 tokens.

## Results

| Project | Setting | Measured |
|---|---|---|
| pocket-engine (RTX 5090), first version | single-row GEMV | 1.78 TB/s (near peak) |
| pocket-engine (RTX 5090) | qmma at 16-512 rows | initially 2-4x slower than bf16 cuBLAS; near cuBLAS at 16-64 rows after split-K and wide loads |
| pocket-engine (H100), [revision omitted] | int8 vs cuBLAS bf16 | int8 ~10% faster at 8-32 rows (even at 64), 2-4x slower past 160; dequant-to-bf16 wins from 112 rows instead of 160 |
| q38x (2x RTX 3090, 230 W cap) | prefill pp=2048 | 951.7 tok/s vs vanilla 859.2 |
| q38x | BurstEdit (speculative edit) decode | 140-143 tok/s |
| qfnx (RTX 3090) | per-shape rules | see table above |
| qfnx (the test machine), short prompts | 256-token prefill breakdown | 86 ms: arena experts ~65 ms (~100 arena experts per layer, split CPU ~58 / copy ~41, at the DRAM floor), alloc + free 3.9 ms, dense ~10 ms |
| dsx (2x RTX 3090), [revision omitted] | verify through decode GEMVs, one head pass, fixed expert buffer | verify 2 tokens 101 -> 71 ms, 3 tokens 109 -> 87 ms (decode step 36 ms); verify top-1 matches decode 4/4 rows |
| dsx, 459ff62 | pinned-memory async uploads, grouped output projection through strided decode GEMV | verify 2 tokens 71 -> 55 ms; decode 29.0 tok/s unchanged; top-1 matches decode 4/4 rows |
| dsx, 68ee942 (`DSX_PRE_DEV_NT`) | decode GEMVs (`GpuExperts::run_t16_ext` on scratch carved from `pb.tmp`) for resident experts with few tokens in prefill | no faster at 60-1024 tokens; KL 0.1965 -> 0.2010; off by default |
| dsx (Oct 2026 experiment) | short prompts through `verify()` in blocks of 8 | slower than chunked prefill: 50 tokens 1.68 s, 340 tokens 9.8 s |
| muse-kernel (H200 BF16 board) | per-(layer, m) route table | vjeux file 1.4866-1.5201; alygg77 1.5259-1.5502; ours board_bf1 1.534 |

Rejected or not built:

- **qfnx prefill buffer pool for short prompts**: would save at most ~4 ms of the 86 ms at 256 tokens while holding
  ~1 GB of VRAM; rejected.
- **dsx short-turn fast path** (planned 2026-10-22): for agent turns of 20-200 new tokens on a cached prompt, decide
  per expert between decode-style GEMV, CPU compute for arena experts used by a few tokens, and streaming the rest
  over PCIe, from a copy-bytes / link-rate vs CPU-time cost model. Estimated 1.5-2x on such turns (unmeasured),
  several days of work; motivated by ~1.6 s time-to-first-token on a 60-token turn. The prefill survey agent that
  proposed it credited the CPU-compute-instead-of-copy half to Fiddler-style expert offload (no URL in the source).
- **pocket-engine finer K splits and a fused last-slice reduction**: finer splitting did not fix the small-matrix
  floor (per-warp latency) and hurt mid sizes; folding the reduction into the last slice via a self-resetting counter
  also hurt. Both reverted.

## Tradeoffs and pitfalls

- **Thresholds are per GPU.** A threshold set tuned on the 5090 was wrong on the H100 (pocket-engine [revision omitted]). Keep
  them overridable by env var and per-GPU tables, and measure on the model's own (fused) matrices.
- **Numerics change at the boundaries.** Different tiers round differently, so the same row can produce different
  bits at T = 1 and T = 4. qfnx keeps a batch-invariant dp4a family for callers that need T-independent results
  and notes that its split-K MMA is not bit-identical to T = 1. dsx's prefill decode-kernel path shifted KL
  (0.1965 -> 0.2010). pocket-engine uses fixed-order split-K reductions and keeps activations bf16 on one AMD path
  partly because the prefix cache splits runs differently.
- **Short prompts through verify can lose.** dsx's attempt to feed whole short prompts through `verify()` in blocks
  of 8 was slower than chunked prefill; qfnx's short-read works because its verify steps are graphed T <= 16 steps and
  the threshold is only 64 tokens. Measure fixed costs (allocation, expert streaming) before choosing the cutoff.
- **Buffer sizing for multi-row reuse.** dsx's GPU0 expert output buffer was sized for 1 token; verify at T 2-4
  corrupted memory and crashed at T = 6. Size every scratch buffer for the largest T the decode kernels accept.
- **Prepare-time budgets.** In the Muse board, autotuning and building routes at prepare time had a 300 s limit:
  board_bf1's first check failed at 300 s (rk256 271 s cold + 23 s for the second entry), and embedding whole public
  modules broke the prepare-time rule. Self-test every route and keep a cuBLAS fallback.
- Split-K with atomics is fast but not run-to-run reproducible; qfnx never auto-selects its atomics variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [jesdga95/basalt](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<./dequant-then-cublas-prefill.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact](<./tensor-cores-win-exact-gemv.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<./interleaved-small-batch-mmvq-per-arch-tables.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Hand-partitioned per-shape dense decode projection kernels (row blocks x K thirds, token/row owners)](<./per-shape-dense-projection-partitioning.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<./trellis-int8-dot-product-gemv.md>)

<!-- END GENERATED REFERENCES -->
