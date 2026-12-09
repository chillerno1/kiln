---
id: warp-per-row-full-k-skinny-gemv
name: Warp/wave owns whole weight rows over full K with many nontemporal loads in flight
category: gemm-gemv
secondary_categories:
  - low-level-gpu
summary: For 1-4 activation rows, each warp (NVIDIA) or 64-lane wave (AMD) streams one or two whole
  weight rows over all of K with several read-once 16-byte loads in flight per lane and reduces
  inside the warp, with no split-K, no shared-memory reduction and no barriers; it reached 4.8-5.4
  TB/s on MI325X (vLLM wvSplitK style) but lost on H200 projections whose output dimension gives too
  few warps.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 6.0 TB/s HBM3E)
  - H200 (sm_90a)
  - H100 (sm_90a)
  - GH200 (sm_90a)
  - B200 (sm_100a)
  - GB300 (sm_100)
hardware_features:
  - __builtin_nontemporal_load 16-byte loads (NT=1)
  - __ldcs / ld.global.cs evict-first
  - ld.global.nc.L1::no_allocate.v4
  - wave64 __shfl_xor / DPP reductions
  - warp shuffles
model_features:
  - decode-time matrix-vector products at batch 1-4
  - large LM head
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - full-k-per-cta-small-m-gemv
  - decode-gemv-split-k-sizing
  - amd-wvsplitk-gemv-decode-lessons
  - littles-law-bytes-in-flight-weight-streaming
  - load-cache-path-qualifiers
  - gemv-activation-smem-staging
  - fixed-cost-decomposition-streaming-kernel
  - in-gemm-last-cta-split-k-reduce
  - cluster-dsmem-split-k-combine
  - cluster-split-k-skinny-bf16-gemm
  - hipblaslt-tuning-override-table
  - predict-confirm-kill-lever-budget
  - lossless-12bit-coded-bf16-gemv
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "MI325X, one row: Qwen3.5-9B MLP matrices 4.5 TB/s (76% of 6 TB/s), LM head 549 -> 464 us;
      9B single-stream decode 158 (hipBLASLt) -> 179 (first skinny kernel) -> 214 tok/s (vLLM 207);
      27B 69 tok/s bf16, 74 -> 108 tok/s with FP8 weights"
  - project: dsx
    status: planned
    date: 2026-10-23
    result: dsx-amd's k-sliced MFMA GEMV (gemv.h; gemv2 with DPP in-wave reductions added in the tested
      revision, 2026-10-18) ran dense decode products at ~1.7 TB/s on MI325X at B=8; wvSplitK-style
      kernels were adopted as the plan for the batched runner but not built before the rental ended
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "H200, judge-like timing, m=1: pooler 28.5 us vs 20.6 for the split plan, qkv 23.7 vs 15.0,
      unpooler 13.1 vs 7.1, o 8.8 vs 8.3; killed"
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: no port measured; TRT-LLM publishes no us figures; chenwainuo gv within 0.6-0.75 us of a
      bare HBM stream
lineage:
  origin: vLLM's ROCm skinny GEMM kernels (wvSplitK in csrc/rocm/skinny_gemms.cu, written by AMD/vLLM
    ROCm contributors) for the AMD form; SGLang's hopper_bf16_gemv and FlashInfer's CuTe-DSL SIMT
    GEMV (used by NVIDIA's TensorRT-LLM Muse Spark PRs) for the NVIDIA form. The Muse 'direct path'
    attempt and its negative result are the Muse team's own.
  credit:
    - vLLM ROCm contributors (AMD)
    - SGLang
    - FlashInfer
    - NVIDIA TensorRT-LLM
    - chenwainuo (OKC competitor)
    - infraax and iyerramji (OKC competitors)
    - project contributors (pocket-engine, Muse Dev 2)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
    - https://github.com/sgl-project/sglang/blob/f967418a35cf125cc9840df21066a66258023364/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py
    - https://github.com/sgl-project/sglang/pull/34307
    - https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L357-L577
    - https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/vllm/model_executor/layers/utils.py#L288-L369
    - https://github.com/vllm-project/vllm/pull/29937
    - https://huggingface.co/datasets/GPUMODE/kernelbot-data
---

## What it does

At decode a linear layer multiplies 1-4 activation rows by a weight matrix that is read exactly once. The time is the
weight bytes divided by HBM bandwidth plus whatever fixed cost the kernel adds. Library GEMMs handle these skinny
shapes with split-K tiles and a reduction step: hipBLASLt ran 1-4-row products at about 60% of HBM bandwidth on an
MI325X, and cuBLAS at M=1 runs split-K kernels followed by `splitKreduce`.

The skinny-GEMV pattern removes the reduction entirely. Each warp or wave owns one or two whole output rows, walks all
of K for them, keeps several 16-byte weight loads per lane in flight, and finishes with a shuffle reduction inside the
warp. There is no shared-memory staging of weights, no cross-warp or cross-block reduction, no atomics and no
barriers, so the kernel ends one shuffle tree after its last load. Whether that wins depends on whether the output
dimension supplies enough warps to keep every SM's or CU's memory pipeline full.

## How it works

**pocket-engine `skinny_bf16<R>` (MI325X, R = 1-4 activation rows).**

- 256 threads per block = 4 waves of 64 lanes. Wave w of block b owns rows `n0 = (b*4 + w)*YT` with YT = 2.
- Lane l starts at `k = 8*l` (8 bf16 = 16 bytes) and steps by `STEP = 64*8 = 512` elements, so one wave-wide load
  covers 1 KB of a row contiguously.
- Main loop: per iteration, for each of the 2 rows, issue UN = 4 loads `__builtin_nontemporal_load(w[i] + k + u*STEP)`
  before any math, i.e. 8 independent 16-byte loads (128 bytes) per lane in flight. Then for each of the R activation
  rows, load x's matching 16 bytes with an ordinary load (x is shared by every wave and stays in cache) and FMA.
- bf16 is expanded with bit tricks: `__uint_as_float(w << 16)` for the low half and `w & 0xffff0000` for the high half,
  two `fmaf` per 32-bit word.
- A tail loop handles the last K positions one STEP at a time.
- Reduction: `for (o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64)`, then lane 0 writes bf16 or f32. The order is
  fixed, so results are deterministic.
- `skinny_fp8_r*` (the tested revision) is the same structure over E4M3 FNUZ weights with a power-of-two scale per row:
  16 weights per 16-byte load, half of bf16's bytes.

The first version (the tested revision) streamed four rows per block with each wave taking a quarter of K and a fixed-order
reduction across waves. Moving to whole rows per wave (commit [revision omitted]) dropped the shared memory and the block barrier.

**vLLM wvSplitK, the original.** pocket-engine's research brief records it as one workgroup per CU (`grid = CuCount`),
16 waves, persistent over output rows; the activation is copied to LDS (K*M up to 32K bf16 on gfx942); each wave owns
1-4 weight rows over all of K with 16-byte nontemporal loads and an in-wave DPP reduction; no atomics. vLLM dispatches
it for M = 1-5 on gfx942 and falls back to hipBLASLt from 6 to 256 rows. pocket-engine's kernel differs in sizing the
grid by rows instead of by CU count and in reading x from global memory rather than LDS.

**NVIDIA forms.**

- SGLang `hopper_bf16_gemv` (H200, m = 1): 256 threads per CTA, each warp owns 1-2 output rows over the full K, x staged
  in static shared memory, weights read with `__ldcs` (evict-first) 16-byte vectors unrolled x2, one warp-shuffle
  reduction, grid = N/(rows*8) CTAs, shapes as template constants, PDL trigger at entry and PDL wait before the x load.
- TensorRT-LLM's Muse Spark PRs ([#20844](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>), [#20625](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>); NVIDIA's public, unmerged GB300/Rubin Muse Spark Open target, with
  the same per-rank shapes as ours) choose the dense GEMM per site and row count, timed in 62-layer chains of cold
  weights (`kernels/dense_gemms/dispatcher.py:82-96`). At 1-2 rows they select a "direct" FlashInfer CuTe-DSL SIMT
  GEMV (one CTA per 1-4 weight rows, all activation rows in one CTA, register prefetch) and switch to split-K 4 from 3
  rows. The split-K kernel `dense_bf16_gemm_sm100_splitk` reduces through TMEM and a DSMEM cluster (sm100 only), and
  `boundary_early_release/triggers.py` issues weight TMA loads before `griddepcontrol.wait` and activation loads after,
  plus early triggers. The [#20625](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>) description says it was generated with Claude Code.
- chenwainuo's `gv` kernel (OKC competitor) is a close relative that keeps the no-barrier streaming property but splits
  K across 8-16 warps inside one CTA: every warp loads weights with `ld.global.nc.L1::no_allocate.v4` straight to
  registers and uses them as the `mma.sync m16n8k16` A operand; the only synchronization is one `STS -> BAR -> LDS`
  add at the end. That is the [full-k-per-cta-small-m-gemv](full-k-per-cta-small-m-gemv.md) pattern rather than
  full K per warp.

## Why it fits the hardware and the model

The pattern works when two conditions hold. First, the loop must keep enough bytes in flight. By Little's law the
MI325X needs about 8-24 KB in flight per CU (pocket-engine research), and an H200 about 11.5 KB per SM at idle latency
or about 23 KB under load (Muse research_gemv.md, the loaded figure flagged as an assumption). pocket-engine's kernel
issues 128 bytes per lane, 8 KB per wave, before it waits, so a few resident waves per CU cover the requirement.
Nontemporal or evict-first hints keep the read-once weights from evicting x, which every wave re-reads.

Second, the output dimension must supply enough independent warps. With two rows per wave, a Qwen3.5-9B MLP or LM head
yields thousands of waves for 304 CUs. A projection with a narrow output dimension does not: Muse's qkv has 144 16-row
tiles per rank, so one warp per tile gave about one streaming warp per SM on a 132-SM H200, and per-warp throughput
became the limit.

It helps only at 1-4 activation rows. Each extra row adds an FMA chain and an x load per weight on CUDA cores or
VALUs; vLLM stops dispatching wvSplitK after 5 rows on gfx942, and pocket-engine hands larger batches to its MFMA
kernels.

## Results

| Project | Hardware | Shape / condition | Result |
|---|---|---|---|
| pocket-engine 189b38b (four rows per block, quarter-K per wave) | MI325X | Qwen3.5-9B bf16, one stream | 158 (hipBLASLt) -> 179 tok/s; vLLM 207 |
| pocket-engine [revision omitted] (whole rows per wave) | MI325X | 9B MLP matrices, one row | 4.5 TB/s (76% of 6 TB/s); LM head 549 -> 464 us |
| same | MI325X | single-stream decode | 9B 214 tok/s (vLLM 207), 27B 69 tok/s |
| pocket-engine d92fe84 (`skinny_fp8_r*`, --fp8) | MI325X | one-row products; 27B, one request | 1.6-2.2x faster per product; 27B 74 -> 108 tok/s |
| pocket-engine, later | MI325X | skinny.cuh / fp8w.cuh products | 4.8-5.4 TB/s, 80-90% of peak, above published wvSplitK on "mi300" (about 3.98-4.09 TB/s, 74-77% of 5.3 TB/s; vLLM PR 29937) |
| dsx-amd gemv.h (k-sliced 16-row MFMA tiles, LDS-staged x) | MI325X | dense decode products, B=8 profile | ~1.7 TB/s (4.75 ms for ~8.0 GB per step) |
| dsx-amd dgemv bench, 2026-10-23 | MI325X | wo_b 5120x8192 FP8, 1 token, split 1 vs 16-32 | 0.32-0.71 TB/s at split 1 vs up to 3.5-3.7 TB/s at split 16-32 |
| Muse direct path (one warp per rowtile, full K, no reduction) | H200, judge-like | m=1: pooler / qkv / unpooler / o | 28.5 / 23.7 / 13.1 / 8.8 us vs 20.6 / 15.0 / 7.1 / 8.3 for the split plan; killed |
| SGLang hopper_bf16_gemv, measured by OKC competitors | H200 | pooler m1 / qkv m1 | 18.7 us (3.59 TB/s) / 12.8 us |
| SGLang's own comment | H200 | m=1 | cuBLAS 3.2-3.9 TB/s vs a 4.3 TB/s copy ceiling; GEMV enabled only for N < 12288 or N >= 32768; 7-10% slower than cuBLAS at K=5120, N=64-512 |
| chenwainuo gv (K split over warps in one CTA) | H200 | small-m projections | within 0.6-0.75 us of a bare HBM stream; a TMA ring + mbarrier + split-K skeleton was 4.6 us slower; 16 K-warps x 1-deep register ring beat 8 warps x 2-deep by 0.4-0.8 us |
| Triton cp.async split-K GEMV (OKC competitor survey) | H200 | pooler / qkv | 3.6-3.7 TB/s on pooler, only 2.6-2.8 TB/s on qkv |
| infraax / iyerramji sliced-unpooler kernels (IX `sonnet_v5g.py` G3, IY `docs/V22_TINYGEMM_RESULT.md`) | H200 | unpooler, M<=8 | 4.3-6.2 us vs 7-8.5 us for cuBLAS plus pad |
| FlashInfer `tinygemm_bf16` (IY, M=8) | H200 | unpooler / o | unpooler 7.10 -> 4.88 us, but o 6.50 -> 10.44 us |
| cuBLAS at M=1 (SamMausberg/verified-progress PR #91, via research_gemv.md) | GH200 | 2560-wide outputs | 49-68% of read peak (split-K `nvjet` + `splitKreduce_kernel`); a Triton split-K skinny GEMM with PDL beat cuBLAS by 2-12% at M=2-16 |
| GPU MODE NVFP4 GEMV contest (kernelbot-data) | B200 | contest geomean | best 18.50 us vs an 8.63 us SOL geomean; top five within 6%; all plain `ld.global` with cache hints (`no_allocate` + `evict_first` for the matrix, `evict_last` for the vector), no TMA, cp.async, clusters or split-K, kernel per shape, many small CTAs, capped registers |
| Megakernels (Hazy, ForgeMegakernel, Cohere) | H100 | whole-model batch-1 decode | Hazy 78% of HBM vs ~50% for vLLM/SGLang; ForgeMegakernel 50.5-85.9% MBU; Cohere 62% of SoL vs vLLM 39% |
| TensorRT-LLM Muse Spark PRs [#20844](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>) / [#20625](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>) | GB300 | per-rank QKV [2304, 8192], o_proj [8192, 1024], unpooler [1024, 4096] | no us published; our own decode-1 projections were ~57 us vs a ~30 us floor with cuBLAS split-K plus 3 split-K reduce kernels, the gap these PRs target |

The dsx-amd split-1 row is not a wvSplitK kernel: a block there owns 64 rows (4 waves of 16-row MFMA tiles), so a
5120-row matrix gives only 80 blocks for 304 CUs. It shows the failure mode that wvSplitK avoids by giving a wave two
rows instead of sixteen.

## Tradeoffs and pitfalls

- **Parallelism comes only from N.** With no K split, the number of concurrent streams is N / rows-per-warp. The Muse
  direct path lost on every m=1 shape (pooler 28.5 vs 20.6 us) because few warps per SM each streamed a long K alone;
  the reductions it removed cost less than the parallelism it gave up. Size rows per warp so the grid gives several
  warps per SM or CU, or fall back to split-K ([decode-gemv-split-k-sizing](decode-gemv-split-k-sizing.md)).
- **Warps per SM matter even without a split.** The same OKC extraction recorded 0.6 TB/s with 4 warps per SM against 3.3
  TB/s with 8 warps x 4 CTAs; a register ring needs about 32 warps per SM.
- **Issue every load before any branch.** The dsx-amd lessons list this next to the wvSplitK rule; loads behind a
  condition serialize the stream. dsx-amd also found deeper prefetch and more waves did not lift its k-sliced kernel
  above ~1.7 TB/s, while unconditional loads there were slower, so the fix is the structure, not the prefetch depth.
- **Too much per-thread unroll can hurt.** H100 data quoted in research_gemv.md shows deep per-thread `ld.global`
  unrolling (8 deep) losing about 35%; pocket-engine settled on 4 loads per row per lane with 2 rows.
- **Odd row counts compile badly.** pocket-engine's 3-row FP8 instantiation (`skinny_fp8_r3`) compiled poorly, so 3
  activation rows run the 4-row kernel.
- **Library defaults are shape-dependent.** SGLang enables its GEMV only for m=1 and some N, because cuBLAS already
  runs near 3.9 TB/s around N = 16K and beat it at K=5120 with small N.
- **Small matrices are dominated by fixed cost.** Products of 6-12 MB (dsx-amd wq_a 6.5 MB, sh_w1 11.8 MB) stayed at
  1-1.7 TB/s whatever the inner loop, from launch ramp and tail; only fusing products into fewer launches fixes that.
  The Muse research puts the H200 cost at about 3 us fixed per call plus 3.9 TB/s, which spends 25-60% of an 8-37 MB
  shape on fixed cost. Reference points it collected: an empty kernel in a CUDA graph costs ~1.3 us on H100, and
  SGLang's fitted per-launch cost is ~4.63 us including ramp and tail.
- **TMA and persistent scheduling are not needed for the stream.** TMA reaches ~91% of peak on H800 but adds ~170
  cycles of latency, so it needs deeper pipelines; the B200 GEMV contest leaders used none, and in a GEMM contest
  entry a persistent CLC schedule was slower than a static one.
- **Throughput falls with rows.** On the dsx-amd kernels wo_b ran 3.78 / 2.41 / 1.47 TB/s at 1 / 8 / 16 tokens; keep
  the skinny path to 1-4 rows and hand larger batches to a tile kernel (pocket-engine's FP8 path reads a bf16 copy of
  the same weights for larger batches, exact because the scales are powers of two).
- **Determinism.** The in-warp reduction order is fixed, so pocket-engine's skinny products are bit-reproducible; a
  split-K variant with atomics would not be.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang/blob/f967418a35cf125cc9840df21066a66258023364/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py>)
- [\[GDN\] Fused qkvzba split for non-pow2 v-head ratios, default FlashInfer GDN prefill on SM90, and an opt-in Hopper bf16 GEMV backend](<https://github.com/sgl-project/sglang/pull/34307>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>) — [Citation 1](<https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L357-L577>), [Citation 2](<https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/vllm/model_executor/layers/utils.py#L288-L369>)
- [Improve wvsplitK tile and balance heristics.](<https://github.com/vllm-project/vllm/pull/29937>)
- [GPUMODE/kernelbot-data](<https://huggingface.co/datasets/GPUMODE/kernelbot-data>)

## Related techniques

- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<../low-level-gpu/load-cache-path-qualifiers.md>)
- [Stage GEMV activations in shared memory vs reading them from global](<./gemv-activation-smem-staging.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)

<!-- END GENERATED REFERENCES -->
