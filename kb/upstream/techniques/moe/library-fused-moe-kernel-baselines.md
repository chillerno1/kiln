---
id: library-fused-moe-kernel-baselines
name: Library fused-MoE kernels as a W4A16 baseline
category: moe
secondary_categories:
  - gemm-gemv
  - quant-weights
  - methodology
summary: Before building on a public MoE kernel, time it on your own shapes against your kernel and
  against the HBM floor; for NVFP4 W4A16 MoE on H200 every candidate (FlashInfer/TRT-LLM CUTLASS
  fused MoE, Marlin, SIMT and Triton bodies, vLLM fused_moe configs, FlashInfer MegaMoE) lost, e.g.
  FlashInfer ran 412 / 530 / 260 us against the custom WGS kernel's 144 / 194 / 95 us.
hardware:
  - H200 (sm_90a)
  - 4x and 8x H200 SXM
hardware_features:
  - TMA warp-specialized mixed-input grouped GEMM (CUTLASS SM90)
  - mma.sync
  - wgmma
model_features:
  - NVFP4 experts (E2M1 x E4M3 scale per 16 x FP32 global scale)
  - post-expert per-route RMSNorm
  - EP8 with 32 local experts
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: memory bandwidth
related:
  - marlin-moe-tuning
  - graph-safe-custom-w4a16-expert-kernel
  - persistent-two-phase-single-launch-moe
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - decode-once-rs-wgmma-expert-weights
  - warpgroup-pingpong-moe-gemm
  - price-moe-floor-from-timed-routing-bytes
  - pdl-library-kernel-coverage
  - trtllm-fused-routing-glue-kernels
  - monomoe-weight-major-persistent-moe
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "FlashInfer 0.7.0.post1 cutlass_fused_moe (MXFP4, non-fused scale tactic) 412 / 530 / 260 us
      at v16 / v32 / d32 (~1.1 TB/s) vs custom WGS 144 / 194 / 95 us: 2.7-2.9x slower, stopped"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: Marlin / fused-lean bodies 10-29 us slower; SIMT bodies 52.8-149 us slower than the
      persistent two-phase kernel
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: "vLLM/SGLang Triton fused_moe H200 configs: idea only (small non-persistent CTAs), no gain
      for our shapes"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Humming W4A16 MoE ~3.1 TB/s with BF16 activations on H200 (arithmetic from its published
      times) vs ours 2.9 TB/s at T=256: used as the public ceiling"
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "FlashInfer Hopper MegaMoE (FP4 weights, FP8 activations): 430-452 us at 8 tokens per rank
      on 4xH200; FP8 activations change numerics, so not allowed under the lossless rule"
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: "Direct transfer of Humming 0.1.12's BF16-activation W4A16 MoE GEMM held: no measured
      speedup; its tensor-scale epilogue scales before the BF16 cast, Stream-K can sum converted
      16-bit slices, fast-math JIT flushes subnormals, and keeping both weight layouts costs 50.625
      GiB/rank against ~1.6 GB of headroom; even full transfer would need >= 3.333 us saved per
      layer to reach a 0.200 ms cycle"
lineage:
  origin: "The libraries: FlashInfer and NVIDIA TensorRT-LLM (CUTLASS SM90 fused MoE, Marlin NVFP4
    MoE, Llama4 min-latency MoE, MegaMoE), IST-DASLab Marlin, vLLM Triton fused_moe and Humming.
    Negative results from OKC competitors alygg77 and GiulianoIntelligence. The decision to test
    FlashInfer as a base came from the project team on 2026-10-29."
  credit:
    - FlashInfer contributors
    - NVIDIA TensorRT-LLM
    - IST-DASLab (Marlin; Elias Frantar et al.)
    - vLLM project (fused_moe, Humming)
    - alygg77
    - GiulianoIntelligence
  confidence: high
  source_urls:
    - https://github.com/IST-DASLab/marlin
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/13476
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/flashinfer-ai/flashinfer/pull/4843
    - https://github.com/flashinfer-ai/flashinfer/pull/6343
    - https://github.com/flashinfer-ai/flashinfer/pull/6999
    - https://github.com/vllm-project/humming/pull/137
    - https://github.com/vllm-project/humming/releases/tag/v0.1.12
    - https://github.com/vllm-project/vllm
    - https://vllm-project.github.io/2026/10/19/humming.html
    - https://vllm.ai/blog/2026-10-21-humming
---

## What it does

This is a measurement method and a set of negative results. When a custom kernel seems stuck, the tempting move is
to adopt a library kernel with a more sophisticated structure (CUTLASS warp specialization, deep wgmma pipelines).
The rule the Muse Spark team followed: before porting a new weight format into a library, time the library's
closest existing path on your exact shapes, on the same harness, against your kernel and against the byte floor,
with a pass/fail gate written down first. For NVFP4 W4A16 MoE on Hopper, every public kernel they checked lost, and
the checks told them where the real ceiling was.

## How it works

**FlashInfer / TRT-LLM CUTLASS fused MoE (the main probe).** FlashInfer 0.7.0.post1's `cutlass_fused_moe` is
TRT-LLM's SM90 TMA warp-specialized mixed-input grouped (ptr-array) GEMM, with CUTLASS's 2-MMA-warpgroup cooperative
and ping-pong schedules and Hopper weight/scale interleave helpers. Its SM90 4-bit x BF16 paths are MXFP4 (E2M1,
UE8M0 scale per 32, no alpha) and INT4 (BF16 scale per 128, per-expert alpha). NVFP4 is E2M1 x E4M3 scale per 16 x
FP32 global scale, so a port would need (a) a new template case with `float_e4m3_t` scales at group 16 in
`moe_gemm_tma_ws_mixed_input_launcher.inl`, (b) E4M3 -> BF16 in the non-fused scale path, (c) `alpha_ptr_array` on
for the per-expert global scale, (d) scale tiles at one byte per 16 weights, and (e) the single-warpgroup small-K
path's K % 128 / N % 128 limits. The fast MXFP4 tactic (`FusedE8M0PreMmaScale`) can't carry E4M3 scales, so the probe
(`s12/fi_moe_bench.py`) timed the non-fused scale tactic, the one an NVFP4 build would actually run. Gate: clearly
faster per byte than WGS (the custom kernel) at v16 / v32, or stop.

**What the other libraries do** (TRT-LLM Hopper survey at d7ec5162, plus vLLM/SGLang code reads):

| kernel | structure | why it doesn't fit |
|---|---|---|
| TRT-LLM Llama4 min-latency MoE | FP8, top-1, <=8 tokens, 2 PDL launches; every CTA recomputes top-1 over 128 logits with a packed int max-shuffle; CUDA-core FFMA, ~4 instructions per FP8 weight | hard-coded shapes, FP8, top-1 |
| TRT-LLM Marlin NVFP4 MoE (PR [#13476](<https://github.com/NVIDIA/TensorRT-LLM/pull/13476>), Nemotron-Super) | dequant puts E2M1 bits into BF16 and folds the exponent-bias fix into the scale multiply, ~8 LOP3 + 4-5 shifts + 4 HMUL2 per 8 values; tokens are the M=16 operand; ~14 launches with EP (moe_align twice, memset per GEMM output, torch SwiGLU, Triton `_sum_topk`); non-local routes clamped to expert 0 with zero weight and still computed | launch count, wasted non-local work; only published number L40S e2e 156.6 -> 161.6 tok/s at batch 1 |
| TRT-LLM weightOnlyBatchedGemv | INT4/INT8 only, one template per M 1-15, magic-number INT4 converter (4 LOP3 + 3 SHF + 4 HFMA2 per 8) | no FP4 |
| CUTLASS bf16 x fp4 SM90 | MXFP4 only, min token tile 64x16, PRMT-LUT decode ~26 instructions per 8 values (~1.8x Marlin), ~9 launches; fused prep and fused finalize are disabled for wfp4a16 | decode cost, tile size |
| vLLM/SGLang Triton fused_moe, H200 config at M=1 | BLOCK_SIZE_M 16, N 32, K 256, 4 warps, 4 stages, SPLIT_K=1, separate launches | only idea: small non-persistent CTAs balanced by the hardware scheduler |
| trtllm-gen MoE, DeepGEMM fp8_fp4_mega_moe | single-launch fused designs | SM100+ only |
| FlashInfer Hopper MegaMoE (PRs [#4843](<https://github.com/flashinfer-ai/flashinfer/pull/4843>), [#6999](<https://github.com/flashinfer-ai/flashinfer/pull/6999>), [#6343](<https://github.com/flashinfer-ai/flashinfer/pull/6343>)) | fused expert-parallel kernel, FP4 weights x FP8 activations | FP8 activations change numerics; its shape gate (`2*I > H`) rejects Muse's shape |

## Why it fits the hardware and the model

Decode-time MoE on H200 is bound by streaming expert weights from HBM (~4.8 TB/s nominal, ~3.9 TB/s measured for a
plain read by Dev 2). A W4A16 kernel must decode FP4 to BF16 in registers and feed tensor cores fast enough to keep
up, and with BF16 activations the decode plus MMA instruction count is the limit. Library kernels built for large
batches (64-row minimum token tiles, many launches, generic scale handling) spend their time on padding, launches
and decode instructions at the 1-256 token shapes that matter for decode and speculative verify. Muse's model also
adds a per-expert post-norm and an NVFP4 two-level scale that no Hopper library supports natively.

## Results

| candidate | conditions | result |
|---|---|---|
| FlashInfer `cutlass_fused_moe`, MXFP4 non-fused scale | H200, judge-like harness, decode_layer shapes v16 / v32 / d32 | 412 / 530 / 260 us (~1.1 TB/s) vs WGS 144 / 194 / 95 us: 2.7-2.9x slower; gate failed, stopped the same evening (2026-10-29 19:41 PT) |
| Marlin / fused-lean MoE bodies (alygg77) | H200, OKC shapes | 10-29 us slower than the persistent two-phase kernel; local gains at d16/v1 did not show on the judge |
| SIMT MoE bodies (alygg77) | same | 52.8-149 us slower |
| WGS32 job tile for 17-32 tokens (alygg77) | same | d32 2.2-3.0 us slower, from the compiler's stage schedule at an equal instruction count |
| Triton expert-major NVFP4 MoE, six structures (GiulianoIntelligence) | H200 | 250-700 GB/s (5-15% of peak), best score 0.2376x; unexplained 2-4 us per-chunk constant. Ruled out: DRAM row layout (worse everywhere), u32 word loads (decode1 396 -> 255 us but M >= 16 regressed ~1.5x from smem broadcast_to + reshape), mul+sum GEMV path (good only at M <= 2), 256-entry LUT dequant (neutral) |
| Humming W4A16 MoE (calibration only; preferred over Marlin on SM90 in vLLM since Sep 2026, per the research subagent) | H200, batch 128, ~2 rows/expert, from Humming PR #175 times | ~3.1 TB/s with BF16 activations vs ~3.8-4.1 TB/s with FP8 activations on the same weights; ours 2.9 TB/s at T=256 |
| FlashInfer Hopper MegaMoE | 4x H200 | 430-452 us at 8 tokens per rank, ~2.8 ms at 2,048; not usable (FP8 activations) |

The conclusion recorded after the FlashInfer probe: "Our MoE is far past this library design, so the MoE leaders'
16% comes from a custom kernel, not from an off-the-shelf one." The Humming calibration set the expectation that
BF16-activation W4A16 on Hopper tops out near 3.1 TB/s with public techniques; the 1.3x gap to FP8 activations
points at the BF16 decode-plus-MMA path as the ceiling. The Nov 2 dead-ends audit of the hj Codex loop recorded
"replacing our MoE with a public SM90 W4A16 kernel" as trap #6. At m = 1, the moe-small-batch survey found no public
Hopper MoE above ~1.4 TB/s while ours ran 2.1 TB/s.

## Tradeoffs and pitfalls

- Time the tactic you would actually run. The MXFP4 fused-scale tactic is faster but cannot carry E4M3 scales, so
  timing it would have overstated what an NVFP4 port could reach.
- Write the gate before the probe and honor it: the FlashInfer port was stopped the moment it failed, before any
  NVFP4 template work.
- "Lossless" rules exclude FP8-activation kernels (MegaMoE, Humming's fast path) even when they are faster.
- A library that accepts the right dtypes can still break the output contract. Humming 0.1.12 admits BF16
  activations, E2M1 weights and one E4M3 scale per 16 K values on SM90, but on the Muse serving stack (Nov 18) its
  tensor-scale path multiplies the FP32 accumulator before the BF16 cast (accumulator 1 + 2^-8 at scale 1.5 gives
  1.5078125 instead of 1.5), the default SM90 heuristic lets Stream-K add already-converted 16-bit slices, its
  generic runner sums down outputs with route weights while Muse needs one unweighted BF16 result per route before a
  per-expert RMS norm, and its JIT enables fast math (FP32 flush-to-zero) by default. Astra's review found one
  adapter that could keep the two prescribed roundings (a power-of-two tensor scale of 2^-119 so the GEMM emits AF's
  first BF16 rounding, with the global scale applied in the activation and finalizer), but it needs a precise
  non-fast-math build and a witness at the subnormal boundary before any timing. The memory side alone blocked a
  side-by-side bank: 864 MiB of codes and scales per rank per central layer, 50.625 GiB/rank over 60 layers for a
  second layout.
- Local gains on small shapes (alygg77's d16/v1) did not reproduce on the judge, so library swaps need judge-like
  timing.
- Library MoE paths often hide many launches and memsets (Marlin NVFP4 ~14 with EP); count them before assuming a
  kernel-level number transfers end to end.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[TRTLLM-12242\]\[feat\] Add Marlin NVFP4 backend for MoE and Linear on Hopper](<https://github.com/NVIDIA/TensorRT-LLM/pull/13476>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [feat(moe_ep): add fused Hopper MXFP4 MegaMoE with autotuning](<https://github.com/flashinfer-ai/flashinfer/pull/4843>)
- [\[SM90\] Add W4A8 MegaMoE support](<https://github.com/flashinfer-ai/flashinfer/pull/6343>)
- [feat(moe_ep): add SM90 NVFP4 x FP8 CuTe DSL MegaMoE backend](<https://github.com/flashinfer-ai/flashinfer/pull/6999>)
- [perf(cuda): release MMA stages earlier and flatten native weight tiles](<https://github.com/vllm-project/humming/pull/137>)
- [vllm-project/humming](<https://github.com/vllm-project/humming/releases/tag/v0.1.12>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm-project.github.io/2026/10/19/humming.html>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm.ai/blog/2026-10-21-humming>)

## Related techniques

- [Marlin MoE block-size and residency tuning](<./marlin-moe-tuning.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<./graph-safe-custom-w4a16-expert-kernel.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)](<./warpgroup-pingpong-moe-gemm.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<../methodology/price-moe-floor-from-timed-routing-bytes.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<../launch-fusion/pdl-library-kernel-coverage.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)

<!-- END GENERATED REFERENCES -->
