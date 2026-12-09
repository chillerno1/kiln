---
id: hyper-connection-q8-weight-only
name: Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
  - model-specific
summary: Quantize Qwen4's 81 BF16 hyper-connection down/up matrices to per-32 Q8_0 on the GPU at
  load, keep the activations FP16, and convert the INT8 weights to FP16 exactly in registers
  (byte-permute into 0x64xx, subtract 1152) for FP16 mma.sync; this frees ~300 MiB of GPU0 and cuts
  both HC kernels by about 30% with no measurable teacher-KL change, while INT8 activations (W8A8)
  were measured and rejected.
hardware:
  - RTX 3090 (sm_86) x2
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4 via PCH
  - no NVLink/P2P
  - Strix Halo (gfx1151), RDNA4 (gfx12), RTX A4000 (Strata)
hardware_features:
  - mma.sync m16n8k16 FP16 with FP32 accumulate
  - __byte_perm (PRMT) magic-number INT8->FP16
  - cp.async tile staging
  - split-K
model_features:
  - hyper-connections hc_count=4 with low-rank 256
  - 81 HC sites
  - hc.down [256, 8192] and hc.up [8192, 256]
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next (Strata)
bottleneck: memory bandwidth
related:
  - low-rank-hyper-connection-tensor-core-kernels
  - hyper-connection-fusion
  - hyper-connection-sinkhorn-mix-kernels
  - hyper-connection-redundant-work-elimination
  - magic-number-byte-perm-dequant
  - sensitivity-tiered-mixed-precision-plan
  - q8-0-planar-dp4a-gemv
  - int8-imma-q8-0-prefill-gemm
  - producer-epilogue-activation-quant
  - teacher-logit-kl-quality-gate
  - multi-gpu-tiered-expert-placement
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: hc_down 11.0 -> 7.6 us, hc_up_mix 9.6 -> 6.9 us per call (~-0.5 ms per verify step); ~300
      MiB freed on GPU0 so --gpu0-expert-frac 0.50 serves 1M NVFP4 context (24,068 / 24,576 MiB);
      teacher KL 0.1557-0.1591 vs 0.16136 BF16 baseline (within +-0.005 noise)
  - project: other:strata
    status: default
    date: 2026-10-22
    result: Strix Halo decode about +9% (+7.9% to +10.7% across json, code, tool call, chat and agent
      prompts); KL vs bf16 read over 4,995 forced positions 0.0251, top-1 95.4% (RTX A4000,
      IQ3_XXS), the same level as bf16 with experts computed on CPU instead of GPU (0.0228, 95.4%)
lineage:
  origin: Quantizing hyper_connection tensors to 8-bit follows Unsloth's and mlx-community's Qwen4
    releases (both store hyper_connection* as Q8_0; Alibaba FP8/NVFP4 and RadixArk kept BF16).
    seppia PR 22 (sfumato-ai) had fused Q8 HC GEMV epilogues. The weight-only choice, the load-time
    GPU quantization and the exact conversion kernels are q4x's; the magic-number INT8->FP16
    conversion is a known dequant idiom (FasterTransformer / Marlin family).
  credit:
    - Unsloth
    - mlx-community
    - sfumato-ai (seppia)
    - q4x-wave4 session (Claude Opus 5.5; from an Antigravity research brief)
    - Niko1221 and Strata contributors (STRATA_HC_Q8)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/sfumato-ai/seppia.git
    - https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
---

## What it does

Qwen4-35B-A3B has hyper-connections (hc_count = 4, low rank 256) at 81 sites. Each site has a down matrix
`hc.down [256, 8192]` and an up matrix `hc.up [8192, 256]`, all BF16, read every layer of every token. In q4x on
2x RTX 3090 they cost 685 MB of reads per verify step (1.67 ms, about 13% of the step), and the BF16 copies took
VRAM that GPU0 needed: `--gpu0-expert-frac 0.50` at 1M-token context ran out of memory by about 50 MiB.

The technique quantizes those matrices to Q8_0 (one FP16 scale per 32 INT8 weights) on the GPU at load time and
frees the BF16 copies. The kernels keep FP16 activations and convert each INT8 weight to FP16 exactly in registers
before an FP16 tensor-core MMA, so the only error is the weight rounding. Quantizing the activations to INT8 as well
(W8A8 on INT8 tensor cores, the brief's original plan) was measured and rejected.

## How it works

**Load-time quantization.** `quantize_bf16_to_q8r` runs on GPU0 per 32-weight block: `d = fp16(amax / 127)`,
`q = clamp(round(v / d), -127, 127)`, stored planar (codes and scales separately). No `.q4x` file change is
needed; `Q4X_HC_BF16=1` keeps the BF16 path bit-identically.

**Exact INT8 -> FP16.** Codes are stored biased (`u = q ^ 0x80808080`, 0..255). `i8x2_to_h2` uses one
`__byte_perm(u, 0x64646464, sel)` to place two code bytes under a 0x64 high byte, which as FP16 is exactly
`1024 + u`; one `__hsub2` of 1152.0 (0x6480) gives `q` exactly for every int8 value. `sel` = 0x4140 picks bytes 0,1
and 0x4342 bytes 2,3.

**Tensor-core tile (`q8w_tile16_k256_f16`).** A warp handles 16 weight rows x 256 K, staged in shared memory
`s_w [16][272]` by `cp.async`, converted to FP16 A fragments in registers, multiplied with FP16 activation B
fragments on `mma.sync.m16n8k16` with FP32 accumulation, per-32 scales applied per block. K is permuted the same way
in A and B (`k = tig*4 + {0,1,2,3}` maps to MMA slots `{tig*2, tig*2+1, tig*2+8, tig*2+9}`), so A comes from the
same conflict-free u32 shared loads the INT8 MMA used and B is one 8-byte load of 4 consecutive FP16 activations.
`q8w_load_x` prefetches a lane's whole B operand up front so activation loads overlap the weight `cp.async`.

**hc_down_inject (`_t8` / `_t16`, T = 1..16 tokens).** Split-K 8 x 4 slices over K = 8192 with a whole 16 x 256-byte
`cp.async` tile per warp. The 4 BF16 inject rows are split-K too, accumulated raw into `lo + T*256`, and the up kernel
turns them into `post = 2 * sigmoid(x / 4)`. Full-K inject CTAs had been a +4.3 us critical path.

**hc_up_mix (`_t8` / `_t16`).** 64 CTAs x 8 warps, FP16 `silu(lo / 4)` in shared memory, optional inline Q8_0
emission of `mixed` (not wired to consumers yet). The `_t8` and `_t16` entry points are separate so static shared
memory is not doubled.

**Producers and prefill.** The HC norm kernels (`hc_grouped_norm`, `hc_combine_and_norm`, `moe_combine_hc_and_norm`)
emit FP16 `normed` directly. Prefill multiplies FP16 normed activations by dequantized FP16 weights via cuBLAS
(`inject_f16` copy, `hc_silu_div_f16`), avoiding f32 -> f16/bf16 re-conversion.

## Why it fits the hardware and the model

The HC matrices are small and read at every one of 81 sites per token, so their bytes are a fixed tax on each decode
and verify step, and on the 2x3090 split every MiB on GPU0 is a MiB not holding experts. Halving the bytes pays in
VRAM even when the time saving is smaller than the byte ratio. Weight-only keeps the error to one rounding of the
weights; the weight-only-rounding flag showed that almost all of W8A8's extra error came from the activations. The
kernels are bandwidth- and latency-bound rather than MMA-bound, so running FP16 MMA (half of Ampere's INT8 MMA rate)
costs nothing measurable, and the exact conversion is one `PRMT` and one `HSUB2` per two weights.

## Results

All on 2x RTX 3090 with a 1M-token NVFP4 KV cache (commit [revision omitted], 2026-12-05):

| Measurement | BF16 HC | Q8 weight-only HC |
|---|---|---|
| hc_down_inject per call | 11.0 us | 7.6 us |
| hc_up_mix per call | 9.6 us | 6.9 us |
| Verify step | | about -0.5 ms |
| GPU0 VRAM | `--gpu0-expert-frac 0.50` OOM by ~50 MiB | ~300 MiB freed; 0.50 serves 1M ctx at 24,068 / 24,576 MiB |
| Teacher eval KL | 0.16136 | 0.1557-0.1591 (noise +-0.005); T=8 chunks 0.158-0.162 vs 0.154 |
| Logits rel_l2 vs golden | 0.138 | 0.134 |
| 4K prefill | | -0.9% |

The alternative, INT8 activations on `mma.m16n8k32`, gave parity KL 0.0477 against 0.0235 and +0.0012 teacher KL,
and was rejected. A temporary flag that rounded only the weights through Q8 separated the two error sources:
weight-only Q8 alone gave parity KL 0.0251.

An earlier offline ablation (2026-12-03, `dense_q8_with_hc` in quant/PARETO_REPORT.md) had measured Q8_0 HC at
+0.0016 Prose+Long KL and +0.0026 All-6 KL (0.13403 vs 0.13143) and kept BF16 at the time. The 2026-12-05 teacher
eval's noise band (+-0.005) is wider than that difference, and the VRAM became the binding constraint, so Q8 shipped.

**Strata (Qwen3.8-Flash-Next).** Strata reads the hyper-connection down and up projections as Q8_0 by default on Strix
Halo (gfx1151) and RDNA4 (gfx12), quantized at load from the pack or taken from the GGUF's own Q8_0, which halves the
13.3 MB each read moves. Decode is about 9% faster on Strix Halo (+7.9% to +10.7% by prompt kind). Quality was measured
with its teacher-forced yardstick (RTX A4000, IQ3_XXS, 5 texts of 1,000 tokens, reference = the bf16 read, 2026-10-22);
the Q8_0 weights are the same bytes on every card:

| Text | Top-1 same | KL |
|---|---:|---:|
| Code | 97.9% | 0.0077 |
| Documents | 93.5% | 0.0229 |
| English | 94.7% | 0.0107 |
| Other languages | 98.0% | 0.0060 |
| Agent transcript | 93.0% | 0.0779 |
| All 4,995 positions | 95.4% | 0.0251 |

For scale, a rounding-only difference the engine takes whenever an expert is not resident (bf16 on both sides, the
experts computed on the CPU instead of the GPU) gives KL 0.0228 and top-1 95.4% over the same positions, so the 8-bit
read sits at the engine's own implementation-noise level. It is not bit-identical: a greedy answer can take another
token at a near tie.

## Tradeoffs and pitfalls

- The 16-position golden parity gate (mean KL <= 0.024) failed at 0.040-0.061, driven by 1-2 high-entropy positions
  and atomicAdd ordering noise (16/16 top-1 still matched). It was accepted because the teacher eval and rel_l2
  improved. Gates on a handful of positions are noisy for numerics changes.
- The expected ~1 ms per step decode gain did not show in live HTTP throughput (within noise). ncu showed the kernels
  latency-bound at about 35% DRAM throughput, so halving bytes did not halve time; later ncu of `hc_down` q8w found
  22% DRAM throughput and 0.41 waves (64 CTAs, 42.5 KB shared memory, 1 CTA per SM), a grid underfill target.
- The Q8 path skipped writing `hc_normed_bf16`, which the CUDA-graph forward still read. Eval passed (it does not use
  the graph) but graph-mode speculative acceptance fell 5.37 -> 2.59. Check every consumer of a buffer you stop
  writing, in both graph and eager paths.
- Inject CTAs streaming all 8,192 K were the critical path until they were spread over 8 split-K CTAs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia.git>)
- [unsloth/Qwen4-35B-A3B-GGUF](<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>)

## Related techniques

- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<../model-specific/low-rank-hyper-connection-tensor-core-kernels.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<../model-specific/hyper-connection-sinkhorn-mix-kernels.md>)
- [Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn fixed-point exit](<../model-specific/hyper-connection-redundant-work-elimination.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<../quant-calibration/sensitivity-tiered-mixed-precision-plan.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<../gemm-gemv/int8-imma-q8-0-prefill-gemm.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)

<!-- END GENERATED REFERENCES -->
