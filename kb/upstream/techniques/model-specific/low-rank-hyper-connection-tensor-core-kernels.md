---
id: low-rank-hyper-connection-tensor-core-kernels
name: Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1,
  BF16/INT8 MMA small-M)
category: model-specific
secondary_categories:
  - launch-fusion
  - gemm-gemv
summary: Implement Qwen-family 4-stream gated-residual hyper-connections (grouped RMSNorm, low-rank
  down and inject, sigmoid up gate and mix) with a CUDA-core path at T=1, BF16 mma.sync paths for
  small-M decode and verify, cuBLAS for prefill, and fused combine/norm/residual writes; in q4x the
  tensor-core paths cut hyper-connection time from 4.58 to 2.20 ms per verify step on an RTX 3090.
hardware:
  - RTX 3090 (sm_86)
  - RTX PRO 5000 (sm_120)
  - RTX 5090 (sm_120)
hardware_features:
  - mma.sync BF16 tensor cores
  - cp.async.cg 128-bit loads
  - ldmatrix.x4
  - INT8 weight-only Q8_0
model_features:
  - "hyper-connections hc_count=4 (Qwen4: D=2048, low rank 256; Qwen3.8-Flash-Next: D=2560, low rank
    320)"
  - 81 HC sites in Qwen4 (2 per layer plus final mixer)
  - MTP head input from streams
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - hyper-connection-q8-weight-only
  - hyper-connection-fusion
  - hyper-connection-redundant-work-elimination
  - hyper-connection-sinkhorn-mix-kernels
  - cp-async-cg-ldmatrix-small-m-gemv
  - int8-mma-small-batch-verify-gemm
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: "HC 4.58 -> 2.20 ms per M=8 verify step on RTX 3090; nsys: hc_down_inject_mma_t8 11.0 us and
      hc_up_mix_mma_t8 9.6 us per site, 81 sites"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: up+mix MMA 11.2 -> 7.2 us at T=16; hc+gdn 5.11 ms of a 12.69 ms T=1 decode step on the test
      machine (2x RTX 3090)
  - project: other:strata
    status: default
    date: unknown
    result: "GR_V3: +1.2% decode with identical tokens on RTX PRO 5000; slower on sm_86, so per-arch
      defaults"
lineage:
  origin: Hyper-connections as an architecture are from ByteDance Seed (Zhu et al., arXiv 2409.19606);
    the Qwen4 gated-residual variant is Qwen's. q4x's kernels were written from equations checked
    against llama.cpp qwen4exp.cpp and exllamav3 modules/hyperconnections.py, with Strata's hc.cuh
    (single-launch cooperative grid-barrier HC) and dsx's fused HC as references; qfnx ported q4x's
    kernels.
  credit:
    - Defa Zhu et al., ByteDance Seed (Hyper-Connections)
    - Qwen team
    - Niko1221 / @coldniko and Strata contributors
    - turboderp (exllamav3)
    - llama.cpp contributors
    - project contributors sessions (q4x, qfnx)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2409.19606
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp/pull/33626
    - https://github.com/persano/Dangerous-Strata
---

## What it does

Qwen4-35B-A3B and Qwen3.8-Flash-Next replace the single residual stream with 4 parallel streams (hyper-connections,
HC). Before every attention and MoE sublayer, and once more before the head, the model normalizes the 4 streams,
projects them down to a low-rank vector, and from it computes a per-channel gate that mixes the 4 streams into the
sublayer's input, plus 4 scalar "inject" weights that say how much of the sublayer's output to add back to each
stream. Each site is therefore 3 skinny matrix products with large weight matrices ([256, 8192] down, [8192, 256]
up, [4, 8192] inject for Qwen4) and several elementwise steps. Qwen4 has 81 sites per token.

At decode and speculative verify (a handful of tokens) these are weight-read-bound GEMVs, and naive kernels made HC
one of the biggest items in the step: in q4x it was 2.27 ms of a 10.98 ms M = 1 step and 4.6 ms at M = 8 verify. The
technique is a set of kernels chosen by token count T, so each regime uses the cheapest arithmetic that keeps the
weights streaming at full bandwidth, plus fusions that remove the elementwise passes between sites.

## How it works

Per token, with streams `x [4, D]` FP32 (q4x `hc.cuh` header, verified against llama.cpp `qwen4exp.cpp` and
exllamav3 `hyperconnections.py`):

```
xn[c,:]  = rmsnorm(x[c,:]) * (1 + w_norm[c,:])          # grouped per-stream RMSNorm, zero-centred gamma
lo[r]    = silu( (W_down[r] . flatten(xn)) / 4 )         # W_down [R, 4D]
gate[c,j]= sigmoid( W_up[c*D+j] . lo )                   # W_up   [4D, R]
u[j]     = 0.25 * sum_c xn[c,j] * gate[c,j]              # sublayer input
a[c]     = 2 * sigmoid( (W_inject[c] . flatten(xn)) / 4 ) # W_inject [4, 4D]
# after the sublayer produces b:
x[c,:]  += a[c] * b
```

The embedding is expanded into 4 identical streams; the final mixer feeds the lm_head with no extra norm. Qwen4 uses
D = 2048, R = 256; Qwen3.8-Flash-Next uses D = 2560, R = 320.

Paths, chosen on the host by T (qfnx `ops/hc.rs`, same structure in q4x):

| T | down + inject | up + mix | activations |
|---|---|---|---|
| 1 | `hc_down_inject_t1` (2 rows per CTA, `__launch_bounds__(256, 6)`) | `hc_up_mix_t1` | FP32, CUDA cores |
| 1-16 | `hc_down_inject_decode` (one output row per block, 260 blocks so the GPU is full) | `hc_up_mix_decode` (up vector in shared memory, 4-way split) | FP32, CUDA cores |
| 2-8 / 2-16 | `hc_down_inject_mma_t8` / `_t16` | `hc_up_mix_mma_t8` / `_t16` | BF16 xn and lo, FP32 accumulate, mma.sync |
| > 16 | cuBLAS BF16 GEMMs + `hc_silu_div_bf16`, `hc_post_act_inplace`, `hc_apply_up_mix` | | BF16 |

Details that matter in the MMA kernels (q4x `hc_down_inject_mma_t8`, grid (17, 5), 128 threads):

- Weights stream through double-buffered `cp.async.cg` 128-bit loads that bypass L1, 16 rows x 32 BF16 per stage
  (64 B per row, 4 consecutive lanes per row, fully coalesced).
- Shared-memory rows use a stride of 40 BF16 (80 B) so the 8 rows read by one `ldmatrix.x4` hit 8 distinct banks.
- Block `blockIdx.x == 16` computes the 4 inject rows directly, so the 4 `post` scalars need no atomics.
- The down kernel splits K across blocks and atomically adds the raw dot product into `lo`, which the preceding
  norm kernel pre-zeroes; the up kernel then applies `silu(lo / 4)` itself. The CUDA-core paths instead store
  `silu(dot / 4)` directly. The two conventions must not be mixed.

Fusions: `hc_combine_and_norm` and `moe_combine_hc_and_norm` do the residual write `x += a*b` for the previous
sublayer and the next site's grouped norm in one pass over the streams (layers 1-38). In qfnx, prefill sites run
in 4 launches (`hc_pf_norm_inject`, cuBLAS down, SiLU to BF16, a tensor-core up GEMM with the mix in its epilogue);
neither the FP32 `normed [T, 4D]` nor the `[T, 4D]` up logits are written, which had been about 60% of the old
prefill path's DRAM traffic, because the epilogue recomputes `xn` bit-identically from the streams and the stored
inverse RMS. Later q4x work moved `down` and `up` to weight-only planar Q8_0 (`quantize_bf16_to_q8r` at load:
int8 values plus an F16 scale per 32, quantized with the F16-rounded scale so dequant is self-consistent), halving
their decode DRAM traffic and freeing about 300 MiB of GPU0 VRAM.

## Why it fits the hardware and the model

The HC weights are small per site but are read at every one of 81 sites per token: in q4x's verify step HC read
685 MB of BF16. At T <= 16 the arithmetic intensity is tiny, so the job is to stream those bytes at full bandwidth
and do the FLOPs with whatever unit keeps up. At T = 1 FP32 CUDA-core dot products already keep up and avoid BF16
conversion of activations. At T = 2-16 the CUDA-core kernels become compute-limited (each weight byte feeds up to
16 FMAs), and sm_86 BF16 `mma.sync` restores the bandwidth-bound regime. Above 16 tokens, cuBLAS is better. The
low-rank structure (R = 256 or 320) is what makes the down projection a reduction over a long K = 8192 or 10240,
which suits split-K across blocks, and makes `lo` small enough to live in shared memory for the up projection.

## Results

| project | hardware | measurement | result |
|---|---|---|---|
| q4x | RTX 3090 | HC time per M = 8 verify step, scalar -> tensor-core kernels ([revision omitted]) | 4.58 -> 2.20 ms |
| q4x | RTX 3090 | nsys wave 3, per site | `hc_down_inject_mma_t8` 11.0 us x 81 (0.89 ms), `hc_up_mix_mma_t8` 9.6 us x 81 (0.78 ms) |
| q4x | RTX 3090 | before tensor cores | HC 2.27 ms of a 10.98 ms M = 1 step, 4.61 ms at M = 8 |
| qfnx | RTX 3090 (the test machine) | up+mix MMA over 8 warps at T = 16 | 11.2 -> 7.2 us |
| qfnx | 2x RTX 3090 (the test machine) | v2 profile, T = 1 decode | hc + gdn 5.11 ms of 12.69 ms |
| qfnx | | accuracy vs references | FP32 paths <= 1.1e-6, BF16 MMA paths <= 9e-4 |
| Strata | RTX PRO 5000 (sm_120) | `STRATA_GR_V3` read split over two kernels | +1.2% decode, identical tokens; slower on sm_86 |

Strata (a third-party engine the project team ran on the test machine) ships three HC fusions with per-architecture defaults:
`STRATA_HC_UPMIX` fuses the up-projection with the gated-residual mix in one kernel, `STRATA_GR_V3` splits the
stream read over two kernels, and `STRATA_HC_REQ8` runs the HC projections in INT8. Only GR_V3 has a published
number in Strata's `docs/DETAILS.md`.

## Tradeoffs and pitfalls

- **Gamma offset.** GGUF converters fold the `+1` into the HC norm gamma; qfnx keeps raw gamma and adds 1 at use.
  Loading a GGUF gamma into a kernel that adds 1 again gives silently wrong outputs.
- **`lo` convention.** Atomic raw-dot accumulation needs `lo` zeroed every step (done by the norm kernel); a path
  that skips the norm kernel, or a CUDA graph that drops the zeroing, accumulates garbage.
- **Atomics and reproducibility.** Split-K atomics on `lo` make results order-dependent at the FP32 rounding level.
  The inject rows were given their own block to keep `post` atomic-free.
- **Per-architecture tuning.** Strata found its GR_V3 variant faster on a large sm_120 card and slower on sm_86, and
  keeps per-arch defaults; q4x's kernel choices are tuned on a 3090 and qfnx notes they should be re-benchmarked
  before retuning on other cards.
- **Precision.** The MMA paths round `xn` and `lo` to BF16 (errors up to 9e-4 vs FP32 in qfnx tests); T = 1 stays
  FP32.
- **Q8 HC weights** save bandwidth and VRAM but are a lossy change, gated separately (see
  [hyper-connection-q8-weight-only](<../quant-weights/hyper-connection-q8-weight-only.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hyper-Connections](<https://arxiv.org/abs/2409.19606>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [model: qwen4](<https://github.com/ggml-org/llama.cpp/pull/33626>)
- [persano/Dangerous-Strata](<https://github.com/persano/Dangerous-Strata>)

## Related techniques

- [Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA](<../quant-weights/hyper-connection-q8-weight-only.md>)
- [Hyper-connection (HC) mix and combine fusion](<./hyper-connection-fusion.md>)
- [Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn fixed-point exit](<./hyper-connection-redundant-work-elimination.md>)
- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<./hyper-connection-sinkhorn-mix-kernels.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<../gemm-gemv/cp-async-cg-ldmatrix-small-m-gemv.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)

<!-- END GENERATED REFERENCES -->
