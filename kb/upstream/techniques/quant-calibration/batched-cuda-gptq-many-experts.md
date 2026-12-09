---
id: batched-cuda-gptq-many-experts
name: Native batched CUDA GPTQ over many experts
category: quant-calibration
secondary_categories:
  - low-level-gpu
  - launch-fusion
  - methodology
summary: Replace GPTQ's Python column loop and the group-scale search with CUDA kernels batched over
  same-shape experts (a warp per weight row, the 128-column block in registers, H^-1 from one
  Cholesky of the reversed Hessian), cutting a DeepSeek-V4.1 layer's 384-expert quant from 159 s to
  ~70 s.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - RTX PRO 6000
hardware_features:
  - warp-level register tiles
  - warp shuffle broadcast
  - shared-memory H^-1 block
  - batched GEMM
  - batched Cholesky / triangular solve
model_features:
  - 15,360 routed experts of identical shape (gate/up 2304x5120, down 5120x2304)
  - one Hessian per expert
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - per-expert-gptq-routing-weighted-down-hessian
  - per-expert-scalar-quant-tiers
  - hessian-weighted-group-scale-refit
  - gptq-error-feedback-on-iq-codebooks
  - layer-streamed-calibration-forward
  - single-gpu-quantizer-worker-pool
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "per expert on an RTX 5090: GPTQ gate+up 73 -> 6.9 ms, down 31 -> 2.5 ms, scale search 3-49
      -> 0.7-9.7 ms; one layer's MoE step 159 -> ~70 s on a 3090; full model ~2.5 h -> ~1.5 h on two
      3090s; integer codes match the old path to >= 99.999%"
lineage:
  origin: GPTQ's blocked column-sequential algorithm (Frantar, Ashkboos, Hoefler, Alistarh); the quant
    pipeline around it came from Xolotl's GSQ tools (Indras-Mirror / Niko1221 and Strata
    contributors). The batched native kernels, the reversed-Cholesky trick and the int8-code handoff
    are original to dsx.
  credit:
    - Elias Frantar
    - Saleh Ashkboos
    - Torsten Hoefler
    - Dan Alistarh (GPTQ)
    - Indras-Mirror / Niko1221 (Xolotl pipeline)
    - dsx
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://github.com/Indras-Mirror/Xolotl
---

## What it does

dsx quantizes every routed expert of DeepSeek-V4.1-Flash-1017 with its own GPTQ pass: 40 layers x 384 experts =
15,360 experts, each with a gate+up matrix pair on a 5,120-wide input Hessian and a down matrix on a 2,304-wide
Hessian. Xolotl's PyTorch GPTQ rounded one column at a time inside a Python loop, about 7,400 iterations per expert
(5,120 + 2,304 columns), each iteration launching a handful of tiny kernels. On the test machine one layer's MoE step took
159 s of a 200 s layer, and the GPU showed "100% busy" while doing almost no arithmetic.

The fix keeps GPTQ's math and changes where it runs: experts with the same shape are stacked into one batch, the
sequential inner loop of each 128-column block runs inside one kernel with the weights in registers, and the
expensive linear algebra around it (H^-1 factor, trailing update, scale search) runs batched.

## How it works

**GPTQ block kernel (`gptq_block_k`).** Launch grid: `blockIdx.y` = expert in the batch, `blockIdx.x` = a group of
8 rows (8 warps per CTA, `__launch_bounds__(256)`). Each CTA first copies the 128x128 block of the expert's upper
Cholesky factor of H^-1 into shared memory, padded to `[128][129]` to avoid bank conflicts. Each warp owns one weight
row; its 128 columns live in registers, 4 per lane (column `c` is in lane `c & 31`, slot `c >> 5`). The column walk:

```
for i in 0..127:
    owner = i & 31; kk = i >> 5
    if lane == owner:
        q   = clamp(rint(w[kk] / s[kk]), lo, hi) * s[kk]     # round with the precomputed group scale
        err = (w[kk] - q) / Hinv[i][i]
        store Q[row, i], E[row, i] = err
    err = __shfl_sync(all, err, owner)                       # one shuffle per column
    for k in 0..3: c = lane + 32k; if c > i: w[k] -= err * Hinv[i][c]
```

So the column-sequential error feedback is register FMAs plus one warp shuffle per column, instead of about eight
tensor kernels per column. The trailing update for the rest of the matrix, `W[:, i2:] -= E @ Hinv[i1:i2, i2:]`, is
one batched GEMM issued by the caller between blocks. Layout is row-major fp32: `W, S, Q [B][R][C]`,
`E [B][R][128]`, `Hinv [B][C][C]`.

**H^-1 factor from one Cholesky (`_hinv_chol_batched`).** GPTQ needs the upper Cholesky factor of H^-1. The
textbook route is factor H, invert, factor again. dsx instead reverses rows and columns (`J H J = M M^T`), factors
once, flips back to get an upper-triangular `N` with `H = N N^T`, so `H^-1 = (N^-1)^T N^-1` and the needed factor is
`N^-1`: one Cholesky plus one triangular inverse, batched over experts. It is 2.2x faster, with relative difference
6e-7 from the old path. Before factoring, dead columns (diag 0) are set to 1 and `damp * mean(diag H)` is added to
the diagonal (dsx used `--damp 1.0`).

**Scale search (`search_scales_k`, `search_scales_w`).** The static-group scale search tries every clip ratio x
denominator x sign candidate per group, weighted by diag(H), in one pass with the group in registers. The first
version used a thread per (row, group); the warp-per-group variant for 64- and 128-weight groups is 8-14x faster
(12 s -> 3.6 s per layer).

**Data movement.** The GPU returns int8 codes instead of fp32 dequantized values to the GGUF writer, 4x fewer bytes
to the host (that one step went 42 s -> 6 s per layer). Experts are queued in batches of 8, or by 160K routed tokens
per batch, and quantized in one call. The compiled `.so` is swapped atomically (4eeaa71), so a chain that is
already running never loads a half-written library after a rebuild.

The same structure carries over to the IQ2_XXS codebook tier (`gptq_iq2_block_k`): a warp per row, the H^-1 block
plus the 256x8 grid in shared memory, joint 8-column rounding to the grid with error feedback.

## Why it fits the hardware and the model

The model property that makes batching pay is 15,360 small matrices with identical shapes, each with its own
Hessian. A single expert's GPTQ is too small to fill a GPU, so the loop is dominated by launch latency; stacking 8-16
experts multiplies the work per launch without changing the number of sequential steps. Inside a 128-column block,
GPTQ is strictly sequential across columns but independent across rows, which maps one row to one warp: a column's
error is computed by one lane and broadcast with a shuffle, and the H^-1 row it needs is already in shared memory.
128 columns x 4 bytes / 32 lanes = 4 registers per lane, cheap on any recent NVIDIA GPU.

It would not pay for a dense model with a handful of large matrices, where PyTorch's blocked GPTQ already launches
big kernels.

## Results

| Measurement | Before | Native | Conditions |
|---|---:|---:|---|
| GPTQ gate+up, per expert | 73 ms | 6.9 ms | RTX 5090 |
| GPTQ down, per expert | 31 ms | 2.5 ms | RTX 5090 |
| Scale search, per expert | 3-49 ms | 0.7-9.7 ms | RTX 5090 |
| Scale search, per layer | 12 s | 3.6 s | RTX 3090, warp-per-group kernel |
| Codes to writer, per layer | 42 s | 6 s | int8 codes instead of fp32 |
| MoE step, one layer (384 experts) | 159-160 s | ~96 s, then ~70 s | RTX 3090 on the test machine, 128 x 2048 calibration tokens |
| Full model | ~2.5 h | ~1.5 h | two RTX 3090s |
| One layer on a rented RTX PRO 6000 | | ~80 s | full build about an hour |

Integer codes match the old path to at least 99.999%, with the same H-weighted error. The agent's first estimate
for plain batching (159 s -> 15-25 s per layer) was far too optimistic: once GPTQ got fast, the Hessian inverse and
GPTQ itself (~16 s each per layer, real math) and the dequantize / error-check / copy-out stages became the cost.

## Tradeoffs and pitfalls

- Rare codes differ from the reference because FMA contraction changes rounding ties; check agreement as a
  percentage of codes and as H-weighted error, not bit-exactness.
- The calibration code's default dtype was bf16; the native wrapper needs explicit fp32 casts (fixed in 8991697).
- After the kernel work, the bottleneck moves to dequantization, error checks and host copies. Profile per stage
  (526c22e added a per-stage timing log) instead of assuming GPTQ still dominates.
- Larger calibration sets (v3a's 192 sequences) did not fit GPU0's 24 GB next to big expert batches: smaller GPTQ
  batches (`V41_BATCH_EXPERTS=4`, `V41_BATCH_TOKENS=80000`), a chunked sum that had been copying an 8 GB tensor, and
  smaller shared-expert chunks were needed, and the final set was cut to 160 sequences.
- Custom kernels are code to maintain next to the reference; `V41_NATIVE=0` keeps the PyTorch path for A/B checks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)

## Related techniques

- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<./hessian-weighted-group-scale-refit.md>)
- [GPTQ error feedback onto llama.cpp IQ codebooks](<./gptq-error-feedback-on-iq-codebooks.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Independent single-GPU quantizer worker pool](<./single-gpu-quantizer-worker-pool.md>)

<!-- END GENERATED REFERENCES -->
