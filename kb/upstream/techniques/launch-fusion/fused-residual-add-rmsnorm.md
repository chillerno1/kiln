---
id: fused-residual-add-rmsnorm
name: Fused residual add + RMSNorm
category: launch-fusion
secondary_categories:
  - numerics
  - multi-gpu
summary: Add the residual and normalize in one kernel on the unrounded f32 sum (optionally
  zero-centred weights, a peer GPU's partial, a row gather and quantized output), instead of
  separate add and norm launches.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - RTX 3090 (sm_86) x2
hardware_features:
  - 128-bit vectorized loads (uint4 / float4)
  - block reductions
  - mapped host memory reads over PCIe
model_features:
  - pre-norm residual stream
  - zero-centred (1 + w) RMSNorm weights (Qwen3.5/3.8)
  - SwiGLU
  - DFlash2 drafter dynamic depthwise conv
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen4-35B-A3B (DFlash2 drafter)
bottleneck: latency/launch
related:
  - fused-allreduce-residual-rmsnorm
  - deferred-rmsnorm-into-consumer-gemm
  - producer-epilogue-activation-quant
  - fused-gate-up-swiglu
  - nccl-free-allreduce-via-mapped-host-memory
  - skip-scale-before-rmsnorm
  - cluster-dsmem-boundary-norm
  - fused-qk-norm-rope-kv-store
  - dflash-block-diffusion-drafter
  - early-pre-expert-norm
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: Not measured in isolation; AMD variant 4.2 -> 3.4 us per row after hoisting all loads before
      branches
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
  - project: q4x
    status: default
    date: 2026-12-05
    result: Part of a commit that took the DFlash2 step 14.95 -> 12.39-12.45 ms (2x RTX 3090, with
      small-N MMA and split-K down_proj)
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: unmeasured
lineage:
  origin: Standard serving-engine fusion (vLLM's fused_add_rms_norm op and its add_rms compile pass).
    Our kernels were written in-house; none of the commits or code comments cite a source.
  credit:
    - vLLM project
    - project contributors (switchyard and pocket-engine sessions)
    - the project team + q4x/q38x agents
  confidence: medium
  source_urls:
    - https://docs.vllm.ai/en/latest/design/fusions/
---

## What it does

In a pre-norm transformer every sublayer ends with `h = h + f(norm(h))`, and the next sublayer starts with
`norm(h)`. Run naively that is an elementwise add kernel and an RMSNorm kernel, each reading and writing the full
hidden row. At decode batch sizes both are pure launch and bandwidth overhead. The fused kernel reads the branch output
and the residual once, adds them, writes the updated residual, reduces the sum of squares and writes the normalized
row, in one launch and one pass over the data.

Each project bolted extra work onto the same pass: a row gather (pocket-engine), an FP8 or Q8 copy of the normalized
row for the next GEMM (pocket-engine, q38x, q4x), the other GPU's tensor-parallel partial read from mapped host memory
(q38x), or a preceding depthwise conv (q4x's DFlash2 drafter).

## How it works

**pocket-engine `rmsnorm`.** One block per output row. Signature roughly
`rmsnorm(x, res, w, out, gather, hidden, eps, add, write_res, fq, fs, fmode, frows)`:

- `add == 0`: `out[r] = norm(res[src])`.
- `add == 1`: `sum = x[src] + res[src]`; `out[r] = norm(sum)`; `res[src] = bf16(sum)` unless `write_res == 0`.
- `src = gather ? gather[r] : r`. The gather map lets the final norm before the LM head pick only the last token of
  each sequence, so the LM head runs on those rows only.
- Each thread holds up to 4 chunks of 8 bf16 values (`uint4` loads, unpacked to f32), so a row can be up to
  `4 * 8 * blockDim` elements. The sum stays in f32 registers; **the norm is computed on the unrounded f32 sum**,
  while the residual written back is bf16. Block sum via shared memory, `scale = 1/sqrt(ss/hidden + eps)`, then
  `o = v * scale * w` written as bf16 and, with `fmode` set, also quantized to FP8 for the next GEMM.
- `hidden` is a multiple of 256, so whole warps are in or out of range and the tail check is cheap.
- `silu_mul` does the same for the MLP: `bf16(silu(gate) * up)` from the fused gate|up output, optionally FP8.

**q38x `residual_add_rmsnorm_1plusw`** (Qwen3.8-27B, TP2 over two RTX 3090s without P2P). The residual stream is
f32. Grid (T), block 256, `H % 8 == 0` (H = 5120). Per 8 elements: two `float4` loads of x, two of the local delta,
one `uint4` (8 bf16) load of the peer GPU's partial from mapped host memory, add, write x back, accumulate the sum of
squares. Then a warp/block reduction, `rsqrt`, and `y = x * inv * (1 + w)` with the zero-centred bf16 weight. Passing
null pointers turns parts off (norm only, add only, TP=1). A `residual_add_q8_rmsnorm_1plusw` variant writes Q8
activations for the next quantized GEMV. This makes the fused kernel double as the second half of a PCIe all-reduce.

**q4x `df2_dyn_conv_resid_rmsnorm`** (DFlash2 drafter for Qwen4-35B-A3B). Per channel it computes the drafter's
dynamic depthwise conv, adds the residual, reduces for RMS in the block, and writes both FP16 and Q8 copies, so the
next projection reads Q8 directly. This removes three small kernels per drafter layer x 5 layers on every speculative
step.

**switchyard-cuda** (Qwen3.5 0.8B-4B on H100 and 5090) had the original form: the residual add folded into the
following RMSNorm plus a single SiLU*up kernel. That engine moved into the pocket-engine repo, which carries the
current version.

## Why it fits the hardware and the model

The add and the norm touch the same row, so fusing halves the bytes moved and removes a launch. Hidden rows are 2-20
KB, so the work per launch is microseconds and launch overhead is a large share. Vectorized 128-bit loads keep the
single pass at full bandwidth.

Qwen3.5/3.8's zero-centred RMSNorm stores `w` such that the multiplier is `1 + w`. pocket-engine's kernels take f32
weights with the `+1` already folded in at load (`src/source.rs` ~line 620 adds 1.0 to safetensors weights; GGUF
files already store `1 + w`); q38x applies it in the kernel from bf16 weights. Normalizing the f32 sum before rounding avoids a bf16 rounding step that
the reference does not have, which keeps outputs closer to the PyTorch reference.

## Results

No project measured this fusion alone. The only number is pocket-engine's AMD variant on MI325X (the tested revision,
2026-10-14), which went from 4.2 to 3.4 us per row with the add, inside a graph and bitwise unchanged, after a
load-ordering fix (issue every global load before any branch, so the loads overlap). q4x's
DFlash2 conv+residual+norm kernel landed in commit [revision omitted] together with an 8-warp small-N BF16 MMA and a split-K
down_proj; the step went from 14.95 ms to 12.39-12.45 ms on 2x RTX 3090, but the share from this kernel is not
separated.

## Tradeoffs and pitfalls

- Writing the residual in bf16 while normalizing the f32 sum means the next layer sees a residual rounded once more
  than the norm did (our reading of the pocket-engine code; no project measured the KL effect of either choice).
- q38x keeps the residual stream in f32 (twice the bytes of bf16), which avoids that rounding entirely at the cost
  of reading and writing 4 bytes per element instead of 2.
- In pocket-engine the gather path reads and writes the residual at `src` and writes the output at row `r`; a
  variant that mixed the two indices would write residuals to the wrong rows (our reading of the code, not a bug
  that was hit).
- On AMD, a branch between loads serializes them; issue all loads first (the 4.2 -> 3.4 us fix).
- Row length limits are hard-coded by the register layout (`4 * 8 * blockDim` in pocket-engine, `H % 8 == 0` in
  q38x); a model with a different hidden size needs a different instantiation.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fusion torch.compile passes - vLLM](<https://docs.vllm.ai/en/latest/design/fusions/>)

## Related techniques

- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<./fused-allreduce-residual-rmsnorm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<../multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md>)
- [Drop constant global scales that a following RMSNorm cancels](<../numerics/skip-scale-before-rmsnorm.md>)
- [Cluster-split layer-boundary norm with DSMEM reduction](<./cluster-dsmem-boundary-norm.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<./fused-qk-norm-rope-kv-store.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<./early-pre-expert-norm.md>)

<!-- END GENERATED REFERENCES -->
