---
id: attention-output-gate-fused-epilogue
name: "Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue"
category: attention-kernels
secondary_categories:
  - model-specific
  - launch-fusion
summary: Qwen3.5/3.8 multiply each attention head's output by sigmoid of a per-head gate that comes
  out of the fused q projection; pocket-engine applies it as each attention kernel (decode, split-KV
  merge, flash prompt, wgmma, tcgen05, AMD MFMA) writes O, rounding as the reference does, and
  writes the FP8 copy for o_proj in the same pass.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - none specific (epilogue fusion)
model_features:
  - gated attention (config attn_output_gate)
  - "fused q_proj output: per head 256 q dims then 256 gate dims"
  - head dim 256
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - fused-gated-attention-call
  - fused-split-merge-epilogue
  - producer-epilogue-activation-quant
  - match-reference-rounding-points
  - gdn-output-gate-type-from-checkpoint
  - amd-mfma-attention-transposed-scores
  - split-kv-flash-decoding
  - fa4-tcgen05-attention-tmem
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured in isolation; removes one elementwise pass and one read/write of O per attention
      layer
lineage:
  origin: "The gate itself is the Qwen team's gated attention (Qiu et al., 'Gated Attention for Large
    Language Models: Non-linearity, Sparsity, and Attention-Sink-Free', arXiv 2505.06708, a
    head-specific sigmoid gate after SDPA, used in Qwen3-Next and later Qwen models). Fusing it into
    the attention epilogue is pocket-engine's design; no outside source is cited for the fusion."
  credit:
    - Zihan Qiu et al. (Qwen team, gated attention)
    - project contributors (pocket-engine sessions)
  confidence: medium
  source_urls: []
---

## What it does

Qwen3.5 and Qwen3.8 full-attention layers are gated: the attention output of each head is multiplied elementwise by
sigmoid(g), where g is a 256-wide gate vector per head produced by the same q projection that produces the query.
Done naively this is a separate elementwise kernel per attention layer that reads O and the gate and writes O again.
pocket-engine instead applies the gate in whatever kernel writes O, in every attention variant it has: paged decode,
the split-KV merge, the FlashAttention-2-style prompt kernel, the Hopper wgmma kernel, the Blackwell tcgen05 kernel,
and the AMD MFMA kernels. When the o_proj GEMM runs in FP8, the same epilogue also writes the FP8 copy of the gated
output and its scales.

## How it works

**Where the gate lives.** The fused attention input projection is `[q+gate | k | v]`; for head h, the 512 values at
`qkv[t * qstride + h * 2 * HEAD_DIM ...]` are 256 query dims followed by 256 gate dims. A kernel reads the gate for
dimension d at `qkv + t * qstride + h * 2 * HEAD_DIM + HEAD_DIM + d`. No separate gate buffer exists.

**Rounding matches the reference.** The reference computes attention in bf16, then multiplies by the sigmoid; the
kernel reproduces `out = bf16(bf16(attn) * sigmoid(gate))`:

```
o    = rbf(A / S)                 // normalized attention, rounded to bf16 precision
gate = b2f(qkv[... + HEAD_DIM + d])
y    = o / (1 + expf(-gate))      // sigmoid as a divide, full expf
out  = f2b(y)
```

`rbf` rounds the FP32 value to the nearest bf16 and back, so the multiply sees the same input the reference does.

**Per kernel.**

- `attn_body` (decode, one block per token and KV head): after the warp merge, each thread owns a dimension, gates
  it and writes bf16. If `fmode` is set (FP8 o_proj), the gated values are kept in the now-free shared accumulator and
  one warp per head quantizes the 256 values into E4M3 plus scale (`quant8`).
- Split decode: `attn_body` with `part` writes unnormalized partials (max, sum, accumulator) and does not gate.
  `attn_merge` combines the ranges in range order (one 256-thread block per token and query head, one thread per
  dim), normalizes, gates, writes bf16 and then the FP8 copy.
- Prompt kernels (flash, wgmma, tcgen05): gate in the epilogue after the final 1/l scaling (qwen35.cu ~:1580, ~:2225).
- AMD `attn_mfma`: the epilogue reads 4 gate values per lane as a `uint2` from the qkv row and computes
  `rbf(o * inv) / (1 + expf(-gate))` for the 4 dims the lane holds.

The loader checks `attn_output_gate` (src/model.rs:381, `unwrap_or(true)`), so a config that sets it to false fails
at load instead of running the gate on query values; a config that omits the key is assumed gated.

## Why it fits the hardware and the model

The gate is cheap arithmetic (one exp and one divide per output element) but a separate pass costs a launch and a full
read and write of O plus a read of the gate. At decode the attention output for a token is only Hq x 256 values, so
the launch dominates; folding the gate into the kernel that already holds O in registers removes it entirely. The
gate values are in the qkv buffer that the attention kernel already reads for Q, so their cache lines are often warm.

It would not pay to fuse when the attention kernel is a library call (FA3, FlashInfer) that cannot take an epilogue;
then the gate must run as its own kernel or be fused into the o_proj GEMM's prologue instead.

## Results

Not measured in isolation. pocket-engine's design document lists it among the small steps around attention that are
"fused away": one kernel normalizes queries and keys, applies RoPE and writes the cache, and the output gate is
applied as attention writes its result.

## Tradeoffs and pitfalls

- Split-KV decode must not gate the partials: the gate is applied once, after the merge normalizes. Gating partials
  would be wrong because sigmoid(g) * (sum of weighted partials) is only correct after normalization and the bf16
  round.
- Match the reference's rounding point: round the normalized output to bf16 before the multiply, as the reference
  does, or outputs stop being comparable element for element with Transformers (see [match-reference-rounding-points](<../numerics/match-reference-rounding-points.md>)).
- The FP8 copy for o_proj must be taken from the gated value, not from O.
- The gate offset assumes the interleaved per-head [q | gate] layout of the fused projection; a checkpoint that
  stores q and gate as separate blocks needs a load-time reorder.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate)](<../launch-fusion/fused-gated-attention-call.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)](<../methodology/gdn-output-gate-type-from-checkpoint.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<./amd-mfma-attention-transposed-scores.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)

<!-- END GENERATED REFERENCES -->
