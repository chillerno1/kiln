---
id: ple-gate-and-dilated-conv-on-gpu
name: "PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv"
category: model-specific
secondary_categories:
  - linear-attention-ssm
  - launch-fusion
summary: "Run Qwen4's layer-1 per-layer n-gram embedding (PLE) combine on the GPU in three small
  kernels: grouped RMS norms plus a signed-sqrt sigmoid gate per hyper-connection stream, a dilated
  (k=4, d=3) depthwise causal conv with SiLU and residual add, and a history-advance kernel that can
  snapshot per-token history for speculative rollback."
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - block-wide reductions in shared memory
  - CUDA graphs
model_features:
  - per-layer n-gram embedding (PLE) at layer 1
  - 4 hyper-connection residual streams
  - signed-sqrt sigmoid gate
  - dilated depthwise causal conv1d (kernel 4, dilation = n-gram size 3)
  - (1 + w) RMSNorm weights
models:
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - ngram-embedding-table-off-gpu-async-row-gather
  - ngram-embedding-table-quantization
  - ple-conv-history-rewind-by-recompute
  - undo-gguf-gdn-conventions-at-load
  - hyper-connection-fusion
  - teacher-mass-masked-kl-buckets
  - gdn-causal-conv1d-silu-fused
  - graph-capturable-device-side-params
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: Exact model parity for the PLE path (passes q4x's parity gates against the BF16 teacher /
      CPU reference); no speed number recorded
lineage:
  origin: "The equations are Qwen4's (qwen4exp architecture). q4x's kernel header says it was verified
    against llama.cpp's qwen4exp.cpp (PR #33626) and turboderp's exllamav3 modules/ple.py; q4x's
    BLUEPRINT names Strata / Xolotl's ple.cu and native_ple_postops.cu as the verified reference
    CUDA math it studied. The fused three-kernel layout and the per-token snapshot for rollback are
    q4x's."
  credit:
    - Qwen (model design)
    - llama.cpp contributors (qwen4exp.cpp)
    - turboderp (exllamav3)
    - Niko1221 / @coldniko (Strata)
    - Indras-Mirror (Xolotl)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp/pull/33626
---

## What it does

Qwen4-35B-A3B injects a per-layer n-gram embedding (PLE) at layer 1. The host gathers one embedding row for each
token from a 20.48B-parameter table (see [ngram-embedding-table-off-gpu-async-row-gather](<./ngram-embedding-table-off-gpu-async-row-gather.md>)), and the GPU then has to combine that row with
the 4 hyper-connection (HC) residual streams that leave layer 0. The combine is a gated, convolved residual add with
several RMS norms. None of it is heavy, but it has to be exact, because the gate amplifies errors (see the results
below), and it has to fit inside CUDA graphs and speculative verify with rollback.

## How it works

Inputs per step of T tokens: `emb [T, 2048]` (gathered BF16 or Q8_0-unpacked row), `streams [T, 4, 2048]` FP32. Two
projections run as BF16 GEMV/GEMM first: `key = emb @ key_proj^T` -> `[T, 8192]` (one 2048-wide key per HC stream)
and `value = emb @ value_proj^T` -> `[T, 2048]` (shared by all streams). Then the kernels in `ple.cuh`:

**`ple_gate_and_norm`** (grid `(T, HC=4)`, 256 threads; steps 1-6):

```
k_norm = rms_norm(key[t,c]) * (1 + norm_key[c])
q_norm = rms_norm(streams[t,c]) * (1 + norm_query[c])
s      = dot(k_norm, q_norm) / sqrt(D)
gate   = sigmoid(copysign(sqrt(max(|s|, 1e-6)), s))      # signed-sqrt sigmoid, one scalar per (t, stream)
gated  = value[t] * gate
conv_in = rms_norm(gated) * (1 + norm_conv[c])
```

Pass 1 reduces the three sums of squares (key, query, value) in one loop. Pass 2 reduces the normalized dot product.
The last pass uses `mean(gated^2) = gate^2 * mean(value^2)`, so the RMS of the gated vector needs no third reduction.
It writes `gated` and `conv_in`, both `[T, HC*D]` FP32.

**`ple_dilated_conv_residual`** (one thread per `(t, channel)` over `T * HC*D`; steps 7-8): a depthwise causal conv1d
with kernel 4 and dilation 3 (the n-gram size), reading positions `t-9, t-6, t-3, t`. Negative positions read from a
per-channel history buffer of length `(4-1)*3 = 9`. Output: `streams[t,ch] += gated[t,ch] + silu(sum_k w[ch,k] * x_k)`.

**`ple_history_advance`** (one thread per channel; step 9): shifts the 9-entry history forward by T tokens. When
given a `snap` buffer it also writes the history as of every token, `[T, HCD, 9]`, so a speculative verify that
accepts only a prefix can restore the history in O(1) (snapshot rollback). A later alternative, recomputing the
history instead of snapshotting it, is [ple-conv-history-rewind-by-recompute](<../speculative/ple-conv-history-rewind-by-recompute.md>).

All norm weights are stored zero-centred and applied as `(1 + w)`, matching the checkpoint.

## Why it fits the hardware and the model

The work is tiny (a few 2048-wide vectors per token per stream), so the kernels are written for launch count and
exactness, not throughput: one block per `(token, stream)` keeps each reduction inside a block, and the conv is a
pure elementwise kernel over `T*8192` channels. The dilation equals the n-gram size, so the history is only 9 values
per channel, which is cheap to snapshot per token for verify widths up to 8-16.

The signed-sqrt in the gate is the model property that matters most for correctness. `sqrt(|s|)` has unbounded slope
near zero, so small upstream perturbations near `s = 0` are amplified. That makes this path a poor place for
approximations and explains why q4x keeps the PLE weights (`ple.{key_proj, value_proj, conv1d}`) in BF16 on GPU0.

## Results

q4x reports the PLE path as lossless against the teacher in its parity gates; no separate speed number for these
kernels was recorded. The more useful measurement is about sensitivity: while diagnosing why code and agentic
sequences showed KL 0.20-0.37 even under Q8_0, q4x's quant-lab agent found (2026-12-03) that a 1e-4 Gaussian
perturbation on layer 0's `down_proj` alone reproduces the same KL floor. Layer-by-layer tracing showed layer 1's
PLE gate amplifies it 35x (rel_l2 0.00014 -> 0.00492), reaching rel_l2 0.24 by layer 23. The other half of the
explanation was that those sequences start with Qwen4's loss-masked system/user chat-template positions, where
teacher top-256 mass drops to 0.655 (minimum 0.047). That led to the Prose+Long metric ([teacher-mass-masked-kl-buckets](<../methodology/teacher-mass-masked-kl-buckets.md>))
and to q4x's choice of lossless BF16 PLE on 128 GB hosts.

## Tradeoffs and pitfalls

- The gate amplification means quantization noise injected before layer 1 (layer 0 weights, the PLE table, the HC
  weights) shows up far downstream. Evaluate PLE-related quant choices with KL on unmasked high-mass positions, or
  the chat-template floor hides real differences.
- The kernel clamps `|s|` at 1e-6 before the sqrt, as written in its reference equations; keep the same clamp so
  results match the reference bit for bit near `s = 0`.
- The conv history is speculative state. Every verify that can reject drafts needs either per-token snapshots
  (`snap`) or a recompute path; forgetting it corrupts the next 9 tokens' PLE contribution silently.
- The norm weights are stored zero-centred and must be applied as `(1 + w)`; GGUF conversions of related Qwen
  models fold the +1 into the stored weight instead (see [undo-gguf-gdn-conventions-at-load](<./undo-gguf-gdn-conventions-at-load.md>)), so check which
  convention a given file uses.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [model: qwen4](<https://github.com/ggml-org/llama.cpp/pull/33626>)

## Related techniques

- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<./ngram-embedding-table-off-gpu-async-row-gather.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<./ngram-embedding-table-quantization.md>)
- [PLE conv history rewind by recompute for speculative rollback](<../speculative/ple-conv-history-rewind-by-recompute.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<./undo-gguf-gdn-conventions-at-load.md>)
- [Hyper-connection (HC) mix and combine fusion](<./hyper-connection-fusion.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)
- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<../linear-attention-ssm/gdn-causal-conv1d-silu-fused.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
