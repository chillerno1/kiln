---
id: gdn-state-half-precision-storage-fp32-math
name: Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math
category: linear-attention-ssm
secondary_categories:
  - numerics
  - kv-cache
  - offload-memory
summary: Store the per-sequence Gated DeltaNet recurrent state in FP16 or BF16 between steps, load
  it into FP32 registers, do the delta-rule update in FP32 and round once on store; this halves
  state memory and traffic, so concurrency stops being bounded by the state.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
hardware_features:
  - memory bandwidth (state is read and written every decode step)
  - half2 / bf16x2 vector loads and stores
  - FP32 register accumulation
model_features:
  - Gated DeltaNet linear attention with a fixed 128x128 state per value head
  - hybrid layer mix (48 of 64 layers GDN on Qwen3.8-27B, 30 of 40 on Qwen4-35B-A3B, 36 on
    Qwen3.8-Flash-Next)
  - HF config mamba_ssm_dtype float32
models:
  - Qwen3.8-27B (W4A16 AutoRound and Twin-Turbo AWQ)
  - Qwen3.5 0.8B-9B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - gdn-decode-register-resident-state
  - gdn-decode-transposed-zero-barrier
  - replay-ssm-verify-rollback
  - snapshot-recurrent-state-rollback
  - hybrid-prefix-cache-periodic-state-anchors
  - gdn-in-kernel-prefix-snapshot
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-08-17
    result: "RTX 3090 250 W, 64 concurrent, 128 in / 512 out: resident requests 37 -> 64, e2e 516 -> 707
      tok/s, steady decode ~585 -> ~830 tok/s; PPL unchanged to three decimals"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "RTX 5090: 9B fits 101 requests instead of 54, 1,516 -> 1,687 tok/s at 64 in flight; 27B
      Q4_K_M fits 33 instead of 17, 241 -> 318 tok/s; agreement with Transformers unchanged"
  - project: q4x
    status: default
    date: 2026-12-03
    result: 16/16 golden parity within KL gates; state 1 MB per layer instead of 2 MB, snapshots halved;
      speed delta not measured in isolation
  - project: qfnx
    status: opt-in
    date: 2026-12-08
    result: kernel error <= 1.1e-3 with F16 state vs <= 2.5e-6 with F32; 1.5 MiB vs 3 MiB per layer,
      61.0 MB (F16) vs 117.7 MB (F32) per sequence over 36 layers
  - project: other:strata
    status: rejected
    date: unknown
    result: PPL 8.552 (FP32 state) -> 8.710 (FP16) / 8.797 (BF16) on Qwen4-35B-A3B, as quoted by the q4x
      agent
lineage:
  origin: HyperQwen (syv-ai, maintainer mhenrichsen) turned on vLLM's existing --mamba-ssm-cache-dtype
    float16 for Qwen3.8-27B and documented that the state bounds concurrency; pocket-engine
    independently chose BF16 storage with FP32 math; q4x copied HyperQwen's FP16 choice, and
    q38x/qfnx copied q4x
  credit:
    - mhenrichsen / syv-ai (HyperQwen)
    - vLLM (mamba_ssm_cache_dtype option)
    - project contributors (pocket-engine)
    - "@superalesha / alesha-pro (Strata counter-measurement)"
  confidence: high
  source_urls:
    - https://github.com/alesha-pro/Strata
    - https://github.com/sgl-project/sglang/issues/38975
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

A Gated DeltaNet (GDN) layer keeps one 128x128 state matrix per value head per sequence instead of a growing KV
cache. The state never shrinks with context, but it is large and it is touched in full on every decode step: the
kernel reads all of it and writes all of it back. Qwen's checkpoints ask for it in FP32 (`mamba_ssm_dtype:
float32` in the HF config). At FP32 that is about 150 MB per request on Qwen3.8-27B (48 GDN layers x 48 heads x
128 x 128 x 4 B), 49 MB on Qwen3.5-9B, and 117.7 MB on Qwen3.8-Flash-Next.

The technique stores the state in a 16-bit type between steps and keeps all the arithmetic in FP32. The kernel
loads the 16-bit state, upcasts it into FP32 registers, applies the decay and the rank-1 delta update, computes the
output, and rounds once when it writes the state back. Memory per request halves, the per-step state traffic
halves, and every snapshot or prefix-cache copy of the state halves too.

On hybrid models the state, not the KV cache, is often what limits how many requests can be resident. HyperQwen
found this from a vLLM log line: with `--max-num-seqs 64` only 37 requests were ever running (`Running: 37 reqs,
Waiting: 27`) on one RTX 3090, because each request's state was allocated up front.

## How it works

Per token and per value head the update is (FP32 throughout):

```
S   = g * S                       # g = exp(-exp(A_log) * softplus(a + dt_bias))
d   = beta * (v - S^T k)          # beta = sigmoid(b)
S  += k d^T
o   = S^T q
```

Only the load of `S` at the start and the store at the end change type. The variants differ in which 16-bit type
they use and where they round:

- **HyperQwen (vLLM).** No new kernel: vLLM already accepts `--mamba-ssm-cache-dtype float16`, and its GDN kernels
  convert on load and store. HyperQwen chose FP16 on purpose: "fp16 keeps 10 mantissa bits; we did not use bf16's
  7". The state values of a normalized delta rule stay well inside FP16's range, so FP16's extra mantissa bits are
  the better trade.
- **pocket-engine.** State is `[slot][Hv][128][128]` in BF16 by default; `--state-f32` keeps FP32. The decode
  kernel holds a head's state in registers (threads 2j and 2j+1 own rows 0..63 and 64..127 of column j), so the
  conversion is a register-level unpack on load and a single `__floats2bfloat162_rn` round on store. Speculative
  spare slots and prefix-cache snapshots are BF16 as well. Per request: 25 MB on 9B, 75 MB on 27B.
- **q4x.** `gdn_recurrent_f16` reads `S` as `half2` / `uint2`, upcasts, runs the update in FP32 and writes FP16.
  The state is stored transposed, `S[hv][dv][dk]`, and laid out so consecutive lanes read consecutive elements
  (each warp reads 64 contiguous bytes). An earlier strided index wasted three quarters of each transaction; the
  layout fix and the FP16 type landed together. Qwen4-35B-A3B has 30 GDN layers x 32 heads, so the state is 1 MB
  per layer (32.9 MB per sequence including the FP16 conv state, 8192 x 3 x 2 B per layer).
- **q38x and qfnx.** Ported from q4x. qfnx templates every GDN kernel on the storage type `ST` (`__half` for the
  `_f16` kernels, `float` for `_f32`), always accumulates in FP32, and exposes the choice as `gdn_state:
  StateDtype` in the engine config, defaulting to F32.

## Why it fits the hardware and the model

The state update is a bandwidth problem. On a 3090 at batch 64 the GDN decode kernel streams every resident state
in and out each step, so the bytes moved scale directly with the storage type. Halving them helps twice: the
kernel finishes sooner, and the freed memory admits more concurrent requests, which is where HyperQwen's 516 -> 707
tok/s came from (37 -> 64 resident). Single-stream decode gains little, because at batch 1 the weights dominate
traffic; the payoff is at serving concurrency and in features that copy the state (speculative snapshots, prefix
caching, session parking).

The math must stay in FP32. The delta rule subtracts `S^T k` from `v` and accumulates over thousands of tokens; doing
that subtraction in 16 bits would compound errors at every step. Rounding only on store means each token adds at
most one rounding of the state, which is the same order as the BF16 or FP16 rounding of activations elsewhere.

## Results

| Project | Hardware | Type | Measured |
|---|---|---|---|
| HyperQwen | RTX 3090 at 250 W, Qwen3.8-27B W4A16, `vllm bench serve` random, 64 concurrent, 128 in / 512 out | FP16 | resident 37 -> 64; e2e 516 -> 707 tok/s; steady decode ~585 -> ~830 tok/s; PPL unchanged to 3 decimals |
| pocket-engine | RTX 5090, Qwen3.5-9B | BF16 | capacity 54 -> 101 requests; 1,516 -> 1,687 tok/s at 64 in flight |
| pocket-engine | RTX 5090, Qwen3.8-27B Q4_K_M | BF16 | capacity 17 -> 33 requests; 241 -> 318 tok/s |
| pocket-engine | accuracy vs Transformers | BF16 | 2B: 944 vs 943 (FP32) of 949 picks agree; 9B: 1,291 of 1,293 either way; 9B 3,300-token prompts in 64-token chunks: 286 vs 284 of 288 |
| q4x | 2x RTX 3090, Qwen4-35B-A3B | FP16 | 16/16 golden parity; part of the fixes that took prefill-512 from 510.8 to 628.1 tok/s (with HC and MoE fixes); GDN 2.56 ms per token at M=1 after the layout fix |
| qfnx | RTX 3090, Qwen3.8-Flash-Next | FP16 (opt-in) | kernel error <= 1.1e-3 vs <= 2.5e-6 for F32; 1.5 vs 3 MiB per layer, 61.0 vs 117.7 MB per sequence |
| Strata (reported) | Qwen4-35B-A3B | FP16 / BF16 | PPL 8.552 -> 8.710 (FP16) and 8.797 (BF16) |

The BF16 results in pocket-engine are on Qwen3.5 at generations up to 512 tokens; in two of the three checks BF16
agreed with Transformers slightly more often than FP32, which says the difference is in the noise there.

## Tradeoffs and pitfalls

- **The evidence conflicts across models.** HyperQwen (Qwen3.8-27B) and pocket-engine (Qwen3.5) saw no quality
  change; Strata reported a PPL rise on Qwen4-35B-A3B of 8.552 -> 8.710 with FP16 and 8.797 with BF16. The q4x
  agent's Strata analysis recommended "keep GDN recurrent state strictly FP32", yet q4x kept FP16 storage because
  it passed its own KL gates. qfnx, the most recent port, defaults to F32 and keeps F16 as an option. Re-measure per
  model with a teacher-logit KL or PPL gate before making 16-bit state the default.
- **FP16 vs BF16.** HyperQwen and q4x chose FP16 for its 10 mantissa bits; pocket-engine chose BF16 (its commit
  gives no reason for the type) and measured no loss against Transformers.
  Strata's numbers have BF16 worse than FP16. If the state magnitudes fit FP16 (they do for the normalized delta
  rule on these models), FP16 is the safer 16-bit type.
- **Long generations are not verified.** pocket-engine checked generations up to 512 tokens and 3,300-token
  prompts; 64-token chunked prefill rounds the state about 50 times on such a prompt and that was harmless. Nobody
  measured tens of thousands of generated tokens. (The session's own check reported "949-token decodes on 2B and
  1,293 on 9B" within noise of the FP32 state.) The 2026-10-14 Blackwell research pass found that SGLang issue
  [#38975](https://github.com/sgl-project/sglang/issues/38975) documents drift from BF16 rounding in this decode
  path, and recommended validating drift over long generations before relying on BF16 state.
- **Rounding count depends on chunking.** Chunked prefill rounds once per chunk, decode once per token. Different
  chunkings of the same prompt give slightly different states; tests that compare two chunkings of the same engine
  need a tolerance, while tests against an FP32 reference are the real gate.
- **Copies follow the type.** Spare slots, ReplaySSM, snapshots and prefix-cache entries all inherit the 16-bit
  type; mixing FP32 snapshots with a 16-bit live state silently doubles snapshot memory.
- **The HF reference is FP32.** Parity tests against Transformers compare against FP32 state, so 16-bit runs need a
  looser bar than F32 runs (qfnx: 1.1e-3 vs 2.5e-6).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [\[Bug\] GDN packed decode and KDA replay decode round sigmoid(beta) through bf16; recurrent-state drift accumulates with context length](<https://github.com/sgl-project/sglang/issues/38975>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](<https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Zero-smem, zero-barrier GDN decode with transposed state and streaming stores](<./gdn-decode-transposed-zero-barrier.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<./gdn-in-kernel-prefix-snapshot.md>)

<!-- END GENERATED REFERENCES -->
