---
id: gdn-causal-conv1d-silu-fused
name: Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN
category: linear-attention-ssm
secondary_categories:
  - launch-fusion
  - prefill-batching
summary: Run Gated DeltaNet's kernel-4 causal depthwise convolution and SiLU (and, in q4x, the
  per-head q/k L2 normalization) in one kernel that is parallel over token chunks, reading the three
  inputs before each chunk from the prompt rows or the stored conv state, with wide vectorized
  channel loads and batched token loads so the kernel is no longer one dependent load per token.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
hardware_features:
  - 16-byte vector loads
  - ILP via batched independent loads
  - warp-shuffle reductions
model_features:
  - GDN short causal conv1d (kernel 4, history 3) on the q/k/v channels
  - per-head q/k L2 norm with q scaled by 1/sqrt(128)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - gdn-gated-rmsnorm-half-warp
  - gdn-in-kernel-prefix-snapshot
  - gdn-chunked-wy-tensor-core-prefill
  - snapshot-recurrent-state-rollback
  - ple-gate-and-dilated-conv-on-gpu
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: RTX 5090 27B under load 21 -> 15 us avg (batched loads); 9B 64k prompt TTFT 7.9 -> 7.6 s
      (chunk split); 9B 64k prompt gdn_conv 39.6 -> 37.5 ms (8 channels/thread)
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B: serial 2,048-token prefill conv 49 ms -> under 1.5 ms"
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: "first version: one kernel walks each sequence's tokens per channel; moved into
      pocket-engine and rewritten there"
lineage:
  origin: Original to the project's engines. The operation itself is the standard causal_conv1d of
    Mamba/GDN layers (Dao-AILab causal-conv1d, vLLM's Triton causal_conv1d), but none of our commits
    or transcripts cite a source for the chunk-parallel layout.
  credit:
    - project contributors (switchyard, pocket-engine sessions)
    - the project team + q4x agents
    - Dao-AILab causal-conv1d (reference implementation of the op)
  confidence: medium
  source_urls:
    - https://github.com/CentML/vllm/pull/86
    - https://github.com/Dao-AILab/causal-conv1d
    - https://github.com/ROCm/aiter/pull/5606
---

## What it does

Every Gated DeltaNet layer runs a depthwise causal convolution of width 4 over the concatenated q, k and v
channels (8,192 channels on Qwen4-35B-A3B, 10,240 on Qwen3.8-27B/Flash-Next at TP=1), then SiLU. q and k are then
L2-normalized per 128-dim head, and q is scaled by 1/sqrt(128). The state carried between steps is the last three
raw (pre-conv) inputs per channel.

The naive kernel gives each thread one channel and walks the tokens in order, each step waiting on one dependent
global load. That is fine for decode, but on a prompt it is pure latency: 128 load latencies for a 128-token prompt,
and only `C` threads for a 4,096-token step (8,192 threads on Qwen3.5-9B). The fix makes the kernel parallel over
token chunks and wide over channels, and (in q4x) fuses the L2 norm so q and k never round-trip through memory
between conv and the recurrence.

## How it works

The key observation: output `y[t]` needs only `x[t-3..t]`. A chunk of tokens starting at `ta` can read its three
predecessors directly from the prompt rows (`ta-3..ta-1`), or from the conv state when `ta` is the sequence's first
token. Chunks are independent, so they run in parallel.

**pocket-engine `gdn_conv`** (three commits on 2026-10-13/14):

1. `eb9aa0f`: issue the loads for several tokens before computing any of their outputs. Bit-identical results;
   the current code batches 4 tokens per load group (the commit used 8).
2. `6533a3a`: `blockIdx.z` splits each sequence into token chunks (64, later 32 = `CONV_CHUNK`). Each thread
   reads the three inputs before its chunk from the rows, or from the state at the start. Only the first chunk
   (`blockIdx.z == 0`) reads the state, so only it writes the state back: it writes the sequence's last three
   rows (or its own window for a short sequence). No other chunk touches the state, so there is no read/write race.
3. `[revision omitted]`: each thread takes 8 adjacent channels with 16-byte (`uint4`, 8 x bf16) loads and stores, and the
   3-entry window is shifted with fixed-index moves. Indexing the window dynamically had put it in local memory.

The same kernel writes prefix-cache snapshot windows (see [gdn-in-kernel-prefix-snapshot](<./gdn-in-kernel-prefix-snapshot.md>)) and, for speculative
rows, a window per verified token into rollback slots. The L2 norm is not fused here; pocket-engine folds q/k norms
into `gdn_prep` and `gdn_decode`.

**q4x** keeps two kernels:

- Decode/verify: `gdn_conv1d_silu_l2norm` fuses conv, SiLU and the per-head L2 norm (with the q scale), and also
  reduces the split-K partials of the `in_proj_a`/`in_proj_b` GEMV in place.
- Prefill (`[revision omitted]`): `gdn_conv1d_silu_l2norm_prefill` with grid `(ceil(T/8), 64 heads)` and 128 threads, one per
  channel of a head. Each block handles 8 tokens: it reads its three predecessors (from `qkv_in`, or from the
  read-only `conv_hist` for negative indices), computes conv + SiLU per token, and for q/k heads reduces sum of
  squares with `warp_sum` plus a 4-entry shared array. The shared array is double-buffered by token parity
  (`sh[t & 1]`) so each token needs one `__syncthreads`, not two. A separate `gdn_conv_hist_update` kernel writes
  the last three inputs into `conv_hist` afterwards, because every block reads the old history.

q38x (`gdn_q38_conv1d_silu_l2norm_prefill`) and qfnx (`gdn_conv1d_silu_l2norm_prefill`) carry the q4x design over to
the 48-value-head geometry.

## Why it fits the hardware and the model

The conv is a tiny amount of math (4 FMAs per channel per token) on a lot of bytes, so it lives or dies on memory
parallelism. Splitting over tokens multiplies the thread count by `T / chunk`; 16-byte loads cut instruction count
8x; batching loads turns a chain of dependent latencies into one latency per batch. Kernel 4 is what makes the
chunk split cheap: each chunk re-reads only 3 extra rows. On decode (one token) none of this matters; the win is in
prompt and verify steps.

## Results

| Project | Change | Before -> after | Conditions |
|---|---|---|---|
| pocket-engine | batched token loads (`eb9aa0f`) | 21 -> 15 us average per call | Qwen3.8-27B under steady load, RTX 5090 |
| pocket-engine | 64-token chunk split (`6533a3a`) | 64k-prompt first token 7.9 -> 7.6 s | Qwen3.5-9B, RTX 5090 |
| pocket-engine | 8 channels/thread, 32-token chunks (`[revision omitted]`) | 39.6 -> 37.5 ms in gdn_conv for a 64k prompt | Qwen3.5-9B, RTX 5090; the commit says the change matters more on B200, where the kernel was latency-bound |
| q4x | token-parallel prefill conv (`[revision omitted]`) | 49 ms -> under 1.5 ms per 2,048-token chunk | Qwen4-35B-A3B, 2x RTX 3090 |
| switchyard | first per-sequence token walk (`[revision omitted]`) | unmeasured | H100 / RTX 5090, Qwen3.5 0.8B-4B |

Negative result (pocket-engine AMD fork session): an MI325X variant that issued loads unconditionally regressed the
conv from 5.5 to 6.0-6.2 us and was dropped. A second MI325X attempt fused the decode-step conv into the recurrence
kernel, one block per (sequence, key head) covering all its value heads so shared q/k channels are written once.
Greedy output stayed identical, but it ran 2-3% slower end to end: at batch 1 only 16 blocks worked instead of 48,
and saving 48 launches per token did not make up for it (reverted, `POCKET_NO_FUSED_CONV` was the A/B switch).

Roofline check (2026-10-14 Blackwell research pass, 9B 64k prompt on B200, 8,192 conv channels, bf16, 8 TB/s): the
conv moves about 2.1 GB per layer, about 0.27 ms ideal, against 1.9 ms measured, roughly 7x off, the same as the
gated norm (about 0.2 ms ideal vs 1.17 ms) and prep (0.25 vs 2.0 ms), which pointed at layout and coalescing rather
than compute. The norm widening that followed cut gdn_norm 28 -> 15 ms at 64k on B200, while gdn_conv stayed at
46-47 ms. Fusing the whole chain is published elsewhere: AMD aiter PR [#5606](<https://github.com/ROCm/aiter/pull/5606>) fuses conv, gating, the chunked scan,
gated RMSNorm and FP8 quantization into one kernel (2.1-3.1x over the four-kernel chain on MI355X), and CentML's
vLLM fork PR [#86](<https://github.com/CentML/vllm/pull/86>) fuses conv1d, SiLU, l2norm and gating for prefill.

## Tradeoffs and pitfalls

- Dynamic indexing of a small per-thread array (`x[i]` with a runtime `i`) spills it to local memory. pocket-engine
  re-reads the snapshot window from global memory rather than indexing `x`.
- With token-parallel chunks, the conv state must be written only after everything that reads it has read it:
  pocket-engine lets the single reader (chunk 0) write it, and q4x uses a separate history-update kernel.
- The kernel also has to write per-token windows for speculative rollback and snapshot windows for the prefix cache;
  forgetting either breaks rollback or cache hits only on multi-token steps.
- Which channels are q, k and v, and how value heads map to key heads, depends on the checkpoint layout (HF grouped
  `hv / v_per_k` vs GGUF tiled `hv % n_k`); see undo-gguf-gdn-conventions-at-load.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Kernel\]\[GDN\] CUDA fused conv1d + SiLU + l2norm + gating kernel for GDN prefill](<https://github.com/CentML/vllm/pull/86>)
- [Dao-AILab/causal-conv1d](<https://github.com/Dao-AILab/causal-conv1d>)
- [\[Triton/Gluon\] Add fused Qwen3-Next GDN prefill (gfx950 Gluon) with fp8 group-quant epilogue](<https://github.com/ROCm/aiter/pull/5606>)

## Related techniques

- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<./gdn-in-kernel-prefix-snapshot.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<../model-specific/ple-gate-and-dilated-conv-on-gpu.md>)

<!-- END GENERATED REFERENCES -->
