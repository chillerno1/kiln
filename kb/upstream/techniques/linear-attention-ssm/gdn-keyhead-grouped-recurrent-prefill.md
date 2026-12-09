---
id: gdn-keyhead-grouped-recurrent-prefill
name: Key-head grouped token-serial GDN prefill
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
  - low-level-gpu
summary: For the token-serial GDN recurrence over a prompt, let one CTA process every value head
  that shares a key head (2 on Qwen4-35B-A3B), so each q/k load feeds several state slices, and
  stage blocks of 8 tokens' inputs into shared memory with double-buffered 16-byte cp.async while
  the previous block computes; Strata's design, ported to q4x, later superseded by chunked WY
  prefill.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
  - NVIDIA sm_80+ (Strata)
hardware_features:
  - cp.async.ca.shared.global 16-byte copies, double-buffered
  - shared-memory reductions
  - __launch_bounds__(128, 4)
model_features:
  - "Gated DeltaNet with grouped key heads: 16 key heads, 32 value heads (2 value heads per key
    head)"
  - 128x128 FP16 state per value head
  - 30 of 40 layers are GDN
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - gdn-chunked-wy-tensor-core-prefill
  - gdn-token-walk-recurrent-prefill
  - gdn-decode-decay-hoist-barrier-cut
  - gdn-decode-register-resident-state
  - gdn-state-half-precision-storage-fp32-math
  - undo-gguf-gdn-conventions-at-load
projects:
  - project: q4x
    status: superseded
    date: 2026-12-04
    result: "2x RTX 3090, 4K prefill: GDN recurrence 349.2 -> 112.5 ms; then superseded by chunk-32 WY
      prefill at ~42 ms"
lineage:
  origin: Strata's gdn_keyhead (Niko1221/Strata engine/src/prefill/kernels.cu:828, SM80+,
    STRATA_GDN_KEYHEAD=0 falls back to gdn_rec_cols_pipe_kernel); Strata reports 1.41x from the
    key-head grouping alone
  credit:
    - Niko1221 / @coldniko and Strata contributors
    - the project team + q4x agents (port)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Before chunked prefill, q4x ran prompts through the same token-serial recurrence as decode, one value head per CTA.
Two value heads share each key head on Qwen4-35B-A3B, so q and k for a token were loaded twice, and every token
paid full global-load latency and several block barriers. On a 4K prompt the GDN recurrence took 349.2 ms. Strata's
`gdn_keyhead` kernel groups the value heads of one key head in a CTA and pipelines token loads; q4x ported it.

## How it works

`gdn_keyhead_f16` in q4x (`[revision omitted]`), grid 128 = 16 key heads x 8 value-column blocks, block 128 threads,
`__launch_bounds__(128, 4)`, about 20.2 KB shared memory, 0 bytes local memory:

- **Grouping.** CTA `(kh, col_blk)` handles value heads `hv0 = 2 kh` and `hv1 = 2 kh + 1` and value columns
  `16 col_blk .. +15` of both. q and k for key head kh are loaded once per token and used for both state slices.
- **State in registers.** Thread `tid` = (k-part `tid / 16`, column `tid % 16`) holds 16 rows of one column for
  both value heads: `s0[16]`, `s1[16]`, 32 floats, loaded once from the FP16 state and stored once at the end.
- **Token blocks.** `GDN_TB = 8` tokens are staged per stage, two stages: q and k rows (8 x 128 floats each, 2
  cp.async of 16 bytes per thread each), the two heads' 16-column v slices (threads 0-63), and the decay and beta for
  8 tokens x 2 heads computed by threads 64-79 during the prefetch (FP64 decay math at that commit). While stage s
  computes, stage s^1 is in flight; `cp.async.commit_group` / wait separates them.
- **Reductions.** `k^T S` and `q^T S` per column: each thread's 16-row partial, a `xor 16` shuffle to combine the two
  k-parts in a warp, then a 4-warp combine through shared buffers (`red_k0/1`, `red_o0/1`, double-buffered by token).
  FMA chains are split 4 ways to hide FMA latency. Two `__syncthreads` per token.
- **Scope.** Used for prompt chunks of 16 or more tokens with no speculative snapshots; decode and verify kept
  `gdn_recurrent_f16`.

Strata's original groups value heads by `head % HK` (its GGUF tiled order), runs on SM80+ only (it needs its 64
blocks resident at once, checked by `gdn_keyhead_ok`), and falls back to a column-pipelined kernel otherwise.
Strata also cut barriers from 5 to 2 per token with split reduction buffers.

## Why it fits the hardware and the model

The token-serial recurrence is latency-bound, not bandwidth-bound: per token it needs q, k, v for the head, two
reductions, and a rank-1 update of a 16x128 slice per thread group. Sharing q/k across the value heads of a key head
halves that traffic on a 2:1 model (and would cut it to a third on the 48-value-head Qwen3.8 models). Prefetching 8
tokens ahead hides global latency, and keeping the state in registers across the whole prompt chunk means the state
is read and written once per chunk. The ceiling is the serial chain itself: 128 CTAs on 82 SMs, each walking every
token.

## Results

| Measurement | Before | After |
|---|---|---|
| q4x GDN recurrence on a 4K prompt, 2x RTX 3090 (nsys) | 349.2 ms (`gdn_recurrent_f16`) | 112.5 ms (`gdn_keyhead_f16`) |
| Strata, key-head grouping alone (Strata's measurement) | | 1.41x |

The same q4x commit raised prompt chunks from 256 to 2,048 tokens with aliased attention/MoE scratch, so the state
was reloaded far fewer times; the 349 -> 113 ms figure is the kernel comparison from the 4K nsys run. One day later
q4x replaced this kernel with chunk-32 split-FP16 WY prefill, which took the same 4K recurrence to about 42 ms
([gdn-chunked-wy-tensor-core-prefill](<./gdn-chunked-wy-tensor-core-prefill.md>)).

## Tradeoffs and pitfalls

- **Superseded on q4x's hardware.** Strata had found its 64-token FlashQLA-style chunked kernel 4-6x slower than
  its tuned recurrent kernel (4.57 vs 1.04 ms per layer at T=1024, measured on a V100-SXM2 against the
  column-pipelined recurrence, not against `gdn_keyhead`; about 84 KB of tile staging starved occupancy), which is
  why the q4x agent, reading that as an NVIDIA-wide result, first ported the recurrent kernel; a smaller 32-token chunk with split-FP16 MMAs then won. The best prefill algorithm depends on
  chunk size and shared-memory footprint, not on "chunked vs recurrent".
- The grouping assumes a fixed value-to-key-head mapping: `hv / 2` in q4x's HF order, `head % HK` in Strata's GGUF
  order. Using the wrong one silently pairs value heads with the wrong keys; see [undo-gguf-gdn-conventions-at-load](<../model-specific/undo-gguf-gdn-conventions-at-load.md>).
- The kernel did not write per-token snapshots, so it could not serve verify steps or in-prompt prefix snapshots.
- FP64 decay math was still used here; on sm_86 that is slow even when spread over 16 threads per block (see
  avoid-slow-libm-and-fp64-in-hot-kernels).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Token-walk recurrent GDN prefill kernels (non-chunked)](<./gdn-token-walk-recurrent-prefill.md>)
- [Hoist FP64 decay math to one thread and cut barriers in GDN decode](<./gdn-decode-decay-hoist-barrier-cut.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)

<!-- END GENERATED REFERENCES -->
