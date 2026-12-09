---
id: gdn-scan-input-prefetch-smem-cut
name: GDN scan cp.async chunk prefetch and shared-memory cut
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
summary: Double-buffer the next chunk's inputs with cp.async while the current chunk computes, size
  shared memory to the block's value-column share, and read q/k straight from the conv output scaled
  by inverse norms; deeper buffering and split accumulators gave no further gain.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - cp.async double buffering
  - shared memory sizing for occupancy (99 KB per block on RTX 5090)
  - 16-byte vector loads
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - 16 key heads shared by 32 (9B) or 48 (27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gdn-two-pass-prep-scan-prefill
  - gdn-chunked-wy-tensor-core-prefill
  - launch-bounds-register-cap-occupancy
  - gdn-gated-rmsnorm-half-warp
  - gdn-tcgen05-tmem-scan-roadmap
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "4,096 tokens: H100 32 heads 675 -> 433 us, 48 heads 830 -> 590 us; RTX 5090 672 -> 302 us
      and ~950 -> 516 us (FlashInfer 0.41 / 0.60 ms there); teacher-forced median gap vs
      Transformers 0.00031 -> 0.00024"
  - project: pocket-engine
    status: rejected
    date: 2026-10-15
    result: no gain once occupancy was fixed (two blocks per SM at a 128-register cap)
lineage:
  origin: Prefetching the next chunk and sizing smem by the column split were 'slam dunks' 1-2 from a
    literature-advisor sub-agent in the pocket-engine session; folding the inverse norms into row
    scales follows how FLA scales v_new's rows before the state update
  credit:
    - project contributors (pocket-engine)
    - fla-org / FLA (v_new row scaling)
  confidence: high
  source_urls:
    - https://github.com/fla-org/flash-linear-attention
---

## What it does

In the two-pass GDN prefill, `gdn_scan` walks chunks sequentially, and each chunk starts by loading that chunk's
precomputed U, W, P and q/k rows from scratch. Those loads sat on the serial path: an ncu profile on the 5090 put
them at 358-877 clocks of latency, paid 128 times for a 4,096-token prompt (32-token chunks). And the scan's shared
memory was sized for a full 128-column head even when a block owned only 32 or 64 columns, which limited it to one
block per SM.

This change does four things in one commit:

1. `gdn_scan` loads chunk i+1's inputs with `cp.async` into a second buffer while chunk i computes.
2. Its shared memory is sized to the block's own value columns (`GDN_VS(NS) = 128 / NS + 8`).
3. `gdn_prep` stops writing normalized q and `Kw` rows; it writes q's and k's inverse norms, and the scan reads q
   and k straight from the conv output (one key head is shared by 2-3 value heads, so it is read once, not per
   value head) and folds the norms into the row scales of `Q S0` and `D`.
4. `gdn_prep` reads v and k as BF16 for its forward substitution instead of an FP32 copy, and `gdn_norm` was
   restructured.

## How it works

**Double buffer.** `GDN_NB(NS) = 2` when NS > 1, else 1. Shared memory is
`GDN_NB * GDN_BUF(NS) + 2 * GC * GDN_VS(NS) * 2 + 128 * GDN_VS(NS) * 2` bytes, where `GDN_BUF` holds one chunk's
inputs (three GC x GSTR BF16 tiles, the block's V columns, P, and three per-token float vectors). At the top of
chunk i the block issues `cp.async` for chunk i+1 into the idle buffer, computes chunk i from the current one, and
waits on the group before swapping. Split 1 (all 128 columns) would not fit the 5090's 99 KB per block with two
buffers, so it stays single-buffered; on gfx942 (64 KB LDS) `GDN_NB` is always 1.

**Inverse norms.** Normalizing q and k is `x / sqrt(sum x^2 + eps)`. Rather than store normalized rows per value
head, prep stores one float per (token, head): `1 / ||q||` and `1 / ||k||`. The scan multiplies rows of `Q S0` and
of `D` by these scales, which is the same thing FLA does when it scales `v_new`'s rows before the state update.
This removes the Q and Kw scratch writes and reads entirely.

**Prep smem cut.** Reading v and k as BF16 for the forward substitution dropped `gdn_prep` from 55 KB to 31 KB of
shared memory, three blocks per SM on a 5090. Prep also issues all input loads before its reductions.

**gdn_norm.** One block per token, one warp per head (warp w takes heads w, w+8, ...), 16-byte loads. The token's
sequence lookup happens once per block, and several heads' loads are in flight at once.

## Why it fits the hardware and the model

The scan is latency-bound: a handful of blocks each walk 128+ chunks in order, so any load that is not overlapped
adds directly to wall time. cp.async lets the copy for the next chunk run on the memory system while the tensor
cores work on the current one. Sizing shared memory to the column share matters because the split blocks (scan2,
scan4) only touch 64 or 32 columns; full-width allocation was wasting the space that allows a second resident
block. The q/k change exploits GQA-like sharing in Qwen3.5/3.8's GDN: 16 key heads serve 32 or 48 value heads, so
per-value-head normalized copies were 2-3x redundant traffic.

## Results

| Conditions (4,096 tokens, one layer) | Before | After |
|---|---:|---:|
| H100, 32 heads | 675 us | 433 us |
| H100, 48 heads | 830 us | 590 us |
| RTX 5090, 32 heads | 672 us | 302 us |
| RTX 5090, 48 heads | ~950 us | 516 us |

On the 5090 these beat FlashInfer's 0.41 ms (32 heads) and 0.60 ms (48 heads). ncu on the 5090 showed load stalls
falling from 9.7 to 0.65 cycles. Teacher-forced log-probabilities moved closer to Transformers (median gap 0.00031
-> 0.00024).

**Rejected on 2026-10-15 (H100 and B200 pods):**

- **Triple buffering** (a third cp.async stage of chunk inputs). On H100 the 3-chunk pipeline first looked like a
  27B win, but the speedup came from register usage: the variant happened to fit 128 registers, which allows two
  blocks per SM. Once the baseline also got the 128-register cap and one barrier per chunk (1389bf2), triple
  buffering gave nothing ("lbnb2 vs lb") and was dropped.
- **Split accumulators** in the `D = U - W S0` / `Q S0` loop, to break dependent mma chains into independent
  accumulators: no gain, dropped.

## Tradeoffs and pitfalls

- **A self-consistency test can flag ulp noise as a regression.** After the change, the prefix-cache test (which
  compares two different chunkings of the same prompt in the same engine) moved from a median |dlogprob| of 0.0054
  to 0.011, over its 0.01 bar. The agent traced it to ulp-level differences: multiplying by a reciprocal sqrt
  instead of dividing changes the rounding of normalized q/k, which feeds `K K^T` and `W`. Restoring BF16
  normalization in shared memory brought it to 0.0088 but slowed the scan from 167 to 214 us. Measured against
  Transformers in the teacher-forced test, both paths were equal (0.000305 vs 0.000323), so the fast raw path was
  kept and the chunking-comparison bar was loosened. Rule: judge numerics against an external FP32 reference, not
  against the same engine with a different chunking.
- **Same code, different GPUs.** Prep was slower on H100 than on the 5090, and a warp-per-(token, head) `gdn_norm`
  regressed on H100 (90-130 us for 100-150 MB, ~1.1 TB/s) because a dependent-load chain exposed L2 latency; the
  5090's 96 MB L2 had hidden it. One block per token fixed that.
- **Check where a speedup comes from.** The triple-buffering "win" was a register-allocation side effect. Compare
  against a baseline with the same occupancy before crediting a pipeline change.
- **Split 1 cannot double-buffer** on the 5090 or on AMD; single long prompts that pick split 1 do not get the
  prefetch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)

## Related techniques

- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [Planned fused tcgen05 GDN scan with state in TMEM](<./gdn-tcgen05-tmem-scan-roadmap.md>)

<!-- END GENERATED REFERENCES -->
