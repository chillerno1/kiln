---
id: gdn-decode-value-column-split
name: Value-column split of a head across blocks in GDN decode
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
summary: Split one value head's 128 state columns across VS blocks during decode so a single
  sequence fills more of the GPU, finishing the gated norm either in the last block to arrive
  (atomic ticket) or in a separate norm kernel; on MI325X it won only at one sequence and lost from
  4-16 sequences up, so it was rejected.
hardware:
  - MI325X (gfx942)
hardware_features:
  - atomic tickets (last-block-done)
  - extra kernel launch
model_features:
  - Gated DeltaNet decode, 128x128 state per value head, value columns independent given q and k
  - gated RMSNorm over the full 128-wide head output
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gdn-decode-amd-gfx942-layouts
  - gdn-decode-register-resident-state
  - gdn-two-pass-prep-scan-prefill
  - last-arriver-split-merge-ticket
  - split-kv-flash-decoding
projects:
  - project: pocket-engine
    status: rejected
    date: 2026-10-14
    result: "48 heads: ticket variant 15.0 -> 20.6-48.1 us at 1 sequence (always slower); norm-kernel
      variant 15.0 -> 8.8 us at 1 sequence (VS=8) but 117.7 -> 113.9-204.8 us at 64 and 434-451 ->
      370-819 us at 256"
lineage:
  origin: Original to pocket-engine's MI325X lab. The same split by value column is what FLA's chunked
    state pass (fwd_h, BV 32/64) and pocket-engine's own prefill scan use; applying it to decode was
    the experiment.
  credit:
    - project contributors (pocket-engine AMD sessions)
    - fla-org (value-column split in fwd_h)
  confidence: high
  source_urls:
    - https://github.com/fla-org/flash-linear-attention
---

## What it does

With one block per (sequence, value head), a single decoding sequence on Qwen3.8-27B launches 48 blocks. An MI325X
has 304 compute units, so most of the GPU idles and the step is latency-bound. The state update is separable by
value column: column j of S needs only q, k, v_j, g and beta. So a head's 128 columns can be split across VS blocks
(VS = 2, 4, 8), multiplying the block count. The catch is the gated RMSNorm after the recurrence, which needs the sum
of squares over all 128 outputs of the head.

## How it works

Two ways to finish the norm were built and swept:

- **Ticket.** Each of the VS blocks writes its partial outputs and sum of squares, then increments an atomic
  counter for the (sequence, head); the block that sees the last ticket reads all partials, normalizes, gates with
  silu(z) and writes the result.
- **Separate norm kernel.** Blocks write unnormalized outputs; the existing `gdn_norm` kernel runs afterwards.

The norm-kernel build passed its checks against the chunked kernels and `gdn_recurrent` (outputs and state
within bf16 rounding). The ticket build's checks never ran: every check launch failed (see pitfalls).

## Why it fits the hardware and the model

It only helps when there are too few (sequence, head) items to fill the GPU, that is, one or two sequences. Each
split block still loads q and k in full and repeats the scalar reductions (q.q, k.k), so total work grows with VS;
once enough sequences are in flight to fill the CUs, the split is pure overhead. The ticket version adds an atomic,
a global round trip for partials and a tail where one block works alone.

## Results

`bench-gdn` sweeps on an MI325X, 48 value heads, decode, gdn_recurrent baseline vs split variant (us):

| Sequences | Baseline | Ticket VS=1 / 2 / 4 / 8 | Norm-kernel VS=1 / 2 / 4 / 8 |
|---:|---:|---|---|
| 1 | 15.0 | 20.6 / 27.7 / 34.9 / 48.1 | 12.3 / 10.6 / 9.3 / 8.8 |
| 4 | 18.4-18.7 | 42.9 / 75.3 / 105.5 / 177.8 | 16.3 / 17.3 / 20.2 / 19.6 |
| 16 | 41.0-42.7 | 149.0 / 265.2 / 458.0 / 934.5 | 30.5 / 43.5 / 53.9 / 58.2 |
| 64 | 117.7-120.9 | 568.3 / 1,076.4 / 2,236.4 / 4,072.4 | 113.9 / 125.0 / 181.1 / 204.8 |
| 256 | 434-460 | 2,115.6 / 6,037.7 / 9,889.2 / 16,798.9 | 370.2 / 491.9 / 689.4 / 818.9 |

The ticket variant is slower everywhere, even at VS=1. The norm-kernel variant wins at one sequence and loses from
4 sequences (VS >= 4) or 16 sequences (VS >= 2) upward. Neither shipped. The layout rewrite in
[gdn-decode-amd-gfx942-layouts](<./gdn-decode-amd-gfx942-layouts.md>) reached 9.5 us at one sequence without any split and also sped up the large-batch cases
(447 -> 268 us at 256).

## Tradeoffs and pitfalls

- The sweep logs label times per variant; it is not clear from the log whether the norm-kernel variant's times
  include the separate `gdn_norm` launch. Its VS=1 row (no split at all) beating the fused baseline at every batch
  size suggests they do not, so the real win at one sequence is likely smaller than 15.0 -> 8.8 us.
- In the ticket log, all 12 correctness-check launches failed with `cuLaunchKernel invalid argument`, yet the
  timing sweep that followed in the same build printed numbers. The ticket timings therefore come from an unchecked
  kernel; they are clearly slower either way, but a sweep script should stop when its checks fail.
- If a split is ever worth it, choose VS from the sequence count at runtime (split only when `seqs * Hv` is well
  below the CU count), and fuse the norm with a ticket only if the atomic and partial traffic are cheap on that GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)

## Related techniques

- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<./gdn-decode-amd-gfx942-layouts.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)

<!-- END GENERATED REFERENCES -->
