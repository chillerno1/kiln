---
id: gdn-decode-amd-gfx942-layouts
name: AMD gfx942 GDN decode layouts with wide per-thread column groups
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
summary: On MI325X, give each thread a group of adjacent state columns so the bf16 state moves in
  8-byte loads, keep a column's row groups inside one 64-lane wave so column sums reduce without
  shared memory, and issue every state load before any branch so the compiler does not serialize
  their waits.
hardware:
  - MI325X (gfx942)
hardware_features:
  - wave64 cross-lane reductions
  - 8-byte vector loads
  - s_waitcnt placement
  - in-kernel timestamps
model_features:
  - Gated DeltaNet decode, 128x128 bf16 state per value head
  - 32 (Qwen3.5-9B) or 48 (Qwen3.8-27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - gdn-decode-register-resident-state
  - gdn-decode-persistent-prefetch
  - gdn-decode-value-column-split
  - branch-free-loads-before-branches
  - gdn-state-half-precision-storage-fp32-math
  - amd-mfma-attention-transposed-scores
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "MI325X: 32 heads 64 seqs 228 -> 83 us, 16 seqs 74 -> 29, 1 seq 33 -> 15 (4d5f768); then 48
      heads 1 seq 15.0 -> 9.5 us, 64 seqs 118 -> 80, 256 seqs 447 -> 268 (fb9b05b)"
lineage:
  origin: Original to pocket-engine's AMD sessions; no external source cited in the commits or
    transcript. Found with in-kernel timestamps and an ISA read.
  credit:
    - project contributors (pocket-engine AMD sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine's decode recurrence (`gdn_recurrent`, one block per (sequence, value head), state in registers; see
[gdn-decode-register-resident-state](<./gdn-decode-register-resident-state.md>)) was written for NVIDIA, where each thread held one state column of 64 rows.
On an MI325X that layout moved the bf16 state in 2-byte strided loads, and a branch on the state's format inside the
row loop made the compiler wait for each load in turn. Two commits re-laid the kernel out for gfx942; NVIDIA kept
its own kernel.

## How it works

**Step 1, `4d5f768` (2026-10-13): wider column groups.** Each thread holds 4 adjacent columns of 16 rows instead
of one column of 64 rows. The state then moves in 8-byte loads (4 x bf16), and a column's sum (`k^T S`, `q^T S`)
reduces over 8 lanes instead of being spread across the block.

**Step 2, `[revision omitted]` (2026-10-14): branch-free load issue and a wave-local column.**

- In-kernel timestamps put 5 us of a 12 us block in waiting on state loads. The ISA showed why: a branch on the
  state's storage format (f32 or bf16) inside the row loop forced the compiler to place an `s_waitcnt` per load, so
  16 loads waited one after another. The fix issues all loads together before any branch (resolve the format
  outside the loop).
- Each thread now holds 8 columns of 8 rows, arranged so all row groups of a column live in one 64-lane wave.
  Column sums then reduce with cross-lane operations inside the wave, with no shared-memory round trip.
- q's and k's L2 norms share one reduction.

Outputs still match the chunked kernels (bench-gdn `--check`).

## Why it fits the hardware and the model

gfx942 waves are 64 lanes wide, and wave-local reductions are much cheaper than block-wide ones through LDS. A GDN
column has 128 rows; 16 lanes x 8 rows covers it, so placing one column's 16 row groups inside a wave makes every
reduction wave-local. AMD's memory pipeline also rewards wide, early-issued loads: a decode step reads and writes
the whole 32 KB bf16 state per head, so the kernel is bound by how many bytes are in flight. NVIDIA was left on its original
layout only because the new one had not been measured there (the tested revision), not because it was shown to be
worse.

## Results

`bench-gdn` on an MI325X, gdn_recurrent per call:

| Change | Heads | Sequences | Before (us) | After (us) |
|---|---|---:|---:|---:|
| 4 columns x 16 rows, 8-byte loads (`4d5f768`) | 32 | 1 | 33 | 15 |
| | 32 | 16 | 74 | 29 |
| | 32 | 64 | 228 | 83 |
| loads issued together, 8 columns x 8 rows, column in one wave (`[revision omitted]`) | 48 | 1 | 15.0 | 9.5 |
| | 48 | 64 | 118 | 80 |
| | 48 | 256 | 447 | 268 |

For comparison, splitting a head's value columns across blocks ([gdn-decode-value-column-split](<./gdn-decode-value-column-split.md>), rejected) got the
48-head single-sequence case to 8.8 us at best and lost at 4 or more sequences; the layout fix reached 9.5 us at
one sequence without losing anywhere.

## Tradeoffs and pitfalls

- A data-dependent branch inside the load loop (here, on the state's format) can make the AMD compiler serialize
  load waits. Issue every load before any branch; see [branch-free-loads-before-branches](<../low-level-gpu/branch-free-loads-before-branches.md>).
- The persistent prefetching decode ([gdn-decode-persistent-prefetch](<./gdn-decode-persistent-prefetch.md>)) needs two 32 KB shared buffers per block, which
  do not fit AMD's 64 KB LDS per block, so AMD stays on this register-resident kernel.
- The layout is gfx942-specific; NVIDIA keeps the original kernel "until this layout is measured there" (the tested revision).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Value-column split of a head across blocks in GDN decode](<./gdn-decode-value-column-split.md>)
- [Issue loads before any branch; branch-free selects](<../low-level-gpu/branch-free-loads-before-branches.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<../attention-kernels/amd-mfma-attention-transposed-scores.md>)

<!-- END GENERATED REFERENCES -->
