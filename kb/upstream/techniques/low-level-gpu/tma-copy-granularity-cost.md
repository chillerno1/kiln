---
id: tma-copy-granularity-cost
name: "Bulk/TMA copy granularity: small copies and row-granular gathers are expensive"
category: low-level-gpu
secondary_categories:
  - kv-cache
  - attention-kernels
  - gemm-gemv
summary: Each bulk or tensor-TMA copy carries a fixed per-request cost (about 22 ns per 512 B bulk
  copy per SM, about 17 ns per tensor-TMA request per SM on H200), so copies stay free only down to
  about 1.5 KB; gathering one 128-512 B row per TMA command (page-size-1 KV, row-major activations)
  is issue-bound and was 2.3x slower than per-lane 16 B cp.async gathers.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async.bulk (1-D TMA)
  - cp.async.bulk.tensor with SW128 swizzle
  - cp.async 16 B per lane
  - mbarrier complete_tx
  - prefetch.global.L2
model_features:
  - page-size-1 FP8 paged KV cache
  - routed activation gathers
  - row-major x tiles in skinny GEMMs
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC bf16_proj, attention_decode full verify, decode_layer)
bottleneck: latency/launch
related:
  - hardware-fixed-cost-constant-tables
  - littles-law-bytes-in-flight-weight-streaming
  - contiguous-kv-gather-before-fa3
  - paged-kv-page-table-ring-lookahead
  - tma-descriptor-and-alignment-pitfalls
  - l2-weight-prefetch-into-idle-bubbles
  - activation-tma-multicast-cluster
  - elect-sync-single-thread-issue
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-24
    result: x tile as 1 bulk copy per stage 13.06 us; 4 x 4 KB copies 12.99; weights as 8 x 1.5 KB
      13.31; 32 x 512 B copies 36.19 us; per-lane 16 B cp.async per row 13.12 (m32) / 12.61 (m16) /
      12.90 (m8)
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "2.3422x slower (134.215% higher paired latency) than official v23 B16 full verify; sibling
      changes in the same sprint: raw-index FIFO4 -6.72%, post-QK L2 prefetch -14.73%"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: whole-row SW128 KV gathers +26.5-74.1 us with DRAM unchanged and instructions +64-69%; G2
      tensor-row TMA activation ports -0.17% / -0.22% at d32
lineage:
  origin: original measurements by the Muse kernel team (bf16 Dev 1 skeletons, Codex attention dev2
    sprint, hj Codex lanes); the ~17 ns per request figure is attributed in trap 13 to the vjeux0526
    attention lane
  credit:
    - Muse bf16 Dev 1 / Dev A / Dev B / Dev 2
    - Muse Codex attention dev2
    - hj Codex lanes
    - auditing Claude subagent (traps audit 2026-11-02)
  confidence: high
  source_urls: []
---

## What it does

TMA (`cp.async.bulk` and `cp.async.bulk.tensor`) moves a block of global memory into shared memory with one
instruction from one thread, and signals an mbarrier when the bytes land. That makes it tempting for gathers: one
TMA command per KV row of a page-size-1 cache, or per row of a row-major activation tile. The Muse team measured
that each TMA request has a fixed service cost per SM, separate from DRAM bandwidth, so many small requests make
the copy engine the bottleneck while DRAM sits underused. The rule they arrived at: keep each bulk copy at about
1.5 KB or more, and gather small rows with per-lane 16 B `cp.async` (or linearize the data first) instead of one
TMA command per row.

## How it works

The cost model has two parts:

- **Per-request service cost.** Splitting a stage's x tile into 32 bulk copies of 512 B tripled the stream's
  time, from 13.06 to 36.19 us, with the same bytes. That is about 22 ns per 512 B bulk copy per SM. For tensor TMA
  the hj traps record about 17 ns per request per SM. h200-facts section 3.4 adds that issuing a 1-D bulk copy takes
  67 cycles of one thread regardless of size, and a lone copy completing from L2 takes 340 cycles at 16 B, 369 at
  4 KB, 479 at 16 KB.
- **Free above ~1.5 KB.** Splitting the same tile into 4 copies of 4 KB (12.99 us) or the weights into 8 copies of
  1.5 KB (13.31 us) cost nothing measurable against 1 copy per stage (13.06 us).

The working alternative for row gathers is the classic one: every lane issues a 16 B `cp.async`, so one warp
instruction moves a 512 B row, and the warp's 32 lanes can each target a different row. In the skeleton this ran
13.12 / 12.61 / 12.90 us at m = 32 / 16 / 8, flat in m like the leading entry's kernel. For page-size-1 KV in
prefill, the team linearized KV into a contiguous buffer first and then used non-paged FA3 (see
[contiguous-kv-gather-before-fa3](<../attention-kernels/contiguous-kv-gather-before-fa3.md>)).

## Why it fits the hardware and the model

The measurements behave as if each SM's TMA unit pays a fixed cost per request: large copies amortize it, small
ones expose it. The Muse model's KV cache is FP8 with page size 1, so a K or V row is 128 B, and decode-layer activations are gathered per routed row. Both make "one command per row" the natural
code and the wrong one. Weight streams, by contrast, are contiguous and suit large bulk copies.

## Results

**Streaming skeleton (bf16 Dev 1, `mcast_skel.cu`, no math, 50.8 MB of 12-bit pooler weights, 32 stages of 256
columns, 4 stages in flight, judge-like timing with graph replay and read flush):**

| Variant (m = 32 unless noted) | Stream-only time |
|---|---|
| x tile contiguous, 1 bulk copy per stage | 13.06 / 13.02 us (69 MB of x L2 re-reads cost about nothing; W + x at 9.2 TB/s) |
| x tile as 4 bulk copies of 4 KB | 12.99 us |
| weights as 8 copies of 1.5 KB | 13.31 us |
| x tile as 32 bulk copies of 512 B (one per row of row-major x) | **36.19 us** |
| x row-major, per-lane 16 B cp.async (1 warp instruction per 512 B row) | 13.12 (m32) / 12.61 (m16) / 12.90 (m8) us |
| C2 / C4 / C8 cluster multicast of x, cluster-wide empty barrier per stage | 33.5 / 43.3 / 64.6 us (multicast killed: cluster lockstep ~0.6-1.6 us per stage) |

The 512 B row-copy line explained why an earlier row-major x path (`xs.py`) took 27.3 us.

**Attention B16 full verify (Codex dev2 rapid sprint, H200, 2026-10-25 PT).** Sixty-four issuer threads per logical
producer read each row's physical page index from the shared ring and submitted two 128 B TMA copies per row (K
and V) at arbitrary row coordinates, so a full stage used 128 row commands instead of 1,024 lane CP16 copies. It
passed all 16 organizer cases and was **2.3422x slower** (134.215% higher paired latency) at 126 registers, one
CTA per SM. Two other delivery changes in the same sprint also lost: a register FIFO of four raw page indices
owned by lanes 0-7 was 6.72% slower, and L2 prefetch hints for stage i+4 after the QK commit were 14.73% slower
(paired factor 0.8716).

**Decode layer (hj loop, trap 13).** Whole-row SW128 KV gathers added 26.5-74.1 us with DRAM traffic unchanged and
executed instructions up 64-69%. Porting G2's activation loads to tensor-row TMA lost 0.17% and 0.22% at d32.

## Tradeoffs and pitfalls

- **Row TMA serializes on command service.** Instruction and command counts do not price the hardware's per-request
  cost; the dev2 README noted this before the run and the run confirmed it.
- **Per-lane coordinates force uniformization.** TMA issue takes uniform operands; per-lane row coordinates have to
  be made warp-uniform one at a time, which adds instructions.
- **Bulk copies need enough in flight.** h200-facts 3.4: a CTA needs about 36 GB/s to carry its share of 4.8 TB/s,
  so at 0.6-0.8 us per bulk copy from HBM it needs at least 32 KB of copies in flight per SM, several stages of
  8-16 KB, not one large copy at a time (see [littles-law-bytes-in-flight-weight-streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)).
- **Multicast does not rescue small tiles.** Cluster multicast adds per-stage lockstep that cost far more than the
  re-reads it saved.
- **Prefetch hints on a gather compete for the same DRAM rows** and lost 14.7% here.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Gather page-size-1 KV into a contiguous buffer before non-paged FA3](<../attention-kernels/contiguous-kv-gather-before-fa3.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<../attention-kernels/paged-kv-page-table-ring-lookahead.md>)
- [TMA usage pitfalls: alignment, swizzle boxes, descriptors, graph memory](<./tma-descriptor-and-alignment-pitfalls.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<./l2-weight-prefetch-into-idle-bubbles.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<../gemm-gemv/activation-tma-multicast-cluster.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)

<!-- END GENERATED REFERENCES -->
