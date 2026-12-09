---
id: split-partial-layout
name: Split-partial memory layout and publication for the attention reducer
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Store split-KV partials contiguous and row-major, with an aligned O plane and a compact
  (max, sum) plane, and write them with wide vector stores from a coalesced shared-memory dump, so
  the reducer issues a few wide loads instead of many strided or scattered ones.
hardware:
  - H200 (sm_90a)
hardware_features:
  - 128-bit vector global stores and loads (st.global.v4, STG128)
  - ld.global.cg.v2 (L2-cached 64-bit loads)
  - L2 32-byte sectors
  - shared-memory banks
model_features:
  - GQA head pairs; head dim 64 per partial row (Muse attention O64 rows)
  - split-KV partials (O, max, sum) per (request, head, split, row)
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - one-round-parallel-split-merge
  - last-arriver-split-merge-ticket
  - fixed-reference-max-atomic-split-merge
  - fused-split-merge-epilogue
  - cluster-dsmem-split-merge
  - two-warpgroups-per-kv-head-alternate-stages
  - shared-memory-bank-conflict-avoidance
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200: sliding v1 / v16 / v32 -1.15 / -1.05 / -1.5 us, v1 full -0.55 us, v32 full -3 us, v16
      full flat"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: sliding v1 / v16 / v32 17.7 / 21.4 / 27.7 -> 17.7 / 22.3 / 29.4 us; v1 full 30.2 -> 32.1 us
      (slower)
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "case 7 (verify batch 1, full layer): direct72 +2.86% screen / +2.32% repeat; tight O +
      metadata plane +1.59% / +2.73%; CG64 tuple load +0.41-0.60%; against official v18 only +0.20%"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: CMB72 (complete factor 1.0026) and B1 sliding publication (+3.50% local) packages scored
      2.4203 and 2.3836 on the official board against the retained best 2.4806; verify32 compact
      publication +1.09% on the selected case only. The CMB vector pair (+1.90% case 11, qualified
      on both H200s) stayed experimental and was not packaged
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: their reducer 5.5-7.8 -> 2.4 us after moving partials from [b,h,split,row] with a 16 KB
      stride to contiguous row-major (inferred from profile)
lineage:
  origin: Original to the Muse team's attention kernels (Claude Dev 3 and the Codex
    attention-clean-native agents), tuned by paired A/B screens. infraax's OKC repo reached the same
    contiguous-layout conclusion independently.
  credit:
    - Muse team Dev 3 (Claude)
    - Muse Codex dev agents (attention-clean-native lineage)
    - infraax (OKC team)
  confidence: high
  source_urls:
    - https://github.com/infraax/okc-kernel-challenge
---

## What it does

In split-KV attention every split writes a partial (an O vector plus the max and sum of its softmax), and a merge
reads all of them back. At batch 1 on the Muse attention board (H200, the Open Kernel Challenge), the main loop of
a short sliding-window layer took ~1.15 us while the epilogue took ~4.4 us: dump 0.61, partial copy 0.58, fence
0.10, spin 1.38, merge and finalize 1.76 (Dev 3's trace). Most of that is moving partials. How the partials are laid
out in global memory, and how they are written, sets how many dependent memory round trips the producer and the
reducer pay. This page collects the layout rules that held up and the variants that did not.

## How it works

**Contiguous, row-major partials.** The reducer for one (request, head, row) wants all splits of that row next to
each other, or at least wants each split's row to be one contiguous, aligned run. infraax's kernels first stored
partials as `[b, h, split, row]` with a 16 KB stride between consecutive reads, then switched to a contiguous
row-major layout, and their reducer dropped from 5.5-7.8 us to 2.4 us.

**Write the partial with independent wide stores.** In Muse, each CTA first dumps its O accumulator rows to shared
memory and then copies them to global memory. The original combine walked 16 dependent rows per warp (2.1 us).
When a CTA holds exactly one key split, the copy is a flat memcpy of the CTA's buffer, so Dev 3 replaced the
row-serial loop with independent `float4` stores. That saved 0.55 to 3 us depending on shape.

**Do not scatter narrow stores from registers.** The tempting shortcut, each thread writing its own rows' O, m and
l straight from the MMA accumulator registers as `float2` pairs (four lanes per 64 B), was slower everywhere:
sliding +0.6 to +1.7 us and v1 full +1.9 us. Scattered 8-byte stores cost more than a shared-memory dump followed by
coalesced row stores.

**Separate the metadata plane.** The KH kernel ([two-warpgroups-per-kv-head-alternate-stages](<./two-warpgroups-per-kv-head-alternate-stages.md>)) first published
72-float rows: 64 floats of O plus max and sum, padded. The Codex agents replaced each split's block with an aligned
O plane, where row r's O starts at `64*r`, followed by a compact (max, sum) plane at `C::ROWS*64 + 2*r`. That is
`C::ROWS*66` floats per split, with the host allocating `B*2*ns*64*66` floats. The O loads stay 128-bit aligned,
and the merge reads both metadata values as one 64-bit tuple with `ld.global.cg.v2` (L2-cached, "CG64"). Every
global merge helper has to switch offsets together; changing capacity alone does not identify the layout. That
tight-plane change was built on the direct72 parent, which fused publication into the KH half exchange: after the
odd-stage warpgroup hands its half state to the even-stage one, the half-merge FMAs produce store-order float4
tuples that go straight to global partial rows widened from 66 to 72 floats (metadata at 64/65, 66-71 never read),
skipping the combined shared CMB dump, the recopy and one CTA join. Its byte model claimed no net L2 saving (extra
producer metadata requests cancel fewer consumer requests); the gain came from the removed shared round trip and
barrier.

**Aggregate before publishing.** For batch 32 full verify, the agents combined the two logical CMB (combine)
records of each physical CTA in place and published one vectorized O64 plus m/L record per CTA: four records per
request instead of eight (the "CMB vector pair"). CMB72 changed the *shared-memory* CMB staging rows instead: 72-word rows
(O64 plus max and sum at offsets 64/65, padded) in physical dimension order, so each 128-byte store subtransaction
is conflict-free and the local combine reads two aligned float4 O vectors instead of four float2. The CMB grew from
33,792 to 36,864 bytes per producer (128 x 72 x 4), which fits the existing 65,536-byte raw alias. The global
partials kept the compact O64 plus m/L layout with the original 66 x 128 stride. NCU on the parent had counted
65,536 shared-load and 249,883 shared-store conflicts, which the address model attributed mostly to the CMB.

The same 66-float row (head dim 64 plus max and sum) appears in pocket-engine, which allocates `HEAD_DIM + 2` floats
per partial row, and q4x keeps O, m and l in three separate planes (`part_o`, `part_m`, `part_l`).

## Why it fits the hardware and the model

The merge at batch 1 is a latency chain, not a bandwidth problem: a few hundred KB of partials, read through L2 in a
handful of dependent rounds. Each round costs ~0.55 us of L2 latency on the H200 (Dev 1's measurement). Layout
changes help only when they cut the number of rounds or the number of load instructions per round: aligned 128-bit
O loads, one 64-bit load for (max, sum) instead of two scalar loads, and no padding sectors. On the producer side,
32-byte L2 sectors favor full-sector coalesced stores over scattered 8-byte writes. Larger batches have enough
parallel work that the publication cost hides, which is why most of these changes target batch 1 (case 7 is verify
batch 1 full; case 11 is verify batch 32 full).

## Results

All on H200, paired same-entry timing. "Screen" and "repeat" are the Codex agents' 48-pair and 96-pair runs.

| Variant | Shapes | Measured | Status |
|---|---|---|---|
| float4 flat partial copy (one split per CTA) | sliding v1 / v16 / v32; full v1 / v32 / v16 | -1.15 / -1.05 / -1.5 us; -0.55 / -3 us / flat | shipped ([revision omitted]) |
| direct store from registers (float2) | sliding v1 / v16 / v32; v1 full | 17.7 / 21.4 / 27.7 -> 17.7 / 22.3 / 29.4 us; 30.2 -> 32.1 us | rejected |
| KH fused direct72 publication | case 7 | +2.86% screen, +2.32% repeat | experimental |
| tight O plane + compact metadata plane | case 7 | +1.59% screen, +2.73% repeat | experimental |
| CG64 tuple load of (max, sum) | case 7 | +0.41-0.60%; +0.20% against official v18 complete qualification | experimental |
| CTA-local metadata pairing (interleave max/sum in smem) | case 7 | -0.70% | rejected |
| B32 CMB vector pair | case 11 | +1.90% (qualified on both H200s) | experimental, not on board |
| B32 physical CMB72 | complete | factor 1.0026; official package 2.4203 vs retained best 2.4806 | rejected |
| B1 sliding compact publication (fixed FP32 combine, st.global.v4) | B1 sliding | +3.50% local (CI from 0.55%); official package 2.3836 vs 2.4806 | rejected |
| verify32 compact publication | verify 32 | +1.09% on selected case, no complete gain | rejected |
| infraax contiguous row-major partials (external) | their reducer | 5.5-7.8 -> 2.4 us | their default |

## Tradeoffs and pitfalls

- **Local wins did not survive the official board.** Several layouts won 1.9-3.5% on their target case and then
  scored below the retained best when packaged. The board measures every case, and changes in shared code shift
  the others (code-presence and register effects). Qualify on the complete score, not the selected case.
- **Scattered narrow stores lose to dump-plus-coalesced copy**, even though the dump costs a shared-memory round trip.
- **The shared-memory dump itself can be bank-conflicted.** Dev 3 found every verify kernel's dump conflicted
  (~0.5 us): with a row stride of 66 floats, lane (r, c) hits bank 2r + 4c.
- **Producer and every consumer change together.** The compact layout changes offsets in every global merge helper.
  The README warns that copying only the capacity change does not reproduce the layout.
- **Register pressure.** The batch-32 kernel already used 128 registers at 512 threads, the whole 65,536-register
  file per CTA, so any added shuffles or longer vector live ranges in the aggregation risk spills. The CMB72 review
  priced this explicitly.
- **Changing the reduction association changes rounding.** Aggregating CMBs before publication reorders the FP32
  merge, so canonical correctness checks are mandatory. The B1 sliding variant used a fixed FP32 combine with a
  fixed reference for that reason.
- **Byte-level savings were not measured directly.** The tight-plane README notes that request-sector arithmetic
  predicts fewer metadata requests, but L2/HBM bytes were not measured, so the cause of the timing gain is not
  proven.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
