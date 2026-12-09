---
id: physical-address-sorted-kv-reads
name: Physical-address-sorted KV reads and page sorting (rejected)
category: kv-cache
secondary_categories:
  - attention-kernels
  - methodology
summary: Reading a randomly paged KV cache (page size 1) in physical address order, or sorting a
  CTA's keys or the request queue by address or length, was tried to improve DRAM locality; a global
  physical-order stream reached 3.3 vs 3.1 TB/s but its owner map cost ~60 us per call, and every
  sorting variant was slower end to end.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async.cg 16-byte copies
  - HBM3e DRAM page locality
model_features:
  - paged KV with page size 1 and a random-permutation page table
  - FP8 K and V rows of 128 B
models:
  - Muse Spark challenge model
bottleneck: memory bandwidth
related:
  - paged-kv-16-token-blocks-refcounted
  - paged-kv-page-table-ring-lookahead
  - kv-head-pair-full-cache-line
  - attention-kv-pipeline-stage-tuning
  - split-kv-split-count-policy
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-27
    result: kv-order probe 3.3 vs 3.1 TB/s but ~60 us per call to build the owner map; per-CTA key sort
      gains nothing (keys ~32 KB apart after sorting); alygg77 page sorting 161.9-275.7 us slower
      per full load, length-sorted queue 3.5-70.0 us slower
lineage:
  origin: "Original experiments: the Muse kernel team's kv-order probe, and contestant alygg77's
    page-sorting and length-sorted-queue attempts recorded in their public repo's
    NEGATIVE_RESULTS.md"
  credit:
    - Muse kernel team (the project's agents)
    - alygg77
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

In the Muse Spark kernel challenge the KV cache is paged with page size 1, and the page table is a random permutation,
so every token's K row (128 B, both KV heads in FP8) and V row (128 B) sit at random addresses. The attention kernel
runs below streaming bandwidth because DRAM serves scattered 128-byte rows less efficiently than long sequential runs.
The idea tested here was to recover locality by reordering reads: stream the cache in physical address order and map
each row back to its owner, or sort the keys a CTA reads (or the CTAs themselves) by address or sequence length. None of
the variants paid.

## How it works

Three variants were measured.

1. **Global physical-order stream (team's kv-order probe).** Read the whole cache in physical address order, then
   scatter each row's contribution to the request and position that owns it, using an inverse "owner map" of the page
   table.
2. **Per-CTA key sort.** Sort the keys within one CTA's tile by physical address before issuing the copies.
3. **Page sorting and length-sorted queues (alygg77's earlier kernel base).** Sort each request's pages globally, and
   separately run one persistent CTA queue ordered by sequence length over the unchanged `_cuda_decode` splits.

The kernel being optimised issues 8 threads x 16-byte `cp.async.cg` per row, prefetches page indices one tile ahead,
and keeps about 2 CTAs x 4 stages x 64 keys x 256 B = 128 KB in flight per SM.

## Why it fits the hardware and the model

The profile explains why locality looked attractive and why it did not help. Bytes in flight (~128 KB per SM) are far
above what Little's law needs, so the limit is DRAM efficiency on random 128-byte rows, not concurrency. A physical-order
stream does improve DRAM efficiency (3.3 vs 3.1 TB/s), but the inverse mapping is a per-call cost the kernel cannot
amortise, because the page table changes per call. Sorting only a CTA's keys does not create locality: after sorting,
neighbouring keys are still about 32 KB apart, far beyond a DRAM page. Sorting whole requests or queues adds work and
changes load balance for no locality gain: alygg77's notes say the changes did not raise the stream rate, and the
fewer resident CTAs of the persistent queue cost far more than any balance gain (fewer bytes and overlap were not
tested).

Locality reordering could pay if the page table were stable across many calls (so the owner map is built once), or if
pages were large enough that sorting groups many rows into one DRAM page.

## Results

| Variant | Conditions (H200) | Result |
|---|---|---|
| Global physical-order stream | kv-order probe | 3.3 vs 3.1 TB/s streaming, but ~60 us per call to build the owner map: closed |
| Per-CTA key sort | attention profile | no locality gain, keys ~32 KB apart after sorting |
| Per-request page sorting (alygg77) | `d16f`, `d32f`, `v16f`, `v32f`, judge seed | 161.9 to 275.7 us slower per full load |
| Length-sorted persistent CTA queue (alygg77) | `d16f`, `d32f`, two seeds, 8 of 8 rows bit-identical | 3.5-6.6 us slower with 256 CTAs, 38.9-70.0 us slower with 132 CTAs |

## Tradeoffs and pitfalls

- Price the reordering metadata, not just the bandwidth. The probe's bandwidth win was real; the ~60 us owner-map build
  per call was larger than anything the bandwidth could save.
- Check the distance between sorted neighbours before building a sort: if it stays above the DRAM page size, sorting
  cannot help.
- Concurrency was not the limiter (128 KB in flight per SM), so the remaining attention work went into stalls and
  pipeline structure instead (see [attention-kv-pipeline-stage-tuning](<../attention-kernels/attention-kv-pipeline-stage-tuning.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<../attention-kernels/paged-kv-page-table-ring-lookahead.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<../attention-kernels/kv-head-pair-full-cache-line.md>)
- [KV copy pipeline depth and issue order in attention kernels](<../attention-kernels/attention-kv-pipeline-stage-tuning.md>)
- [Split count and rows-per-block sizing for split-KV attention](<../attention-kernels/split-kv-split-count-policy.md>)

<!-- END GENERATED REFERENCES -->
