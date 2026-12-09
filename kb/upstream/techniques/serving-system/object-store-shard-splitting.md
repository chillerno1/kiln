---
id: object-store-shard-splitting
name: Split giant checkpoint shards into ~5 GB parts for object-store downloads
category: serving-system
secondary_categories:
  - methodology
  - hardware-os
summary: A 510 GB DeepSeek-V4.1 checkpoint in R2 downloaded fast for its first ~60 GB and then fell
  to 150-250 MB/s because two 101.5 GB Engram shards were left fetching over one or two streams
  each; re-uploading the giant shards as ~5 GB parts (or fetching each object as many byte ranges)
  keeps every connection busy to the end.
hardware:
  - Cloudflare R2 (bucket in WNAM)
  - RunPod pods in MSP, FRA and ATL
hardware_features:
  - object-store HTTP GET per object
  - HTTP Range requests
model_features:
  - two 101.5 GB Engram shards (model-00047, model-00048) among 88 objects, median 2.7 GB
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - parallel-hedged-range-download-hydration
  - r2-hydrated-ephemeral-gpu-jobs
  - header-only-manifest-byte-range
  - reproducible-box-rehydration
projects:
  - project: dsx
    status: planned
    date: 2026-10-21
    result: "diagnosis only: fast ~60 GB then 150-250 MB/s tail; 1.36 TB egress in 24 h with no throttle
      notice; split proposed, not carried out (HF xet stayed the fast path)"
lineage:
  origin: Original diagnosis in the dsx session (Claude for the project team, 2026-10-21). The
    underlying rule, that an object downloader's per-object connection cap creates a tail when
    objects are uneven, is general; the Muse serving research later noted aria2c caps -x at 16
    connections per server.
  credit:
    - the project team (asked why R2 throttled)
    - Claude (dsx session)
    - aria2 project (connection cap)
  confidence: high
  source_urls:
    - https://github.com/aria2/aria2/issues/126
---

## What it does

When a node hydrates a checkpoint from object storage with a tool that parallelizes across objects (aria2 with a
list of URLs, one or a few connections per object), throughput depends on how evenly the bytes are spread across
objects. Many small objects download in parallel and saturate the link. Once only a few giant objects remain, the
download runs at whatever one or two streams can carry. The fix is to make objects uniform: re-upload giant shards
as roughly 5 GB parts and reassemble them on the node, so the downloader always has dozens of equal pieces in
flight until the end.

## How it works

The dsx V4.1 checkpoint in R2 was 88 objects totalling 510 GB. The median object was 2.7 GB, the next largest were
7.4 GB shards, and two Engram shards (model-00047 and model-00048) were 101.5 GB each. aria2 fetched the small
shards in parallel, which was the fast first ~60 GB; after they finished only the two Engram shards were left and
throughput dropped to 150-250 MB/s.

The proposed change:

1. Split each object larger than a threshold (about 5 GB) into fixed-size parts and upload them as separate
   objects, recording part order and sizes in a manifest.
2. On the node, download all parts in parallel and write each at its offset in a pre-sized destination file (or
   concatenate in order).
3. Optionally keep a second bucket copy near where pods land (EU), since the bucket sat in Western North America and
   the pods were in Minneapolis, Frankfurt and Atlanta.

There are two equivalent ways to get the same effect without re-uploading. One is to issue byte-range GETs inside
the giant object, which R2 supports; this is what the Switchyard, Bullet Train and Muse loaders do (see
[parallel-hedged-range-download-hydration](<./parallel-hedged-range-download-hydration.md>)). The other is HF xet, which chunks files itself and was fast on the same
pod.

## Why it fits the hardware and the model

R2 has no per-account egress cap (the dashboard showed 1.36 TB pulled in 24 hours: 653 GB to MSP, 515 GB to FRA,
152 GB to ATL, with no throttle notice). Single connections to R2 are slow (15-140 MB/s in the 29-host R2 probe of 2026-10-15, six days earlier),
so aggregate speed comes only from many concurrent connections. DeepSeek-V4.1's Engram table is a single huge
tensor, which produces shards an order of magnitude larger than the rest and makes the tail especially bad. A
checkpoint with uniform shards gains nothing from splitting.

## Results

No measured after-number exists. The diagnosis (2026-10-21) found the account was not throttled, identified the
two 101.5 GB shards as the tail, and noted that cross-region distance lowered per-connection rates. The split was
offered as a few minutes of work but the session moved on to packaging; HF xet stayed the fast path for the full
checkpoint.

## Tradeoffs and pitfalls

- A "fast then slow" download curve looks like a provider throttle. Check egress metrics and the object size
  distribution before blaming the provider.
- Each giant shard is essentially one Engram table (two ~98 GB tables in the official checkpoint), so re-sharding
  the model cannot shrink it; the split has to happen at the object-store layer as opaque byte parts that are
  reassembled on the node.
- Off-the-shelf downloaders cap per-server connections (aria2c `-x` at most 16), so even byte ranges inside one
  object leave throughput on the table with those tools; a custom range loader with 48-128 connections avoids it.
- Distance matters per connection: the WNAM bucket hurt Frankfurt pods most.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Increment number of max-connection-per-server](<https://github.com/aria2/aria2/issues/126>)

## Related techniques

- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Rehydrate a rental box from scripts and HF/R2 with no unique data on it](<../methodology/reproducible-box-rehydration.md>)

<!-- END GENERATED REFERENCES -->
