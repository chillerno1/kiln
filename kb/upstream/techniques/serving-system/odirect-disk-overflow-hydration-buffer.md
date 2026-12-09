---
id: odirect-disk-overflow-hydration-buffer
name: O_DIRECT disk overflow instead of tmpfs for hydration buffers
category: serving-system
secondary_categories:
  - offload-memory
  - hardware-os
summary: When the small RAM buffer that holds downloaded-but-not-yet-consumed weight chunks fills,
  spill further chunks to private, pre-allocated files on local NVMe written and read with aligned
  O_DIRECT, never to tmpfs, so host RAM stays bounded on small-memory pods while the network keeps
  running ahead of the GPU consumer.
hardware:
  - RunPod pods (L4, RTX 4090)
  - local RTX 5090 workstation (NVMe bind mount)
hardware_features:
  - O_DIRECT aligned I/O
  - memfd RAM backing
  - local NVMe
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: host RAM
related:
  - overlapped-download-h2d-weight-streaming
  - hydration-dirty-page-writeback-throttling
  - parallel-hedged-range-download-hydration
  - direct-io-parallel-pread-pinned-staging-loader
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "synthetic GPU harness (64 MiB tensor, 1 MiB RAM + 2 MiB disk budgets, 256 KiB chunks): peak
      container memory 358,400,000 bytes, both budgets respected, all backing reclaimed"
lineage:
  origin: Original to Switchyard (Codex agents in the project's Switchyard thread). The direct-I/O
    alignment and fork caveats come from the Linux open(2) man page, which the design doc cites.
  credit:
    - Codex agents (Switchyard)
    - "the project team (direction: bounded streaming)"
  confidence: high
  source_urls:
    - https://man7.org/linux/man-pages/man2/open.2.html
---

## What it does

Switchyard's bounded weight streamer downloads a model in 4 MiB chunks and copies each one into its final GPU
tensor as soon as it lands (see [overlapped-download-h2d-weight-streaming](<./overlapped-download-h2d-weight-streaming.md>)). The network often runs ahead of the
consumer, especially while the engine is still importing and allocating, so chunks need somewhere to wait. A RAM
buffer alone either has to be as large as the model (which small pods cannot afford) or the network has to stall.
This technique gives the waiting room two tiers: a small RAM tier, and an overflow tier of private files on local
NVMe accessed with `O_DIRECT`, so the page cache does not quietly turn disk overflow back into RAM use.

## How it works

Default limits (all explicit fields in `VllmLoaderConfig.buffers`): 4 MiB chunks, 64 MiB of RAM backing, 4 GiB of
transient disk backing, 16 simultaneous downloads with 64 KiB writer buffers, and 20 MiB of pinned staging split
into four transfer slots.

Each chunk moves through `reserved -> downloading -> ready -> copying -> consumed -> reclaimed`. Space is reserved
before its HTTP request opens. Reception prefers a RAM reservation (a memfd) while capacity remains. Otherwise it
reserves an individually allocated, physically allocated private file on the spool directory, and both writes and
the consumer's reads go through aligned `O_DIRECT`. Files are unlinked after consumption. When both the RAM and disk
budgets are exhausted, new requests wait for reclamation instead of growing either tier.

Rules the implementation enforces:

- tmpfs and ramfs are rejected as overflow locations;
- the spool directory is an explicit owned NVMe path (`[local path]` on the bind mount in the
  bounded local launch), not the parent of the model destination;
- the Rust receiver writes from a separate process from vLLM's worker creation, because Linux cautions against
  `fork` concurrent with private direct-I/O buffers;
- no shared cached artifact is ever punched, truncated or removed; only private overflow files are.

## Why it fits the hardware and the model

Rented pods have modest RAM, and on container platforms tmpfs and page cache count against the cgroup memory
limit, so a tmpfs spool is a hidden OOM risk. Local NVMe is fast enough (multiple GB/s) to absorb bursts while the
consumer catches up, and `O_DIRECT` keeps those bytes out of the page cache. For models that fit easily in RAM, or
on hosts with large RAM (the 8xH200 Muse nodes with 1.6-2 TB), writing straight into tmpfs is simpler and faster.

## Results

The measured receipt is a synthetic GPU harness in one container: a 64 MiB tensor with 1 MiB of RAM backing, 2 MiB
of disk backing, 256 KiB chunks and four transfer slots, with deliberately delayed consumer startup, slow CUDA work,
out-of-order arrivals, retained readers and cancellation. Peak container memory was 358,400,000 bytes, both data
budgets held, four transfers were in flight, the loader allocated zero temporary GPU bytes and all backing was
reclaimed. The receipt does not measure a full model; the 358 MB peak is mostly runtime imports and CUDA state, not
the buffer.

## Tradeoffs and pitfalls

- `O_DIRECT` on a tmpfs path does not give you disk. The original wiring derived the spool from the model
  destination's parent, which was `/dev/shm`; it had to become an explicit NVMe path.
- Direct I/O needs aligned buffers and offsets, and the doc notes the Linux caution about forking while private
  direct-I/O buffers are in use.
- Disk-backed files do not prove bounded memory: the container tests observe dirty pages too, because writeback can
  still pile up (see [hydration-dirty-page-writeback-throttling](<./hydration-dirty-page-writeback-throttling.md>)).
- Finite storage cannot keep the network saturated forever: once both tiers fill, downloads wait.
- The RAM limit bounds the buffer only. Imports, tensor metadata, HTTP/TLS state, kernel allocations and persistent
  cache pages add to process memory.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [open(2) - Linux manual page](<https://man7.org/linux/man-pages/man2/open.2.html>)

## Related techniques

- [Stream weights to final GPU tensors as bytes land](<./overlapped-download-h2d-weight-streaming.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<./hydration-dirty-page-writeback-throttling.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)

<!-- END GENERATED REFERENCES -->
