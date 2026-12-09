---
id: pinned-staging-for-per-token-h2d-inputs
name: Pinned staging buffers for per-token host-to-device inputs
category: offload-memory
secondary_categories:
  - launch-fusion
  - hardware-os
summary: Gather each step's host-side inputs (token embedding rows, PLE rows, token ids) into pinned
  buffers allocated once at load and enqueue async H2D copies on the compute stream, instead of
  pageable synchronous copies that stall the host and drain the GPU pipeline twice per token.
hardware:
  - RTX 3090 (sm_86)
  - any CUDA GPU
hardware_features:
  - pinned (page-locked) portable device-mapped host memory
  - cuMemcpyHtoDAsync on the compute stream
model_features:
  - token embedding and per-layer n-gram embedding (PLE) tables kept in host RAM
  - MTP draft outputs read back each step
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - token-embedding-in-host-ram-uva
  - ngram-embedding-table-off-gpu-async-row-gather
  - persistent-pinned-engram-gather-threads
  - stream-ordered-pinned-ring-uploads
  - stream-ordered-pool-for-transient-buffers
  - write-combined-host-store-coalescing
  - host-launch-bound-diagnosis
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: removed 2 host-GPU pipeline drains per token (2026-12-04 build); no isolated timing
lineage:
  origin: Standard CUDA practice (async copies need page-locked memory to be truly asynchronous); the
    q4x application was written by the project's q4x agent team without an outside source cited.
  credit:
    - the project's q4x agent swarm (Antigravity sessions)
  confidence: medium
  source_urls: []
---

## What it does

Engines that keep big lookup tables in host RAM (the token embedding, a per-layer n-gram embedding table) must send
the rows for the current tokens to the GPU every step. If the host gathers the rows into an ordinary heap `Vec` and
calls a synchronous `cuMemcpyHtoD`, two things go wrong: the copy from pageable memory goes through the driver's
internal staging and blocks the host until it lands, and the synchronous call orders against the GPU's queued work,
so the GPU drains before the host can enqueue the next kernels. q4x saw two such drains per decode token. The fix is
to allocate the staging buffers once as pinned memory, gather rows into them in place, and issue
`htod_async` on the compute stream so the copy is just another stream operation.

## How it works

In q4x (`crates/q4x-cuda/src/model.rs`):

- At load, `embed_stage` and `ple_stage` are allocated as `HostBuf::new(PREFILL_CHUNK * HIDDEN_DIM * 2, false)`:
  page-locked, `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`, not write-combined (the host writes and may read
  them). They are sized for a whole prefill chunk so the same buffers serve decode and prefill.
- Each step the host writes token rows straight into the pinned slice (`gather_embed_bf16_into` writes into
  `embed_stage.as_mut_slice::<u16>()`; PLE rows go into `ple_stage`), then enqueues `gpu0.htod_async(dst, src, n)` on
  the compute stream. The kernels that consume the rows are queued behind it on the same stream, so no host wait is
  needed.
- Device-to-host results (sampled token, draft tokens from the MTP head) land in pinned slices too, coalesced into one
  copy, and the host reads them after one stream sync (commit [revision omitted] "coalesced pinned D2H").
- Every per-step host buffer is preallocated with disjoint slices per CUDA graph, so the hot path does no heap
  allocation and no `cuMemHostAlloc`.

q38x does the same with its host-RAM embedding: rows are copied from the mmapped table into a stage buffer
(`stage[i*h..(i+1)*h].copy_from_slice(embed_row_bf16(tok))` in `crates/q38x-cuda/src/model.rs`) before upload.

The one hazard is reuse: a staging slice must not be overwritten while an earlier async copy from it is still queued.
With one slice per graph and the host waiting on each step's result before preparing the next step, that holds by
construction; an engine that runs ahead several steps needs a ring of slices (see [stream-ordered-pinned-ring-uploads](<./stream-ordered-pinned-ring-uploads.md>)).

## Why it fits the hardware and the model

The bytes are tiny (a 2048-wide BF16 embedding row is 4 KB per token), so bandwidth is irrelevant and only latency and
ordering matter. At a 12 ms decode step, a host stall plus a pipeline drain is a measurable fraction of the step,
and it also breaks overlap between the host's work for token t+1 and the GPU's work for token t. Pinned memory is what
lets the DMA engine read the source directly, so `cuMemcpyHtoDAsync` returns immediately and orders only with its
stream.

## Results

| Project | Setup | Result |
|---|---|---|
| q4x | RTX 3090, Qwen4-35B-A3B decode (2026-12-04 local build) | 2 CPU-GPU pipeline drains per token removed |
| q4x | [revision omitted] bundle (CUDA-graphed MTP draft and KV ingest, coalesced pinned D2H, GPU1 pre-launch, 512-sub prefill) | speculative M=6 step 12.56 -> 11.98 ms dense and 13.88 -> 13.57 ms sparse on the test machine (2x3090), credited mainly to CUDA-graphing the K=5 MTP draft (draft = 1.78 ms for all 5 MTP steps); the pinned staging is one part of the bundle with no isolated number |

## Tradeoffs and pitfalls

- Pinned memory is a finite, slow-to-allocate resource: allocate staging once at load, never per step.
- **Stage the step's inputs before launching the step's CUDA graph, not after.** In q4x the host gathers the token
  embedding and PLE rows (about 18 us from the pre-warmed mmapped tables) and enqueues their `htod_async` before
  `gpu0.launch_graph`. Launching the decode graph keeps the host busy for about 550 us while it submits roughly 1,000
  nodes, even though GPU0 starts executing about 5 us in; when the PLE staging came after the launch, the graph's
  first PLE consumer waited about 300 us for rows the host had not yet copied (comment in `model.rs` at the staging
  site). Any host-side input that the graph's early nodes need belongs ahead of the launch call.
- A synchronous copy from pageable memory can return before its DMA lands, and non-blocking streams do not order
  against it; sass-lab and dsx-amd both hit races from this (see [stream-ordered-pinned-ring-uploads](<./stream-ordered-pinned-ring-uploads.md>)). Pinned plus
  async on the consuming stream avoids both the stall and the race.
- Do not mark a buffer write-combined if the host reads it back (draft results, sampled tokens): reads from
  write-combined memory are uncached and very slow.
- The device-mapped flag also allows the GPU to read the buffer directly (zero-copy). That is fine for a few rows but
  not a substitute for the copy when a kernel re-reads the data many times.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Token embedding table in pinned host RAM read via UVA / zero-copy](<./token-embedding-in-host-ram-uva.md>)
- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<./stream-ordered-pinned-ring-uploads.md>)
- [Stream-ordered memory pool for per-prefill buffers](<./stream-ordered-pool-for-transient-buffers.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)

<!-- END GENERATED REFERENCES -->
