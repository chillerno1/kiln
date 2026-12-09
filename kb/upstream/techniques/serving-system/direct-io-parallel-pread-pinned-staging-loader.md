---
id: direct-io-parallel-pread-pinned-staging-loader
name: O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)
category: serving-system
secondary_categories:
  - offload-memory
summary: Load weights with many parallel pread calls (O_DIRECT when the model is bigger than free
  RAM) straight into pinned staging buffers that the GPU copy engine drains asynchronously, instead
  of copying out of an mmap through page faults; dsx halved expert load on a 157 GB-RAM MI325X host
  (130 -> 67 s for 236 GB) and filled a 107.6 GB RAM arena in ~31 s vs 65-106 s, and pocket-engine
  brought a 27B Q4_K_M from 24.7 to 1.9 s out of page cache.
hardware:
  - AMD Instinct MI325X (gfx942) host with 157 GB RAM
  - 2x RTX 3090 + i7-12700K with 128 GB DDR4 (the test machine)
  - RTX 5090
  - H100
  - H200
  - B200
hardware_features:
  - O_DIRECT reads (4 KiB alignment)
  - pinned (page-locked) host memory
  - async H2D copy engine
  - NVMe
  - Linux page cache bypass
model_features:
  - MoE routed experts far larger than host RAM
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: host RAM
related:
  - hugepage-pinned-host-arena
  - evict-model-file-page-cache-before-arena
  - odirect-disk-overflow-hydration-buffer
  - overlap-engine-start-with-download
  - tokenizer-build-concurrent-with-load
  - background-page-cache-prewarm-mmapped-tables
  - mincore-residency-adaptive-stager-threads
  - cache-postprocessed-weights-across-loads
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "MI325X, 157 GB RAM < 236 GB experts: experts 130 -> 67 s, startup to listening 147 -> 82 s"
  - project: dsx
    status: default
    date: 2026-10-22
    result: "the test machine: 107.6 GB arena fill in ~31 s vs 65-106 s through the mmap; 0 of 12,603
      experts differ"
  - project: dsx
    status: superseded
    date: 2026-10-18
    result: "MI325X: single-threaded faulting ~0.8 GB/s -> parallel ~2.4 GB/s; 270.8 GB on device in
      159.8-165.5 s"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "RTX 5090 from page cache: Qwen3.5-9B bf16 8.8 -> 1.8 s, Qwen3.8-27B Q4_K_M 24.7 -> 1.9 s;
      launch-to-serving 2-5 s vs vLLM 61-170 s"
lineage:
  origin: Original to the project's engines (dsx and pocket-engine sessions with Claude); the dsx
    commits and the pocket-engine commit cite no outside source. O_DIRECT and pinned staging are
    standard Linux and CUDA facilities.
  credit:
    - the project team
    - Claude (dsx and pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

The simple way to load weights is to mmap the file and copy tensors out of the mapping (often into a Vec, then a
synchronous pageable copy to the GPU). That path is bounded by page faults, by the kernel's page-cache locks when many
threads fault at once, and, when the model is larger than free RAM, by the kernel reclaiming cache pages while the
loader also needs RAM. This technique replaces it: read the bytes with explicit `pread` calls on many threads, straight
into pinned buffers, and let the GPU's copy engine drain those buffers asynchronously while the next ones fill. When
the weights do not fit in RAM, open the files with `O_DIRECT` so the page cache is bypassed entirely.

## How it works

**pocket-engine (fits in page cache).** Headers are parsed once. A tensor is a `Bytes::File {file, offset, len}`
range, not a copy. `Gpu::begin_uploads` allocates a ring of 4 pinned 64 MB staging buffers, each with a CUDA event.
`Gpu::put` walks a tensor in 64 MB chunks: wait on the next buffer's event (its previous copy is done), fill it with
`read_parallel` (several threads `pread` disjoint parts of the chunk), issue `cuMemcpyHtoDAsync` on the one loader
stream, record the event, advance. Reading the next chunk overlaps the copy of the previous ones, and the host never
waits for the GPU except when the ring wraps. GGUF blocks that need padding for aligned wide loads are repacked on the
GPU by a kernel reading from device scratch, so the CPU never touches the data. Startup logs where its time goes.

**dsx arena fill (the test machine, model bigger than free RAM).** dsx keeps routed experts in a large pinned host arena. Copying
107.6 GB out of the mmap faulted through a page cache that had to be reclaimed while the arena filled most of the
server's memory cgroup. `DirectReader` opens every GGUF shard with `O_DIRECT` (flag `0o40000` on x86-64 Linux), maps
each requested slice of the mmap back to (file, offset), widens it to 4 KiB boundaries, reads it into a per-thread
4 KiB-aligned bounce buffer (`AlignedBuf`, sized to the largest expert matrix plus two pages), and copies the wanted
bytes into the arena slot. Experts are read with rayon on 16 threads. If `O_DIRECT` fails (a file system without it), it
falls back to the mmap copy. `DSX_ARENA_VERIFY=1` compares every arena byte with the file.

**dsx AMD (MI325X host with 157 GB RAM, 236 GB of experts).** `Ck::read` reads a tensor from its shard with
`O_DIRECT`: align the start down and the end up to 4 KiB, allocate an aligned buffer, `read_at` in a loop (the last
read may come up short at end of file). Each layer's expert tensors go into one pinned per-layer staging buffer, then
one host-to-device DMA per layer.

**Earlier dsx AMD loader (2026-10-18).** Before O_DIRECT, the first fix was parallelism: per-layer tensor preparation
on rayon workers (`RAYON_NUM_THREADS=20`) with async uploads, replacing a single-threaded page-fault loader.

## Why it fits the hardware and the model

MoE checkpoints like DeepSeek-V4.1-Flash put hundreds of GB in routed experts, often more than host RAM. The page cache
then cannot hold the file, so every mapped page is faulted in, used once, and reclaimed under pressure, and with 20
threads the kernel's page-cache spinlocks dominate. `O_DIRECT` skips that machinery and lets NVMe stream at its rate
(dsx measured 5.9 GB/s on the test machine's NVMe for expert-sized pieces vs 3.9-4.6 GB/s through the mmap). For small models that
do fit in page cache (pocket-engine's Qwen sizes), the win comes from removing the extra host copy, the per-tensor
header parse and the synchronous pageable copy, and from overlapping reads with DMA.

## Results

| project | conditions | before -> after |
|---|---|---|
| dsx AMD | MI325X, 157 GB host RAM, 236 GB experts | experts 130 -> 67 s; startup to listening 147 -> 82 s; copy test after load: similarity 0.9999, 301 tok/s |
| dsx arena | the test machine (2x RTX 3090, 128 GB DDR4), 107.6 GB of experts into the RAM arena | 65-106 s through the mmap -> ~31 s with O_DIRECT; 0 of 12,603 experts differ |
| dsx AMD, earlier | MI325X, FP8 checkpoint | single-threaded faulting ~0.8 GB/s (a first load stalled after layer 23) -> rayon parallel ~2.4 GB/s; 270.8 GB on device in 159.8 s and 165.5 s |
| pocket-engine | RTX 5090, from page cache | Qwen3.5-9B bf16 8.8 -> 1.8 s; Qwen3.8-27B Q4_K_M 24.7 -> 1.9 s; old loader ran at 2 GB/s; mmap reads about 5x slower than the new path |
| pocket-engine | overall | launch-to-serving 2-5 s vs vLLM 61-170 s (bring-up session); a later summary in the same session gives 2-6 s vs vLLM's 60-180 s |

The arena commit's code comment also records the mmap copy at about 1 GB/s inside the cgroup (107 GB in 76-121 s);
the commit message says 65-106 s. Both describe the same slow path.

## Tradeoffs and pitfalls

- Pinned staging alone did nothing on the AMD host; the page-cache spinlocks were the problem (67% of samples with 20
  faulting threads). Profile before assuming the copy is the bottleneck.
- `O_DIRECT` needs aligned offsets, lengths and destination buffers (4 KiB here); read the widened range into a bounce
  buffer and copy out the wanted bytes, or align the file layout so tensors start on 4 KiB boundaries.
- Keep a fallback to the mmap path for file systems that refuse `O_DIRECT`.
- Pinned memory is a limited resource; a small ring (4 x 64 MB) is enough because the copy engine drains it fast.
- Benchmarks taken while other processes hold the page cache hit disk and look like regressions: in pocket-engine only
  12 of 18 GB of the 9B was cached during one run.
- Cold disk still bounds the page-cache path; these numbers are warm-cache numbers for pocket-engine.
- Verify the loaded bytes once (`DSX_ARENA_VERIFY=1`, pocket-engine's `quant_check` over the GPU repack: all 15 formats
  exact).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Evict model-file page cache before allocating the pinned arena](<../offload-memory/evict-model-file-page-cache-before-arena.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<./odirect-disk-overflow-hydration-buffer.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Stager thread profile chosen by mincore page-cache residency](<../offload-memory/mincore-residency-adaptive-stager-threads.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)

<!-- END GENERATED REFERENCES -->
