---
id: filesystem-choice-for-random-preads
name: Put randomly-read embedding tables on ext4/ntfs3 NVMe, not exFAT
category: hardware-os
secondary_categories:
  - model-specific
  - offload-memory
summary: exFAT serialized the Engram table's random 256-byte preads (~13K reads/s measured, 5-10 ms
  per decoded token) while the same reads on an ext4 or ntfs3 NVMe ran ~290K reads/s, so copy only
  the four randomly-read Engram tensors (~202 GB) into one safetensors file on a filesystem that
  parallelizes reads.
hardware:
  - NVMe SSDs on the test machine (exFAT 'NVME1TB' volume vs ext4 / ntfs3 volumes)
hardware_features:
  - filesystem random-read concurrency (pread from many threads)
model_features:
  - Engram hashed n-gram embedding tables (~48 random rows per decoded token)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - readahead-tuning-for-mapped-weights
  - ngram-embedding-table-off-gpu-async-row-gather
  - ngram-table-paged-from-ssd
  - persistent-pinned-engram-gather-threads
  - background-page-cache-prewarm-mmapped-tables
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Random Engram row reads 13K -> 290K reads/s; ~5-10 ms per decoded token saved
lineage:
  origin: "Xolotl / Strata-DSV4.1 tooling by Excidos (GitHub Indras-Mirror):
    tools/v41/extract_engram.py was added in Xolotl the tested revision (2026-10-11), and its
    docstring carries the exFAT vs ext4/ntfs3 measurement. the project's the test machine tooling
    copied it unchanged into [local path]"
  credit:
    - Excidos / Indras-Mirror (Xolotl, Strata-DSV4.1)
    - Niko1221 and Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/Indras-Mirror/Xolotl
---

## What it does

DeepSeek-V4.1-Flash has Engram layers: hashed n-gram lookup tables far too large for VRAM (the embed weights and
scales together are about 202 GB). Every decoded token reads about 48 scattered rows of about 256 bytes each. On
the test machine these tables first lived on an external-style exFAT volume, and the reads crawled. exFAT serializes concurrent
random preads, so many reader threads get no more throughput than one. The fix is to move just the Engram tensors to
a volume formatted ext4 (or ntfs3, Linux's in-kernel NTFS driver) on NVMe, where the same random reads run in
parallel.

## How it works

`extract_engram.py SRC_DIR [SRC_DIR2 ...] DST_DIR`:

1. finds `layers.<L>.engram.embed.weight` and `.scale` for every Engram layer in the Hugging Face safetensors shards
   (only these four tensors are read at run time, per `ds41_engram.cpp Ds41Engram::open` in the Xolotl engine);
2. checks free space on the destination first;
3. streams them with 64 MiB buffers into one new `engram.safetensors` plus a `model.safetensors.index.json` that maps
   the tensor names to it;
4. verifies each tensor's size and, with `--verify N` (default 2000), N random rows against the source;
5. writes to `DST_DIR/engram.safetensors.partial` and renames on completion, so it is safe to re-run.

A second mode, `--to layers.1=DIR_A --to layers.14=DIR_B`, writes one file per layer onto different drives, which
spreads the random reads over more devices. The engine is then pointed at the result with `--engram DST_DIR`.

## Why it fits the hardware and the model

The access pattern is the worst case for a simple filesystem: small, random, latency-bound reads issued from many
threads. NVMe drives deliver hundreds of thousands of such reads per second only when the filesystem lets many be in
flight at once. exFAT (common on drives formatted for portability) did not on the test machine: about 13K reads/s, which at ~48
rows per token is 5-10 ms of each token. ext4 and ntfs3 on NVMe ran the same pattern at about 290K reads/s.

Once the Engram table is cached in RAM (the later dsx design keeps it in host memory or page cache), the filesystem
matters only for cold reads and prefill. It still matters for first-touch latency and any table larger than free RAM.

## Results

| Volume | Random 256-byte pread rate | Per-token cost (48 rows) |
|---|---|---|
| exFAT ("NVME1TB") | ~13K reads/s | ~5-10 ms |
| ext4 / ntfs3 NVMe | ~290K reads/s | well under 1 ms |

These numbers are the script author's measurement on the test machine, recorded in its docstring; they were not re-run separately
for this page.

## Tradeoffs and pitfalls

- Costs ~202 GB of extra disk for the copy.
- exFAT is the default on many external drives; check `findmnt` before blaming the engine for slow Engram reads.
- Moving the table also changes page-cache behavior; pair it with the right `madvise` hint for random access (see the
  readahead page), or the kernel will read ahead around every row.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/indras-mirror/xolotl>) — [Citation 1](<https://github.com/Indras-Mirror/Strata-DSV4.1>), [Citation 2](<https://github.com/Indras-Mirror/Xolotl>)

## Related techniques

- [Match kernel readahead to the access pattern of mapped weight files](<./readahead-tuning-for-mapped-weights.md>)
- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [N-gram / Engram table left on SSD and read row by row](<../offload-memory/ngram-table-paged-from-ssd.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)

<!-- END GENERATED REFERENCES -->
