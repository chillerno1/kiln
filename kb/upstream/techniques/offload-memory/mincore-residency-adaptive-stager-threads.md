---
id: mincore-residency-adaptive-stager-threads
name: Stager thread profile chosen by mincore page-cache residency
category: offload-memory
secondary_categories:
  - serving-system
  - hardware-os
summary: When an engine copies experts out of a GGUF read in place, check with mincore at the first
  prompt whether the file's pages are already in the page cache, and use a small thread profile (4
  threads) for cached pages or a wide one (32 threads, 128-deep ring) for SSD reads; the wrong
  profile cost Strata 57 vs 350-410 tok/s on a 124K-token prompt.
hardware:
  - NVMe SSD hosts
  - big-RAM Linux boxes
hardware_features:
  - mincore(2) page residency query
  - Linux page cache
  - NVMe queue depth
model_features:
  - MoE experts read from GGUF files in place (no separate arena copy)
models:
  - Qwen3.8-Flash-Next (Q8 GGUF)
bottleneck: other
related:
  - low-ram-expert-modes-resident-complement
  - nvme-expert-tier-batched-reads-prefetch
  - direct-io-parallel-pread-pinned-staging-loader
  - background-page-cache-prewarm-mmapped-tables
  - readahead-tuning-for-mapped-weights
  - filesystem-choice-for-random-preads
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "big-RAM box, 124K-token Q8 prompt: 57 -> 350-410 tok/s with the 4-thread RAM profile
      instead of the 32-thread SSD profile (#1353)"
lineage:
  origin: "Strata (Niko1221 / @coldniko and Strata contributors, MIT); the measurement is Strata's #1353."
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Strata can serve experts straight out of the GGUF files ("read in place"), copying each needed expert blob into a
staging buffer for upload or CPU compute. The right I/O concurrency depends on where the bytes are. Pages already in
the page cache are memory copies: a few threads saturate DRAM, and more threads only add contention and scheduling
cost. Pages on an NVMe drive need many requests in flight to reach the drive's throughput. Strata picks a profile at
the first prompt by asking the kernel which tier the file is in.

## How it works

At the first prompt the stager calls `mincore(addr, len, vec)` on the mapped GGUF expert ranges. `mincore` fills one
byte per page with bit 0 set if that page is resident in the page cache. From the result Strata picks one of two
profiles:

| Profile | When | Threads | Ring depth |
|---|---|---:|---:|
| RAM | pages resident in page cache | 4 | (default) |
| SSD | pages not resident | 32 | 128 |

`STRATA_STAGER_SSD=1` or `=0` forces a profile, and `STRATA_STAGER_THREADS` overrides the thread count either way.
DETAILS.md lists the switch for Linux. The
docs do not say what fraction of resident pages selects the RAM profile, or whether the check is repeated later; the
code was not read for this page.

A related switch, `STRATA_STAGER_SLEEP=1`, makes the prompt-staging threads sleep while waiting on Windows too (they
sleep on Linux and spin on Windows by default, which is a little faster); `=0` forces spinning on Linux. Strata
suggests it when sharing the machine matters more than speed.

## Why it fits the hardware and the model

Hosts that can hold the whole GGUF in RAM, after a first pass or a pre-warm, turn expert reads into memcpy, while
smaller hosts read from NVMe at queue depth. One fixed thread count is wrong for one of the two. `mincore` is a cheap,
read-only syscall, so the choice costs nothing measurable at the first prompt.

## Results

| Setting | Conditions | Result |
|---|---|---|
| 4-thread RAM profile vs 32-thread SSD profile | big-RAM box, 124K-token Q8 prompt (Strata #1353) | 57 -> 350-410 tok/s prompt processing |
| `STRATA_STAGER_SLEEP=1` | Ryzen 9 7940HS laptop, RTX 4070, IQ3_S, 64K (issue #1101) | prompts of 5,914 and 22,305 tokens read 5-6% slower; whole-machine CPU use 77-90% -> 21-25% |
| spinning (default on Windows) | RTX 5070, 8K Q2_0 prompt | 1.2% faster than sleeping |

## Tradeoffs and pitfalls

- A 32-thread, 128-deep profile on page-cache-resident data was the slow case: a 6-7x prompt slowdown on a big-RAM box.
  Do not size I/O concurrency for the SSD when the data is in RAM.
- Residency can change after the check (the page cache can be evicted under pressure, or warmed by a first pass), so a
  one-time check can go stale. Force the profile with `STRATA_STAGER_SSD` when you know the tier.
- Spinning wait threads buy a few percent of prompt speed for most of a laptop's CPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Low-RAM expert modes: mmap, resident complement, ranked RAM budget](<./low-ram-expert-modes-resident-complement.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<./nvme-expert-tier-batched-reads-prefetch.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<../serving-system/direct-io-parallel-pread-pinned-staging-loader.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Put randomly-read embedding tables on ext4/ntfs3 NVMe, not exFAT](<../hardware-os/filesystem-choice-for-random-preads.md>)

<!-- END GENERATED REFERENCES -->
