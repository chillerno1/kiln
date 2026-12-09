---
id: readahead-tuning-for-mapped-weights
name: Match kernel readahead to the access pattern of mapped weight files
category: hardware-os
secondary_categories:
  - offload-memory
  - model-specific
  - prefill-batching
summary: "Tell the kernel how each mmapped weight region is read: MADV_RANDOM on hash-indexed
  embedding tables (Engram) so each row fault reads one page instead of a readahead window, and
  MADV_SEQUENTIAL on streamed expert files so faults read a full window instead of 4 KiB once the
  kernel has given up on readahead; dsx's one-line MADV_RANDOM fix took GGUF-Engram prefill from 262
  to 289 tok/s, and Strata's opt-in MADV_SEQUENTIAL cut five follow-up turns from 65-76 s to
  23.5-28.4 s."
hardware:
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4) + i7-12700K + 128 GB DDR4-3200, NVMe (the test
    machine)
  - RX 6900 XT 16 GB + Ryzen 9 9950X + 32 GB RAM, two NVMe SSDs in RAID0 (Strata author's PC)
hardware_features:
  - Linux page-cache readahead on mmap page faults
  - madvise(MADV_RANDOM / MADV_SEQUENTIAL), posix_fadvise
model_features:
  - Engram hashed n-gram tables (~48 random ~256-264-byte rows per table per token)
  - MoE expert weights streamed from mapped files
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next (Strata; agentionai Gyro-M GGUF quant in the readahead test)
bottleneck: other
related:
  - filesystem-choice-for-random-preads
  - ngram-embedding-table-quantization
  - engram-prefill-chunk-dedup-and-prefetch
  - background-page-cache-prewarm-mmapped-tables
  - ngram-table-paged-from-ssd
  - nvme-expert-tier-batched-reads-prefetch
  - mincore-residency-adaptive-stager-threads
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: Prefill gather of a 3000-token prompt's 28K distinct rows per layer 600-700 ms (Q6_K, IQ4_NL
      GGUF Engram) -> 110-127 ms (FP8 safetensors 220-240 ms); prefill 262 -> 289 tok/s (FP8 path
      282), 2x RTX 3090, dsx-ud; DSX Dev 3's repeat runs on ~3K prompts gave 261-263 -> 287-289
      tok/s
  - project: other:strata
    status: opt-in
    date: unknown
    result: "RX 6900 XT, 29.9 GiB experts.bin on RAID0, cold page cache: five follow-up turns 65.2 /
      76.2 s -> 23.5-28.4 s; major faults per turn 15,000-1,350,000 -> 73,000-115,000; 800-token
      answer at 24K 32.8 / 43.9 -> 42.0-52.2 tok/s"
lineage:
  origin: madvise hints are standard Linux. Applying MADV_RANDOM to the GGUF Engram table is dsx's own
    fix (the FP8 safetensors path already had it; the GGUF path had lost it). MADV_SEQUENTIAL on
    mapped experts is from Strata, Niko1221's third-party MIT engine.
  credit:
    - the project team
    - DSX Dev 3 session
    - Niko1221 (@coldniko) and Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

When an engine reads weights through `mmap`, every first touch of a page is a page fault, and the kernel decides how
much to read from disk for that fault. By default it guesses: it reads ahead a window around the fault, and it shrinks
or abandons readahead when the guesses stop paying. Both guesses go wrong for inference weights, in opposite
directions:

- A hash-indexed embedding table (DeepSeek-V4.1's Engram) is read in tiny scattered rows. Default readahead turns each
  ~256-byte row into a 128 KB or larger read, multiplies disk traffic, and floods the page cache with neighbors that
  will not be used. `madvise(MADV_RANDOM)` disables readahead for that mapping.
- Expert files streamed through a mapping much larger than RAM confuse the readahead heuristic into stopping; then each
  fault reads one 4 KiB page and a prompt waits on hundreds of thousands of small reads. `madvise(MADV_SEQUENTIAL)`
  forces window-sized reads.

The fix in both cases is one `madvise` call per mapping, chosen by access pattern.

## How it works

**dsx, random rows.** dsx's FP8 safetensors loader already marked the Engram table `MADV_RANDOM`. When the table moved
into the GGUF (quantized to Q6_K or IQ4_NL, including Unsloth's IQ4_NL), the GGUF path did not, and any GGUF-hosted
Engram table prefilled about 7% slower than FP8. the tested revision / [revision omitted] adds `Gguf::advise_random(&TensorInfo)` in
`core/src/gguf.rs` (8 lines): it rounds the tensor's start offset down to a 4096-byte page and calls memmap2's
`advise_range(Advice::Random, start, offset + bytes - start)` on that shard's mapping; `core/src/model.rs` calls it on
the `per_layer_token_embd` (Engram) tensor after its shape check. The code comment gives the cause: with readahead,
each 210-byte Q6_K row fault read about 3x longer than an FP8 row from the safetensors shards.

**Strata, sequential experts.** With `STRATA_EXPERTS_SEQ_READAHEAD=1`, Strata marks the mapped expert files
(`experts.bin`, or GGUF shards read in place) `MADV_SEQUENTIAL` when it maps them, on Linux. Strata separately issues
`madvise` and `posix_fadvise(WILLNEED)` in 128 KiB steps for weights and MTP draft files at startup
(`STRATA_READ_AHEAD=0` turns that off), which matters on slow drives.

## Why it fits the hardware and the model

Engram's access pattern is fixed by the model: about 48 rows per table per token, chosen by hashing n-grams, so there
is no locality to exploit and readahead is pure waste. Prefill makes it worse, because a 3000-token prompt touches
about 28K distinct rows per layer at once.

Expert streaming is the opposite: each expert is a contiguous block read start to finish, and an MoE model's
non-resident experts can be many times larger than the page cache (29.9 GiB of experts against 32 GB of RAM on the
Strata test box). That is exactly the regime where the kernel's adaptive readahead backs off.

## Results

| Project | Conditions | Before | After |
|---|---|---|---|
| dsx MADV_RANDOM | the test machine 2x RTX 3090, dsx-ud, 3000-token prompt, Engram from GGUF (Q6_K / IQ4_NL) | row gather 600-700 ms per layer; prefill 262 tok/s | 110-127 ms; prefill 289 tok/s (FP8 path: 220-240 ms, 282 tok/s) |
| Strata MADV_SEQUENTIAL | RX 6900 XT 16 GB, 9950X, 32 GB RAM, Gyro-M (29.9 GiB experts.bin) on 2x NVMe RAID0, Linux 7.2, --adapt-swaps 0, cold cache; 2 runs without, 4 with | five follow-up turns 65.2 / 76.2 s | 23.5-28.4 s |
| | same | one follow-up turn 5.7-28.6 s | 4.4-6.3 s |
| | same | major faults per turn 15,000-1,350,000 | 73,000-115,000 |
| | same | 20K-token first prompt 31.0 / 31.9 s | 23.9-32.4 s |
| | same | 800-token answer at 24K context 32.8 / 43.9 tok/s | 42.0-52.2 tok/s |

Strata's doc notes that without the variable a turn took about 6 s while the kernel kept reading ahead (about 15,000
faults) and 15-29 s once it stopped (0.5-1.35 million faults). The answers were identical with and without.

## Tradeoffs and pitfalls

- The hint belongs to the mapping, so it is easy to lose when a file format or loader changes. dsx's safetensors path
  had it and the new GGUF path did not; the regression showed only as a 7% prefill gap. Re-check every mapped
  random-access tensor after a loader change.
- `madvise` ranges must start on a page boundary; round the tensor's start down (the kernel rounds the length up).
- `MADV_SEQUENTIAL` also lets the kernel drop pages behind the read sooner; for experts that will be reused soon from
  page cache this can cost re-reads. Strata keeps it opt-in.
- Engram tables on exFAT see a different bottleneck (serialized preads) that no hint fixes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Put randomly-read embedding tables on ext4/ntfs3 NVMe, not exFAT](<./filesystem-choice-for-random-preads.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [N-gram / Engram table left on SSD and read row by row](<../offload-memory/ngram-table-paged-from-ssd.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<../offload-memory/nvme-expert-tier-batched-reads-prefetch.md>)
- [Stager thread profile chosen by mincore page-cache residency](<../offload-memory/mincore-residency-adaptive-stager-threads.md>)

<!-- END GENERATED REFERENCES -->
