---
id: ngram-table-paged-from-ssd
name: N-gram / Engram table left on SSD and read row by row
category: offload-memory
secondary_categories:
  - model-specific
summary: A lookup-only n-gram embedding table (DeepSeek V4.1's Engram, Qwen3.8-Flash-Next's PLE) is
  touched a few rows per token, so it can stay on NVMe and be read lazily, through mmap and the page
  cache or with unbuffered direct I/O, with a startup rows/s probe and a switch to RAM when RAM
  covers model + table + headroom.
hardware:
  - 128 GB RAM PCs with NVMe
  - 2x RTX 3090 (sm_86) on the test machine
  - MI325X box with NVMe scratch
  - RTX PRO 5000 Blackwell (Strata measurement)
hardware_features:
  - mmap and the OS page cache
  - O_DIRECT unbuffered reads
  - NVMe random 4 KiB reads
model_features:
  - Engram n-gram embedding table (DeepSeek V4.1, 196B params, 2 x 384M rows)
  - PLE n-gram table (Qwen3.8-Flash-Next, 28.8 GB IQ4_NL in Strata's GGUF)
  - rows depend only on token ids
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: host RAM
related:
  - ngram-embedding-table-off-gpu-async-row-gather
  - engram-prefill-chunk-dedup-and-prefetch
  - persistent-pinned-engram-gather-threads
  - background-page-cache-prewarm-mmapped-tables
  - filesystem-choice-for-random-preads
  - readahead-tuning-for-mapped-weights
  - ngram-embedding-table-quantization
  - llama-cpp-tensor-override-expert-offload
projects:
  - project: dsx
    status: default
    date: 2026-10-26
    result: "8K prefill, 2x RTX 3090, T16 v1 GGUF, page cache dropped (cold): 793.1 -> 866.2 tok/s with
      the Engram row prefetch on a code prompt, 917.1 -> 953.3 on a repetitive fixture"
  - project: other:strata
    status: default
    date: unknown
    result: "alesha-pro (4x RTX 3090): direct reads from NVMe save 27 GiB of RAM for a 3% prefill cost"
lineage:
  origin: "For DeepSeek V4.1's Engram, llama.cpp PR #30817 (Unsloth) and Unsloth's DeepSeek-V4.1-Flash
    guide run the table from disk with --load-mode mmap --lazy-mode on and -ot
    per_layer_token_embd.weight=CPU. Strata (Niko1221) reads its PLE table with unbuffered direct
    I/O by default. dsx's mmap Engram and its prefill row prefetch are the project's; the prefetch
    idea came from Project Maya's V4.1 prefill notes."
  credit:
    - Unsloth (@danielhanchen)
    - ggml-org (llama.cpp)
    - Niko1221 (@coldniko, Strata)
    - alesha-pro (@superalesha)
    - Peasant Smith (Project Maya)
    - the project team (dsx)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/ggml-org/llama.cpp/pull/30817
    - https://github.com/mw00/project-maya
    - https://unsloth.ai/docs/models/deepseek-v4.1-flash
    - https://x.com/danielhanchen/status/2112215677214044393
---

## What it does

Some new models carry a huge embedding table indexed by hashed n-grams of the input tokens: DeepSeek V4.1's Engram
(196B parameters, 2 x 384M rows) and Qwen3.8-Flash-Next's per-layer n-gram table (PLE). The table is only read by row
lookups, a few rows per token per Engram layer, never multiplied as a whole. Its bytes per token are tiny, so it does
not need to be in VRAM, and often not even in RAM: an engine can leave it on the NVMe drive and fetch each row when a
token needs it. That frees tens to over a hundred GB of RAM for experts.

## How it works

There are three ways to read it, and the engines here use all of them.

**mmap through the page cache.** Map the table file and gather rows by pointer. The first touch of a row faults its
4 KiB page in from NVMe; repeated rows hit the page cache. Unsloth's guide for DeepSeek-V4.1-Flash in llama.cpp uses
`--load-mode mmap --lazy-mode on` with `-ot "per_layer_token_embd.weight=CPU"` (PR [#30817](<https://github.com/ggml-org/llama.cpp/pull/30817>)). In the 233 GB UD-IQ1_S
GGUF, the Engram table is 110.6 GB, and it stays on SSD, paged in row by row. dsx does the same: its FINDINGS lists the
Engram tables as "mmap lookup table on disk; selected rows gathered per token". On the MI325X port the official FP8
Engram (203 GB with E8M0 scales) does not fit in host RAM either (FINDINGS-AMD gives 157 GiB), so it sits on NVMe
scratch plus page cache, 48 rows of 264 bytes per token. Unsloth's tweet describes their llama.cpp Engram tables as
quantized (Q6_K, about MXFP8) and streamed from disk; the research sub-agent read PR [#30817](<https://github.com/ggml-org/llama.cpp/pull/30817>)'s table as lossless MXFP8.

**Unbuffered direct I/O.** Strata's default, `--ple-io direct`, reads its 28.8 GB n-gram table with O_DIRECT, a few
rows per token, past the OS cache, so the table never competes for page cache with the experts. A startup probe
measures random row reads and warns below 15K rows/s, but does not switch on its own; `STRATA_PLE_AUTO_MMAP=1` restores
an automatic switch to mmap. Strata reads the table in whatever format the GGUF holds (IQ4_NL default, Q4_0, Q5_0,
Q5_1, Q8_0, FP8 E4M3 with a scale, BF16).

**RAM when it fits.** Strata's setup (Linux, not WSL) uses `--ple-io ram` when RAM covers the model's need plus the
table plus 16 GB (93 GB for Q2_0, 107 GB for IQ3_S), and on a rotational disk whenever RAM holds the table. qfnx and q4x
on the test machine keep the table in RAM and pre-warm it (see
[background-page-cache-prewarm-mmapped-tables](background-page-cache-prewarm-mmapped-tables.md)).

**Hide the latency.** Rows depend only on token ids, so reads can start before the layer that needs them. dsx's
prefill prefetch (2026-10-26) hashes each chunk's n-grams on a helper thread at the start of the chunk and gathers both
Engram layers' rows (layer 1's first) with the same 32-thread distinct-row reader, passing them to the layer loop
through a channel; `DSX_ENGRAM_PREFETCH=0` restores the inline gather. Final logits are byte-identical. In decode, a
token's reads start the moment it is sampled and layer 1 (the first Engram layer) runs about 0.1 ms later.

## Why it fits the hardware and the model

Per token the table costs a few KB of reads (48 x 264 B for DeepSeek V4.1 FP8), which an NVMe drive serves easily
during decode if the reads overlap. The problem is prefill, where an 8K chunk needs 38K-125K distinct rows per layer,
and cold random reads cost milliseconds per layer. Deduplicating rows and prefetching per chunk covers that.
Spinning disks cannot serve the random pattern at all.

## Results

dsx, `prefill-bench`, T16 v1 GGUF, 8K tokens in one chunk, ctx 262144, 2x RTX 3090 on the test machine, page cache dropped before
each process (cold = rows from NVMe, warm = from page cache):

| Prompt | Distinct rows / layer | Base cold | Prefetch cold | Base warm | Prefetch warm |
|---|---:|---:|---:|---:|---:|
| repetitive fixture (1,586 distinct trigrams) | 38K | 917.1, 918.5 tok/s | 953.3, 954.6 tok/s | 1000.0-1002.8 | 1015.4-1016.6 |
| dsx source + docs (5,753 distinct trigrams) | 125K | 793.1, 791.3 tok/s | 866.2, 866.3 tok/s | 917.8-920.0 | 936.3-938.3 |

The inline gather cost per Engram layer was 205 ms cold / 78 ms warm on the fixture and 543 / 128 ms on the code
prompt; with prefetch the layer loop waited 0 ms for rows, leaving only 2 x 21 ms of upload on the critical path. Cold
prefetch gains were +3.9% (fixture) and +9.4% (code prompt); warm +1.5% and +2.0%. An older FINDINGS figure of about
4.4 s of Engram gather per 8K prefill predates the deduplicated reads and the IQ4_NL table; just before the prefetch
the stage cost 0.2-1.1 s.

| Strata setting | Conditions | Result |
|---|---|---|
| direct vs RAM | alesha-pro, 4x RTX 3090 | direct reads: 27 GiB less RAM, 3% slower prefill |
| `--ple-io ram` | RTX PRO 5000 Blackwell 72 GB, IQ3_S | prompts 4K -18%, 20K -9%, 98K -2% (as the doc gives it; the sign convention is not stated) |
| direct / `mmap` / RAM (`STRATA_PLE_AUTO_RAM`, default since 0.2.7 where RAM holds the table + 8 GiB) | R9700 32 GB (gfx1201), IQ3_S, engine 0.1.51, 13,207 of 24,576 expert pairs resident | 8K prompt 2,045 / 2,276 / 2,506 tok/s (RAM +22.5% over direct); 32K 2,522 vs 2,754 (+9.2%); decode unchanged, answer md5 identical; the 26.8 GiB table (320,001,536 rows of 90 B) loads in ~3 s from file cache, up to a minute cold |
| Unsloth UD-IQ1_M in llama.cpp | 128 GB RAM claim | 250 GB GGUF claimed to fit with Engram on disk; Unsloth's own table puts 1-bit at 128-145 GB, so it is tight |

## Tradeoffs and pitfalls

- Cold rows from NVMe cost milliseconds per layer in prefill. Deduplicate rows per chunk and prefetch them ahead of
  the layer; without that, dsx once measured about 4.4 s of gather per 8K prefill while both GPUs waited.
- On a rotational disk the random reads stall the engine; Strata's stall report shows `no progress for 60 s ...
  reading the prompt` with threads in state D. Use RAM mode or move the model to an SSD.
- mmap mode shares the page cache with everything else, and an eviction pass on other files must not drop the table
  if it is meant to stay warm. Direct I/O avoids that interaction but never caches repeated rows.
- Strata's startup probe only warns; slow direct reads stay slow unless `STRATA_PLE_AUTO_MMAP=1` or `--ple-io` is set.
- The filesystem matters for random preads (see
  [filesystem-choice-for-random-preads](filesystem-choice-for-random-preads.md)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [model : add DeepSeek-V4.1-Flash (deepseek41)](<https://github.com/ggml-org/llama.cpp/pull/30817>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [DeepSeek-V4.1-Flash: Run Locally Guide | Unsloth Documentation](<https://unsloth.ai/docs/models/deepseek-v4.1-flash>)
- [Post by @danielhanchen](<https://x.com/danielhanchen/status/2112215677214044393>)

## Related techniques

- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)
- [Put randomly-read embedding tables on ext4/ntfs3 NVMe, not exFAT](<../hardware-os/filesystem-choice-for-random-preads.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [Whole-layer expert offload via llama.cpp tensor overrides](<./llama-cpp-tensor-override-expert-offload.md>)

<!-- END GENERATED REFERENCES -->
