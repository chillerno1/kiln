---
id: hicache-writeback-copy-batching
name: "Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens"
category: kv-cache
secondary_categories:
  - offload-memory
  - serving-system
summary: When SGLang's HiCache copies each prefill chunk's KV to the pinned host pool, issue one
  cudaMemcpyAsync per run of consecutive host pages instead of one per one-token page, and stage
  write-back through chunks of at least 2,048 tokens instead of 64 pages; together these took a
  16K-token chunk's write-back from ~202 ms to under 7 ms of GPU time with identical bytes, while
  every alternative write policy and host layout lost or was neutral.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
  - PCIe Gen5 DMA to pinned host memory
hardware_features:
  - copy engines (cudaMemcpyAsync DtoH)
  - pinned host memory
  - PCIe DMA
model_features:
  - KV page size 1 token
  - three KV pools per token (full 16 x 128 B, SWA 46 x 128 B, drafter 5 x 256 B, K and V)
  - ~92% prefix-cache hit multi-turn agent conversations
  - 74K-token first turns
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - hicache-host-kv-pool-sizing
  - stock-serving-bottleneck-profile
  - stream-ordered-pinned-ring-uploads
  - multi-session-prefix-cache-host-parking
  - aa-calibrated-keep-rule
  - judge-contract-model
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "1xH200, one rank's 16,384-token chunk: 201.8 -> 15.2 ms (coalesce); then GPU 16.7 -> 6.7 ms
      and scheduler issue 13.2 -> 1.3 ms (2,048-token staging). 8xH200: 1.130 / 1.125 at 16/32 users
      alone; in stack-bh (official 1.626x) and speed3 (official 2.569x)"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: write_through_selective -64.0% lane score; direct IO page_first_direct -100%; page_head
      -21.4%; write_back on stack-bhs -3.8%; layer_first +1.4% but 32u cycle +0.23 ms; dedupe +1.9%
      but cycle +0.18 ms; mapped-write gather made a concurrent GEMM 3.3x slower
lineage:
  origin: "Original to the project's Muse serving team: Dev D found the per-page copy loop in a stock
    serving trace and wrote the coalescing patch; Dev B found the 64-token staging chunk and widened
    it. HiCache itself is SGLang's."
  credit:
    - "Muse serving team (Dev D: coalesced copies; Dev B: 2,048-token staging; Dev C: assembly)"
    - SGLang HiCache authors
  confidence: high
  source_urls:
    - https://docs.sglang.io/advanced_features/hicache_design
---

## What it does

With `--enable-hierarchical-cache` and the default `write_through` policy, SGLang copies every prefill chunk's KV
from the GPU pools to the pinned host pool after the forward, so evicted prefixes can come back from host RAM. On
Muse Spark the KV page is one token and each token has three pools (full attention, SWA, drafter) with K and V, so
a 16,384-token chunk is 302 MB written as tens of thousands of tiny copies. Each tiny copy costs about 2 us whatever
its size, and the scheduler's next step waits for them. The write-back sat on the prefill critical path at about 15%
of each chunk.

Two patches fixed it without changing a byte of what lands in host memory: coalesce runs of consecutive host pages
into one copy, and stage write-back in chunks of at least 2,048 tokens.

## How it works

**What stock does.** The staged write-back gathers 64 pages at a time into a contiguous device staging buffer, then
copies them to pinned host memory. `copy_page_first_pages_fallback` issues one `cudaMemcpyAsync` per page per
tensor: for a 16,384-token chunk, 98,304 device-to-host copies of 1,280, 2,048 and 5,888 bytes. SGLang's batched
copy API is not used because a page is below its 128 KiB threshold.

**Patch 1, coalesce (Dev D, `devd-hicache.diff`).** The staging source is contiguous. If the destination host pages
of a run are consecutive (`dst_idx[i] == dst_idx[i-1] + page_size`), they are contiguous in host memory too, so the
whole run is one copy:

```cpp
int64_t run_begin = 0;
while (run_begin < num_pages) {
  int64_t run_end = run_begin + 1;
  while (run_end < num_pages &&
         dst_indices_ptr[run_end * page_size] == dst_indices_ptr[(run_end - 1) * page_size] + page_size)
    ++run_end;
  cudaMemcpyAsync(dst + dst_indices_ptr[run_begin * page_size] * stride,
                  src + run_begin * page_bytes,
                  (run_end - run_begin) * page_bytes, cudaMemcpyDeviceToHost, stream);
  run_begin = run_end;
}
```

Scattered pages still get one copy each, as in stock. The host pool hands out `free_slots[:n]` from a list that
starts as `arange`, and freed slots come back as the runs they were allocated in, so in practice a chunk's pages are
consecutive or a few long runs. It applies to every caller (MHA, MLA and page-unified write-back).

**Patch 2, staging chunk >= 2,048 tokens (Dev B, `bd6a58c0`).** Even coalesced, page size 1 with
`_WRITE_BACK_STAGING_PAGE_CHUNK = 64` pages makes each staging chunk 64 tokens, so a 16K chunk still ran 768
relayout kernels and 1,536 DtoH copies of 80-370 KB at only 18-25 GB/s, and the Python scheduler spent 13 ms issuing
them. Dev B's `write_back_staging_page_chunk(page_size)` in `pool_host/base.py` returns
`max(64 pages, 2,048 tokens)`, used by the MHA staging (`pool_host/mha.py`) and its pre-sizing in
`kv_cache_builder.py`. Pools with 64-token pages keep stock's 64 pages. It costs +36 MB of staging per GPU at Muse's
shapes, allocated before KV sizing (the KV pool shrinks by ~0.03%).

## Why it fits the hardware and the model

DMA copies over PCIe reach tens of GB/s only when each copy is large; at a few KB each, the per-copy driver and
launch cost dominates. Page size 1 (chosen for fine-grained prefix sharing) is the worst case for a page-at-a-time
copy loop. Both patches keep the transfer on the copy engines, so no SMs are taken from the overlapping next-chunk
kernels. That is why the mapped-write gather kernel, which was fastest in isolation, was killed: it ran on SMs and
slowed a concurrent GEMM 3.3x.

## Results

Coalescing, 1xH200, unprofiled, SGLang's own `transfer_hicache_all_layer_staged_lf_pf` on one rank's serving shapes
for a 16,384-token chunk, median of 5:

| Host page layout | Stock | Coalesced |
|---|---:|---:|
| consecutive pages | 201.8 ms | 15.2 ms |
| runs of 512 pages | 201.7 ms | 15.1 ms |
| shuffled pages (worst case) | 221.4 ms | 220.4 ms |

On 8xH200 (Modal run 4, diagnostic variant) devd-hicache alone scored 1.130 at 16 users and 1.125 at 32 against
same-container stock; first-turn TTFT p90 went 110 -> 94 s and 209 -> 174 s, later-turn p90 0.70 -> 0.63 s and
3.09 -> 2.90 s. Combined with Dev B's grouped W4A16 experts as stack-bh it scored 1.626x official on Nov 12.

Staging chunk size (Dev B kill test, H200:1, same function and shapes, per 16K chunk):

| Arm | GPU ms | Host ms to issue | GB/s | Concurrent 16K x 4K x 4K GEMM |
|---|---:|---:|---:|---|
| 64 tokens (stock) | 16.7-16.8 | 13.2 | 18 | +0.4% |
| 1,024 tokens | 7.1-7.4 | 1.7 | 41-43 | noise |
| 2,048 tokens (kept) | 6.5-6.9 | 1.3 | 43.5-46 | noise |
| 4,096 tokens | 6.5-6.8 | 1.1 | 44-46 | noise |
| mapped-write gather kernel | 6.1-6.2 | 0.07 | 49-50 | +225% (3.3x), killed |

The 2,048-token staging was kept in stack-speed1 and speed3 (official 2.569x).

Rejected alternatives (8xH200 lane screens; "lane score" is the team's quick relative score, cycle deltas at 1/32
users):

| Variant | Result |
|---|---|
| `--hicache-write-policy write_through_selective` | -64.0%, 32-user speed -87% |
| `--hicache-io-backend direct` + `--hicache-mem-layout page_first_direct` | -100%, 32-user speed -93% |
| `--hicache-mem-layout page_head` | -21.4% |
| `--hicache-mem-layout layer_first` | +1.4%, but 32-user cycle +0.23 ms; not kept |
| `write_back` policy on stack-bhs | -3.8%, 32-user cycle +2.47 ms |
| stock `write_back` (quick score) | +10.3%, but 32-user cycles +2.60 ms; inconclusive without the full run |
| dedupe HiCache L2 index registrations (patch) | +1.9%, but cycle +0.18 ms; rejected |

## Tradeoffs and pitfalls

- Coalescing only helps when host pages come out in runs. A fragmented host pool (shuffled pages) gets nothing; the
  follow-up for that case would be the batched copy API for scattered pages, which stock skips below 128 KiB.
- Dev B checked that the time was not host-pool fragmentation: after coalescing, every 64-token piece was already
  one contiguous run, and the remaining cost was the chunk count.
- The copies already overlap the next chunk's kernels, so Dev D argued host issue time (Python scheduler thread),
  not GPU time, was the real serving cost (run_batch CPU 114 -> 277 ms per chunk in one comparison). Measure both.
- Changing write policy or host layout was the obvious lever and every variant lost; fixing the copy granularity
  of the existing policy won. Screen against cycle time at 32 users, not only a quick score: several variants
  gained on the quick score and lost on the 32-user cycle.
- Gate every such patch on byte equality: both patches were checked page by page (every destination page equals a
  gather of the source rows; every other host page still zero), with unit tests for contiguous and fragmented
  rows and a partial last chunk.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [docs.sglang.io/advanced_features/hicache_design](<https://docs.sglang.io/advanced_features/hicache_design>)

## Related techniques

- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<../methodology/stock-serving-bottleneck-profile.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<../offload-memory/stream-ordered-pinned-ring-uploads.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [A/A-calibrated keep rule with memory-placement pads](<../methodology/aa-calibrated-keep-rule.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<../methodology/judge-contract-model.md>)

<!-- END GENERATED REFERENCES -->
