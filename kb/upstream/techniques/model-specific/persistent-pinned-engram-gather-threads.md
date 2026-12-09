---
id: persistent-pinned-engram-gather-threads
name: Persistent pinned gather threads with atomic row claiming and layer-ordered readiness
category: model-specific
secondary_categories:
  - cpu-kernels
  - offload-memory
summary: Gather each decode token's Engram rows on a few persistent threads pinned once to auxiliary
  CPUs, which claim rows by an atomic index and count finished rows per Engram layer, so layer 1
  waits only for its own 24 rows instead of for a per-token helper thread that spawned 8 more
  threads per layer.
hardware:
  - i7-12700K + 128 GB DDR4 + NVMe (the test machine, with 2x RTX 3090)
  - i7-13700 workstation
hardware_features:
  - CPU affinity (sched_setaffinity)
  - atomic fetch_add work claiming
  - spin-then-park thread wakeup
  - madvise MADV_WILLNEED
  - mincore residency check
  - pinned host staging buffer
model_features:
  - Engram hashed n-gram rows at layers 1 and 14 (24 rows x 256 per layer per token)
  - row ids computable at token start from token history
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - ngram-embedding-table-off-gpu-async-row-gather
  - ngram-table-paged-from-ssd
  - fp8-block-scaled-projection-exact-order-gemv
  - mincore-residency-adaptive-stager-threads
  - engram-prefill-chunk-dedup-and-prefetch
  - ngram-embedding-table-quantization
  - background-page-cache-prewarm-mmapped-tables
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-23
    result: "i7-13700 cached rows: layer 1 ready 17 us (p99 29 us) after token start vs 522 us (p99 2.8
      ms). the test machine decode: join wait 0.77 -> 0 ms, Engram stage 1.21 -> 0.61 ms/token with
      FP8 projections; decode 29.48 -> 29.62 tok/s (+0.49%, kill line 0.5%); parked, not default"
lineage:
  origin: Original to dsx (DSX Dev 4 agent, 2026-10-23). The commit, FINDINGS.md section 9 and the
    budget-102 lever table name no outside source; the cost it removes was found in dsx's own nsys /
    DSX_PROF profile of the per-token helper threads. Persistent worker pools with atomic work
    claiming are standard practice; the Engram-specific parts are the layer-1-first publication and
    per-layer completion counters.
  credit:
    - the project team
    - DSX Dev 4 (Claude agent session)
  confidence: high
  source_urls: []
---

## What it does

DeepSeek-V4.1-Flash's Engram layers (1 and 14) each read 24 hashed rows of 256 values per token from a table that
lives in host RAM or on NVMe (see [ngram-embedding-table-off-gpu-async-row-gather](<./ngram-embedding-table-off-gpu-async-row-gather.md>)). dsx gathers those rows on the
CPU into a pinned host buffer, and the GPU stage for layer 1 has to wait for them. The original code started a helper
thread every token, and that helper spawned 8 more pinned threads per Engram layer. Thread creation and join, not the
memory reads, dominated: on the test machine the wait before layer 1 was 0.70-0.77 ms per token.

The persistent version keeps a small pool of threads alive for the whole run, wakes them each token, and lets layer 1
proceed as soon as its own rows are copied, while layer 14's rows finish in the background behind layers 1-13.

## How it works

Implementation: `nvidia/src/engram_gather.rs` (242 lines at [revision omitted]), enabled by `DSX_ENGRAM_PERSIST=1`.

1. **Pool.** One worker per auxiliary CPU (`AUX_CPUS = [15, 17, 18, 19]` on the test machine's i7-12700K, the CPUs not used by
   the expert threads), each pinned once with `pin_to_set(&[cpu])` at startup.
2. **Publish.** At token start the main thread computes both layers' row ids from the token history (the hashes
   depend only on token ids), writes them into a shared array in layer order with layer 1 first, bumps a `generation`
   counter with Release ordering and `unpark()`s the workers.
3. **Wake.** Each idle worker spins up to 4,096 times with `spin_loop()`, then falls back to
   `park_timeout(50 ms)`. Decode steps are about 27 ms apart, so workers normally park between tokens and are woken
   by the explicit unpark.
4. **Readahead.** Before copying anything, each worker walks a static strided share of the rows (`i = w, w+nw, ...`)
   and issues `madvise(MADV_WILLNEED)` on each row's pages, so all NVMe reads for the token are queued at once. With
   `DSX_PROF`, it first calls `mincore` on the same pages and counts rows not in page cache. The residency check
   comes before the worker's own madvise, so readahead it just issued does not hide cold rows.
5. **Claim and copy.** Workers then take rows dynamically with `next.fetch_add(1, AcqRel)`, dequantize/copy row
   `(l, r)` into the output slot `(l * per + i % per) * 256` of the pinned buffer, and increment `done[l]` with Release.
   Because ids were published layer 1 first, the first 24 claims all belong to layer 1.
6. **Wait.** The layer-1 GPU stage waits only until `done[0] == 24`; layer 14's stage waits on `done[1]`.

`tests/engram_gather.rs` checks with a mmapped test table that rows land in place over 3,000 tokens and that evicted
rows count as not cached, and has an ignored timing test that compares publish-to-layer-ready latency against the old
per-token thread scheme (5 ms between tokens so the workers park as they would in real decode).

## Why it fits the hardware and the model

Engram row ids are known at the start of each token, before any layer runs, so the gather can start immediately and
overlap layer 0. Only layer 1 needs its rows early; layer 14 has 13 layers of slack. Splitting completion tracking per
layer exploits that ordering. On a desktop CPU, spawning and joining 9-17 threads per token costs hundreds of
microseconds with a long tail (p99 2.8 ms), which is a few percent of a 27-34 ms decode step. Pinning to auxiliary
cores keeps the gather away from the CPU expert threads.

The win is small when rows are already in page cache and the copy is short. It grows only when the per-token thread
overhead sits on the critical path, which on the test machine depended on whether the Engram stage was otherwise fast.

## Results

| Measurement | Before (per-token threads) | After (persistent) | Conditions |
|---|---|---|---|
| Layer 1 rows ready after token start | 522 us median, p99 2.8 ms (522-545 us, p99 2.8-5.6 ms across runs in the Dev 4 session) | 17 us median, p99 29 us (17-20 us across runs) | i7-13700, cached rows, tests/engram_gather.rs |
| Join wait before layer 1 | 0.70-0.77 ms/token | 0 | the test machine (i7-12700K, 2x 3090), decode |
| Engram stage per token | 1.21 ms (with FP8 projections, E1) | 0.61 ms | the test machine, teacher-forced `eval --decode`, 1023 steps, defer 3 |
| Decode | 29.48 tok/s (E1 only) | 29.62 tok/s (E1 + E2) | same; baseline without E1 was 28.99 |

Measured by DSX Dev 4 on 2026-10-23 between 03:00 and 03:27 PT, logs in `bench/results/2026-10-22-102/e2_102.out`.
The persistent gather alone gained 0.4-0.6%, and +0.49% on top of the FP8 projection change, against a kill line of
0.5%. It was parked: the budget-102 lever table says to re-test it only after E1 (FP8 Engram projections) ships, and
FINDINGS.md lists it under negative results. It stays available as `DSX_ENGRAM_PERSIST=1`; one harvest of the Dev 4
transcript records the `engram-fp8` branch experiment as superseded, but the flag is still in the code as opt-in.
The numbers showed the old cost was thread creation, not disk: with cached rows, the per-token threads still took
half a millisecond to deliver layer 1's rows.

## Tradeoffs and pitfalls

- When the gather cost is mostly thread lifecycle, fixing it gives a large latency drop (522 -> 17 us) but a small
  throughput gain, because the stage was only partly on the critical path. Measure the end-to-end decode tok/s before
  shipping. dsx used teacher-forced decode (same tokens in every arm), interleaved A/B, with KL checked.
- Spin-then-park matters: pure spinning burns the auxiliary cores between 27 ms steps, and pure parking adds wake
  latency. 4,096 spins before a 50 ms `park_timeout`, plus an explicit `unpark` on publish, covers both.
- Do the residency (`mincore`) probe before issuing your own `MADV_WILLNEED`, or the profile undercounts cold rows.
- Static strided shares for readahead plus a dynamic atomic index for copies: readahead wants every row queued at
  once regardless of who copies it, while copies want load balance.
- The 0.75 ms join wait was a bigger fraction of the Engram stage once FP8 projections made the rest faster (1.58 ->
  1.21 ms), which is why the two experiments were measured together.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<./ngram-embedding-table-off-gpu-async-row-gather.md>)
- [N-gram / Engram table left on SSD and read row by row](<../offload-memory/ngram-table-paged-from-ssd.md>)
- [FP8 block-scaled projection weights with an order-preserving GEMV](<../quant-weights/fp8-block-scaled-projection-exact-order-gemv.md>)
- [Stager thread profile chosen by mincore page-cache residency](<../offload-memory/mincore-residency-adaptive-stager-threads.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<./engram-prefill-chunk-dedup-and-prefetch.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<./ngram-embedding-table-quantization.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)

<!-- END GENERATED REFERENCES -->
