---
id: hicache-host-kv-pool-sizing
name: Sizing the hierarchical host KV pool to host RAM
category: kv-cache
secondary_categories:
  - offload-memory
  - serving-system
summary: Size SGLang's pinned HiCache host KV pools so the worst-case sum over all 8 ranks (full +
  SWA + drafter pools) fits the host, because each rank checks free memory just before it pins and a
  rank that checks last can fail; Muse serving cut --hicache-size from 160 to 128 GB per rank, which
  cost nothing since the pool never filled.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
  - 1,600-1,900 GiB host RAM
hardware_features:
  - pinned host memory (cudaHostAlloc) per rank
model_features:
  - hybrid SWA + full attention (separate full and SWA host pools)
  - DFlash2 drafter sidecar KV pool
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: host RAM
related:
  - hicache-writeback-copy-batching
  - free-out-of-window-swa-slots
  - swa-kv-pool-ratio-sizing
  - hugepage-pinned-host-arena
  - vram-budget-planning-and-fit-checks
  - judge-contract-model
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: Worst-case host estimate 2,015 -> 1,614 GiB against 1,848-1,866 GiB headroom on the judge;
      next2 with HiCache 128 passed the judge (official 2.527x)
lineage:
  origin: Original to the Muse serving team (Dev A's analysis of SGLang's per-rank host-pool check);
    HiCache itself is SGLang's hierarchical KV cache.
  credit:
    - Muse serving team (Dev A)
    - SGLang HiCache authors
  confidence: high
  source_urls:
    - https://docs.sglang.io/advanced_features/hicache_best_practices/
    - https://docs.sglang.io/advanced_features/hicache_design
---

## What it does

SGLang's HiCache backs the device KV pools with larger pinned host-memory pools, so prefixes evicted from GPU can be
reloaded instead of recomputed. Each of the 8 tensor-parallel ranks pins its own host pools at startup. If the
pools are sized too large for the host, the server either fails to start or (worse) fails only sometimes. Muse
serving hit exactly that after another flag enlarged the per-rank pools, and fixed it by lowering
`--hicache-size` from 160 to 128 GB per rank after showing the smaller pool could never fill on its workload.

## How it works

The failure mechanism, from Dev A's notes:

- With an explicit `--hicache-size`, each rank checks `(available - 10 GiB) / 8` right before each pool it pins
  (`pool_host/base.py:248-255`). The check is per rank and per pool, taken at different times, so a rank that
  checks after the other ranks have pinned sees too little memory and refuses to start. Symptom: rank 4
  "Requesting 58.18 GB but only have 56.00 GB free" on the drafter host pool.
- Per-rank pools at `--hicache-size 160`: stock flags give full 48.48 + SWA 111.52 + draft 30.30 = 190.30 GB. With
  Muse serving's `--swa-full-tokens-ratio 0.25` they became full 93.09 + SWA 66.91 + draft 58.18 = 218.18 GB. The
  160 GB is split between full and SWA by device bytes, and the drafter sidecar gets one slot per full slot, so
  doubling full slots (11.84M -> 22.73M tokens) grew the drafter pool by 27.9 GB per rank, 223 GB per host.
- Worst case: one rank checks its last pool after the other 7 have pinned everything. Required headroom is
  `7 x per-rank total + own full + SWA + 8 x draft + 10 GiB`. Stock: 1,625 GiB. Muse flags at 160: 2,015 GiB. At
  128: 1,614 GiB.
- The judge machine showed 1,848-1,866 GiB cgroup headroom at the first pool check (host available 1,902-1,924
  GiB). 2,015 GiB could fail by ~160 GiB; 1,614 GiB fits with at least 234 GiB spare. On Modal H200:8 (MemTotal
  1,796 GiB) run 18 had fit all 8 x 203 GiB, bounding other host use at 170 GiB, so 128 fits there too.

The cost check: the host pool only serves prefixes the device evicted, and it never filled. Run 18's 32-user run
peaked at device full 0.70 / SWA 0.13; distinct context at 32 users was 2.76M tokens, and a whole server lifetime
(16 + 32 users) about 4.1M, against host capacity of 18.2M full / 4.5M SWA tokens at 128 (device: 4.99M full).
`--hicache-size` only splits host bytes (`hybrid_pool_assembler._split_hicache_size`), so device pools did not
change.

## Why it fits the hardware and the model

An 8-GPU H200 node has ~1.8-1.9 TB of host RAM, but HiCache pins per rank, and a hybrid SWA model with a speculative
drafter has three host pools per rank. Pinned memory cannot be overcommitted. Sizing has to be done against the
worst-case pin order, not the average.

## Results

| Change | Conditions | Result |
|---|---|---|
| `--hicache-size 160` with `--swa-full-tokens-ratio 0.25` | judge, 8x H200 | official next-SP scored run hit its time limit before the first result (refunded); worst-case estimate 2,015 GiB vs 1,848-1,866 available |
| `--hicache-size 128` | same flags | estimate 1,614 GiB; next2 passed the judge check (official 2.527x) |

## Tradeoffs and pitfalls

- The failure is order-dependent: the same flags can start on one boot and fail on the next. Compute the worst-case
  pin order instead of trusting one successful start.
- Flags interact: `--swa-full-tokens-ratio` (a device-pool knob) doubled the drafter host pool because the sidecar
  pool is sized per full slot.
- Dev A rejected a "single-snapshot" patch (book all pools against one `(available - 10 GiB) / 8` taken before any
  pin, as auto-sizing does): at 160 it needs 1,636 GiB, fine on the judge, but on Modal only if other host use stays
  under 160 GiB, which the logs could not show; it could turn a random failure into a certain one there.
- In the judge's gauntlet the team's flags are appended after stock's, so the last `--hicache-size` wins; edit the
  existing line rather than adding a second one.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [docs.sglang.io/advanced_features/hicache_best_practices](<https://docs.sglang.io/advanced_features/hicache_best_practices/>)
- [docs.sglang.io/advanced_features/hicache_design](<https://docs.sglang.io/advanced_features/hicache_design>)

## Related techniques

- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<./hicache-writeback-copy-batching.md>)
- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<./free-out-of-window-swa-slots.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<./swa-kv-pool-ratio-sizing.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<../methodology/judge-contract-model.md>)

<!-- END GENERATED REFERENCES -->
