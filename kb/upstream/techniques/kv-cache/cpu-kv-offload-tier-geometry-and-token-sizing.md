---
id: cpu-kv-offload-tier-geometry-and-token-sizing
name: CPU KV offload tier - uniform block geometry, sizing in tokens, and the gauges that lie (vLLM
  OffloadingConnector)
category: kv-cache
secondary_categories:
  - offload-memory
  - serving-system
  - methodology
summary: vLLM's OffloadingConnector allocates equal host blocks sized for the largest KV group's
  chunk, so a drafter's sliding-window group with 128-token chunks against 2,176 filled whole ~14.6
  MiB blocks and one 23K-token request evicted a 4 GiB tier (41 GB written, 0 read back, no log
  line); HyperQwen warns at boot with the waste factor, sizes the tier in tokens per block measured
  from the run (444 blocks x ~336 tokens = ~149K tokens at 12 GiB, about one 150K session), compares
  that in tokens with the GPU prefix cache, and ignores the usage gauge, which counts in-flight
  pins.
hardware:
  - RTX 3090 (sm_86)
  - host RAM / /dev/shm
hardware_features:
  - pinned host memory mmap for the offload tier
model_features:
  - hybrid KV groups (full attention, Gated DeltaNet state, drafter sliding-window attention)
  - KVarN or fp8 KV
models:
  - Qwen3.8-27B with DFlash2 or MTP drafter
bottleneck: host RAM
related:
  - hicache-host-kv-pool-sizing
  - multi-session-prefix-cache-host-parking
  - hybrid-prefix-cache-periodic-state-anchors
  - hybrid-kv-group-sizing-vllm
  - fixed-kv-byte-budget-skip-profiling
projects:
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: "12 GiB tier on CTX=long (fp8, MTP): 12,861,308,928 B over 444 blocks = 28,966,912 B per
      block, ~336 tokens per block, ~149K tokens; CTX=huge (KVarN) at 12 GiB ~225K tokens (110 x
      2,048); a community box moved 658 GiB CPU->GPU and 541 GiB GPU->CPU with 15.95M external
      prefix hits through 12 GiB in ~3 h; a 3-context round-robin on 24 GB went from 0 of 3 warm to
      3 of 3 with the tier"
lineage:
  origin: "The connector is vLLM's (OffloadingConnector, upstream PRs #52771, #52807, #54288 included
    in HyperQwen's MTP serve patch); the diagnosis, warning and sizing method are HyperQwen's
    (issues #33, #95)."
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM team
    - HyperQwen reporter dfein38347g (#95)
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/issues/95
---

## What it does

A CPU KV offload tier keeps evicted prefix-cache blocks in host RAM so a returning conversation restores them over PCIe
instead of re-prefilling. On a hybrid model with a speculative drafter, vLLM's OffloadingConnector could write tens of
GB to such a tier and never read any back, with nothing in the logs. HyperQwen traced why, added a boot-time warning,
and wrote down how to size and observe a tier so it actually holds what the GPU cache drops.

## How it works

- **Uniform blocks meet asymmetric chunks.** The tier allocates equal-size blocks sized for the largest KV group's
  offload chunk. Under KVarN the DFlash2 drafter's sliding-window group carries 128-token chunks against a 2,176-token
  maximum, so every sliding-window crumb occupied a whole ~14.6 MiB block: one 23K-token request took ~264 of a 4 GiB
  tier's 293 blocks and LRU-evicted every earlier document. Stores and `complete_store` succeeded; every cross-request
  lookup missed (41 GB written, 0 bytes read back). On bf16 KV the sliding-window group happens to share the large
  per-token size (4,096 B), the geometry stays uniform, and the same connector restores at PCIe speed: the KV dtype was
  never the mechanism, the chunk geometry it induced was. `offload-dflash-eagle-groups.patch` makes the config builder
  warn at boot with the waste factor and the `cpu_bytes_to_use` multiplier that would compensate (~17x under KVarN).
- **The draft-group flag.** Upstream only set `is_eagle_group` for DeepSeek V4, so with `method=dflash` or `mtp` the
  connector marked every group as draft attention and excluded each group's trailing chunk from store while decoding;
  the same patch puts the flag on the drafter's sliding-window group alone.
- **Size in tokens, from the run.** Residency has no gauge in vLLM 0.28-0.29: `kv_offload_cpu_cache_usage_perc` counts
  in-flight transfer pins (`num_used = allocated - free - evictable`, and a block becomes evictable the moment it lands),
  so a full tier reads 0.0 between transfers. Read `vllm:kv_offload_total_bytes_total` and the external prefix-cache hit
  counter instead. Blocks = mmap bytes / bytes per block; tokens per block = distinct tokens stored /
  `kv_offload_cpu_allocation_size_sum`. Then read `GPU KV cache size: N tokens` from the same boot and compare in
  tokens: a tier several times the GPU pool in bytes can be smaller in tokens (86.2 KB per tier token against 37.9 KB
  per pool token here), and a tier smaller in tokens than the GPU prefix cache can never hold anything the GPU has
  already dropped.
- **Allocator interaction.** On bare-metal Linux the connector refuses `expandable_segments:True` at config validation,
  so HyperQwen's launchers default to `False` whenever offload arguments are present (an explicit setting still wins).
- **Shared memory limit.** A tier larger than `/dev/shm` allows fails at boot (gotcha 62).

## Why it fits the hardware and the model

On a 24 GB card the GPU prefix cache holds little: one resident request with its recurrent-state pages takes about 16%
of the pool, so two conversations round-robining (an agent heartbeat between chat turns is exactly that) evict each other
before either returns. A host tier turns that into a RAM restore, but only if its blocks are not wasted on small
crumbs and it is larger, in tokens, than what the GPU cache already keeps.

## Results

| Case | Result |
|---|---|
| 4 GiB tier, KVarN, one 23K-token request | ~264 of 293 blocks used; 41 GB written, 0 read back |
| 12 GiB tier, `CTX=long` (fp8, MTP) | 444 blocks of 28,966,912 B; ~336 tokens/block; ~149K tokens, about one 150K session, not three |
| 12 GiB tier, `CTX=huge` (KVarN) | ~225K tokens (110 x 2,048) |
| 3-context round-robin on 24 GB | 0 of 3 warm without the tier, 3 of 3 with it |
| Community box ([#95](<https://github.com/syv-ai/HyperQwen/issues/95>)), 12 GiB tier, ~3 h | 658 GiB CPU->GPU, 541 GiB GPU->CPU, 15.95M external prefix hits |
| MTP serve fixes | stored hits served under `SPEC=mtp`; cached count on a replay one 832-token block more than before |

## Tradeoffs and pitfalls

- Sized right, the tier behaves as a high-churn working set, not a resident store.
- The GPU pool moves ~1 GiB between a cold and a warm compile cache, so a default `CTX=long` boot that fits beside a tier
  one day can refuse at KV sizing the next; take both numbers from the same boot.
- When probing eviction, keep the resent prompt byte-identical: a two-token label difference shifts every block hash
  and manufactures a convincing, fake "per-request hash instability".

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [0.28.0 kv_offload CPU tier: "the measurement reproduces; the conclusion does not" — both gauges are transfer-pin gauges (no residency gauge in 0.28.0); our 12 GiB tier is in fact serving heavily (counters below); 12 GiB ≈ one 150k session, not three; the native launcher still can't boot the tier — keeping open until PR #100 lands, then closing](<https://github.com/syv-ai/HyperQwen/issues/95>)

## Related techniques

- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<./hybrid-kv-group-sizing-vllm.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)

<!-- END GENERATED REFERENCES -->
