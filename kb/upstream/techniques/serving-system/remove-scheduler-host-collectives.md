---
id: remove-scheduler-host-collectives
name: Take blocking per-step gloo collectives off the scheduler host loop
category: serving-system
secondary_categories:
  - hardware-os
  - multi-gpu
  - kv-cache
  - prefill-batching
summary: In a TP8 SGLang server each rank's scheduler loop runs blocking gloo CPU collectives every
  step (HiCache ready-count all-reduce, request broadcast); skip them exactly on idle steps, move
  the broadcast to a shared-memory queue, or consume an async all-reduce one step later, because
  gloo has no cheap fast path.
hardware:
  - 8x H200 (sm_90a), 2-socket Xeon Platinum 8562Y+ host
hardware_features:
  - gloo TCP loopback transport
  - CPU C-states and idle frequency
  - shared-memory ring buffers
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - hicache-writeback-copy-batching
  - hicache-host-kv-pool-sizing
  - uclamp-min-rank-thread-frequency
  - async-overlap-scheduler-unneeded
  - triton-mid-run-compile-census
  - cuda-context-thread-affinity
projects:
  - project: muse-serving
    status: experimental
    date: 2026-11-15
    result: Priced at 0 to +0.15% in the fast state (skipping the broadcast saved 0.14 ms/cycle),
      conditional +0.8-2.7% geomean if slow states occur; the async HiCache arm went STALE (-1.08 at
      32 users); the MessageQueue arm stayed inconclusive in serving
lineage:
  origin: "SGLang upstream PRs (#39903 diagnosis, #45795 async HiCache ready-count all-reduce, #39471
    and #44202 broadcast reroute, #41983 _skip_idle_sync, #45474 shared-memory scheduler sync,
    #46930/#47126/#48047 batched HiCache write_back waits) plus gloo PRs #458/#490; the per-step
    cost diagnosis on our 8xH200 host and the porting were done by the project's Muse serving team."
  credit:
    - SGLang contributors
    - PyTorch gloo maintainers
    - the project's Muse serving team (codex-d lane, Claude research agents)
  confidence: high
  source_urls:
    - https://github.com/pytorch/gloo/issues/3
    - https://github.com/pytorch/gloo/issues/455
    - https://github.com/pytorch/gloo/pull/458
    - https://github.com/pytorch/gloo/pull/490
    - https://github.com/sgl-project/sglang/pull/39471
    - https://github.com/sgl-project/sglang/pull/39903
    - https://github.com/sgl-project/sglang/pull/41983
    - https://github.com/sgl-project/sglang/pull/45474
    - https://github.com/sgl-project/sglang/pull/45795
    - https://github.com/sgl-project/sglang/pull/46930
    - https://github.com/sgl-project/sglang/pull/47126
    - https://github.com/sgl-project/sglang/pull/48047
---

## What it does

SGLang runs one scheduler process per tensor-parallel rank. To keep the eight ranks in lockstep, each scheduler step
makes small CPU collectives over gloo (TCP over loopback): a broadcast of newly received requests from rank 0
(`broadcast_pyobj`), and, with hierarchical host KV caching (HiCache) on, a MIN all-reduce of how many host-cache
write and load acknowledgements each rank has ready. Both are barriers, so the slowest rank sets the pace for all eight.

At 1-user decode the GPU step is short, and the host normally runs about 5.5 ms ahead of the GPU. The Muse serving team
saw a "slow state" in which 1-user decode cycles grew to 13-21 ms (p99 32 ms) mid-conversation because the host lost
that lead. The two gloo calls cost about 2.3 ms (HiCache all-reduce) and about 1 ms (broadcast) per cycle, and each
wakes sleeping threads. This technique removes them from steady decode steps with three options, in order of safety:

1. **Skip the ready-count all-reduce exactly on idle steps** (SGLang [#41983](<https://github.com/sgl-project/sglang/pull/41983>), `_skip_idle_sync`).
2. **Broadcast requests through SGLang's shared-memory `MessageQueue`** instead of gloo ([#39471](<https://github.com/sgl-project/sglang/pull/39471>)/#44202 design;
   the team's `codexd-mq` arms).
3. **Issue the HiCache all-reduce asynchronously and consume it on the next step** ([#45795](<https://github.com/sgl-project/sglang/pull/45795>); the team's
   `hicache-sync.diff`).

## How it works

**Why a tiny gloo call costs milliseconds.** The host-loop teammate traced it in source. Torch's `ProcessGroupGloo`
wakes one of two worker threads per call (`ProcessGroupGloo.cpp:639, 768-863`), which runs gloo's ring all-reduce. For
8 ranks that is at least 16 segments, 2x7 = 14 dependent transfers (`allreduce.cc:134, 209-216`). Each transfer wakes
the receiver's epoll loop thread and then the waiting worker (`loop.cc:209`, `pair.cc:605-660, 922-950`): about 30
serialized cross-thread wakes per call, at 55-80 us each when the core is asleep, against 5-10 us for a warm futex
wake. On Emerald Rapids, C6 exit is 290 us (`intel_idle.c:1074-1100`) and idle cores sit at 0.8 GHz under schedutil.
A 6-int64 all-reduce measured 1.65-2.4 ms after the last rank entered. The broadcast is a binomial tree (3 rounds), and
rank 7, three hops from the root, was slowest. Upstream [#39903](<https://github.com/sgl-project/sglang/pull/39903>) measured the HiCache all-reduce at 3.2 ms per step on a
2-socket Xeon against 0.5 ms on Grace, costing 21% throughput.

**There is no cheap gloo setting.** Torch cannot select gloo's busy-poll pair mode (`Pair::setSync`) or its BCUBE
algorithm. `GLOO_DEVICE_TRANSPORT=UV` keeps the same loop-thread model. Gloo's shared-memory all-reduce ([#458](<https://github.com/pytorch/gloo/pull/458>), float
types only) merged on 2026-01-08 and was reverted on 2026-02-09 ([#490](<https://github.com/pytorch/gloo/pull/490>)) for ARM and thread-safety problems. SGLang's own
CPU `shm_allreduce` exists only in CPU builds. The fix therefore has to remove calls, not speed them up.

**Option 1: skip idle syncs (exact).** If every rank's write and load ack queues are empty, a MIN all-reduce over zeros
returns zeros, so the call can be skipped without changing any decision. [#41983](<https://github.com/sgl-project/sglang/pull/41983>) does this and forces one real sync
every 512 skips. Steps that do have acks keep the blocking sync, so nothing unlocks a step late. Two conditions: run
`flush_pending_backups` before the skip decision, and confirm the queue lengths it keys on are rank-identical in your
build (the decision itself must be TP-rank-identical, or ranks deadlock). The kill test the team wrote: a skip counter
on a fixed-history 1-user + 4-user pair; go at 90% or more of 1-user steps skipped with identical outputs and
`cached_tokens`.

**Option 2: shared-memory broadcast.** SGLang v0.5.23 already builds `SGLANG_USE_MESSAGE_QUEUE_BROADCASTER`
(`parallel_state.py:2690`), but `request_receiver.py:206` bypasses it and calls gloo `broadcast_pyobj`. Rerouting the
request broadcast through the MessageQueue removes the gloo threads from that path. Readers spin with `sched_yield`, so
upstream #44202 and [#45474](<https://github.com/sgl-project/sglang/pull/45474>) fall back to gloo under `--sleep-on-idle`; codex-d's arm did not, which matters for an
upstreamable patch. Upstream [#45474](<https://github.com/sgl-project/sglang/pull/45474>) (`SGLANG_OPT_SCHEDULER_SHM_SYNC`, merged 2026-10-27, after the team's base) sends
both the broadcast size and the HiCache ready counts through a shared-memory table that ranks spin on, still as a
barrier; its docstring says each gloo collective "costs a few hundred microseconds even when every rank is ready".

**Option 3: async ready-count all-reduce.** `hicache-sync.diff` (8.4 KB, a port of [#45795](<https://github.com/sgl-project/sglang/pull/45795>)'s Python) issues the MIN
all-reduce on a dedicated gloo group and consumes it one step later. Each round snapshots the ready prefix of the write
and load queues; the next round waits for the previous collective and consumes through the last agreed ack object.
Object identity prevents a blocking drain between rounds from letting an old count consume a newly queued ack. A
duplicate-reclaim digest is still checked across ranks, and reset waits for and drops any outstanding collective. The
async path is limited to HiCache with multiple attention-TP ranks, no storage backend, no PP and no attention CP;
others stay synchronous.

**Related HiCache fix (planned, not ported).** SGLang [#46930](<https://github.com/sgl-project/sglang/pull/46930>) (merged 2026-11-03), [#47126](<https://github.com/sgl-project/sglang/pull/47126>) and [#48047](<https://github.com/sgl-project/sglang/pull/48047>) make an eviction
pass wait once for `write_back` instead of once per evicted entry: +6.6% requests/s and -31% p99 TTFT at the same hit
rate on a cache-starved multi-turn benchmark, upstream's numbers. It applies only under
`--hicache-write-policy write_back`. See also [hicache-writeback-copy-batching](<../kv-cache/hicache-writeback-copy-batching.md>).

**Discriminator.** Scrape `/metrics` `sglang:scheduler_stage_seconds_total` by `tp_rank` at 1 Hz to see which stage and
which rank grows when the slow state starts.

## Why it fits the hardware and the model

The cost is a property of the host, not the GPU. A 2-socket Xeon with deep C-states and schedutil frequency scaling
turns every cross-thread wake into tens of microseconds, and a TP8 barrier multiplies that by the slowest rank. It
matters most at low concurrency, where GPU steps are short (1-user decode of the 816B-A42B NVFP4 model) and the host's
lead is small. At 32 users the GPU step is long enough to hide it.

## Results

All Muse serving numbers below are 8x H200, TP8, SGLang v0.5.23 base, the Muse Spark Open 816B-A42B NVFP4 model under
the challenge's judge workload (1/4/16/32 users).

| Change | Measured or priced effect |
|---|---|
| Skip the request broadcast | 0.14 ms saved per cycle; fast state ~0 to +0.15% |
| Idle ready-count skip ([#41983](<https://github.com/sgl-project/sglang/pull/41983>)) + MessageQueue broadcast | priced 0 to +0.3% geomean in the fast state (at most ~0.25 ms per 1-user cycle, ~2% of a cycle); conditional +0.8-2.7% geomean if the judge sees slow states |
| Async HiCache all-reduce (`hicache-sync`, build 20668c) | went STALE after the re-seed: -1.08 at 32 users, because acks unlock nodes one step later |
| MessageQueue broadcast arm in serving | inconclusive (LINEAGE.md) |
| Upstream [#39903](<https://github.com/sgl-project/sglang/pull/39903>) (2-socket Xeon) | HiCache all-reduce 3.2 ms/step vs 0.5 ms on Grace; -21% throughput |
| Upstream #44202 | +1.7-2.2% on 8x L40S in eager mode |
| Upstream [#46930](<https://github.com/sgl-project/sglang/pull/46930>) family | +6.6% req/s, -31% p99 TTFT (cache-starved multi-turn) |

Causes the team checked and ruled out for the slow state: Python GC (already frozen after warmup), growing per-request
state, EPLB, CUDA-graph replay fallback, tokenizer backpressure and NUMA binding. The slow state's cause remained open;
moving observer hooks and an async-scheduling variant did not explain it either.

## Tradeoffs and pitfalls

- Deferring the ready count by a step (option 3) defers eviction eligibility by a step. Under memory pressure at 32
  users that cost a full point. Prefer the exact idle skip, which keeps the blocking sync whenever acks exist.
- Any skip decision must be identical on every TP rank; key it only on rank-identical state.
- Shared-memory readers spin. Seven idle ranks burn CPU, and spinning raises schedutil frequency, which can itself cure a
  wake-latency problem. If a spin arm fixes the slow state, check `scaling_cur_freq` before crediting the transport.
- Keep a `--sleep-on-idle` fallback to gloo if the patch is meant for upstream.
- Upstream gloo shared-memory all-reduce was reverted and only covers float types; do not plan on it.
- Upstream PR numbers transfer as designs, not as numbers: [#45474](<https://github.com/sgl-project/sglang/pull/45474>)'s 0.38 ms of a 3.7 ms GB300 round was derived from
  traces, not a separate run.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [pytorch/gloo](<https://github.com/pytorch/gloo/issues/3>)
- [\[RFC\] Intra-node shared memory (SHM) optimizations for communication operators on CPUs](<https://github.com/pytorch/gloo/issues/455>)
- [Intra-node shared memory (SHM) optimizations for CPU primitives](<https://github.com/pytorch/gloo/pull/458>)
- [Revert "Intra-node shared memory (SHM) optimizations for CPU primitives (#458)"](<https://github.com/pytorch/gloo/pull/490>)
- [\[feat\] Route scheduler request broadcast through GroupCoordinator.broadcast_object](<https://github.com/sgl-project/sglang/pull/39471>)
- [\[HiCache\]\[perf\]: pipeline the HiCache ack-count all_reduce across scheduler steps](<https://github.com/sgl-project/sglang/pull/39903>)
- [\[HiCache\] Opt-in skip of the idle per-step ready-count all-reduce](<https://github.com/sgl-project/sglang/pull/41983>)
- [\[Perf\] \[NVIDIA\] speculative: Move the host work between Qwen3.5 MTP decode graphs into the graphs (1/2)](<https://github.com/sgl-project/sglang/pull/45474>)
- [\[Perf\] hicache: Enable async ready-count sync by default](<https://github.com/sgl-project/sglang/pull/45795>)
- [\[Perf\] hicache: Wait once per write_back eviction walk, not once per victim](<https://github.com/sgl-project/sglang/pull/46930>)
- [\[Perf\] hicache: Reuse the host eviction heap across one write_back eviction walk](<https://github.com/sgl-project/sglang/pull/47126>)
- [\[Perf\] hicache: optional minimum tokens per write_back allocation-driven eviction](<https://github.com/sgl-project/sglang/pull/48047>)

## Related techniques

- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<../kv-cache/hicache-writeback-copy-batching.md>)
- [Sizing the hierarchical host KV pool to host RAM](<../kv-cache/hicache-host-kv-pool-sizing.md>)
- [Clamp rank threads' CPU frequency with uclamp_min to stop schedutil down-clocking barrier-waiting ranks](<../hardware-os/uclamp-min-rank-thread-frequency.md>)
- [Overlap (async) scheduler unnecessary when host time per step is tiny](<../prefill-batching/async-overlap-scheduler-unneeded.md>)
- [Triton mid-run compile census](<./triton-mid-run-compile-census.md>)
- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<./cuda-context-thread-affinity.md>)

<!-- END GENERATED REFERENCES -->
