---
id: vram-budget-planning-and-fit-checks
name: "VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks"
category: offload-memory
secondary_categories:
  - kv-cache
  - serving-system
  - methodology
summary: Decide at load time, from measured free memory, how much each consumer gets (state slots,
  KV blocks, expert cache, vision, prefill scratch). Leave an explicit reserve for allocations that
  happen later, guarantee at least one full context of KV, test under a ballast that mimics a
  smaller card, and check weights + LoRA + graphs + activations before choosing a GPU or container
  size.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86) x2
  - H100 80 GB
  - H100 / H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942) (pocket-engine targets)
  - RTX PRO 6000 96 GB (Modal)
  - L40S (Modal)
hardware_features:
  - cuMemGetInfo
  - stream-ordered memory pool (cuMemAllocAsync, cuMemPoolTrimTo)
  - CUDA graphs
model_features:
  - hybrid Gated DeltaNet + attention (fixed-size recurrent state per sequence plus paged KV)
  - prefix-cache state snapshots
  - MoE adaptive expert cache
  - optional vision tower
  - LoRA slots
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
  - gemma-4-31b
  - Ministral 3
bottleneck: VRAM capacity
related:
  - vision-tower-host-streaming
  - vision-tower-in-host-ram-or-cpu
  - stream-ordered-pool-for-transient-buffers
  - slots-vs-context-capacity-trade
  - fixed-kv-byte-budget-skip-profiling
  - free-dead-weight-copies-to-grow-kv-pool
  - adaptive-gpu-expert-cache
  - hybrid-prefix-cache-periodic-state-anchors
  - gdn-state-half-precision-storage-fp32-math
  - fastsafetensors-gated-by-memory-headroom
  - elastic-kv-shared-with-expert-cache
  - phase-aliased-vram-lending
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: a 70,000-token --max-context on Qwen3.5 9B admits (before, state slots took up to half the
      free memory and one context's KV did not fit); RTX 5090
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: fixes the remaining 70,000-token 9B case where snapshots pushed KV below one context
  - project: qfnx
    status: default
    date: 2026-12-08
    result: image requests no longer OOM on 2x RTX 3090; vision reserve 1,514 -> 410 MiB with streaming
      and runtime reserve 256 -> 128 MiB, so the GPU0 expert cache keeps all 14,847 MiB
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: Ministral 3 compiles no longer killed by Modal for exceeding their (unset) memory request
  - project: other:bullettrain
    status: default
    date: 2026-10-09
    result: gemma-4-31b need 78.3 -> 83 GiB, so it moves off the 80 GB H100 (where vLLM found 6.4 of
      13.8 GiB KV for 16k) to an RTX PRO 6000 (96 GB)
lineage:
  origin: Original to the project's projects. Each budget rule came from a failure in that project
    (pocket-engine long-context admission tests, qfnx's v3a vision OOM on the test machine, Bullet
    Train's failed Modal bakes), and no outside source is cited in the commits or transcripts. The
    memory_fraction knob mirrors vLLM's --gpu-memory-utilization.
  credit:
    - project contributors (pocket-engine sessions)
    - the project team qfnx agent swarm (coordinator + engine agent)
    - project contributors Code (Bullet Train)
  confidence: high
  source_urls: []
---

## What it does

An inference engine on a fixed GPU has several consumers that all want "whatever is left": KV blocks, recurrent
state slots, an MoE expert cache, prefill scratch, a vision tower, CUDA graphs, cuBLAS workspaces and lazily
loaded kernel modules. If the large consumers are sized greedily at load, the small late ones fail later, in rarely
exercised paths such as the first image, the first very long prompt or the first graph capture of a new shape. And
if the slot-type consumers are sized without regard to the context limit, the engine boots and then rejects the
long request it was configured for.

Budget planning fixes the order. Measure what is free after the weights load. Subtract an explicit reserve for
everything that allocates later without a fallback, and the worst case of every optional path that must never fail.
Make sure the KV pool can hold at least one full `max_context` sequence. Then give the remainder to the elastic
consumer (state slots, or the expert cache). Test the result under a ballast that leaves only the real target
card's headroom. For managed clouds, apply the same arithmetic before choosing a GPU type and a container memory
request.

## How it works

**pocket-engine: state slots beside one full context.** pocket-engine serves hybrid Gated DeltaNet + attention
models (Qwen3.5, Qwen3.8-27B). Each sequence holds a fixed-size recurrent state slot (25 MB on 9B and 75 MB on 27B
in bf16; `slot_bytes = gdn_layers * (v_heads * 128 * 128 * elem + 3 * conv_dim * 2)`), and the full-attention
layers use paged KV in 16-token blocks. The old rule capped slots at half of the usable memory regardless of
`--max-context`. [revision omitted] and [revision omitted] changed `Engine::new` to:

```rust
let usable = free - total * (1 - memory_fraction);            // memory_fraction default 0.9
let one_context = ceil(max_context / 16) * block_bytes(kv_fp8);
let budget = min(usable / 2, usable - one_context - 1 GiB) / slot_bytes(state_bf16);
// slots = sequences + 1 scratch slot (graph padding rows) + prefix-cache snapshots
let mut fit = budget - 1;
while fit > 1 && fit + 1 + snapshots(fit) > budget { fit -= 1; }   // snapshots = clamp(fit / 4, 2, 64) unless set
if fit < max_seqs { warn; max_seqs = fit; }
```

After the slots are allocated, the KV pool takes `min(usable_after_slots / block_bytes, (max_seqs + snaps) *
max_blocks)` blocks. If that is fewer than one full context, load fails with "not enough memory for one full
context" instead of serving a configuration that cannot run its own limit.

**qfnx: explicit runtime reserve, worst-case optional paths, free-VRAM-sized transients.** qfnx (Qwen3.8-Flash-Next
on 2x RTX 3090) wants every free byte of GPU0 for its adaptive expert cache. The budget at load
(`engine/mod.rs:380-425`) is:

- `free0` = GPU0 free memory once weights, KV and fixed buffers are in place.
- `keep = vram_runtime_reserve_mb + vision_need` (plus GPU1's store when both "GPUs" are one device in tests).
  `vram_runtime_reserve_mb` (default 128 MiB, env `QFNX_VRAM_RUNTIME_RESERVE_MB`) covers what allocates after load
  without a fallback: CUDA graphs, lazily loaded kernels, cuBLAS workspaces and local-memory growth. Post-load
  growth was measured at about 10 MiB on the 16-layer synthetic model; `QFNX_VRAM_TRACE=1` logs it.
  `vision_need` is measured, not estimated: the tower is staged and a worst-case image is encoded, and the drop in
  `cuMemGetInfo` is recorded.
- If the planned GPU0 cache exceeds `free0 - keep`, the placement plan is rebuilt with that cap, and the load log
  prints the reservation and the cache change in MiB and in experts.

Everything transient is then sized from what is free at the moment it is needed, never at load:

- **Prefill groups** (`engine/prefill.rs alloc_group`) try dense sub-chunk widths from `prefill_dense_tokens`
  down by halving, and size the MoE group as `(mem_avail - prefill_vram_reserve_mb) / per_token_bytes` on each GPU,
  with the 384 MiB reserve. They come from a stream-ordered pool, and if not even one sub-chunk fits, the chunked
  path runs.
- **Image requests** (`vision_room`) check need vs free. When short, they trim the pool's idle blocks, then drop
  the captured CUDA graphs (recaptured on demand), then fail with a clear message.

**Ballast testing.** `vram_limit_mb` (env `QFNX_VRAM_LIMIT_MB`) allocates a ballast buffer at load so that only N MiB
of each GPU are usable. A development 5090 then behaves like the test machine's GPU0 headroom. The `engine_vision_vram_budget`
test loads with vision under a 3,072 MiB limit (`QFNX_VRAM_TEST_LIMIT_MB`) and a cache budget far above it. It
asserts that free memory after load is at least the vision need and at most need + runtime reserve + 96 MiB (so
the cache really took the rest), then runs a 3,000-token prompt followed by the largest image and fails on OOM.

**Bullet Train: fit before you rent.** Bullet Train serves models with vLLM on Modal and must pick a GPU type and
a container memory request before anything loads:

- *Host memory request* (`modal_memory_mb`, [revision omitted]): `1.5 * weight_MiB + 8192`. vLLM loads weights through CPU
  memory, and a container asleep at sleep level 1 keeps them there.
- *GPU fit* (`modal_fits`, [revision omitted]): `need_GiB = (serve_bytes + kv) / memory_share + 2.5 + 0.08 * weight_GiB`, with
  `kv = kv_kib_per_token * 1024 * max(max_model_len, 16384)`. The cheapest GPU whose memory covers `need` wins. The
  `+8%` term covers LoRA slots, CUDA graphs and activations, which vLLM's memory share does not.

## Why it fits the hardware and the model

The technique matters most where memory is both scarce and contested: 24 GB consumer cards running quantized MoE
trunks with expert caches (qfnx), and hybrid recurrent models where every concurrent sequence costs a fixed state
slot regardless of its length (pocket-engine). In both, the elastic consumer would otherwise eat the margin the
rare paths need. Measuring free memory after the real allocations (`cuMemGetInfo` deltas), instead of computing
from tensor sizes, captures driver and library overheads: kernel modules, cuBLAS handles, 2 MiB allocation
rounding, graph memory.

On data-center cards with headroom, a fixed fraction (vLLM's `--gpu-memory-utilization`, pocket-engine's
`memory_fraction`) is usually enough. The explicit-reserve approach pays off when you want to run within a few
hundred MiB of the limit.

## Results

| Project | Hardware / model | Before | After |
|---|---|---|---|
| pocket-engine | RTX 5090, Qwen3.5 9B, `--max-context 70000` | state slots took up to half the free memory; one context's KV did not fit (then snapshots also pushed it under) | admits the 70k context; slot count lowered with a log line instead |
| pocket-engine (related, dada4ed) | RTX 5090, 9B / 27B Q4_K_M, bf16 state | 54 / 17 concurrent requests (f32 state) | 101 / 33 requests; 1,516 -> 1,687 tok/s at 64 in flight on 9B, 241 -> 318 tok/s on 27B |
| qfnx | 2x RTX 3090 (the test machine), Qwen3.8-Flash-Next, prefill v3a | GPU0 free after load ~1.3 GiB (v2) -> ~1.0 GiB (v3a, 23,097 MiB used); 3/3 vision requests OOM | per-prefill scratch from a pool + measured vision reserve: 3/3 vision correct |
| qfnx | same, reserve sizes | 1,514 MiB vision + 256 MiB runtime reserve; GPU0 cache 14,847 -> 14,273 MiB; median decode 127.2 tok/s (v2 129.1) | 410 MiB vision (streamed) + 128 MiB runtime; cache keeps 14,847 MiB |
| qfnx | the test machine prefill alloc+free cost | prefill buffer setup 70.7 ms (7.5% of the profiled prefill; 3.9 ms locally) with per-prefill cudaMalloc/cudaFree | stream-ordered pool: 0.2-0.3 ms locally (5.9-9.3 ms before) |
| Bullet Train | Modal H100 80 GB, gemma-4-31b, 16k context | fit check said 78.3 GiB, so H100; vLLM found 6.4 GiB KV for a 13.8 GiB context and the bake failed | +8% rule gives 83 GiB, so RTX PRO 6000 96 GB; serves |
| Bullet Train | Modal, Ministral 3 compile containers | no memory request; Modal ended compiles for exceeding it | 1.5 x weights + 8 GiB request |

## Tradeoffs and pitfalls

- **Every reserve is capacity you do not use.** qfnx's 574 MiB vision reserve cost about 2 tok/s of median decode
  (129.1 -> 127.2 tok/s), because those experts moved off GPU0. Shrink the worst case (streaming, chunking) before
  reserving it, and re-measure the runtime reserve (qfnx cut 256 to 128 MiB after measuring ~10 MiB of growth).
- **Permanent scratch silently eats the margin.** qfnx v3a's persistent T16Prefill tables (~80 MB per GPU), QSA
  indexer scratch and dense prefill scratch made all image requests OOM, while text requests stayed perfect. Make
  prefill-only buffers per-prefill and size them from free memory at that moment.
- **Per-prefill allocation has a cost.** cudaMalloc/cudaFree of hundreds of MB cost 70.7 ms per prefill on the test machine
  (3.9 ms locally). A stream-ordered pool that keeps freed blocks removes it. The pool's idle blocks then count as
  "used" in VRAM reports, so trim the pool before checks that need real free memory (vision staging) and count pool
  idle bytes as available when sizing groups.
- **Test under the real headroom.** A development card with more free VRAM hides these bugs. Use a ballast
  allocation that leaves exactly the target's headroom, and run the rare path (long prompt, then image) in CI.
- **Shared GPUs break budget tests.** The ballast test assumes nothing else allocates meanwhile. qfnx's test skips,
  rather than fails, when the device itself has less than the limit free.
- **Admission vs configuration.** A limit the engine accepts but cannot serve is worse than a load error.
  pocket-engine now fails loudly if fewer than one full context of KV blocks fit, and lowers `--max-seqs` with a log
  line when slots do not fit.
- **Count every slot type.** Prefix-cache snapshots and the graph-padding scratch slot share the state budget with
  live sequences. Leaving them out (before [revision omitted]) left too little for one 70k context.
- **Library shares do not cover everything.** vLLM's memory share excludes LoRA slots, CUDA graphs and activations,
  so a fit check built on it alone picked an H100 that left too little KV (Bullet Train). Host memory also needs a
  request on managed clouds, because weights pass through CPU memory at load and stay there while the container
  sleeps.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<./vision-tower-host-streaming.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<./vision-tower-in-host-ram-or-cpu.md>)
- [Stream-ordered memory pool for per-prefill buffers](<./stream-ordered-pool-for-transient-buffers.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<../kv-cache/slots-vs-context-capacity-trade.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<./free-dead-weight-copies-to-grow-kv-pool.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<../linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md>)
- [Use fastsafetensors only with 2.7x memory headroom](<../serving-system/fastsafetensors-gated-by-memory-headroom.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)
- [Lend decode-only weights' VRAM to prefill buffers](<./phase-aliased-vram-lending.md>)

<!-- END GENERATED REFERENCES -->
