---
id: triton-mid-run-compile-census
name: Triton mid-run compile census
category: serving-system
secondary_categories:
  - methodology
summary: List every Triton kernel specialization that is first compiled after the server starts
  serving (and so stalls a timed step on a cold cache), either from the persistent cache's entry
  mtimes against each run's ready time, or by arming SGLang's triton_load_watch with a zero compile
  threshold; then warm those specializations at startup or remove the specialization.
hardware:
  - 8x H200 (sm_90a)
hardware_features:
  - Triton JIT and its on-disk cache
  - integer and constexpr specialization
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (SGLang serving challenge)
bottleneck: latency/launch
related:
  - prebaked-compile-cache-per-gpu
  - audit-stock-sglang-levers
  - server-reuse-persistent-jit-caches
  - stock-serving-bottleneck-profile
  - steady-state-median-step-reporting
projects:
  - project: muse-serving
    status: experimental
    date: 2026-11-15
    result: 6 next5l-path kernels found compiling mid-run on the shared cache; estimated 12-18 compiles
      x 121-133 ms = 1.5-2.4 s per cold server lifetime, about +0.2-0.4% geomean if the judge's
      cache is cold; warm-up arm held, not landed
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Qwen3.8-27B on an RTX 3090, SPEC=dflash2 CTX=huge, one 30K-token first request: four
      kernels compiling inside request 1 -> zero 'JIT compilation during inference' lines; the later
      int8 prefill path still logs three (_k_stats_kernel, _k_quant_kernel, _prefill_attn_kernel)"
lineage:
  origin: "SGLang upstream: v0.5.23 ships srt/utils/triton_load_watch.py (late-compile and late-load
    detector) and PR #47129 fixed the allocator kernels that compiled mid-serving. The cache-mtime
    census and the warm-up arms are the Muse serving team's (Claude W4)."
  credit:
    - "SGLang project (sgl-project/sglang, triton_load_watch.py, PR #47129)"
    - Claude W4 (Muse serving team, census and tritonwarm arms)
    - Muse serving research teammate (threshold method)
    - "syv-ai / mhenrichsen and HyperQwen contributors (issue #48 warm-up gaps)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/47129
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Triton compiles a separate kernel variant for each distinct value of a `tl.constexpr` argument and, by default, for
integer arguments that equal 1 or are divisible by 16. A serving engine's startup warm-up usually runs batch 1, so
on a cold cache, the first time traffic reaches batch 2, 4, 8, 16 or 32 (or a verify gather of 16 rows), the new
variant compiles inside a timed decode step on every rank. Each compile measured 121-133 ms on the Muse serving node.
None of this is visible on a development box that keeps its Triton cache across runs, which is why it needs a census.

The census answers one question: which specializations compile after the server reports ready? Its output is a list
of kernels with call sites and the argument that varies, which turns directly into a fix (warm those values at
startup, or mark the argument `do_not_specialize`).

## How it works

**Method 1: cache mtimes (what Claude W4 ran, 2026-11-15).** The rented node's servers shared one persistent Triton
cache (`/work/cache/dot-cache/sglang/triton`, 997 compiled variants). Each entry's mtime is when that variant was first
compiled on the box. For each of 139 finished runs, the window from `ready.txt`'s mtime (server serving) to
`gauntlet/run.json`'s mtime (run end) marks entries compiled while traffic was served. Each entry's TTIR shows what it
was specialized on (`make_range` ends, folded integer arguments, pointer divisibility). Because a variant compiled in an
earlier run never shows again, this gives a lower bound on what a clean cache pays.

**Method 2: SGLang's built-in watch (proposed, not run).** SGLang v0.5.23 already has
`srt/utils/triton_load_watch.py`, armed when the scheduler's event loop starts (`scheduler.py:1982`). It hooks
Triton's compile listener and kernel-load hook. On an uncached compile after serving started it warns if the compile
took longer than `SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS` (default 1.0 s, which hides 120 ms compiles). On a first
GPU load after serving started it warns only if free GPU memory is below `SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB`
(default 1.0). `SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY=1` raises instead. For a census, set:

```sh
SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS=0
SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1e6
```

Every first GPU load after serving then logs its kernel name per rank, even on a warm cache: each logged load is a
specialization startup never touched, so it would compile mid-run on a cold cache. One run of the baseline gives the
census; one run of a warm-up arm should log zero lines for the warmed kernels.

**Method 3: cold-cache kill test.** Start with empty `TRITON_CACHE_DIR` and `SGLANG_CACHE_DIR` (SGLang's JIT and
`cute_aot` caches), run the normal warm-up, touch a marker, replay the fixed loads, then list cache entries newer than
the marker on rank 0.

## Why it fits the hardware and the model

Nothing here is specific to the H200; it applies to any engine with many Triton kernels whose launch arguments carry
batch-dependent integers or constexprs (SGLang v0.5.23 has 1,025 `@triton.jit` kernels and only 102 unspecialized
arguments). It pays off when the scoring or serving environment may start with a cold cache (a judge's fresh
container, autoscaled pods) and when the cost of a stall is visible, as on low-concurrency latency loads with
speculative decoding, where allocator and verify kernels run eagerly every step. On a fleet that ships a prebaked,
complete compile cache per GPU it is a check that the bake covered every shape, not a speedup.

## Results

| Kernel | Call site | What varies | Mid-run / cached entries | Smallest fix |
|---|---|---|---:|---|
| `assign_req_to_token_pool` | `srt/mem_cache/allocation.py:755`, every extend/decode allocation | `bs_upper: tl.constexpr = next_power_of_2(batch_size)`, 6 values for 1-32 users | 20 / 36 | warm bs_upper 1..next_pow2(max_running_requests) at startup, or upstream [#47129](<https://github.com/sgl-project/sglang/pull/47129>)'s form (`do_not_specialize`, bs_upper clamped to at least 64) |
| `_gathered_softcap_logits_kernel` | `kernels/ops/activation/softcap.py:131` from the logits gather | integer `num_tokens` / shard width (==1, %16) | 1 / 7 | warm num_tokens 1, 16 and a non-16 value |
| `_dflash_accept_bonus_contig_kernel` | `kernels/ops/speculative/dflash.py:131`, every verify | constexpr block 8 or 16, stride specialization | 1 / 64 | warm both block sizes at worker init |
| `_prepare_dflash_draft_block_contig_kernel` | `dflash.py:237`, every draft | constexpr block 8 or 16 | 1 / 6 | warm with the accept kernel |
| `_small_copy_kernel` | `kernels/ops/memory/small_copy.py:126`, eager buffer copies | no varying constexpr | 7 / 13 | one warm call at startup |
| `get_and_clear_swa_pages_kernel` | `kernels/ops/memory/allocator.py:89`, SWA eviction | integer `num_pages` | 1 / 2 | one warm call |

A cold cache would pay roughly 12-18 compiles per server lifetime, about 1.5-2.4 s of stalled steps, landing where new
batch sizes first appear: the first 4-user turns, then 16 and 32 users. Against the box's measured walls (1u 74 s, 4u
154 s, 16u 72 s, 32u 124 s) that is 0.1-0.5% per load and about +0.2-0.4% geomean if the judge's cache is cold, zero
if warm. The judge's official startup (321 s) against the team's warm 258 s suggested the judge starts colder.

The team's warm-up arms came in three forms, each warm helper sitting beside its kernel's wrapper and called by the
scheduler right after CUDA graph capture: `claude-w4-tritonwarm3-next5l.diff` (+1,924 B, `assign_req_to_token_pool`
only), `claude-w4-tritonwarm2-next5l.diff` (+3,810 B, adds the softcap gather), and a superseded 5.7 KB module form
(`claude-w4-tritonwarm-next5l.diff`). The rule was to keep the smallest form that captures the gain and drop both if
the cold baseline shows no mid-run compiles. They were queued (a TP4 H200:4 smoke, `lium-rig-w4-tritonwarm2-tp4-1115-225906`) under strict gates: at least one named-kernel
mid-run compile in the cold baseline, none newer than readiness with the arm, startup growth under 10 s, and 16/32-user
walls no worse. As of 2026-11-16 the arm was held behind higher-priority work; no result is recorded.

**HyperQwen (vLLM on one RTX 3090).** Issue #48's stall in the first large chunked prefill after boot, preceded by
`jit_monitor` warnings, came from four kernels compiling inside request 1, each from a different warm-up gap: (1)
`_prepare_dflash_inputs_kernel`'s `BLOCK_SIZE` ladder reaches 256 only on a large prefill continuation, never in
decode-shaped dummies (`dflash2-prewarm.patch` compiles every rung at boot); (2) the rejection sampler's three kernels
never ran in the profile-time dummy sampler pass, which has no draft tokens (`spec-sampler-prewarm.patch` runs one
spec-shaped verify in `kernel_warmup()`); (3) KVarN's block-to-slot lookup was sized to a 1,024 floor at profile time and
resized by the first serving build, and its size is a kernel constexpr, so it is now derived once from the KV budget as an
upper bound (48,934 slots for 6,103 real blocks; the kernels bound-check, so over-sizing is free); (4) Triton specializes
integer arguments on divisibility by 16, and the block table's row stride is its width: the warm-up's
`cdiv(max_model_len, group)` = 1,920 carries the attribute and the runner's real table, 1,921 wide, does not, so the two
launches were different compiled variants however faithfully the shapes were mirrored. Adding `stride_bt_b` to the
kernel's `do_not_specialize` closed it, and the same boot then logged zero in-request compiles. The tool that found (4)
was a debug flag logging pointer alignment and integer divisibility for the warm-up launch and the first real launch,
diffed; `--jit-monitor-verbose` names the kernel but truncates the specialization attributes at 120 characters.

## Tradeoffs and pitfalls

- Warm-up versus `do_not_specialize`: warming adds startup time and must enumerate every value; removing the
  specialization needs no enumeration but changes generated code (usually only address math or a mask bound, so
  lossless). The supervisor preferred warming for the challenge because it needed no numerics ruling.
- `_small_copy_kernel` kept 13 cached variants despite having no varying constexpr. Upstream's comment
  (`small_copy.py:169-171`) says Triton specializes integers inside tuple arguments even under `do_not_specialize`;
  Triton main's `specialize.cc` does propagate the flag, so this depends on the Triton version.
- The census misses what it cannot see: `get_last_loc_kernel` (fixed by [#47129](<https://github.com/sgl-project/sglang/pull/47129>); matters only with `page_size > 1`) was
  missing from the table, SGLang's own JIT modules (`kernels/jit/csrc` templates) are not watched by
  `triton_load_watch`, and a JIT template instantiated per token count would cost seconds, not milliseconds.
- The mtime reader itself had bugs that would have reported "no late compiles" falsely: metadata older than the cold
  cache's creation, the expected private cache directory symlinked to a shared hot one, and an entry exactly 1 ns
  after ready (float mtime loses the difference). The fixed reader resolves paths, compares creation order with
  `Decimal` nanoseconds, and checks both cache layouts: an explicit `TRITON_CACHE_DIR` holds `hash/*.json`, the default
  `[local path]` holds `cache/hash/*.json`, and `/work` was a symlink to `[local path]`.
- Startup warm-up in SGLang main covers no more batch sizes than v0.5.23; upstream keeps fixing individual kernels
  instead ([#47129](<https://github.com/sgl-project/sglang/pull/47129>), and open #45086 with a 28.6 s mid-serving compile).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] \[NVIDIA\] muse-spark: Bound B200 projection dispatch and allocator compilation](<https://github.com/sgl-project/sglang/pull/47129>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<../methodology/audit-stock-sglang-levers.md>)
- [Server reuse per build and persistent JIT caches in validation](<../methodology/server-reuse-persistent-jit-caches.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<../methodology/stock-serving-bottleneck-profile.md>)
- [Report steady-state median step, excluding graph-capture steps](<../methodology/steady-state-median-step-reporting.md>)

<!-- END GENERATED REFERENCES -->
