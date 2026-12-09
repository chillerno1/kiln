---
id: server-reuse-persistent-jit-caches
name: Server reuse per build and persistent JIT caches in validation
category: methodology
secondary_categories:
  - serving-system
summary: Run all of one build's validation lines (quality, latency, teacher-forcing) against one
  server started once per (patch, flags), and keep the
  Triton/FlashInfer/DeepGEMM/CuTe/torch-extension JIT caches across runs, because cold server start
  had dominated validation container time.
hardware:
  - 8x H200 SXM (Modal and Lium validation nodes)
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - judge-faithful-timing-replica
  - inline-cuda-build-in-prepare
  - trim-vllm-startup-warmups
  - interleaved-paired-ab-order-swap
  - ab-harness-build-isolation
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: per-job validation time 677 s -> 409 s on Modal, 284 s on the Lium node; before, lines ran
      only 27% of container time
lineage:
  origin: Original to the Muse serving team (supervisor lessons 95 and 102; no outside source cited)
  credit:
    - Muse serving team (Infra)
  confidence: medium
  source_urls:
    - https://fergusfinn.com/blog/fast-sglang-starts/
    - https://parasail.io/blogs/making-cold-start-latencies-go-brrrr-a-multi-pronged-approach
---

## What it does

For the Muse serving challenge, every candidate patch to SGLang had to pass several validation lines: a quality
check (`q`), a latency/load run (`lat`) and a teacher-forced agreement check (`tf`). Each line originally started
its own SGLang server inside a container. Starting a server for an 816B NVFP4 model with a DFlash2 drafter means
loading weights, building or loading JIT kernels and capturing graphs, and it took most of the job: 677 s cold per
job, with the actual measurement lines running only 27% of the container's time.

The fix has two parts: lines that share a patch and flags share one server, and the JIT caches survive between
runs, so a server start is mostly weight loading.

## How it works

**Queue format.** Each validation line is `NAME|PATCH|FLAGS|MODE|KEY=VAL`. The runner starts a server for a
(PATCH, FLAGS) pair and runs every following line with the same pair against it. `KEY=VAL` is passed only to the
load client (`gauntlet.sh` via `run_config.sh`), never to the server container.

**Grouping rule.** Group a build's `q`, `lat` and `tf` on one server, and run them in the same order for every arm
of a comparison, so that warm-up and cache state are the same for each arm.

**Persistent caches.** The serving design lists a `caches` layer next to the image, weights and harness: Triton,
FlashInfer, DeepGEMM, CuTe DSL and torch extension caches, stored as zstd frames keyed by image digest, driver, GPU
and patch hash, rebuilt after the first warm server on an H200 and for each patch that builds JIT kernels. A `bake`
mode warms every JIT cache once per image, driver and patch and uploads it (to R2 or local disk).

**Cold check.** Because the official build most likely starts with empty caches, a separate `cold` mode starts a
server from empty JIT caches and checks that nothing compiles during the first load, so a kernel whose compile time
would push a check past its 40-minute deadline, or into the first load's TTFT, is caught before submission.

## Why it fits the hardware and the model

Weight loading for 533 GB of target plus 9.8 GB of drafter and cold DeepGEMM/FlashInfer builds cost minutes; each
measurement line costs far less. On rented H200 nodes the container time is the budget, so amortizing one server
start over all of a build's lines raises the share of paid time spent measuring.

## Results

Per-job time fell from 677 s to 409 s on Modal and to 284 s on the Lium node (lesson 95). No figure is recorded for
the share of time spent measuring after the change.

## Tradeoffs and pitfalls

- **KEY=VAL does not reach the server.** A line with the same patch and flags shares the previous line's server, and
  its KEY=VAL only changes the load client. To switch server behaviour, change the diff (flip a default) or the
  flags file. Dev B's `speed4-faroff-q` line would have measured with "far" still on; Infra caught it (lesson 102,
  2026-11-14).
- Sharing a server means later lines inherit the earlier lines' cache state (prefix cache, JIT warm-up, graph
  pool). Keep the line order identical across arms or the comparison is biased.
- Warm caches hide compile cost that the official run will pay; keep a periodic `cold` start in the loop.
- Cache keys must include the patch hash: a cache built for another patch can load stale kernels.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cloudburst: 70x faster cold(ish) starts for SGLang](<https://fergusfinn.com/blog/fast-sglang-starts/>)
- [Cutting LLM cold starts with faster model loading — Parasail](<https://parasail.io/blogs/making-cold-start-latencies-go-brrrr-a-multi-pronged-approach>)

## Related techniques

- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel builds to fit the startup budget](<../serving-system/inline-cuda-build-in-prepare.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<../serving-system/trim-vllm-startup-warmups.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)

<!-- END GENERATED REFERENCES -->
