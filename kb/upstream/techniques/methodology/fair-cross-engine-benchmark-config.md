---
id: fair-cross-engine-benchmark-config
name: Fair cross-engine benchmark configuration pitfalls
category: methodology
secondary_categories:
  - prefill-batching
  - linear-attention-ssm
summary: "Control the hidden variables that skew engine-vs-engine numbers: host prompt caches and
  context checkpoints (llama.cpp snapshots ~300 MB of recurrent state each), container CPU caps,
  seeded prompts that silently hit prefix caches, one client process stalling across concurrency
  levels, and unmatched output lengths or thinking mode."
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (RunPod secure pods)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - cgroup CPU quota (/sys/fs/cgroup/cpu.max)
model_features:
  - Gated DeltaNet recurrent state
  - Qwen chat template with thinking on/off
  - prefix caching
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B W4A16 AutoRound
bottleneck: other
related:
  - head-to-head-baseline-engines
  - speculative-benchmark-normalization
  - exclusive-gpu-lock-idle-check
  - agent-coding-gauntlet-e2e
  - r2-hydrated-ephemeral-gpu-jobs
  - steady-state-median-step-reporting
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: llama.cpp's apparent slowness on Qwen3.5 came from host prompt cache / context checkpoints
      snapshotting ~300 MB of recurrent state each; rerun with both off (default-config results kept
      as llamadef-*)
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "fresh client per concurrency level on MI325X: 9B 4,857 tok/s at 256 in flight (vLLM 5,445),
      27B 1,359 (1,669)"
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: MI325X numbers re-measured with enable_thinking on so answer lengths match vLLM's; vLLM
      numbers kept
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200 pods capped at 20 CPUs: 9B at 64 in flight halves for both engines; vLLM one-stream
      rate -20-30%"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "unseeded vllm bench serve replays the same prompts: old protocol read one config 15-20% low
      and another 3x high (16K prefill 'measured' 4.0 s vs 11.2 s cold)"
lineage:
  origin: Mostly original to pocket-engine's benchmark sessions (project contributors, Oct 2026). The
    prefix-cache seeding rule comes from HyperQwen's docs (syv-ai), and the llama.cpp flags are
    llama.cpp's own options.
  credit:
    - the project team
    - pocket-engine Claude sessions
    - syv-ai / mhenrichsen and HyperQwen contributors
    - ggml-org (llama.cpp)
    - vLLM
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Most "engine A is 2x engine B" results in these projects that later fell apart had a configuration cause, not a
kernel cause. This page collects the variables that had to be pinned before a same-pod comparison meant anything.
Each one was found by a result that looked wrong.

## How it works

Pin each of these before comparing:

1. **Host prompt cache and context checkpoints (llama.cpp).** On hybrid recurrent models (Qwen3.5's Gated DeltaNet),
   llama.cpp snapshots recurrent state at each context checkpoint and in its host prompt cache, ~300 MB per snapshot.
   For throughput comparisons run `--cache-ram 0 --ctx-checkpoints 0`, and keep default-config results separately
   labelled. The same flag matters elsewhere: llama.cpp splits prompts at checkpoints, which changed
   activation-steering experiments in the Nanbeige / Lyra session until it was disabled.
2. **Prefix-cache hits from replayed prompts.** `vllm bench serve` defaults to `--seed 0`, so every call replays the
   same prompts; with prefix caching on, later calls get partial hits sized by pool geometry. Pass a distinct seed per
   call (HyperQwen's `bench/run_benchmarks.sh`). For vLLM baselines also consider `--no-enable-prefix-caching`.
3. **Container CPU caps.** RunPod B200 secure pods on busy hosts were capped at 20 CPUs (`/sys/fs/cgroup/cpu.max`).
   The Python load client and vLLM are CPU-bound under that cap. Read `cpu.max` and a one-stream rate before trusting
   a comparison; give both engines the same CPU count (one early comparison ran vLLM on a 20-CPU pod and
   pocket-engine on 30).
4. **One client process per concurrency level.** Running 128 and then 256 in flight from one client process stalled
   the client, leaving the server idle for ~2 s stretches. Start a fresh load-generator process per level, for both
   engines.
5. **Matched output lengths.** vLLM renders Qwen's chat template with thinking on and answers to `max_tokens`.
   pocket-engine's thinking-off answers were shorter, which puts more prompts (prefill work) behind each output token
   and changes tokens/s. pocket-engine accepts `chat_template_kwargs.enable_thinking` and re-measures with it on.
6. **Same gauntlet on the same pod.** Both engines run startup, short and 64K first-token times, plain decode, 64 in
   flight, and 2 drafts in one gauntlet per pod; `scripts/workloads.py` adds shared-system-prompt, multi-turn and
   long-prompt workloads beyond `load.py`.
7. **One profiler and one timing method for both engines' kernels.** On the MI325X, `rocprofv3 --kernel-trace`
   never wrote vLLM's kernel stats: vLLM's engine runs in a child process that is killed before the profiler flushes
   (and a `pkill` on `vllm serve` matched the profiler's own command line). vLLM's built-in torch profiler
   (`VLLM_TORCH_PROFILER_DIR` plus the `/start_profile` and `/stop_profile` endpoints) did work, but its kernel
   times are not comparable with rocprofv3's: an RMSNorm gap of 6.6 vs 4.0 us came from mixing the two tools, and
   was dropped as evidence; from then on kernels were timed inside a 128-call graph, as AITER's own benchmark does.
   Compare per-output-token GPU time from traces of matched workloads, not single kernels across tools.

## Why it fits the hardware and the model

Hybrid recurrent models make checkpoint snapshots expensive (fixed-size state per sequence instead of a few KV
pages), so llama.cpp's defaults penalize them far more than dense-attention models. High-concurrency GPU benchmarks
(256 in flight) push enough tokens/s that a Python client and tokenizer become the bottleneck, especially under a CPU
quota.

## Results

| variable | before | after |
|---|---|---|
| llama.cpp checkpoints on Qwen3.5 (H100) | llama.cpp looked slow | rerun with `--cache-ram 0 --ctx-checkpoints 0` (bench4.sh) |
| one client across levels (MI325X) | server idle ~2 s stretches | 9B 4,857 tok/s at 256 in flight vs vLLM 5,445; 27B 1,359 vs 1,669 |
| 20-CPU cap (B200) | 9B at 64 in flight halved for both engines; vLLM one-stream -20-30% | same-pod vLLM load numbers treated as understated; 64K first-token times hold up |
| seeded prompts (HyperQwen, RTX 3090) | one config read 15-20% low, another 3x high | 16K prefill 'measured' 4.0 s vs 11.2 s cold |
| thinking mode (MI325X) | pocket-engine answers shorter than vLLM's | re-measured with `enable_thinking` on |
| thinking mode, 27B detail (MI325X) | pocket-engine ~26 output tokens per request vs vLLM's ~40 (about 1.5x more prefill behind each output token); 27B trailed at every level (954 vs 1,166 tok/s at 64) | matched lengths: 1,152 vs 1,166 at 64, ahead at 8-32; GPU time per output token at 64 in flight 773 us vs vLLM's 819 |
| client stall at 256 (MI325X, later round) | 9B 3,291 tok/s with an odd first-token pattern | re-run from a fresh client: 5,878 and 5,880 tok/s |

## Tradeoffs and pitfalls

- Server launch functions in the bench kit must `exec` the server. A backgrounded shell-function server stayed up and
  a whole run measured the wrong server. Check the port is free before each start.
- Killing the backgrounded shell leaves pip-vLLM running; stop it by its exact command line
  (`pkill -f '^[local path] [local path] serve'`).
- Never edit a shell script while a driver is running it: bash reads scripts as it goes, and on one H200 tuning run
  the driver hit a syntax error and its EXIT trap terminated the pod. Copy to a new file instead.
- `kit.sh` ships `git diff HEAD` to pods, which omits untracked files; `git add -N` new files (e.g. tuning JSON) or the
  pod build fails.
- Wait between server runs before timing startup. On the MI325X a server started right after the previous one
  exited spent about 5 s in GPU init while the driver freed the old process's ~250 GB of VRAM, which read as a
  startup regression (5.5-7.7 s instead of 2-4 s). The staged MI325X scripts sleep 6 s before each `serve`.
- Turning caches off is right for kernel throughput, but agent workloads do benefit from prefix caches. Report both
  configurations rather than only the one your engine wins.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<./agent-coding-gauntlet-e2e.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)

<!-- END GENERATED REFERENCES -->
