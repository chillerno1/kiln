---
id: trim-python-imports-startup
name: Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy
  Inductor)
category: serving-system
secondary_categories:
  - hardware-os
summary: "Cut the seconds a Python serving engine spends importing before it can load weights:
  precompile the runtime with unchecked-hash bytecode so extraction timestamps never invalidate it
  and serving never writes .pyc files (kept), and try skipping unused CLI and Inductor imports (both
  measured, neither gave a stable first-token gain)."
hardware:
  - any; endpoint trials on RTX 5090
hardware_features:
  - tmpfs (/dev/shm) for model files
model_features: []
models:
  - Qwen3.5-0.8B (vLLM 0.31.0 endpoint trials)
bottleneck: latency/launch
related:
  - preimported-forkserver-engine-core
  - process-checkpoint-restore-startup
  - overlap-engine-start-with-download
  - prebaked-compile-cache-per-gpu
  - trim-vllm-startup-warmups
  - odirect-disk-overflow-hydration-buffer
projects:
  - project: switchyard
    status: default
    date: 2026-10-10
    result: unchecked-hash bytecode kept (24,720 + 1,090 caches load after timestamp changes, no
      recompiles); serve-only CLI rejected (first useful token 30.446 -> 29.833 s profiled, 30.027
      -> 30.084 s unprofiled); lazy Inductor import vllm 1.713 -> 0.730 s but first token 30.188 ->
      30.074 s and 31.457 -> 30.719 s, not stable
lineage:
  origin: Unchecked-hash .pyc files are Python's deterministic-pyc mode from PEP 552 (Benjamin
    Peterson, Python 3.7). The serve-only entrypoint and the lazy-Inductor patch are original
    switchyard experiments (Codex).
  credit:
    - Benjamin Peterson (PEP 552)
    - Codex (switchyard runtime builder and vLLM startup experiments)
  confidence: medium
  source_urls:
    - https://peps.python.org/pep-0552/
---

## What it does

A vLLM-based node on a rented GPU spends many seconds in Python before it touches weights: `import vllm` pulls in
torch, transformers, Inductor and the CLI; the engine-core process then re-imports most of it. switchyard, which
hydrates a whole Python runtime (about 5.2 GB compressed, 185,577 entries) from object storage onto each fresh node,
tried three ways to cut that cost:

1. **Unchecked-hash bytecode, no bytecode writes (kept).** The runtime ships with every `.pyc` precompiled so that
   Python never needs the source mtime to trust it, and serving processes never write new `.pyc` files.
2. **A serve-only CLI entrypoint (rejected).** Register only vLLM's `serve` subcommand instead of the full CLI.
3. **Lazy Inductor fallback import (experimental, not selected).** Patch `vllm/env_override.py` so it stops importing
   Inductor's lowering and graph modules during `import vllm`.

## How it works

**Unchecked-hash bytecode.** The runtime builder runs
`python -m compileall -q -f --invalidation-mode unchecked-hash` over both `python/lib/python3.12` (the standalone
interpreter's stdlib) and `venv/lib/python3.12/site-packages`. A default (timestamp) `.pyc` records the source mtime
and size; after the archive is extracted on a new node, the mtimes differ, so Python would recompile and try to write
every module on first import. A checked-hash `.pyc` avoids the mtime problem but makes Python hash the source on
every import. An unchecked-hash `.pyc` is accepted without looking at the source at all. Integrity comes from
elsewhere: the artifact manifest records source and bytecode SHA-256s at build time, and the trusted startup path
relies on that pinned publication instead of rescanning. Serving runs with `PYTHONDONTWRITEBYTECODE=1`, so a stray
recompile cannot write into the read-only runtime. Patched modules (the optional source patches under
`deploy/hydration/patches/`) are recompiled with the same mode after patching.

The same hydration doc places models on tmpfs (`model_root: "/dev/shm/switchyard"`, with `require_model_ram: true`
checking RAM, filesystem and container-memory capacity before transfer), which removes disk from the first read of
the weights.

**Serve-only entrypoint.** `serve_only.py` builds vLLM's native `FlexibleArgumentParser`, registers only
`ServeSubcommand` (with its `subparser_init`, validation and dispatch, and the leading `serve` token so `--model`
normalization and YAML precedence stay identical), and falls back to the installed general CLI for anything outside
serve scope (for example `--omni`). An 11-case parser comparison checked that argument namespaces, validation
failures and dispatch matched the real CLI. The earlier idea of calling `vllm.entrypoints.openai.api_server` directly
was dropped first: that path skips `ServeSubcommand.cmd`, so positional-model precedence and headless, data-parallel,
Rust-frontend and gRPC dispatch silently differ (a CPU check showed it kept the default `model=Qwen/Qwen3-0.6B` beside
the positional model tag).

**Lazy Inductor fallback.** vLLM wraps Torch's `FALLBACK_ALLOW_LIST` so `vllm::` and `vllm_aiter::` custom ops may
use Inductor fallbacks, and does so at `import vllm`, eagerly importing `torch._inductor.lowering` and
`torch._inductor.graph`. The patch installs a one-shot `importlib` meta-path finder that wraps the lowering module's
`exec_module`, so the wrapper is applied right after Torch imports lowering on its own; if the graph module is already
in `sys.modules`, its local binding is updated rather than importing it. An import-order test covered vLLM-first,
lowering-first and graph-first orders.

## Why it fits the hardware and the model

Nothing here is GPU-specific. It matters for ephemeral nodes where the runtime is freshly extracted on every start
(timestamps never match) and the serving filesystem should be read-only. On a long-lived box with a warm
`__pycache__`, timestamp pycs already work and option 1 gains little. The import-trimming options target a fixed
cost of a few seconds out of a ~30 s first-useful-token start, so they can only ever be small wins, and they only help
if the skipped imports are not needed later anyway.

## Results

All endpoint trials: four fresh private containers, canonical Qwen 0.8B weights, RTX 5090, pinned vLLM 0.31.0,
identical agent binary, runtime objects and compiler-cache seed, each launch followed by 24 requests at up to 8 in
flight (96 successful concurrency checks per experiment).

| Experiment | Measurement | Baseline | Candidate |
|---|---|---|---|
| Serve-only CLI | request to first useful token, profiled | 30.446 s | 29.833 s |
| Serve-only CLI | request to first useful token, unprofiled, reversed order | 30.027 s | 30.084 s |
| Serve-only CLI | API `import vllm` to engine configuration | 4.361 s | 4.343 s |
| Lazy Inductor | standalone `import vllm`, median of 6 CPU runs | 1.713 s | 0.730 s |
| Lazy Inductor | request to first useful token, profiled | 30.188 s | 30.074 s |
| Lazy Inductor | request to first useful token, unprofiled, reversed order | 31.457 s | 30.719 s |
| Lazy Inductor | API `vllm.env_override` import | 1.877 s | 0.957 s |
| Lazy Inductor | API compilation-config import | 0.007 s | 0.569 s |
| Lazy Inductor | API CLI benchmark import | 1.687 s | 2.792 s |

Why the serve-only entrypoint saved nothing: the general CLI's benchmark import (1.737 s) and launch/preload imports
(0.343 s, 0.132 s) load modules serving needs anyway; the candidate's serve import took 2.201 s instead, and the full
import-to-configuration interval differed by 18 ms. Why lazy Inductor saved nothing stable: the deferred cost
reappeared in configuration loading through `torch._inductor.custom_graph_pass`, whose package init imports standalone
compilation and Dynamo. Native post-load initialization also varied by more than the effect (3.06 s vs 1.29 s in the
unprofiled pair).

The bytecode change has no isolated timing; its acceptance is functional. The offline smoke test copies real
stdlib and vLLM source/cache pairs to temp storage, changes the source timestamps, and loads the caches with a loader
that rejects source reads and recompilation: 24,720 site-packages and 1,090 stdlib caches passed.

## Tradeoffs and pitfalls

- Unchecked-hash pycs assume an immutable runtime. Editing a source file without rebuilding the artifact leaves
  Python running the stale bytecode with no warning. Every source patch therefore goes through the builder, which
  checks the original and result hashes and regenerates bytecode.
- Import spans nest and share dependencies, so they cannot be summed or treated as avoidable. A lower `import vllm`
  number means nothing until request-to-first-token moves.
- Matched pairs can take different native paths. In the serve-only trial, vLLM's free-memory guard rejected the
  startup plan in both unprofiled runs (26.57 and 26.55 GiB available against a 26.58 GiB baseline), so those two ran
  full memory profiling while the profiled pair did not. Compare only within a pair, and report the path taken.
- The lazy-Inductor test does not cover a partially initialized lowering module already in `sys.modules` before it
  defines `FALLBACK_ALLOW_LIST`; the original helper returns early in that state and the patch keeps that limitation.
- Promoting any library patch means a new runtime artifact identity and new compiler-cache provenance, because the
  caches are keyed to the exact runtime. Both experiments stayed as private overlays for that reason.
- The harvest record listed the serve-only trial as L40S; the source doc says RTX 5090.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [PEP 552 – Deterministic pycs | peps.python.org](<https://peps.python.org/pep-0552/>)

## Related techniques

- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<./odirect-disk-overflow-hydration-buffer.md>)

<!-- END GENERATED REFERENCES -->
