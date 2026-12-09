---
id: fast-readiness-signaling
name: "Fast readiness signaling: ready file, HTTP availability, front door from container start"
category: serving-system
secondary_categories: []
summary: "Keep readiness off the critical path: gate an early-launched engine on an atomically
  created ready file instead of a stdin handshake, mark an endpoint routable as soon as its HTTP
  server answers instead of after a verification generation, and have the pod agent own the public
  port from container start so the cloud proxy route and health polling are done before the engine
  is up."
hardware:
  - RunPod pods (L4, RTX 4090, RTX 5090, H100 SXM)
  - any
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - tokenizer-parity-probe
  - overlap-engine-start-with-download
  - preimported-forkserver-engine-core
  - trim-vllm-startup-warmups
  - process-checkpoint-restore-startup
  - exact-driver-bake-parity-gate
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: Readiness decode removed (231 lines deleted); live gauntlet bursts 134.8 tok/s (0.8B, L4),
      112.1 (2B, L4), 160.1 (4B, RTX 4090); cold-start saving not separately measured
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: Replaced the stdin gate lines (switchyard-model-ready-v1, switchyard-metadata-ready-v1);
      engines get a null stdin; unmeasured
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: First token 0.3 s after vLLM is up, was +5 s of RunPod proxy routing plus health polling
lineage:
  origin: Original to the project's serving projects. The HTTP-availability rule came from the project
    team ('What exactly is model profiling and readiness verification? We don't need to do any of
    that.', 2026-10-11); the ready file and the front door were built by Codex and Claude Code
    sessions for the project team.
  credit:
    - the project team
    - Codex agents (Switchyard)
    - Claude Code (podtrain / Bullet Train)
  confidence: high
  source_urls: []
---

## What it does

Three small changes in the project's serving stacks each remove seconds between "the engine could serve" and "a client gets
a token". They share one rule: readiness should be a cheap observation, not extra work.

1. **HTTP availability is readiness** (Switchyard). The router used to run a verification generation before
   routing to a new endpoint. Now an endpoint is ready once its HTTP server answers, and the first real request is
   the warm-up. A CPU-only `/tokenize` comparison guards correctness instead.
2. **A ready file instead of a stdin handshake** (Switchyard). Engines are launched early, while weights and runtime
   components are still hydrating, and must wait before touching them. That gate used to be a line written to the
   engine's stdin; it is now a file the agent creates atomically.
3. **A front door from container start** (podtrain). The pod agent binds the public port as soon as the container
   runs and proxies to vLLM once vLLM is up, so RunPod's proxy has routed the port and finished health polling by
   the time the engine is ready.

## How it works

**HTTP availability.** Commit [revision omitted] deleted `crates/switchyard-agent/src/server/readiness.rs` and its tests (231
lines removed): the agent reports ready when the engine's HTTP health endpoint returns 200. Before the first useful
call, the client compares its locally planned prompt token count with the engine's `/tokenize`, which uses the same
chat renderer and tokenizer as generation but does not run the model or warm the GPU. Unsupported options (thinking
mode, unknown request fields) stay rejected.

**Ready file ([revision omitted]).** The agent owns a ready file beside the runtime root (`[local path]`, or
`engine-ready-<endpoint>` per hosted endpoint). It deletes any stale file before launch and passes the path as
`SWITCHYARD_READY_FILE` to every engine command (runtime program, default vLLM command, extent launcher). When the
model (or extent metadata) and every runtime component and cache are published, it creates the file atomically by
writing a temp file and renaming it. Launches without `early_launch` find it already present. Failed or cancelled
hydration kills the engine process group and never creates the file. The prepared vLLM launcher and the CPU
snapshot restorer wait for the file, proceed at once when the variable is absent, and stop waiting as soon as their
import preparation fails. Engines get a null stdin.

**Front door.** The podtrain pod agent listens on the pod's public port from container start, answers health
itself, and forwards to localhost vLLM once it is up. RunPod routes a new port in about 4 s; doing that in parallel
with vLLM's own start takes it off the critical path.

## Why it fits the hardware and the model

Rented pods start in tens of seconds; small models (0.8B-4B) generate their first token in tens of milliseconds, so
a verification decode or a serial proxy route is a large share of what remains once caches are warm. The stdin gate
was fragile under supervisors and containers that own stdin, and a file is visible to any process. None of this
helps a cold start dominated by image pulls (up to 241 s on some hosts) or weight download.

## Results

| Change | Measured effect |
|---|---|
| Front door from container start (podtrain, 2026-10-05) | first token 0.3 s after vLLM is up, was +5 s (RunPod proxy routing + health polling) |
| HTTP availability without decode (Switchyard [revision omitted]) | saving not isolated; live gauntlet burst throughput 134.8 tok/s (0.8B, L4), 112.1 (2B, L4), 160.1 (4B, RTX 4090) on this path |
| Ready file ([revision omitted]) | correctness/robustness change; milestones unchanged; unmeasured |

The ready-file record from the hand-written CUDA engine branch (`claude/cuda-engine`, later moved to the
the project team/pocket-engine repo) notes that engine was ready 5 s after launch on an H100 SXM against 79 s for vLLM on the same
pod.

## Tradeoffs and pitfalls

- Without a verification decode, a broken engine is found by the first real request. The `/tokenize` parity check
  catches template and tokenizer mismatches, not numerical bugs; those need offline gates (see
  [exact-driver-bake-parity-gate](<./exact-driver-bake-parity-gate.md>)).
- The ready file must be created atomically (temp + rename), and a stale one must be removed before launch, or an
  engine can start reading half-published weights.
- An absent `SWITCHYARD_READY_FILE` means "proceed now"; launchers must not wait forever on a variable the agent did
  not set.
- The front door cannot hide RunPod's own proxy outliers (47-112 s were seen), only the normal 4-5 s.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Exact-driver bake hosts with cross-GPU generation parity gate](<./exact-driver-bake-parity-gate.md>)

<!-- END GENERATED REFERENCES -->
