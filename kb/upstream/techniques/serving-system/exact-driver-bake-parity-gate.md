---
id: exact-driver-bake-parity-gate
name: Exact-driver bake hosts with cross-GPU generation parity gate
category: serving-system
secondary_categories:
  - methodology
summary: Driver-specific CUDA cache seeds are baked only on a rented host whose observed driver
  exactly matches the target, and a baked component is published only after its generated token IDs
  match a reference run on another GPU exactly (48 rows and 1,536 tokens across three models);
  serving accepts only a driver that has its own validated directory.
hardware:
  - RunPod RTX 4090 (sm_89)
  - NVIDIA L40
  - RTX 5090 (sm_120a) for the reference runs
hardware_features:
  - CUDA driver PTX JIT cache (CUDA_CACHE_PATH)
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - prebaked-compile-cache-per-gpu
  - per-model-engine-builds
  - tokenizer-parity-probe
  - golden-reference-kernel-parity-gates
  - prune-foreign-arch-cubins
  - fast-readiness-signaling
projects:
  - project: switchyard
    status: default
    date: 2026-10-12
    result: 580.126.20 and 580.159.04 RTX 4090 cloud bakes and a 580.159.04 L40 bake each matched all 48
      rows and 1,536 output token IDs against RTX 5090 references; hosts on uncovered drivers
      (595.91.07, 580.173.02, and 580.178.04 on L40) were rejected before engine start
lineage:
  origin: Original to Switchyard. the project's directive 'Baking and scheduling should be separate
    concerns!' led to a standalone bake controller; the exact-driver and parity rules came from
    Codex agents after cloud pools turned out to mix host drivers.
  credit:
    - the project team
    - Codex agents (Switchyard thread)
  confidence: high
  source_urls: []
---

## What it does

Switchyard's native engine ships a CUDA driver cache (the driver's PTX JIT output, pointed to by `CUDA_CACHE_PATH`)
so a fresh pod does not spend its first seconds JIT-compiling kernels. That cache is specific to the exact driver
version that produced it, and a cloud pool does not have one common driver: the same RunPod RTX 4090 pool returned
hosts on 580.126.20, 580.159.04, 580.173.02 and 595.91.07.

The bake platform therefore treats baking as its own controller, separate from inference scheduling. It rents one
GPU, observes its real driver before any weights move, bakes cache seeds for that exact driver, and checks that the
engine on that GPU generates exactly the same token IDs as a reference run on a different GPU. Only then is the
component published into a "driver cache family". At serving time the launch wrapper accepts a host only if the
family has a directory for its exact driver.

## How it works

**Host selection.** A platform config (`bake-platform-sm89-64g.json` and variants) requests an RTX 4090, compute
capability 8.9, 8 vCPUs, 30 GB disk, a host RAM minimum (32 or 64 GB), a GPU-admission floor (12 or 20 GiB), a
minimum host CUDA capability of 13.0, a $1.00/h price ceiling, one owned pod and a 600 s deadline. `driver_target`
names an exact observed driver (or `null` for discovery) and `excluded_drivers` rejects unwanted ones. Pool names
and reported CUDA versions do not establish driver identity; the controller observes the driver through the pod
before releasing the bake.

**Bake gate.** The pod exposes a token-authenticated HTTP control surface: status, a bounded diagnostic log (64 KiB,
URLs and token redacted), bundle downloads (32 MiB compressed limit) and one write, an empty `POST /start` that
releases a fixed bake program. Callers cannot submit commands. Hardware is recorded before `/start`, so wrong
hardware causes no weight transfer.

**Generation parity.** `f32-prefix-bake-requests.json` holds 8 prompts sharing a 64-token prefix (lengths 64, 80, 88,
96), each with 32 output tokens; preparation appends 8 copies of the first prompt, giving 16 rows within context 128
and batch 8. These exercise varied lengths, shared prefixes and repeated prefix-cache hits.
`prepare-generation-reference.py` runs the same engine, config and model archive locally on an RTX 5090 and records
every token ID. After the cloud bake, the controller requires exact equality of every output token ID, row count and
finish reason, and writes `generation-parity.json` next to `generated.json`. Any difference keeps both sequences and
blocks publication. Latency is not compared.

**Cleanup before publication.** The controller downloads components, terminates the exact journaled pod, confirms
it is gone (provider GET returns 404), and only then packs and publishes each component independently. Transient
404/502/503/504 responses to `/start` get at most ten retries; auth or request errors stop at once.

**Serving side.** A driver cache family contains `drivers/<exact-driver>/{bake.json, identity.tsv,
component-manifest.json, cuda/...}`. The launch wrapper reads GPU name, compute capability and driver from
`nvidia-smi`, rejects an unsupported GPU or a missing driver directory, and sets `CUDA_CACHE_PATH` to the matching
directory. It never merges caches or infers compatibility between drivers, and it runs no readiness inference.

## Why it fits the hardware and the model

The NVIDIA driver's JIT cache is keyed to the driver build, so reusing a seed across drivers is at best a cache miss
and at worst an unvalidated artifact. Exact-match selection keeps the cached path deterministic. The cross-GPU parity
gate catches a bake that runs but computes differently (driver, architecture or build mismatch) before it can reach
users. It applies to small, deterministic F32 configurations where exact token equality is a fair bar; a BF16 or
nondeterministic path would need a tolerance-based gate.

## Results

| Bake | Rows / output tokens matched (3 models) | Notes |
|---|---|---|
| 580.126.20 (Iceland RTX 4090, discovery profile) | 48 / 1,536, all exact | each model reused 960 input-token positions in the 256 MiB retention budget |
| 580.159.04 | 48 / 1,536, all exact | pods confirmed absent before publication |
| 580.159.04 on NVIDIA L40 (US-KS-2, $0.82/h, 46,068 MiB) | 48 / 1,536, all exact, including prompt counts and finish reasons | each model reused 960 input-token positions; pod deletion confirmed before the three L40-bound families were published |

Serving attempts on 595.91.07 and 580.173.02 failed before engine startup with no validated component, and the pods
were confirmed deleted. The first fresh L40 serving attempt reported driver 580.178.04 in US-KS-2 and failed the
exact-driver guard before engine startup; two targeted bake requests for that driver found no capacity and created
no pod, so the L40 families still admit only 580.159.04. In the earlier gauntlet, two elastic hosts completed all runtime, model and cache transfers
and were then rejected by the launch wrapper because the family covered only 580.159.04; four pods cost an estimated
$0.0362.

## Tradeoffs and pitfalls

- A cloud pool does not imply one host driver. Every desired driver needs its own bake, and coverage gaps reject
  hosts after they have already been paid for and hydrated. Filtering by driver before weight transfer is the fix.
  The direct launch controller does this: with `--family PATH/family.json` the bootstrap observes the host's actual
  driver and selects that driver's signed ticket before downloading the agent or hydrating any artifact, so an
  unsupported driver stops the allocation without transferring model weights. The generic scheduler still hydrates
  the family as one cache artifact and relies on the launch wrapper's rejection (docs/native-runpod.md, "Artifact
  contents and compatibility"). Pool location does not establish driver compatibility either: the final fleet lists
  Romania and two Iceland pools, but its families cover only 580.159.04.
- A newer compatible host driver does not change the runtime artifact's identity; the cache component records the
  observed driver separately. Confusing the two invalidates either too much or too little.
- Parity is checked on generated token IDs only, not latency, and stays separate from teacher-forced math gates and
  serving readiness.
- A new engine binary or model config needs fresh components for every driver.
- One startup failure in the gauntlet stayed unexplained because engine stderr was not retained before pod deletion:
  keep logs before cleanup.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Per-model engine images when no released engine supports an architecture](<./per-model-engine-builds.md>)
- [Tokenizer parity probe via /tokenize before routing](<./tokenizer-parity-probe.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Prune cubins for other GPU architectures from the serving runtime](<./prune-foreign-arch-cubins.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)

<!-- END GENERATED REFERENCES -->
