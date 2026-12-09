---
id: gpu-memory-snapshot-restore
name: GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps
category: serving-system
secondary_categories:
  - offload-memory
  - launch-fusion
summary: On a Modal container's first start, launch vLLM, compile and warm the text, image and LoRA
  paths at real batch shapes, put vLLM to sleep and let Modal snapshot GPU and CPU memory; later
  containers restore the snapshot and call /wake_up instead of cold-starting. Sleep level 2 keeps
  weights out of the snapshot, a priming job drives restores after every deploy, and one app per
  base model lets all adapters share one snapshot.
hardware:
  - Modal L40S
  - Modal L4
  - Modal H100
hardware_features:
  - Modal GPU memory snapshots (CUDA checkpoint/restore, alpha)
  - CUDA graphs captured before snapshot
model_features:
  - LoRA adapters served on a shared base
  - vision encoder / image preprocessor
models:
  - Qwen3.5-4B
  - LFM3-1.7B
bottleneck: latency/launch
related:
  - process-checkpoint-restore-startup
  - prebaked-compile-cache-per-gpu
  - fixed-kv-byte-budget-skip-profiling
  - idle-tail-from-request-spacing
  - on-demand-adapter-loading
  - batched-unmerged-multi-lora
  - trim-vllm-startup-warmups
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: "Qwen3.5-4B BF16, L40S: snapshot restore first token median 15.2 s (p90 24, 8.7-43) vs
      88-172 s with no snapshot; L4 median 20.7 s"
  - project: other:bullettrain
    status: default
    date: 2026-10-05
    result: L40S request -> restored process median 12.6 s (level 1) -> 5.3 s (level 2); first token
      median 15.2 -> 12.8 s; outputs identical on 6/6 greedy prompts
  - project: other:bullettrain
    status: default
    date: 2026-10-08
    result: Punica/LoRA Triton kernels compiled inside the snapshot; first LoRA request after restore
      pays no compile; unmeasured
  - project: other:bullettrain
    status: default
    date: 2026-10-12
    result: "Priming run (level-2 L40S): first tokens 124 s (build), 9.9 s (restore), 312 s (build on a
      cold-image host), 24 s, 43 s; primed after 5 starts, about 9 minutes, about $0.25 per model"
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: One container per endpoint instead of per base would bill +27% (qwen3.5-0.8b, 3,623 -> 4,594
      s) to +38% (qwen3.5-2b, 721 -> 995 s) on the same traffic
  - project: other:lfm3 (Bullet Train)
    status: experimental
    date: 2026-11-01
    result: "Snapshot build: vLLM up and warm in 171 s, LoRA warm 6 s, asleep (level 1) and ready 206 s;
      restored container ready in 0.8 s (header X-Bullet-Start: restore); adapter by reference
      loaded in 4.9 s and scored as on the pod (base 84.2%, adapter 95.8%)"
  - project: other:bullettrain
    status: default
    date: 2026-10-10
    result: A 2-6 min snapshot build was about 150 s of vLLM start (two thirds) plus about 42 s of Modal
      snapshot writing (126-205 s on AWS hosts); each H100 app met about 5 worker types, and
      sequential priming of seven apps took 3 h 54 min (estimated 10-15 min if primed in parallel)
lineage:
  origin: Modal's GPU memory snapshots (which pair a process checkpoint with NVIDIA cuda-checkpoint)
    and vLLM's sleep mode (levels 1 and 2, /wake_up). The warm-then-sleep-then-snapshot recipe
    follows Modal's own guidance; level 2 by default, LoRA warm-up before the snapshot, priming,
    worker-type keys and per-base apps are Bullet Train's own.
  credit:
    - Modal
    - NVIDIA (cuda-checkpoint)
    - vLLM (sleep mode)
    - Claude Code sessions for the project team (Bullet Train / podtrain)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-checkpoint
    - https://github.com/vllm-project/vllm
    - https://modal.com/blog/gpu-mem-snapshots
    - https://modal.com/docs/guide/gpu
    - https://modal.com/docs/guide/memory-snapshots
---

## What it does

A cold vLLM start on Modal took 88-349 s: container start, weight load, torch.compile and Triton autotuning, CUDA
graph capture, memory profiling and warm-ups. Modal can snapshot a running container's CPU and GPU memory and
restore later containers from it. Bullet Train uses that to pay the cold start once: the first container of an app
starts vLLM, warms every path users will hit, puts vLLM to sleep and is snapshotted. Every later container restores
the snapshot and wakes vLLM, which reaches a first token in about 10-20 s on L40S, most of it Modal's scheduling.

Four refinements make it work in practice: sleep level 2 so the snapshot does not contain the weights, LoRA kernel
warm-up before the snapshot, a priming job after every deploy so users do not hit snapshot builds, and one app per
base model so all adapters share one snapshot.

## How it works

1. **Bake everything into the image.** Weights, vLLM and the compile caches (torch.compile, Triton, the driver's PTX
   JIT) go into the container image; an image build step runs vLLM once on the serving GPU type to produce them.
2. **First start builds the snapshot.** The app is a Modal Server (`@app.server`) with GPU snapshots enabled. On its
   first start it launches vLLM (Qwen3.5-4B BF16, 16k context, 8 slots, LoRA rank 64, vision on), warms the text path
   and the image preprocessor, and ([revision omitted]) loads one adapter of the model and runs it at the batch shapes
   experiments use, so Punica/LoRA Triton kernels are compiled inside the snapshot.
3. **Sleep, then snapshot.** vLLM is put to sleep. Level 1 offloads weights to host memory, so they end up inside the
   snapshot (about 9 GB). Level 2 (`PT_MODAL_SLEEP`, default since [revision omitted]) discards them; `/wake_up` re-reads them
   from the image (`reload_weights`, about 1.8 GB/s).
4. **Restore.** Later starts restore the snapshot, call `/wake_up` (weights back on the GPU, KV re-allocated), and
   serve. CUDA graphs and warm-ups are already in memory.
5. **Prime after deploy (ce93732, e906cc4).** Modal builds 2-3 snapshots per app and GPU type before restores take
   over, and any redeploy (even of unchanged code) or Modal runtime update discards them. So Bullet Train redeploys
   only when snapshot contents change, then `modal-serve/prime.py` sends requests from zero until every worker type
   has restored 4 times in a row, in parallel rounds. Rebuilds go to a primed standby app before traffic switches.
6. **Worker type key (ba0fbeb).** A snapshot's worker type is its cloud, CPU model and driver, not its region; priming
   tracks restores per worker type.
7. **One app per (base model, GPU type).** LoRA runs load through the resolver onto the shared base, so all endpoints
   of a base share its snapshot and idle tail.

## Why it fits the hardware and the model

Snapshot restore turns minutes of compile, autotune and graph capture into a memory copy, which helps most on
engines with heavy warm-up (vLLM with torch.compile, GDN Triton kernels, vision encoders, LoRA kernels). Level 2
wins because moving 9 GB of weights through the snapshot is slower than re-reading them from the image on wake, and
because it decouples the snapshot from the weights. The snapshot is tied to GPU type, driver and Modal runtime, so
it fits a fleet of identical serverless workers, not a mixed rented fleet.

## Results

Qwen3.5-4B BF16, vLLM 0.30.0 cu129, client in US-West, server at zero (research-modal.md, 2026-10-05):

| Path | n | First token |
|---|---:|---|
| L40S, snapshot restore | 22 | median 15.2 s, p90 24 s, range 8.7-43 s |
| L4, snapshot restore | 8 | median 20.7 s, range 16.6-27.5 s |
| L40S, start that builds a snapshot, caches baked | 2 | 146 s, 234 s |
| L40S, start that builds a snapshot, nothing baked | 2 | 304 s, 349 s |
| L40S, no snapshot, caches baked | 3 | 88, 132, 172 s |
| RunPod fleet node for comparison (RTX PRO 4500) | 1 | 80 s |

Where a restore's seconds go (L40S, level 1): request to restored process 6-38 s (Modal scheduling plus restore;
all of the spread), `/wake_up` 1.3-2.3 s, awake to first token 0.7-3.3 s. A bare L4 container with no model came up
in 8.4 s, Modal's floor.

| L40S | Level 1 | Level 2 |
|---|---|---|
| Restores measured | 22 | 9 |
| Request to restored process | median 12.6 s (6-38) | median 5.3 s (3.4-15.8) |
| Wake | 1.3-2.3 s | 5.8-10.9 s (once 25 s on a cold-image host) |
| First token | median 15.2 s | median 12.8 s (10.3-43) |

LFM3-1.7B on H100 (2026-11-01, test app, sleep level 1): snapshot build ready in 206 s (vLLM up and warm 171 s, LoRA
warm 6 s), restored container ready in 0.8 s; an adapter passed by reference loaded in 4.9 s and scored as on the pod
(base 84.2%, adapter 95.8%). For comparison the llama.cpp LFM3-VL-2B app on H100, which has no snapshot, answered a
full cold start in 12.5 s.

Per-base sharing (costs-2026-10.md): giving each endpoint its own container would bill 4,594 s instead of 3,623 s
(+27%) for qwen3.5-0.8b and 995 s instead of 721 s (+38%) for qwen3.5-2b on the recorded traffic.

Where a snapshot build's time went (Bullet Train, 2026-10-10, a read-only research subagent reading app code, worker
and Modal logs and the recorded start timings): a build took 2-6 minutes, of which vLLM starting up was about 150 s,
two thirds of it. Inside that, CUDA graphs were captured twice (once for vLLM's memory estimate, 20-55 s), Gemma 4
profiled audio the library never serves (about 14 s) and Qwen3.5 recompiled a FlashInfer kernel on every build (about
10 s); loading weights (10-20 s) and compiling (2.5 s, already cached) were not the problem. Modal writing the
snapshot took about 42 s typically but 126-205 s on AWS hosts (a 362 s 9B build spent 205 s there). The builds felt
endless because of their count, not their length: every deploy discards all snapshots, each H100 app met about five
worker types that each need their own build, and priming ran one cold start at a time and one app at a time, so the
rebuild of seven apps took 3 h 54 min. The subagent ranked the fixes as: prime about 6 containers at once and all
apps together (estimated 12-36 min per app down to about 8, the fleet from about 4 h to 10-15 min at about the same
GPU cost), prime a standby copy and switch traffic, redeploy only when the snapshot would change, fix the priming stop
rule, and trim vLLM start-up by 30-60 s per build (see [trim-vllm-startup-warmups](<./trim-vllm-startup-warmups.md>)). It judged faster weight loading (8%
of a build), snapshotting earlier and shallower sleep not worth doing.

## Tradeoffs and pitfalls

- A priming rule that waits for a restore on every worker type it has met never finishes when some host types only
  ever build: gemma-4-12b's prime ran all 20 tries (34 minutes). Stop on restores in a row and report unprimed types
  instead.
- Snapshots also go stale without any deploy of ours: Modal recaptures them for its own runtime and security updates,
  and Qwen3.8 27B on H100 built again about 35 minutes after its restores worked. A plain "H100" request may land on an
  H200, which is another snapshot set; `"H100!"` pins the type (bullet docs/providers.md, citing
  modal.com/docs/guide/memory-snapshots and modal.com/docs/guide/gpu). Only `min_containers` guarantees no build.

- Nothing the snapshot sees may live on a Modal Volume. The first setup kept the compile cache on a Volume and the
  restore failed walking that path ("failed to walk vo-.../triton"); caches and weights moved into the image.
- Any redeploy, even with unchanged code, discards snapshots (measured: next start built a new one in 140 s, the one
  after restored in 17 s), and Modal re-snapshots on its own runtime updates. Deploy only on change, then prime.
- Restores can fail: 1 of 8 in the final setup exited 137 ("Will retry with no snapshots") and took 135 s.
- Snapshot builds cost 2-3 full starts per GPU type, about $0.25 per model per priming.
- Level 2's wake depends on image read speed; a host with cold image reads took 25 s to wake.
- First image request is warm only because the preprocessor warm-up runs before the snapshot; on RunPod pods the
  first image paid 10-30 s.
- The snapshot is GPU-model and driver specific, which is why worker types are keyed by cloud, CPU and driver.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-checkpoint](<https://github.com/NVIDIA/cuda-checkpoint>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [GPU Memory Snapshots: Supercharging sub-second startup](<https://modal.com/blog/gpu-mem-snapshots>)
- [GPU acceleration](<https://modal.com/docs/guide/gpu>)
- [Memory Snapshots](<https://modal.com/docs/guide/memory-snapshots>)

## Related techniques

- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)
- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)

<!-- END GENERATED REFERENCES -->
