---
id: trim-vllm-startup-warmups
name: "Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal
  warm-ups"
category: serving-system
secondary_categories:
  - launch-fusion
summary: "Remove work vLLM does at startup that a given deployment never uses: the second CUDA graph
  capture for memory estimation, FlashInfer's MoE/FP8 GEMM autotune on dense models, profiling and
  warm-up of modalities that are never served (video, audio, images on text nodes), and the
  image-preprocessor warm-up that blocks readiness; keep FlashInfer's JIT cache across builds."
hardware:
  - RTX PRO 4500 Blackwell
  - RTX 5090
  - RTX 4090
  - RTX 3090
  - A40 (RunPod); H100 and RTX PRO 6000 (Modal)
hardware_features:
  - CUDA graphs
  - FlashInfer JIT and autotuner (Hopper/Blackwell)
model_features:
  - dense (non-MoE) models
  - multimodal checkpoints with unused modalities (Gemma 4 audio, video)
  - Gated DeltaNet prefill (Qwen3.5)
models:
  - Qwen3-0.6B
  - Qwen3.5-0.8B
  - Qwen3.5-4B
  - Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B)
bottleneck: latency/launch
related:
  - triton-attention-on-sm120
  - prebaked-compile-cache-per-gpu
  - fixed-kv-byte-budget-skip-profiling
  - gpu-memory-snapshot-restore
  - preimported-forkserver-engine-core
  - overlap-engine-start-with-download
  - trim-python-imports-startup
  - cuda-graph-per-decode-step-shape
projects:
  - project: other:podtrain
    status: superseded
    date: 2026-10-04
    result: "flashinfer autotune off: -40 s per start on an RTX PRO 4500 (0 configs saved for a dense
      model); video warm-up skip ~10 s; image-preprocessor warm-up 3-12 s moved off the readiness
      path; VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 tried and removed (~2 s saved, LoRA OOM),
      replaced by an explicit KV budget"
  - project: other:bullettrain
    status: default
    date: 2026-10-12
    result: "per Modal snapshot build: second CUDA graph capture 20-32 s on Gemma 12B removed; Gemma 4
      audio profiling ~10-15 s removed; Qwen3.5 GDN prefill FlashInfer JIT ~10 s cached"
lineage:
  origin: original to the project's Bullet Train / podtrain serving work (Claude Code sessions); every
    flag used is a stock vLLM or FlashInfer option, chosen from measured startup timelines
  credit:
    - project contributors (podtrain and Bullet Train sessions)
    - "vLLM project (flags: --limit-mm-per-prompt, --kernel-config,
      VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)"
    - FlashInfer (autotuner, JIT workspace)
  confidence: high
  source_urls: []
---

## What it does

vLLM's startup is written for the general case: it profiles every modality a checkpoint supports, autotunes kernels
that may matter, captures CUDA graphs twice (once just to estimate their memory), and warms the image preprocessor
before it reports healthy. On a fleet that starts nodes on demand, each of those is paid on every cold start or every
snapshot build, and many do nothing for the model being served. This technique is a set of switches, each justified
by a measurement, that turn off the work a given deployment never uses.

## How it works

The switches, as set in podtrain's `gpuserve.py` (RunPod fleet, 2026-10-04) and later in Bullet Train's
`serve/engine.py` and Modal app (2026-10-12); the first two rows are alternative ways to drop the second capture:

| Switch | What it removes | Why it is safe |
|---|---|---|
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` (Bullet Train Modal) | vLLM's extra CUDA graph capture done only to estimate graph memory before sizing KV | KV is then sized without the graphs' memory; podtrain tried it and backed it out (see pitfalls), Bullet Train's Modal snapshot builds run with it |
| `--kv-cache-memory-bytes` from a stored profile (podtrain `explicit_kv`, the tested revision) | vLLM's memory profiling pass and, with it, the second CUDA graph capture | the KV size is vLLM's own earlier measurement, scaled to the card |
| `--compilation-config {"cudagraph_capture_sizes": [1,2,4,8,16,32,64] up to max_num_seqs}` | capture of batch sizes the node can never run | no request can exceed `max_num_seqs` |
| `--kernel-config {"enable_flashinfer_autotune": false}` | FlashInfer's startup tuning of MoE/FP8 GEMMs on Hopper/Blackwell | a dense model has nothing for it to tune (0 configs saved); a model that wants it sets it back in its catalog `vllm_args` |
| `--limit-mm-per-prompt {"image": 0, "video": 0}` on text-only nodes | all multimodal profiling and warm-up | text nodes never receive media |
| `--limit-mm-per-prompt {"video": 0}` on vision nodes | the video warm-up (a maximum-size dummy clip through the CPU preprocessor) | the app sends images only |
| `serve.mm_unused: [audio]` merged into the same limit (Bullet Train) | Gemma 4's profiling of 10 audio items | the library serves no audio |
| `BaseRenderer.warmup_mm` replaced with a no-op in `vllm_boot.py` | the API process's image-preprocessor warm-up (a maximum-size dummy image) holding readiness | output is unchanged; the first image request pays it (10-30 s, then under 1 s), and the cache-building warm-up run still exercises the image path |
| `FLASHINFER_WORKSPACE_BASE` inside the persisted cache volume (Bullet Train Modal) | FlashInfer re-JIT-compiling Qwen3.5's Gated DeltaNet prefill on every build | the compile step keeps the volume, so the JIT output survives |

The `limit-mm-per-prompt` value is built per model: Bullet Train's library entry has an `mm_unused` tuple, and
`engine.args` merges `{k: 0 for k in mm_unused}` into the base text/vision dict. The compile-cache key includes the
engine arguments, so changing a switch produces a fresh cache instead of a mismatched one (Bullet Train noted that
Gemma's compile caches were recompiled for the new flag).

## Why it fits the hardware and the model

The FlashInfer autotune cost exists only on Hopper and Blackwell, where FlashInfer's tuned MoE/FP8 kernels apply; on
Ampere and Ada it is not paid. It returns nothing for dense models, so the switch is per model, not global. The
multimodal switches depend on the checkpoint: Gemma 4 ships an audio encoder and Qwen3.5 a vision tower, and vLLM
profiles each modality the checkpoint declares unless told otherwise. The CUDA graph estimate scales with model size
and number of capture sizes (20-32 s on Gemma 12B). All of these matter most when startup is on the critical path:
scale-from-zero on RunPod, or Modal snapshot builds that run vLLM once per worker type.

## Results

| Project | Change | Conditions | Effect |
|---|---|---|---|
| podtrain | flashinfer autotune off | RTX PRO 4500 Blackwell, dense Qwen | 40 s removed per start, 0 configs had been saved |
| podtrain | video warm-up skipped on vision nodes | RunPod vision nodes | about 10 s removed |
| podtrain | image-preprocessor warm-up off the readiness path | RunPod vision nodes | 3-12 s off readiness; first image request pays 10-30 s, then under 1 s |
| podtrain | all start-up fixes of 2026-10-04 together (these switches plus Triton attention on sm_120, KV size reuse, image choice, import overlap) | Qwen3.5-4B, RunPod, warm compile cache | median warm create-to-first-token was 122 s before the rebuild; no per-switch split of the combined result |
| Bullet Train | second CUDA graph capture removed | Gemma 4 12B, Modal snapshot build | 20-32 s per build |
| Bullet Train | audio profiling removed | Gemma 4 family, Modal | about 10-15 s per build |
| Bullet Train | FlashInfer JIT workspace persisted | Qwen3.5, Modal | about 10 s per build |

The podtrain numbers come from `docs/notes/vllm-timings.md`, built from per-step timelines across A40, RTX 3090,
RTX 4090 and RTX PRO 4500 hosts (warm n=5-9, cold n=3-4 per model). The Bullet Train numbers are from the commit
message of [revision omitted], measured on 2026-10-12 when two-thirds of a snapshot build was vLLM starting.

## Tradeoffs and pitfalls

- Turning a modality off is a contract: a request with that modality then fails. Keep the list per model in the
  catalog, not as a global default.
- An image warm-up at boot was first moved into the warm-up requests sent right after start; that held every
  following request behind it (7 s time to first token). It now runs only in the cache-building warm-up before a cache
  upload, not on serving nodes.
- podtrain added `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` in 7fecc71 and removed it 43 minutes later in cb051d7
  (2026-10-04): it saved only about 2 s there, and with the graphs' memory left out of the KV sizing, the LoRA buffers
  allocated afterwards ran out (OOM). podtrain instead passes an explicit KV budget (`--kv-cache-memory-bytes`), which
  skips the profiling pass and the second capture together (engine init 13-15 s -> ~10 s). Bullet Train's Modal app
  set the variable again on 2026-10-12, where it saved 20-32 s on Gemma 12B; a LoRA-heavy node should check headroom.
- The explicit KV size must come from somewhere trustworthy. podtrain uses vLLM's own measurement from the first node,
  scaled to the new card's memory, and had to add the card size to the profile after a KV size measured on a 48 GB
  "RTX 4090" OOMed a 24 GB one.
- Every switch changes the compile-cache key (engine arguments are part of it), so the first start after a change is
  cold.
- Related startup costs on the same hosts are handled elsewhere: FlashAttention 2's missing sm_120 build (switch to
  Triton attention), the driver's PTX JIT cache (67 s of the first graph capture on a Blackwell node; keep
  `CUDA_CACHE_PATH` in the compile cache), and the engine-core re-import after `spawn`.
- The harvest record called the first change "one CUDA graph capture size"; the commit actually removes the second
  capture vLLM does for memory estimation. podtrain separately bounds the capture sizes to 1-64.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Triton attention backend on sm_120 where FlashAttention 2 has no build](<./triton-attention-on-sm120.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
