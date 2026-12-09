---
id: r2-hydrated-ephemeral-gpu-jobs
name: R2-hydrated ephemeral rented GPU jobs with watchdogs
category: methodology
secondary_categories:
  - serving-system
  - hardware-os
summary: Run heavy quantization and serving jobs on rented pods that hydrate checkpoints and rootfs
  layers from Cloudflare R2 or Hugging Face through presigned URLs, with network canaries,
  persistent bad-host lists, resumable outputs, spend watchdogs, dead-man switches and per-stage
  backpressure telemetry.
hardware:
  - RunPod / Vast.ai RTX PRO 6000 (96 GB)
  - H100 pods
  - Nebius / Lium 8x H200
  - Modal L40S
  - RunPod L40S
  - 2x RTX 3090 (the test machine)
hardware_features:
  - CUDA MPS
  - systemd memory-capped scopes
  - parallel ranged HTTP downloads
  - zstd frame decompression on many cores
model_features:
  - layer-sequential calibration with expert-parallel work inside a layer
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - Qwen3.5-2B
bottleneck: other
related:
  - reproducible-box-rehydration
  - parallel-hedged-range-download-hydration
  - hydration-dirty-page-writeback-throttling
  - odirect-disk-overflow-hydration-buffer
  - server-reuse-persistent-jit-caches
  - batched-cuda-gptq-many-experts
  - exclusive-gpu-lock-idle-check
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: v5 quant in 57 min on an RTX PRO 6000 pod (~80 s/layer) vs ~3 h on the 2x3090 box; ~$2-3 per
      build; full T16 quant projected ~$15 at $2.49/h
  - project: muse-serving
    status: default
    date: 2026-11-11
    result: 8x H200 nodes boot a stock base image and hydrate a 39.8 GB rootfs (~15 GB packed in 128 MiB
      zstd frames), caches and 543 GB of weights from R2; standard path for all serving validation
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "attributed a stalled hydration to consumer backpressure: piece 20 spent 42.248 s in
      channel-send waits vs a 0.100 s longest body-frame wait"
  - project: other:podtrain
    status: default
    date: 2026-10-05
    result: on Modal, Volumes read 9.3 GB in 4-7 s vs 39-77 s from R2, but snapshots and Volumes don't
      mix, so weights were baked into the image
lineage:
  origin: Original to the project's infrastructure practice (memory rules 'R2, not network volumes'
    and 'no unique data on boxes'); dsx's rent kit followed the project's 2026-10-20 directive to
    host weights on R2 and hydrate rented GPUs, and the network canary followed his 2026-10-22 rule
    after pods without network burned money.
  credit:
    - the project team
    - dsx agents (DSX Dev 1, DSX Dev 3)
    - Muse serving team
    - Codex agents (Switchyard)
  confidence: high
  source_urls: []
---

## What it does

Expensive GPU time should go to the job, not to setup or to idle hours. In this pattern a rented machine is
disposable: it boots a small, widely cached base image, pulls everything it needs (code, staged inputs, a model
checkpoint, a packed root filesystem, JIT caches) from Cloudflare R2 or Hugging Face in parallel, runs a scripted
job that writes resumable results back to R2, and is released by a watchdog when the job ends, stalls or hits its
budget. Credentials stay on the workstation; the pod only gets presigned URLs for the objects it needs. A fast
network check right after ssh rejects bad hosts before they cost money.

## How it works

**dsx quantization on RunPod / Vast (`quant/rent/`, 2026-10-20).**

1. Stage inputs once in R2 under `dsx/stage/` (quantizer code plus `native/qkern.cu` as `quant2.tar.gz`, `calib3/`,
   the tier map, `ds41-engram.json`). `rent/r2.py put KEY` returns a URL to `curl -T` into.
2. `rent/pod.py up STATE` rents an RTX PRO 6000 (Server or Workstation; `--cloud ALT`, the default, tries secure cloud first and then community) and replaces any
   pod that has no ssh within 120 s (`--wait`). Rejected hosts go on a skip list that persists across attempts.
3. Within 60 s of ssh, `rent/canary.sh` runs: `pip download` of a small wheel (25 s timeout), an HTTP HEAD to
   huggingface.co, then eight parallel 128 MiB ranged downloads of one checkpoint shard. It prints `CANARY-OK` only
   if at least 1 GB arrived at >= 600 MB/s; otherwise the pod is terminated and the host blacklisted.
4. `rent/hydrate.sh MANIFEST` installs Python deps and the staged files via presigned GETs, pulls the FP8 checkpoint
   from Hugging Face (~2 GB/s; `HF_XET_HIGH_PERFORMANCE=1` moved 476 GB at ~3.6 GB/s in under 4 minutes) or from R2
   with aria2 when a presigned list is given (`ckpt_list.py`, ~730 MB/s on a RunPod host), and builds the native
   GPTQ library. About 4 minutes.
5. `rent/quant_job.sh NAME MAP` runs the GPTQ chain and writes the GGUF; `rent/eval_job.sh NAME` runs the Lucebox
   eval with dsx built on the pod. Several quantize workers share the GPU under CUDA MPS with 2 torch threads each,
   Hessians kept on the GPU; check the cgroup's `cpu.max` first. Results are saved per expert and per layer so a
   replacement pod resumes.
6. `rent/mirror.py STATE DIR PREFIX` uploads results to R2 as presigned multipart; `rent/pod.py down STATE` releases
   the pod. A budget watchdog counts fees (Vast one-time download fees go in the ledger) and terminates at completion
   or at a dollar cap (configured per run).

Layers are sequential (each layer's calibration input is the previous quantized layer's output), but the 384
experts inside a layer are independent: that is the axis the pod's extra memory and MPS workers parallelize.

On the shared 2x3090 box (the test machine), `quant/guard.sh` wraps every job in a systemd scope with a memory cap and
`quant/watchdog.sh` kills scopes on Xid errors, low RAM or CPU >= 95 C.

**Muse serving on 8x H200 (`serve/DESIGN.md`, 2026-11-11).** Each layer is a manifest of objects (sha256, size, R2
key, destination). The rootfs of the judge's SGLang image is cut into independently compressed 128 MiB zstd frames
so any core decodes any frame (39.8 GB raw, ~15 GB packed); NVFP4 weights ship uncompressed because they compress
only ~5%. Objects sit in three R2 buckets in different regions. The node gets presigned GETs for exactly its plan
and presigned PUTs for its result and cache keys, all expiring at the rental's deadline plus a margin. Hashes are
checked in parallel while the server loads. `node.py create` only rents; `HOLD=1 MAX_TARGET=6
GROUPS_=rootfs,caches,meta,target ctl/await_launch.sh NODE` starts hydration and the watchdog. The per-node
watchdog (every 30 s) copies results to the controller and reads a heartbeat of hydration bytes, server-log growth, CPU and GPU
use; it deletes the VM at the deadline, after 5 minutes without heartbeat or ssh, on `ABORT`, or on `ALL DONE`. A
node-side dead-man switch powers the VM off if the controller stops touching a heartbeat file for 10 minutes, and 10
minutes past the deadline regardless.

**Switchyard hydration telemetry (2026-10-11).** The host agent's `model_diagnostics` records, per bounded transfer,
the request, headers, first and last body receipt, EOF, permit lifecycle, and separate counters for receipt, channel
delivery, decoder input, decoded TAR output and filesystem writes. Blocked channel sends are summed per worker. That
separates a slow network from downstream backpressure.

## Why it fits the hardware and the model

Rented GPUs are billed by the hour whether busy or not, and their hosts vary: some have no working network, some
have dead NVLinks, some never start a large image. A big MoE checkpoint (476-543 GB) is too large to copy casually,
so hydration speed and host quality decide how much of the bill is useful work. R2 has no egress fees, which makes
it a cheap origin for many short rentals. A 96 GB RTX PRO 6000 lets a quantizer batch more experts per call than a
24 GB card, so one pod-hour replaces several hours of the test system.

## Results

| Project | Measured |
|---|---|
| dsx | A layer takes ~80 s on an RTX PRO 6000 (~3x an RTX 3090); a full scalar build ~1 h. v5 quant finished in 57 min on a pod vs ~3 h on the test machine; ~$2-3 per build. Layer cost on a 3090 was ~4.3 min (refit ~60 s, Hessians ~35 s, inversion ~17 s, GPTQ ~15 s, forward + write ~30 s). |
| dsx (T16) | 2 MPS workers quantize an expert every ~1.3 s; a third worker added no throughput. Full T16 quant projected ~$15 on a secure RTX PRO 6000 at $2.49/h. The transfer study ran 2.51 h for ~$6.25. |
| muse-serving | Standard path for every serving validation node; rootfs 39.8 GB -> ~15 GB packed. |
| switchyard | Two replays of a 2B archive: piece 20 received all 134,217,728 bytes after 42.248 s of channel-send waits while its longest body-frame wait was 0.100 s; a later replay 28.471 s vs 0.0725 s. A `request_timeout` on piece 11 at 80.597 s had spent 79.594 s waiting for consumer buffer space and 0.000768 s on the HTTP body. The stalls were downstream, not network. |
| podtrain (Modal) | 9.3 GB of incompressible files read in 4-7 s from Modal Volumes vs 39-77 s from R2 on fresh L40S containers (6-15x faster), but GPU memory snapshots break if anything they see lives on a Volume, so weights and caches were baked into the image. |

## Tradeoffs and pitfalls

- **Pods without network burn money.** Require the canary at start and kill immediately; the 600 MB/s threshold is
  what makes a 476 GB hydration take minutes, not hours.
- **The bad-host list must persist across attempts.** In one night 10 failures came from 4 hosts rented repeatedly;
  one host was rented and canaried 4 times.
- **Under MPS, a signal to one client faults every client on that GPU.** Stopping one quantize worker mid-kernel took
  down both workers and the calibration chain (`t16_pod_resume.sh`). Stop MPS jobs cooperatively.
- **Disk fills.** A pod ran out of disk during the shard split; apply backpressure on dumps.
- **Large CUDA images fail to start on some hosts;** boot a small base image and install the toolkit (see
  [reproducible-box-rehydration](<./reproducible-box-rehydration.md>)).
- **An auto-release is not done until you've seen it fire** (LESSONS 79). On 2026-11-12 two bench boxes sat at 0% GPU
  for 5-8 h while idle because a touched busy file counted as activity for their 60-idle-minute watchdog. Check
  the next morning's spend line.
- **Renting is not hydrating** (LESSONS 81). A node created without `await_launch.sh` sat empty for 30 minutes.
- **Expensive nodes do no setup** (LESSONS 12): a Vast 8x H200 spent its first 5 minutes pulling an image. Validate
  the hydration plan on cheap pods first.
- **Root-cause stalls instead of adding retries.** the project team: "we should not be causing buffer back pressure if the
  extraction slows down the network." The telemetry exists to find the slow stage.
- **Modal Volumes are fast but incompatible with snapshots;** choose per platform.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Rehydrate a rental box from scripts and HF/R2 with no unique data on it](<./reproducible-box-rehydration.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<../serving-system/parallel-hedged-range-download-hydration.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<../serving-system/hydration-dirty-page-writeback-throttling.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<../serving-system/odirect-disk-overflow-hydration-buffer.md>)
- [Server reuse per build and persistent JIT caches in validation](<./server-reuse-persistent-jit-caches.md>)
- [Native batched CUDA GPTQ over many experts](<../quant-calibration/batched-cuda-gptq-many-experts.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)

<!-- END GENERATED REFERENCES -->
