---
id: reproducible-box-rehydration
name: Rehydrate a rental box from scripts and HF/R2 with no unique data on it
category: methodology
secondary_categories:
  - serving-system
  - hardware-os
summary: Rebuild any rented GPU box from a small base image with scripts that install the toolchain
  and pull code, weights and eval data from Hugging Face or R2, verify the box and the downloads
  before measuring, and keep every result off the box so it can be destroyed at any time.
hardware:
  - 8x V100-SXM2-32GB (DGX-1 hybrid cube-mesh NVLink2, Vast.ai)
hardware_features:
  - NVLink topology check
  - NVMe read rate
  - parallel HF xet downloads into /dev/shm
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - r2-hydrated-ephemeral-gpu-jobs
  - parallel-hedged-range-download-hydration
  - box-vs-judge-hardware-parity
  - cross-gpu-pingpong-topology-probe
projects:
  - project: volta
    status: default
    date: 2026-10-23
    result: fresh 8x V100 box hydrated in ~6 min of downloads (2026-10-23); 441 GB GGUF hydrated from R2
      for the six-hour run of 2026-10-24 17:21-23:13 PDT
lineage:
  origin: the project's rules (memory notes 'No unique data on boxes', 'R2, not network volumes',
    'Keep shared boxes up'), applied by the Volta sessions.
  credit:
    - the project team
    - Volta Main sessions (Claude)
  confidence: high
  source_urls: []
---

## What it does

A rented multi-GPU box is expensive by the hour and can be lost at any moment (destroyed to save money, preempted,
or simply bad). If the box holds anything that exists nowhere else (a build, a result, a tuned config), destroying
it costs work. This method keeps the box stateless: a short script turns a fresh rental with a small base image into
a working server, pulling code from the repo, weights from Hugging Face or R2, and eval data from R2. All results
are copied off the box as they are produced. The box can then be destroyed whenever it is idle and re-rented later
from the same scripts.

## How it works

`bench/v100-hydrate.sh` (Volta, commit [revision omitted], 2026-10-23), run after copying the repo to `[local path]`:

1. Installs `huggingface_hub[hf_xet]` and sets `HF_XET_HIGH_PERFORMANCE=1`.
2. Starts two background downloads with 32 workers each: the packed expert weights
   (`the project team/DeepSeek-V4.1-Flash-1017-Volta`, `pack-27.5gb-8xv100/*`) into `/dev/shm/vw`, and the base weights into
   `[local path]`.
3. While those run, installs `cuda-toolkit-12-9` (the newest toolkit that still targets sm_70; the build otherwise
   prefers CUDA 13, which dropped sm_70) and Rust via rustup.
4. Builds the release binaries with `NVCC=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70`.
5. Waits for the downloads and reports sizes and timings to `[local path]`.

`bench/v100-serve.sh` then starts the server. The eval set lives at `r2:podtrain/dsx/stage/eval` and the code
benchmark text at `r2:podtrain/dsx/volta/bench/code.i32`. `[local path]` records each rental (instance, rate,
start, end, cost) and the exact resume recipe (repo commit, Hugging Face revision, R2 keys).

Before measuring on a new box (2026-10-24 runs): verify the hardware (all 48 NVLinks active, RAM size), probe R2
throughput (2 GiB in 14.0 s, 152.9 MB/s under a 1,900 Mbps cap, zero errors) and NVMe read rate (4 GiB at 6.3 GB/s),
and run a full-file SHA-256 check on hydrated weights. Install a release watchdog timer that deletes the rental at a
deadline, scoped to the rental's own label.

## Why it fits the hardware and the model

An 8x V100 box with NVLink2 rents for about $1.2-2.2/hour on Vast, and specific machines vary in quality, so the
ability to walk away from a host and rebuild elsewhere in minutes matters more than any one box. A 441 GB GGUF or a
27.5 GB pack per GPU is too large to rebuild by hand, but parallel Hugging Face or R2 downloads move it in minutes on a
good host.

## Results

- **2026-10-23:** the first 8x V100 box (rented GPU instance) was destroyed on the project's confirmation;
  a second box (57387328, 2.9 h, ~$6) was rented for the 256K gauntlet and destroyed the same morning. The hydrate
  script brought a fresh box up with ~6 minutes of downloads.
- **2026-10-24 baseline attempt:** four rentals in ~34 minutes; none reached hydration. A large CUDA image never
  became reachable, a plain `ubuntu:22.04` stalled in provider Docker setup on a mirror, one machine had all V100
  NVLinks inactive, another failed provider CDI injection. All were deleted with API absence verified. Because
  nothing lived on them, the cost was ~34 minutes of rental and no lost work.
- **2026-10-24 six-hour run (17:21-23:13 PDT):** small `ubuntu:24.04` base image, hardware verified within 3 minutes of start, 441 GB
  hydrated from R2, released at 5.86 h under a $3/hour cap (~$13.06 estimated plus ~$0.58 ingress).

## Tradeoffs and pitfalls

- **Large CUDA base images often fail to start on rental hosts.** Boot a small Ubuntu image and install the toolkit
  in the hydrate script.
- **Verify the box before hydrating.** A machine with inactive NVLinks or broken GPU injection wastes the hydration
  time; check topology first.
- **Pin toolchains to the target arch.** CUDA 13 no longer targets sm_70; the script points `NVCC` at 12.9
  explicitly.
- **Checksum before measuring.** A corrupt range in a 441 GB download produces wrong outputs, not errors.
- **Provider download fees exist** (Vast lists per-GB ingress, ~$2.30 for 441 GB on one host); R2 egress is free.
- **Budget the link before renting.** The six-hour run's rental notes put 441.6 GB at about 59 minutes on a 1 Gbps
  host and about 6.5 hours on 150 Mbps, which would consume the whole window; require at least 1 Gbps inbound. The
  first hydration of that run was throttled by mistake: the 1,900 Mbps cap protects the test network link and does
  not apply to rental-to-R2 transfers, which run uncapped.
- **Cache the tested binaries, not a machine image.** At the end of the six-hour run the agents prepared a small R2
  archive holding only the exact tested `volta-server` and `volta` executables plus a manifest (glibc, `ldd` output,
  build proof, source and executable hashes, a pointer to the existing model object), with no model, CUDA install or
  container image. A future box still needs compatible libraries and the unchanged model; the cache saves a build and
  pins exactly what was measured.
- **Count a rental only after its acceptance checks.** The rental research listed the combined GPU/CPU/RAM/disk rate
  and any bandwidth charge, eight 32 GB GPUs on one host, active NVLink and peer transfers, free NVMe and measured R2
  throughput; a CloudRift price ($0.28/GPU/hour, V100 SXM3 32 GB) could not be confirmed as a whole-box quote without
  an account, and SynpixCloud's eight-V100 box ($2.98/hour) had only 200 GB of disk for a 441.6 GB model.
- **Prices and spend stay private.** `[local path]` is kept out of the public repo.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<../serving-system/parallel-hedged-range-download-hydration.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Cross-GPU ping-pong probe as a topology gate](<./cross-gpu-pingpong-topology-probe.md>)

<!-- END GENERATED REFERENCES -->
