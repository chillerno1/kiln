---
id: staged-fail-fast-gpu-rental
name: Prepare everything GPU-free, then run a staged fail-fast suite under a hard rental cap
category: methodology
secondary_categories:
  - hardware-os
  - serving-system
summary: Before renting a scarce GPU, compile every kernel for the target in the vendor's container
  (a 0.5 s syntax pass and a full code-object build), type-check the backend without its compiler,
  scan the generated ISA, prove the other vendor's binaries unchanged, and write standalone kernel
  labs that build in seconds; on the rental, run numbered stages (setup, labs during the engine
  build, correctness fastest first, performance by section) that each print one PASS/FAIL line,
  under a fixed time cap.
hardware:
  - AMD Instinct MI325X (gfx942), DigitalOcean droplet
  - RTX 5090 (local workstation, for the NVIDIA checks)
hardware_features:
  - hipcc -fsyntax-only and --genco in the rocm/dev-ubuntu-24.04 container
  - code-object metadata (.vgpr_count, .vgpr_spill_count)
  - rocprofv3
  - HIP graphs
model_features: []
models:
  - Qwen3.5 9B
  - Qwen3.8-27B
  - Qwen3.5-9B Q4_K_M GGUF
bottleneck: other
related:
  - single-source-cuda-on-hip
  - binary-image-parity-harness
  - branch-free-loads-before-branches
  - in-kernel-globaltimer-phase-stamps
  - r2-hydrated-ephemeral-gpu-jobs
  - reproducible-box-rehydration
  - fast-remote-kernel-iteration-loop
  - lab-to-engine-transfer-pitfalls
  - teacher-forced-reference-accuracy
  - exclusive-gpu-lock-idle-check
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "MI325X round 7: seven items prepared locally; correctness (scores plus 15/15 GPU tests for
      five feature builds) done 16 minutes into the rental; the whole round took 0.70 h of a 2 h cap
      (about $2.68); the local full build caught a planned instruction (v_dot2c_f32_bf16) that does
      not exist on gfx942, and the labs found the FP8 kernel weak at exactly 3 rows before the
      engine build finished"
lineage:
  origin: "Original to the pocket-engine AMD fork session (project contributors), from the project's
    instruction of 2026-10-15: 'get everything prepared, test it as much as you can, write a test
    suite to stage in such a way that would fail fast ... then rent the GPU and do a iterative pass,
    but mind the GPU rental time. Limit the final rental time to 2 hours.'"
  credit:
    - the project team
    - pocket-engine AMD fork session (e8a0562a)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine's AMD backend was developed on rented MI325X droplets at $3.80/h, where one full hipcc build of the
kernel source took 6.5-8 minutes. Early rounds spent rental time discovering compile errors, waiting on builds and
re-running whole sessions after one stage failed. This method moves every check that does not need the GPU onto the
workstation, then runs the rental as a fixed sequence of stages that stop at the first failure, with a hard cap on
billed time.

## How it works

**GPU-free checks on the workstation, before renting:**

- **Vendor compile in a container.** `hipcheck.sh` runs hipcc from `rocm/dev-ubuntu-24.04` with
  `--offload-arch=gfx942 --cuda-device-only -DHIP_DISABLE_WARP_SYNC_BUILTINS=1` on the real kernel source:
  `-fsyntax-only` takes about 0.5 s; `full` (`--genco`) builds the code object in about 7-8 minutes. The syntax pass
  caught the first real error right away (`__cluster_dims__` in B200-only kernels merged from main), but type
  mismatches in builtins only show at codegen, so the full build still runs locally before renting.
- **Assemble, do not just emit.** An earlier check that compiled inline asm to assembly text accepted
  `v_dot2c_f32_bf16`; only the full build, which assembles, showed the instruction does not exist on gfx942. The
  variant, its Rust selection switch and its lab were removed before the rental.
- **Type-check the other backend without its compiler.** `POCKET_SKIP_KERNELS=1` makes `build.rs` write an empty
  kernel image, so `cargo check --features rocm` and clippy run on a CUDA-only machine.
- **ISA scan.** `isa_scan.py` reads the gfx942 assembly and reports, per kernel, loads waited on one at a time (a
  load followed by `s_waitcnt vmcnt(0)` before the next) plus VGPR and spill counts from the code-object metadata.
  New kernels must show no spills and no serialized loads (the AMD LoRA expand went from 35 single-load waits to 8).
- **Other vendor unchanged.** Rebuild NVIDIA and compare SASS function by function against main (413 functions
  identical on sm_90a and sm_120a), and run the CUDA GPU test suite on the local RTX 5090 for shared Rust changes.
- **Kernel labs.** Each new kernel gets a standalone `.hip` program (`klab_skinny`, `klab_lora`, `klab_persist`,
  `klab_gdn`, `klab_rms`, `klab_gemv`) that includes the engine's own headers, checks against a reference (bitwise
  where the math allows, otherwise a tolerance), and times inside graphs with each call on a different weight copy so
  weights stream from HBM. Labs compile in seconds.
- **Runtime switches instead of rebuilds.** Uncertain choices get an environment variable (`POCKET_LORA_AMD`,
  `POCKET_GGUF_DENSE`, `POCKET_NO_FUSED_CONV`, `POCKET_SPLIT_MIN_KEYS`) so the rental can A/B them without a kernel
  build.

**On the rental, numbered stages (`stage/s0`-`s4`):**

1. `s0_setup`: wait for cloud-init and any running apt or dpkg (a first-boot apt lock had silently skipped the ROCm
   dev packages in two earlier rounds), mount the scratch disk, start model downloads in the background, install
   the dev packages with retries, Rust and a Python venv; end with `SETUP-DONE`.
2. `s1_labs`: as soon as hipcc exists, build and run each lab; one `PASS/FAIL` line each. These run while the engine
   builds.
3. `s2_build`: build the engine and the GPU test binary, then write a synthetic rank-16 adapter for LoRA tests.
4. `s3_correct`, fastest first: teacher-forced scores against Transformers for every new path (bf16, `--fp8`, GGUF,
   GGUF with the per-step path, 27B), the AMD LoRA kernels against the originals on the same adapter, then the GPU
   test suite per feature build.
5. `s4_perf SECTION...`: performance by named section (`base gguf fp8 mtp lora long tune`), run one at a time so the
   most important numbers land first. Each server start sleeps 6 s (the driver frees the previous process's VRAM)
   and every load test runs with thinking on to match the frozen vLLM numbers.

## Why it fits the hardware and the model

The cost structure drives it: a rented accelerator that bills by the hour, a vendor compiler that is slow on one
large translation unit, and a GPU that is only reachable through the rental. Anything decidable without the GPU
(syntax, codegen, register use, load scheduling, the other vendor's binaries) is cheaper on the workstation. On the
GPU, kernel labs give correctness and timing in minutes, long before an engine build and a model load would.

## Results

| Round | What happened | Rental |
|---|---|---|
| MI325X round 1 (2026-10-13) | builds on the droplet, apt and build surprises | 3.93 h, $14.94 |
| round 7 (2026-10-15), staged | correctness done at 16 minutes; GGUF 81 -> 215 tok/s at one request, FP8, drafts, faster adapter kernels measured; a new adapter shrink kernel written, lab-tested and measured inside the same rental | 0.70 h of a 2 h cap, about $2.68 |

What the staging caught before or early in round 7: the nonexistent `v_dot2c_f32_bf16` (local full build); FP8
weak at exactly 3 rows, the draft-verify width, fixed by routing 3 rows to the 4-row kernel (labs, minutes in);
AMD LoRA kernels faster only for small tiles, so prompt tiles keep the originals (labs); the persistent per-layer
kernel slower than separate kernels, 189 vs 175 us per layer (lab), settling that item without engine work.

## Tradeoffs and pitfalls

- **rsync keeps source mtimes.** After syncing edits, cargo said "up to date" because the build outputs were newer
  than the preserved timestamps. `touch` the synced files after every sync.
- **`pkill -f` can match its own shell.** A pattern that appeared in the command line of the shell running it
  killed the session; use anchored patterns, exact PIDs, or separate steps.
- **A wait loop on apt must not match permanent daemons.** One setup hung because its wait condition matched
  `unattended-upgrade-shutdown`, which never exits.
- **Editing a stage script with sed can cut it.** A sed range meant for one sweep also matched a flag elsewhere and
  removed the header, build and function start; write phases as separate files.
- **Bench tools need the same fallbacks as the engine.** `bench-gdn` called the NVIDIA-only `gdn_decode` and needed
  the engine's `gdn_recurrent` fallback on AMD; its default shared-memory config also exceeded the 64 KB LDS limit
  without `--split 2`.
- Changes merged by another session after the rental (background and on-demand adapter loading) were recorded as
  unverified on AMD rather than assumed to work.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<../hardware-os/single-source-cuda-on-hip.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)
- [Issue loads before any branch; branch-free selects](<../low-level-gpu/branch-free-loads-before-branches.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)
- [Rehydrate a rental box from scripts and HF/R2 with no unique data on it](<./reproducible-box-rehydration.md>)
- [One-command remote kernel experiment loop](<./fast-remote-kernel-iteration-loop.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)

<!-- END GENERATED REFERENCES -->
