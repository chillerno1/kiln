---
id: per-arch-native-build-targets
name: Per-architecture native build targets with compatibility keys
category: hardware-os
secondary_categories:
  - serving-system
  - low-level-gpu
summary: Compile the engine once per exact GPU target (sm_89, sm_120a, gfx942, gfx950) selected at
  build time, in a digest-pinned build container, and tag each artifact with a compatibility key
  over source, toolchain and target that the deploy side matches to host GPUs; on AMD, a build-time
  arch variable also has to handle format differences such as gfx950 reading FP8 as OCP e4m3 instead
  of gfx942's FNUZ.
hardware:
  - L4 / RTX 4090 (sm_89)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - AMD MI325X (gfx942)
  - AMD MI350X (gfx950)
hardware_features:
  - arch-specific SASS and PTX targets ('a'-suffixed targets for >= sm_90)
  - HIP code objects per gfx target
  - "FP8 encodings: FNUZ (gfx942) vs OCP e4m3 (gfx950)"
model_features: []
models:
  - Qwen3.5 0.8B / 2B / 4B (switchyard native engine)
  - DeepSeek-V4.1-Flash-1017 (dsx AMD backend)
bottleneck: other
related:
  - cuda-toolkit-pin-and-arch-fallbacks-volta
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - prune-foreign-arch-cubins
  - per-model-engine-builds
  - prebaked-compile-cache-per-gpu
  - exact-driver-bake-parity-gate
  - native-single-binary-engine
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: One CPU-only invocation in the digest-pinned CUDA 13.0 Ubuntu 24.04 image produced sm_89 and
      sm_120a sets (3 executables, 11-12 PTX, 11-12 cubins, 1 static archive each; 52-56 file hashes
      verified); SM120a build matched the accepted F32 binary on all 48 rows / 1,536 token IDs on an
      RTX 5090
  - project: dsx
    status: opt-in
    date: 2026-11-05
    result: "gfx942 kernels disassemble identically to the previous build; author's MI350X run: KL
      0.0505 / 0.0507, decode 114.6 / 110.5 tok/s at 4K / 256K context, server 90 tok/s (drafts
      off), 181-182 tok/s (drafts on). Not run on AMD hardware in the project's review."
lineage:
  origin: The explicit multi-target list follows llama.cpp's CUDA CMake pattern
    (CMAKE_CUDA_ARCHITECTURES), which the project team pointed to; the per-target matrix, receipts
    and compatibility keys are switchyard's own design (Codex sessions). dsx's DSX_AMD_ARCH and the
    FNUZ/OCP fix are by outside contributor Yago (PR the project team/dsx#29).
  credit:
    - llama.cpp / ggml-org
    - the project team
    - switchyard Codex sessions
    - Yago (yagop, the project team/dsx#29)
    - Hugging Face Candle (single-target CUDA_COMPUTE_CAP build)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html
    - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/CMakeLists.txt
    - https://github.com/huggingface/candle/blob/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-kernels/build.rs
---

## What it does

An engine that will run on several GPU generations can ship one fat binary with code for every target, or PTX that
the driver JITs on each new host, or one artifact per target. switchyard (the project's Rust serving scheduler and native
Qwen engine) chose one artifact per exact target, built in a pinned container, each with a receipt and a
compatibility key that says exactly which source, toolchain and target produced it. The deploy side then picks the
artifact that matches the host GPU's compute capability.

dsx's AMD backend does the same thing in miniature: a build-time variable picks the HIP target, and the PR that added
the second target also had to fix a numeric format difference between the two chips.

## How it works

**switchyard build matrix** (`scripts/build-native-gpu.py`, 2026-10-11):

- `--arch` is repeatable and has no default: values are compiler targets (`89`, `90a`, `120a`), never "detect the
  attached GPU". Targets at or above 90 need an explicit suffix because the pinned Candle compiler helper would
  otherwise add one.
- Candle's build script resolves one architecture per build through `CUDA_COMPUTE_CAP`, so the job runs a separate
  Cargo build per target, each in its own build directory, producing PTX, Candle's static CUDA archive `libmoe.a`,
  optional standalone cubins, and the engine, bake and bench executables.
- Every output is inspected (PTX target and ISA version, `cuobjdump` on the archive, ELF checks on cubins). A target's
  `build.json` appears only after all its files pass; the top-level `build.json` only when every target succeeds. A
  failed job leaves `failure.json` and no matrix receipt.
- `build-native-gpu-container.py` runs the same job inside
  `nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a5...`, with no GPU devices, from a read-only `git archive`
  snapshot of a committed tree (uncommitted changes under the crates are rejected). It records OS release, packages,
  libc, rustc and nvcc identities, and assembles a runtime directory per target with the CUDA toolkit and C++ runtime
  libraries but never driver libraries or `libcuda` stubs.

**Compatibility key.** Each target's key hashes: the source commit and a content hash of engine, native-kernel and
Candle inputs; `Cargo.lock` and the Candle/Cudaforge/Cudarc versions; the exact `sm_XX` or suffixed target; Rust
target, rustc, host libc and C++ identity; CUDA compiler, assembler and inspection-tool hashes; builder identity and
Cargo configuration; the build-job hash and output mode. A separate `compiler_cache_key` drops the commit label and
export mode so a docs-only commit can reuse compiled outputs. The runtime receipt keeps the physical capability
(`8.9`, `12.0`) apart from the compiler target (`compute_89`, `compute_120a`).

**dsx AMD** (`amd/build.rs`, commits [revision omitted] and 4cf6700 by Yago, 2026-11-05): `DSX_AMD_ARCH` picks the HIP target,
defaults to `gfx942`, and is validated on every build path (`build.rs` asserts `gfx942 | gfx950`; `kbuild.sh` exits
with an error otherwise). gfx950 reads the same FP8 byte as OCP e4m3, at twice the value gfx942's FNUZ encoding gives
it, so the gfx942 kernels compiled for gfx950 but computed wrong results. The fix keeps kernels and stored bytes in
the FNUZ domain and converts at the hardware builtins in `kernels/common.h`: converters scale by 2 and 1/2, and an MFMA
of two FP8 operands by 1/4.

## Why it fits the hardware and the model

Architecture-specific targets (`sm_90a`, `sm_100a`, `sm_120a`) unlock features such as wgmma and tcgen05 but are not
forward compatible the way plain PTX is; NVIDIA's Blackwell compatibility guide documents the limits. Building an
exact target per GPU avoids relabeling a suffixed artifact as a universal fallback. Per-target artifacts also keep
each binary small and make the receipt meaningful: the deploy side knows which binary ran on which GPU.

## Results

| Project | Conditions | Result |
|---|---|---|
| switchyard CPU receipt | local build, source 600d6dd, CUDA 13.4 | sm_89 and sm_120a sets, 52 exported hashes verified; serving binary embeds only its own PTX target |
| switchyard Ubuntu receipt | CUDA 13.0 Ubuntu 24.04 pinned image, CPU-only | separate SM89 / SM120a targets and runtime closures; serving binary SHA-256 recorded per target |
| switchyard paged engine | source aa67c22, same image | 12 PTX, 12 cubins, 1 archive, 3 executables per target; runtime 832,088,032 B (SM89) / 856,977,504 B (SM120a) |
| switchyard SM120a generation check | RTX 5090, driver 615.71.09, Ubuntu CUDA 13.0 binary vs accepted Arch CUDA 13.4 F32 binary | 48 rows and 1,536 output token IDs identical across 0.8B / 2B / 4B |
| dsx gfx950 (author's run) | one MI350X VF under KVM, 24 vCPUs, ROCm 10.1, Linux 7.0 | Lucebox eval KL 0.0505 / 0.0507, top-1 90.65% / 90.38%; decode 114.6 / 110.5 tok/s at 4K / 256K; server 90 tok/s drafts off, 181-182 tok/s drafts on |

## Tradeoffs and pitfalls

- Shipping cubins next to PTX does not by itself remove driver JIT: switchyard's pinned Candle loader reads embedded
  PTX, so the standalone cubins are inspection outputs until a loader change consumes them. The harvest note that
  native builds "reduce JIT need to zero" overstates it.
- A compile receipt is not acceptance. Every new binary identity needs its own driver-cache bake, numerical gate and
  serving check on each GPU and driver; earlier caches and measurements cannot be relabeled.
- PTX ISA version follows the toolkit (CUDA 13.4 emitted PTX ISA 9.4); an older driver may not load it.
- A local Arch build does not establish Ubuntu ABI compatibility; build release binaries in the serving base image's
  family.
- New targets can change numeric formats, not just instruction sets (gfx950's OCP FP8). A target that compiles is not
  a target that is correct; the dsx PR checked that gfx942 output disassembles identically before and after.
- dsx's Docker image and `box/setup.sh` still build and install for gfx942 only; gfx950 needs its own ROCm 10.1
  packages and `linux-firmware-amd-graphics`, without which `amdgpu` fails at boot on that GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [1. Blackwell Architecture Compatibility — Blackwell Compatibility Guide 13.5 documentation](<https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/CMakeLists.txt>)
- [huggingface/candle](<https://github.com/huggingface/candle/blob/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-kernels/build.rs>)

## Related techniques

- [Pin CUDA 12.9 for sm_70 and guard Ampere-only kernels with fallbacks](<./cuda-toolkit-pin-and-arch-fallbacks-volta.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Prune cubins for other GPU architectures from the serving runtime](<../serving-system/prune-foreign-arch-cubins.md>)
- [Per-model engine images when no released engine supports an architecture](<../serving-system/per-model-engine-builds.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<../serving-system/prebaked-compile-cache-per-gpu.md>)
- [Exact-driver bake hosts with cross-GPU generation parity gate](<../serving-system/exact-driver-bake-parity-gate.md>)
- [Native single-binary inference engine with no Python on the serving path](<../serving-system/native-single-binary-engine.md>)

<!-- END GENERATED REFERENCES -->
