---
id: sass-resource-build-gate
name: Zero-spill / register build gate before timing
category: methodology
secondary_categories:
  - low-level-gpu
summary: Fail any kernel candidate whose ptxas report shows a stack frame or spills, warn on
  register growth over the reference compiler, and inspect cuobjdump/nvdisasm output, before
  spending a timing run, because local-memory slowdowns produce no compiler error.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - ptxas -v resource usage (registers, smem, stack frame, spill stores/loads)
  - cuobjdump -sass
  - nvdisasm control-flow and register-liveness views
model_features: []
models:
  - Qwen3.5-9B / Qwen3.8 kernel corpus (pocket-engine)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - verify-emitted-code-before-inferring
  - hand-sass-headroom-gate
  - launch-bounds-register-cap-occupancy
  - force-unroll-keep-arrays-in-registers
  - move-thread-arrays-to-lds-to-avoid-spill
  - runtime-kernel-image-swap
  - profile-on-real-hardware-first
  - ncu-executed-instruction-census
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: gate clean on all Rust (cuda-oxide) kernels except 3-4 unused shapes waived where nvcc
      spills too; caught every rolled-loop and outlined-closure regression
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: suggested as a cheap per-candidate gate before timing runs; adoption as a spill gate not
      evidenced (the SASS-hash check of invariant 13 was adopted)
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: "examples: FP32 scratch interleave 24 B stack/31 LDL/41 STL; WST128 168 regs/16 B stack;
      19th-warp credit publisher 96-112 B stack; compact WGS loop 592 B stack/2468 LDL"
lineage:
  origin: Spill/register inspection with ptxas -v, cuobjdump and nvdisasm is standard NVIDIA toolchain
    practice. SASS Lab's hard gate was built because NVIDIA's cuda-oxide (Rust to PTX via LLVM)
    silently sends unrolled-loop and closure misses to local memory; the Muse suggestion came from a
    @gpusteve thread on build-inspection tools.
  credit:
    - NVIDIA cuda-rust / cuda-oxide team
    - the project team
    - SASS Lab session (Claude)
    - "@gpusteve"
    - "@gauravisnotme"
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/wafer-ai/gpu-perf-engineering-resources
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
    - https://x.com/gauravisnotme/status/2115611042969792785
    - https://x.com/gpusteve/status/2115614314644295988
---

## What it does

A kernel that spills registers to local memory, or gets a stack frame because the compiler could not keep an array
or a closure in registers, still compiles and still produces correct results. It just runs slower, sometimes by a
lot, and nothing in the build says so. This gate reads the compiler's resource report for every kernel before any
timing run and fails the build on any stack frame or spill, and warns when a kernel's register count grows more than
25% over the reference build. A failing candidate never reaches the GPU. Disassembly (`cuobjdump -sass`, `nvdisasm`
control-flow and liveness views) is the follow-up when the gate trips.

## How it works

SASS Lab's `kernels/oxide/check.sh` (commit [revision omitted], 2026-10-13):

1. `cargo oxide build --arch sm_120a` produces `pe_kernels.ptx` from the Rust kernels.
2. `ptxas -O3 -arch=sm_120a -v` compiles it and writes the resource report to `build/ptxas.txt`.
3. A Python step walks the report: for each `Compiling entry function '<name>'`, it parses `N bytes stack frame, N
   bytes spill stores, N bytes spill loads`. Any non-zero value is FAIL, unless the kernel is listed in
   `gate-waivers.txt` (name, then reason), which reports WAIVED. Register counts are compared with the nvcc original
   recorded in `kernels/inventory.json`; more than 25% growth is WARN.
4. Gate failures are fatal only for kernels selected by the harness filters (`--family`, `--kernel`); with no
   filters every kernel counts. Others are reported but don't block that run.
5. Unless `GATE_ONLY=1`, the script then merges the Rust kernels into a complete image (`kernels/merge/merge.sh`) and
   runs the parity harness against the corpus cubin.

Waivers are allowed only for shapes the engine does not use on sm_120 where nvcc itself also has a stack frame. The
current list: `attn_paged_g8` (G8 unused by Qwen3.5/3.8; 255 registers at 128 threads, nvcc frame 8 B),
`attn_paged8_g8` (nvcc frame 80 B), `attn_group_g6_t2_k32` and `attn_group8_g6_t2_k32` (a Hopper-size shape that
needs more than 99 KB of shared memory; 384 threads cap registers at 168, nvcc frame 32 B).

The Muse version, as recommended on 2026-10-29: run `nvcc -Xptxas -v` for registers, shared memory and spill
loads/stores per candidate, `cuobjdump -sass` for the instructions, and `nvdisasm` for control-flow and
register-liveness views, all before a timing run.

## Why it fits the hardware and the model

Register spills go to local memory, which lives in DRAM behind L1, so a spilling inner loop turns register traffic
into memory traffic; in bandwidth-bound decode kernels that competes directly with the weight stream. The gate costs
seconds per build. It matters most for compilers that are less mature than nvcc (cuda-oxide's Rust to LLVM to NVPTX
path) and for kernels near the register limit, where small source edits flip the allocation.

## Results

- **SASS Lab:** the gate stayed clean on every ported Rust kernel family except the waived unused shapes
  (`kernels/oxide/RESULTS.md`: "clean, except 3 unused shapes waived where nvcc spills too"), and it caught every
  rolled-loop and outlined-closure regression during the port. The fixes it forced: `ufor!` unrolling macros,
  `#[inline(always)]`, and swapping loop order.
- **Muse:** recorded as a recommendation from the X Digest research note. The Muse team's related, adopted check is
  `MODEL.md` invariant 13: a variant must change the emitted code before it is timed (`-maxrregcount` overridden by
  `__launch_bounds__`, and `-Xptxas -O2`, produced byte-identical SASS for the MoE), so the box SASS of every variant
  is hashed first.
- **Muse Codex attention team (Oct 24-25):** every candidate got one bounded CPU compile and a mandatory zero-spill
  gate before any GPU lease, and the gate closed four builds without a timing run: register-redistributed warp
  specialization (entry 80 / producer 32 / consumer 104 registers; ptxas reported 104-byte stack, 164-byte spill
  stores and 244-byte spill loads even though cuobjdump's LOCAL field read 0), its streaming-producer follow-up (spills
  cut to 44/84 bytes, still failing), the fixed cross-request schedule (128 registers, 288-byte stack, 784/672 bytes
  of spill stores/loads) and the shared-reference single-entry kernel (128 registers, 1,636/828 bytes). The same team
  also used the compiled SASS as a pre-GPU gate on instruction counts: the row-ring slot-carry change was predicted
  to remove 1-3 integer instructions per refill and compiled to 5 more, so it was killed before timing.

**Muse decode layer examples (Nov 2-3, 2026).** Interleaved FP32 scratch tiles (24 B stack, 31 LDL, 41 STL), FP32 WST128 attention (168 registers, 8-16 B stack), disjoint per-CTA split contributions (96 B stack), two physical WGS groups (168 registers, 32 B stack, 86 LDL), a 19th credit-publishing warp (96-112 B stack, 57-254 LDL/STL) and a compact-segment PTX WGS loop (592 B stack, 2468 LDL, 256 wait0) were all excluded before GPU time.

## Tradeoffs and pitfalls

- **cuobjdump's LOCAL 0 does not mean no spills.** In the Muse WS build the resource summary read LOCAL 0 while ptxas
  and the SASS (LDL/STL) showed spills; gate on the ptxas report and the SASS, not on that field.

- **Spills are not always worse than the alternative.** The gate is a hard rule for the shapes the engine uses; it
  needs a waiver mechanism for shapes where even nvcc spills, and each waiver should say why.
- **ptxas reports per entry function,** so device functions inlined differently in a merged image can change
  allocation. SASS Lab found that timing through merged images (`ptxas -c` plus nvlink) changes register allocation
  on both sides; time standalone builds.
- **Register growth is a warning, not a failure.** More registers can be fine if occupancy does not drop; check the
  occupancy cliff for the block size.
- **The gate checks resources, not correctness or speed.** It runs before the parity harness and the timing run, not
  instead of them.
- **Profiling access varies by provider.** On Modal nsys works but ncu fails (@gauravisnotme), so competitors there
  profile blind (the same thread put one entrant at about $700 of Modal spend, another at $300); the Muse pods
  ran ncu, and a build-time gate works everywhere.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [wafer-ai/gpu-perf-engineering-resources](<https://github.com/wafer-ai/gpu-perf-engineering-resources>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)
- [Post by @gauravisnotme](<https://x.com/gauravisnotme/status/2115611042969792785>)
- [Post by @gpusteve](<https://x.com/gpusteve/status/2115614314644295988>)

## Related techniques

- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<../low-level-gpu/force-unroll-keep-arrays-in-registers.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<../low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Runtime kernel image swap via env var for in-engine A/B](<./runtime-kernel-image-swap.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)

<!-- END GENERATED REFERENCES -->
