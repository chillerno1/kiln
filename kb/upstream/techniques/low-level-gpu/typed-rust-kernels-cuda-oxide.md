---
id: typed-rust-kernels-cuda-oxide
name: Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch
category: low-level-gpu
secondary_categories:
  - serving-system
  - methodology
summary: Write GPU kernels in typed Rust compiled by NVIDIA's cuda-oxide (Rust MIR -> Pliron IR ->
  LLVM NVPTX -> PTX, then plain ptxas), keep C ABI kernel names by stamping generic kernels with
  macro_rules!, use ptx_asm! for anything without an intrinsic, and gate every build on zero stack
  and zero spills; all 350 pocket-engine kernels ported bit-exact, with the ~5% end-to-end gain
  coming from CUDA-level fixes made while porting, not from Rust.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - PTX via LLVM NVPTX
  - mma.sync m16n8k16
  - ldmatrix x1/x2/x4 (.trans)
  - cp.async commit/wait
  - sm_120a kind::mxf8f6f4.block_scale MMA (QMMA.SF)
  - shuffles / redux / vote
  - ptxas -v resource report
model_features: []
models:
  - Qwen3.5-9B (bf16, Q4_K_M GGUF, --fp8, --fp4)
  - Qwen3.6-27B Q4_K_M
  - Qwen3.5-0.8B
bottleneck: other
related:
  - force-unroll-keep-arrays-in-registers
  - unrolled-strided-vocab-loops-batched-loads
  - vector-width-global-accesses
  - sass-resource-build-gate
  - binary-image-parity-harness
  - stop-ptxas-load-reordering
  - load-cache-path-qualifiers
  - sass-assembler-construction
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "350/350 kernels, 604/604 parity cases bit-exact, engine score IDENTICAL (220/220
      positions); 9B Q4_K_M serve, 32 streams x 192 tokens: stock 3,468-3,527 -> Rust 3,668-3,696
      out tok/s (~+5%), from CUDA-level improvements applied while porting"
lineage:
  origin: NVIDIA's cuda-oxide (the cuda-oxide/ directory of NVIDIA/cuda-rust, Apache-2.0, alpha,
    created April 2026); the port, the check.sh gate, the merge-based incremental migration and the
    prelude plan are the project's SASS Lab work
  credit:
    - NVIDIA cuda-rust / cuda-oxide team
    - the project team
    - SASS Lab agent
  confidence: high
  source_urls:
    - https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/
    - https://github.com/NVIDIA/cuda-rust
    - https://rust-gpu.github.io/
    - https://www.phoronix.com/news/NVIDIA-CUDA-Oxide-0.1
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

SASS Lab asked whether the project's pocket-engine kernels, then CUDA C++ compiled by nvcc, could be written in typed
Rust without losing nvcc-level performance, as a step toward owning more of the compiler stack. cuda-oxide is
NVIDIA's experimental Rust GPU compiler: `rustc-codegen-cuda` finds `#[kernel]` items, lowers Rust MIR through
Pliron IR to LLVM, and emits PTX through LLVM's NVPTX backend. the project's port compiles that PTX with plain
`ptxas -O3 -arch=sm_120a` into one cubin that the engine loads by kernel name, exactly as it loaded the nvcc build.
Every one of pocket-engine's 350 kernels was ported and matched nvcc bit for bit.

## How it works

**Coverage.** Typed intrinsics exist for bf16/f16/fp8/int/sparse `mma.sync` m16n8k16, `ldmatrix` x1/x2/x4 with
`.trans`, `cp.async` with commit and wait, TMA, shuffles, redux and vote, and the sm_120a
`kind::mxf8f6f4.block_scale` MMA, which lowers to `QMMA.SF.16832.F32.E2M1.E4M3.E8` for all 25 type pairs. Everything
else goes through `ptx_asm!`: cache-hinted loads (`ld.global.nc.L1::no_allocate.v4`), `cvt.rn.bf16.f32`,
`cvt.f32.f16`, and `kind::mxf4nvf4` (m16n8k64, scale_vec 2X/4X; fits the macro but untested). `ptx_asm!` takes `%N`
operands, `in`/`out`/`inout`, the `h r l q f d n C` constraints, `clobber("memory")` and
`options(register_only, may_diverge)`, with at most 16 outputs and 16 inputs. Rust's own `asm!` is not supported.

**Generic kernels with stable names.** A generic `#[kernel]` is emitted only for instantiations a host call names,
under a hashed export name (`probe_generic_TID_fe1842c9...`). The port uses traits for quant formats and const
generics for tile sizes, and stamps each instantiation with `macro_rules!` so the C ABI names stay the same as the
C++ build's. `acc[MT/8]` needs `generic_const_exprs`, so tile sizes enter as `J = MT/8`. `#[device]` cannot go on
trait methods and forces `#[inline(never)]` on generic functions.

**Plan the port from a generated inventory.** Before any Rust was written, `kernels/tools/inventory.py` built
`kernels/INVENTORY.md` and `inventory.json` from the sources (`nvcc -E`), the sm_120a and compute_90a PTX and
`cuobjdump -elf` of the reference cubin, and checked that every kernel's source parameters, PTX `.param` list and
`EIATTR_KPARAM_INFO` agree in count, order and size (0 problems over 350 entry points). It sorted the 350 kernels
into 25 families with an effort estimate each, and showed that 266 of them are one decoder trait times four generic
kernels (19 ggml formats x dequant, embed, 4 qmma tile sizes, 8 qgemv row counts), so porting 19 decoders once
covered three quarters of the image. Its estimate was two to three weeks for the small families and three to four
more for the mma.sync/ldmatrix-heavy ones; five parallel porting agents sharing the GPU through a lock
finished all 350 on 2026-10-13, the day the inventory was made (status sweep transcript 713076d8, 23:28 UTC).

**Build and gate (`kernels/oxide/check.sh`).**

1. `cargo oxide build --arch sm_120a` -> `pe_kernels.ptx`.
2. `ptxas -O3 -arch=sm_120a -v`, then parse the report: FAIL on any stack frame or spill, WARN when a kernel uses
   more than 25% more registers than its nvcc original. Kernels in `gate-waivers.txt` (3 shapes the engine does not
   use, where nvcc spills too) report WAIVED.
3. `kernels/merge/merge.sh` builds a hybrid image (Rust kernels plus the remaining CUDA ones) for incremental
   porting; the spike's `merge_ptx.py` renames the nvcc entries the oxide PTX defines to `<name>__nvcc` and appends
   the oxide module, so one ptxas run gives one image.
4. A parity harness runs the reference corpus cubin against the candidate image (`--strict`: bit-exact).

**Toolchain isolation.** The kernels live in their own crate with a `rust-toolchain.toml` and an exact git rev of
cuda-oxide. The product is PTX and a cubin, so pocket-engine's stable host build (Rust 1.98, `unsafe_code = "deny"`)
never sees the nightly. The recommended integration keeps pocket-engine's cudarc plus raw `cuLaunchKernel` and name
lookup rather than cuda-oxide's own typed launch runtime (`cuda-core`), which would be a second CUDA host stack.

## Why it fits the hardware and the model

Every route to an NVIDIA GPU ends in ptxas, so a front end only needs to produce PTX that ptxas schedules as well as
nvcc's. LLVM's NVPTX output did that: within -4% to +9% of nvcc on decode-shaped kernels in the spike, and
bit-exact once FMA contraction order was pinned. The language buys typed generics, traits for quant formats and
monomorphization, which pocket-engine's many quant-format kernel variants use heavily. The model does not matter.

## Results

All on RTX 5090 (sm_120a), CUDA 13.4, driver 615.71, cuda-oxide at [NVIDIA/cuda-rust](<https://github.com/nvidia/cuda-rust>) `bc46b1f` with
`nightly-2026-10-11`.

| Check | Result |
|---|---|
| Kernels | 350 of 350 in inventory.json, no placeholders |
| No-stack/no-spill gate | clean except 3 waived unused shapes |
| Parity harness `--strict` against the nvcc corpus cubin | 604/604 bit-exact; 4 skipped (Hopper-size flash shapes need >99 KB smem) |
| Engine `score` (9B bf16, 9B Q4_K_M, 9B `--fp4`) | IDENTICAL, 220/220 positions each |
| Per-family images | IDENTICAL on 9B bf16 / `--fp8` / `--fp4` / `--kv-fp8` / `--mtp 2`, 27B Q4_K_M and 11 GGUF quant types |
| Greedy completions, `serve`, 32 requests | identical to stock |

End-to-end decode, `pocket-engine serve`, 9B Q4_K_M, 32 streams x 192 tokens, runs interleaved stock/Rust:

| Image | Output tok/s |
|---|---|
| stock nvcc corpus cubin | 3,468 / 3,509 / 3,527 (one 2,450 outlier from a desktop GPU spike excluded) |
| Rust | 3,696 / 3,677 / 3,668 / 3,689 |

About +5%. The per-kernel gains came from CUDA-level improvements applied while porting, all bit-exact: qmma
prefetch with unroll 8, qtile byte-permute decode and activation pipelining, qgemv activation prefetch, and
sample's 4-wide loads (see [unrolled-strided-vocab-loops-batched-loads](<./unrolled-strided-vocab-loops-batched-loads.md>)). Rust itself contributed no speedup.
In the spike, LLVM's scheduling beat nvcc on `qfp4_64` by 1.6x by hoisting activation loads ahead of the QMMAs, at
252 vs 168 registers.

Known slower than CUDA, none on the default 9B Q4_K_M decode path: `qtile_q4_0_32` 4.6%, `attn_prep` (FP8 cache,
prefill) 7%, `gdn_scan1` 3-6% (prefill), qgemv rows 5-6 about 1.18x (only above the default `POCKET_GEMV_ROWS`),
some q2_k/q3_k shapes, the iq lookup-table formats (iq2_xxs, iq3_xxs, iq3_s) 1.1-1.3x, `fp8_weights_block`
(Hopper layout only) and `nvfp4_to_tiles` (once at load).

## Tradeoffs and pitfalls

- **Silent performance cliffs.** LLVM left `for r in 0..R` loops rolled, so per-row arrays went to local memory
  (128-408 B stack frames in qfp4 and rmsnorm, 1 of 8 MMAs per step in the PTX). `#[unroll]` works only on counted
  `while` loops inside `#[kernel]`/`#[device]` bodies; the port's `ufor!` macro expands to such a loop with the
  doc-hidden unroll marker. Big closures called twice were emitted as `.func` and passed `acc` through local
  memory; `#[inline(always)]` on the closure fixed it. No error is produced; only `ptxas -v` stack frames or
  `ld/st.local` counts show it, hence the gate (see [force-unroll-keep-arrays-in-registers](<./force-unroll-keep-arrays-in-registers.md>)).
- **FMA contraction order.** In sums of products starting from zero, LLVM fuses multiply-adds in a different order
  from nvcc. Random harness rows hid it (rmsnorm); the 9B engine check caught it (172/220 positions identical before
  the fix). Use explicit `fma` calls or inline PTX for the multiply.
- **Division.** Signed or `usize` division adds overflow checks, panics and 64-bit slow paths; use u32 plus
  `assert_unchecked`.
- **`&&` in selects becomes branches;** use `&`.
- **No noalias on raw pointers.** They lower to `.param .u64 .ptr .align 1` and plain `ld.global`, losing the
  read-only path. `&[T]` parameters carry noalias + readonly and give `ld.global.nc` but change the ABI to
  (ptr, len) and add bounds checks (`--unchecked-indexing` removes them). The port uses `ptx_asm!` `.nc` load
  helpers.
- **Vector width follows alignment.** `[u32; 2]` has align 4 and splits into two LDG.32; see
  [vector-width-global-accesses](<./vector-width-global-accesses.md>).
- **bf16 helpers.** `f32_to_bf16` truncates and `_rne` is integer emulation, so round-to-nearest conversions go
  through `ptx_asm!`.
- **libdevice `sinf`/`cosf`** put the Payne-Hanek product in local memory; a `sincosf()` with register selects
  replaced them.
- **Timing through merged images lies.** `merge.sh`'s `ptxas -c` plus nvlink (`-rdc`) changes register allocation
  on both sides; the CUDA rmsnorm prefill-mx8 alone got 1.17-1.25x slower. Time standalone builds or compare against
  an `-rdc` build of unmodified CUDA (`REF=rdc`).
- **Toolchain churn.** The nightly pin moved from `nightly-2026-08-28` to `nightly-2026-10-11` after 6 weeks, and
  that bump touched 1,506 files upstream. The backend uses `rustc_private`, so it can never run on a newer nightly
  than upstream supports. The project is alpha, with about 150 commits in the month before the spike. Budget a
  toolchain bump every couple of months, and keep the generated PTX checkable in.
- **Scaffold and docs lag.** `cargo oxide new` pointed at the old `NVlabs/cuda-oxide` repo; rustup installation
  shadowed the system cargo on the project's PATH and had to be relinked to the system toolchain.
- **Preserved reference bug.** pocket-engine's CUDA q5_0 decoder mixes `int` with unsigned `qh`, so weights below 16
  decode to about 4.29e9 x d. Both sides keep it for parity; fix both together.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Introducing CUDA Rust: Two Tracks for Writing GPU Kernels | NVIDIA Technical Blog](<https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/>)
- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [NVIDIA Releases CUDA-Oxide 0.1 For Experimental Rust-To-CUDA Compiler](<https://www.phoronix.com/news/NVIDIA-CUDA-Oxide-0.1>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<./force-unroll-keep-arrays-in-registers.md>)
- [Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels](<./unrolled-strided-vocab-loops-batched-loads.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<../methodology/binary-image-parity-harness.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<./load-cache-path-qualifiers.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)

<!-- END GENERATED REFERENCES -->
