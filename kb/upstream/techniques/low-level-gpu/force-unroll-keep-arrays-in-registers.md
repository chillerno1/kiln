---
id: force-unroll-keep-arrays-in-registers
name: Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)
category: low-level-gpu
secondary_categories: []
summary: In cuda-oxide (Rust -> LLVM -> NVPTX) kernels, LLVM silently left small fixed-count loops
  rolled and big closures outlined, so per-row and per-step arrays and MMA accumulators went to
  local memory (128-408 B stack frames, 1 of 8 MMAs per step in the PTX). The fix is a `ufor!` macro
  that expands to a counted while loop carrying the unroll marker, `#[inline(always)]` on closures,
  a loop-order swap for huge nests, and hand-unrolling with the remainder loop first; a CI gate on
  0-byte stack frames catches regressions.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - register file
  - local memory (stack frames, ld.local / LDL)
  - mma.sync m16n8k16 accumulators
model_features: []
models:
  - Qwen3.5-9B Q4_K_M (pocket-engine kernel corpus)
bottleneck: other
related:
  - typed-rust-kernels-cuda-oxide
  - move-thread-arrays-to-lds-to-avoid-spill
  - launch-bounds-register-cap-occupancy
  - per-format-kernel-specialization
  - unrolled-strided-vocab-loops-batched-loads
  - grid-constant-kernel-params
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "removed 128-408 B stack frames in qfp4 and rmsnorm and restored 8 of 8 MMAs per step; qgemv
      R=1 unrolled by 4 (remainder first): q8_0_1 and iq1_s_1 x1.14 / x1.25 -> x1.00 of nvcc, q4_0_1
      x0.59, q2_k_1 x0.68; qmma 194/194 bit-exact with a clean ptxas gate"
lineage:
  origin: The failure mode is generic LLVM loop-unroll and inlining behavior; the `ufor!` macro, the
    remainder-first manual unroll and the 0-stack CI gate are original to the sass-lab cuda-oxide
    port (the project's SASS Lab session, 2026-10-13). The toolchain is NVIDIA's cuda-oxide, whose
    doc-hidden `__unroll_config::<0>()` marker `ufor!` emits.
  credit:
    - NVIDIA cuda-rust / cuda-oxide team (toolchain)
    - the project team (pasted the cuda-oxide leads)
    - sass-lab Claude session (port and fixes)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/NVlabs/cuda-oxide
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

A GPU kernel keeps small arrays (per-row accumulators, per-step fragments, a decoded weight block) in registers only
if every index into them is a compile-time constant. That requires the loops over those arrays to be fully unrolled.
nvcc does this reliably with `#pragma unroll`. When the same kernels were ported to Rust with NVIDIA's cuda-oxide
(rustc MIR -> Pliron IR -> LLVM IR -> NVPTX -> ptxas), LLVM often left the loops rolled. The arrays then lived in local
memory: stack frames of 128-408 B in qfp4 and rmsnorm, `ld.local` / `st.local` in the inner loop, and only 1 of 8 MMAs
per step left in the PTX. Nothing warns. The compiler reports success and the kernel is just slower.

This page collects the fixes the sass-lab port used to force the unrolling and inlining that nvcc would have done.

## How it works

**1. A counted-while unroll macro.** cuda-oxide's `#[unroll]` attribute works only inside `#[kernel]` / `#[device]`
bodies and only on counted `while` loops. On a `for` loop it warns "no recognized induction variable" and does
nothing. The port added `ufor!`:

```rust
macro_rules! ufor {
    ($i:ident in 0..$n:expr => $body:block) => {{
        let mut $i: usize = 0;
        while $i < $n {
            unroll!();          // emits cuda_device::thread::__unroll_config::<0>(), what #[unroll] emits
            $body
            $i += 1;
        }
    }};
}
```

Because the marker is a function call rather than an attribute, the macro also works in plain generic helper
functions, where `#[unroll]` is not accepted. Every `for r in 0..R` and `for s in 0..8` over register arrays becomes
`ufor!(r in 0..R => { ... })`.

**2. Force closures inline.** qfp4's `compute` closure is called twice. For J >= 2 LLVM emitted it as a separate
`.func` and passed the accumulator array `acc` through local memory. Marking the closure `#[inline(always)]` fixed it.
On a closure expression this needs `#![feature(stmt_expr_attributes)]`.

**3. Keep huge unrolled bodies small enough to unroll.** A `ufor!` with a very large body can still stay rolled. The
flash-attention P.V nest at k32/k64 did. Swapping the loop order (column tiles outside, key steps inside) made the inner
body small enough. In gdn_scan, the state-update loop over 8-column tile pairs was flattened into one `ufor!`
(the tested revision).

**4. Hand-unroll with the remainder first.** LLVM's runtime unroll of a loop with an unknown trip count puts the
remainder loop after the main unrolled loop. That keeps the remainder's inputs live across the whole main loop, and
ptxas spills them. The quant kernels unroll by hand instead, remainder first:

```rust
let mut s = s0;
while s < s1 && (!F::QMMA_UNROLL || (s1 - s) % 4 != 0) { step(s); s += 1; }   // remainder
while F::QMMA_UNROLL && s < s1 { step(s); step(s + 1); step(s + 2); step(s + 3); s += 4; }
```

The software-pipelined path does the same with an unroll of 8. Formats choose per format: `QMMA_UNROLL = false` for
iq3_xxs and iq4_xs, which ptxas spills when unrolled at their 40-register budget. A second flag, `REMAT_ROWS`,
recomputes the two row pointers in every K step instead of keeping them live, for formats that otherwise spill one.
The output coordinates are recomputed from fresh special-register reads after the K loop for the same reason.

**5. Gate on it.** The only signal is `ptxas -v` ("bytes stack frame") or `kstats.py` showing `ld/st.local`. The port
made `check.sh` fail on any nonzero stack frame and on a per-kernel register budget, and diffed instruction mixes
against the nvcc build while both existed.

## Why it fits the hardware and the model

Registers are the only storage fast enough for MMA accumulators and decoded fragments. Local memory goes through L1
and, on a spill-heavy loop, adds load latency to every step of a kernel that is otherwise bound by the weight stream.
The quantized GEMV/GEMM kernels here (q4_k, q5_k, q6_k, iq formats on a Qwen3.5-9B corpus) have small fixed loop
counts (rows R, steps per block, J activation columns) that should always unroll, which is why the failure is so
costly when it happens.

## Results

All on RTX 5090, cuda-oxide build vs the nvcc build of the same kernel, from the sass-lab port:

| Kernel | Before fix | After fix |
|---|---|---|
| qfp4, rmsnorm | 128-408 B stack frames, 1 of 8 MMAs per step in PTX | 0 B stack, all MMAs present |
| qgemv R=1, q8_0_1 / iq1_s_1 | x1.14 / x1.25 of nvcc time (slower) | x1.00 (unroll by 4, remainder first) |
| qgemv R=1, q4_0_1 / q2_k_1 | n/a | x0.59 / x0.68 of nvcc time |
| qgemv R=2 unrolled | | up to 19% slower on iq formats, so only R=1 is unrolled |
| qmma family | spills on some formats | 194/194 bit-exact, ptxas gate clean (the tested revision) |

The pipelined qmma (Q4_K / Q5_K / Q6_K, unroll 8, remainder first, the tested revision) went to x0.78-0.81 of nvcc on
qmma_q5_k_32 (was x1.12), x0.68-0.79 on q4_k_64 (was x1.06-1.13) and x0.82-0.99 on q6_k_64 (was x1.19-1.35), all
bit-exact (standalone-ptxas image vs the corpus cubin, 9B ffn_down). Part of that gain is the pipelining
itself, not only the unroll.

## Tradeoffs and pitfalls

- Unrolling is not free. Unrolling R=2 qgemv lost up to 19% on iq formats, and iq3_xxs / iq4_xs keep the K loop
  rolled because the unrolled body spills at 40 registers. Decide per format and measure.
- `ufor!` relies on a doc-hidden marker in cuda-oxide. The spike notes ask upstream for `#[unroll]` on `for` over
  ranges and in non-`#[device]` functions. Pin the toolchain.
- The same port hit related LLVM traps: signed or `usize` division adds overflow checks, panics and 64-bit slow paths
  (use u32 plus `assert_unchecked`); `&&` in selects becomes branches (use `&`); FMA contraction order differs from
  nvcc in sums of products starting from zero (use explicit `fma`).
- Time standalone builds. Linking through merged images (`ptxas -c` plus nvlink) changes register allocation on both
  sides.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/nvidia/cuda-rust>) — [Citation 1](<https://github.com/NVIDIA/cuda-rust>), [Citation 2](<https://github.com/NVlabs/cuda-oxide>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<./move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Compile the expert GEMV body separately per weight format](<../gemm-gemv/per-format-kernel-specialization.md>)
- [Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels](<./unrolled-strided-vocab-loops-batched-loads.md>)
- [const __grid_constant__ kernel parameter structs](<./grid-constant-kernel-params.md>)

<!-- END GENERATED REFERENCES -->
