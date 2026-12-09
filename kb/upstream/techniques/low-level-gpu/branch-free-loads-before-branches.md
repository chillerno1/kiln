---
id: branch-free-loads-before-branches
name: Issue loads before any branch; branch-free selects
category: low-level-gpu
secondary_categories:
  - hardware-os
  - linear-attention-ssm
summary: A branch between a load and its use (a row-end check, an optional residual add, a
  short-circuit && in a select, a per-element type switch) makes AMDGPU and LLVM-based CUDA
  compilers wait for each load before the next, turning one memory round trip into several; load
  unconditionally from valid addresses, use & instead of && in selects, hoist type and flag branches
  outside unrolled loops by versioning the kernel, and check the emitted ISA for serialized waits.
hardware:
  - MI325X (gfx942)
  - RTX 5090 (sm_120a)
hardware_features:
  - s_waitcnt vmcnt placement
  - wave64 reductions
  - predication and SEL
  - predicated st.global via inline PTX
  - load batching in nvcc/LLVM
model_features:
  - RMSNorm with optional fused residual add
  - Gated DeltaNet recurrent state (f32 or bf16)
  - M-RoPE axis select
  - MTP input with optional x
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.5 9B/27B kernels (sass-lab cuda-oxide port)
bottleneck: latency/launch
related:
  - 32-bit-index-and-address-arithmetic
  - template-trip-count-instead-of-predicated-mma
  - compile-time-shape-specialization
  - stop-ptxas-load-reordering
  - amd-xcd-l2-coherence-and-fence-cost
  - single-source-cuda-on-hip
  - in-kernel-globaltimer-phase-stamps
  - gdn-decode-amd-gfx942-layouts
  - attention-prologue-load-hoisting
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "MI325X inside a HIP graph: RMSNorm with the add 4.2 -> 3.4 us a row, bitwise unchanged;
      gdn_recurrent 15.0 -> 9.5 us at 1 sequence and 447 -> 268 us at 256; same change on conv (5.5
      -> 6.0-6.2 us) and decode attention (12.8 -> 13.7-13.9 us) regressed and was dropped"
  - project: sass
    status: default
    date: 2026-10-13
    result: "cuda-oxide Rust port vs nvcc on RTX 5090: attn_prep prefill-fp8 x1.11 -> x1.07; mtp_input
      1.11-1.19x -> 0.98-1.00x; rmsnorm 72 -> 61 registers (nvcc 56); gdn_recurrent stopped spilling
      1.2 KB"
lineage:
  origin: Original to the project's projects. pocket-engine's MI325X session found it with in-kernel
    timestamps and an ISA scan after the project team pushed for research-driven work; the sass-lab
    agents found the CUDA/LLVM form while diffing cuda-oxide output against nvcc, and copied nvcc's
    own kernel versioning.
  credit:
    - project contributors (pocket-engine ROCm session)
    - the project's SASS Lab agents
    - NVIDIA cuda-oxide (toolchain under test)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
---

## What it does

Short kernels such as a norm over one row, a recurrent state update or a RoPE prep are bound by memory latency: on
MI325X a dependent load beyond L2 takes 293-339 ns (mbench pointer chase over 3 MB to 2 GB working sets). They are fast only if all their loads go out together and the
kernel waits once. Compilers batch independent loads well in straight-line code. A branch between two loads, or
between a load and its use, breaks that: the AMDGPU backend inserts `s_waitcnt vmcnt(0)` before the branch, and
LLVM-based CUDA backends (cuda-oxide here) stop merging loads across the control flow. A row-end bounds check and an
optional residual add were enough to turn RMSNorm into eight dependent round trips.

The fix is to make the load phase branch-free: load from addresses that are always valid, select or mask afterwards,
and move any flag or type branch outside the unrolled load loop by compiling one kernel version per case.

## How it works

**Unconditional loads from valid addresses (pocket-engine, AMD).** The AMD RMSNorm path (`rmsnorm_amd`) issues all
four chunks' residual, x and weight loads (16-byte `uint4` / `float4`) in one unrolled loop before any math. Lanes past
the row end load the row's first elements instead and ignore them; the bounds test moves to the math and store phase:

```cpp
for (int c = 0; c < 4; c++) {
    const int i = (c * blockDim.x + threadIdx.x) * 8, j = i < hidden ? i : 0;   // always a valid index
    rv[c] = *reinterpret_cast<const uint4*>(res + src * hidden + j);
    xv[c] = add ? *reinterpret_cast<const uint4*>(x + src * hidden + j) : make_uint4(0, 0, 0, 0);
    wv[c][0] = *reinterpret_cast<const float4*>(w + j);
    wv[c][1] = *reinterpret_cast<const float4*>(w + j + 4);
}
// ... then: if (i < hidden) accumulate and store
```

The reduction is one wave64 sum and one barrier (`block_sum_once`), instead of the generic path's two. The same
change went into `gdn_recurrent`.

**Branch-free selects (sass-lab).** In `attn_prep`, the M-RoPE axis select written with short-circuit `&&` became
branches in front of the RoPE loads. Writing the condition with `&` (both sides evaluated, no branch) let the compiler
issue the loads first and select.

**Kernel versioning on runtime flags (sass-lab, copying nvcc).** nvcc versions some kernels on runtime flags by
itself. The Rust port did it explicitly with const-generic helpers:

- `rmsnorm`'s first pass versioned on `add` / `write_res`, so each chunk issues its `res` and `x` loads together
  instead of `res`, branch, `x` (72 -> 61 registers; nvcc 56);
- `mtp_input` versioned on whether `x` is null;
- `gdn_recurrent` branches on the state type (f32 or bf16) outside the unrolled loops; per-element selects inside the
  loop had made ptxas spill 1.2 KB.

**Predicated stores.** Guarded output stores in `gdn_scan` became predicated `st.global` via inline PTX instead of one
branch per store.

**ISA check (pocket-engine).** `rocm/isa_scan.py FILE.s` walks each kernel's assembly, counts loads that are followed
by `s_waitcnt vmcnt(0)` before the next load (a load waited on alone), and prints kernels with four or more such
single-load waits or any VGPR spills. Combined with in-kernel timestamps it shows where a kernel serializes.

## Why it fits the hardware and the model

Qwen3.5/3.8's hybrid layers run many small per-token kernels at decode (norms, GDN recurrent update, conv, RoPE prep),
each of which reads a few KB. Their time is a count of dependent memory trips times the latency. On MI325X the
`s_waitcnt` model makes the cost explicit: every branch target needs a known counter state, so the compiler waits
before branching. On NVIDIA, nvcc already handled these cases well; the gap showed up only in the LLVM-based Rust port.

The fix is not universal. Where a kernel already had enough independent work in flight, or where unconditional loads
add real traffic, it lost.

## Results

| project, kernel | conditions | before -> after |
|---|---|---|
| pocket-engine RMSNorm with add | MI325X, inside a HIP graph | 4.2 -> 3.4 us a row; bitwise identical |
| pocket-engine gdn_recurrent | MI325X | 15.0 -> 9.5 us at 1 sequence; 447 -> 268 us at 256 |
| pocket-engine conv | MI325X, two traces | 5.5 -> 6.0-6.2 us: regression, commit dropped |
| pocket-engine decode attention | MI325X, two traces | 12.8 -> 13.7-13.9 us: regression, commit dropped |
| sass attn_prep prefill-fp8 | RTX 5090, Rust port time / nvcc time | x1.11 -> x1.07 |
| sass mtp_input (x null) | RTX 5090 | 1.11-1.19x -> 0.98-1.00x, bit-exact |
| sass rmsnorm first pass | register count | 72 -> 61 (nvcc 56) |

The pocket-engine ROCm summary credits "issue every load before any branch" with 30-40% on several kernels.

## Tradeoffs and pitfalls

- Unconditional loads need addresses that are always valid. Clamp to the last valid element or pad the buffer; never
  read past an allocation on the assumption that the value is discarded.
- Check outputs bitwise after the change; the pocket-engine RMSNorm stayed bit-identical.
- Measure each kernel separately: conv and decode attention got slower with the same edit, and only per-kernel traces
  across two runs showed it.
- Versioning multiplies kernel instances; keep it to flags that actually split the load phase.
- Per-element type selects inside unrolled loops can cause spills on NVIDIA too (gdn_recurrent, 1.2 KB).
- rocprofv3 inflates tiny kernels; time inside graphs or with in-kernel timestamps.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)

## Related techniques

- [32-bit index and address arithmetic with host-checked bounds](<./32-bit-index-and-address-arithmetic.md>)
- [Template the per-item tile count instead of if(i<n) around MMA](<./template-trip-count-instead-of-predicated-mma.md>)
- [Compile-time specialization of launch shapes and kernel variants](<./compile-time-shape-specialization.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<./amd-xcd-l2-coherence-and-fence-cost.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<../hardware-os/single-source-cuda-on-hip.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<../attention-kernels/attention-prologue-load-hoisting.md>)

<!-- END GENERATED REFERENCES -->
