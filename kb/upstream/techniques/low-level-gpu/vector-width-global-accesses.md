---
id: vector-width-global-accesses
name: Vector-width global loads and stores (LDG.128 / st.global.v4)
category: low-level-gpu
secondary_categories:
  - prefill-batching
  - gemm-gemv
summary: Global loads and stores issue as 64/128-bit instructions only when the compiler can prove
  8/16-byte alignment, so give pair and quad types align(8)/align(16) or write explicit v4 PTX; this
  cut load instruction counts to nvcc's level in the cuda-oxide port, while explicit
  st.global.v4.f32 stores in a Muse prefill boundary kernel restored STG.128 but raised registers
  from a 40 limit to 58/63 and were closed before timing.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
  - V100 (sm_70)
hardware_features:
  - LDG.64 / LDG.128 vector loads
  - STG.128 / st.global.v4.f32
  - "#[repr(C, align(16))] / align(8) types"
  - Triton tl.inline_asm_elementwise
model_features: []
models:
  - Qwen3.5 (pocket-engine qfp4 kernels)
  - Muse Spark Open 816B-A42B NVFP4 (OKC prefill_layer boundary kernel)
  - DeepSeek-V4.1-Flash-1017 (Volta engine expert pass)
bottleneck: memory bandwidth
related:
  - typed-rust-kernels-cuda-oxide
  - load-cache-path-qualifiers
  - littles-law-bytes-in-flight-weight-streaming
  - launch-bounds-register-cap-occupancy
  - spread-fused-step-and-loads-before-stores
  - unrolled-strided-vocab-loops-batched-loads
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: one LDG.64 per pair, matching nvcc's load count where [u32; 2] had split into 2x LDG.32
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "No timing produced: native C++ float4 scalarized to 16 FP32 STG at 64/49 regs; explicit v4
      PTX recovered four FP32 + two BF16 STG.128 sites at 58/63 regs vs a frozen 40 limit; Triton
      variant rejected by the front end"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: both flat
lineage:
  origin: standard CUDA vectorized-access practice; the cuda-oxide alignment finding is SASS Lab's,
    from comparing its SASS with nvcc's; the boundary-store experiments are the Muse Codex prefill
    lane's
  credit:
    - SASS Lab agent
    - the project team
    - Muse Codex prefill lane
    - NVIDIA cuda-rust / cuda-oxide (compiler under test)
  confidence: medium
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
---

## What it does

A warp that reads 16 bytes per lane with one LDG.128 issues a quarter of the load instructions it would with four
LDG.32, for the same bytes. The compiler emits the wide form only when it can prove the address is aligned to the
access width and the data is used as one unit. This page covers two cases in the project's projects where the wide form was
lost: a Rust/LLVM port where a type's alignment split loads, and a Muse prefill kernel whose FP32 stores scalarized or
went through a layout conversion, where forcing vector stores cost too many registers.

## How it works

**Alignment carries the width (cuda-oxide, SASS Lab).** In Rust, `[u32; 2]` has alignment 4. LLVM therefore emits
two LDG.32 where nvcc, given a `uint2`, emits one LDG.64. Reading a `#[repr(C, align(16))]` struct gives LDG.128 even
when the lanes feed arithmetic individually (the spike checked this in a probe and in qgemv, against what the
vector-module docs said for sm_86). The qfp4 port switched the A-scale pair and the activation pairs to an 8-byte
aligned type, one LDG.64 each:

```rust
#[repr(C, align(8))]  struct U2 { x: u32, y: u32 }
#[repr(C, align(16))] struct U4 { x: u32, y: u32, z: u32, w: u32 }
```

The planned `pe-kernels-prelude` crate makes aligned `U2`/`U4` and `ld_nc_v4` helpers the default, so ports do not
rediscover this kernel by kernel.

**Explicit vector stores (Muse prefill boundary).** The prefill layer's boundary kernel writes FP32 residuals and
BF16 outputs. The winning Triton kernel redistributed the FP32 residual registers through a layout conversion before
storing. The prefill lane tried to replace that with direct vector stores:

1. Native C++ with `float4` assignments: ptxas scalarized them into 16 FP32 STG sites, and the kernel used 64/49
   registers.
2. An explicit `st.global.v4.f32` PTX correction (volatile asm with a memory clobber; the wrapper checks 16-byte
   alignment of the actual output allocation): the SASS recovered four FP32 and two BF16 STG.128 sites with no
   transpose, but used 58/63 registers.
3. A Triton variant with paired register shuffles and `tl.inline_asm_elementwise`: the Triton front end rejected it
   before MLIR, because passing a `pointer<fp32>` tensor and an FP32 tensor makes `binary_op_type_checking_impl`
   (core.py:3618) fail its compatibility check, and `arithmetic_check=False` does not disable that check.

## Why it fits the hardware and the model

Wide accesses matter most when the SM's issue slots are the limit, not DRAM. On H200, h200-facts measured that load
width barely matters at equal bytes in flight (4, 8 and 16 B loads all reach 4.3-4.4 TB/s at 32 KB in flight per SM),
but 16 B loads need four times fewer instructions, which matters when the same SM is decoding weights or doing
math. On V100 with low parallelism the width mattered directly: the Volta engine's 1-token expert pass was bound by
4-byte loads, and a plain stream of the same bytes took 14.4 us at 90 blocks with 4-byte loads against 10.5 us with
16-byte loads. Wide stores have the same issue-count benefit, but they force the four values to be live in registers
at once, which is what broke the prefill boundary variants.

## Results

| Case | Hardware | Result |
|---|---|---|
| cuda-oxide qfp4: `[u32; 2]` -> align(8) pair type (commit [revision omitted]) | RTX 5090 | one LDG.64 per pair, matching nvcc's load count |
| cuda-oxide probe and qgemv: `#[repr(C, align(16))]` struct | RTX 5090 | LDG.128 even when lanes feed arithmetic; same LDG.128 count as nvcc in qgemv |
| Muse prefill boundary, native C++ float4 stores | H200 | 16 scalar FP32 STG, 64/49 registers vs the frozen 40 limit; closed at codegen |
| Muse prefill boundary, explicit `st.global.v4.f32` | H200 | 4 FP32 + 2 BF16 STG.128 sites, 58/63 registers; register-only capacity 2 blocks vs the control's 3; closed at codegen, no timing |
| Muse prefill boundary, Triton inline asm | H200 | Triton front-end type error; no TTIR, PTX or timing |
| Volta engine streaming probe, 4 B vs 16 B loads | V100 | 14.4 us vs 10.5 us for the same bytes at 90 blocks |

In the qfp4 case the split loads were one cause of the oxide build's extra instructions and branches; the other was
per-row guards kept as branches.

**Muse decode layer (Nov 2, 2026).** Pairing BF16 output stores into wider vectors was flat: STG64x4 -> STG128x2 .999, STG32x4 -> STG64x2 at M32 1.0006.

## Tradeoffs and pitfalls

- **Alignment must be provable.** A type with 4-byte alignment will not get 8- or 16-byte loads in Rust/LLVM even
  when the actual address is aligned.
- **Vector stores raise register pressure.** All components must be live together. In the boundary kernel that pushed
  registers well over the 40-register budget the occupancy target required; no register cap or schedule sweep was
  allowed as a rescue.
- **`float4` in C++ is not a guarantee.** nvcc scalarized the native boundary stores; read the SASS for STG.128.
- **Triton inline asm has front-end type rules.** Mixed pointer and FP32 arguments to
  `tl.inline_asm_elementwise` fail type checking before any lowering; check the Python front end's rules before
  designing around the C++ packing contract.
- **Read-only path.** In cuda-oxide, raw pointers carry no noalias, so wide loads lose the `.CONSTANT`/`.nc` path
  unless issued through `ptx_asm!` (see [typed-rust-kernels-cuda-oxide](<./typed-rust-kernels-cuda-oxide.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)

## Related techniques

- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<./load-cache-path-qualifiers.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Spread an issue-bound fused step across blocks and issue all loads before stores](<./spread-fused-step-and-loads-before-stores.md>)
- [Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels](<./unrolled-strided-vocab-loops-batched-loads.md>)

<!-- END GENERATED REFERENCES -->
