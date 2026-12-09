---
id: sm70-volta-port-without-cp-async
name: Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)
category: low-level-gpu
secondary_categories:
  - multi-gpu
summary: Give every sm_80-only kernel path an sm_70 twin (unstaged GEMV instead of cp.async staging,
  serial fp32 attention instead of bf16 ldmatrix/mma tiles, warp-shuffle + dp4a emulation of the
  int8 IMMA fragments) behind __CUDA_ARCH__ guards and a runtime pre-sm80 check, so the engine runs
  on V100 boxes with bit-identical integer accumulators and unchanged sm_80+ binaries.
hardware:
  - 2x V100-PCIE-32GB (sm_70)
  - 2x V100-SXM2-32GB (sm_70)
  - 2x RTX 3090 (sm_86, regression check)
hardware_features:
  - dp4a
  - warp shuffles (__shfl_sync)
  - no cp.async (sm_80)
  - no ldmatrix (sm_75)
  - no int8 IMMA m16n8k32/m16n8k16 (sm_75+)
  - no bf16 mma (sm_80)
model_features:
  - MoE routed experts in low-bit GGUF-style formats
  - T16 trellis weights
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - cuda-toolkit-pin-and-arch-fallbacks-volta
  - volta-m8n8k4-register-dequant-gemm
  - volta-mqa-sparse-attention-hmma
  - dp4a-int8-expert-kernels
  - trellis-int8-dot-product-gemv
projects:
  - project: dsx
    status: default
    date: 2026-11-01
    result: "2x V100-PCIE-32GB, 108 GB RAM, --arena-gb 85: 21-23 tok/s decode flat to 123K, 467 tok/s
      prefill at 123K tokens; 2x V100-SXM2 with a 15-CPU container quota: 583 tok/s prefill at 9.9K,
      5.5 tok/s decode; RTX 3090 output byte-identical to main"
lineage:
  origin: "Outside contributor Csavoldi's dsx PR #19 (co-authored with the project team); the dp4a
    fragment emulation and the twin-path layout are that PR's design"
  credit:
    - Csavoldi
    - the project team
  confidence: high
  source_urls: []
---

## What it does

dsx was written for Ampere and later. Three of its kernel paths used instructions Volta does not have: the decode
T16 GEMV staged weights through shared memory with `cp.async` (sm_80), prefill sparse attention used bf16
`ldmatrix` + `mma.m16n8k16` tiles (ldmatrix needs sm_75, bf16 mma and cp.async need sm_80), and the routed-expert
kernels used int8 IMMA `m16n8k32` / `m16n8k16` (sm_75+). The port gives each of those paths an sm_70 twin so the
same T16 checkpoint runs on rented V100 boxes, while sm_80+ builds compile exactly the code they did before.

## How it works

The twins are chosen at compile time with `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800` around the sm_80
code, and at run time with `Gpu::is_pre_sm80()` on the host side, which picks which kernel name to launch.

| Path | sm_80+ | sm_70 twin |
|---|---|---|
| Decode T16 GEMV | cp.async staged kernel | the existing unstaged `t16d_gemv0` body (also reachable on sm_80 with `DSX_T16_GEMV=0`), bit-identical output |
| Prefill attention | bf16 ldmatrix/mma tensor-core tiles (`sparse_attn_tc`, `sparse_attn_tc_fast`) | the serial fp32 CUDA-core `sparse_attn`; `attn.rs` selects it when arch < 80 |
| Expert kernels | int8 IMMA m16n8k32 / m16n8k16 | warp shuffles + `dp4a` over the same register fragments, identical integer accumulators |

**Keep the export surface.** dsx loads kernels by name with `cuModuleGetFunction`, so the sm_70 build still has to
export `sparse_attn_tc` and friends. On sm_70 those names compile to stubs that call `__trap()`. Reaching one is a
wiring bug, and a trap fails loudly where an empty kernel would silently write nothing. The free `mma32` / `mma16`
helpers get the same treatment on sm_70.

**dp4a emulation of the IMMA fragment.** The expert tile functions became `template <int NM, bool DP>`, and each
`mma32(...)` call became `mma32t<DP>(...)`. With `DP = false` it is the original inline-asm IMMA. With `DP = true`
the warp reproduces the MMA as a cross-lane reduction over the *same* fragment layout, so the rest of the kernel
(weight unpacking, scales, the C fragment epilogue) is untouched. In the m16n8k32 layout, lane `4g + q` holds A
rows g and g+8 at k-slice q (a0/a1) and at k-slice 16+4q (a2/a3), and the B operand for token g; the C fragment is
rows g, g, g+8, g+8 by tokens 2q, 2q+1. Each output needs A row g over all four k-slices of its quad and the
activations of tokens 2q and 2q+1 over all slices. So for each slice u in 0..3:

```
X0..X3 = shfl(a0..a3, (lane & ~3) | u)     // A rows g / g+8, slice u of this quad
Y0,Y1  = shfl(b0,b1, 8q + u)               // token 2q
Z0,Z1  = shfl(b0,b1, 8q + 4 + u)           // token 2q+1
c[0] = dp4a(X0,Y0, dp4a(X2,Y1, c[0]));  c[1] = dp4a(X0,Z0, dp4a(X2,Z1, c[1]));
c[2] = dp4a(X1,Y0, dp4a(X3,Y1, c[2]));  c[3] = dp4a(X1,Z0, dp4a(X3,Z1, c[3]));
```

Slices are gathered and consumed immediately to keep few words live. The dp4a chains sum the same products in a
different order, which does not matter for integer arithmetic, so the accumulators match the tensor-core path
bit for bit. `mma32t` accumulates into `c` the way the `+r` asm does; `mma16t` overwrites `c`, matching how the
original `mma16` zeroes its accumulator.

**cp.async replacement.** `sm70.cuh` (included first from `dsx.cu`, entirely under `__CUDA_ARCH__ < 800`) defines
`DSX_SM70` and `dsx_cp16`, a synchronous 16-byte `uint4` load and store into the same shared-memory layout. In the
merged PR it has no callers yet; it is kept for a planned wmma attention upgrade.

**Toolkit.** The build needs CUDA 12.9 with `CUDA_ARCHS=70`, because CUDA 13 dropped sm_70.

## Why it fits the hardware and the model

V100 has dp4a and fp16 HMMA (m8n8k4) but none of the sm_75/sm_80 additions. Because dsx's experts already use
int8 activations and integer accumulation, dp4a can reproduce the IMMA results exactly, which makes correctness
easy to check: the output must match the CPU reference and the sm_86 build byte for byte. The serial fp32
attention fallback is the slow part; prefill attention is the obvious next target (see
[volta-mqa-sparse-attention-hmma](<../attention-kernels/volta-mqa-sparse-attention-hmma.md>) for the separate Volta engine's tensor-core version).

## Results

| Hardware | Prefill | Decode |
|---|---:|---:|
| 2x V100-PCIE-32GB, 108 GB RAM, `--arena-gb 85` (measured by the contributor) | 467 tok/s at 123K tokens | 21-23 tok/s, flat to 123K |
| 2x V100-SXM2-32GB, `--arena-gb 180`, container capped at 15 CPUs | 583 tok/s at 9.9K tokens | 5.5 tok/s (CPU experts throttled by the quota) |

Checks in the PR: `gpu_attn_sm70` accuracy and `gpu_expert_fast` (every quant format against the CPU reference)
pass on 2x V100-SXM2-32GB; full-model greedy chat on 1.9K and 2.0K-token prompts is coherent; the same greedy
requests on 2x RTX 3090 are byte-identical to main. `t16-decode-check` compares the sm_70 decode GEMV with the CPU
reference and `t16-decode-probe` times it.

## Tradeoffs and pitfalls

- **CPU quota, not the GPU.** dsx's CPU-expert pool assumes a whole desktop CPU. On a rented container with a CPU
  quota far below the visible core count, decode dropped to 5.5 tok/s. Check the container's CPU limit before
  blaming the sm_70 kernels.
- **Stubs must trap.** Kernels loaded by name need to exist in every build; make the unsupported ones trap rather
  than return.
- **Prefill attention is serial fp32 on V100.** It works but leaves tensor cores unused.
- **Toolkit pin.** sm_70 support ends at CUDA 12.9.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Pin CUDA 12.9 for sm_70 and guard Ampere-only kernels with fallbacks](<../hardware-os/cuda-toolkit-pin-and-arch-fallbacks-volta.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<../attention-kernels/volta-mqa-sparse-attention-hmma.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)

<!-- END GENERATED REFERENCES -->
