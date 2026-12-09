---
id: grid-constant-kernel-params
name: const __grid_constant__ kernel parameter structs
category: low-level-gpu
secondary_categories:
  - launch-fusion
summary: Declare a kernel's big Params struct argument `const __grid_constant__` so that out-of-line
  (`__noinline__`) device functions taking it by reference read it in place in the parameter
  constant bank; without it the compiler makes a per-thread copy in local memory, which in the Muse
  decode layer's MoE cost 3.0-4.9 us per launch (272-320 B stack frame, 45-70 LDL) and made a
  never-called route stub cost 4.2 us instead of 0.6 us.
hardware:
  - H200 (sm_90a)
  - any CUDA GPU sm_70+ with CUDA 11.7+
hardware_features:
  - kernel parameter constant bank (c[0x0])
  - local memory stack frame (LDL/STL)
  - __grid_constant__ (CUDA 11.7+)
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer, MoE W4A16)
bottleneck: latency/launch
related:
  - instruction-cache-hot-code-budget
  - graph-capturable-device-side-params
  - force-unroll-keep-arrays-in-registers
  - compile-time-shape-specialization
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "route stub cost at d1 / v1 +4.2 / +6.5 us -> +0.6 / +2.8 us: 0 B stack frame, 0 LDL, LDG /
      ATOMG back; ~3.6 of the stub's 4.2 us at d1 was the Params copy (H200, OKC judge-like timing)"
lineage:
  origin: NVIDIA CUDA feature (`__grid_constant__`, CUDA 11.7; CUDA C++ Programming Guide section on
    __grid_constant__ parameters; CUDA 12.1 large-kernel-parameters blog). The diagnosis that an
    out-of-line `const Params&` callee was what cost the Muse MoE 3-5 us is original to the Muse
    decode-wf work (ledger probes P4 and cand54/cand57, 2026-10-29).
  credit:
    - NVIDIA (CUDA)
    - Muse Supervisor decode-wf team (the project's agents)
    - hj Codex loop lanes (route-stub measurements)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html
---

## What it does

Kernel arguments live in a per-launch constant bank (on NVIDIA GPUs, `c[0x0][...]`). Threads read them with constant
loads, which is fast and costs no registers until used. That holds only as long as the compiler never needs the
argument's address. If code takes `&p`, or passes `p` by reference to a device function that is not inlined, the
compiler must give the callee a generic pointer. Without more information it copies the whole struct into each
thread's stack frame in local memory at kernel entry and passes a pointer to that copy. Every later field read
becomes an `LDL`, and loads and atomics through pointers held in that struct can turn into generic `LD` / `ATOM`.

`const __grid_constant__` on the parameter tells the compiler the parameter is read-only and has one address for
every thread in the grid. It can then hand out the address of the constant-bank copy itself, and no per-thread copy is
made.

## How it works

```
struct Params { /* ~hundreds of bytes: pointers, shapes, strides, flags */ };

__device__ __noinline__ void cold_phase(const Params& p, ...);   // out of line on purpose

__global__ void moe_kernel(const __grid_constant__ Params p) {   // was: (Params p)
  ...
  if (rare) cold_phase(p, ...);   // with the annotation: no per-thread copy of p
}
```

Rules from the CUDA C++ Programming Guide:

- The parameter must be a `const`-qualified non-reference type.
- Every declaration of the kernel must agree on the annotation.
- Writing to it, including through `mutable` members, is undefined behavior.
- All threads see the same address for it.

The CUDA 12.1 large-kernel-parameters blog adds that, without the annotation, any write to the parameter also forces a
copy to thread-local memory.

Checks: `-Xptxas -v` should report "0 bytes stack frame" for every variant; the SASS should have no `LDL` / `STL`;
loads through parameter pointers should be `LDG`, and atomics `ATOMG`, not generic `LD` / `ATOM`.

The Muse attention base already had it: vjeux's attention kernel is declared `attn_kernel(const __grid_constant__
Params p)` (cuda.cu line 4066), which is why its `__noinline__ cluster_multi(const Params& p, ...)` helper (kept out of
line for instruction-cache reasons) costs no copy.

## Why it fits the hardware and the model

Fused decode kernels for the Muse Spark layer carry a large Params struct (pointers for every weight, scale, workspace
and routing buffer, plus shape fields). The instruction-cache work on the same kernels pushes cold code out of line
with `__noinline__` (see [instruction-cache-hot-code-budget](<./instruction-cache-hot-code-budget.md>)). Those two practices collide: the out-of-line function
wants `const Params&`, and that is exactly the pattern that forces the copy. At batch 1 the MoE kernel runs for tens of
microseconds, so a few microseconds of entry copy and long-scoreboard stalls is a large share.

## Results

Measured by the Muse decode-wf team on H200 under OKC judge-like timing (ledger section "Muse Supervisor,
2026-10-29"):

| Variant | Layer d1 / v1 | Signature |
|---|---|---|
| P4 probe: never-called out-of-line function (+96 instructions) taking `const Params&` | +3.0 / +4.9 us | 272 / 320 B stack frame, 45 / 70 LDL, generic LD and ATOM, long-scoreboard stalls 2x, barrier stalls +20%; ICC misses halved |
| cand54's route stub (compiled in, not taken) | +4.2 / +6.5 us | same copy signature |
| cand54's stub + `const __grid_constant__ Params p` (cand57) | +0.6 / +2.8 us | 0 B frame, 0 LDL, LDG / ATOMG back |
| cand52 base + `__grid_constant__` alone | -0.1 / +0.6 us | same instruction counts, SASS bytes differ |

A later ncu + box-SASS rerun of the same two variants (ledger "invariant-3 small changes" row, s12/ncu_moe2.sh) put
P4 and cand54's stub together at +3.2..4.1 / +5.2..7.5 us; the probe-table figures above (P4 +3.0 / +4.9, from the
invariant-9 probe row, and cand54 +4.2 / +6.5, from the cand57 row) are the ones the knowledge files quote.

The team's reading: at d1 about 3.6 of the stub's 4.2 us was the Params copy. At v1 the remaining +2.8 us is the
attribute's own +0.6 plus about 2.2 us of code-placement cost in the TINY2 variant, which is the instruction-cache
effect, not the copy. The muse_moe_w4a16 knowledge file records the copy as "+3.0..+4.9 us" and the fix as a standing
rule; the Nov 2 traps audit notes that the route stub cost "later fell 4.2 -> 0.6 us with grid_constant Params".

## Tradeoffs and pitfalls

- The annotation itself is not always free: on cand52 it moved SASS bytes and cost +0.6 us at v1. A/B it rather than
  assuming zero.
- Two mechanisms looked alike in early A/Bs. Dead code in a tuned kernel costs time through instruction fetch, and an
  out-of-line `const Params&` callee costs time through the Params copy. ncu tells them apart: the copy shows a stack
  frame, LDL and long-scoreboard stalls with ICC misses down; placement shows ICC misses and no-instruction stalls up.
- Alternatives if the annotation cannot be used (for example, the struct must be written): pass only the needed fields
  by value to the out-of-line function, or keep the function inlined.
- Check SASS with the same nvcc version the judge uses (the box ran 13.0; the workstation's 13.4 gave different
  layouts; LESSONS 75).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [CUDA Programming Guide — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>)

## Related techniques

- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<./instruction-cache-hot-code-budget.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<./force-unroll-keep-arrays-in-registers.md>)
- [Compile-time specialization of launch shapes and kernel variants](<./compile-time-shape-specialization.md>)

<!-- END GENERATED REFERENCES -->
