---
id: amd-dpp-wave-reductions
name: DPP lane permutes for wave reductions on CDNA
category: low-level-gpu
secondary_categories:
  - numerics
summary: On gfx942, __shfl_xor compiles to ds_bpermute through the LDS permute unit, so the in-row
  steps of wave sums and maxes use DPP modifiers (quad_perm, row_half_mirror, row_mirror) that run
  at VALU rate, with shuffles only for the 16- and 32-lane strides that cross DPP rows.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, wave64)
hardware_features:
  - DPP (data-parallel primitives) via __builtin_amdgcn_update_dpp
  - ds_bpermute (LDS crossbar)
  - wave64
model_features:
  - DeepSeek-V4.1 hyper-connection mixing (hc_step) with Sinkhorn normalization
  - router top-6
  - RMSNorm
  - per-row activation quantization
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - amd-xcd-l2-coherence-and-fence-cost
  - per-block-partials-instead-of-contended-atomics
  - amd-wvsplitk-gemv-decode-lessons
  - warp-per-row-full-k-skinny-gemv
  - branch-free-loads-before-branches
  - single-source-cuda-on-hip
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: One of three fixes that took hc_step from 115 us to about 10-14 us per launch on the MI325X
      (with per-block partials instead of same-address atomics and a 16-lane Sinkhorn); not measured
      in isolation
lineage:
  origin: DPP is an AMD GCN/CDNA ISA feature; using it for wave reductions is standard practice in
    AMD's own kernels (vLLM's ROCm wvSplitK reduces in-wave with DPP, per the pocket-engine MI325X
    research brief). Applying it across the dsx-amd kernels was the DSX AMD session's own step,
    prompted by its in-isolation timing of hc_step on the rented MI325X.
  credit:
    - AMD (DPP ISA)
    - AMD rocPRIM and AITER (DPP wave-reduce precedent)
    - vLLM ROCm skinny GEMM authors (wvSplitK precedent)
    - project contributors (DSX AMD session)
  confidence: medium
  source_urls:
    - https://github.com/ROCm/aiter/blob/3b82abe81ae36b2cfefcf5a8280e2edc15bbf047/csrc/include/hip_reduce.h#L257-L430
    - https://github.com/ROCm/rocm-libraries/blob/develop/projects/rocprim/rocprim/include/rocprim/warp/detail/warp_reduce_dpp.hpp
    - https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L357-L577
    - https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/
---

## What it does

A wave64 reduction (sum or max over 64 lanes) is six exchange-and-combine steps. Code written for CUDA uses
`__shfl_xor` for each step. On AMD gfx942 that compiles to `ds_bpermute_b32`, which goes through the LDS crossbar:
it uses the LDS pipeline and waits on `lgkmcnt` like a shared-memory access. The DSX AMD session's summary estimated
about 100+ cycles per step. A chain of six of them per reduction, repeated for every row or every mix coefficient,
turned small kernels into latency chains.

DPP (data-parallel primitives) is a modifier on an ordinary VALU instruction that reads its source operand from
another lane within a 16-lane row, with fixed patterns. It costs about as much as a register move. The technique
uses DPP for every reduction step that stays inside a row, and falls back to shuffles only for the 16- and 32-lane
strides.

## How it works

The dsx-amd helpers (`amd/kernels/common.h`):

```cpp
template <int CTRL> DEV float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xF, 0xF, false));
}
#define DPP_XOR1    0xB1   // quad_perm(1,0,3,2)
#define DPP_XOR2    0x4E   // quad_perm(2,3,0,1)
#define DPP_HMIRROR 0x141  // row_half_mirror
#define DPP_MIRROR  0x140  // row_mirror
template <int W> DEV float group_sum(float v) {
    if (W >= 2)  v += dpp<DPP_XOR1>(v);
    if (W >= 4)  v += dpp<DPP_XOR2>(v);
    if (W >= 8)  v += dpp<DPP_HMIRROR>(v);
    if (W >= 16) v += dpp<DPP_MIRROR>(v);
    if (W >= 32) v += __shfl_xor(v, 16);
    if (W >= 64) v += __shfl_xor(v, 32);
    return v;
}
```

`group_max` is the same with `fmaxf`. `wave_sum` / `wave_max` are `group_*<64>`, and `block_sum` / `block_max` do one
wave reduction, one LDS write per wave, a barrier and a serial read of the per-wave values.

The key observation, written as a comment in the source: `row_half_mirror` and `row_mirror` are not XOR 4 and XOR 8.
Lane i gets lane 7-i (within each half-row) or 15-i (within the row). For a full reduction that does not matter: any
pairing pattern that combines all lanes in log2 steps gives every lane the total. It would matter for a prefix scan or
for a reduction where only some lanes must hold the result in a fixed position.

The template width `W` lets the same helper serve group reductions over 4, 8 or 16 lanes, used where several rows
share a wave (the 16-lane Sinkhorn in hc_step, per-row scale computation in activation quantization).

## Why it fits the hardware and the model

gfx942 runs wave64, and DPP row operations cover 16 lanes, so four of the six steps of a wave reduction can stay on
the VALU. Only the cross-row steps need `ds_bpermute` (or `ds_swizzle` / `v_permlane` alternatives). DeepSeek-V4.1's
hyper-connection mixing (`hc_step`) computes 24-25 small dot products per token and layer, and the router, norms and
activation quantizers each reduce short rows. These kernels are latency-bound at decode, so the reduction latency was
a visible share of their time.

## Results

The DSX AMD session (2026-10-18, rented DigitalOcean MI325X, ROCm 7.14) took hc_step from 115 us to about 10-14 us per
launch in three steps, all in commit [revision omitted] or just before it:

| step | hc_step per launch |
|---|---|
| first version: Sinkhorn normalization serial on one thread | 115 us (9.6 ms of an 18 ms decode step; 57 tok/s at 4K) |
| Sinkhorn on 16 lanes | 99 us: 8,000 same-address device-scope float atomics per launch serialize |
| per-block partials, summed by the consumer | 44 us (decode 55 -> 84 tok/s at 128K) |
| prefetch of h-independent weight rows, LDS transpose reduction for the 25 mix dots, DPP group reductions | about 10-14 us (session summary) |

The DPP change was not timed on its own. Before the switch, the session attributed about 10.7 us of the 41 us hc_step to `__shfl_xor` reduction chains going through the LDS permute unit (transcript 2026-10-18). The same helpers replaced shuffles in every GEMV's activation quantization,
the router top-6 argmax and the norms. By the end of the session the model decoded at 114.1 tok/s at 4K context on
one MI325X.

## Tradeoffs and pitfalls

- DPP patterns are fixed per row; anything that needs a lane permutation across rows still pays for `ds_bpermute`
  or another cross-row instruction. Keep the 16 and 32 strides as shuffles.
- Mirror patterns are fine for all-reduce, wrong for scans or ordered selection without rework.
- CUDA-style code ported with a compat layer keeps compiling and stays correct while using the slow path. Check the
  ISA (look for `ds_bpermute` in hot loops) after any port.
- The `bound_ctrl` and row/bank masks in `update_dpp` (here 0xF, 0xF, false) decide what out-of-row lanes read; with
  full masks and XOR/mirror patterns every lane has a valid source.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ROCm/aiter](<https://github.com/ROCm/aiter/blob/3b82abe81ae36b2cfefcf5a8280e2edc15bbf047/csrc/include/hip_reduce.h#L257-L430>)
- [ROCm/rocm-libraries](<https://github.com/ROCm/rocm-libraries/blob/develop/projects/rocprim/rocprim/include/rocprim/warp/detail/warp_reduce_dpp.hpp>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L357-L577>)
- [AMD GCN Assembly Cross-Lane Operations](<https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/>)

## Related techniques

- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<./amd-xcd-l2-coherence-and-fence-cost.md>)
- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<./per-block-partials-instead-of-contended-atomics.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)
- [Issue loads before any branch; branch-free selects](<./branch-free-loads-before-branches.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<../hardware-os/single-source-cuda-on-hip.md>)

<!-- END GENERATED REFERENCES -->
