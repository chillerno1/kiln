---
id: opaque-pins-and-warp-uniform-indices
name: "SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices"
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - gemm-gemv
summary: Stop ptxas rematerializing loop-invariant addresses and descriptors under register caps by
  passing them through opaque asm movs (or empty "+l" constraints), hoist invariant descriptor
  fields out of stage loops, and broadcast warp/warpgroup indices with __shfl_sync so their math
  moves to the uniform datapath.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
hardware_features:
  - ptxas rematerialization
  - S2R SR_TID special-register reads
  - uniform datapath (UR registers, U* instructions)
  - wgmma matrix descriptors
  - __shfl_sync broadcast
  - register allocation under __launch_bounds__ caps
model_features: []
models:
  - Muse Spark challenge model
  - Qwen3.5 9B (sass-gemm 9b.gateup shape)
bottleneck: compute
related:
  - ncu-executed-instruction-census
  - perturbation-slope-binding-resource
  - launch-bounds-register-cap-occupancy
  - stop-ptxas-load-reordering
  - ptxas-wgmma-serialization-avoidance
  - verify-emitted-code-before-inferring
  - elect-sync-single-thread-issue
  - per-warpgroup-local-stage-sync
  - sass-listing-and-cubin-patching
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "MXFP8 9b.gateup M=8192 on RTX 5090 at locked 2.0 GHz: 472 -> 526 TFLOP/s, registers 225 ->
      174, mainloop 40% shorter (biggest single step to cuBLAS parity)"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: H200 attention verify loop 414.1 -> 400.1 -> 380.5 -> 366.4 warp-instr/iteration; judge-like
      +0.44% (opaque), +2.06% / +2.18% (opaque + uniform g); Dev 3 submission +2.0% (v32 full 288 ->
      268 us, v16 149 -> 139 us)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: nine loop slots removed (626 -> 617); verify 32 full paired time -1.16% / -1.23% on H200
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "ports: KH K-descriptor hoist 1.54% slower, B16 QK descriptor base 0.64% slower, B32 +2.59%
      on its selected case but full suite 0.16% slower; MoE SR_TID pin 10 -> 1 reads, -32
      instructions, time +-0.4%"
  - project: muse-kernel
    status: planned
    date: 2026-11-03
    result: "external: bobrenjc93 +1.7% on the bf16_proj board, 35-45% fewer instructions per unit; our
      prior lead 254 showed no change"
  - project: muse-kernel
    status: default
    date: 2026-11-04
    result: M16 uniform warp-index broadcast selected (1.0017, 2520 -> 2384 instructions); M32 .9996
      omitted; per-tile pointer pins Screen .9946
lineage:
  origin: Original to the project's SASS GEMM session (found by reading ptxas output of its own MXFP8
    GEMM on 2026-10-13) and carried to the Muse attention kernel; the warp-uniform broadcast follows
    CUTLASS's canonical_warp_idx_sync idiom and vjeux uses the same lane-0 broadcasts; the empty
    "+l" pointer pin comes from bobrenjc93's OKC write-up
  credit:
    - SASS GEMM agent (the project's sass-gemm session)
    - Muse Dev 3 (merge, per-shape shipping)
    - Codex Muse dev agents (S4 hoist and ports)
    - NVIDIA CUTLASS
    - vjeux
    - bobrenjc93
  confidence: high
  source_urls:
    - https://bobrenjc93.github.io/explanations/okc-kernels/
    - https://github.com/NVIDIA/cutlass
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
    - https://github.com/vjeux/okc-2026
---

## What it does

In an issue-bound kernel every instruction in the hot loop costs time, and a large share of them can be integer
address and descriptor arithmetic that is the same in every iteration. ptxas often does not keep those values live:
under a register cap it rematerializes them, re-reading `SR_TID` with `S2R` and redoing the shifts and adds inside
the loop. It also cannot prove that a warp or warpgroup index derived from `threadIdx` is the same across the warp,
so the math on it runs on the per-thread vector datapath instead of the uniform datapath.

Three source-level fixes remove this work without writing SASS:

1. Pin each invariant with an opaque inline-asm move so ptxas cannot see how it was computed and must keep it in a
   register.
2. Hoist invariant fields (descriptor bases, transpose offsets) out of the stage loop and add a per-slot constant
   inside.
3. Broadcast warp and warpgroup indices from lane 0 with `__shfl_sync`, which makes them provably warp-uniform, so
   ptxas moves the dependent descriptor math into uniform registers (`UR*`, `UIADD3`, `ULEA`).

## How it works

**Opaque pin.** sass-gemm's helper (`kernels/ptx.cuh:130-135`):

```
DEVI uint32_t opaque(uint32_t v) {
  asm volatile("mov.b32 %0, %0;" : "+r"(v));
  return v;
}
```

Call it once, before the loop, on each value that ptxas keeps recomputing: the shared-memory base, per-lane
`ldmatrix` and scale offsets, cache base pointers, and wgmma descriptors. The `volatile` read-write constraint hides
the value's derivation, so the only way to have it later is to keep the register. bobrenjc93's version for 64-bit
pointers is an empty asm with a read-write constraint, `asm volatile("" : "+l"(p));`, applied to a per-tile pointer
that is then advanced incrementally per work unit; ptxas can no longer rebuild `base + index * stride` every unit.
The Rust kernels in sass-lab (`oxide/src/quant.rs`) have their own `opaque()` (a `mov.u32` through `ptx_asm!`) and
`fresh_sreg<W>()`, which re-reads `%tid.x` or `%ctaid.x` after the loop so output coordinates do not occupy
registers through it.

**Hoist plus constant offset.** In the Muse attention S4 native-transpose kernel the V^T transpose offsets and the
wgmma K-descriptor fields were formed again before every QGMMA. The descriptor's low 14-bit start-address field is in
16-byte units, and ring slots are 16,384 B (1,024 units) apart, so the per-slot descriptor is `base + slot * 1024`:
compute the base once outside the loop and add a constant inside. ptxas then folded the remaining two stage-base
additions into `LDSM [R9+UR27]` addressing, so nine explicit address instructions per stage went to zero (626 -> 617
loop slots).

**Uniform warpgroup index.** In the Muse H200 verify kernel the warpgroup index became

```
const int g = __shfl_sync(~0u, warp >> 2, 0);   // FA_UNIFORM_G
```

and `FA_UNIFORM_WL` did the same for the warp-in-warpgroup index. vjeux's attention decode does the same for its head
and subtile indices, with the comment "lane-0 broadcasts, so ptxas keeps them in uniform registers instead of
re-deriving them every tile" (`muse_attention_decode.py:1544`). The Supervisor's LESSONS 6d names CUTLASS's
`canonical_warp_idx_sync` as the canonical form. After both changes the re-profile found no `S2R` left in the loop.

**Check with executed counts.** Each step was verified by per-PC executed SASS counts (ncu
`sass__inst_executed`, the team's `ncu_pc.py`/`prof.py`) on the hot loop, not by static listing size alone, and the
switches were built so that with all of them off the SASS is byte-identical to the base commit.

## Why it fits the hardware and the model

The Muse verify attention runs four register-capped warpgroup chains per SM under a 128-register cap (0 spills). Dev
3 had measured it as issue-bound with a slope of about 0.8 time per removed instruction (the `FA_DUMMY` perturbation);
integer and address work was about 85 instructions per warp-stage against a floor of about 25. Removing invariant
work therefore converts almost directly into time. Once the index is provably uniform, ptxas computes the
descriptor math once per warp in uniform registers instead of per thread and drops the `S2R` re-reads that fed it,
which is where most of the 408 -> 380 instruction drop came from. On the RTX 5090 MXFP8 GEMM the
recomputation also cost registers: the temporaries disappeared and register count fell from 225 to 174.

It does not help when the kernel is not issue-bound. The decode attention lost 20% of its instructions to a related
diet and got only 1.1% faster, and the MoE `SR_TID` pin removed reads that were outside the hot loop.

## Results

| Change | Project | Conditions | Result |
|---|---|---|---|
| `opaque()` on per-lane offsets and smem base | sass | RTX 5090, MXFP8 9b.gateup M=8192, locked 2.0 GHz | 472 -> 526 TFLOP/s; regs 225 -> 174; loop 40% shorter; bf16 matched cuBLAS at 152 TFLOP/s |
| `FA_OPAQUE` (loader offsets `kofs_wg`/`vofs_wg`, cache bases, smem base, Q and V^T descriptors) | muse-kernel | H200, verify 32 full, ncu VM | loop 414.1 -> 400.1 warp-instr/iter (-3.4%); judge-like 1.7137 -> 1.7212 (+0.44%); verify full +1.1-1.2% |
| + `FA_UNIFORM_G` | muse-kernel | judge-like pod A/B, base cea1f5d | loop -> 380.5; 1.7114 -> 1.7468 (+2.06%); verify 32 full +7.2%, verify 16 full +6.4%, verify 1 full +2.3% |
| same bundle, base 61fb4d9 | muse-kernel | judge-like pod A/B | loop 408.0 -> 380.4 (-6.8%); 1.7206 -> 1.7582 (+2.18%) |
| + `FA_UNIFORM_WL` | muse-kernel | VM ncu, v32 full | loop 380.4 -> 366.4 (-3.7%); shipped inside Dev 3's bundle, no separate A/B |
| Dev 3's submission with the diet | muse-kernel | attention board | 1.7243/1.7218 -> 1.7547/1.7597 (+2.0%); v32 full 288 -> 268 us, v16 149 -> 139 us; board 1.7781 |
| S4 V^T transpose / descriptor address hoist | muse-kernel (Codex dev2) | H200, verify 32 full, paired, stock rounding | -1.16% and -1.23% paired time (forecast 1.6-2.2 us missed; the forecast priced 7 removed instructions, ptxas removed 9) |
| KH K-descriptor base hoist port | muse-kernel | 16 organizer cases, 48 pairs | 1.54% slower (text grew 2768 -> 2784 slots at 128 regs) |
| B16 QK descriptor base port | muse-kernel | B16 full | 0.64% slower |
| B32 QK descriptor base port | muse-kernel | case11, 48 pairs | +2.59% on the selected case, but the full suite pooled 0.16% slower |
| MoE NT4 GEMM1 `threadIdx` pin | muse-kernel | H200 MoE W4A16 | `SR_TID` reads 10 -> 1, -32 instructions, time +-0.4% |
| Empty `"+l"` per-tile pointer pin | external (bobrenjc93) / muse-kernel candidate | H200 bf16_proj board | bobrenjc93: +1.7%, 35-45% fewer instructions per unit; our lead 254 showed no change |

**Muse decode layer (Nov 1-3, 2026).** bobrenjc93's per-tile pointer pins (`asm volatile` with a "+l" constraint; 35-45% fewer instructions and +1.7% on his BF16 board) lost Screen .9946 in smallt's port. Forcing scale-pair addressing from LEA to IMAD with an opaque multiplier worked natively twice but was .998/.9998 and .997/.997, the second time because passing the literal 16 as a kernel parameter added 8-16 setup instructions. Broadcasting the warp index as uniform was kept at M16 (1.0017, 2520 -> 2384 instructions) and dropped at M32 (.9996).

## Tradeoffs and pitfalls

- Pinning keeps registers live. If register pressure is real, the pin turns rematerialization into spills; check
  `ptxas -v` for spills after every change, and re-check SASS after compiler upgrades, which change the heuristics.
- Fewer static slots is not a faster schedule. The descriptor-hoist ports to other kernels removed instructions and
  still lost, because liveness and the scheduler's choices changed.
- Look at where the rematerialized instructions are. The MoE `SR_TID` re-reads were outside the hot loop, so removing
  them did nothing.
- Measure executed counts per loop iteration and an issue-sensitivity slope first; instruction savings convert to time
  only on an issue-bound kernel (verify yes, decode no).
- The largest stall site is not the largest gain. Barrier-stall share did not predict the WG_LOCAL result on the same
  kernel (see [per-warpgroup-local-stage-sync](<./per-warpgroup-local-stage-sync.md>)).
- Keep every change behind a switch whose off-state reproduces the base SASS byte for byte; that is what made the A/Bs
  trustworthy.
- Thread-dependent branches around TMA issue compile into waterfall loops (`ELECT`, `R2UR`, `BRA.U.ANY`); the same
  `__shfl_sync` broadcast of the warp index removes them (see [ptxas-wgmma-serialization-avoidance](<./ptxas-wgmma-serialization-avoidance.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<../methodology/perturbation-slope-binding-resource.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<./stop-ptxas-load-reordering.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)
- [Per-warpgroup stage sync with named barriers (WG_LOCAL)](<./per-warpgroup-local-stage-sync.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)

<!-- END GENERATED REFERENCES -->
