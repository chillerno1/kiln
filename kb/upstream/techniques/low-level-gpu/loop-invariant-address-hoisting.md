---
id: loop-invariant-address-hoisting
name: "SASS audit: hoist address math out of the hot loop's back-edge"
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - gemm-gemv
summary: Read the hot loop's SASS for ldmatrix, shared-store and cp.async addresses rebuilt from the
  thread index every iteration (often rematerialized under a register cap), precompute them once per
  thread, and unroll serial partial loads in the split-KV combine so they issue together.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
hardware_features:
  - ldmatrix / stmatrix
  - cp.async (LDGSTS)
  - S2R SR_TID
  - R2UR uniform registers
  - IMAD magic-multiply modulo
  - __launch_bounds__ register cap
model_features:
  - split-KV decode attention with a combine over 34 partials
  - T16 trellis expert GEMV
models:
  - Muse Spark Open 816B-A42B NVFP4
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - opaque-pins-and-warp-uniform-indices
  - 32-bit-index-and-address-arithmetic
  - ncu-executed-instruction-census
  - launch-bounds-register-cap-occupancy
  - decode-attention-instruction-diet
  - split-kv-flash-decoding
  - host-precomputed-magic-division
  - sass-resource-build-gate
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: count check found ~100 of 400 instructions per verify warp-stage were address work; the
      dattn lane's address/V-store variants screened at .9990 (CI .9971-1.0045) and were rejected,
      NOCHANGE
  - project: dsx
    status: default
    date: 2026-10-23
    result: "RTX 5090 ncu: 0.70 -> 0.65 warp-inst per DRAM byte, t16d_gemv_3 15.5 -> 14.5 us (927 GB/s),
      down (K 2) 18.5 -> 17.5 us"
lineage:
  origin: bobrenjc93's ten-day OKC write-up (Nov 2 2026), section 4.2 attention SASS audit (x2.47 ->
    x2.52 on the attention board); hoisting itself is a standard compiler/kernel practice
  credit:
    - bobrenjc93
    - project contributors (dsx)
    - Muse count-check subagent
    - Muse hj dattn Codex lane
  confidence: high
  source_urls:
    - https://bobrenjc93.github.io/explanations/okc-kernels/
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
---

## What it does

In a tight loop, ptxas often re-derives addresses that do not change between iterations: a thread's shared-memory
offset for `ldmatrix`, its V-store address, its `cp.async` source and destination offsets, a ring slot index
computed as `i % 3`. It does this either because the source computes them inside the loop, or because a register
cap (`__launch_bounds__`) leaves no room to keep them live and it rematerializes them from `SR_TID` every
iteration. On an issue- or latency-bound loop those instructions sit on the critical path.

The technique is a SASS audit: dump the hot loop, count integer work per back-edge, and move every loop-invariant
address out (compute once per thread, advance by a constant, or keep it in a uniform register). The same audit
catches a related shape: a reduction loop that issues each load only after the previous one's predicate math, which
should be unrolled so the loads go out together.

## How it works

1. **Dump and slice the loop.** `cuobjdump -sass` (or `nvdisasm` with line info) on the real build flags. Find the
   back-edge branch and count instructions per opcode inside it. Muse's count check divided each opcode's executed
   count by the back-edge count (warp-stages) to get a per-stage model (`research/count-check/attention-v7/`
   `parse.py`, `compare.py`).
2. **Classify the integer work.** Look for `S2R SR_TID.X` / `SR_CTAID` inside the loop, `IMAD.WIDE.U32` with a
   magic constant (a modulo or division), repeated `R2UR` moves into uniform registers, and shift/LOP3 chains
   rebuilding swizzled offsets.
3. **Hoist.** Compute per-thread base offsets once before the loop and advance them by a stride; replace `i % S`
   ring indices with a counter that wraps, or choose S as a power of two so the modulo becomes a mask; keep
   shared-memory descriptors in uniform registers. If ptxas re-derives them anyway under a register cap, pin the
   value with an opaque `asm` move or an empty `asm volatile("" : "+l"(p))` (see
   [opaque-pins-and-warp-uniform-indices](<./opaque-pins-and-warp-uniform-indices.md>)).
4. **Unroll serial combines.** A split-KV combine that loops over partials with a data-dependent predicate per
   iteration issues one load, waits, then issues the next. Unroll so all partial loads issue before any is consumed.
5. **Re-count and time.** Confirm the per-stage count dropped and that registers and spills did not change class.

## Why it fits the hardware and the model

Hopper's FP8 wgmma verify attention and dsx's dp4a T16 GEMV were both issue-bound inner loops where the useful
work per iteration is a few dozen instructions, so 10-25% integer overhead shows up directly in time. The
register cap needed for 2 CTAs/SM (128 registers in Muse's verify kernel) is what makes ptxas rematerialize, so
this audit pairs with [launch-bounds-register-cap-occupancy](<./launch-bounds-register-cap-occupancy.md>). On kernels bound by DRAM bandwidth or by a single
long dependency chain the gain is small, which is what the Muse attention board showed.

## Results

**bobrenjc93 (external, OKC attention board, H200).** The write-up's attention SASS audit found "ldmatrix and
V-store addresses re-derived from the thread index at every loop back-edge, per-stage address math in cp.async, and
a combine that issued its 34 partial loads one at a time behind ~15 instructions of predicate math each." Fixing
them took the attention board from x2.47 to x2.52. The same write-up's MoE audit found addresses and the wgmma
descriptor rebuilt every stage and cut the wgmma loop from 346 to 299 instructions per stage (+1.5% on the MoE
board), and a dense-projection fix (one pointer per tile advanced per unit, kept live with an empty `asm "+l"`)
removed 35-45% of instructions per unit (+1.7% on the bf16 board).

**Muse (our attention kernel, H200).** The 2026-10-23 count check of attention v7 had already found the problem:
in the verify loop `fused_attn<8,0,1,3,true>`, about 100 of 400 instructions per warp-stage were integer address
work, re-done every stage under the 128-register cap. Per stage it re-read `SR_TID.X` five times, recomputed
`i % 3` and `i % 6` with `IMAD.WIDE.U32 ..., -0x55555555` three times, rebuilt shared-memory descriptors and moved
them with 12 `R2UR`, and redid the swizzled load offsets (IMAD 41 + LOP3 20 + VIADD 15 + IADD3 12 + SHF 11 + S2R 5).
It also found the merge for ns > 16 ran one warp per row in 16 serial batches of 8 split loads (~18 dependent L2
round trips, inferred 3-5 us on batch-1 full shapes). Its suggested first step was variant `<8,0,1,4>` (S = 4 turns
the modulo into a mask and still fits 2 CTAs/SM at ~101 KB), then carrying `stg` / `ring` pointers across stages and
keeping the Q and V^T descriptors in uniform registers.

The 1103 sweep ranked bobrenjc93's audit second of five imports, expected <= +0.2% on our decode board. The hj
dattn Codex lane measured it on 2026-11-04 with twelve gate / query / head / completion / address / numeric / PDL
variants: the V-store variant screened at .9990 (CI .9971-1.0045) and the early-decode-successor variant's full12
groups at .999134 / .998879 / .999923, all rejected; the lead closed as NOCHANGE (source and receipts in
`dattn/wip/1104-203112-codex`).

**dsx (T16 expert GEMV, RTX 5090).** Commit [revision omitted] moved each lane's cp.async chunk offsets (global and shared)
out of the per-group loop: the issue loop's division by CH and the row x step products had cost ~64 IMADs per
group. ncu: 0.70 -> 0.65 warp-instructions per DRAM byte (4.27 -> 3.9 thread-instructions per weight; the 3090
target for 80% of DRAM at ~85% issue is <= 3.9), `t16d_gemv_3` 15.5 -> 14.5 us (927 GB/s, 53% of peak), down
projection (K 2) 18.5 -> 17.5 us. Output bits unchanged (hash 1148e32a0aaa9120).

## Tradeoffs and pitfalls

- **Hoisted values cost registers.** Under a tight cap, keeping addresses live can push the kernel over the
  occupancy boundary or into spills, which costs far more than the integer work saved. Re-check `ptxas -v` after
  every hoist ([sass-resource-build-gate](<../methodology/sass-resource-build-gate.md>)).
- **ptxas may undo it.** Source-level hoisting does not guarantee SASS-level hoisting under register pressure;
  verify in SASS and pin with opaque asm when needed.
- **Fewer instructions is not always faster.** On Muse's attention board the measured variants were flat or slightly
  negative; the 2026-11-04 lane found that "fewer shared instructions do not repay delivery/register costs" for a
  related direct-query path. Expect gains only where the loop is issue-bound.
- **Compare apples to apples.** bobrenjc93's x2.47 -> x2.52 came from a different kernel with different
  inefficiencies; our kernel already had parts of the fix. Run the count check on your own SASS before importing a
  gain estimate.
- **Never-executed fill instructions also cost issue slots.** The same count check found ptxas filling
  `@!PT LDS RZ, [RZ]` and `@!UPT UIADD3` around LDGSTS groups and fences (14.75 per verify warp-stage and 13.5 per decode warp-stage, 3-3.5%); fewer,
  larger LDGSTS groups reduce them.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)

## Related techniques

- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [32-bit index and address arithmetic with host-checked bounds](<./32-bit-index-and-address-arithmetic.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Host-precomputed magic multiplier for device integer division](<./host-precomputed-magic-division.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)

<!-- END GENERATED REFERENCES -->
