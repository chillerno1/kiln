---
id: template-trip-count-instead-of-predicated-mma
name: Template the per-item tile count instead of if(i<n) around MMA
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
summary: ptxas turns a runtime guard like if (nt < ntiles) around MMA and shared-memory loads into
  predicated instructions that still take issue slots (and possibly tensor-pipe cycles) when false;
  instantiate the inner K loop once per exact tile count (a generic lambda or template for 1..NT)
  and dispatch once per work item, which gave +14.3% geomean on the Muse MoE board.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - predicated execution
  - mma.sync HMMA issue
  - LDS / ldmatrix
  - ncu executed per-opcode counts
model_features:
  - MoE with a variable number of tokens per expert (token groups partially filled)
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC moe_w4a16 board)
bottleneck: compute
related:
  - ncu-executed-instruction-census
  - device-dependent-attention-tile-shapes
  - launch-bounds-register-cap-occupancy
  - opaque-pins-and-warp-uniform-indices
  - decode-attention-instruction-diet
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "+14.3% geomean, H200 pod, 4 seeds x 40 reps: bs16 134.4 -> 127.2 us, bs32 199.3 -> 152.0
      (1.31x), bs128 265.2 -> 208.3 (1.27x), bs256 343.8 -> 272.5 (1.26x); bs1/bs8 unchanged; judge
      1.739 -> 1.995"
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: "grouped NTT 1/2/4/8 widths: -5.806% / -6.201% at M128 / M256; pruning to 1/2/4/8 token
      tiles: -2.09% / -3.10%; static instructions roughly halved but padded work cost more"
lineage:
  origin: original to the Muse kernel team (Dev 4), found by comparing ncu executed per-opcode counts
    with a loop model; no outside source cited
  credit:
    - Muse Dev 4
    - Muse Research lane
    - hj Codex lanes
  confidence: high
  source_urls: []
---

## What it does

In a MoE GEMM at small and medium batch, each expert gets a different number of tokens. A work item (one expert's
weight tile against its token group) is written for the maximum NT token tiles, and the inner loop skips tiles
the group does not have with a runtime guard such as `if (nt < ntiles)`. ptxas compiles that guard into
predication: the HMMA and LDS instructions for every tile slot are still issued, with a false predicate on the
empty ones. They cost issue slots, and possibly tensor-pipe cycles, for no work.

The fix is to make the tile count a compile-time constant. The K loop becomes a template (in the Muse kernel, a
generic lambda) instantiated for each count 1..NT, and each work item dispatches once, at its start, to the
instantiation matching its real tile count. Inside the loop there is nothing left to predicate.

## How it works

1. **Detect it.** Compare ncu's executed instruction counts per opcode (the instruction statistics or
   SourceCounters sections) with a hand count of the instructions the loop should execute for the real token distribution. In the Muse
   MoE kernel v15, GEMM1 at bs256 executed 111.4M warp instructions against a ~73M model, and HMMA ran exactly 4
   per tile even though groups averaged about 2.1 real token tiles.
2. **Restructure.** Replace

   ```
   for (k ...) for (nt = 0; nt < NT; ++nt) if (nt < ntiles) { lds(...); mma(...); }
   ```

   with

   ```
   auto kloop = [&](auto NTT) { for (k ...) for (nt = 0; nt < NTT; ++nt) { lds(...); mma(...); } };
   switch (ntiles) { case 1: kloop(Int<1>{}); break; case 2: kloop(Int<2>{}); break; ... case NT: ... }
   ```

   so `NTT` is a template constant, the inner loop fully unrolls to exactly the tiles that exist, and the switch
   runs once per item.
3. **Verify.** Re-count executed HMMA per tile with ncu; it should now track the real token-tile distribution.

## Why it fits the hardware and the model

On Hopper, a predicated-off `mma.sync` still occupies a dispatch slot, and an MoE kernel at bs32-bs256 is close to
issue-bound: v15's GEMM1 at bs256 had issue active 61.4% with the tensor pipe at 53% and ALU at 43%, about 2.46
IPC per SM against a ~70% practical ceiling. Removing roughly half the HMMA and LDS issue in partially filled
groups therefore shows up directly in time. The model property that makes it pay is the routed-token
distribution: at bs32 and above most expert groups are partly filled, while at bs1/bs8 every group has one tile and
there was nothing to remove.

## Results

Muse MoE board (moe_w4a16), H200 pod, same process, 4 seeds x 40 reps, v16 against v15:

| Batch | v15 (us) | v16 (us) | Speedup |
|---|---:|---:|---:|
| bs1 | 40.0 | 39.9 | 1.00x |
| bs8 | 92.3 | 92.2 | 1.00x |
| bs16 | 134.4 | 127.2 | 1.06x |
| bs32 | 199.3 | 152.0 | 1.31x |
| bs128 | 265.2 | 208.3 | 1.27x |
| bs256 | 343.8 | 272.5 | 1.26x |

Geomean +14.3%; the board's judge score went from 1.739 (v15) to 1.995 (v16). The same ncu pass then showed the
mbarrier spin loops (try_wait + retry + YIELD) as another ~14M of 124M executed instructions (11%); trimming them
(try_wait suspend hints, dropping a per-stage `__syncwarp`) was neutral, within +-0.8%, and killed.

**Negative follow-up: cutting code size by bucketing.** Instantiating every width grows code. In the later WGS
(warpgroup-specialized) MoE kernel the hj Codex lanes tried to shrink it on 2026-11-01:

| Variant | Static instructions | Time |
|---|---|---|
| Power-of-two WGS MMA widths, grouped NTT 1/2/4/8 | 20592 -> 11352, static HGMMA 512 -> 256 | -5.806% M128, -6.201% M256 |
| Same, ungrouped calls keeping duplicate bodies | | -8.752% M256 |
| Power-of-two token tiles 1/2/4/8 (pruning exact 3/5/6/7) | 19952 -> 10936 / 20864 -> 11928 per template | -2.09% M128, -3.10% M256 |

All were bit-exact, spill-free and unserialized; the padded-column work and changed schedule outweighed the
code-size saving. The traps file records the rule: no width-padding or pruning-only retunes.

## Tradeoffs and pitfalls

- **Code size grows with the instantiation count.** The WGS kernel's cold `wgs_seg` instantiations reached 377 KB
  of body; whether fetching it causes the measured 12% no-instruction stall is still a hypothesis. Bucketing widths
  to power-of-two sizes to save code lost 2-9%, so pay the code size.
- **Look at executed, not static, counts.** The predicated instructions are visible only as executed-instruction
  counts that do not drop with fewer real tiles.
- **It is a general ptxas behavior.** Any `if (i < n)` around MMA or LDS inside an unrolled loop can become
  predication. Supervisor LESSONS 6c generalizes it: compare executed per-opcode counts with your loop model.
- **Small batches see nothing.** With one tile per group the guard was never false.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<../attention-kernels/device-dependent-attention-tile-shapes.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)

<!-- END GENERATED REFERENCES -->
