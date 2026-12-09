---
id: ncu-executed-instruction-census
name: Executed instruction census per source line (ncu SourceCounters)
category: methodology
secondary_categories:
  - low-level-gpu
  - attention-kernels
summary: Budget instruction-diet work on an issue-bound loop from executed (not static)
  warp-instruction counts, taken per PC from ncu's source page, joined to source lines with nvdisasm
  -g, and divided by an exact count of loop iterations, because static SASS counts overstate the
  loop and mislead the budget.
hardware:
  - H200 (sm_90a)
  - H200 NVL VM with working perf counters
hardware_features:
  - ncu SourceCounters (Instructions Executed, Predicated-On Thread Instructions Executed, Warp
    Stall Sampling)
  - nvdisasm -g line info
  - MUFU.EX2
  - wgmma
model_features:
  - decode/verify attention over 64-key tiles with FP8 (E4M3) P
models:
  - Muse Spark challenge model (attention decode/verify boards)
bottleneck: compute
related:
  - decode-attention-instruction-diet
  - per-weight-instruction-budget
  - hand-sass-headroom-gate
  - fixed-clock-ncu-replay-timing
  - verify-emitted-code-before-inferring
  - profile-on-real-hardware-first
  - sass-resource-build-gate
  - perturbation-slope-binding-resource
projects:
  - project: sass
    status: default
    date: 2026-10-23
    result: "Verify loop on v7: 414.1 executed warp-instructions per warp-iteration (Research model
      420.5) vs static 923; corrected Dev 3's budget from 34.8 to ~25.9 per key-head"
  - project: muse-kernel
    status: default
    date: 2026-10-28
    result: "Verify 32 full: 1,654 consumer warp-instructions per 64-key tile (~730 softmax core, 32
      wgmma, ~760 overhead); removable overhead at most ~2-3% of consumer issue"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: "fused MoE readers' aggregate issue floors stay below their byte floors (d1s #6 12.583 vs
      26.410 us; v32s #7 87.831 vs 155.802 us)"
lineage:
  origin: Original to the SASS GEMM session's Muse Spark assignment (2026-10-23) and the Muse
    attention team's census task (2026-10-28). Uses NVIDIA Nsight Compute's source counters and
    nvdisasm as documented tools.
  credit:
    - the project team
    - Claude (SASS GEMM session)
    - Muse Spark Dev 1-6
    - Muse attention agent (task 5)
    - NVIDIA Nsight Compute
  confidence: high
  source_urls:
    - https://docs.nvidia.com/nsight-compute/NsightComputeCli
---

## What it does

When a kernel's inner loop is issue bound, the lever is removing instructions, and the budget question is how many
instructions per iteration the loop executes and which of them are removable. Counting instructions in the SASS
listing (static counts) answers the wrong question: predicated-off code, both arms of a branch, peeled iterations and
code outside the hot path all count once, whether they run or not. The census uses ncu's per-PC executed counts
instead, divides by the exact number of loop iterations, and attributes the result to source lines and opcode classes,
so the team can see what the loop really issues and what an instruction diet could win.

## How it works

1. **Profile with source counters.** One profiled launch with `-lineinfo`, cold caches (`--cache-control all`),
   `--warp-sampling-interval 0`, exporting the source page as CSV (`--page source --csv --print-source sass`). The
   Muse census took the first graph replay after the bench's L2 flush.
2. **Per-PC tables.** `tools/ncu_pc.py` reads the CSV and reports, per PC: `Instructions Executed` (warp
   instructions), `Thread Instructions Executed`, `Predicated-On Thread Instructions Executed` and stall samples.
   Modes: `opcodes` (executed per opcode with predicated-off share), `predoff N` (PCs wasting the most issue on
   predicated-off lanes), `range LO HI` (listing by offset). `ncu_stall.py` gives stall reasons and `ncu_bins.py`
   region bins; `loopcount.py` gives the hottest loop's static count for comparison.
3. **Join to source.** Map each SASS PC to a source line with `nvdisasm -g` on the same cubin, and verify the join
   (the census matched 6332 of 6424 opcodes; check for zero opcode mismatches on the lines used). Attribute inlined
   helpers by enclosing function and SASS-offset ranges; report helpers whose SASS appears in two roles as
   "shared-ambiguous" rather than guessing.
4. **Exact denominator.** Count loop iterations from the inputs, not from an estimate. For verify 32 full: the sum over
   the 32 requests of ceil((seq_len + 8) / 64) with the exact seed-612 lengths (74,427 to 85,697) = 40,202 consumer
   tiles in the launch.
5. **Cross-check against an ideal.** MUFU.EX2 executed 10,577,272 times = 263.1 per tile against the ideal 256 (8192
   exponentials per tile / 32 lanes); the excess is the online-softmax rescale exponentials. If the cross-check is far
   off, the denominator or attribution is wrong.
6. **Bucket.** Per tile: consumer body, consumer helpers, producer, prologue; then by opcode class (integer/address,
   FP math, MUFU, conversion and pack, wgmma, barriers) and by labeled source lines (addressing, loop/stage control,
   tests, descriptors, barriers).

## Why it fits the hardware and the model

The Muse attention kernels on H200 are warp-specialized (producer warps load KV with TMA, consumer warpgroups run
wgmma and the softmax), and the verify path's consumer loop is issue bound: the softmax's exp, scale and E4M3 pack per
key dominate. That makes per-tile instruction counts a direct proxy for time on that path. Decode shapes are not issue
bound, and the census shows it: on d32 full, cutting a fifth of the instructions bought about 1%.

## Results

**SASS GEMM session, Oct 23 (attention diet on v7, H200 NVL VM, one launch, NVL clocks).** The verify loop executed
414.1 warp-instructions per warp-iteration against Research's model of 420.5, while the static loop listing for the
same kernel was 923. Dev 3 had budgeted from static counts (556 interior instructions), so the executed count
corrected the budget from about 34.8 to about 25.9 per key-head, and the leader's target of about 20 was closer than
the team's research table said. The diet then moved executed counts 414.1 (v7) -> 400.1 (opaque loop invariants) ->
380.5 (+ uniform g). Kernel-level: v32 full 139.24M -> 134.67M warp-instructions (-3.3%) gave 326.1 -> 324.9 us in the
single ncu launch and 328.6 -> 323.3 us in graph replay (-1.6%); d32 full with diet 76.51M -> 61.12M (-20.1%) gave only
-1.1 to -1.3%, showing decode is not issue bound.

**Muse census, Oct 28 (verify 32 full, case 11 base build):**

| Bucket | Warp-instructions per 64-key tile |
|---|---|
| consumer body | 897.6 |
| consumer helpers (inlined, attributed) | 729.4 |
| flat_finalize (amortized) | 27.3 |
| **consumer total** | **1654.3** |
| producer + helpers | 464.7 |
| shared-ambiguous helpers | 233.8 |
| kernel prologue | 26.5 |
| all | 2379.3 |

Of the 1,654 consumer instructions, about 730 are the exp/scale/pack chain and 32 are wgmma; about 760 (46%) are
overhead by line label (addressing, loop control, tests, descriptors, barriers). The identifiable removable part sits
in two per-tile tests (PK2 overflow about 112 with its vote, RARE about 69) and is worth at most a few tens of
instructions per tile, about 2-3% of consumer issue, if both were halved. Everything else large was essential math or
already-hoisted addressing at its floor. The census changed no code; it closed the question of a further instruction
diet on that loop.

**Muse MoE census, decode-wf (W4A16 NVFP4 expert kernel, TINY2 at verify 1 and WGS at verify 16/32 and decode 32).**
The same counters, divided by weight tiles, put TINY2 at 19.487 warp-instructions per tile (core loop 15.71) and WGS at
23.10 per tile at v32 and 22.79 at v16 (core 18.45). Issue fill was 44.6%, 58.8% and 60.1% and DRAM throughput 51-56%,
while the 4.2 TB/s streaming floors were 26.96, 141.5 and 121.3 us against 47.36, 231.36 and 192.19 us measured; the
WGS issue floor at those counts is 137.9 us. The FP4 decode costs 9 operations per tile (1, 2, 2 and 4 for the four
nibble registers), plus 4 HMUL2 for the block scales and 1 MMA; a CPU search over register layouts found none below 9.
TINY2's top stall was the barrier (37.7%), and the practical WGS floor came out near 19.5 instructions per tile. The
census turned the MoE team away from further decode diets and toward the barrier and the x-ring/weight-ring schedule.

**When counters are blocked: a static count of straight-line code (Dev 5, rs12, Oct 25).** ncu counters failed on
the team's RunPod pods (`ERR_NVGPUCTRPERM`) and the shared pod refused ssh, so Dev 5 counted the cubin of the 12-bit
coded wgmma RS kernel (`rs12_s4st7_nored`, pooler m128) statically. That was valid here only because its loop is fully
unrolled with no data-dependent branches besides barriers; the census page's warning above (923 static vs 414
executed) applies to any loop that is not. Per consumer iteration (two k-blocks, 64 weights per lane): unpack LOP3 34,
PRMT 32, SHF 14, IMAD 27, VIADD 17, IADD3 2, at most 1.97 vector instructions per weight (a standalone decode probe
gave 1.16-1.42 ALU + 0.27 IMAD); LDS 6, 0.09 per weight; HGMMA 8 + WARPGROUP 5, 0.20 per weight; uniform-pipe and
control instructions at most 3.84 per weight, inflated because the extraction also caught producer-warp code. The
total, at most 6.1 lane-instructions per weight, sat under Dev 1's ~7.5 budget, while the measured mainloop was
17.4 us for 50.3 MB (~2.9 TB/s, ~22 GB/s per SM on 128 CTAs). Dev 5's reading: the m128 loop is bound by stream
latency and occupancy of 128 single-tile CTAs (one wave, no persistence), not by decode issue. Ring depth barely
mattered (7 stages 17.41 us, 5 stages 17.54), and Dev 1's later comparison put the loop within ~1.4 us of CUTLASS
example 55's rate, which moved the levers to the epilogue and exception handling.

**Muse decode-layer breakdown (Nov 2, 2026).** Matched NCU passes gave each sliding node's executed warp instructions; the aggregate issue floor is instructions / (528 x 1,980) us and the max-SMSP floor uses the busiest scheduler. For the fused MoE readers the issue floors stayed below the byte floors (d1s #6: 13.16M instructions, 12.58/14.06 us vs 26.41 us bytes; v32s #7: 91.8M, 87.8/103.1 us vs 155.8 us), so bandwidth remained the larger counted requirement. The breakdown warns that these averages do not exclude a bottleneck inside one warpgroup or phase.

## Tradeoffs and pitfalls

- Torch extensions are cached by a name derived from the build defines (here a SHA-1 of them), so two builds with
  colliding names silently load the same cubin; the MoE census team built every variant in a fresh
  `TORCH_EXTENSIONS_DIR` and hashed the SASS before profiling.

- Static counts mislead: 923 static vs 414 executed per iteration on the same loop.
- Line attribution smears for inlined code: use-site instructions often land on the definition line. Keep a
  shared-ambiguous bucket and treat the consumer total as a lower bound by about that much.
- The census counts instructions, not stall cycles. Fences and wgmma waits issue few instructions but serialize; for
  their cost use stall sampling (the Muse team's TMAPG.md found consumer barrier stalls dominated by the warpgroup
  depbar at QGMMA lines, an essential sync).
- Profile on a box with working performance counters. The team used a Vast H200 NVL VM; NVL clocks differ, so use
  ratios from it, not microseconds.
- One profiled launch with cache control is not judge timing. The diet's -0.4% in the ncu launch was -1.6% in graph
  replay; a judge-like A/B decides.
- A 20% instruction cut that buys 1% means the loop is not issue bound; check the slope before investing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [5. Nsight Compute CLI — NsightCompute](<https://docs.nvidia.com/nsight-compute/NsightComputeCli>)

## Related techniques

- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<./perturbation-slope-binding-resource.md>)

<!-- END GENERATED REFERENCES -->
