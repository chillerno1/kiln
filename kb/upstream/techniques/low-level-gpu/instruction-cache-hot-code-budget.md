---
id: instruction-cache-hot-code-budget
name: "Instruction-cache budget: dead, cold and run-once code slows tuned kernels"
category: low-level-gpu
secondary_categories:
  - launch-fusion
  - methodology
summary: "Code compiled into a tuned kernel costs time even if it never runs: it moves the hot loops
  and makes concurrently running warp-role loops evict each other in the instruction cache (step
  between 32 and 48 KB of concurrent hot code on H200), and after an L2 flush run-once branchy code
  pays ~40-90 ns per taken branch to a cold line. Build one kernel per launch mode, specialize at
  compile time instead of branching at run time, keep cold paths out of line and after the hot
  loops, keep hot code per phase under ~28 KB, and A/B any fusion as a compiled-in-but-not-taken
  stub before writing it."
hardware:
  - H200 (sm_90a)
  - H100
  - B200
  - RTX 4090
hardware_features:
  - instruction cache (ICC)
  - sequential instruction prefetch
  - L2 flush evicts code
  - constant cache
  - ncu stall_no_instruction and sm__icc_requests_lookup_miss
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer, attention decode, MoE
    W4A16, bf16 projections)
bottleneck: latency/launch
related:
  - grid-constant-kernel-params
  - compile-time-shape-specialization
  - template-trip-count-instead-of-predicated-mma
  - ncu-executed-instruction-census
  - l2-cold-weight-rotation-benchmarks
  - judge-faithful-timing-replica
  - host-precomputed-magic-division
  - decode-attention-instruction-diet
  - in-house-persistent-megakernel-attempts
  - dead-end-map-of-killed-levers
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "cand52 MoE, H200, layer d1 / v1: 2,392 never-executed instructions pushing hot loops 38.6
      KB higher +7.4 / +8.6 us (ICC misses 56k -> 134k, no-instruction stalls 3.4M -> 20.7M
      warp-cycles, executed instructions unchanged); +1.3 / +2.0 us at 15.5 KB, +0.7 / +1.4 at 6.3
      KB, +1.1 / +1.5 placed after all hot code"
  - project: muse-kernel
    status: default
    date: 2026-10-24
    result: "H200, attention verify: merge_row_cta compiled into the verify kernel unused +1.5% / +1.2%
      at v16 / v32 full (__noinline__ did not fix it); unused cluster merge code +6% (v32 full 304.5
      -> 326.5 us), back to 304.5 without it"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "runtime branch: judge-like 0.991x vs v11's 1.140x with the same table; v13 as a
      compile-time template variant 1.1379x (no regression)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-28
    result: FINWARM 0.974-1.011 and WSPF 0.987-1.011 on 8 small shapes (flat); bias-free WSPF + FINWARM
      0.995-1.000; a kernel cannot prefetch its own code (device function pointers fault as global
      addresses)
  - project: muse-kernel
    status: rejected
    date: 2026-10-31
    result: runtime exact-width bodies +83 / +107 us (executed instructions 96M -> 139M, ICC misses
      2.3x); power-of-two or 1..4+8 consolidation lost 4.2-4.9% at v16 / v32
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: M1 shared loop core 2600 -> 2016 instructions, .970-.980; exact phase shift .990-1.004
lineage:
  origin: "The measurements and rules are original to the project's Muse kernel teams (decode-wf
    MODEL.md invariants 3 and 15, Oct 24-29 2026). vjeux (okc-2026) independently built per-mode
    instantiations and out-of-line cold paths for the same reason. External corroboration: arXiv
    2609.18662 (H100/B200 CPI steps at 32 KiB and ~128 KiB of SASS), an NVIDIA developer forum
    thread on no-instruction stalls every 256 bytes, ptxas hot/cold layout passes, and
    Kushagrabainsla's muse-spark-open EXPERIMENTS.md (cold merge phase 6,928 vs 2,298 cycles warm)."
  credit:
    - the project's Muse kernel team (decode-wf Supervisor, attention Dev 1 / Dev 3, bf16 Dev 5)
    - hj Codex loop lanes
    - vjeux / Christopher Chedeau (okc-2026)
    - Kushagrabainsla (muse-spark-open)
    - Ranoobaba (OKC team, judge fixed cost)
    - arXiv 2609.18662 authors
    - grigoryevko (nvopen-tools ptxas notes)
    - keell0renz (nvcc codegen-shift note)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.18662
    - https://forums.developer.nvidia.com/t/no-instruction-stalls-every-256-bytes-of-the-binary-code/70424
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/vjeux/okc-2026
    - https://grigoryevko.github.io/nvopen-tools/ptxas/passes/hot-cold.html
---

## What it does

Fusing more work into an already-tuned kernel is the obvious way to save launches and round trips. On the Muse Spark
Open Kernel Challenge boards (H200, timed after an L2 flush), fusions into the fused MoE and the coded GEMVs lost
6 of 6. The cause was not the fused work. Adding code to a kernel changes where its hot loops sit in memory and how
much hot code competes for the instruction cache, and both cost time even when the added code never executes. Code
that does run once per launch (prologues, folds, merges, finalizes) is fetched cold on every timed replay, and taken
branches into it are expensive.

The technique is a budget and a set of layout rules: keep each phase's hot code small, give every launch mode its own
build, keep cold code out of line and after the hot loops, specialize at compile time instead of branching at run
time, and price any fusion with a stub A/B before writing it.

## How it works

### The mechanisms, as measured

The decode-wf team separated four effects with microbenchmarks (H200, box nvcc 13.0, after a 256 MB flush):

| Probe | Setup | Result |
|---|---|---|
| icache.cu | one hot FFMA loop (8 or 16 KB) behind 0-96 KB of never-executed code, 132 CTAs | 13.7-13.9 us (8 KB) and 24.1-24.4 us (16 KB) at every distance: a lone loop doesn't care where it sits |
| icache2.cu | 1-64 KB of straight-line FFMA run once, 132 x 256 threads, cold vs warm | cold minus warm 0.00 / 0.03 / 0.06 / 0.13 / 0.38 / 0.74 / 0.42 us at 1 / 2 / 4 / 8 / 16 / 32 / 64 KB: 2-3 ns per 128 B line, sequential code streams in cheaply |
| icache3.cu | two concurrent FFMA loops, one warp of each per sub-partition, 0-128 KB of dead code between | linear up to 2 x 16 KB hot (43.1 us at 32 iterations); 1.75x slower per instruction at 2 x 24 / 32 / 48 KB; distance changes nothing at 8 or 12 KB loops: a capacity step between 32 and 48 KB of concurrent hot code, no address aliasing |
| icache4.cu | taken branches to cold lines | 40-90 ns per taken branch to a cold line |

From these, MODEL.md invariant 3: in a warp-specialized kernel, several loops (producer, consumers, epilogue roles)
run at the same time, and their combined hot code is what has to fit. Moving the loops (by inserting code ahead of
them) can make them conflict in the ICC even though nothing new runs. ncu confirmed it on the real MoE: the P1 probe
(+38.6 KB of dead code ahead of the hot loops) executed the same 7.88 M vs 7.90 M instructions but had ICC misses
56k -> 134k at d1 (51k -> 129k at v1) and no-instruction stalls 3.4M -> 20.7M warp-cycles (5.5M -> 24.0M at v1), with
every other stall reason flat. The MoE keeps about 20-27 KB hot per phase, close to the step.

Invariant 15 covers run-once code: after the flush, straight-line code costs 2-3 ns per 128 B line, but a taken branch
to a cold line costs 40-90 ns, so ~550 lines of unrolled branchy code (route fold v2) ran 14.4 us on its first call and
4.6 us on an immediate second call. Price new run-once code at ~18 ns per line when it has guarded blocks or
divergence, or count its taken branches at ~70 ns each.

### The rules

1. **One build per launch mode.** vjeux's attention kernel is a template on `MODE` (1 plain split-KV, 2 clusters,
   3 cooperative, `| 4` for grids where each split holds at most one tile, `| 8` speculative), so each build carries
   only its own epilogue; the host picks the build. The Muse team did the same for its merge: separate L=1 and L=8
   `merge_row_cta` instantiations (RM flag) instead of one kernel containing both.
2. **Cold paths out of line, after the hot code.** vjeux marks `cluster_multi` `__noinline__` ("no scored shape uses
   it, and keeping it out of the one-cluster epilogue keeps that code contiguous") and the trap path `spin_fail()`
   `__noinline__` to keep it off the polling loop. Instruction prefetch appears to be sequential with no branch
   prediction (forum anecdote), so a rarely taken block in the middle of a hot range breaks the stream.
3. **Compile-time specialization, not runtime branches.** bf16proj v12 put a runtime branch for an alternate path into
   the gemv12 hot loop and fell from 1.140x to 0.991x; v13 made the same path a template variant and kept 1.1379x.
4. **Budget.** Hot code per phase under ~28 KB (MODEL.md); per arXiv [2609.18662](<https://arxiv.org/abs/2609.18662>), keep each phase's steady-state loop
   under ~32 KiB of SASS and a whole megakernel near 128 KiB. Measure with `cuobjdump -sass` sizes.
5. **Prune per build.** 39.8% of the MoE's TINY2 variant PCs never execute; dead branches of other variants should be
   compiled out. The MoE knowledge file lists pruning WGS's cold `wgs_seg` instantiations (377 KB of body) as an open
   item, with the guess, not yet tested, that their fetch causes the MoE's 12% no-instruction stall.
6. **Gate fusions.** Before writing a fusion's work, A/B the change stubbed in (compiled, not taken) and diff the hot
   loops' SASS and addresses against the base. Put new code after the hot loops. Require a predicted saving well over
   ~1.5 us, since any added block has a ~1 us floor.
7. **Diagnose with ncu.** Compare `sm__icc_requests_lookup_miss` and `smsp__warps_issue_stalled_no_instruction`
   between variant and base. For a region-level census, profile with `--cache-control all --section SourceCounters
   --section WarpStateStats --warp-sampling-interval 0` (the default auto interval collected only 93 PC samples on
   case 0; interval 0 collected ~3,000), export SASS CSV, join addresses to source with `nvdisasm -g` on a `-lineinfo`
   cubin, and cluster stall-bearing addresses with gaps <= 128 B.

## Why it fits the hardware and the model

The OKC judge flushes L2 before each timed replay, so code is fetched from DRAM like the weights, and short decode
kernels (a few to tens of microseconds) cannot amortize it. In every short decode-layer kernel, "no instruction" plus
"constant-cache miss" were 15-25% of stall cycles. Warp-specialized fused kernels run several role loops at once,
which is what makes the 32-48 KB concurrent-hot-code step bite. A long-running prefill GEMM would amortize the same
misses and not notice.

## Results

| Change (H200, OKC boards) | Measured |
|---|---|
| 2,392 dead instructions, hot loops +38.6 / +15.5 / +6.3 KB higher (cand52 MoE, d1 / v1) | +7.4 / +8.6, +1.3 / +2.0, +0.7 / +1.4 us |
| same block placed after all hot code | +1.1 / +1.5 us, no fetch signature in ncu (open) |
| never-called out-of-line function (+96 instr.) taking `const Params&` | +3.0 / +4.9 us; this one is the Params copy, see [grid-constant-kernel-params](<./grid-constant-kernel-params.md>) |
| unused merge_row_cta in the verify kernel | +1.5% / +1.2% at v16 / v32 full; `__noinline__` alone did not fix it |
| unused cluster merge code in the attention kernel | +6%, v32 full 304.5 -> 326.5 us; 304.5 again without it |
| route fold v2 (~550 lines of branchy unrolled code), first vs second call | 14.4 vs 4.6 us; fold closed (it could save only 3.5 us) |
| runtime branch in the bf16 gemv12 hot loop (v12) vs template variant (v13) | 0.991x vs 1.1379x (v11 base 1.140x) |
| runtime exact-width WGS bodies | +83 / +107 us, executed instructions 96M -> 139M, ICC misses 2.3x |
| WGS width bodies consolidated (power-of-two or 1..4+8) | -4.2 / -4.9% at v16 / v32; a shared narrow-N ceiling would save only 0.95 / 1.38 us |
| a compiled-in route stub in the decode layer | ~0.8% at d1 |

The attention team's cold-fetch census (work/attn-muse/ICACHE.md, Oct 28) bounded what layout work could still buy:
stall_no_inst was 17.9% of samples at decode-1 sliding (9.3% in the kernel-entry region, unavoidable), 11.9% at
decode-16 sliding, 6.5% at verify-1 sliding, 6.0% at decode-1 full, 3.7% at verify-1 full, and every other region
was <= 1.2%. They judged further code-layout work worth about 0.5 us and stopped. Running the same shape on other
buffers right after the flush (code, workspace and constants warm, input cold) saved 0.16-1.35 us per small shape,
the ceiling for any warm-up trick.

Kushagrabainsla (another OKC team) measured the same effect independently: one merge phase took 6,928 cycles cold vs
2,298 warm, the whole kernel 10.8 vs 7.8 us; MoE kernels were affected only 0-4%. The same extraction recorded constants that bound such work under the judge:
a pure-read HBM ceiling of 3.6-3.7 TB/s with ~2,000 short CTAs (8.4 MB in 3.6 us up to 67 MB in 18.7 us), random-row
FP8 KV gathers at 2.3 / 3.7 / 4.0 TB/s for 64 / 128 / 256 B rows, a per-kernel fixed cost in the judge graph of
2-3 us (Kushagrabainsla) or 4.5-5 us (Ranoobaba), and that ncu works on Modal H200 with `--clock-control none` while
RunPod blocks it.

Rejected warm-up attempts: calling the finalize in dry mode during the prologue (FINWARM, 0.974-1.011, flat);
prefetching workspace lines and counters to L2 in the prologue (WSPF, 0.987-1.011, flat; bias-free together
0.995-1.000); prefetching the kernel's own code is impossible because a device function pointer is not a readable
global address (the probe load faults). In the bf16 gemv12, a dry pass before `griddepcontrol.wait` saved 0.5 us,
but only behind a >= 10 us producer. Mirage's topk_route uses the same dry-pass idea to warm the i-cache while router
sums arrive.

**Muse decode layer (Nov 3, 2026).** Sharing one gate/up+down compute loop in the M1 MoE cut the core from 2600 to 2016 instructions and lost .970-.980 (+.46-.90 us); the runtime phase divisor added a MUFU.RCP, and replacing it with exact shift metadata brought it to .990-1.004, mostly negative.

## Tradeoffs and pitfalls

- `__noinline__` alone did not remove the code-presence penalty for merge_row_cta; a separate instantiation did.
- Out-of-line functions that take the kernel's Params by reference force a local-memory copy unless the parameter is
  `const __grid_constant__`. Two mechanisms, one symptom: separate them with ncu (fetch shows ICC misses and
  no-instruction stalls; the copy shows a stack frame, LDL and long-scoreboard stalls).
- nvcc shifts codegen by ~5% from unrelated hot-loop edits (keell0renz's note). Use same-codegen controls and hash the
  box's SASS per variant.
- SASS layout depends on the nvcc version; the workstation's 13.4 and the box's 13.0 placed code differently. Take
  SASS evidence from the judge's toolchain (LESSONS 75).
- No-math skeletons don't predict timing of the real kernel's code layout.
- More instantiations cost compile time and binary size, and the host must choose the right build per launch.
- Judge timing noise matters here: untouched shapes moved 3-5% across machines in Kushagrabainsla's runs; use them as
  controls. An early WSPF/FINWARM "gain" of 1.02-1.035 turned out to be measurement bias.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Automated Instruction Encoding Synthesis for Modern GPU ISA Compression](<https://arxiv.org/abs/2609.18662>)
- ["no instruction" stalls every 256 bytes of the binary code](<https://forums.developer.nvidia.com/t/no-instruction-stalls-every-256-bytes-of-the-binary-code/70424>)
- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [grigoryevko.github.io/nvopen-tools/ptxas/passes/hot-cold.html](<https://grigoryevko.github.io/nvopen-tools/ptxas/passes/hot-cold.html>)

## Related techniques

- [const __grid_constant__ kernel parameter structs](<./grid-constant-kernel-params.md>)
- [Compile-time specialization of launch shapes and kernel variants](<./compile-time-shape-specialization.md>)
- [Template the per-item tile count instead of if(i<n) around MMA](<./template-trip-count-instead-of-predicated-mma.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<../methodology/judge-faithful-timing-replica.md>)
- [Host-precomputed magic multiplier for device integer division](<./host-precomputed-magic-division.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<../attention-kernels/decode-attention-instruction-diet.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
