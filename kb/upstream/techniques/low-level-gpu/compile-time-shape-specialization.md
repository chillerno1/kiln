---
id: compile-time-shape-specialization
name: Compile-time specialization of launch shapes and kernel variants
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - gemm-gemv
  - quant-weights
summary: Turn shape metadata (heads, page size, q_len, stage counts, thread-to-row domains) and
  format choices (codebook, bits per weight) into template constants per kernel instance, so
  shape-dependent address and control work and the registers it holds disappear; the Muse attention
  screens show it removes 8-15% of static instructions but often buys under 1%, and can backfire
  with stack frames or extra functions, so gate it on SASS.
hardware:
  - H200 (sm_90a)
  - RTX 3090 (sm_86)
hardware_features:
  - register file / occupancy
  - uniform datapath (UIMAD, ULEA)
  - instruction slots
  - local-memory stack frames
model_features:
  - fixed scored shapes on the attention board (verify q_len 8/16/32, page size, head counts)
  - EXL3 trellis weights with per-tensor codebook and k2 bit width
models:
  - Muse Spark challenge model (attention board)
  - Qwen4-35B-A3B (q4x trellis)
bottleneck: compute
related:
  - per-format-kernel-specialization
  - template-trip-count-instead-of-predicated-mma
  - device-dependent-attention-tile-shapes
  - ring-stage-index-and-parity-bookkeeping
  - instruction-cache-hot-code-budget
  - sass-resource-build-gate
  - host-precomputed-magic-division
  - 32-bit-index-and-address-arithmetic
  - exl3-trellis-mma-decode-gemv
  - branch-free-loads-before-branches
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: Clean v1 entry 6,040 -> 5,160 instruction slots; static loop 542 -> 507; first timing screen
      a small, unconfirmed gain; v5 with explicit ring-slot arguments reached a 502-slot loop
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "Fixed prologue pass domains (512 threads, RPP128/NR160/NP2): image 3,008 -> 2,768
      instructions, FP8 CVT 48 -> 32, PRMT 34 -> 26; case 7 +0.6264% (48 pairs) and +0.6173% (96
      pairs) on one H200"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "Static kill before any GPU time: B16/B32 specialized entries added an 80-byte stack frame
      and 22 LDL / 5 STL sites in the loop, although they removed 72 of 373 address/control sites
      (loop 1,044 -> 1,018)"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: "Whole default-mode specialization: 42 -> 60 functions; executed savings S3 -4 slots, S4
      cached -1 / drain -3; static reject"
  - project: q4x
    status: default
    date: 2026-12-06
    result: All 21 (k2 x codebook) configurations bit-exact on the SM86 FP16 MMA paths; k2 = 4/6 added;
      gain not measured in isolation
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: +.1193% shape alone, +.3380% with prewait
lineage:
  origin: Standard C++ template specialization. The Muse attention screens are original to the
    project's Muse Codex team agents (attention-clean-native lineage); the q4x per-(k2, codebook)
    trellis kernels are original to q4x. The trellis format itself is EXL3/QTIP.
  credit:
    - the project's Muse Codex team agents (Dev 2 and attention-bespoke workers)
    - the project team / q4x agents
  confidence: high
  source_urls: []
---

## What it does

A general kernel reads its shape from parameters: number of heads, page size, query length, pipeline stage count,
which threads load which rows. Every such value costs address math, loop control and registers at run time, and it
blocks optimizations the compiler could make with a constant (strength-reduced division, unrolled loops, dead
branches). When the serving or benchmark shapes are known, each shape can get its own kernel instance with those
values as template constants.

The Muse team measured this carefully on the H200 attention board. Specialization reliably removes static
instructions, but the executed savings in the hot loop are often small, and it can add costs: stack frames, more
functions to keep in the instruction cache, and leftover fallback code. q4x uses the same idea for weight formats,
where it mainly keeps register pressure low.

## How it works

**Constant scored metadata (attention-bespoke).** The full-verify kernel was compiled with the scored shape's heads,
page size, q_len and stage counts as constants. The instruction audit counted the result in the loaded SASS:
the clean v1 entry dropped from 6,040 to 5,160 instruction slots and the static loop from 542 to 507.

**Fixed prologue pass domains (KH prologue).** For the known launch shape of 512 threads, the preparation passes were
made explicit as template constants (RPP128, NR160, NP2): pass 0 covers 128 query rows, pass 1 covers 32 K/V rows in
threads 0..127. Every eager input load, row computation, conversion, store address and width, and synchronization edge
stayed; only the control flow for impossible thread/row combinations went away. The image shrank from 3,008 to 2,768
instructions; FP8 conversions dropped 48 -> 32 and PRMT 34 -> 26. Registers stayed at 128, no stack, one CTA per SM,
132 resident blocks.

**Per-format trellis kernels (q4x).** The EXL3 trellis MMA kernels are templates on `K2` (bits per weight times 2)
and `CB` (codebook id), with `if constexpr` choosing the decode per codebook. Separate instances for k2 = 4, 6, 8, 10,
12 and each codebook remove runtime branches and indexing arrays, which keeps registers low enough for more resident
warps to hide DRAM latency.

```cpp
template <int K2, int CB> __device__ ... decode(...) {
    if constexpr (CB == 0) { ... } else if constexpr (CB == 1) { ... }
}
```

## Why it fits the hardware and the model

The Open Kernel Challenge attention board scores a fixed set of shapes, so specialization is cheap to deploy there; a
host dispatcher picks the instance and a generic path covers anything else. On Hopper, much shape math runs on the
uniform datapath, so removing it frees issue slots without touching the vector pipes, but the hot loop at batch 1 is
latency-bound, so fewer slots rarely translate one-for-one into time. For q4x on the RTX 3090, the trellis decode is
register-heavy and the kernels need occupancy to hide HBM latency, so removing runtime-indexed arrays matters more
than instruction count.

## Results

| change | conditions | result |
|---|---|---|
| constant scored full-verify metadata | H200 attention, static SASS + first timing screen | entry 6,040 -> 5,160 slots; loop 542 -> 507; small unconfirmed gain, not promoted |
| modulo-3 ring counter rewrite (v4) | same | loop grew to 522 slots (fallback checks kept the reciprocal-multiply sequences); registers 109 -> 104; mixed timing, not promoted |
| explicit slot arguments (v5) | same | hot loop 502 slots with no modulo sequence; entry 5,192 slots; 16 correctness cases pass |
| KH prologue pass domains | H200, case 7, paired within one GPU | +0.6264% (48 pairs), +0.6173% (96 pairs) |
| public full-verify metadata specialization (B16/B32) | static gate | 80-byte stack frame, 22 LDL / 5 STL in the loop: killed before GPU time |
| whole default-mode specialization | static gate | 42 -> 60 functions; executed savings -4 / -1 / -3 slots: rejected |
| q4x k2 = 4/6 trellis MMA kernels | RTX 3090 (sm_86), q4x-verify trellis-test | 21 configurations bit-exact; speed not measured in isolation |

**Muse decode layer (Nov 1, 2026).** A dedicated batch-256 WGS module with the token count as a device-side constant gained +.1193% alone and +.3380% together with a prewait change.

## Tradeoffs and pitfalls

- **Ring sizes and modulo.** A three-buffer ring indexed with `% 3` compiles to `UIMAD.WIDE.U32` with the
  `-0x55555555` magic constant plus shifts. Prefer power-of-two ring sizes or carry the slot index explicitly. But
  check before rewriting: a later carried-counter attempt (FA_RINGC, ledger) found the `% 3` / `% 6` by a constant
  were already short IMAD.HI sequences and the counters' compare/select wrap cost as much (loop 545 -> 542 at v16,
  631 -> 634 at v32), so it was dropped before timing.
- **Stack frames.** Specializing can change register allocation enough to introduce local-memory spills; one
  specialization added 22 LDL / 5 STL inside the loop. Gate every variant on zero new stack or local traffic.
- **More functions.** Specializing every mode multiplied functions (42 -> 60) and grew code that competes for the
  instruction cache (see [instruction-cache-hot-code-budget](<./instruction-cache-hot-code-budget.md>)). Specialize only the scored or served shapes.
- **Static savings are not executed savings.** Much of the removed code in the KH prologue was unreachable anyway;
  the active math and traffic did not change. Count executed slots on the hot path, then time.
- **Keep the fallback correct.** Shapes outside the specialized set must take a generic path that is tested too.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Compile the expert GEMV body separately per weight format](<../gemm-gemv/per-format-kernel-specialization.md>)
- [Template the per-item tile count instead of if(i<n) around MMA](<./template-trip-count-instead-of-predicated-mma.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<../attention-kernels/device-dependent-attention-tile-shapes.md>)
- [Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping](<./ring-stage-index-and-parity-bookkeeping.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<./instruction-cache-hot-code-budget.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [Host-precomputed magic multiplier for device integer division](<./host-precomputed-magic-division.md>)
- [32-bit index and address arithmetic with host-checked bounds](<./32-bit-index-and-address-arithmetic.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [Issue loads before any branch; branch-free selects](<./branch-free-loads-before-branches.md>)

<!-- END GENERATED REFERENCES -->
