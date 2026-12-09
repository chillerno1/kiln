---
id: l2-cold-weight-rotation-benchmarks
name: L2-cold benchmarking by rotating weight copies larger than L2
category: methodology
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Time kernels as graph nodes or batched launches while cycling their weights through copies
  several times the L2 size (or flushing L2 before each call), and price split, CTA-count and
  prologue choices only from cold stamps, because large L2s make warm numbers lie.
hardware:
  - RTX 5090 (sm_120a, 96 MB L2)
  - V100-SXM2-32GB (sm_70, 6 MB L2)
  - H200 SXM (sm_90a, 50 MB L2)
hardware_features:
  - 96 MB L2 on RTX 5090
  - 6 MB L2 on V100
  - CUDA graphs
  - CUDA events
  - L2 flush by large write/read
  - instruction cache
model_features:
  - decode weights read once per token
  - every layer streams its own weights
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
  - Nanbeige (EXL3 projections)
bottleneck: memory bandwidth
related:
  - l2-prefetch-survival-microbenchmark
  - lab-to-engine-transfer-pitfalls
  - memory-placement-timing-noise
  - fixed-clock-ncu-replay-timing
  - interleaved-paired-ab-order-swap
  - judge-faithful-timing-replica
  - achievable-rate-reference-microbenchmarks
  - instruction-cache-hot-code-budget
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "Qwen3.5-9B ffn_up Q4_K 12288x4096, RTX 5090, L2 cold: 8 rows 40.8 us plain -> 22.2 us tiled
      vs 64.2 us bf16 cuBLAS"
  - project: sass
    status: default
    date: 2026-10-13
    result: "9b.qkv M=1 bf16 on RTX 5090: 41.4 us cold vs 15.6 us warm"
  - project: sass
    status: default
    date: 2026-10-13
    result: Driver-API replica of linear.rs launch over >=512 MB of weight copies; module-to-module
      noise floor +-1%
  - project: volta
    status: default
    date: 2026-10-23
    result: V100 labs rotate 2-8 weight copies past the 6 MB L2; vmm3 matched the reference bit for bit
      and ran 5-9% faster at t=1
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "16 KV splits at verify 16 sliding: warm trace predicted -1.5 us, cold judge timing measured
      +0.6 to +0.8 us (a loss)"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: EXL3 projection benches with a 256 MiB L2 flush before each timed call
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: write-flush gave 1.02076; corrected 256 MiB read-flush gave .887 for the same candidate
lineage:
  origin: Original to the project's projects. Each engine team hit warm-L2 flattery independently;
    pocket-engine found it while tiling Q4_K on the 5090. Flushing L2 between timed calls is
    standard GPU-benchmark practice (NVIDIA nvbench and most contest harnesses do it), but no
    outside source is cited for the rotation scheme.
  credit:
    - the project team
    - Claude (pocket-engine, SASS GEMM and Volta Scout sessions)
    - Muse kernel team
  confidence: high
  source_urls: []
---

## What it does

A decode step reads each weight matrix once per token, from DRAM. A microbenchmark that calls one kernel in a loop
on one weight buffer reads it from L2 after the first call, and on a GPU with a big L2 (96 MB on the RTX 5090, 50 MB
on the H200) a whole small or medium matrix fits. The benchmark then measures a kernel that never exists in serving.
L2-cold benchmarking makes every timed call read its weights from DRAM, either by cycling through enough copies of
the weights that the working set is several times the L2, or by flushing L2 (writing or reading a 256 MiB buffer)
before each timed call.

The same rule extends to design decisions. A change in split count, CTA count or kernel prologue looks different
cold and warm, because the cold prologue and the stragglers it creates are exactly what the warm trace hides. The
Muse kernel team's rule (LESSONS 25) is to price those changes only from cold, judge-like stamps.

## How it works

The variants used across the projects share four parts.

1. **Cold operands.** Allocate N copies of the operand (weights, KV pools, router tables) so that N x bytes exceeds
   about 3x the L2, and have consecutive launches walk the copies round-robin. The SASS GEMM harness rotates past 3x
   the 96 MB L2. pocket-engine's `bench-linear` cycles "through copies that together exceed the L2 cache several
   times". The sass-lab replica bench cycles over at least 512 MB. Volta Scout's V100 labs use 2-8 copies (8 of the
   3.9 MB router, 4 of the KV pools, 2 of the 830 MB head), since the V100 L2 is only 6 MB. Where copies are too
   expensive, flush instead: the Nanbeige EXL3 benches flush with a 256 MiB buffer before each timed call, and the
   Muse judge guarantees a read larger than L2 before each call (the team's harnesses emulate it with a 256 MB sum,
   that is read-only, flush).
2. **Warm producer inputs.** In a real forward pass, the activation the kernel reads was just written by the previous
   kernel and sits in L2. Volta's labs run a small kernel that rewrites the inputs first (h, row lists, q16, as the
   producer would) and subtract its time, so weights are cold and inputs are warm, as in the engine.
3. **Timing that resolves microseconds.** Single-launch event timing is too coarse for 5-40 us kernels. The SASS
   harness puts an event pair around B back-to-back launches so a sample is at least ~300 us, takes 30 samples in 3
   interleaved rounds and reports the median with p10/p90. Volta captures N launches in a CUDA graph and divides.
   Candidate and baseline (for example cuBLAS) are timed in the same interleaved rounds, so drift hits both.
4. **Bit checks alongside timing.** The sass-lab `qbench.py` reproduces the engine's exact launch (grid, split-K,
   128 threads) for a real Qwen3.5-9B tensor through the ctypes driver API, times images interleaved A B C A B C,
   and checks split-K partials bit for bit on 8 activation inputs. `final_bench.sh` runs 3 independent processes of
   40 samples each; `locked_bench.sh` repeats at a locked 2400 MHz clock (reset in the same command) with a
   swapped-order control.

Two extensions show up in Volta. `THRASH=1` runs a `vthrash` kernel before each call to evict the instruction
cache, for kernels whose code is large. `VOLTA_REPLAY=<kernel>` re-launches one kernel inside the engine's own
memory, which avoids lab-vs-engine allocation differences entirely. Volta also times a "stream" baseline: a plain
coalesced 16-byte read of the same bytes, graph-timed, which gives the achievable floor including launch cost
(about 690 GB/s on V100 rather than the spec sheet's number).

## Why it fits the hardware and the model

The bigger the L2 relative to one layer's matrices, the more a warm benchmark lies. On the RTX 5090 a 9B model's
qkv projection fits in L2 entirely, so warm timing reports L2 bandwidth, not DRAM bandwidth: 15.6 us warm against
41.4 us cold for `9b.qkv` at M=1 in bf16, a 2.7x error. At batch 1 decode every weight is read once per token, so cold
is the only regime that matters. The rule matters less for prefill-sized GEMMs that are compute bound, and for
operands that really are L2-resident in serving (small router tables reused across layers, activations).

## Results

| Project | Hardware | What cold timing showed |
|---|---|---|
| pocket-engine | RTX 5090 | Qwen3.5-9B `ffn_up` (Q4_K, 12288 x 4096), L2 cold: rows 1 / 8 / 16 / 32 / 64 = 22.8 / 40.8 / 47.2 / 65.4 / 71.3 us plain Q4_K, 21.0 / 22.2 / 26.8 / 29.5 / 49.9 us tiled, 61.6 / 64.2 / 65.5 / 66.8 / 78.9 us bf16 cuBLAS. Qwen3.8-27B `ffn_gate` at 8 rows: 34 us tiled, 77 us plain, 109 us bf16. Changed which GGUF path wins at which row count. |
| sass (sass-gemm) | RTX 5090 | Warm and cold differ by up to ~3x at decode shapes (9b.qkv M=1 bf16: 41.4 cold vs 15.6 us warm). |
| sass (sass-lab) | RTX 5090 | Two modules with identical `.text` differ by up to +-1% from order and placement, so changes of 1% or less are noise. |
| volta | V100 | Rotated-copy labs gave bit-identical comparisons against the engine kernels; vmm3 dense 4-bit matmul ran 8.4 -> 8.0 us (q_b/8), 8.1 -> 7.4 us (o_a/8) at t=1 with 4 rotated copies, against a 5.0-5.8 us stream floor. |
| muse-kernel | H200 | A warm trace said 16 KV splits would save 1.5 us at verify 16 sliding; under the judge's cold timing it lost 0.6-0.8 us (cold prologue on 2 CTAs/SM, a straggler CTA, a 16-partial merge). The regression was avoided. |
| other:nanbeige | GPU not recorded | EXL3 projection-only ceilings measured with a 256 MiB flush before every call. |

**Write-flush pitfall (Muse decode layer, Nov 2, 2026).** A private FP32 router K-partial candidate measured 1.02076 under a write-flush cold protocol; the corrected 256 MiB read-flush gave .887. The write-flush can keep weight lines in L2, so it is not qualified cold-stream evidence and was demoted to diagnostic only.

## Tradeoffs and pitfalls

- Rotated copies cost memory: 3x a 96 MB L2 is about 300 MB per operand, fine for one matrix but not for a whole
  model. For large heads (830 MB on Volta) two copies already exceed L2.
- A flush between calls makes each call pay a cold start, which is right for serving decode but overstates cost for
  operands that stay L2-resident in the real pipeline. Keep producer outputs warm (Volta's rewrite kernel) so the
  benchmark is cold only where serving is cold.
- Even cold, standalone labs miss per-node graph overhead and stream overlap present in the engine; see
  [lab-to-engine-transfer-pitfalls](<./lab-to-engine-transfer-pitfalls.md>). Replaying the model's own layers from CUDA graphs (pocket-engine later, Volta's
  `VOLTA_REPLAY`) is closer than any synthetic rotation.
- Default clocks on a shared desktop GPU vary +-3-7% from power capping and desktop clients. The SASS session
  switched to Nsight Compute replay at a fixed 1.965 GHz base clock with L2 flushed for A/B work (spread +-0.1%),
  and used a GPU lock file (`[local path]`) around every GPU job. NVML clock locking became unavailable
  mid-session once when another agent upgraded the driver userspace without a module reload; a reboot restored it.
- Flush with a read, not a write. The Muse kernel team found (supervisor LESSONS 6f) that a 256 MB write flush
  leaves dirty L2 lines that write back during the timed kernel: it added 0.5-6.3 us per call that the judge does
  not charge, made a -1 us change look like a win, and made MoE bs1 GEMM1 read as 17.5 us when it was 14.0 us.
- Changes under about 1% are noise between modules even when the code is identical; do not chase them with this
  harness alone (see [memory-placement-timing-noise](<./memory-placement-timing-noise.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Two-kernel L2-survival microbenchmark before cross-kernel prefetch](<./l2-prefetch-survival-microbenchmark.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)

<!-- END GENERATED REFERENCES -->
