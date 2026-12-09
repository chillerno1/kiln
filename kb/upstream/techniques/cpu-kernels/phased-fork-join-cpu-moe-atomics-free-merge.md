---
id: phased-fork-join-cpu-moe-atomics-free-merge
name: Phased fork/join CPU MoE executor with atomics-free weighted merge
category: cpu-kernels
secondary_categories:
  - moe
  - launch-fusion
summary: Run a layer's CPU-resident experts for a batch of tokens as five fork/join phases on a
  spinning pool (activation prep, gate_up GEMV, SwiGLU + requantize, down GEMV, weighted merge),
  with tasks partitioned so every output element has exactly one writer, so the router-weighted
  merge needs no atomics and nothing allocates inside tasks.
hardware:
  - i7-12700K (8 P-cores used, AVX-VNNI) + 128 GB DDR4 (the test machine)
  - local RTX 5090 workstation
hardware_features:
  - P-core-pinned spin-then-park thread pool
  - AVX-VNNI T16 GEMV
  - GPU scatter-add of compact CPU partials
model_features:
  - "Qwen3.8-Flash-Next: 512 routed experts top-10 + shared, 48 MoE layers; ~5% of picks (1-1.5
    experts per layer) run on the CPU"
  - "DeepSeek-V4.1: 384 experts top-6, 40 layers"
  - Hadamard-rotated T16 experts (suh / svh scales, Hadamard per 128 inputs)
models:
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - pinned-spin-then-park-cpu-expert-pool
  - barrier-free-small-cpu-expert-schedule
  - t16-trellis-avx-vnni-fused-decode-gemv
  - multi-token-cpu-gemv-weight-decode-reuse
  - cpu-gpu-split-of-ram-resident-experts
  - hadamard-128-expert-rotation
  - coarse-block-int8-activation-quant
  - spinning-threads-own-physical-core
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Optimization pass, local p50: 3 experts x 5 tokens 420 -> 339 us; 10 x 1 ~520 -> ~473 us; 1
      x 1 ~68 -> 61 us; compact prefill partial: merge 68 -> 38 ms at 8K tokens (local)"
  - project: dsx
    status: default
    date: 2026-10-17
    result: Original design (one barrier, down rows owned per worker, ~1 us per hot pool call); later
      made barrier-free for small calls by T16Sched (5911e17)
lineage:
  origin: "dsx's CpuMoe design (the project's dsx, October 2026: x quantized across workers, h
    quantized per 256-block by the last finisher, down rows owned per worker). qfnx (December 2026)
    restated it as five explicit phases with a weighted merge phase; the per-task allocation fix
    came from qfnx's own research pass (NEO_ENGINES_RESEARCH_V2 section 2.3)."
  credit:
    - the project team / dsx agents (original CPU MoE executor)
    - the project team / qfnx Claude engine agent (five-phase executor)
    - qfnx research pass V2 (allocation audit)
  confidence: high
  source_urls: []
---

## What it does

In a hybrid engine the experts a layer assigns to the CPU sit on the layer's critical path: the GPU waits for the
CPU's partial result before it can finish the MoE block. Each call is small (tens to hundreds of microseconds), so
the executor's overheads (thread wakeups, barriers, heap allocation, atomic adds into a shared output) are of the
same order as the math. The phased executor splits the work into a few data-parallel phases with one fork/join each,
and partitions every phase so no two tasks write the same element.

## How it works

qfnx's `CpuMoe` runs a layer's cold experts ("jobs", each with its `(token, router weight)` pairs) for a batch of
tokens in five phases, each one fork/join on the spinning pool:

| Phase | Task unit | Work |
|---|---|---|
| 1 | (job, token, 128-input group) | `x * suh_gu`, Hadamard-128, int8 quantize (scale per group, duplicated layout for vpdpbusd) |
| 2 | (job, column chunk) | T16 GEMV of `gate_up` for all of the job's tokens at once (one weight decode for up to 8 tokens) |
| 3 | (job, token, block) | finish gate/up blocks (output Hadamard, `svh`), `silu(gate) * up`, then `* suh_down`, Hadamard, quantize |
| 4 | (job, column chunk) | T16 GEMV of `down` |
| 5 | (token, block) | for every job touching the token: finish its down block, scale by the router weight, add into `out` |

The merge (phase 5) is indexed by output, not by job: one task owns `(token, block)` and loops over every job that
routed that token. No two tasks write the same output element, so plain stores work and there are no atomics or
per-thread partial buffers to reduce. Phases 2 and 4 partition by output column chunk, so each GEMV output element
also has one writer.

Engineering rules that came out of the optimization pass:

- **No allocation in the hot path.** Buffers are allocated once and reused across calls; worker closures use stack
  arrays (`[ActRef; 16]`, `[*mut f32; 16]`) and preallocated scratch.
- **Convert scales inside the parallel tasks.** f16 `suh`/`svh` conversion had been running single-threaded on the
  caller before phase 1.
- **One weight decode for up to 8 tokens.** Previously 5 tokens ran a 4-token pass plus a 1-token pass, and the
  4-token kernel spilled its accumulators.
- **Compact prefill partial.** In prefill only the token rows a CPU expert touched are gathered and written; GPU0
  scatter-adds those rows into its own partial (`eng_scatter_add_rows`) before the merge, instead of the CPU
  producing a dense `tokens x hidden` partial.

dsx's original `CpuMoe::forward_t16` has the same shape with different phase boundaries: workers prepare `x` per
(expert, token, 256-group); gate/up runs in units of 4 tile columns; whoever finishes a 256-block of an expert's
outputs applies the output Hadamard, `svh` and SwiGLU and prepares that block of `h` for down; then down runs in
units of 128 outputs, each worker owning its outputs. dsx later removed the barrier between gate/up and down for
small calls ([barrier-free-small-cpu-expert-schedule](<./barrier-free-small-cpu-expert-schedule.md>)).

## Why it fits the hardware and the model

A top-10 MoE layer that sends 1-3 experts to the CPU has very little work per call, spread over 8 P-cores. Each
fork/join on a pool that keeps spinning costs about a microsecond, so five phases per layer are affordable, while
OS wakeups (tens to hundreds of microseconds) or allocator contention across eight threads are not. Owner-computes
partitioning matters more on the CPU than on a GPU: atomic float adds on x86 are CAS loops on contended cache lines.
The Hadamard-rotated T16 format forces phase boundaries at Hadamard blocks (the input rotation needs the whole
128-input group, the output rotation the whole block), which is why the phases fall where they do.

## Results

qfnx optimization pass (2026-12-08), local p50 per call:

| Case | Before | After |
|---|---:|---:|
| 3 experts x 5 tokens | 420 us | 339 us |
| 10 experts x 1 token | ~520 us | ~473 us |
| 1 expert x 1 token | ~68 us | 61 us |
| per expert at 5 tokens | 136 us | ~113 us |

The 5-token cost is still about 2x the 1-token cost, which matters for 5-token MTP verify steps. The compact prefill
partial cut the merge from 68 to 38 ms at 8K tokens (local, as recorded in qfnx's engine status). On the test machine two cold
experts per layer took 180-205 us with q38x running concurrently, 120-135 us locally.

## Tradeoffs and pitfalls

- The research pass V2 audit found two `Vec`s allocated in every worker task: about 240 allocations per layer, or
  ~11,520 malloc/free per step across contended P-core threads. Profilers attribute that time to the kernels, so
  audit hot closures for hidden allocation.
- Phases with very many tasks (a whole-prompt prefill group) overflowed the pool's task counter: a 7,168-token
  layer-major prefill group on the test machine issued 83,240 CPU tasks and tripped `assert n < 0xFFFF`. The pool's ticket fields were widened to 20 bits and large
  phases are claimed in batches (see [pinned-spin-then-park-cpu-expert-pool](<./pinned-spin-then-park-cpu-expert-pool.md>)).
- Five fork/joins per layer are cheap only while the pool spins; if workers park between layers, every phase pays a
  wakeup.
- A barrier per phase still leaves threads idle at the end of each phase for tiny calls; dsx's guided tail and
  ready-flag pipelining recover some of it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<./pinned-spin-then-park-cpu-expert-pool.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<./spinning-threads-own-physical-core.md>)

<!-- END GENERATED REFERENCES -->
