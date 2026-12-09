---
id: stop-ptxas-load-reordering
name: Stopping ptxas from sinking or reordering prefetch loads
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: ptxas's scheduler may sink intended-early prefetch loads to the end of a pipeline step (or
  hoist a wait above work meant to overlap it); a never-taken %clock-based branch to a noinline trap
  (sm_order_point) ends the basic block so loads issue where written, and a %globaltimer-bounded
  mbarrier wait that traps after 20 ms turns a broken transaction count into a fault instead of a
  silent read of unfinished data.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
hardware_features:
  - "%clock"
  - "%globaltimer"
  - ptxas list scheduler / register allocation
  - st.async.shared::cluster.mbarrier::complete_tx::bytes
  - mbarrier.try_wait.parity.acquire.cluster
  - ld.global.nc.L1::no_allocate.v4
  - mma.sync
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC bf16_proj board)
  - Qwen3.5 (pocket-engine quant GEMV kernels)
bottleneck: memory bandwidth
related:
  - opaque-pins-and-warp-uniform-indices
  - ptxas-wgmma-serialization-avoidance
  - force-unroll-keep-arrays-in-registers
  - typed-rust-kernels-cuda-oxide
  - sm120-sass-control-code-hazard-model
  - mbarrier-ring-protocol
  - cluster-dsmem-split-k-combine
  - software-grid-barrier-parity-counters
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-24
    result: "Part of NathenFernandes's register-direct swap-AB GEMV that took bf16_proj #1 on Oct 24 at
      1.5186x (with 12-bit packing); the idiom's own effect was not isolated"
  - project: sass
    status: rejected
    date: 2026-10-13
    result: ptxas sank next-step prefetch loads so each step waited on loads issued ~180 instructions
      earlier; a SASS hoist needs ~24 more registers at 127 regs / 4 blocks per SM; the CUDA version
      that paid for them (distance 2, 3 blocks/SM) was 3% slower
lineage:
  origin: The sm_order_point and bounded-wait idioms are NathenFernandes's (muse-bf16-proj
    submission.py lines 82-87); the qmma load-sinking diagnosis is SASS Lab's; the project's SASS
    Lab brief records the Hopper attention case where ptxas hoisted a wgmma wait above the softmax
  credit:
    - Nathen Fernandes (NathenFernandes)
    - the project team
    - SASS Lab agent
  confidence: high
  source_urls:
    - https://github.com/NathenFernandes/muse-bf16-proj
---

## What it does

Software pipelining in CUDA C++ means writing the loads for step i+N before the math for step i, so their latency
hides behind that math. ptxas is free to reorder independent instructions, and its scheduler sometimes moves the
prefetch loads down next to their consumers, or moves a wait up above the work it was meant to overlap. The
source then says "pipelined" while the SASS is not. This page collects what the project's projects saw and the two
idioms from NathenFernandes's public bf16 projection kernel that deal with it: a compiler fence that pins load
order, and a watchdog on mbarrier waits.

## How it works

**The fence (`sm_order_point`).** ptxas will not move instructions across a basic-block boundary created by a
branch it cannot resolve. NathenFernandes's kernel makes one that is never taken:

```
__device__ __noinline__ void sm_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
__device__ __forceinline__ void sm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) sm_never(p);
}
```

`%clock` is opaque to the compiler and `m` is the runtime token count, so the condition cannot be folded; in
practice `t & m` never equals 0x7fffffff for the small m used. The callee is `__noinline__` so the trap does not
bloat the loop. The kernel calls `sm_order_point(m, outp)` right after issuing the initial ST stages of loads and
again after each in-loop `load(s, si + ST)`, so the next stage's loads are issued at that point rather than sunk
to their use.

**The kernel it lives in.** A register-direct swap-AB GEMV: BF16 weights are pre-permuted offline into mma
A-fragment order `[n/16, k/64, 32 lanes, 32 values]` (`sm_units`), so each lane loads its fragment with
`ld.global.nc.L1::no_allocate.v4.s32` straight into the `mma.sync` A registers. Stages sit in a register ring
(`w[slot][j][l]`), which is exactly the structure ptxas likes to reschedule. Cluster split-K pushes partial sums
with `st.async.shared::cluster.mbarrier::complete_tx::bytes` into rank 0's shared memory, guarded by
`mbarrier.arrive.expect_tx`. Larger shapes use pinned cuBLASLt algorithm descriptors restored offline (gated on
cuBLASLt version 130101).

**The watchdog (`sm_wait_bar`).** The rank-0 wait for split-K partials is bounded:

```
if (sm_mbar_try(bar)) return;              // try_wait.parity.acquire.cluster
t0 = %globaltimer;
while (!sm_mbar_try(bar)) if (%globaltimer - t0 > 20000000ull) __trap();   // 20 ms
```

A wrong `expect_tx` byte count then faults the device instead of hanging or, worse, letting the consumer proceed on
partials that never fully arrived. The first try is outside the timed loop, so the fast path reads no timer.

**When the fix is registers, not order (SASS Lab).** In pocket-engine's `qmma_q5_k_32` on the RTX 5090, ptxas
sank the next-step prefetch loads to the end of each step, so each step waited on loads issued only about 180
instructions earlier. The kernel was at 127 registers and 4 blocks per SM. Hoisting those loads needs about 24 more
live registers per step. A fence alone cannot create those registers; the CUDA-level variant that paid for them
(prefetch distance 2, which drops to 3 blocks per SM) was 3% slower. SASS Lab's conclusion was that winning there
needs joint register allocation and scheduling, which is a compiler's job, not a patch.

## Why it fits the hardware and the model

The idiom matters wherever a kernel relies on loads being in flight across a step: register-ring GEMVs at batch 1,
which are bandwidth-bound and need many bytes in flight per SM, and Hopper producer/consumer pipelines. It is
cheap (one `%clock` read, a compare and a predicated call per step) and changes no data layout. It does not help
when the register file is the real limit, as in the qmma case.

## Results

| Case | Measured |
|---|---|
| NathenFernandes register-direct swap-AB GEMV with `sm_order_point` and bounded waits (H200, OKC bf16_proj) | bf16_proj #1 on Oct 24 at 1.5186x, together with 12-bit packing; the fence's own share was not isolated |
| SASS Lab `qmma_q5_k_32` (RTX 5090): ptxas sank prefetches | step waits on loads ~180 instructions old; distance-2 CUDA fix 3% slower (3 blocks/SM vs 4) |
| cuda-oxide port of `qfp4_64` (RTX 5090), counter-example | LLVM hoisted most activation loads ahead of the QMMAs where nvcc issued each LDG.64 right before its QMMA: 1.6x faster at 252 vs 168 registers |
| pocket-engine Hopper attention (from the SASS Lab brief) | ptxas hoisted a wgmma wait above the softmax, defeating the intended overlap; this was the motivation for SASS Lab |

The cuda-oxide case shows the same trade from the other side: a scheduler that keeps loads early buys memory
parallelism with registers, and at MT=64 that paid.

## Tradeoffs and pitfalls

- **Check the SASS, not the source.** The only way to know where ptxas put the loads is to read the disassembly
  (or ncu's source-level stall view).
- **A fence cannot conjure registers.** If keeping loads early needs more live registers than the occupancy target
  allows, the fence will just cause spills or force lower occupancy. Measure both.
- **Bound every wait that depends on a byte count.** An `expect_tx` mismatch otherwise hangs the GPU or reads
  stale shared memory; a 20 ms `%globaltimer` limit with `__trap()` makes it a visible fault.
- **Keep the trap out of line.** Both the fence target and the spin-failure path are `__noinline__` so they do not
  grow the hot loop.
- **Do not time every poll.** In the barrier code adopted from vjeux, a `%globaltimer` read per poll cost about 1%;
  NathenFernandes checks the barrier once before reading the timer (see [software-grid-barrier-parity-counters](<./software-grid-barrier-parity-counters.md>)).
- **Related compiler moves.** ptxas also sinks loop-invariant divisions below spin waits (vjeux's `OKC_PINDIV`
  pins them with an empty `asm volatile("" : "+r"(x))`) and rematerializes addresses under register caps (see
  [opaque-pins-and-warp-uniform-indices](<./opaque-pins-and-warp-uniform-indices.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)

## Related techniques

- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<./force-unroll-keep-arrays-in-registers.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<./software-grid-barrier-parity-counters.md>)

<!-- END GENERATED REFERENCES -->
