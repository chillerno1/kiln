---
id: unrolled-strided-vocab-loops-batched-loads
name: Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels
category: low-level-gpu
secondary_categories:
  - sampling
summary: LLVM does not unroll a block-strided loop whose loads are pure ptx_asm! (register_only)
  statements, so a vocabulary scan issues one load per round trip; a row_strided helper that issues
  four strided loads together and then runs the loop body on them in the original index order
  recovers nvcc's 4-way unroll while keeping shared-atomic order and argmax tie-breaking bit-exact.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - ptx_asm! inline-PTX loads
  - memory-level parallelism (independent loads in flight)
  - shared-memory atom.add.f32
model_features:
  - large vocabulary (248,320-entry LM head)
  - MTP / draft-model vocabulary
models:
  - Qwen3.5 / Qwen3.6 family (pocket-engine sample kernel)
bottleneck: latency/launch
related:
  - typed-rust-kernels-cuda-oxide
  - force-unroll-keep-arrays-in-registers
  - sort-free-small-k-topk-multiblock-softmax
  - vector-width-global-accesses
  - littles-law-bytes-in-flight-weight-streaming
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "Rust/CUDA time ratio vs the -rdc CUDA build: mixed 1.74x -> 1.00x (LM head), 1.52x -> 1.02x
      (draft vocab); greedy 0.97x -> 0.43x; bit-exact"
lineage:
  origin: Original to the SASS Lab cuda-oxide port; the 4-way unroll matches what nvcc already did for
    the CUDA sample kernel, and the LLVM behavior is cuda-oxide's (NVIDIA/cuda-rust)
  credit:
    - SASS Lab agent
    - the project team
    - NVIDIA cuda-rust / cuda-oxide (compiler under test)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
---

## What it does

pocket-engine's `sample` kernel scans a logits row of the full vocabulary (248,320 entries for the LM head, fewer
for the MTP draft vocabulary) with a block-strided loop: thread `tid` visits `tid, tid + S, tid + 2S, ...` where S is
the block size. Each visit does a little work (an argmax update, a histogram `atom.add.f32` into shared memory for
the radix select of top-k/top-p). The scan is latency-bound: it needs several independent loads in flight per thread
to hide global-memory latency.

nvcc unrolls such a loop by 4 and issues four loads before using any of them. In the cuda-oxide Rust port, the loads
were `ptx_asm!` statements with `options(register_only)`, and LLVM did not unroll the loop, so each iteration waited
for its one load. The fix is a helper that unrolls by hand: load four strided values, then run the original body on
each, in index order.

## How it works

```rust
pub unsafe fn row_strided<F: FnMut(i32, f32)>(row: *const f32, v: i32, tid: i32, mut f: F) {
    const S: i32 = SAMPLE_THREADS;
    let mut i = tid;
    while i + 3 * S < v {                       // four strided loads issued together
        let x0 = ldg_f32(row.add(i as usize));
        let x1 = ldg_f32(row.add((i + S) as usize));
        let x2 = ldg_f32(row.add((i + 2 * S) as usize));
        let x3 = ldg_f32(row.add((i + 3 * S) as usize));
        f(i, x0); f(i + S, x1); f(i + 2 * S, x2); f(i + 3 * S, x3);   // body in original order
        i += 4 * S;
    }
    while i < v { f(i, ldg_f32(row.add(i as usize))); i += S; }      // remainder
}
```

The key detail is that only the loads are reordered. The body runs on `i, i+S, i+2S, i+3S` in the same order the
rolled loop would have, so the sequence of shared-memory atomics from each thread and the order of argmax comparisons
are unchanged. That keeps tie-breaking (which of two equal logits wins) and floating-point atomic accumulation
identical to the CUDA build, which the parity harness checks bit for bit.

## Why it fits the hardware and the model

A 248,320-entry row at S threads per block gives each thread hundreds of loads; with one in flight the scan runs at
latency, not bandwidth. Four independent loads per thread quadruple memory-level parallelism. Large vocabularies
(Qwen's 248K) make this scan a visible part of every decode step when sampling is not greedy. The LLVM behavior was seen with inline-PTX loads: LLVM did not unroll the strided loops built from `ptx_asm!`
loads, while nvcc unrolled the CUDA original by 4. Counted loops with fixed trip counts can instead be forced with
the port's `ufor!` macro; a vocabulary loop's trip count is a runtime value, so it needed the hand-written helper.

## Results

RTX 5090, sample kernel in the cuda-oxide port, time ratio Rust / CUDA against the `-rdc` CUDA build (commit
[revision omitted]):

| Mode | Before | After |
|---|---|---|
| mixed (temperature/top-k/top-p/min-p), LM head vocabulary | 1.74x | 1.00x |
| mixed, draft vocabulary | 1.52x | 1.02x |
| greedy | 0.97x | 0.43x |

The final per-family status lists sample at greedy 0.43-0.50 and mixed 1.00 (LM head) / 1.02 (draft vocab). The
port's end-to-end ~+5% decode gain counts "sample's 4-wide loads" among its CUDA-level contributors.

## Tradeoffs and pitfalls

- **Reorder loads, never the body,** when the body has order-dependent effects (shared float atomics, argmax with
  first-index tie-breaking). Otherwise outputs stop being bit-exact.
- **Put the remainder loop after the unrolled part** only when the body order does not depend on it; here the
  remainder indices are all larger, so ordering is preserved.
- **Compare against the right baseline.** Ratios here are against an `-rdc` build of the CUDA kernels, because the
  merged hybrid image is built with `-rdc`, which by itself slows some CUDA kernels.
- **Inline asm hides loops from the optimizer.** Any loop made of `ptx_asm!` loads needs a manual check of the PTX
  for how many loads are in flight.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)

## Related techniques

- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<./force-unroll-keep-arrays-in-registers.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)

<!-- END GENERATED REFERENCES -->
