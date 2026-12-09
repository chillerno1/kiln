---
id: amd-xcd-l2-coherence-and-fence-cost
name: MI300-class XCD L2 non-coherence and agent-scope fence cost
category: low-level-gpu
secondary_categories:
  - hardware-os
  - methodology
summary: "On MI325X (SPX mode) the 8 XCDs have separate, non-coherent L2s and __threadfence()
  compiles to buffer_wbl2 sc1 + buffer_inv sc1, which writes back and invalidates whole L2s: a fence
  plus an atomic per block costs 80-84 us per 1,216-block launch against 2.2 us without, so
  cross-block handoffs use relaxed device-scope (sc1) loads and stores that bypass L2, an s_waitcnt,
  and a relaxed counter, or avoid cross-block handoff entirely."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs in 8 XCDs, 256 GiB HBM3E, 6.0 TB/s)
hardware_features:
  - 8 XCDs with non-coherent L2s
  - buffer_wbl2 sc1 / buffer_inv sc1 cache maintenance
  - sc1 (device-scope) loads and stores with L2 bypass
  - relaxed __hip_atomic_load/store
  - s_waitcnt vmcnt(0)
  - HIP graphs
model_features:
  - split-K and last-block epilogues in decode GEMVs
  - cross-kernel decode state (position, token)
  - MoE routing and top-k
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - release-atomic-instead-of-threadfence
  - per-block-partials-instead-of-contended-atomics
  - amd-wvsplitk-gemv-decode-lessons
  - in-gemm-last-cta-split-k-reduce
  - sync-primitive-edge-cost-microbenchmarks
  - hardware-fixed-cost-constant-tables
  - amd-dpp-wave-reductions
  - branch-free-loads-before-branches
  - in-house-persistent-megakernel-attempts
  - rocm-side-stream-overlap-correctness
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "mbench: fence + atomic per block 80 us vs 2.2 us per 1,216-block launch; gemv2 last-block
      epilogues read stale cross-XCD data (wrong positions) until every handoff went through sc1
      loads/stores"
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "mbench: nothing 2.24 us, fence then atomic 83.56 us, atomic then fence 80.56 us per launch
      (1,216 x 256); explained a split-kernel attempt that ran 2-40x slower; research + measurement
      round then shipped 1.5-1.7x kernel wins"
lineage:
  origin: Fence semantics are AMD's (LLVM AMDGPUUsage gfx942 memory model, CDNA3 ISA table 48/49). The
    fence-free handoff pattern comes from AMD's and vLLM's own kernels (vLLM wvSplitKrc, AITER
    top-k, hipBLASLt GlobalSplitU, CK-tile Stream-K) and from AMD Research's Fleet paper. The
    measurements are the project's projects' own (pocket-engine mbench 2026-10-14, then dsx-amd
    2026-10-18).
  credit:
    - LLVM AMDGPU backend docs
    - AMD ROCm (AITER, hipBLASLt, CK-tile)
    - vLLM ROCm authors (wvSplitKrc)
    - AMD Research (Fleet)
    - Kog (MI300X single-kernel engine blog)
    - project contributors (pocket-engine and DSX AMD sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/pdf/2604.15379
    - https://blog.kog.ai/building-a-single-kernel-latency-optimized-llm-inference-engine-on-amd-mi300x-gpus/
    - https://github.com/ROCm/aiter/blob/3b82abe81ae36b2cfefcf5a8280e2edc15bbf047/csrc/kernels/topk_per_row_kernels.cu#L490-L536
    - https://github.com/llvm/llvm-project/blob/71c7667f53a218d1bec7e88fd499914eb5473fb1/llvm/docs/AMDGPUUsage.rst#L11246
    - https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L1655-L1695
    - https://llvm.org/docs/AMDGPUUsage.html
    - https://rocm.docs.amd.com/en/docs-7.0.0/conceptual/gpu-arch/mi300.html
---

## What it does

MI300-class GPUs are built from 8 compute dies (XCDs), each with its own L2. In the default SPX mode the whole GPU is
one HIP agent, so "device scope" spans 8 L2s that do not snoop each other. Two consequences follow:

1. **Stale data.** A block on XCD 3 writes a partial sum; the L2 of XCD 3 holds it. A block (or the next kernel in the
   graph) running on XCD 5 can read the old value from its own L2 or from memory.
2. **Expensive fences.** To make an agent-scope release/acquire correct, the compiler has to write back and
   invalidate L2. `__threadfence()` on gfx942 compiles to `buffer_wbl2 sc1; s_waitcnt vmcnt(0) lgkmcnt(0);
   buffer_inv sc1`. Those are whole-L2 operations.

A CUDA-style "last block done" pattern, where every block stores partials, fences, and bumps a counter, therefore pays
a full L2 writeback and invalidate per block. The technique is to never fence per block on gfx942: pass cross-block
data with device-scope (sc1) accesses that bypass L2, order them with `s_waitcnt`, and use a relaxed atomic counter, or
restructure so no cross-block handoff exists.

## How it works

**What the constructs compile to** (LLVM AMDGPUUsage, gfx942 memory model):

| source | gfx942 code |
|---|---|
| `__threadfence()` (seq_cst fence, agent) | `buffer_wbl2 sc1` ; `s_waitcnt vmcnt(0) lgkmcnt(0)` ; `buffer_inv sc1` |
| release fence, agent | `buffer_wbl2 sc1` + `s_waitcnt` |
| acquire fence, agent | `s_waitcnt` + `buffer_inv sc1` |
| atomic load acquire, agent | `global_load sc1` ; `s_waitcnt vmcnt(0)` ; `buffer_inv sc1` |
| atomic store release, agent | `buffer_wbl2 sc1` ; `s_waitcnt vmcnt(0)` ; `global_store sc1` |
| relaxed (monotonic) agent load/store | the access with `sc1=1`, no cache maintenance |

The CDNA3 ISA (table 48/49) says a load or store with device scope (SC1=1, SC0=0) gets "coherent cache bypass" at L2
when there is more than one L2. The single access goes past L2 to the Infinity Cache (MALL) or memory, and nothing
else is flushed. In CPX mode (one XCD per agent) the agent-scope fences do nothing, so the cost is specific to SPX.

**Fence-free last-block reduction** (the pattern the brief recommends, from vLLM `wvSplitKrc` and AITER top-k):

1. each block writes its partials with relaxed device-scope stores
   (`__hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)`, which emits an sc1 store) or with
   `atomicAdd`;
2. `s_waitcnt vmcnt(0)` so the stores have completed;
3. a relaxed `atomicAdd` on an arrival counter;
4. the block that sees the last count reads the partials with relaxed device-scope loads.

AITER adds one acquire fence in each waiting block; the brief marks as unconfirmed whether a relaxed sc1 load is
ordered after the counter atomic without any acquire, and advises keeping one fence in the single last block if tests
show stale reads.

**dsx-amd helpers** (`amd/kernels/common.h`), used for every value that crosses blocks or kernels inside one graph:

```cpp
// relaxed device-scope (L2-bypassing) accesses for cross-block handoff without fences
DEV void  st_dev(float* p, float v)  { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
DEV float ld_dev(const float* p)     { return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
DEV uint64_t ld_dev64(const void* p) { return __hip_atomic_load((uint64_t*)const_cast<void*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
// ... st_dev_u, ld_dev_u, ld_dev_i, ld_dev_ll, st_dev_i
```

They carry the decode `State{pos, token}`, the producer-written activations (`XOut`: FP8/bf16 activation, scales,
counters) and split-K partials. Producers in gemv.h write quantized activations with `st_dev_u` / `st_dev`; consumers
read them with `ld_dev64` / `ld_dev`.

**Other ways out, used by AMD's libraries:** a separate reduce kernel (vLLM ROCm paged attention ll4mi); no
cross-block reduction at all, with each wave owning whole rows over K (vLLM `wvSplitK`); hipBLASLt's last-workgroup
reduce with `sc0 nt` stores, `s_waitcnt` and a scalar atomic, no `buffer_wbl2`; CK-tile Stream-K with system-scope
non-temporal buffer accesses; AMD's Fleet persistent kernel keeps counters within one XCD and fences only once per
XCD.

## Why it fits the hardware and the model

Workgroups are dispatched round-robin across XCDs in SPX mode (in practice XCD = workgroup id mod 8), so consecutive
blocks of a split-K reduction always land on different L2s. Decode at batch 1 is a chain of small kernels and
epilogues: per-layer split-K GEMVs, router top-k, the next layer's activation quantization. Each of these has a
cross-block step, so a per-block fence cost is paid dozens of times per token.

## Results

| measurement | conditions | result |
|---|---|---|
| empty kernel in a HIP graph | MI325X, ROCm 7.14, grid up to 1,216 blocks | 1.54-1.58 us per kernel |
| agent fence + atomic per block (pocket-engine mbench) | grid 1,216 x 256 | nothing 2.24 us; fence then atomic 83.56 us; atomic then fence 80.56 us |
| same test (dsx-amd FINDINGS-AMD) | grid 1,216 | 80 us vs 2.2 us |
| pocket-engine split kernel with fences | Qwen3.5 decode kernels | 2-40x slower than one kernel; dropped |
| persistent per-layer kernel with a grid barrier (pocket-engine) | per layer | 189 us without fences and 246.5 us with fences vs 174.7 us for one kernel per product; dropped |
| Kog (external) | MI300X | naive grid barrier 7.59-7.88 us; data-dependency handoff 0.80-0.93 us |

## Tradeoffs and pitfalls

- **Triton trap:** `tl.atomic_*` defaults to `sem="acq_rel", scope="gpu"`, so every Triton atomic emits
  `buffer_wbl2 sc1` + `buffer_inv sc1`. Pass `sem="relaxed"` when ordering is handled otherwise.
- **Acquire/release atomics are fences too.** An acquire load or release store at agent scope carries the same L2
  maintenance; only relaxed device-scope accesses avoid it.
- **Stale reads look like logic bugs.** dsx-amd's gemv2 last-block epilogues produced position bugs from stale
  cross-XCD data before the handoffs moved to `ld_dev` / `st_dev`. When a multi-block result is wrong only sometimes,
  suspect L2 non-coherence first.
- **sc1 accesses bypass L2 for good.** Data that will be re-read many times by the same XCD is better left cached;
  use sc1 only for the handoff values.
- **Same-address atomics serialize.** Separately from fences, 8,000 device-scope float atomics per launch on 25
  addresses held dsx-amd's hc_step at 99 us; per-block partials fixed that (see
  [per-block-partials-instead-of-contended-atomics](<./per-block-partials-instead-of-contended-atomics.md>)).
- **Time tiny kernels inside graphs.** The pocket-engine ROCm memory note records that rocprofv3 inflates tiny
  kernels, so the fixed costs above were taken in HIP graphs (mbench). The same note lists other MI325X attempts that
  were measured and dropped: conv + recurrence fusion per key head (exact but 2-3% slower), a persistent
  shared-memory GEMV for norm/SiLU folds (5-27% slower), the persistent per-layer kernel, and `dot2` (no such gfx942
  instruction); LoRA side-stream overlap corrupted outputs on HIP and stays disabled.
- **Unconfirmed:** a standalone latency for `buffer_wbl2` / `buffer_inv`, and whether relaxed sc1 loads after a
  relaxed counter atomic are ordered without an acquire. Fleet reports that the flush cost scales with the number of
  dirty lines and slows all later memory accesses until it completes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fleet: Hierarchical Task-based Abstraction for Megakernels on Multi-Die GPUs](<https://arxiv.org/pdf/2604.15379>)
- [Building a single-kernel, latency-optimized LLM inference engine on AMD MI300X GPUs](<https://blog.kog.ai/building-a-single-kernel-latency-optimized-llm-inference-engine-on-amd-mi300x-gpus/>)
- [ROCm/aiter](<https://github.com/ROCm/aiter/blob/3b82abe81ae36b2cfefcf5a8280e2edc15bbf047/csrc/kernels/topk_per_row_kernels.cu#L490-L536>)
- [llvm/llvm-project](<https://github.com/llvm/llvm-project/blob/71c7667f53a218d1bec7e88fd499914eb5473fb1/llvm/docs/AMDGPUUsage.rst#L11246>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/e73fa00981f0e30fc2cc0d77013160b705077106/csrc/rocm/skinny_gemms.cu#L1655-L1695>)
- [User Guide for AMDGPU Backend - LLVM](<https://llvm.org/docs/AMDGPUUsage.html>)
- [AMD Instinct™ MI300 series microarchitecture — ROCm Documentation](<https://rocm.docs.amd.com/en/docs-7.0.0/conceptual/gpu-arch/mi300.html>)

## Related techniques

- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<./release-atomic-instead-of-threadfence.md>)
- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<./per-block-partials-instead-of-contended-atomics.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<../gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [DPP lane permutes for wave reductions on CDNA](<./amd-dpp-wave-reductions.md>)
- [Issue loads before any branch; branch-free selects](<./branch-free-loads-before-branches.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs](<../hardware-os/rocm-side-stream-overlap-correctness.md>)

<!-- END GENERATED REFERENCES -->
