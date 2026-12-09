---
id: release-atomic-instead-of-threadfence
name: "Minimize fences: CTA barrier plus one release atomic instead of __threadfence"
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - moe
  - gemm-gemv
summary: Publish a CTA's cross-CTA result with __syncthreads followed by one thread's
  release-ordered atomic instead of a __threadfence in every warp, and count MEMBARs in the SASS,
  because source-level fence rewrites often leave the hardware fence in place.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PTX release/acquire memory model
  - MEMBAR.SC.GPU / MEMBAR.ALL.GPU
  - CCTL.IVALL
  - atom.add.release.gpu
  - ld.acquire.gpu
  - cluster barriers
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: latency/launch
related:
  - last-arriver-split-merge-ticket
  - cooperative-finalize-grid-barrier
  - software-grid-barrier-parity-counters
  - split-kv-flash-decoding
  - amd-xcd-l2-coherence-and-fence-cost
  - ncu-executed-instruction-census
  - cluster-dsmem-split-merge
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "attention decode batch 1 sliding: 'fenced' phase 0.7 -> 0.1 us (FA_TRACE stamps); MoE
      scope-only release/acq_rel rewrites flat (-0.049/-0.281/-0.009% at M1/M8/M16) because SASS
      still had MEMBAR.ALL.GPU"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: redundant fence removal MEMBAR 55 -> 37, M128/M256 1.0047/1.0039; WGS-only -88 instructions,
      sliding 1.0072
lineage:
  origin: Standard use of the PTX release/acquire memory model, the same pattern as CUTLASS's
    barrier.h (__syncthreads, then one thread's release reduction). The fence-count findings are our
    own measurements, plus alygg77's public per-fence cost on the same MoE board.
  credit:
    - Muse attention team Dev 3 (Claude)
    - Muse hj Codex hill-climb lanes
    - alygg77
    - NVIDIA CUTLASS
    - vjeux (Christopher Chedeau)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

When a CTA writes a partial result to global memory and another CTA must read it (a split-KV attention merge, a
last-arriver finalizer, a grid-wide "phase done" flag), the writer has to make those stores visible before it signals.
The lazy way is `__threadfence()` in every thread followed by a relaxed `atomicAdd` on a counter. On H200 that fence
compiles to `MEMBAR.SC.GPU` plus `CCTL.IVALL` in every warp, and it sits on the batch-1 critical path, where Dev 3 on the Muse
attention team measured the 'fenced' phase at 0.7 us.

The cheaper pattern does the same job with one fence's worth of work: a CTA barrier (`bar.sync` /
`__syncthreads()`) so that all of the CTA's stores happen-before thread 0, then a single release-ordered atomic from
thread 0 (`atom.add.release.gpu`, or `red.release.gpu`). Readers poll with `ld.acquire.gpu`. The second half of the
technique is a rule: the fence count you save is whatever the SASS says, not what the source says.

## How it works

Writer side, per CTA:

```cuda
// all threads have written their partials to global memory
__syncthreads();                       // CTA-scope ordering: everyone's stores before thread 0's release
if (threadIdx.x == 0) {
    asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(counter));
}
```

Reader side: `ld.acquire.gpu.u32` on the counter (spin until it reaches the expected count), then plain loads of the
partials. The CTA barrier plus release is a cumulative release in the PTX model, so the other threads' stores are
covered without each of them fencing.

In Dev 3's attention decode kernel the flag `FA_SC_FENCE` restores the old `__threadfence()` + relaxed atomic path
so the two can be A/B tested in one build. vjeux's public OKC kernels use the same shape for their cooperative-grid
barrier arrive: CTA barrier, then `fence.acq_rel.gpu` (which shows up as `MEMBAR.ALL.GPU`) and an acq_rel atomic.

What the SASS shows on H200, from the count-check and traps audits:

| Source construct | SASS |
|---|---|
| `__threadfence()` | `MEMBAR.SC.GPU` + `CCTL.IVALL`, executed by every warp that reaches it |
| `atom.add.release.gpu` / `red.release.gpu` | `MEMBAR.ALL.GPU` + the atomic: the release still costs a hardware fence |
| `fence.acq_rel.gpu` | `MEMBAR.ALL.GPU` |
| `cluster.sync()` | adds `MEMBAR.ALL.GPU`; use `barrier.cluster.arrive.relaxed` where you don't need memory ordering |

So the saving comes from two things: running the fence once per CTA in one thread instead of in every warp, and the
weaker `MEMBAR.ALL` replacing `MEMBAR.SC` plus the cache invalidate. It does not come from making the fence vanish.

## Why it fits the hardware and the model

The Muse boards are decode at batch 1 to 32 on an H200, where a layer's attention or MoE call lasts tens of
microseconds and the cross-CTA merge sits on the tail of every call. A fence there is pure latency: no other work in
the CTA can hide it, because the signal is the last thing the CTA does. At large batch or long prefill the same
fence would be noise next to the math.

## Results

| Where | Change | Measured |
|---|---|---|
| Attention decode, batch-1 sliding layer (Dev 3, 2026-10-23) | per-thread `__threadfence` + relaxed atomic -> `bar.sync` + thread 0 `atom.add.release.gpu` | 'fenced' phase 0.7 -> 0.1 us (FA_TRACE phase stamps, v1 sliding). Kept as default. |
| MoE W4A16 skinny path (hj Codex lanes, Oct 31 to Nov 3) | fold the grid publication into `atom.release` or `acq_rel` instead of a separate fence | release: -0.049/-0.281/-0.009% at M1/M8/M16; acq_rel: -0.302/-0.155/+0.067%. Flat, because SASS still emitted `MEMBAR.ALL.GPU`. Rejected. |
| MoE phase A, alygg77 (public) | one `fence.acq_rel.gpu` per issue in the x-producer warp | 6.8 to 19.5 us slower, about 0.13 us per fence; one fence per 4 issues cost 0.9 to 2.6 us; NOFENCE +0.234% (noise). Which warp runs the fence did not matter, only how many run. |
| Decode-layer hj lanes (per-job `red.release`, fence folds, removing `__syncwarp`) | source-level rewrites | SASS kept or raised fence counts (MEMBAR 7 -> 19) and WARPSYNC counts, so nothing could be saved. Dead end. |
| BF16 coded GEMV count-check (planned, never landed) | ranked suspects | heavy fences in every warp, a refill block whose lane 0 ran `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S` every chunk (18 to 27% of the loop); recommended `__syncthreads` + one release atomic and relaxed cluster arrives. The same audit ranked non-fence suspects too: chunk 1 issued only after x arrives (two serial DRAM round trips on 2-chunk shapes, about 0.45 us per shape, inferred), an exception fold with two runtime integer divisions and an `ATOMS.CAST.SPIN` CAS (sm_90 has no native shared float add), and a `CS2R` zero-fill of x (8 to 12% of the loop). |

alygg77's facts doc also reports that a last-arriver merge through global partials plus `__threadfence` was 2 to 4
us slower than a separate combine kernel in turn-1 attention, which is a reminder that a fence-heavy merge can lose to
a launch.

**Muse decode layer (Nov 1-4, 2026).** Removing GPU-wide fences from the d16 residual-norm cluster joins was part of a +0.55% keep. Removing a redundant GPU fence after the split-unit acquire plus warpgroup barrier cut MEMBAR 55 -> 37 and measured 1.0047/1.0039 at M128/M256. Removing a CTA fence before a named barrier was weak (1.0008/1.0015), and removing the CTA MEMBAR after immutable scalar-U1 register decoding was mixed (.981-1.019).

## Tradeoffs and pitfalls

- A release atomic is not free: on sm_90 it still lowers to `MEMBAR.ALL.GPU`. Count the fences per CTA, not the
  keywords.
- Check the SASS before you time a fence change. The hj traps file records "Do not claim a removed fence or repeat
  this scope-only replacement" after several lanes timed rewrites whose SASS was unchanged or worse.
- A GPU-scope fence costs time even when it runs in a producer warp that no consumer waits on (alygg77: ~0.13 us
  each). Moving it to another warp does not help; executing fewer of them does.
- The CTA barrier before the release is required. Without it only thread 0's own stores are released, and the
  reader can see the flag before other warps' partials land.
- `cluster.sync()` hides a GPU-scope fence. If the cluster barrier is only for execution sync, the relaxed arrive
  avoids it.
- The same ordering problem on AMD has a different cost profile (see [amd-xcd-l2-coherence-and-fence-cost](<./amd-xcd-l2-coherence-and-fence-cost.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<./software-grid-barrier-parity-counters.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<./amd-xcd-l2-coherence-and-fence-cost.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)

<!-- END GENERATED REFERENCES -->
