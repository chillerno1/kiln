---
id: elect-sync-single-thread-issue
name: elect.sync instead of lane-0 guards for TMA / bulk-copy issue
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: When a single-thread instruction such as UTMALDG or UBLKCP sits under `if (laneid == 0)`,
  ptxas cannot prove only one lane reaches it and wraps it in an ELECT / PLOP3 / BRA.U.ANY loop over
  the warp; guarding it with `elect.sync` gives a uniform single issue. Hazy Research measured up to
  10% on small GEMMs; the Muse kernel team found it absent from its code and priced it at under
  +0.05%, so it stayed an unbuilt idea with a SASS grep as the first step.
hardware:
  - H200 (sm_90a)
  - any sm_90+ GPU with TMA
hardware_features:
  - elect.sync (sm_90+)
  - TMA (UTMALDG)
  - cp.async.bulk (UBLKCP)
  - uniform datapath branches (BRA.U.ANY)
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer)
bottleneck: latency/launch
related:
  - tma-copy-granularity-cost
  - persistent-tma-mbarrier-ring-gemm-sm120
  - warp-specialized-attention-producer
  - sass-listing-and-cubin-patching
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: "not built: 0 uses of elect in our decode layer; expected value <= +0.05% because WGS issues
      one 36 KB copy per stage, and consolidating the FP32 router's 2 KB copies into tensor-TMA had
      already measured +0.070% / -0.256% (no gain)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: BRA.U.ANY 174 -> 88 but Screen .9933
lineage:
  origin: Hazy Research, ThunderKittens 2.0 blog post (Stuart Sul and Chris Ré, 2026-02-19), section
    on PTX assembler behavior for SM90+ single-threaded instructions. Copy-count numbers from
    QuantIntellect (OKC team, Guild forum thread t/18) and infraax (OKC team).
  credit:
    - Stuart Sul and Chris Ré (Hazy Research, ThunderKittens)
    - QuantIntellect (OKC team)
    - infraax (OKC team)
  confidence: high
  source_urls:
    - https://github.com/HazyResearch/ThunderKittens
    - https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d
    - https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2
    - https://zhuanlan.zhihu.com/p/2082206899139825722
---

## What it does

TMA loads (`cp.async.bulk.tensor`, SASS `UTMALDG`) and 1-D bulk copies (`cp.async.bulk`, SASS `UBLKCP`) are issued by
one thread. The usual way to write that is `if (lane == 0) issue_copy(...)` or `if (threadIdx.x == 0)`. On SM90 and
later, these instructions run on the uniform datapath and ptxas needs to know that exactly one lane is active. A
`laneid == 0` test does not prove that to it, so it emits a loop: an `ELECT` picks one active lane, the copy is issued,
that lane is removed from the mask and `BRA.U.ANY` branches back while any lane remains. With one lane active the loop
body runs once, but the loop's setup and branch still sit in front of every copy.

`elect.sync` (PTX, sm_90+) returns true in exactly one lane of the member mask and tells the compiler so. Writing
`if (elect_one_sync()) issue_copy(...)` lets ptxas emit a single uniform issue without the loop.

## How it works

1. Find the issue sites: every `cp.async.bulk*`, `cp.async.bulk.tensor*`, `cp.reduce.async.bulk*` and similar
   single-thread instruction under a lane or thread-index guard.
2. Check the SASS first. Grep `cuobjdump -sass` output for `BRA.U.ANY` within a few instructions of `UBLKCP` or
   `UTMALDG`. If the loop is not there, the change can't help.
3. Replace the guard. The usual helper is a few lines of inline PTX, in the shape CUTLASS's `elect_one_sync()` uses
   (sketch, not code from our repos):

A device-side helper invokes PTX `elect.sync` with the participating warp mask (all 32 lanes for a full warp). The instruction provides a predicate indicating the elected lane; return that predicate as a boolean and guard the single-thread issue operation with it. This is the programming pattern used by CUTLASS's election helper.


   The full warp must be converged at the call (the mask is all 32 lanes). Code that returns every lane except lane 0
   before the issue, as the Muse WGS producers do, has to keep the warp alive up to the `elect.sync`.
4. Re-check the SASS: the loop should be gone and the copy issued once.

A related rule from the same sources: the per-copy issue cost is real even without the loop, so a stage should be
loaded with a few large copies, not many small ones. QuantIntellect measured about 44 cycles per copy when one thread
loops over copies.

## Why it fits the hardware and the model

The cost is a fixed number of instructions per issue, so it matters in proportion to how many copies a kernel issues
per byte. GEMMs with small tiles, attention kernels with many small K/V copies, and producers that slice activations
into many pieces pay it most. A producer that issues one 36 KB copy per stage pays it once per 36 KB and will not
notice.

## Results

| Source | Conditions | Measured |
|---|---|---|
| ThunderKittens 2.0 (Hazy Research) | small GEMMs, SM90+ | up to 10% faster with `elect.sync` |
| QuantIntellect (Guild t/18) | one thread issuing `cp.async.bulk`, H200, same bytes in flight | ~44 cycles per copy; 18 KB stages of 4 copies 4.42 TB/s vs 9 KB stages of 16 copies 1.64 TB/s |
| infraax | ~80 lane-varying 1-D bulk copies per stage | 1.7-3x slower than fewer, larger copies |
| Muse decode layer (ours) | H200, OKC decode_layer, Nov 1 code base | not built; estimated <= +0.05% |

The Muse team's code had zero uses of `elect`. Its `bulk_g2s` and `tma_load_*` calls were issued under `lane == 0` or
`threadIdx.x == 0` (sk2 L6852-6880, gemm90 producer L7318-7336). The WGS producer issued one 36 KB copy per stage, so
the loop overhead was amortized. The FP32 router stage issued 8 + M copies of 2 KB each per stage (L13013-13021), the
only place where many small copies occurred, and an earlier lane had already consolidated those into tensor-TMA
requests for +0.070% / -0.256% (no gain). That bounded the item to removing the loop itself, so the team ranked it
8th and left it unbuilt pending the SASS grep.

**Muse decode layer (Nov 1, 2026).** elect.sync halved BRA.U.ANY (174 -> 88) and lost Screen .9933, so it was reverted.

## Tradeoffs and pitfalls

- `elect.sync` needs a converged warp. Early-return patterns (all lanes but lane 0 exit) must be restructured.
- The benefit exists only when the loop is present in SASS. ptxas versions differ, so check the SASS from the same
  nvcc the benchmark box uses.
- If the kernel issues few, large copies, the gain is negligible. Fix copy granularity first.
- The same Nov 1 sweep found a related small-kernel ordering list (fffrida's Zhihu summary of a Blackwell low-latency
  MoE talk, Sep 16, 2026, https://zhuanlan.zhihu.com/p/2082206899139825722): issue the first TMA before anything it doesn't depend on, and initialize mbarriers in parallel (thread i
  initializes barrier i) rather than in a thread-0 loop.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HazyResearch/ThunderKittens](<https://github.com/hazyresearch/thunderkittens>) — [Citation 1](<https://github.com/HazyResearch/ThunderKittens>), [Citation 2](<https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d>)
- [ThunderKittens 2.0: Even Faster Kernels for Your GPUs](<https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2>)
- [zhuanlan.zhihu.com/p/2082206899139825722](<https://zhuanlan.zhihu.com/p/2082206899139825722>)

## Related techniques

- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<./tma-copy-granularity-cost.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<../gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)

<!-- END GENERATED REFERENCES -->
