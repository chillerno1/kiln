---
id: in-gemm-last-cta-split-k-reduce
name: In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter
category: gemm-gemv
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Split-K CTAs write FP32 partials to a workspace and bump a per-tile counter; the CTA that
  arrives last sums the partials in fixed order, applies the epilogue and resets the counter itself,
  so the separate splitKreduce launches and memset nodes disappear and the kernel stays CUDA-graph
  replayable; measured costs show the combine is only cheap when its loads are issued in parallel
  and its ordering uses release/acquire, not __threadfence and serial chains.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
hardware_features:
  - global atomics
  - fence.acq_rel.gpu + red.relaxed.gpu.add
  - ld.acquire.gpu polling
  - red.global.add.noftz.bf16x2
  - CUDA graphs
  - PDL
model_features:
  - FP32 router 8192 x 256 at T = 1-8
  - pooler / unpooler BF16 projections at m128
  - 12-bit coded BF16 weights
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - last-arriver-split-merge-ticket
  - bulk-async-reduce-split-k
  - cluster-dsmem-split-k-combine
  - split-k-cost-model-large-m
  - coded-weight-exception-correction
  - deterministic-fixed-order-reductions
  - pdl-weight-preload-before-wait
  - gemm-library-silent-algorithm-traps
  - lossless-12bit-coded-bf16-gemv
  - decode-gemv-split-k-sizing
  - amd-xcd-l2-coherence-and-fence-cost
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-23
    result: "Router in-GEMM reduce planned (decode-layer-fusion.md finding 2, high confidence in the
      mechanism), unmeasured in Muse files at report time; predicted at T=1: -5.1 us of splitKreduce
      launches (judge profile submission.5cc9d769e66f4a4d) plus 2-3 kernel boundaries. rs12 pooler
      m128 with the redesigned combine predicted ~19.6 us vs cuBLASLt 23.46; the measured 12-bit RS
      split-K kernel later lost, 27.0 vs cuBLASLt 19.7 us (11 us of atomics)"
  - project: other:sglang (studied by muse-kernel)
    status: default
    date: unknown
    result: "Router GEMM in one launch: MAX_TOKENS=8, split-K 32, N_TILE 64, 256 threads = 128 CTAs; no
      published timing for this kernel"
  - project: other:chenwainuo-okc (studied by muse-kernel)
    status: default
    date: 2026-10-26
    result: "H100, 8 MB read + S-way reduce: last-arriver / self-cleaning +1.8 us over the floor,
      in-kernel zero by split-0 warp + ld.acquire poll +0.8 us (picked); H200 s8z vs s8 -1.0 us"
lineage:
  origin: The last-CTA ticket reduce with a self-resetting counter is in SGLang's Muse Spark router
    GEMM (sgl-project); the release pattern and striped workspace layout come from CUTLASS 3.x
    stream-K fixup; the cost table for zeroing and ordering options is chenwainuo's OKC work. The
    rs12 epilogue analysis and redesign are the project's Muse team's.
  credit:
    - SGLang (sgl-project)
    - NVIDIA CUTLASS
    - chenwainuo (OKC)
    - alygg77 (OKC)
    - the project's Muse team (Dev 2, Dev 5, research agents)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
    - https://github.com/chenwainuo/okc
    - https://github.com/sgl-project/sglang
    - https://github.com/sgl-project/sglang/pull/45508
---

## What it does

Small-M GEMMs (decode at T = 1-8, or m128 prefill projections with few output tiles) do not have enough output
tiles to fill the GPU, so they split K across CTAs and add the partial sums afterwards. Libraries do the add in a
separate kernel: in Muse's decode layer at T = 1, cuBLAS split-K issued three `splitKreduce` launches costing
5.1 us, plus extra CUDA-graph nodes. cuBLAS also cannot start loading its weights before the previous kernel
finishes under PDL.

The in-GEMM reduce removes the second kernel. Each split CTA writes its FP32 partial to a workspace, then increments
a per-tile counter. The CTA that sees `count == splits - 1` is the last one for that tile: it reads all partials,
sums them in a fixed order (deterministic), applies the epilogue, writes the output and resets the counter to 0.
Because the counter is left at 0, the next CUDA-graph replay needs no memset node.

## How it works

**SGLang's router GEMM (the reference design).** `muse_spark_router_gemm_kernel` handles up to 8 tokens with
split-K 32 and 64-column tiles, 256 threads, 128 CTAs. Each thread issues 16 `__ldg` float4 loads of the FP32 weight
before `PDLWaitPrimary`, so the 128 CTAs hold all 8.4 MB of router weights in registers by the time the input is
ready (the source comment says one load per iteration was 2x slower). After the dot products, partials go to the
workspace, the last CTA is elected with `atomicAdd` and resets the counter (lines 141-147), sums in fixed order and
triggers the dependent launch (line 162).

**Making the combine cheap (Muse rs12 analysis).** Dev 5's 12-bit wgmma RS split-K pooler kernel (m128, split 4,
tile 128 weight rows x 128 tokens x K/4, 128 CTAs) had a 17.4 us mainloop but took 35.8 us in total. Compiling its
epilogue to SASS showed serial dependent-load chains, not atomics, as the cost:

- The slice reduce ran 4 serial rounds of 4 `LDG.128` because the loop's trip count depended on `threadIdx`, so it
  was not unrolled (1.4-1.8 us of far-L2 latency).
- The exception loop (12-bit code escapes) did `LDG.128` record -> dependent `LDG.U16` -> `LDS` +
  `ATOMS.CAST.SPIN` (a shared-memory float atomicAdd is a CAS loop on sm_90), about 26 serial iterations, 8-14 us.

The redesign, priced at about 2-2.5 us for the combine:

1. Distribute the reduce: each of the 4 splits finishes a 32-row slice of the 128-row tile instead of one CTA
   finishing all of it.
2. Warps holding the CTA's own 32-row slice write it to shared memory; it never goes through L2. The other 96 rows go
   to the workspace with 128-bit stores in CUTLASS's striped register-order layout (`BlockStripedReduce`), so the
   finisher's registers line up with the workspace.
3. `bar.sync`, then thread 0 releases with `fence.acq_rel.gpu` + `red.relaxed.gpu.add` (CUTLASS `barrier.h` arrive)
   instead of `__threadfence()` + a returning `atomicAdd`, and polls peers with `ld.acquire.gpu`.
4. Read the 3 peer slices with all 12 float4 loads per thread in flight (fully unrolled, compile-time trip count),
   add the own slice from shared memory, convert, write BF16.
5. The counter is reset by the last of 2S arrivals, off the critical path.
6. Code exceptions are patched into the A registers during the mainloop (precomputed per-(w_block, split, warp)
   lists, about 48 instructions per exception), removing the epilogue exception loop entirely (see
   [coded-weight-exception-correction](<./coded-weight-exception-correction.md>)).

**Measured cost of each ordering scheme (chenwainuo, H100).** The same 8 MB read plus an S-way reduce of 2-8 K FP32
values, timed inside a graph:

| Mode | Time | Added |
|---|---:|---:|
| no reduction (own slot) | 6.66 us | floor |
| `red.add`, no zeroing (timing only) | 6.66-6.85 us | the reds themselves are free, even 8- or 16-way contended |
| torch `zero_` or `cudaMemsetAsync` node + red | 8.19-8.38 us | +1.5 |
| PDL zero kernel + `griddepcontrol.wait` | 7.90 us | +1.2 |
| cluster DSMEM reduce | 8.45 us | +1.8 |
| last-arriver workspace / self-cleaning accumulator | 8.42-8.48 us | +1.8 |
| in-kernel zero by split-0 warp 0 + volatile flag + fence | 7.8-7.9 us | +1.2 |
| same with `ld.acquire.gpu` poll, no fence | 7.42-7.52 us | +0.8 (picked) |

The conclusion: the whole cost is ordering "zero before red", and about 0.8 us is the floor of any split-K on that
box. chenwainuo's picked scheme takes a per-tile ticket with `atomicAdd` (result used only at the end); warp 0 of
the tile's split-0 CTA zeroes the tile, fences and bumps a flag, then issues its loads; before reducing, thread 0
spins on `ld.acquire.gpu` until the flag reaches `ticket / S + 1`, then `bar.sync` and `red.add` (FP32 for the
router, packed `red.global.add.noftz.bf16x2` with lane pairs via `shfl_xor 4` for the unpooler). The counters are
monotone (epoch = ticket / S), so nothing has to be reset. Split-0 CTAs are dispatched first (z = 0), so the scheme
needs no co-residency. Further steps: signal with `atom.add.release` (-0.65 us), move the poll before the last
`wgmma.wait_group` (-0.4 us).

## Why it fits the hardware and the model

At decode sizes the reduction itself is tiny; what costs is each extra launch or graph node (about 1-1.5 us on
Hopper) and each dependent round trip to L2 (about 0.35-0.45 us). Doing the reduce in the GEMM removes the launch,
and the release/acquire pattern keeps it to one round of parallel loads. The FP32 router at T = 1 (8192 x 256,
8.4 MB) and m128 projections with fewer than one wave of output tiles are the cases where split-K is needed at all.

When the split-K is already overlapped with other work, there may be nothing left to remove: alygg77 measured
split-K removal in their file and found 0.00 us of exposed combine on 6 of 6 rows.

## Results

| Who | Kernel | Measured / predicted |
|---|---|---|
| Muse research (prediction) | router + coded split-K GEMMs at T = 1 | -5.1 us of splitKreduce launches plus 2-3 boundaries |
| Muse Dev 5 rs12 (before) | 12-bit RS split-K pooler m128 | mainloop 17.4 us, full kernel 35.8 us |
| Muse research (prediction) | rs12 with the redesigned combine | ~19.6 us vs cuBLASLt 23.46 us |
| Muse knowledge brief (measured later) | 12-bit RS split-K at m128 | 27.0 us vs cuBLASLt 19.7 us, 11 us of atomics: lost |
| chenwainuo (H200) | self-zeroing s8z vs s8 | -1.0 us; their board run pw31 3337.1 |
| alygg77 | split-K removal in their decode file | exposed combine 0.00 us on 6 of 6 rows |

## Tradeoffs and pitfalls

- Every split-K pays for FP32 partial writes. Per-SM write bandwidth to L2 is 40-50 GB/s on H200, so a 128 KB FP32
  partial costs 2.6-4.1 us (see [split-k-cost-model-large-m](<./split-k-cost-model-large-m.md>)). At m128 that is often more than the reduce launch it
  replaces.
- Muse Dev 2's split-K last-arriver loop compiled to 16 serial L2 round trips (no unroll) plus a 64 KB TMA
  reduce-add with 4 CTAs reducing the same tile; run-to-run time ranged 1.4 to 11 us.
- The classic last-arriver chain `STG.STRONG -> MEMBAR -> BAR -> ATOMG -> BAR -> MEMBAR -> LDG.STRONG` is three
  dependent L2 round trips, about +2 us.
- A release atomic issued by a consumer thread waits behind in-flight TMA traffic (first wgmma went from 2.2 to
  5 us); use a separate zeroing warp.
- Spin-wait schemes that need all splits resident require a co-resident one-wave grid: a cluster-4 variant had two
  waves and deadlocked. Dispatching the zeroing split first, as chenwainuo does, avoids the requirement.
- Self-zeroing workspaces must survive back-to-back graph replays; test two replays in a row, not one.
- A loop whose trip count depends on `threadIdx` is not unrolled, which serializes its loads. Give the slice loop a
  compile-time trip count.
- Do not use a shared-memory float atomicAdd in the combine on sm_90; it is a CAS spin loop.
- On MI300-class AMD GPUs the same handoff crosses separate XCD L2s and an agent-scope fence flushes L2; see
  [amd-xcd-l2-coherence-and-fence-cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [\[Perf\] \[KDA\] muse_spark: Run the one-token router GEMV on CuTe DSL](<https://github.com/sgl-project/sglang/pull/45508>)

## Related techniques

- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [GEMM library traps that silently change algorithm or precision](<./gemm-library-silent-algorithm-traps.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)

<!-- END GENERATED REFERENCES -->
