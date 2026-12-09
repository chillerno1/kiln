---
id: stream-k-and-tile-stealing
name: Stream-K and tile-stealing load balancing for GEMM/GEMV tails
category: gemm-gemv
secondary_categories:
  - launch-fusion
  - low-level-gpu
  - moe
summary: Give each persistent CTA an equal contiguous range of (output tile, k-stage) iterations and
  finish split tiles through release/acquire flags (stream-K), or give each CTA a static first
  assignment and let finished CTAs steal the tail; it wins when the fix-up costs less than the
  wave-quantization or slow-SM tail it removes.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
hardware_features:
  - persistent CTAs
  - st.release.gpu / ld.acquire.gpu flags
  - __nanosleep spin
  - fp32 red.global.add
  - global atomics for work counters
  - mma.sync m16n8k16
  - LDSM.x4
model_features:
  - dense projections whose tile count does not divide the SM count
  - MoE expert kernels with uneven per-CTA finish times
models:
  - Qwen3.5-9B
  - Qwen3.6-27B
  - Muse Spark challenge model
bottleneck: other
related:
  - in-gemm-last-cta-split-k-reduce
  - cluster-dsmem-split-k-combine
  - bulk-async-reduce-split-k
  - split-k-cost-model-large-m
  - decode-gemv-split-k-sizing
  - cublaslt-hard-to-beat-dense-bf16-m128
  - cublaslt-offline-algorithm-search
  - moe-last-wave-tail-splitting
  - heaviest-first-atomic-moe-work-queue
  - hot-expert-grid-split
  - locality-aware-moe-split-k
  - in-kernel-globaltimer-phase-stamps
  - fixed-cost-decomposition-streaming-kernel
  - stream-k-flat-key-partition
  - deterministic-fixed-order-reductions
  - persistent-tma-mbarrier-ring-gemm-sm120
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "RTX 5090, vs cuBLASLt exhaustive best: bf16 9b.down M=512 252.4 -> 235.5 us (1.072x), MXFP8
      9b.o M=2048 126.1 -> 107.5 us (1.173x); stream-K configs win most M=512-8192 shapes"
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "H200: own dense stream-K BF16 GEMM 0.60-0.86x cuBLAS at 128 tokens (rejected); persistent
      stream-K m16 pooler 24.37 us vs cuBLASLt 20.48 us (rejected); MoE work stealing +7..+17 us
      (lost); WGS split-unit fix-ups ~2-3 us per partial end"
lineage:
  origin: "Stream-K is Osama, Merrill, Cecka, Garland and Owens (NVIDIA and UC Davis), 'Stream-K:
    Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU' (arXiv
    2301.03598), shipped as CUTLASS's stream-K tile scheduler. The dynamic-tail / steal-on-drain
    variant follows DeepGEMM mega_moe's per-locality-domain queues and FlashInfer's generated MoE
    decode kernels (static first tile, then an atomic counter). The sass-gemm implementation and the
    Muse measurements are the project's projects; the warp-parallel stream-K prologue is
    keell0renz's."
  credit:
    - Muhammad Osama
    - Duane Merrill
    - Cris Cecka
    - Michael Garland
    - John D. Owens (NVIDIA, Stream-K)
    - NVIDIA CUTLASS
    - DeepSeek (DeepGEMM mega_moe)
    - keell0renz
    - Colfax Research (CUTLASS stream-K tutorial)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2301.03598
    - https://arxiv.org/abs/2607.19922
    - https://arxiv.org/abs/2609.24270
    - https://github.com/NVIDIA/cutlass
    - https://github.com/deepseek-ai/DeepGEMM.git
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf
    - https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/
---

## What it does

A tiled GEMM with a fixed tile size launches one CTA per output tile. When the number of tiles is not a multiple of
the SM count, the last wave runs partly empty (wave quantization), and the kernel's end time is the slowest SM's end
time. On H200, the Muse kernel team measured a second source of tail: even with exactly one equal-sized item per SM,
per-SM HBM bandwidth is not fair under full load. A Dev 1 probe with one 442 KB weight item per SM (TMA bulk copies,
no math) saw CTA exit times from a 14.7 us median to an 18.0 us maximum, and a kernel span of 18.6 us against
14.7 us for a grid-stride load of the same bytes.

The Research session's answer to Dev 1 (2026-10-23) collected the published reasons SMs stream unevenly. H200 memory
alternates between the two L2 halves every 4 KB, so every SM reads half its bytes across the inter-partition link;
remote-only HBM reads top out near 1.4 TB/s against ~2.4 TB/s local, remote latency is +34% (HBM) and +51% (L2), and
inside one GPC L2 bandwidth stops scaling past 6 SMs (Fan et al., arXiv [2609.24270](<https://arxiv.org/abs/2609.24270>)). H100 L2 latency is 295 cycles
local against 470 remote (arXiv [2607.19922](<https://arxiv.org/abs/2607.19922>)), and the two SMs of a TPC do not slow each other on reads (Jin et al.,
MICRO 2024). Research inferred that the cross-partition link (~2.2 TB/s crossing at full streaming) is the most
likely source of the unevenness, and noted that no paper publishes per-SM finish-time distributions for full-chip
HBM streaming, so the team's own stamps are the best data. The same reasoning applies to any static per-SM byte
ownership, which is why CUTLASS stream-K and Marlin's stripes, which split K evenly by count at launch, cannot react
to an SM streaming ~20% slower. Research also warned that one paper found 5 of 28 H200s with a different GPC layout,
so a static per-SM weighting table would be chip-specific; logging `%smid` and exit time over 20 replays comes first.

Two families of fixes address these tails:

- **Stream-K** gives every persistent CTA an equal contiguous share of the flattened (tile, k-stage) iteration
  space. A tile that straddles two CTAs is computed in pieces, and one of the CTAs adds the other pieces' fp32
  partials before the epilogue. Every SM gets the same amount of MMA work, whatever the tile count.
- **Static front plus dynamic tail (tile stealing)** keeps a static assignment for most of the work and lets CTAs
  that finish early claim the remaining sub-ranges through an atomic counter. This fixes uneven *speed* (slow SMs),
  which stream-K's equal shares cannot.

Both cost a fix-up: partial sums written and re-read, flags or atomics, and extra synchronization. The whole
question in practice is whether the fix-up is cheaper than the tail it removes. sass-gemm on the RTX 5090 found it
is at mid M; the Muse team on H200 found it is not for dense projections at decode sizes.

## How it works

**Stream-K with epoch flags (sass-gemm, `kernels/gemm_tma.cuh`).** The kernel computes `ntiles = tiles_m * tiles_n`
and `kt_total = K / BK`. The global iteration space is `ntiles * kt_total` (tile, k-stage) pairs in tile-major order.
CTA `c` of a persistent grid owns `[range_start(c), range_start(c+1))` with
`range_start(c) = (tu * c / gridDim.x) * UNIT`, where `tu = ntiles * (kt_total / UNIT)`. `UNIT` is 2 when MX scales
are on and `BK == 64`, so a cut never splits an MX scale group (4 k-blocks).

A CTA walks its range tile by tile. Because ranges are contiguous and tile-major, a tile cut between CTAs starts
near the end of CTA `c`'s range (that CTA holds the tile's k-stage 0) and continues as the *first* segment of CTAs
`c+1, c+2, ...`. The owner of k-stage 0 finishes the tile, and since it reaches that tile last while the others
compute their share first, it rarely waits:

1. A CTA whose segment of a tile does not include k-stage 0 writes its fp32 accumulator fragments to its own slot
   in a workspace (`sk_ws + c * FRAG * THREADS`), runs `__threadfence(); __syncthreads();`, and thread 0 publishes
   `st.release.gpu.global.u32 sk_flags[blockIdx.x] = epoch`.
2. The CTA holding k-stage 0 loops over CTAs `c = blockIdx.x + 1, ...` whose ranges start before the tile's end.
   For each, thread 0 spins `while (ld.acquire.gpu(sk_flags[c]) != epoch) __nanosleep(64);`, then the block reads
   that CTA's partial and adds it to its registers, then runs the normal epilogue.
3. `epoch` is incremented on every launch, so flags never need resetting between launches.

Each CTA's partial is the first segment of its range, so one slot per CTA is enough. sass-gemm combines stream-K
with ordinary data-parallel tiles and runtime split-K in one template; the autotuner picks per shape (config names
ending `_streamk` in `REPORT.md`).

**Persistent stream-K pooler at m16 (Muse Dev 1, rejected).** For a BF16 `W [4096, 8192]` pooler at 16 tokens on
H200, Dev 1 permuted the weights at prepare time into `mma.sync m16n8k16` A-fragment order, so one `LDG.128` per lane
is one warp's whole A fragment (256 weights). The token tile sits in shared memory as B, loaded by `LDSM.x4`. 132
persistent CTAs of 16 warps cut the flattened (16-row tile, 1 KB K-chunk) sequence evenly; row tiles split across
CTAs go to an fp32 buffer through atomics, and the last contributor per row tile writes BF16.

**Static front, dynamic tail (Muse research, planned).** `research/sm-bandwidth-fairness.md` recommends, for the MoE
kernel at bs1: split items along I (GEMM2's reduction dimension) so a stolen sub-range still runs
GEMM1 -> SwiGLU -> GEMM2 inside one CTA; process the front 75-85% of the own item statically with no atomic; cut the
back 15-25% of every item into 16-row sub-ranges (~55 KB) claimed from per-item atomic counters, owner first from the
front, thieves from the back; have a producer warp claim one step ahead to hide the ~154 ns atomic round trip. Each
stolen sub-range costs one extra 16 KB fp32 `red` at bs1. Predicted span ~15.5-16 us against 18.6 us; kill criterion
"span not below 16.5 us". For dense GEMVs the same pattern was proposed with per-CTA end stamps ("v59 TS") to see the
tail, and a kill rule: give up if the last CTA ends less than 0.4 us after the median.

DeepGEMM's `mega_moe` scheduler (cited in that research) does the locality-aware version: one task counter per L2
partition, claimed with `elect_one_sync` + `atomic_add`, and stealing from the other partition only when there are at
least 2 waves of tasks (`kNumMinStealWaves = 2`), to avoid cross-die latency when work is scarce.

## Why it fits the hardware and the model

Stream-K pays where the GEMM is compute-bound and the tile count is small relative to the SM count: on the 5090's
170 SMs, Qwen3.5-9B / Qwen3.6-27B projections at M = 512-2048 produce tile counts that leave a partial last wave
with 128x256 or 256x128 tiles. There each SM's share of MMA work matters more than a few microseconds of fix-up.

At decode sizes (M up to ~128), dense projections are weight-streaming and DRAM-bound. Splitting tiles then buys
nothing in bandwidth and adds the fix-up's partial traffic and synchronization to a kernel that lasts 15-25 us.
Tile stealing targets a real H200 effect (unfair per-SM HBM bandwidth) but has to beat a static schedule whose
spread is only a few microseconds.

## Results

| Project | Setting | Measured |
|---|---|---|
| sass (RTX 5090, bf16, vs cuBLASLt exhaustive best, interleaved) | 9b.down M=512 | 252.4 -> 235.5 us (1.072x), `bf16_256x128x64B_s4_4x2_m1_streamk` |
| sass | 9b.gateup M=2048 | 1901.9 -> 1822.5 us (1.044x), stream-K |
| sass | 9b.o M=2048 | 305.5 -> 299.6 us (1.020x), stream-K, in the REPORT.md table; the harvest record quotes another run at 301.6 us against a cuBLAS exhaustive best of 308.5 us |
| sass (MXFP8) | 9b.o M=2048 | 126.1 -> 107.5 us (1.173x), `mx_256x128x64B_s3_4x2_m1_streamk` |
| sass (bf16, all 48 cases) | geomean | 0.985x of cuBLAS: ahead at M = 512-2048 (up to +7%, stream-K), 4-8% behind at decode |
| muse-kernel (H200), 2026-10-25 | stream-K m16 pooler, own kernel | 24.37 / 24.35 / 25.55 us (r = 0 / 12 / 20) vs cuBLAS default 22.27 and shipped cuBLASLt pick 20.48 us; killed (> 19 us kill line). CUTLASS ping-pong tied Lt (20.96 / 20.77) |
| muse-kernel, 2026-10-29 | own stream-K dense BF16 GEMM, 128 tokens | 0.60-0.86x of cuBLAS; rejected |
| muse-kernel | sk2 qkv GEMV SM fill | CTA-stage rate saturates near 96 CTAs: at most 0.6 us to gain vs a 1.5-4 us fix-up |
| muse-kernel (cand52 MoE) | dynamic pool / work stealing | dynamic pool +7..+9 us, work stealing +7..+17 us (both slower) |
| muse-kernel (alygg77 measured) | dynamic phase-B whole-unit claims | cannot win: a unit costs 18.5-19.4 us against a 2.7-8.2 us end spread |
| muse-kernel (WGS MoE, kept) | two stream-K phases with split-unit fix-ups | fix-ups cost ~2-3 us per partial end; at v32 WGS runs 196 us against a 149 us byte floor |
| keell0renz (public OKC repo) | cheaper warp-parallel stream-K prologue | +0.9% at T32, +0.5% at T128 (their measurement; not reproduced by us) |

Muse's planned dense-GEMV dynamic tail predicted +1-3 bf16-board points and +0.5-1 decode points at confidence 0.3.
The decode d32 MoE gate/up showed CTA ends spread 48.6-61.9 us (13 us), which motivated a large-T end-barrier
dynamic tail (predicted -2..-4 us on 4 cases, low confidence because two small-T dynamic-tail builds had already lost).
No winning build of either is recorded.

## Tradeoffs and pitfalls

- **The fix-up decides everything.** On H200 the stream-K pooler lost because each row tile split across ~8 warps
  needed an fp32 `RED` finish, and every warp re-read `x` from L2 (~64 MB of L2 traffic). A faster pooler alone
  cannot remove the per-kernel tail; Dev 1 concluded it needs fusion with a neighbour kernel.
- **Floor ratios from nsys mislead.** The Muse team started the dense stream-K work believing cuBLAS ran 1.7x over
  the byte floor at 128 tokens. That ratio came from nsys kernel durations against bytes / bandwidth; cuBLAS was
  actually only ~2.5 us over a bare weight stream, so there was little to win.
- **Stale partials from padded rows.** The pooler's first run failed 2 of 8 checks because fp32 accumulators for
  padded token rows were left stale (fixed in 2050411). Zero or skip padding rows in split-tile workspaces.
- **Never split MX scale groups.** sass-gemm cuts stream-K ranges on `UNIT`-stage boundaries so a CTA never owns part
  of a 4-k-block MX scale group.
- **Epoch, not reset.** Tagging flags with a per-launch epoch avoids a memset or a reset pass between launches,
  which matters under CUDA graphs.
- **Dynamic claiming has its own costs.** Atomic claims (~154 ns round trip on H200) must be issued one step ahead
  by a producer or non-lockstep warp, or they sit on the critical path. Stolen work loses register accumulation and
  adds a `red`. Muse's MoE work-stealing builds lost 7-17 us.
- **Determinism.** The order in which stream-K partials are added is fixed by CTA index in sass-gemm, so results are
  reproducible run to run; atomic-based tails are not unless the reduction order is fixed separately.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](<https://arxiv.org/abs/2301.03598>)
- [DGNA: Dissecting GPU NUMA Architecture through Microbenchmarking and Data Analysis](<https://arxiv.org/abs/2607.19922>)
- [Dissecting How Die Scaling Breaks GPU Fine-grained Scheduling](<https://arxiv.org/abs/2609.24270>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM.git>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [Uncovering Real GPU NoC Characteristics: Implications on Interconnect Architecture](<https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf>)
- [CUTLASS Tutorial: Persistent Kernels and Stream-K - Colfax Research](<https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/>)

## Related techniques

- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)
- [Last-wave tail splitting for MoE work items](<../moe/moe-last-wave-tail-splitting.md>)
- [Heaviest-first atomic MoE work queue](<../moe/heaviest-first-atomic-moe-work-queue.md>)
- [Hot-expert grid.z split for skewed prefill](<../moe/hot-expert-grid-split.md>)
- [Locality-aware fused-MoE GEMM with atomic split-K](<../moe/locality-aware-moe-split-k.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<../attention-kernels/stream-k-flat-key-partition.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<./persistent-tma-mbarrier-ring-gemm-sm120.md>)

<!-- END GENERATED REFERENCES -->
