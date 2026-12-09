---
id: skinny-moe-weight-ring-tuning
name: Small-M skinny MoE weight-ring micro-tuning
category: moe
secondary_categories:
  - low-level-gpu
  - methodology
summary: "Local tuning of the small-token-count (M1/M8/M16) weight-ring MoE kernel on H200: ring
  depth, early priming, per-warp mbarriers, accumulator chains, poll sleep, instruction shaves,
  evict-first loads. Nearly every edit was flat or lost, and the ablations showed the residual is
  stream fill/drain and consumer issue, not ring depth or spin overhead."
hardware:
  - H200 (sm_90a)
hardware_features:
  - TMA weight ring
  - mbarrier
  - bar.sync
  - nanosleep acquire polling
  - L2 evict_first cache hint
  - issue slots
model_features:
  - MoE with NVFP4/W4A16 experts
  - 256 experts top-8
  - 32 local experts per GPU
  - few tokens per expert at decode
models:
  - Muse Spark challenge model (Open Kernel Challenge, Muse Spark Open 816B-A42B NVFP4)
bottleneck: memory bandwidth
related:
  - mbarrier-ring-protocol
  - ring-stage-index-and-parity-bookkeeping
  - mbarrier-trywait-timehint-profiling
  - stream-k-weight-streaming-moe
  - size-dispatched-moe-paths
  - release-atomic-instead-of-threadfence
  - warp-owned-k-slice-gemv-moe-t1
  - fixed-cost-decomposition-streaming-kernel
  - token-count-bucketed-expert-kernels
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-31
    result: "Every local edit flat or slower on H200: NS2/4/5 lose; priming depth 3
      -3.206/-0.655/-0.501% (M1/M8/M16); dropping the per-unit barrier +11.2% slower; pure-stream
      floor ~52 us (2.9 TB/s) vs 62.8 us as built for prefill GEMM1"
lineage:
  origin: The kernel is vjeux's okc-2026 muse_moe_w4a16 (TINY/TINY2/MID skinny paths), carried into
    the project's Muse Codex/Claude lanes; the tuning attempts and ablations are original to the
    project's Muse work. The d16 second-read and 3-slot saturation facts come from alygg77's public
    OKC repo.
  credit:
    - vjeux (Christopher Chedeau)
    - alygg77
    - the project team Muse Codex hill-climb lanes
    - Muse decode-wf agents
    - Muse Dev B and Dev D
    - SASS GEMM session
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

This page collects the attempts to speed up the small-M ("skinny") MoE path by tuning its weight ring locally. The
skinny path handles decode and short verify steps where each routed expert sees only 1 to 16 tokens, so the kernel
is a weight stream: a producer warp TMA-copies NVFP4 weight stages into a ring of shared-memory slots, compute warps
decode the 4-bit codes and multiply them against a handful of activation rows, and the slots are recycled. The base
was vjeux's `muse_moe_w4a16` with its TINY / TINY2 / MID compile-time builds, running on H200 for the Muse Spark
Open Kernel Challenge.

Almost every knob in that ring was tried and almost every one lost. The value of the page is the list of closed
doors and the two ablations that explain why: the remaining time is the fill and drain of a short per-SM stream plus
the consumer warps' issue limit, and neither more slots, earlier priming nor looser synchronization touches it.

## How it works

The baseline skinny kernel that every attempt was measured against has these settings:

| Knob | Kept value | Name in code |
|---|---|---|
| Weight ring depth | 3 slots | `NS3`, `OKC_NS` |
| Compute warps | 8 | |
| Synchronization per unit | one CTA-wide `bar.sync` per unit (warps in lockstep) | `OKC_WSB=1` |
| FP32 accumulator chains per thread | 4 independent chains | `NACC`, `OKC_NACC` |
| Acquire-poll sleep on cross-CTA flags | `__nanosleep(64)` | acquire-poll 64 ns |
| Weight load cache policy | default (not evict-first) in decode; evict-first tried in prefill | `L2::evict_first` |

The producer is a single lane that waits on a slot's "empty" mbarrier, issues the TMA copy, and moves on; consumers
wait on the "full" mbarrier, decode and MMA, then arrive on "empty". A helper warp does the phase-A epilogue
(writing the SwiGLU intermediate) and publishes readiness flags that phase B (the down projection) polls.

To decide whether tuning could help at all, two ablations were built:

- Pure-stream ablation (prefill small-expert kernel `dab2`, `exp/sub_d2abl.py`, L2 flushed, median of 9). `NOCOMPUTE`
  drops the decode and math, `NOX` drops the activation copies, and the pair together leaves only the weight stream.
  Further variants changed chunk size (KC128/KC512), stage count (S3/S6), CTAs per SM (1 or 2) and the L2 cache
  policy on weight stages.
- Per-PC SASS attribution of the producer's spin loop (ncu SourceCounters and WarpStateStats on moe_w4a16 v16 GEMM1 at
  batch 256), to check the claim that `YIELD`, `NOP`, `WARPSYNC` and mbarrier retry spins waste issue slots.

## Why it fits the hardware and the model

At M of 1 to 16 a routed expert's weights are read once and used for a few rows, so the kernel can at best stream at
HBM rate. On H200 the size-matched TMA ceiling is about 4.3 to 4.6 TB/s, but each SM's share of a small expert is only
~1.1 MB, split into two items, so the ramp to full rate and the drain at the end are a large fraction of the call.
That fixed cost does not depend on how many bytes are in flight, which is why ring depth and chunk size do nothing.
The consumer side is issue-bound: decoding E2M1 codes costs ~20 integer and half-precision instructions per weight
word, so adding slots does not let the consumers go faster. A deeper ring helps only when the producer is starved by
latency, which was never the case here.

## Results

All numbers are H200, Muse Spark challenge shapes, measured in the hj Codex harness with four pads or in the decode-wf
workflow against same-job controls unless noted. Negative percentages in the traps file mean slower.

| Attempt | Result |
|---|---|
| Ring depth NS2 / NS4 / NS5 (M8, M16), NS4 (M1) | All lose; "extra slots do not remove the consumer issue limit" |
| Prime all three slots earlier (priming depth 3) | M1 / M8 / M16 -3.206 / -0.655 / -0.501% |
| 16 compute warps instead of 8 | -8.7 / -4.0 / -5.1% |
| Independent (decoupled) compute warps | -5.7% at M1 |
| Accumulator chains NACC 4 -> 2 | -0.106 / -0.160 / -0.229% (M1/M8/M16), again -0.178% at M1 |
| NACC 4 -> 1 | -3.57 to -4.69% |
| Acquire-poll sleep 0 ns | -0.18 / -0.21% (M8/M16) |
| Acquire-poll sleep 32 ns | -0.46 / -0.27% (M8/M16) |
| Per-warp mbarrier release counting instead of per-unit CTA barrier (bet 1) | +1.29% slower (ABBA, same job) |
| Move last 4 phase-A epilogues onto compute warps, `OKC_WSALK=4` (bet 6) | +1.32 us (+1.5%) slower |
| Attempt S1: strength-reduce ring index math in `skinny_ring_ws` | -0.52% in one case, flat elsewhere: killed (<2% line) |
| Attempt S2: `OKC_WSB=1 -> 0` (drop the per-unit CTA barrier) | 97.47 us in the first case (+11.2%), +3.0% and +2.0% in the other two: regression |
| Attempt S3: `OKC_NS=4` | +1.6% slower |
| Attempt S4: `ws_helper` credits `doneA` per segment (and every 64 units) | +0.8 / -0.2 / +0.4% (cases 6/0/2): killed |
| Attempt S5: `OKC_NACC=4->2` in the decode-wf `moe_fused` small tuples | +1.1 / +0.5 / +0.2% (cases 6/0/2): killed |
| Attempt L1: carry 64-bit TMA descriptor advance across stages | +1.07 / +1.55% slower (~10 uniform ops/stage carried vs ~5.5 recomputed) |
| Attempt L2: GS=4 group size | +6.42% slower; ptxas serialized every wgmma (ARRIVE 1024 vs 512) at the 96-register cap |
| Attempt L3: single-read finalize (drop pass-2 re-read loads) | -0.28%, time did not move (straggler imbalance, not latency) |
| Hoist helper metadata and norm-weight loads before the partial-ready wait | M1 flat, M8/M16 -0.431 / -0.492% |
| Lane-parallel barrier init with empty-slot init pruned | M1 -0.110%, M16 -0.461% |
| Fuse grid publication into `atom.release` / `acq_rel` | flat; SASS still emits `MEMBAR.ALL.GPU` |
| alygg77: remove the d16 split expert's second weight read (7.7-11% of bytes) | other CTAs only 1% faster; byte floor ~90 vs ~84 us |
| alygg77: fourth WGS weight slot | between 1.0 us slower and 0.9 us faster: saturates at 3 slots |

The prefill pure-stream ablation (Dev D, 2026-10-26) shows the floor directly. GEMM1 for turn 1 (8 experts x 15 rows,
151 MB of W13):

| Variant | GEMM1 us | GEMM2 us |
|---|---|---|
| as built | 62.2 | 35.0 |
| NOCOMPUTE | 58.0 | 29.7 |
| NOX | 59.9 | 31.3 |
| pure stream (NOCOMPUTE + NOX) | 54.9 | 27.1 |
| pure stream, evict-first weights | 52.9 | 28.3 |
| ... + KC512 / S3 / 1 CTA | 52.3 | 28.4 |
| ... + KC128 / S6 / 2 CTAs | 52.4 | 28.7 |
| evict-first, with math | 60.0 | 35.0 |

An earlier run of the same ablation (first table in the Dev D notes) read GEMM1 base 62.8 us and GEMM2 base 34.8 us at turn 1, and 68.7 / 63.8 / 68.0 us (base / NOCOMPUTE / NOX) for GEMM1 at turn 4 (9 experts x 11 rows, 170 MB); without any math the weight stream ran at ~2.6 TB/s. The pure stream sits at ~52 us (2.9 TB/s) whatever the chunk or depth. Dev B's per-CTA timestamps put the ramp at
~6.5 us and the drain at ~6.5 us. Decode and issue were worth at most 4.8 us and activation copies at most 2.9 us, so
the Supervisor's -10 us target for this kernel was unreachable and the line was killed. Evict-first was worth -2 to
-3 us on GEMM1 standalone; folded into the layer as v48 it read -0.4% on the local judge (1.5680 vs 1.5741) and was
not scored.

The spin-loop analysis (SASS GEMM session, 2026-10-23) found that the 7.3% of executed warp-instructions spent in the
producer's empty-barrier retry loop (YIELD 3.53M, try_wait/arrive 3.83M, of 98.8M) plus ~1.1M per-stage NOP and
WARPSYNC happen only while every stage is full. They fill issue slots nobody else wanted (issue 59% busy, 2.36
IPC/SM), so a SASS cleanup was predicted at 0 to 1.5% and not built. Earlier, Dev 4 had measured
`mbarrier.try_wait.parity` suspend-time hints (1 us, 100 us) and dropping the per-stage `__syncwarp` as neutral
(within 0.8%).

## Tradeoffs and pitfalls

- More ring slots do not help an issue-bound consumer. Check whether the producer is ever starved (slot wait time)
  before deepening the ring; here slot waits were ~0.2 us.
- Keeping warps in lockstep with one `bar.sync` per unit beat every decoupled scheme. Per-warp mbarriers and moving
  epilogue work onto compute warps both regressed because they let warps drift, which spreads the unit ends.
- Recomputing cheap uniform-path div/mod beats carrying state across stages: carried counters cost more uniform-pipe
  ops (~10 vs ~5.5 per stage) and registers.
- At the 96-register cap, widening the wgmma group (GS=4) made ptxas serialize every wgmma. Check ARRIVE/wait counts
  in SASS after any change to group size.
- Census stall shares mislead: the barrier was 37.7% of not-issued cycles in TINY2, but removing the barrier made the
  kernel 11.2% slower. Stall share is not removable time.
- Spin loops that only run while the ring is full are filler, not waste. Before cleaning them, check whether issue is
  binding and which warp is spinning.
- `atom.release` / `acq_rel` scope tricks do not remove the hardware fence: the SASS still has `MEMBAR.ALL.GPU`.
- Per-shape local judge readings move about +-1% run to run, which covers most of these single-digit-tenths results.
  v47's turn-4 +0.68% did not reproduce for that reason.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping](<../low-level-gpu/ring-stage-index-and-parity-bookkeeping.md>)
- [mbarrier try_wait timeHint as a profiling aid](<../low-level-gpu/mbarrier-trywait-timehint-profiling.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
