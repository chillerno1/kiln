---
id: in-kernel-globaltimer-phase-stamps
name: In-kernel %globaltimer / clock64 phase stamps per CTA
category: methodology
secondary_categories:
  - low-level-gpu
  - attention-kernels
summary: Write per-CTA or per-warp timestamps at phase boundaries inside a kernel to attribute
  latency to prologue, loop, epilogue, waits, merges and SM idle time, including on boxes without
  performance counters.
hardware:
  - H200 (sm_90a)
  - MI325X (gfx942)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - "%globaltimer"
  - clock64
  - wall_clock64 (s_memrealtime) on gfx942
  - PDL griddepcontrol.wait
  - DSMEM cluster
model_features:
  - sliding-window decode attention with split-KV merge
  - MoE W4A16 grouped GEMM
  - Gated DeltaNet recurrent step
  - DeepSeek sparse attention rows phase
models:
  - Muse Spark challenge model
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - fixed-cost-decomposition-streaming-kernel
  - timing-only-skeleton-bound-experiments
  - work-conserving-sm-packing-bound
  - hardware-fixed-cost-constant-tables
  - profile-on-real-hardware-first
  - env-toggled-per-phase-engine-profiler
  - last-arriver-split-merge-ticket
  - cluster-dsmem-split-merge
  - perturbation-slope-binding-resource
  - judge-faithful-timing-replica
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: decode attention d1 sliding excess +4.3 us split into release 0.77, q/k/v 0.77, tile 1.31,
      combine+publish 1.15, cross-CTA wait 1.82, merge 1.22 us (H200, batch 1)
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: found the ~5 us serialized-load stall in gdn_recurrent and RMSNorm on MI325X; fixes worth
      30-40% on several kernels
  - project: volta
    status: default
    date: 2026-10-22
    result: sparse-attention rows phase 10.4 -> 3.0-3.5 us at t = 1 on V100 after the stamps showed ~16
      serialized dependent loads
lineage:
  origin: "Original to the project's projects: each project built its own stamp macros (FA_TRACE,
    BF12_TRACE, PROBE, AP_STAMP) because ncu was unavailable or too coarse; no outside source is
    cited where they were introduced. alygg77's public OKC repo used the same per-CTA globaltimer
    method and documented its register-spill cost."
  credit:
    - the project team Muse kernel team (Dev 2, Dev 3, Dev 4, Dev 5)
    - project contributors (pocket-engine AMD sessions)
    - project contributors (Volta Main / Volta Scout)
    - alygg77
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2408.11556
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

A kernel-level time (an event pair, an nsys row, an ncu duration) says how long a kernel took, but not where the
microseconds went. For latency-bound shapes, such as batch-1 decode attention or a small-M MoE GEMM, most of the
excess over the byte floor sits outside the main loop: in the prologue's dependent loads, in the wait for the
previous kernel (PDL release), in a cross-CTA merge, or in the tail where a few CTAs finish late. Phase stamps make
that visible. The kernel reads a hardware timer at each phase boundary and writes the values to a debug buffer (or
prints them), and the host turns them into per-phase medians, maxima and arrival spreads.

Three of the project's engine efforts reached for this independently, each because the usual profilers were unavailable or
misleading: the Muse kernel team on rented RunPod H200s that block performance counters, pocket-engine on MI325X
where rocprofv3 serializes dispatches and inflates sub-10 us kernels to 6-7 us, and Volta on a Vast 8xV100
container with no performance counters at all.

## How it works

**Timer.** On NVIDIA, `%globaltimer` is a global nanosecond clock comparable across SMs; read it with inline PTX:

```cuda
#ifdef FA_TRACE
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TRACE(tag) do { if (threadIdx.x == 0) tr[ntr++] = gtime(); } while (0)
#else
#define TRACE(tag)
#endif
```

That is the Muse attention kernel's version (`work/attention_decode/fused.cu:202-210`): thread 0 of each CTA keeps
up to 8 stamps in a register array `tr[8]`, and `TRACE_DUMP()` prints the deltas from the first stamp plus the
absolute start `t0`, so the host can also line CTAs up against each other. `clock64` is cheaper and finer but runs
per SM and is not synchronized across SMs, so use it only for durations inside one CTA. On gfx942, pocket-engine's
`klab_gdn.hip` uses HIP `wall_clock64()` in a `PROBE(i)` macro that writes `pe_probes[block * 16 + i]`.

**Placement.** Stamp at entry, after `griddepcontrol.wait` (the PDL release), after each prologue load group, after
the first weight tile lands, at the end of the stream or main loop, around each epilogue step (partial store, fence,
counter or ticket spin, merge, finalize), and at exit. Stamp from one thread per CTA (or per warp, for warp-specialized
kernels) to keep the perturbation small.

**Aggregation.** Report per phase the median and max over CTAs, the "first block start to last block end" span next
to the event time, the start skew, and per-split arrival times for split-KV merges. Use cold-L2 replays (read
flush, see [judge-faithful-timing-replica](<./judge-faithful-timing-replica.md>)) and take medians over many replays.

**Variants that grew out of it:**

- *Mode switches.* Muse Dev 2's bf16 projection kernel combined `BF12_TRACE=1` with a `MODE` compile switch (0
  stream only, 1 stream + decode, 2 full kernel) so the difference between modes bounds what any change to one
  phase could save before building it.
- *SM-level idle accounting.* Muse Dev 4's `dev/sub_ts2.py` stamps the consumer full-ok and release of every
  pipeline stage for both GEMM1 CTAs co-resident on SM 0, then computes the fraction of the span where neither,
  one, or both CTAs compute. The idle fraction is an upper bound on what rescheduling the same work can recover.
- *Exit spread.* Stamp only CTA exits (`DEBUG_TS g_exit`) to measure tail imbalance: median vs max exit.
- *Reusable stamp helper.* The decode_layer lane's `ctastamp` helper (fast/, "v59 TS") stamps entry, after
  `griddepcontrol.wait`, each phase and exit into a device buffer. The 2026-10-26 cost audit used it to split the
  same +4.3 us attention excess more coarsely (release 0.8, q/k/v trip 0.8, tile 1.3, publish 1.2, merge 3.0 us)
  and proposed it for finding producer stalls in the ring toy.
- *Fixed-cost microbenchmarks.* The same timers inside tiny kernels measure dependent-load latency, per-CU
  bandwidth and fence costs (pocket-engine's `mbench.hip`; Volta's `clk_probe.cu` measures effective SM clock with
  a dependent FMA chain and DRAM latency with a pointer chase, per GPU).

## Why it fits the hardware and the model

The technique pays off when a kernel is a chain of latencies rather than a bandwidth stream: batch-1 decode
attention with a split-KV merge (Muse sliding layers, window 2048, q_len 1, 16 CTAs), small-M MoE GEMMs where most
experts see ~16 tokens, a Gated DeltaNet recurrent step at one sequence, and DeepSeek sparse attention where each
block gathers rows through index loads. In those kernels ncu's DRAM% average hides that a third of the runtime comes
after the stream ends, and kernel totals cannot separate prologue from merge. On a bandwidth-saturated kernel at
large batch the stamps mostly confirm what a byte count already says.

## Results

| Project | Hardware | What the stamps showed | Decision it drove |
|---|---|---|---|
| muse-kernel, attention_decode FA_TRACE (Dev 3) | H200 | v1 sliding: prologue 2.85, loop 1.15, epilogue 4.4 us (dump 0.61, partial 0.58, fence 0.10, spin 1.38, merge+finalize 1.76); split arrival spread 0.38-0.74 us, the split holding the 7 new keys last 2/3 of the time | Work on prologue and merge, not the loop |
| muse-kernel, decode_layer d1 sliding attention | H200, batch 1 | +4.3 us excess over a same-bytes read: release 0.77, q/k/v + QK-norm + RoPE 0.77, 128-key tile 1.31, combine+publish 1.15, cross-CTA wait 1.82 (skew ~1.0 + counter 0.83), merge + gate norm 1.22 us; KV staging hidden before the wait | Tested and closed four merge levers (below) |
| muse-kernel, decode_layer v23 native attention | H200, d16 sliding | prologue 2.6, loop 2.4 (8.4 MB at ~3.5 TB/s), merge ~2 us | Attention ~2x its byte floor from latency, not bandwidth |
| muse-kernel, bf16 projection (Dev 2) | H200 | x arrival queued behind the weight flood; dependent L2 loads in the exception loop; tail imbalance. At m32 the MMA + x path costs at most 1.5 us, while epilogue store+fence+counter is 1.8, slice sum 3.0, writes 4.6 us | Killed the planned wgmma m8-32 rewrite |
| muse-kernel, MoE W4A16 GEMM1 SM-level idle (Dev 4) | H200 | bs256: each CTA computes 60-68% of the span; neither CTA computing 15%, both 41-43%; bs128 idle 12-16%. Item-boundary waits 1.7-2.6 us each, ~22-26% of all waits | Rescheduling bounded at >= ~225 us vs the leader-implied 199 us; needs a dataflow change, not reordering |
| muse-kernel, MoE probe and fz stamps | H200 | CTA exits 14.7 us median vs 18.0 max; GEMM2 half 4.27 us of pure compute after the stream ended | Tail and post-stream compute, not bandwidth |
| pocket-engine, AMD klab | MI325X | gdn recurrent at 1 seq: event 13.68 us, first-start to last-end 9.42 us; per block issue loads 2.46, q/k + block sums 1.40, store state 1.69 us. Fixed costs: empty graph kernel 1.54 us; dependent load 29 ns L1, 173 ns L2, 290-336 ns beyond; one CU streams 56 GB/s; 256-thread block reduce ~0.45 us; agent-scope fence + atomic per block 83 us for 1,216 blocks vs 2.2 without | Located the ~5 us serialized-load stall in gdn_recurrent and RMSNorm; 30-40% on several kernels |
| volta, attention and expert probes | V100-SXM2 | Rows phase 9.3-10.9 us from 8 serialized index -> row dependent pairs; expert prologue chain nwork -> work -> cnt/off -> in_rows -> x ~2.2 us; 10 SMs running 2 blocks of a 90-block grid set the span; hc step issue-bound on one SM (3 us loads, 5 us math) | Issue all 8 indices, then all 8 row pieces, then decode: rows phase 10.4 -> 3.0-3.5 us at t = 1 |

The decode_layer attention levers the Muse stamps priced, all closed on 2026-10-26: a DSMEM cluster merge (8.736 vs
7.968 us span, slower), a hoisted gate load (measured slower), breaking the prologue chain (needs a 320 KB page-table
row per request, priced out), and v74, which computes the new K/V in all 16 CTAs as a 17th partial (x0.9998, no
gain). alygg77's public repo used the same per-CTA globaltimer method to measure per-SM write bandwidth to L2 at
only ~40-50 GB/s (128 KB FP32 partial tile takes 2.6-4.1 us from one SM).

## Tradeoffs and pitfalls

- **Stamps perturb tight kernels.** In a register-tight consumer, clock stamps spilled 128-240 B and the stamped run
  took 186 us against 100 us unstamped (alygg77's H200_MEASURED_FACTS.md). In such kernels use ncu PC sampling or
  stamp only entry and exit. Keep the stamps behind a compile-time flag so the production build has none.
- **Price split-count, CTA-count and prologue changes from cold stamps only.** Warm-L2 stamps understate the
  prologue's dependent loads.
- **Zero the stamp buffer each run.** Stale `g_exit` arrays left without a memset produced bogus exit stamps in the
  MoE lab; one batch of exit stamps also came from an uncommitted working-tree patch, so record which build produced
  them.
- **Timer resolution.** `%globaltimer` nominally ticks at 1 GHz but updates only every 32 ns on GH200 (arxiv
  [2408.11556](<https://arxiv.org/abs/2408.11556>)); deltas under ~0.1 us need many samples. `clock64` is per SM, so never subtract clock64 values from
  different SMs.
- **Per-GPU skew claims need cross-checks.** One Volta nsys trace showed five GPUs 7-13% slower on every kernel; no
  other trace and no isolated probe reproduced it (all eight at 1535 MHz, 302 ns DRAM load). Check that per-GPU
  kernel times agree before reading skew from one trace.
- Stamps say where time goes, not why. Pair them with SASS and, where available, ncu.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace Hopper Superchip](<https://arxiv.org/abs/2408.11556>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Fixed-cost decomposition model of bandwidth-bound kernels](<./fixed-cost-decomposition-streaming-kernel.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Work-conserving SM-microsecond packing bound](<./work-conserving-sm-packing-bound.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Split merge through thread-block cluster distributed shared memory](<../attention-kernels/cluster-dsmem-split-merge.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<./perturbation-slope-binding-resource.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)

<!-- END GENERATED REFERENCES -->
