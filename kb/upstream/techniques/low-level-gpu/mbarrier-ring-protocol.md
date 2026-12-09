---
id: mbarrier-ring-protocol
name: "mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers"
category: low-level-gpu
secondary_categories:
  - moe
  - attention-kernels
  - gemm-gemv
summary: Run TMA/cp.async weight and KV rings on raw PTX mbarriers with every consumer thread
  arriving on the stage-empty barrier, each slot handed back the moment its data is in registers,
  and phase tracking that a waiter two phases behind cannot fool.
hardware:
  - H200 (sm_90a)
  - H100 SXM (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - mbarrier.init / arrive / try_wait.parity (shared::cta)
  - mbarrier arrive counts
  - cp.async commit groups
  - TMA cp.async.bulk with mbarrier::complete_tx
  - red.add
  - compute-sanitizer racecheck
model_features:
  - MoE W4A16 expert weight streaming
  - paged FP8 KV attention verify
models:
  - Muse Spark challenge model
  - Qwen3.5 0.8B-27B
bottleneck: latency/launch
related:
  - ring-stage-index-and-parity-bookkeeping
  - separate-k-v-stage-barriers
  - persistent-tma-mbarrier-ring-gemm-sm120
  - mbarrier-trywait-timehint-profiling
  - producer-warp-load-ownership
  - warp-specialized-attention-producer
  - cp-async-weight-staging-bytes-in-flight
  - elect-sync-single-thread-issue
  - per-warpgroup-local-stage-sync
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "all-threads arrive: racecheck clean and verify-32 full -0.8% time (vjeux's flag comment);
      deferred flush behind commit group 3 +0.5-1%; per-batch stage-cost tuner OKC_WGSA bs32 +0.45%,
      bs128 +0.94%, bs256 +0.17%"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: every shape within +-0.8% of v16 on H200 (2 seeds x 20 reps); killed
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "correctness fix: parity wait passed early when the barrier was two phases behind; fixed
      with a one-shot barrier for the last phase"
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: "external reference: raw PTX mbarrier instead of cuda::barrier took a bf16 4096^3 H100 GEMM
      660 -> 704 TFLOPS (token syncs 257 -> 3)"
lineage:
  origin: "mbarrier semantics are NVIDIA's (PTX ISA, CUTLASS ClusterBarrier). The all-threads-arrive
    and register-early slot release details come from vjeux's okc-2026 Muse Spark kernels; the
    raw-PTX-vs-cuda::barrier number comes from the 'Outperforming cuBLAS on H100: a worklog' post;
    the two-phases-behind parity trap was found in pocket-engine."
  credit:
    - vjeux
    - cudaforfun.substack.com author
    - NVIDIA (PTX ISA, CUTLASS)
    - pocket-engine sessions (project contributors)
    - Muse Dev 4
  confidence: high
  source_urls:
    - https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog
    - https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
    - https://github.com/vjeux/okc-2026
---

## What it does

A producer/consumer ring keeps several stages of weights or KV in shared memory: the producer (TMA, `cp.async`, or
a loader warp) fills slot `s` and signals a "full" mbarrier; consumers wait on it, use the data, and arrive on an
"empty" mbarrier so the producer can refill the slot. The speed of the whole kernel depends on how early slots come
back and how cheap the waits are, and its correctness depends on getting arrival counts and phase parity exactly
right. This page collects four rules learned across the Muse Spark challenge kernels, pocket-engine and an external
H100 GEMM worklog.

## How it works

**Use raw PTX mbarriers.** The helpers are a few lines of inline asm: `mbarrier.init.shared::cta.b64 [bar], count`,
`mbarrier.arrive.shared::cta.b64`, and a wait loop on `mbarrier.try_wait.parity.shared::cta.b64 p, [bar], parity`.
vjeux's v298 attention bounds the polling wait (`for spin < 1<<16`) so that a broken phase produces wrong results
instead of a hang, which makes protocol bugs show up in the correctness test rather than as a stuck GPU. The
cudaforfun H100 worklog reports that switching from the `cuda::barrier` API to raw PTX mbarriers cut synchronization
tokens from 257 to 3 and took a bf16 4096x4096x4096 GEMM from 660 to 704 TFLOPS.

**Every consumer thread arrives on the empty barrier.** The common pattern is `bar.sync`/`__syncwarp`, then one lane
arrives, with the barrier initialised to the number of warps. vjeux's `OKC_XP_ARRALL` instead initialises the empty
barrier with count `NT` (all consumer threads) and has every consumer thread call `mbar_arrive` at the end of the
tile:

With `OKC_XP_ARRALL` enabled, initialize each empty-stage barrier for all `NT` consumer threads and have every thread arrive. Without the switch, initialize for `NT / 32` arrivals and designate lane zero of each consumer warp to arrive.


This removes the warp sync before the release, and compute-sanitizer racecheck accepts it: the one-lane arrive after
`bar.sync`/`__syncwarp` was flagged on every ring reuse, because racecheck does not see the warp sync as ordering the
other lanes' shared reads before the producer's overwrite. The per-thread arrive is an explicit release by each
reader.

**Free the slot as soon as the data is in registers, not after the MMAs.** In vjeux's W4A16 MoE the consumer arrives
on the weight-empty barrier (`BW_E`) as soon as a stage's FP4 codes and scales have been loaded into registers,
before the dequant and the MMAs run (`muse_moe_w4a16.py:2202`, comment "every code and scale of this stage is in
registers: weights slot free"). The ring has only 3 weight slots (36 KB), so returning a slot one MMA-phase early is
worth a lot of prefetch distance. For activation slots consumed by asynchronous wgmma, the release waits until the
wgmma group that read the slot has retired (`wg_commit(); wg_wait<1>()`, then lane 0 arrives on `BX_E + prev`). The
same session places the previous segment's deferred output flush behind commit group 3 of the next stage
(`OKC_WGSFCI`), so the warpgroup's own `red.add` reductions and epilogue stores drain before the counter and release
atomics; vjeux measured +0.5-1% for that placement. The Muse bf16 projection kernel found the same effect
independently: freeing the weight slot right after decode (register-sourced A) was worth about 3.7 us at m32
(see `per-block-partials-instead-of-contended-atomics`).

**Parity cannot count past two.** `try_wait.parity` only checks whether the phase with the given parity has
completed. A waiter that is two phases behind sees the parity it expects and proceeds early. pocket-engine hit this
in its 2-CTA tcgen05 attention on B200: the race showed up as wrong output in 32-token blocks. The fix was a one-shot
barrier for the last phase, so the final wait cannot alias an earlier one. The general rule: a consumer must never be
allowed to fall more than one phase behind the barrier it waits on, or the ring needs a separate barrier per
outstanding phase.

## Why it fits the hardware and the model

On Hopper and Blackwell the mbarrier is the only cheap way to join asynchronous copies (TMA `complete_tx`, `cp.async`
`mbarrier.arrive.noinc`) with consumers, and it lives in shared memory so arrivals are a few cycles. The Muse MoE
streams FP4 expert weights once per token batch with very few tokens per expert, so the kernel is a pure streaming
loop: ring depth and release timing set how many bytes are in flight. In the attention verify kernel the ring holds
paged FP8 K/V tiles. Arrival-count tricks matter only when the arrive itself is on the critical path; in a kernel
whose consumers already wait for data, the waits fill otherwise idle issue slots (see the rejected `__syncwarp` drop
below and [mbarrier-trywait-timehint-profiling](<./mbarrier-trywait-timehint-profiling.md>)).

## Results

| Change | Project | Conditions | Result |
|---|---|---|---|
| All consumer threads arrive on empty (`OKC_XP_ARRALL`) | muse-kernel (vjeux code, team re-measured) | H200, attention verify 32 full | racecheck clean; flag comment records "vf32 -0.8%" (verify-32-full time) |
| Weight slot freed once codes and scales are in registers | muse-kernel (vjeux) | H200 W4A16 MoE, 3-slot ring | shipped default; no isolated number |
| Deferred flush behind commit group 3 (`OKC_WGSFCI`) | muse-kernel (vjeux) | H200 decode_layer MoE | +0.5-1% |
| Per-batch stage-cost tuner `OKC_WGSA` | muse-kernel (vjeux) | H200, tuner combo_m798 on v182x, Oct 26 | bs32 +0.45%, bs128 +0.94%, bs256 +0.17% |
| Drop the per-stage `__syncwarp` before release (last `mma.sync.aligned` already joins the warp) | muse-kernel (Dev 4) | H200 MoE W4A16 v16, 2 seeds x 20 reps | every shape within +-0.8%; killed |
| `try_wait` suspend-time hints of 1 us / 100 us, later 10 ms (hj lane bytes1102-182921) | muse-kernel (Dev 4, hj) | H200 MoE W4A16 | 1 us / 100 us within +-0.8% of v16; 10 ms factors M1 1.00038, M8 0.99944, M128 0.99860, M256 0.99862; rejected (see [mbarrier-trywait-timehint-profiling](<./mbarrier-trywait-timehint-profiling.md>)) |
| One-shot barrier for the last phase | pocket-engine | B200 2-CTA attention ([revision omitted]) | fixes a 32-token-block race |
| Raw PTX mbarrier vs `cuda::barrier` | external (cudaforfun) | H100 SXM, bf16 4096^3 GEMM (cuBLAS 716 TFLOPS) | 660 -> 704 TFLOPS (about +10% in the note's words) |

The same worklog, as summarized in the Hopper corners note, also reports two facts outside the barrier change: two
consumer warpgroups at 168 registers reached 610 TFLOPS, and a grouped tile order on 128 SMs beat 132 SMs (660 vs 655
TFLOPS) with an 83% L2 hit rate against about 70% for cuBLAS. The Muse serving team recorded the worklog as a planned
reference, not something it built.

## Tradeoffs and pitfalls

- Arrival count must match exactly who arrives. Switching between "one lane per warp" and "every thread" means
  changing the init count from `NT/32` to `NT`; a mismatch either deadlocks or releases the slot early. v298's special
  F2 mode (one warpgroup per head takes each tile) uses a third count, 8.
- Releasing a slot as soon as data is in registers is safe only when the slot is not read again. With wgmma reading
  shared memory asynchronously, the release must wait until the wgmma group that reads it has retired.
- Parity waits alias every two phases. Keep consumers at most one phase behind, or use a one-shot barrier for the
  last phase. In pocket-engine, `bench-attn --check` with `POCKET_CHECK_HEADS=1` caught the race; it shows up as
  32-token blocks of wrong output.
- Bound the spin in debug builds so a broken phase gives wrong results, not a hang.
- Racecheck flags the one-lane arrive pattern even where it is arguably correct; the all-threads arrive is both
  clean and slightly faster, so it costs nothing to use.
- Removing synchronization that is not on the critical path does not pay: Dev 4's `__syncwarp` drop was neutral.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Outperforming cuBLAS on H100: a Worklog](<https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog>)
- [1. Introduction — PTX ISA 9.5 documentation](<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping](<./ring-stage-index-and-parity-bookkeeping.md>)
- [Separate K and V readiness barriers per stage](<../attention-kernels/separate-k-v-stage-barriers.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<../gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md>)
- [mbarrier try_wait timeHint as a profiling aid](<./mbarrier-trywait-timehint-profiling.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<./producer-warp-load-ownership.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)
- [Per-warpgroup stage sync with named barriers (WG_LOCAL)](<./per-warpgroup-local-stage-sync.md>)

<!-- END GENERATED REFERENCES -->
