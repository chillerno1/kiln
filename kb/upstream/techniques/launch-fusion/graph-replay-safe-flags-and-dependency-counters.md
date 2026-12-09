---
id: graph-replay-safe-flags-and-dependency-counters
name: Graph-replay-safe flags, epoch counters and grid barriers
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - multi-gpu
  - moe
  - numerics
summary: "In-kernel dependency counters, flags and grid barriers that work under CUDA graph replay
  without host resets: monotonic epoch counters, per-graph static flag slots zeroed in-graph,
  counting barriers, cluster-scope fences and per-item readiness instead of grid-wide waits."
hardware:
  - H200 (sm_90a)
  - GB300 (sm_103)
  - H100
  - H200 MIG 60-SM slice
  - 2x RTX 3090 (sm_86), GPU1 on PCIe 3.0 x4, no P2P
hardware_features:
  - ld.acquire.gpu / atom.add.acq_rel / red.release.gpu
  - st.release
  - fence.proxy.async.shared::cta
  - mbarrier try_wait
  - cluster barriers
  - cuStreamWaitValue32
  - CUDA graphs
  - persistent kernels
model_features:
  - MoE grouped GEMM with split-K workspaces
  - attention split-KV merge per KV head
models:
  - Muse Spark challenge model (decode_layer, moe_w4a16)
  - Qwen4-35B-A3B
  - SmolLM
  - Llama-3.2-1B
bottleneck: latency/launch
related:
  - software-grid-barrier-parity-counters
  - symmetric-memory-epoch-flag-barriers
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - release-atomic-instead-of-threadfence
  - cooperative-finalize-grid-barrier
  - last-arriver-split-merge-ticket
  - in-gemm-last-cta-split-k-reduce
  - in-house-persistent-megakernel-attempts
  - hazy-paged-smem-megakernel
  - mirage-mpk-persistent-runtime
  - async-pdl-race-bug-classes
  - mbarrier-ring-protocol
  - sync-primitive-edge-cost-microbenchmarks
  - amd-xcd-l2-coherence-and-fence-cost
  - fast-math-intrinsics-activations
  - graph-capturable-device-side-params
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Clear-own-state rule: 0.26% local cost, scored 2.322 vs the borderline a153cf34 at 2.329;
      hj ledger keeps (cluster-scope fences, per-expert readiness, releasing MoE CTAs before the
      barrier) +0.3-0.9% each on H200"
  - project: q4x
    status: default
    date: 2026-12-04
    result: Enables dual-GPU graph replay (10.1-11.4 ms steps on 2x RTX 3090); no separate number
  - project: "other:helion / SGLang PR #44798 (studied by muse-kernel)"
    status: experimental
    date: unknown
    result: "GB300: attention 12.3 -> 10.1 us; router+pooler+top-8+quant 13.4 -> 12.7 us; MoE+finalize
      61.9 -> 55.6 us; step 1.09x"
  - project: other:megabake (studied by muse-kernel)
    status: rejected
    date: unknown
    result: Counting grid barrier 0.7 us at 60 CTAs vs 13 us for per-worker flag polling; smem weight
      preload without a producer warp -0.7% to +1.5% (off); L2 weight prefetch 8-24% slower (off);
      Llama-3.2-1B on a full H100 1,784 us/token vs 980 for CUDA graphs + PDL and 966 for Hazy's
      megakernel
  - project: other:lee101/openkernels (studied by muse-kernel)
    status: planned
    date: unknown
    result: "Epoch barrier + route-major partials: barrier-3 to end 11.5 -> ~3 us; TAILK2 M8 100.9 ->
      95.5 us, M16 126 -> 120.6 us"
lineage:
  origin: "Several independent sources. Epoch-scaled acquire/release counters: Helion's
    persistent_blocked scheduler (pytorch/helion), used in SGLang PR #44798. Epoch-flag grid
    barrier: lee101/openkernels. Counting grid barrier: the megabake repo. Replay hazards (proxy
    fence, __trap in try_wait, self-zeroing split-K): competition forum thread (jakozaur) and
    ZhimaoL's SGLang commits. q4x's static per-graph flag slots and the Muse swarm's clear-own-state
    rule are original to the project's projects."
  credit:
    - Helion team (PyTorch)
    - SGLang contributors
    - lee101
    - megabake author
    - jakozaur
    - ZhimaoL
    - the project's Muse kernel team (swarm dev3, hj lanes)
    - the project team + q4x agents
  confidence: high
  source_urls:
    - https://forums.developer.nvidia.com/t/ptxas-mysterious-warning-for-wgmma-mma-async-instruction-serialization/340610/8
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/lee101/openkernels
    - https://github.com/pytorch/helion.git
---

## What it does

Kernels that coordinate through memory (a split-K reduction that counts arriving CTAs, a persistent kernel whose
phases wait on each other, a cross-GPU handoff flag) normally need their counters and flags reset between uses. In
eager code the host can `memset` them or pass a new sequence number each call. Under CUDA graph replay neither is
free: the graph's kernel arguments are frozen, so a host-supplied sequence number cannot change, and a memset node
adds a launch. Worse, back-to-back replays mean a counter that is "reset at the end" can be read by the next replay
before the reset lands.

This page collects the designs that survive replay without host involvement, and the replay-only bugs that taught
them.

## How it works

**Epoch-scaled counters (Helion `persistent_blocked`).** Each dependency gets a readiness counter on its own 128-byte
line (no false sharing). Producers publish with `atom.add.acq_rel.gpu`; consumers poll with `ld.acquire.gpu`. The
target a consumer waits for is `epoch * expected_count`, where the epoch is a device-memory generation number bumped
once per launch. Counters only ever count up, so replays need no reset. There is no grid barrier: in SGLang PR
#44798's attention megakernel, the merge waits only on its own KV head's splits.

**Epoch-flag grid barrier (lee101).** Each CTA release-stores the current epoch into its own flag; warp 0 of each
waiter polls with `ld.acquire` until every flag reaches the epoch. The epoch never resets. lee101 also lays the
RMSNorm sum-of-squares partials out route-major so the reduction after the barrier reads contiguous memory, and
K-splits only the last W2 round of the MoE (TAILK2).

**Counting grid barrier (megabake).** Thread 0 of each CTA does `red.release.gpu.add` on one counter and spins with
`ld.acquire.gpu` until it reaches `(ordinal + 1) * workers`, where ordinal is the barrier's index in the static phase
loop. The counter is monotonic, so it never resets. This replaced per-worker flag polling.

**Static per-graph flag slots, zeroed in-graph (q4x).** For cross-GPU waits (`cuStreamWaitValue32` on mapped host
memory) q4x reserves `NUM_GRAPH_FLAGS = 2 * MAX_GRAPH_LAYERS + 8` u32 slots (`MAX_GRAPH_LAYERS = 128`, enough for
looped T=1..3 graphs plus pipeline and LM-head flags). Each graph's kernels signal a fixed value (1) into their own
slots, and the first node of the next replay is a tiny `zero_u32_buf` kernel that clears them. No sequence numbers,
so nothing in the graph needs patching per replay.

**Clear your own state after last use (Muse swarm dev3).** A self-zeroing accumulator or counter must be reset by the
same call after its last read, never assumed zero because a previous call cleaned up. This makes the entry correct on
the first call, after an aborted call, and across back-to-back replays.

**Narrow the wait (hj ledger keeps on the Muse decode layer).** Small changes accepted by the noise-gated agent
harness (median of 3 above the A/A floor, then 3 confirm runs), each +0.3-0.9% on H200:

- cluster joins emitted GPU-wide fences although the reductions exchange data only inside the cluster; cluster-scope
  fences are enough;
- the decode-32 second MoE GEMM waited on a grid-wide dependency even when its next expert's activations were ready;
  per-expert readiness flags let it start;
- the one-token MoE kept CTAs alive through a grid barrier and the output normalization, delaying the unpooler's
  weight streaming; releasing them before the barrier fixed it.

Other keeps logged in the same ledger window were not sync changes but show the scale: resident MoE readers 1.0091,
the stacked pooler m128 route swapped for pinned cuBLASLt at 20.0-20.3 us 1.0169, and alygg decode-32 / batch-1 setup
and helper-epilogue trims 1.0051 / 1.0058. The event log truncates the explanations; details live in the hj ledger.

**megabake's other measurements.** Its interval folding makes every CTA recompute small producers (norms, RoPE,
elementwise) inside its consumer's barrier interval instead of waiting at a barrier, so a SmolLM layer costs about six
barrier intervals instead of eleven. Preloading 13 stages of weights into shared memory at each barrier was neutral
(-0.7% to +1.5%) because without a decoupled producer warp, warp 0 blocks on the full TMA queue; L2 weight prefetch
was 8-24% slower. Both are built and off.

## Why it fits the hardware and the model

Under graphs and PDL a kernel boundary costs about 1 us (the Muse team measured ~1.0 us per graph node, PDL recovering
about 0.3 us; vLLM's Hopper decode post gives 0.7-1.8 us), so in-kernel sync only wins if it is cheaper than that. Release/acquire atomics to L2 are the cheapest cross-CTA primitive on Hopper and Blackwell (one L2 round trip),
and monotonic counters avoid a second round trip for the reset. Scoping matters: a `.gpu` fence costs more than a
`.cluster` one, and the hj results show that over-scoped fences are measurable at this latency. Fine-grained readiness
(per KV head, per expert) pays when the producer finishes unevenly, which MoE routing guarantees.

## Results

| source | hardware | measured |
|---|---|---|
| megabake | H200 MIG 60 SMs | counting barrier 0.7 us at 60 CTAs vs 13 us per barrier for per-worker flag polling; smem weight preload -0.7% to +1.5%; L2 prefetch 8-24% slower |
| megabake (external run) | H100 | Llama-3.2-1B decode: megabake 1,784 us/token, CUDA graphs + PDL 980, Hazy megakernel 966 |
| Helion / SGLang #44798 | GB300 | attention 12.3 -> 10.1 us; router+pooler+top-8+quant 13.4 -> 12.7 us; MoE+finalize 61.9 -> 55.6 us; step 1.09x |
| lee101 | H200 | barrier 3 -> end 11.5 -> ~3 us with route-major partials; TAILK2 M8 100.9 -> 95.5 us, M16 126 -> 120.6 us |
| Muse swarm dev3 | H200 | clear-own-state: 0.26% local cost, 2.322 (c1add114) vs 2.329 for the borderline entry |
| hj ledger | H200 | 1.0044 (cluster-scope fences), 1.0051 (per-expert readiness), 1.0040 (release CTAs before barrier); 1.0091 resident readers, 1.0169 pinned cuBLASLt route |
| q4x | 2x RTX 3090 | enabler for dual-GPU graphs at 10.1-11.4 ms steps |

## Tradeoffs and pitfalls

- **Missing `fence.proxy.async.shared::cta` before a consumer's ring-empty arrive** caused 1-19% replay failures in
  a Gluon kernel (guild t/42). Generic-proxy writes to shared memory must be fenced before the async proxy (TMA) reuses
  the slot. The Muse entry did not need it at the time and lists it as insurance.
- **A `__trap` inside a `try_wait` loop in a function containing wgmma** triggers ptxas warning C7512 and serializes
  the wgmma pipeline (keeps `DEPBAR 0x2`). Put the failure path in a `noinline` `spin_fail()` function instead.
- **Split-K `red.add` into a self-zeroing workspace failed 1 in 10-20k replays** (guild t/42). It must survive
  back-to-back replays: reset after last use within the same call, or use epoch targets.
- **Hazy's megakernel counters are zeroed by the host each forward** (`generators.py:188`), so its design is not
  replay-safe as shipped; graph replay would need a memset node or epoch targets.
- **A counting barrier that receives the wrong number of arrivals deadlocks much later**, not at the bug (quoted
  from Cohere's megakernel post, Sep 2026, in the X Digest research notes). Write arrival counts down as invariants
  and test them.
- **Fused-glue counters lose to tuned GEMMs.** SGLang PR #44798 removed its o-proj and MoE-tail megakernels because
  they lost to stock kernels; fuse glue, not GEMMs.
- Collected in the same 2026-11-01 sweep, a numerics hazard that shows up as a replay-check failure: `tanh.approx`
  SiLU missed 0.1-25% of bf16 values for negative inputs; the Muse entry uses FP32 `__expf` SiLU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [PTXAS: mysterious warning for wgmma.mma_async instruction serialization](<https://forums.developer.nvidia.com/t/ptxas-mysterious-warning-for-wgmma-mma-async-instruction-serialization/340610/8>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [pytorch/helion](<https://github.com/pytorch/helion.git>)

## Related techniques

- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<../multi-gpu/symmetric-memory-epoch-flag-barriers.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Mirage MPK persistent kernel runtime: event counters and data-as-flag](<./mirage-mpk-persistent-runtime.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Dependency-edge and sync-primitive cost microbenchmarks](<../methodology/sync-primitive-edge-cost-microbenchmarks.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)
- [Fast-math intrinsics for sigmoid, SiLU and normalizers (and when to avoid them)](<../numerics/fast-math-intrinsics-activations.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<./graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
