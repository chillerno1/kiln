---
id: separate-k-v-stage-barriers
name: Separate K and V readiness barriers per stage
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Give the K and V halves of each pipeline stage their own cp.async commit group or mbarrier
  so QK^T and softmax can start when K lands and V is waited for only before PV (or freed
  independently afterwards); on the Muse H200 FP8 verify kernel every form of this lost 0.4-14%
  because the extra barrier, fence and rendezvous cost more than the overlap it bought.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async commit groups / wait_group
  - mbarrier per stage
  - named-barrier rendezvous
  - fence.proxy.async
model_features:
  - page size 1 paged FP8 E4M3 KV cache
  - full-layer verify (B16/B32, q_len 8, 80K context)
  - V transpose for FP8 PV wgmma
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention board)
bottleneck: latency/launch
related:
  - attention-kv-pipeline-stage-tuning
  - mbarrier-ring-protocol
  - early-smem-stage-release
  - warp-specialized-attention-producer
  - fp8-v-transpose-for-pv-wgmma
  - paged-kv-page-table-ring-lookahead
  - query-in-registers-mma-fragments
  - verify-attention-negative-results
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "B32 full verify (case 11): 212.0 -> 223.6 us, -5.33% (95% CI -5.55 to -5.09%), both orders"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: late split 247.056 -> 282.405 us (+14.3%), early split 246.416 -> 278.984 us (+13.2%) vs frozen
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "future page indices in their own commit epoch: 213.6 -> 214.4 us, -0.37%"
  - project: muse-kernel
    status: rejected
    date: 2026-10-27
    result: OKC_KVSPLIT 0.990 / 0.990; separate K-consumed / V-consumed barriers 0.9895 / 0.9963
lineage:
  origin: "Separate K and V copy groups appear in public kernels: gau-nernst's (Thien Tran's)
    FA-on-RTX-5090 write-up lists separate K/V cp.async groups next to register-resident Q, and
    cuDNN's prefill_d256 kernel uses separate K/V rings. The Muse variants on the H200 verify kernel
    (split commit groups, epochs, two mbarriers per stage, consumed barriers) were the team's own
    experiments; no record names an outside source for them."
  credit:
    - Codex Muse agents (attention-clean-native lineage)
    - Muse attn-prof team (OKC_KVSPLIT)
    - vjeux-base swarm agents (attempt052948)
    - gau-nernst / Thien Tran (published pattern)
  confidence: medium
  source_urls:
    - https://gau-nernst.github.io/fa-5090/
---

## What it does

A flash-attention main loop consumes each key tile twice: K for S = QK^T, then V for O += PV. When K and V of a
stage share one copy group or one "full" barrier, consumers cannot start QK^T until the V bytes have also arrived,
and producers cannot refill the K half until PV has also finished. Splitting readiness gives each half its own
signal: wait for K, run QK^T and the softmax while V is still in flight, wait for V only before the V transpose or
PV. The mirror form gives K and V separate "consumed" barriers so the K half of a stage can be refilled as soon as
QK^T is done.

On the Muse verify kernel this never paid. The page records the variants and why they lost, since the idea is
natural to try in any pipelined attention kernel.

## How it works

Four forms were built on the H200 FP8 verify kernel (page-size-1 FP8 KV, 64-key tiles, warp-specialized producers,
FP8 PV through a V transpose):

1. **Split commit groups (b32-kv-readiness-split).** Each raw-stage call commits K first as its own group, then
   leaves V and the future page-index copy for the existing caller commit; empty calls also commit an empty K
   epoch. Consumers do `cp.async.wait_group 5` plus the original visibility rendezvous before QK^T, and
   `wait_group 6` plus an added fence and a 256-writer rendezvous before the raw-V transpose, while QK^T is still
   pending. A CPU proof covered copy ages, future-index readiness, buffer lifetimes, and at most 7 pending groups /
   18 copy instructions per index-owning thread.
2. **Early vs late split diagnostic.** The same split groups in two orders, to measure whether V arrival time
   matters at all.
3. **Future-index epoch.** K/V stay together, but the page-index metadata for four stages ahead gets its own commit
   epoch, since it is not needed until the next iteration; one extra commit per stage and three initial empty
   commits.
4. **Two mbarriers per stage (`OKC_KVSPLIT`, vjeux v298 base).** Producers copy a tile's K first with its own
   barrier, then V; consumers start QK^T on K and wait for V only at the V^T transpose. A later variant
   (attempt052948) moved the V transpose per head and gave K and V separate consumed barriers.

## Why it fits the hardware and the model

The overlap only helps if consumers actually stall on V arrival after K has landed. The measurements say they did
not stall much. A likely reason (inferred, not measured directly): K and V rows of a page-size-1 token are copied by
the same producer threads back to back, so they land close together, and the consumer's time per tile is dominated
by softmax and issue rather than data waits. ncu of the vjeux v298 verify kernel on the same case 11 shape
(`work/attn-muse/TMAPG.md`) put consumer mbarrier waits at ~14% of samples. The split then only adds what it
costs: more commit groups and waits per thread, a fence, an extra rendezvous across 256 writers, and more barrier
traffic on SM sub-partitions shared with consumers. With two CTAs per SM and a tight register budget there was no
idle issue slack to absorb that.

The idea is more promising where V arrives much later than K (separate TMA loads for K and V of a large tile, as in
cuDNN's prefill kernel with separate rings) or where the K half of shared memory is the binding resource.

## Results

All on H200, Muse full-layer verify at 80K context, paired timing with order balancing:

| variant | shape | control -> candidate | change |
|---|---|---|---|
| split K / V commit groups | B32 (case 11), 48 pairs | 212.0 -> 223.6 us | -5.33% (CI -5.55 to -5.09%) |
| late split diagnostic | case 11 | 247.056 -> 282.405 us | +14.3% slower |
| early split diagnostic | case 11 | 246.416 -> 278.984 us | +13.2% slower |
| future-index epoch only | B32 (case 11), 48 pairs | 213.6 -> 214.4 us | -0.37% (CI -0.50 to -0.18%) |
| `OKC_KVSPLIT` two mbarriers | verify full | | 0.990 / 0.990 |
| head-staggered V transpose | B32 / B16 | | 0.988269 / 0.972200 |
| plus separate K- / V-consumed barriers | B32 / B16 | | 0.989513 / 0.996335 |

Early versus late split differed by 1.26% (CI 0.82-1.75%), below the 1.346% signal bar set by the frozen build's
repeat variation, so even the diagnostic gave no usable overlap signal. The attn-prof note at 23:58 closed the
family: "Starting QK^T on K alone doesn't help; the extra barrier costs."

## Tradeoffs and pitfalls

- Every split adds per-thread commit/wait work and at least one barrier per stage. Count those instructions against
  the consumer stall time you expect to remove; here the stall did not exist.
- Splitting groups changes the meaning of `wait_group N` for every other copy in flight (page indices, future
  stages). The team needed a CPU epoch proof for each candidate; an off-by-one silently reads stale data, as in the
  page-table ring depth trap.
- Empty stages must still commit empty epochs so group counts stay aligned across threads.
- A positive confidence interval alone is not a signal: the diagnostic's 1.26% early-vs-late gap was within twice
  the control's repeat noise.
- The large split-group loss did not identify which cost dominated (duplicate address work, extra barriers, group
  service, resources); the team closed the family rather than tune it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Writing Speed-of-Light Flash Attention for 5090 in CUDA C++](<https://gau-nernst.github.io/fa-5090/>)

## Related techniques

- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<../gemm-gemv/early-smem-stage-release.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [FP8 V transpose for the PV wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)

<!-- END GENERATED REFERENCES -->
