---
id: attention-kv-pipeline-stage-tuning
name: KV copy pipeline depth and issue order in attention kernels
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Tune the cp.async K/V stage count per kernel against the shared-memory cliff where one more
  stage drops residency from 2 CTAs/SM to 1, issue each tile's QK^T wgmma before the refill copies,
  start K/V copies as soon as page indices land, and do not expect L2 prefetch or early slot
  recycling to add lookahead once bytes in flight already exceed Little's law.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async groups (cp.async.wait_group)
  - async wgmma
  - 228 KB shared memory per SM (233, 472 B usable for 2 CTAs)
  - prefetch.global.L2
  - cp.async.bulk.prefetch.L2
model_features:
  - FP8 E4M3 paged KV with page size 1 (one 128 B row per key per KV head)
  - head dim 64
  - verify q_len 8 and decode q_len 1
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: memory bandwidth
related:
  - cp-async-weight-staging-bytes-in-flight
  - separate-k-v-stage-barriers
  - early-smem-stage-release
  - paged-kv-page-table-ring-lookahead
  - attention-prologue-load-hoisting
  - attention-cta-decomposition-variants
  - device-dependent-attention-tile-shapes
  - launch-bounds-register-cap-occupancy
  - load-cache-path-qualifiers
  - sass-resource-build-gate
  - cooperative-finalize-grid-barrier
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "ST8F 5-6: 0.77-0.80 speed factor (occupancy cliff), 2: 0.96-0.97, 3: neutral; ST1F 3 vs 6:
      b16 full 93 -> 91.5 us"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "S4 for batched full verify: verify32 full 252.05 -> 245.05 us; replication 2.82-3.11% faster"
  - project: muse-kernel
    status: experimental
    date: 2026-10-26
    result: "stage pairs: +1.37% (CI 1.17-1.58%) selected; straight-line form killed for a stack frame"
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: coalesced early refill case 11 270.51 vs 240.03 us (-12.7%); post-QK refill 0.966
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: d32 full 186.7 -> 233.8 us, d16 105.7 -> 113.3, v32 304.7 -> 323.7 (all slower)
lineage:
  origin: Stage-count tuning against the occupancy cliff and the QKFIRST/IDXFIRST issue order are
    vjeux's (okc-2026 v298; flag comments record his measurements). The S4 verify ring, stage pairs
    and the early-recycle and L2-prefetch experiments are original to the project's Muse kernel
    team; the L2 prefetch idea came from the team's research_literature.md, and FlashMLA's L2::256B
    load hints were the cited precedent.
  credit:
    - vjeux (Christopher Chedeau, okc-2026)
    - the project's Muse kernel team (Codex Dev 4 / Dev 5, Claude Dev 3)
    - DeepSeek FlashMLA (L2 hint precedent)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV attention over a paged FP8 KV cache streams K and V through a ring of shared-memory stages filled by
`cp.async`. Each stage holds 64 keys: 64 x 128 B of K plus 64 x 128 B of V for a KV-head pair (16 KiB), plus 512 B
of page indices. The ring depth sets how many bytes are in flight per SM, and the order in which a thread issues its
refill copies and its MMA sets how much of the copy issue cost hides behind the tensor core. On the Muse attention
board (H200) the team and vjeux tuned both. The rules that came out:

- Pick the deepest ring that still fits 2 CTAs/SM; one more stage than that drops to 1 CTA/SM and loses 20%+.
- At 2 CTAs x 3-4 stages the kernel already has more bytes in flight than Little's law needs, so deeper lookahead
  (L2 prefetch, early slot recycling) does not help and usually hurts.
- Issue the tile's QK^T wgmma before the copies that refill the previous stage (QKFIRST), and start K/V copies as soon
  as page indices land (IDXFIRST).

## How it works

**Ring and wait.** The loop for tile i waits `cp.async.wait_group<S-2>` (so tile i's group is complete), runs a CTA
barrier, computes, and enqueues the copies for tile i + S - 1 into the slot tile i - 1 used. S stages give S - 1
stages of lookahead.

**The smem budget (Dev 4's S4 report).** For `Cfg<8,0,1,S>` (256 threads, 2-CTA launch bounds), S3 and S4 use
84,496 and 101,392 B of dynamic shared memory plus 1,024 B static; registers are 122/112 per thread. Each stage adds
16,896 B per CTA. S5 would need 118,288 + 1,024 = 119,312 B per CTA, 238,624 B for two CTAs, above the 233,472 B an
H200 SM provides. S5 therefore drops to 1 CTA/SM, turns the 256-CTA grid into two waves, and the in-kernel residency
guard then disables the all-CTA spin merge. So S4 is the ceiling for that kernel.

**Per-kernel choices in vjeux v298.** The q_len 8 flat kernel uses 4 stages (`OKC_ST8F=4`), the q_len 1 flat kernel
3 (`OKC_ST1F=3`, "3 measured best: b16 full 93 -> 91.5 us vs 6"), the per-request kernels 3 (`OKC_STN=3`).
Bytes in flight at ST8F=4: about 2 CTAs x 4 stages x 64 keys x 256 B = 128 KB per SM, against roughly 64 KB that
Little's law asks for at H200's HBM latency and per-SM bandwidth.

**Issue order (QKFIRST, IDXFIRST).** In the per-request (non-warp-specialized) kernels, every thread both computes and
copies. v298 reorders the tile body to: stage barrier -> issue tile i's QK^T `wgmma` (async) -> issue this thread's
cp.async copies for tile i + STAGES - 1 (they refill tile i - 1's stage, which no wgmma of tile i reads) -> wait for
the wgmma -> softmax. The tensor core starts while the copy instructions issue. IDXFIRST issues K/V copies as soon as
the page indices land, not after the Q rows have also arrived.

**Stage pairs (Codex, B32 exact8 discriminator).** The B32 decode loop processes two N64 stages as a pair, interleaving
two stages' QK/softmax/PV to expose more independent work. The loop form passed; a fully straight-line form created a
stack frame and was killed at the static gate.

**Early recycling (rejected).** Coalesced early refill and early raw-row recycle free a stage's raw K slot as soon as
QK^T has consumed it, before PV finishes with V, and refill it with coalesced copies to deepen effective lookahead.
Post-QK refill moves the refill issue to right after QK.

**L2 prefetch (rejected).** After page-table entries arrive, issue `prefetch.global.L2` (or
`cp.async.bulk.prefetch.L2`) on the 128 B rows of stages several ahead of the smem ring, decoupling bytes in flight
from shared memory capacity. Later variants tried `cp.async` L2::128B hints and evict_first cache policies.

## Why it fits the hardware and the model

Page size 1 makes every key a separately gathered 128 B row, so the copy side is many small cp.async ops, not a few
TMA boxes; issue slots for copies compete with the math warps in non-specialized kernels, which is why issue order
matters. H200's 228 KB per SM and the kernel's 16,896 B per stage per CTA (about 34 KB per stage per SM at 2 CTAs) put the
2-CTA cliff exactly between S4 and S5.
Once 2 CTAs x S stages exceed the latency-bandwidth product, the remaining gap between full and compute-only timing
(48 us on verify32 full) is an overlap penalty between copies and compute, not missing bytes in flight. Deeper
lookahead then only adds traffic that competes with the real gathers.

## Results

| change | conditions | result | verdict |
|---|---|---|---|
| ST8F 5 or 6 | q_len 8 flat, H200 | 0.77-0.80 speed factor (occupancy cliff) | rejected |
| ST8F 2 | same | 0.96-0.97 | rejected |
| ST8F 3 vs 4 | same | neutral | 4 kept |
| ST1F 3 vs 6 | q_len 1 flat, b16 full | 93 -> 91.5 us | 3 kept (vjeux) |
| team b1 STAGES 3 -> 5 | earlier own kernel | flat at d1 full, +13.5% at v1 full | shape-specific |
| S4 vs S3 (Dev 4) | verify32 full, H200 | 252.05 -> 245.05 us; Dev 5 replication 2.82-3.11% faster; passed graph and stock gates | default for batch x KV-head-pairs > 16 on full layers |
| unpaired S4 two-head producer (Codex) | B32 | -7.6% | rejected |
| stage pairs exact8 | B32 decode | +1.37% (CI 1.17-1.58%) | selected |
| stage pairs straight-line | static | stack frame | static kill |
| coalesced early refill | case 11 verify 32 full | 270.51 vs 240.03 us (-12.7%) | rejected |
| post-QK refill | sprint screen | 0.966 | rejected |
| L2 prefetch of later stages (Dev 3) | decode/verify full | d32 186.7 -> 233.8 us (+25%), d16 105.7 -> 113.3, v32 304.7 -> 323.7 | rejected |
| cp.async L2::128B hints, evict_first | full layers | neutral or crashing (CUDA error 715) | rejected |
| QKFIRST / IDXFIRST | per-request kernels | not measured alone (vjeux default) | default |
| S4 -> S5 on the paired 512-thread kernel (bespoke native-pair-v20-s5; shared 162,848 -> 196,640 bytes, still 1 CTA/SM) | B32 verify full, local screen | 1.0141 vs 1.0269 for its unchanged parent (same control) | rejected |
| S3 -> S4 on the B16 cooperative SW128 loader (bespoke native-b16-v33-s4; dynamic shared 84,496 -> 101,392, 2 CTAs/SM kept) | B16 verify full, local screen | 1.0488 vs 1.0634 for its parent | rejected |
| three decode CTAs/SM via S2 (74,768 bytes, ns 12, 384-CTA grid) (bespoke native-decode-v35-three) | B32 decode full | static reject before timing: the 124-register parent already ran at 3.858 TB/s, so the bandwidth headroom could not repay fewer stages and more partials | static reject |
| S3 row-refill slot carried as a counter instead of `(i+S-1)%S` (row-ring FA_ROW_RING_CARRY) | v16 full, compile only | predicted 1-3 fewer integer instructions per refill; compiled +5 issue slots on the interior path and +3 on drain, page1 non-LOC registers 122 -> 128 | static kill |

## Tradeoffs and pitfalls

- Compute the smem per CTA exactly (dynamic + static) against the per-SM limit for the CTA count you need; one stage
  over the line costs residency, a second wave and, here, the spin merge.
- Bytes in flight can already be sufficient. Check Little's law before adding lookahead: the L2 prefetches added
  128 B requests that competed with the gathers and were evicted before use.
- Early slot recycling splits the stage's K and V lifetimes, which adds barriers and uncoalesces the refill; it lost
  12.7% on the heaviest case. Separate K and V readiness barriers are their own technique ([separate-k-v-stage-barriers](<./separate-k-v-stage-barriers.md>)).
- Stage counts are per kernel and per shape: the same 3 -> 5 change was flat on one case and +13.5% on another.
- A fully unrolled stage-pair loop can make ptxas allocate a stack frame; gate on zero stack.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [Separate K and V readiness barriers per stage](<./separate-k-v-stage-barriers.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<../gemm-gemv/early-smem-stage-release.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<../low-level-gpu/load-cache-path-qualifiers.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)

<!-- END GENERATED REFERENCES -->
