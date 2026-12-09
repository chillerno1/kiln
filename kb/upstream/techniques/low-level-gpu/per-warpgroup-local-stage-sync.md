---
id: per-warpgroup-local-stage-sync
name: Per-warpgroup stage sync with named barriers (WG_LOCAL)
category: low-level-gpu
secondary_categories:
  - attention-kernels
summary: When each warpgroup of an attention CTA serves its own KV head, let it copy only its own
  head's K/V and keep its own page-table ring, so a 128-thread named barrier replaces the CTA-wide
  stage barrier; vjeux's kernels go further and also sync the consumer warpgroups separately and
  move the V^T fence to just before the PV wgmma.
hardware:
  - H200 (sm_90a)
hardware_features:
  - named barriers (bar.sync id, 128)
  - BAR.SYNC 0 (__syncthreads)
  - fence.proxy.async (generic -> async proxy for wgmma shared operands)
  - cp.async
model_features:
  - GQA with one KV head per consumer warpgroup
  - paged FP8 KV cache
models:
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - two-warpgroups-per-kv-head-alternate-stages
  - separate-k-v-stage-barriers
  - paged-kv-page-table-ring-lookahead
  - warp-specialized-attention-producer
  - mbarrier-ring-protocol
  - opaque-pins-and-warp-uniform-indices
  - fp8-v-transpose-for-pv-wgmma
  - split-kv-multi-query-verify-attention
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "global switch judge-like 1.7595 -> 1.7688 (+0.53%, killed under the 1% bar): v1 full +2.9%,
      v16 full +1.9%, v16 sliding +2.6%, v32 full -0.7%; per shape +0.4% score (attention board
      1.8206, job fd7b6f42)"
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "turning each off on H200 (30 reps): WGDEC verify 16 full 99.98 -> 105.90 us, verify 32 full
      184.69 -> 193.22 us; LATESYNC 98.85 -> 101.76 / 183.73 -> 187.98 us; NOSYNC0 99.63 -> 100.94 /
      184.40 -> 186.08 us; PVW1 neutral"
lineage:
  origin: FA_WG_LOCAL is original to the project's SASS GEMM session (stall sampling on the Muse
    attention verify kernel, 2026-10-23); the per-head consumer sync, late V^T fence and no
    tile-start barrier are vjeux's (okc-2026)
  credit:
    - SASS GEMM agent (the project's sass-gemm session)
    - Muse Dev 3 (per-shape shipping)
    - Muse Dev 1 (split-KV merge in the same receipt)
    - vjeux
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

In the Muse H200 verify attention each CTA serves two KV heads, one per consumer warpgroup. The original loop copied a
stage of K/V for both heads cooperatively with all threads and then hit `__syncthreads` (`BAR.SYNC 0`) at the top of
every stage, so each warpgroup waited for the other's copy as well as its own. Since a warpgroup only reads its own
head's columns, the two halves of the CTA do not need to synchronize at all. WG_LOCAL makes each warpgroup load its own
head's K/V and maintain its own page-table ring, and replaces the CTA barrier with a named barrier over that
warpgroup's 128 threads.

## How it works

`FA_WG_LOCAL` (branch `sass-gemm/wglocal`, [revision omitted], default off):

- Each warpgroup issues the `cp.async` copies for its own KV head's K and V columns only, instead of all 256 threads
  copying both heads.
- Each warpgroup keeps its own page-table index ring (the paged-KV block ids it is about to read), so it never reads
  ring entries written by the other warpgroup.
- The stage-top `__syncthreads` becomes `bar.sync id, 128` with a per-warpgroup barrier id. No `BAR.SYNC 0` is left in
  the loop, and the static loop is about 100 instructions shorter.

vjeux's v298 attention (read from his okc-2026 code) applies the same idea on the consumer side of a producer/consumer
kernel, with more steps:

- `OKC_WGDEC`: in q_len 8 producer mode the two consumer warpgroups (one per head) synchronize separately
  (`wgsync(hk)`) instead of with a CTA-level `csync`.
- `OKC_LATESYNC` / `OKC_LATESYNCN`: the V^T proxy fence (`fence.proxy.async`) and warpgroup barrier move from right
  after the V transpose to just before the PV wgmma issue, so each warp runs its exponentials without waiting for the
  other warps' V^T stores.
- `OKC_NOSYNC0`: no warpgroup barrier at the start of each tile in the flat q_len 8 FP8 PV path.
- `OKC_PVW1`: wait for the previous PV wgmma before the V transpose to free its registers (neutral).

## Why it fits the hardware and the model

The kernel is issue-bound on long shapes (verify 32 full) and synchronization-latency-bound on short ones (verify 1,
verify 16), where a CTA runs only a few stages and the barrier wait is a large share of each stage. A named barrier
over 128 threads lets one warpgroup run ahead while the other is still copying, which hides latency on short shapes.
GQA with one head per warpgroup is what makes the split legal: no data crosses between the warpgroups. On v32 full the
two warpgroups no longer share copy work, each issues more load instructions, and the kernel was already issue-bound,
so it lost slightly there; that is why it shipped per shape.

## Results

All on H200 in the Muse attention board's judge-like harness (paired A/B, alternating rounds).

| Change | Conditions | Result |
|---|---|---|
| `FA_WG_LOCAL` global switch, against 87c39ea | two rounds alternating, 12 scored shapes | 1.7595 -> 1.7688 (+0.53%); v1 full 1.376/1.373 -> 1.418/1.409 (+2.9%), v16 full +1.9%, v16 sliding +2.6%, v32 full 1.493 -> 1.481/1.483 (-0.7%); killed as a global switch (bar was 1%) |
| `FA_WG_LOCAL` per shape (B*hp <= 16), Dev 3 | attention board | +0.4% score; in the receipt bundle with Dev 1's split-KV merge: board 1.8206x (job fd7b6f42, 16/16 tests, CI [1.793, 1.854]), +2.39% over the prior receipt; the Mechanism Lab handoff notes that per-change attribution inside that bundle, and its binding to the exact submitted source, are unverified |
| `OKC_WGDEC=0` (shared consumer barrier) | 30 reps | verify 16 full 99.98 -> 105.90 us (x0.944), verify 32 full 184.69 -> 193.22 us (x0.956) |
| `OKC_LATESYNC=0` (fence right after the transpose) | 30 reps | verify 16 full 98.85 -> 101.76 us (x0.973), verify 32 full 183.73 -> 187.98 us (x0.978) |
| `OKC_NOSYNC0=0` (tile-start barrier back) | 30 reps | verify 16 full 99.63 -> 100.94 us (x0.988), verify 32 full 184.40 -> 186.08 us (x0.993) |
| `OKC_PVW1=0` | | neutral |

## Tradeoffs and pitfalls

- Barrier stall share is not time on an issue-bound kernel. The CTA barrier was the top stall site at about 7% of
  samples, yet removing it gave +0.53% overall. Stall samples tell where warps wait, not what would run faster if they
  did not.
- Splitting copy ownership per warpgroup increases per-warpgroup load instructions; on long shapes that costs more
  than the barrier saved. Select per shape.
- Moving the V^T `fence.proxy.async` later is legal only if nothing reads V^T through the async proxy before it; the
  fence must still precede the PV wgmma that consumes it. A related idea, folding the stmatrix fence into the next
  stage's `cp.async` fence, is legal under the PTX rules but needs V^T built one stage ahead, which Dev 3 had already
  measured slower (304.7 -> 328.2 us); not built.
- With per-warpgroup page-table rings, each ring must be refilled and indexed independently; sharing one ring brings
  the CTA barrier back.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<../attention-kernels/two-warpgroups-per-kv-head-alternate-stages.md>)
- [Separate K and V readiness barriers per stage](<../attention-kernels/separate-k-v-stage-barriers.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<../attention-kernels/paged-kv-page-table-ring-lookahead.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [FP8 V transpose for the PV wgmma](<../attention-kernels/fp8-v-transpose-for-pv-wgmma.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)

<!-- END GENERATED REFERENCES -->
