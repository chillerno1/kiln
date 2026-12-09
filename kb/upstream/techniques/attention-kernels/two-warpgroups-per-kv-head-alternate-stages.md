---
id: two-warpgroups-per-kv-head-alternate-stages
name: Two warpgroups per KV head on alternate key stages (two dependency chains)
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - methodology
summary: For one long request where the grid is one CTA per SM, give each KV head two warpgroups
  that take the even and odd 64-key stages with their own copy rings and combine their halves
  through a shared-memory exchange, doubling the independent QK -> softmax -> PV chains per SM; it
  bought 1.23x on the loop, not 2x, because the loop turned out to be issue-bound.
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma warpgroups
  - 512-thread CTAs
  - cp.async copy rings per warpgroup
  - shared-memory register exchange
model_features:
  - full-attention layers
  - GQA head pairs
  - speculative verify with q_len 8 at batch 1
models:
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - fa3-intra-warpgroup-pipelining-pingpong
  - split-partial-layout
  - split-kv-split-count-policy
  - attention-cta-decomposition-variants
  - attention-kv-pipeline-stage-tuning
  - decode-attention-instruction-diet
  - opaque-pins-and-warp-uniform-indices
  - ncu-executed-instruction-census
  - shared-memory-bank-conflict-avoidance
  - cooperative-finalize-grid-barrier
  - instruction-cache-hot-code-budget
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200 v1 full verify: loop 11.27 -> 9.15 us (1.23x, model predicted ~2x); judge_like 19.65 /
      19.88 -> 18.17 / 18.22 us with S=2 (-1.57 us)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "12 KH micro-schedule variants flat or slower: S3 ring -1.78%, early gate -1.45%, single
      merge batch -0.94%, first V band -0.97%, ...; only eight-warp completion +0.42% on its
      selected case, mixed over all 12"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: "warp- or head-local batch-1 full pipelines, first-tile peeling, native cooperative grid
      barrier: paired whole-call ratios below 1 (grid barrier 0.982)"
lineage:
  origin: "Original to the Muse team: Dev 3 built it from Dev 6's latency-chain model on 2026-10-23.
    The general idea of overlapping two softmax/MMA chains per SM is the same family as
    FlashAttention-3's ping-pong warpgroup scheduling, but KH splits one head's key stages between
    two warpgroups instead of interleaving two query tiles."
  credit:
    - Muse team Dev 3 (Claude, built and measured)
    - Muse team Dev 6 (chain model)
    - Muse Codex dev agents (KH variants)
    - Muse vjeux-base swarm agents (local-pipeline attempts)
  confidence: high
  source_urls: []
---

## What it does

On the Muse attention board (H200, the Open Kernel Challenge), "v1 full" is speculative verify (q_len 8) at batch 1
on a full-attention layer with a long context. The kernel splits that one request into 128 or more KV splits, one
CTA per SM, and each CTA's two warpgroups (one per KV head of a head pair) walk their split's 64-key stages. Each
stage is a dependent chain: QK^T wgmma, softmax, PV wgmma. With one CTA per SM there are only two such chains on
each SM, and Dev 3's trace said the chain, not memory, set the loop time. FA_PHASES on v1 full (cold L2, block 0,
10 stages) put wait+sync at 1.25K of 20.4K cycles, softmax at 9.1K, QK plus transpose at 3.4K and load issue at
3.4K, so deeper cp.async rings (S = 4-6) were dropped without being built.

KH (attempt C) doubles the chains. The CTA has 512 threads: each KV head gets two warpgroups, one taking the even
stages and one the odd stages, each with its own copy ring. At the end the two halves of each head's online-softmax
state are combined through shared memory, and the CTA publishes one partial as before.

## How it works

1. **Own instantiation.** KH is a separate kernel build ("launch case 7"), chosen when ns >= 128 splits and the grid
   fits in one wave. The other instantiations stay opcode-identical to the parent, so the extra code cannot slow
   them down ([instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>)).
2. **Stage assignment.** For each KV head, warpgroup A processes stages 0, 2, 4, ... and warpgroup B stages
   1, 3, 5, ... of the CTA's split. Each warpgroup keeps its own K/V ring of S slots (S = 2 or 3) and its own
   running max, sum and O accumulator. The two warpgroups never synchronize inside the loop.
3. **Combine.** After the loop the odd-stage warpgroup writes its (m, l, O) to shared memory in a
   `[value][thread]` layout, and the even-stage warpgroup reads it into registers and merges with the usual
   rescale: `m = max(mA, mB)`, `l = lA*exp(mA-m) + lB*exp(mB-m)`, `O = OA*exp(mA-m) + OB*exp(mB-m)`.
4. **Merge.** The cross-split merge loads with 8 warps (16 were slower). With S = 2, each warpgroup issues half as many
   prologue rows.

A later Codex variant fused the KH half exchange with partial publication, writing the combined row straight into
the global 72-float partial rows (+2.32-2.86% on case 7; see [split-partial-layout](<./split-partial-layout.md>)).

## Why it fits the hardware and the model

The design rests on a latency model. If a stage is a pure dependency chain of latency L, one chain per warpgroup
leaves the SM idle most of the time, and two independent chains per head should overlap almost perfectly: Dev 6
predicted the loop going from 11.4 to ~6 us. The measurement corrected the model. Per-warp stage time rose from
2,040 to 3,240 cycles when the chains doubled. Solving `2,040 = L + I` (one chain) and `3,240 = 2I` (two chains
sharing issue slots) gives an issue time I of ~1,620 cycles and a latency L of only ~420 cycles. So the v1 full loop
is issue-bound, at about 45% of the practical issue rate (364 warp-instructions per stage x 8 warps over 4
schedulers). More chains only hide the ~420-cycle latency part. The levers that remain are fewer instructions per
key (the SASS instruction diet) or better IPC.

Raising chains per SM through more splits instead (FA_NS = 256, two CTAs per SM with the unchanged kernel) was
neutral: 19.55 -> 19.60 us. Each extra CTA repeats the prologue and the partial store, and the SM is still
issue-bound.

## Results

All H200, v1 full verify.

| Measurement | Base | KH |
|---|---|---|
| loop time (FA_TRACE median of 9 cold replays, S = 3) | 11.27 us | 9.15 us (1.23x in the ledger; RESEARCH.md calls the stage-time ratio 1.26x; Dev 6's model predicted ~6 us, about 2x) |
| per-warp stage time | 2,040 cycles | 3,240 cycles |
| norms / dump+exchange / merge | n/a | +0.45 / +0.45 / +0.6 us (merge 2.4 vs 1.8 us, cause not found) |
| judge_like, muse-attn, S = 3 | 19.65 / 19.88 us | 18.93 / 18.90 us |
| judge_like, muse-attn, S = 2 | 19.65 / 19.88 us | 18.17 / 18.22 us (-1.57 us, under the 2 us kill line Dev 3 had set, but kept and shipped in [revision omitted]) |
| FA_NS = 256 instead (2 CTAs/SM, no KH) | 19.55 us | 19.60 us |

Codex KH micro-schedule variants, each correct and each measured with paired same-entry timing (case 7):

| Variant | Effect |
|---|---|
| S3 raw ring per key half (vs S2) | -1.78% |
| early owned-gate load | -1.45% |
| first V band scheduling | -0.97% |
| single complete merge batch | -0.94% |
| narrow the final publication join to actual writers | -0.73% |
| CTA-shared metadata pairs | -0.70% |
| collective shared head-pair ingress | -0.37% |
| skip the dead initial O rescale | -0.2% |
| warp-owned merge weights | -0.1% |
| native vector exchange | 0 |
| async 8-byte index copies | +0.1% |
| let the 8 idle warps exit early (eight-warp completion) | +0.42% on its case, mixed over all 12 |

The vjeux-base swarm also tried removing CTA joins at batch 1 with warp- or head-local pipelines, peeling the first
tile (with its PCHK check), and a native cooperative grid barrier. All had paired whole-call ratios below 1. The
grid barrier reached 0.982: its warm-latency gain did not transfer to the cold call.

## Tradeoffs and pitfalls

- **Check whether the loop is latency-bound before adding chains.** The two-chain solve above is a cheap way to
  separate issue from latency: run one chain and two chains and solve for I and L.
- **512 threads per CTA** means one CTA per SM and a tight register budget. KH only makes sense when the grid is one
  wave anyway (one long request with ns >= 128).
- **The exchange costs something.** Norms, dump/exchange and merge each grew by about 0.45-0.6 us and ate part of
  the 2.1 us loop gain.
- **The dump is bank-conflicted.** With a row stride of 66 floats, lane (r, c) hits bank 2r + 4c, which costs ~0.5 us
  in every verify kernel ([shared-memory-bank-conflict-avoidance](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)).
- **At batch 1 the chain is latency- and cold-code-bound.** Adding stages, barriers or ownership changes moved
  latency around instead of removing it, which is why nearly every KH micro-variant lost. Local pipelines added
  page-index and address work, and first-tile peeling duplicated code into a cold instruction cache.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<../low-level-gpu/opaque-pins-and-warp-uniform-indices.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)

<!-- END GENERATED REFERENCES -->
