---
id: attention-cta-decomposition-variants
name: Verify attention CTA and warpgroup work decomposition
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: "How split-KV verify attention work is mapped onto CTAs and warpgroups on H200: paired
  splits in one 512-thread CTA sharing query preparation (a small kept win), versus two tile streams
  per CTA, fused or virtual CTAs, one KV head per warpgroup, 128-key QK, dropped producer
  warpgroups, dual-head CTAs and cross-request tile ownership, which all lost or failed register
  gates."
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma
  - cp.async producer warpgroups
  - setmaxnreg register reallocation
  - 228 KB shared memory per SM
  - CTA residency (2 CTAs/SM)
model_features:
  - GQA 8 query heads per KV head (16 q heads, 2 KV heads per GPU)
  - head dim 64
  - verify q_len 8
  - FP8 E4M3 paged KV with page size 1
  - sliding window 2048 + full layers
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - two-warpgroups-per-kv-head-alternate-stages
  - xqa-stage-split-attention
  - setmaxnreg-producer-consumer-register-split
  - sass-resource-build-gate
  - kv-head-pair-full-cache-line
  - cooperative-finalize-grid-barrier
  - attention-kv-pipeline-stage-tuning
  - verify-attention-negative-results
  - stream-k-flat-key-partition
  - dynamic-chunk-claiming-attention
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: case 11 (verify 32 full) 246.51 -> 240.10 us (2.60%, CI 2.13-2.78%); all-12 weighted factor
      1.0082, under the 1.44% guard, unresolved
  - project: muse-kernel
    status: rejected
    date: 2026-10-28
    result: S2 (two tile streams per CTA) 0.66-0.87 speed factor (0.74 at 17 splits); F2 slower
  - project: muse-kernel
    status: rejected
    date: unknown
    result: fused-pair 0.981/0.963, virtual-CTA 0.942/0.990, one-KV-head/WG 0.745/0.681, native128
      0.787/0.794, consumer-issued native64 0.864/0.898 (B32/B16)
  - project: muse-kernel
    status: rejected
    date: 2026-10-24
    result: killed at the static register gate (784 B spill stores at 128 regs; REG80 with 164-172 B
      spills) or by timing (dualhead128 1.0004)
lineage:
  origin: Mostly original experiments by the project's Muse kernel team (Codex dev agents on the
    attention-clean-native lineage, and the swarm agents working on the vjeux base). The S2/F2
    switches and their verdicts are vjeux's (okc-2026, v298 flag comments). The warp-specialized
    register budget (104-register consumers via setmaxnreg) is taken from vjeux's working kernel.
  credit:
    - the project's Muse kernel team (Codex dev agents, swarm agents)
    - vjeux (Christopher Chedeau, okc-2026)
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

A split-KV verify attention kernel has a fixed amount of work per call: for each request and KV head, Q (8 query
tokens x 8 query heads = 64 rows) against the request's keys. The design question is how that work is cut into
CTAs and, inside a CTA, into warpgroups: how many key splits, how many heads per CTA, whether a producer warpgroup
does the copies, how many consumer warpgroups do the math. On the Muse attention board (H200, 12 cases: decode and
verify, batch 1/16/32, sliding and full layers) the team tested many decompositions. One small win was kept
(paired splits sharing query preparation); everything else lost. The page collects them so the next engine starts
from the measured answers.

Speed factors below are paired ratios of baseline time over candidate time, so values under 1 mean the candidate is
slower. "B32/B16" are verify at batch 32 and 16 on full layers.

## How it works

**The baseline being decomposed.** The incumbent full-layer verify kernel (`Cfg<8,0,1,S>`) uses 256 threads per CTA
(one producer warpgroup issuing cp.async copies of 64-key K/V stages, consumer warpgroups doing QK^T wgmma, the
online softmax and PV), two CTAs per SM, a 256-CTA grid of key splits, and an all-CTA spin merge when the grid is
resident (see [cooperative-finalize-grid-barrier](<./cooperative-finalize-grid-barrier.md>)).

**Paired original splits (kept as experimental BEST).** Two adjacent key splits of the same (request, KV-head pair)
are fused into one physical 512-thread CTA. Each half is still a 256-thread logical producer/consumer with its own
raw KV ring; only the query preparation (Q RMSNorm, RoPE, FP8 quantize into shared memory) is done once for both.
The CTA count halves (128 physical CTAs on 132 SMs) while 16 logical partials per request still go to the full FP32
merge. The host checks that 132 CTAs are actually resident before allowing the spin merge, since the 128-CTA grid
must be co-resident. The private selector only routes the eligible shape (B32, L8, 16 q heads, 2 KV heads, page 1,
full layer, no RoPE variant) with 8 splits to the paired build; everything else falls back to the original S4.

**Two tile streams per CTA (vjeux S2/F2).** S2 runs two independent tile streams inside one CTA at half the split
count, one CTA per SM, to halve the merge contributors. F2 does the same for the q_len 8 flat kernel with two
streams claiming tiles per KV head.

**Fused and virtual CTAs (swarm 1856).** Fused-pair merges two 384-thread CTAs into one 640-thread CTA with four
consumer warpgroups and 128-key cache stages (each WG still computes 64 keys in FP32). Virtual-CTA fusion packs two
64-key rings into one 640-thread CTA with one register-donating 128-thread producer, then two 64-thread producer
groups.

**One KV head per warpgroup (1739), native128 (1739, 064214), consumer-issued native64 (004452), native32 (1856).**
These change the tile shape (128-key or 32-key QK) or remove the producer warpgroup so consumers issue their own
copies.

**Cross-request tile ownership, dual-head and register-split designs (Codex dev agents).** Cross-request tiles
statically partition all tiles of a batched full layer across CTAs so a long request's tiles spread over CTAs that
would otherwise idle; dualhead128 has one 128-thread CTA serve both KV heads; ws-registers is a warp-specialized
consumer104/producer32 register split via `setmaxnreg`; b32-three-dualhead uses three dual-head consumers plus one
producer; sparse head multiplex and an N32 cluster-of-4 schedule were also proposed. Each was proven on CPU (tile
and row ownership simulation), then compiled under a zero-spill, zero-stack gate before any GPU time.

## Why it fits the hardware and the model

At these sizes the kernel is bound by per-CTA serial chains (prologue, stage waits, merge) and by how many stages
are in flight per SM, not by arithmetic. On H200 the 228 KB of shared memory and the 64K-register file hold exactly
two 256-thread CTAs with 3-4 stages each. Any decomposition that drops to one CTA per SM, or halves the number of
producer or resident consumer warpgroups, loses stage service: fewer copies in flight and longer per-CTA streams.
The paired-split win is the opposite shape: it removes only duplicated work (query preparation once per pair) and
keeps every producer, ring and consumer.

With GQA 8:1 and q_len 8, one KV head's 64 query rows exactly fill one wgmma M=64, which is why packing more heads
per CTA (dual-head, sparse head multiplex) adds register pressure without saving K/V traffic that the KV-head-pair
layout does not already share (see [kv-head-pair-full-cache-line](<./kv-head-pair-full-cache-line.md>)).

## Results

| variant | conditions | result | verdict |
|---|---|---|---|
| paired original splits (sharedQ) | H200, case 11 verify 32 full, paired same-entry timing | 246.51 -> 240.10 us, 2.60% (95% CI 2.13-2.78%); replicated 2.46% (CI 1.71-3.12%) | kept as private BEST; all-12 weighted factor 1.0082 (CI +0.55..+1.18%) under the 1.44% guard, unresolved pending the layer gate |
| S2 two streams/CTA (vjeux) | per-request q8 kernels | 0.66-0.87 (0.74 at 17 splits): first tile lands 1.3 us later, per-tile compute 0.85 -> 1.7 us, merge 3.1 vs 1.8 us | rejected |
| F2 (vjeux) | q_len 8 flat, one CTA/SM | slower (one producer WG per SM limits) | rejected |
| fused-pair CTA (1856) | uniform 80K, B32/B16 | 0.981 / 0.963; with producer register fill 0.959 / 0.972 | rejected |
| virtual-CTA fusion (1856) | B32/B16 | raw indices spill (0.874); warp-broadcast fix 0.942 / 0.990 | rejected |
| one KV head per WG (1739) | B32 paired | 0.745 (original rows), 0.746 (compact 64 B rows), 0.681 (396 CTAs) | rejected |
| native128 (1739 public WST, 064214) | B32/B16 | 0.643 / 0.633 and 0.787 / 0.794 (one CTA/SM) | rejected |
| consumer-issued native64 (004452) | B32/B16, REG120/123, zero spills | 0.864 / 0.898; three-CTA REG80 variants spill 256-264 B | rejected |
| native32 (1856) | B32/B16 | 0.681 / 0.733; NCU 140M vs 70M instructions executed | rejected |
| cross-request tiles | 128 regs | 784 B spill stores, 288 B stack | static kill |
| ws-registers (consumer104/producer32) | REG80 | 164-172 B spill stores, 104/88 B stack | static kill |
| dualhead128 | 12 shapes | 1.0004 paired | killed (no gain) |
| sparse head multiplex | static | register residency failure | static kill |
| b32-three-dualhead | static | pending P/score alias | not finished |
| N32 cluster4 | critic review | V service 48 -> 336 slots/head/tile, producer depth 5 -> 9 | static reject |

## Tradeoffs and pitfalls

- Register budgets decide feasibility before timing. vjeux's working warp-specialized kernel gives consumers 104
  registers through `setmaxnreg`; the team's ws-registers attempt compiled at REG80 and spilled. Gate every
  decomposition on zero LDL/STL and zero stack before spending GPU time (see [sass-resource-build-gate](<../methodology/sass-resource-build-gate.md>)).
- One CTA per SM is fatal on this board: it halves stages in flight and disables the two-CTA overlap.
- Halving producer warpgroups or resident consumer warpgroups loses stage service even when the code is cleaner.
- More instructions for better latency hiding (native32: 2x instructions executed) does not pay.
- Fewer merge contributors (S2) is not worth a later first tile and doubled per-tile compute.
- A complete-call win does not say which part helped: the paired-split gain could not be attributed to query
  preparation alone, and the weighted all-12 board effect stayed inside the noise guard.
- Selector integration must change exactly one routing cell: the team verified all 336 CPU selector configs had
  exactly one changed cell.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<./stream-k-flat-key-partition.md>)
- [Dynamic key-chunk claiming from an atomic counter in attention](<./dynamic-chunk-claiming-attention.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
