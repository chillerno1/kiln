---
id: fixed-reference-max-atomic-split-merge
name: Split-KV merge by FP32 atomics in a fixed reference-max frame
category: attention-kernels
secondary_categories:
  - numerics
summary: When QK-norm bounds the attention logits, each KV split rescales its partial O and row sum
  from its own running max to a fixed reference exponent (2^0) and adds them into a global FP32
  workspace with vectorized red.global.add.v4.f32 spread over several workspace copies, so splits
  never exchange a max and the last-arriving CTA only normalizes; this was the merge in vjeux's v298
  kernel that the project's Muse team rebuilt on, and every alternative layout the team tried lost.
hardware:
  - H200 (sm_90a)
hardware_features:
  - red.global.add.v4.f32 (16-byte vector FP32 atomics in L2)
  - red.global.add.noftz.bf16x2
  - atom.acq_rel arrival ticket
  - cp.reduce.async.bulk.add.f32
  - ex2.approx
model_features:
  - QK-norm (RMSNorm on q and k) bounds |q.k|
  - GQA 8 query heads per KV head
  - output gate RMSNorm * sigmoid(gate) fused in the finalize
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode board)
bottleneck: latency/launch
related:
  - last-arriver-split-merge-ticket
  - cooperative-finalize-grid-barrier
  - one-round-parallel-split-merge
  - split-partial-layout
  - fused-split-merge-epilogue
  - cluster-dsmem-split-merge
  - bulk-async-reduce-split-k
  - split-kv-flash-decoding
  - reduced-precision-partials-and-attention-accumulation
  - softmax-denominator-accumulation
  - attention-output-gate-fused-epilogue
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "Part of vjeux v298 (2.630x board), the base the team rebuilt on. Alternatives all lost on
      H200 full verify: private per-CTA FP32 slots 0.956 (B32) / 0.905 (B16) speedup; padded
      72-float rows 0.995 / 0.996; one 36 KB TMA bulk reduce 0.999 / 0.998; two-request TMA merge
      full 0.960 / 0.963. Copies 8 -> 4 at batch 1: +0.6% slower."
lineage:
  origin: The fixed max is FlashDecoding++'s 'unified max value' (Ke Hong et al., MLSys 2024, arXiv
    2311.01282). The atomic-add realization with vector reds, workspace copies and a key-counting
    finalize ticket is vjeux's (Christopher Chedeau) public Open Kernel Challenge design, okc-2026.
    the project's Muse Dev 3 research had flagged FlashDecoding++ as applicable because Muse's q and
    k are RMS-normalized; vjeux shipped it first. BF16 partials with packed bf16x2 reds come from
    ZhimaoL's kernel in keell0renz's repo.
  credit:
    - Ke Hong et al. (FlashDecoding++)
    - vjeux (Christopher Chedeau)
    - ZhimaoL
    - keell0renz
    - Muse kernel team (Dev 3 research, swarm agents for the rejected layouts)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2311.01282
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

Split-KV (flash-decoding) attention gives each CTA a slice of the keys and produces a partial output O_i, row sum
l_i and row max m_i per query row. The standard merge needs the global max first (one round), then rescales every
partial by exp(m_i - M) and sums (another round), then divides. At batch 1 on Muse's 80K-context layers there are
128 or more splits per row, and each dependent L2 round trip costs about 0.55 us, so the merge chain is a real
part of a 10-15 us kernel.

If every logit is known to be below some bound, a fixed reference can replace the global max. Each split then
expresses its partial in that fixed frame and the merge is plain addition, which global atomics can do while
splits are still finishing. Muse's attention applies RMSNorm to q and k (QK-norm), so |q.k| is bounded.

## How it works

Per split CTA, per query row, after its key loop:

1. The split has run a normal online softmax: running max m, row sum l = sum exp2(s - m), and O = sum exp2(s - m) V.
2. Rescale to the reference 2^0: multiply O and l by f = `ex2(fminf(m, 126.f))` (0 if m is -inf). Now O and l are
   relative to exp2(s - 0). The clamp at 126 keeps f inside FP32's range (2^127 is the largest power of two).
3. Add O (as `red.global.add.v4.f32`, 16-byte vector reductions) and l into a per-(request, KV pair) FP32
   workspace `ws_acc` / `ws_l`. Lanes swap pairs so each lane holds 4 contiguous floats for the vector red.
4. Bump an arrival ticket with one `atom.acq_rel` that counts keys done. The CTA that completes the count is the
   finalizer: it reads the summed O and l, divides, applies RMSNorm x sigmoid(gate), stores BF16, and writes the
   workspace back to zero for the next call or graph replay.

**Workspace copies.** Same-address `red.v4.f32` serializes at about 17 ns per operation in L2. With nc > 1
copies (`_copies(n, 4 or 8)`), splits spread their atomics over nc copies and the finalizer sums them.
vjeux's own flag comment in v298 measured why: a coop finalize with 1, 2 or 4 copies was +26%, +16% and +4% slower
(same-address red serialization from 250 splits). `OKC_SC8` loads all 8 copies in one round trip; `OKC_SC1` skips the copy loop when nc == 1; `OKC_PINDIV` pins the
slice divisions above the barrier wait. In the q_len 1 path with clusters, the second key-half warps hand their
state to the first through shared memory instead of each adding to the workspace.

At q_len 8 vjeux's design also computes row sums for free: FP8 `wgmma m64n72k32` with eight extra rows of E4M3
ones in the B operand produces the l column alongside O.

The research subagent that read the public OKC repos (where this design had been copied into the TRX, MAD and
RUW repos) also listed the other measured choices in vjeux's kernel around this merge. Wins: SPEC (a seq_len
guess), LATETID (vs1 -3%), TMAPG (q1 flat -2.4%), UNR8 (-4.5%), PATCHNI (-1.5%), stmatrix (vs16 -2.5%), 3 stages
(93 -> 91.5 us) and SEGK8 (107.4 -> 103 us). Losses: W0L1 (+3 to 5 us), EXPPOLY, and PDLKV (+1 to 2.3 us in the
MAD decode layer). These are vjeux's numbers as quoted in those repos, not re-measured by the project's team.

## Why it fits the hardware and the model

The trick needs bounded logits. RMS-normalized q and k give |q.k| <= ||q|| ||k||, times the model's qk scale
(5.473, then /8), so the log2-domain logit has a per-head upper bound. Exponentials relative to a fixed reference
can underflow when the bound is loose, but in FP32 there are 126 binary orders of magnitude of room, so the
partial sums stay accurate; this would not hold for an FP16 or FP8 P, which still needs per-tile scaling inside
the split.

On H200 it pays because L2 atomics are asynchronous fire-and-forget (`red`, not `atom`) and the split's result
leaves the SM while the next work starts, so the merge collapses from several dependent rounds to one ticket
plus one finalizer read.

## Results

The fixed-reference merge is part of vjeux's v298 kernel, which scored 2.630x on the board and which the project's team
adopted as its base. The team's own earlier design (global reds plus a last-arriver finalize and lazy max) had
similar batch-1 times (d1 full 10.9 us, v1 full 14.5 us), so the merge is not where v298's lead came from; it is
the merge that every alternative failed to beat.

Alternatives tried by the team's swarm agents on the v298 base (H200, A/B speedup vs base, below 1 is slower):

| attempt | B32 / B16 full verify | why it lost |
|---|---|---|
| private per-CTA FP32 slots summed cooperatively (no atomics) | 0.956 / 0.905; with 16-thread row finalizer 0.960 / 0.912 | serial multi-copy finalizer reads and range setup outweighed the removed atomics |
| padded 72-float rows (spread row sums) | 0.995 / 0.996 | layout did not shorten the full call |
| one 36 KB `cp.reduce.async.bulk` per split | 0.999 / 0.998 | one bulk request instead of many lane REDs did not help |
| two-request TMA FP32 merge | full 0.960 / 0.963; sliding b1/b16/b32 0.972 / 0.934 / 0.924 | extra shared staging and completion |
| cooperative batch-1 finalizers (widened or redistributed, attempts 0253, 0526, 0950, 1104) | lost | fewer barriers or MUFUs did not predict a whole-call gain |
| inactive-warp finalizer arithmetic suppression (0414) | lost | the unused arithmetic overlaps active-warp loads |
| OKC_SC8 / SC1 / PINDIV off | 0.996-1.005 on verify full | within noise |
| merge copies 8 -> 4 at batch 1 | +0.6% slower | contention returns |
| BF16 normalized partials + FP32 m, l, packed `red.global.add.noftz.bf16x2` (ZhimaoL) | not built; expected <= +0.05% | partial traffic is off the critical path (padded rows and bulk reduce at 0.995-0.999 show it) |

## Tradeoffs and pitfalls

- Depends on a provable logit bound. Without QK-norm (or a known score cap) the reference can overflow or
  underflow; FlashDecoding++ falls back to recomputation when the bound is violated.
- Float atomic order is nondeterministic, so results are not bit-reproducible run to run.
- Same-address `red.v4.f32` serializes at ~17 ns per op. At v1 full, 8 MB of FP32 merge atomics get staggered by a
  ~2 us wave imbalance; the merge median is 0.96 us and rises to 1.5 us when waves are balanced, because then
  everyone hits L2 at once. Balancing waves can make the merge slower.
- v1 sliding pushes 1 MB of reds into one 32 KB copy, which takes 0.87 us to drain; spread over copies.
- The workspace is self-zeroed by the finalizer and must be clean for back-to-back graph replays.
- Lane-issued RED into one shared workspace is hard to beat; independent per-CTA slots, bulk TMA reductions and
  padded layouts all measured slower or flat.
- Merge code compiled into a kernel that never runs it still cost 1.2-1.5% on verify full (Dev 1 ledger; cluster
  merge code +6% on v32 full). Keep alternative merge paths in separate instantiations.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashDecoding++: Faster Large Language Model Inference on GPUs](<https://arxiv.org/abs/2311.01282>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<../gemm-gemv/bulk-async-reduce-split-k.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<../numerics/reduced-precision-partials-and-attention-accumulation.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<../numerics/softmax-denominator-accumulation.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)

<!-- END GENERATED REFERENCES -->
