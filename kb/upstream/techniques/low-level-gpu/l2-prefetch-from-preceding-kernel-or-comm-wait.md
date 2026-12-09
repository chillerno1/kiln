---
id: l2-prefetch-from-preceding-kernel-or-comm-wait
name: Targeted L2 prefetch issued inside a light kernel or during all-reduce waits
category: low-level-gpu
secondary_categories:
  - launch-fusion
  - offload-memory
  - multi-gpu
summary: "Pull the next GEMM's weights into L2 only while DRAM is provably idle, and issue the
  prefetch from inside a light preceding kernel (NVIDIA's TensorRT-LLM Muse chain: one
  `cp.async.bulk.prefetch.L2` slice of o_proj per attention-prep CTA, sliding layers, <= 64 rows),
  from the head of each CTA's slice before `griddepcontrol.wait` (infraax), or on a side stream only
  while a TP all-reduce waits (SGLang #47259, +3.93% on 2x RTX 5090), capped at ~24-32 MB of the 50
  MB L2. Our side-stream and in-kernel versions on H200 lost or measured below their gates every
  time."
hardware:
  - H200 (sm_90a)
  - 8x H200
  - RTX 5090 (TP2)
hardware_features:
  - cp.async.bulk.prefetch.L2 (TMA L2 prefetch)
  - prefetch.global.L2
  - 50 MB L2 (two ~25 MB halves on H200)
  - programmatic dependent launch (griddepcontrol)
  - TMA units shared between kernels on an SM
model_features:
  - sliding-window attention layers that leave HBM idle
  - static dense weights known ahead (qkv / o_proj / pooler / unpooler)
  - MoE all-reduce waits at TP8
models:
  - Muse Spark Open 816B-A42B NVFP4
  - "Qwen3.8-27B NVFP4 (SGLang #47259)"
bottleneck: memory bandwidth
related:
  - l2-weight-prefetch-into-idle-bubbles
  - pdl-weight-preload-before-wait
  - pdl-trigger-wait-placement
  - l2-prefetch-survival-microbenchmark
  - idle-dram-gap-map-knockout
  - fused-allreduce-residual-rmsnorm
  - l1-prefetch-ahead-packed-weight-rows
  - dead-end-map-of-killed-levers
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: "H200, OKC decode_layer: side-stream prefetch kernel -2 to -15%; prefetch from inside
      sliding attention 2.6-5.1 us slower; K/V L2 hints at v32s 2.1-3.0 us slower; QKV-tail 12 MiB
      o_proj prefetch +0.04% / -0.65% d1; S8 pooler prefetch (ceiling 4.2%) tried from O and from
      separate CTAs and rejected; one exception, a 6 MiB evict_last unpooler prefetch in a low-DRAM
      tail, +0.557% d1"
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: "8x H200 TP8 Muse serving: fixed 16 MiB next-QKV prefetch during the all-reduce wait saved
      2.128 / 1.552 us per chain at M16 / M32 in a micro (below the 2.5 us bar); matched serving
      walls +2.25% / -0.06% / -0.71% / +0.31% at 1 / 4 / 16 / 32 users (slower at 1 and 32),
      excluded"
  - project: other:sglang
    status: experimental
    date: 2026-10-29
    result: "Qwen3.8-27B NVFP4 + DFlash, TP2 on RTX 5090: mean +3.93% output tok/s over 12 configs (c1
      +3.3% to +5.2%, c4 +3.0% to +5.8%, one -1.8% cell), token sequences identical"
lineage:
  origin: "Three external designs: NVIDIA TensorRT-LLM PRs #20625 / #20844 (Muse Spark decode chain,
    kernels/batch_dense_gemms/chain.py: o_proj L2 prefetch inside the attention prep kernel; TRT-LLM
    main's llama4 min-latency GEMV prefetches its weight share before the grid-dependency wait);
    infraax's OKC repo (light prefetch.global.L2 of the first <= 64 KB of each CTA's weight slice
    before griddepcontrol.wait); SGLang PR #47259 and StargazerX0's SpecPilot (side-stream L2 weight
    prefetch during the TP all-reduce), with PRESERVE (arXiv 2501.08192) as the published form of
    prefetch overlapped with collectives. The H200 negative results and the 'only in a measured idle
    window' rule are ours."
  credit:
    - "NVIDIA TensorRT-LLM (PRs #20625, #20844)"
    - infraax (OKC team)
    - "SGLang contributors (PR #47259)"
    - StargazerX0 (SpecPilot)
    - PRESERVE authors (arXiv 2501.08192)
    - alygg77 (OKC negatives)
    - the project's Muse kernel and serving teams
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2501.08192
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
    - https://github.com/StargazerX0/SpecPilot
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/sgl-project/sglang/pull/47259
---

## What it does

Decode at small batch alternates between phases that stream lots of weight bytes (projections, MoE) and phases that
move few bytes but take time (sliding-window attention reading 0.5-17 MB of KV, routing, norms, an all-reduce waiting
on the slowest rank). During the second kind DRAM sits partly idle. If the next GEMM's weights are static and known in
advance, the idle time could be used to load them into L2, so the GEMM then reads part of its stream from L2.

The idea is easy and the H200 results were mostly negative, so this page is about where the prefetch is issued from
and when, which is what decided every outcome:

- **Not from a separate side-stream kernel next to busy work.** It shares TMA units and DRAM with the kernel it is
  supposed to hide behind, and under PDL a prefetch kernel that never triggers early blocks the dependent GEMM until
  it exits.
- **From inside a light kernel that already runs before the GEMM**, issued right after its own wait, so the
  requests leave the TMA units before heavy work starts (NVIDIA's TRT-LLM Muse chain).
- **From the GEMM's own head, before `griddepcontrol.wait`**, a small amount per CTA (infraax).
- **During a collective's wait**, when HBM is idle on every rank (SGLang [#47259](<https://github.com/sgl-project/sglang/pull/47259>)).

## How it works

**TRT-LLM's in-prep o_proj prefetch** (`kernels/batch_dense_gemms/chain.py` lines 17-30 in PR [#20844](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)). Each program of
the attention prep kernel issues one `cp.async.bulk.prefetch.L2` of an equal slice of the o_proj weights immediately
after its `griddepcontrol.wait`. The requests are queued before the sliding-window FMHA starts. It is enabled on
sliding layers only and at most 64 rows: on full-attention layers the FMHA is itself HBM-bound and the prefetch "only
trades bandwidth", and above 64 rows o_proj and the PDL norm-gate gain less than the prefetch adds to prep. The same
PR series moves triggers early ("a dependent launches only once every CTA of its predecessor has started") and has
the split-K GEMM issue its weight TMA before the wait and its activation load after.

**TRT-LLM's llama4 min-latency GEMV** (`cpp/tensorrt_llm/kernels/llama4MinLatencyKernels/llama4Fp8Bf16GemmPerBlockTemplate.cuh`
lines 63-90) is the older form of the same idea: each CTA issues `prefetch.global.L2` of its whole weight share before
`cudaGridDependencySynchronize()` (wait at line 92), with the early trigger disabled (`ENABLE_PREEXIT=0`). No numbers
are published for it. The Muse research note lists it as a portable Apache-2.0 reference.

**infraax's head-of-slice prefetch.** Before the PDL wait, each CTA issues inline-asm `prefetch.global.L2` for only the
first <= 64 KB of its own weight slice, so DRAM latency for the start of the stream overlaps the predecessor's tail.
Prefetching the whole slice congested DRAM against the finishing kernel and cost 3.9 us. The same infraax notes
record that cuBLAS and SGLang kernels break the PDL chain, and that turning on PDL for Triton kernels with the wait
first was noise at the problem level and +1.1 us at T=1, with PDL edges going from 6 to 13 of 16.

**SGLang [#47259](<https://github.com/sgl-project/sglang/pull/47259>) / SpecPilot all-reduce-window prefetch.** A side stream prefetches the next GEMMs' weights into L2
with 16 or 32 MiB budgets while the TP all-reduce runs, and the join is deferred to the next collective.

**The Muse serving plan (H1, Nov 14).** A side-stream graph node forked right after the expert finalize issues
`cp.async.bulk.prefetch.L2` for the unpooler slice (8.4 MB) and the first 16-24 MB of the next layer's qkv (37.7 MB)
while the post-expert all-reduce spins. That all-reduce took 29-37 us per layer, mostly waiting for the last rank,
with HBM idle; even on the critical rank its own ~8 us gives about 28 MB of window. Budget capped at about 24-32 MB,
because the H200's 50 MB L2 is two ~25 MB halves. The kill test: a 200 MB evict stream, a spin kernel of 8 or 25 us
standing in for the all-reduce, with and without the prefetch node at budgets 0 / 8 / 16 / 24 / 32 MB, then the
cuBLAS unpooler and qkv at 16 and 32 rows plus a latency-bound neighbour; GO if >= 5 us per layer saved at the 8 us
window and the neighbour slows < 0.5 us. The plan priced the gain at 5-8 us per layer, 0.3-0.5 ms per cycle, or
+0.6-1.0% geomean. Its follow-on H3 went further: have the all-reduce and norm kernels trigger `launch_dependents` on
entry, so a tinygemm2-style qkv GEMM (weight TMA before `cudaGridDependencySynchronize()`) fills its shared-memory
ring during the all-reduce wait (see [pdl-weight-preload-before-wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)).

**The Muse kernel S8 plan (Nov 3).** At T <= 32 the pooler + router is a 62-68 MB static weight stream at its byte
floor (d1s 15.41 us against a 15.75 us floor). Before it, QKV tail -> attention -> O -> boundary 1 leaves DRAM at
4-12% for 5.25-8.75 us. S8 would prefetch the first stages of every pooler CTA's slice with an `evict_last` policy,
either from extra CTAs appended to the attention grid that issue `cp.async.bulk.prefetch.L2` and exit without
`griddepcontrol.wait` (the CTA scheduler places them only as QKV CTAs exit), or from O. Ceiling 4.2% with a 30 MB cap
(an assumed 60% of L2), realistic 0.7-2%.

## Why it fits the hardware and the model

H200's 50 MB L2 can hold a meaningful slice of the next projection, and Muse Spark's dense weights (qkv, o_proj,
pooler, unpooler) are static, unlike routed experts, which are known only after the router. That makes prefetch
possible. Three hardware facts make it hard to profit from:

- A prefetch only pays if DRAM is idle at that moment. Next to a kernel that is itself streaming, it just trades
  bandwidth, and next to a latency-bound kernel its queued traffic slows that kernel's loads (Dev B's slot-kernel
  probe).
- L2 lines get evicted before use if the prefetch runs too early or is too large; H200's L2 is split into two halves.
- A synthetic 8 us bubble recovered only 0.09 us of the 2.27 us a fully warm L2 would save (B1 in the traps list;
  cause unverified), so even ideal windows return little.

On consumer TP2 (2x RTX 5090 over PCIe) the all-reduce windows are long relative to compute, which is where
SGLang measured its gain.

## Results

| Who | Where issued | Conditions | Result |
|---|---|---|---|
| Muse kernel team (ours) | side-stream prefetch kernel | H200 decode layer | -2% to -15%, killed |
| alygg77 / Muse hj lanes | inside sliding attention | H200 decode layer | 2.6-5.1 us slower |
| Muse hj lanes | K/V L2 hints | v32s | 2.1-3.0 us slower |
| Muse hj lanes | unpooler prefetch during MoE | | lines evicted before use |
| Muse hj lanes | QKV tail, o_proj 12 MiB (scalar and bulk) | d1 | +0.04% / -0.65% |
| Muse hj lanes | three K256 stages ahead in the T16 reader | T16 | 0.90x / 0.89x |
| Muse hj lanes | FPR2 tail, 6 MiB evict_last unpooler | d1, low-DRAM window | +0.557% (the one keep) |
| Muse hj lanes, S8 | pooler weights from O and from separate CTAs | T <= 32 | tried, rejected by Nov 4 |
| infraax | head <= 64 KB of each CTA slice before PDL wait | H200, T=1 | 116.2 -> 113.8 us (reported as +2.0 us), ~0 at T >= 16; full slice -3.9 us |
| FlashInfer cake_w8a8_megamoe | L2 prefetch of later k-steps | | "measured as a net cost", turned off |
| SGLang [#47259](<https://github.com/sgl-project/sglang/pull/47259>) | side stream during TP all-reduce, 16 / 32 MiB | Qwen3.8-27B NVFP4 + DFlash, TP2 RTX 5090 | mean +3.93% output tok/s over 12 configs (up to +5.8%), token-identical, no extra GPU memory |
| Muse serving (ours) | fixed 16 MiB next-QKV during the all-reduce wait | 8x H200 TP8, micro | 2.128 / 1.552 us saved at M16 / M32, below the 2.5 us bar |
| Muse serving (ours) | same, in matched serving | 8x H200, 1 / 4 / 16 / 32 users, 220-token outputs | walls +2.25% / -0.06% / -0.71% / +0.31%: slower at 1 and 32 users, excluded |

A balanced-address 16 MiB variant of the serving prefetch saved 1.568 / 1.840 us at M16 / M32 in the same micro,
also below the bar.

## Tradeoffs and pitfalls

- Run ncu first and prove the window leaves HBM idle (LESSONS 7a). Sliding attention reading 0.5-17 MB of KV probably
  does; full attention does not.
- A separate prefetch kernel under PDL that does not trigger `launch_dependents` early holds back the dependent GEMM
  until it exits. Either issue from inside a kernel that already precedes the GEMM, or make the prefetch kernel
  trigger on entry.
- A side-stream prefetch competes with the concurrent kernel for TMA units; TRT-LLM issues from inside prep so the
  requests leave the TMA queue before the FMHA.
- Prefetch only what will be read before eviction. Cap the budget (24-32 MB on H200) and prefer `evict_last`.
  Prefetching a whole CTA slice instead of its head congests DRAM against the finishing predecessor.
- Never prefetch beside latency-bound neighbours (attention decode, expert gather): queued prefetch traffic slows
  their dependent loads.
- Gains measured in isolation did not survive end-to-end serving: the micro win of ~1.5-2.1 us became a 2.25%
  slowdown at 1 user.
- Routed experts cannot be prefetched this way at batch 1 because they are known only after the router; SGLang's
  expected gain on H200 at 1-4 users was 1-3% for that reason.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [PRESERVE: Prefetching Model Weights and KV-Cache in Distributed LLM Serving](<https://arxiv.org/abs/2501.08192>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)
- [StargazerX0/SpecPilot](<https://github.com/StargazerX0/SpecPilot>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [\[Perf\] qwen: Add experimental L2 weight prefetching around TP AllReduce](<https://github.com/sgl-project/sglang/pull/47259>)

## Related techniques

- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<./l2-weight-prefetch-into-idle-bubbles.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [Two-kernel L2-survival microbenchmark before cross-kernel prefetch](<../methodology/l2-prefetch-survival-microbenchmark.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<../methodology/idle-dram-gap-map-knockout.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [prefetch.global.L1 of packed weight rows several iterations ahead](<./l1-prefetch-ahead-packed-weight-rows.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
