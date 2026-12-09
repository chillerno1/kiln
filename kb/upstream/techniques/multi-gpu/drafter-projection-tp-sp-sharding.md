---
id: drafter-projection-tp-sp-sharding
name: Sharding the drafter's feature projection across TP and SP ranks
category: multi-gpu
secondary_categories:
  - speculative
  - prefill-batching
summary: The DFlash2 drafter projects 5 tapped target hidden states through a large fc layer that
  stock SGLang replicates on every rank; split it by columns across the 8 TP ranks at decode (each
  rank streams 1/8 of the ~670 MB weight per draft step), and under sequence-parallel prefill
  project each rank's own T/8 rows before gathering, so the gather moves [T, 8192] instead of [T,
  40960].
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
hardware_features:
  - custom all-reduce v2 push slot / multicast gather
  - HBM-bandwidth-bound small-M GEMM
model_features:
  - DFlash2 block-diffusion drafter consuming 5 target hidden-state taps through an fc projection (5
    x 8192 -> 8192)
  - sequence-parallel prefill rows
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - column-split-small-projections-across-tp-ranks
  - dflash-block-diffusion-drafter
  - sequence-parallel-layernorm-rs-ag
  - nvls-multimem-collectives
  - custom-paged-verify-attention-dflash
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "SP prefill: about 5 ms saved per 16K-token chunk (predicted 17 ms); run 8 stack-bhs-dp
      1.344 / 1.617 / 1.930 / 1.895 at 1 / 4 / 16 / 32 users; teacher-forced gate passed; kept in
      stack-bhsda"
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "Decode: active for 15,928 TP4 calls; lane screen +0.7% score, cycle -0.07 / +1.53 ms at 1 /
      32 users; kept in the integrated stack (speed3)"
  - project: muse-serving
    status: rejected
    date: unknown
    result: Wider fc gather 14.13 us vs a 10 us bar (killed); fc ownership repair raised 32-user cycles
      3.59% and 4-user wall 2.80% (killed); conv projection split regressed 15.50 / 9.65 us at 128 /
      256 rows (killed)
lineage:
  origin: "The decode-time fc column split is SGLang PR #45895 (open at the time, Oct 22). Projecting
    on the SP shard before gathering is original to the Muse serving team (Dev D, Nov 12); no
    outside source is cited in the notes."
  credit:
    - "SGLang PR #45895 author(s)"
    - Dev D (Muse serving, SP shard projection)
    - Dev A (Muse serving, 256-row slice+gather)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/45895
---

## What it does

DFlash2, the block-diffusion drafter used with Muse Spark, conditions on 5 tapped hidden states from the target model
per position. An fc projection turns the packed taps ([T, 5 x 8192 = 40960]) into the drafter's width ([T, 8192]). In
stock SGLang, `models/dflash.py` builds that fc as a `ReplicatedLinear` on every rank. Two costs follow:

- At decode, every rank reads the whole fc weight (about 670 MB) every draft iteration for a handful of rows. That cost
  about 0.13 ms per iteration at 1-4 users.
- In SP prefill, the target's hidden-state taps for all 16K rows are gathered to every rank and then projected, so
  every rank both moves and multiplies the full [T, 40960] tensor.

Both are fixed by sharding the projection instead of replicating it.

## How it works

### Decode: column split over TP (SGLang [#45895](<https://github.com/sgl-project/sglang/pull/45895>))

The fc is split by output columns across the 8 ranks (670 MB -> 84 MB per rank). Each rank computes its slice of the
projected features for the few draft rows, and a multicast/push all-gather assembles the full [rows, 8192] on every
rank. Upstream applies it up to 64 rows (concurrency <= 8 on SM90). Dev A's extension ([revision omitted]) slices and gathers up
to 256 rows within the reserved push slot.

### SP prefill: project on the shard, then gather

The DFlash worker registers its `_project_target_hidden` with the target through `set_dflash_context_projection`,
only when the draft has more than one tap, so a projected row can be told apart from packed taps by its width. In an
SP prefill, `MuseSparkTextForCausalLM.forward` (the eager tail after the captured body) projects the packed taps on
this rank's T/8 rows and then gathers [T, 8192] instead of [T, 40960]. The worker's
`_append_target_hidden_to_draft_kv_by_loc` accepts rows of draft width as they are. Every pass without SP (1,024
tokens or fewer, decode, verify) still returns packed taps and the worker projects as before.

## Why it fits the hardware and the model

Both changes cut bytes. At decode, a replicated 670 MB weight read by 8 ranks for a few rows is pure HBM waste; 1/8 of
it per rank plus a tiny gather is cheaper. In SP prefill, the projection compresses 5x (40960 -> 8192 columns), so
doing it before the gather moves 5x fewer bytes and spreads the 16K-row GEMM over 8 ranks instead of repeating it.
Both touch only the drafter's inputs: target outputs under greedy verification are unchanged, and only acceptance can
shift.

## Results

| Change | Conditions | Result |
|---|---|---|
| SP shard projection, emulation | 8 emulated ranks, real wrapper tail and worker, stand-in fc | bit-equal at 16,384 / 8,192 / 4,096 tokens; at 2,048 / 1,280 / 1,027 tokens 98% of elements bit-equal, the rest one BF16 step (0.031 at abs(x) about 0.8) because cuBLAS picks another kernel for 129-256-row GEMMs |
| SP shard projection, prediction | 16K chunk | about 17 ms saved (14.1 ms GEMM + about 2.9 ms all-gather), 1 GiB less transient memory per rank |
| SP shard projection, measured | 8x H200 serving, run 8 stack-bhs-dp | about 5 ms saved per 16K chunk; scores 1.344 / 1.617 / 1.930 / 1.895 at 1 / 4 / 16 / 32 users; tf passed; kept |
| fc TP split, upstream | GB300 | 0.5-1.0% per cycle |
| fc TP split, Muse | 8x H200 lane screen | active for 15,928 TP4 calls; +0.7% score; cycle -0.07 ms at 1 user, +1.53 ms at 32 users; kept in speed3 |
| Wider fc gather | 8x H200 | 14.13 us vs a 10 us bar; killed |
| fc ownership repair | 8x H200 | exact native checks passed, but 32-user short cycles +3.59% and 4-user full wall +2.80%; killed |
| Split of the drafter's convolution projection | 128 / 256 rows | regressed 15.50 / 9.65 us; killed |

## Tradeoffs and pitfalls

- The measured SP saving (about 5 ms) was well below the 17 ms prediction; the prediction could not be tested off the
  8-GPU node because the real draft fc under its TP context and acceptance need the full model.
- Row-count-dependent cuBLAS kernel choice makes medium-size passes differ by one BF16 step; since these rows feed
  only the drafter, the team accepted it, but a target-side change with the same behavior would need a quality gate.
- Distinguishing projected rows from packed taps by width only works when the draft has more than one tap; the hook is
  registered only then.
- The fc split helps at low concurrency and can cost at high concurrency (+1.53 ms cycle at 32 users in the lane
  screen); gate by row count.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] DFLASH: opt-in TP-split draft fc with multicast all-gather](<https://github.com/sgl-project/sglang/pull/45895>)

## Related techniques

- [Column-split replicated small projections across TP ranks with an all-gather](<./column-split-small-projections-across-tp-ranks.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)

<!-- END GENERATED REFERENCES -->
