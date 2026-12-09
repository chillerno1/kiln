---
id: column-split-small-projections-across-tp-ranks
name: Column-split replicated small projections across TP ranks with an all-gather
category: multi-gpu
secondary_categories:
  - gemm-gemv
  - model-specific
summary: At decode sizes, split projections that every rank otherwise computes in full (Muse Spark's
  pooler and unpooler around the MoE) by output columns across the 8 TP ranks and all-gather the
  slices, so each rank streams 1/8 of the weight bytes per step.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
hardware_features:
  - custom all-reduce v2 push-buffer all-gather (multimem/push)
  - HBM-bandwidth-bound small-M GEMMs
model_features:
  - Muse Spark pooler (8192 -> 4096) and unpooler (4096 -> 8192) projections around the MoE
  - replicated on every TP rank in stock
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - drafter-projection-tp-sp-sharding
  - nvls-multimem-collectives
  - symmetric-buffers-without-multicast
  - custom-allreduce-size-threshold-tuning
  - vocab-sharded-sampling-across-gpus
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: Decode cycle -0.74 / -1.35 ms at 1 / 4 users on 8x H200 in the later serving pair; up to 2
      BF16 ulp output differences
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: Cap raise saved 0.157 / 0.456 ms per cycle at 16 / 32 users, missing the 0.4 ms bar at both
      loads (killed); cutoff sweep found zero eligible 32-user saving
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: "Proposed: each rank computes its 512 pooler columns plus 32 of the 256 router-score columns
      (hi and lo halves) in one BF16 torch.mm with a prearranged [8192,576] bank, then one
      byte-preserving TP8 gather; removes seven redundant router copies. Same-cycle replay: 0.176509
      / 0.182145 ms saving at M16 / M32 if the 9 MiB joint GEMM takes the 8 MiB pooler's time, short
      of a 0.200 ms gate; 0 ms credited, unbuilt"
lineage:
  origin: "SGLang PR #45015 (open at the time, last updated 2026-10-20), which adds the
    pooler/unpooler column split on SM90. The Muse team backported it (an older internal patch
    e650c312 did the same)."
  credit:
    - "SGLang PR #45015 author(s)"
    - Muse serving comms lane
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/45015
    - https://github.com/sgl-project/sglang/pull/45220
    - https://github.com/sgl-project/sglang/pull/45462
---

## What it does

Some projections in a TP model are too small or too awkwardly placed to be sharded the usual way, so the reference
implementation replicates them: every rank reads the whole weight and computes the whole output. Muse Spark has two
such projections around each MoE block, the pooler (8192 -> 4096, up to 512 rows) and the unpooler (4096 -> 8192, up
to 64 rows). At decode batch sizes these GEMMs are bound by weight bytes, so every rank paid the full weight read.
At 8 rows the replicated pooler cost 22-35 us per layer, about 2.2 ms per 1-user decode cycle together with the router
beside it.

Column splitting gives each rank 1/8 of the output columns. Each rank streams 1/8 of the weight, computes its slice,
and an all-gather assembles the full output on every rank.

## How it works

The serving base (SGLang v0.5.23) already had the code in partial form:

- the unpooler split existed on any architecture, but only for M <= 8 (`SMALL_PROJECTION_MAX_TOKENS = 8`,
  `kernels/ops/communication/muse_spark_all_gather.py:33, 68-77`);
- larger M and the pooler split were gated to SM103 (`models/muse_spark.py:814`, `muse_spark_all_gather.py:75`);
- the push-workspace reservation the gather needs was SM103-only (`models/muse_spark.py:546-555`).

The backport of [#45015](<https://github.com/sgl-project/sglang/pull/45015>) is a 27-line change from the comms lane: it widens those three gates to SM90 and reserves the
push workspace on Hopper. The pooler splits for up to 512 rows and the unpooler for up to 64. The gather runs on
custom all-reduce v2's push buffer, which is why disabling custom all-reduce (`--disable-custom-all-reduce`) also
loses this path.

## Why it fits the hardware and the model

At decode, M is 1-32 rows per rank, so a GEMM over an [8192, 4096] weight is a weight-streaming problem: the time is
the HBM read. Splitting by columns cuts the read 8x per rank, and the all-gather of a few rows by 8192 BF16 is a few
tens of KB, which the push all-gather moves in microseconds over NVLink. As M grows, the saving shrinks relative to
compute and the gather grows, which is why the unpooler cap stayed at 64 rows.

## Results

| Source | Conditions | Result |
|---|---|---|
| Upstream [#45015](<https://github.com/sgl-project/sglang/pull/45015>) | 8x H200 decode, no speculative decoding | step -7.0% at batch 1, -8.1% at batch 4, -4.6% at batch 32 |
| Muse, later serving pair | 8x H200, DFlash2 speculative decode | cycle -0.74 ms at 1 user, -1.35 ms at 4 users; kept |
| Muse, earlier lane screen | same | missed its score bar; LESSONS 80 records that lanes misjudged it by score |
| Unpooler cap 64 -> 512 rows | 16 / 32 users | -0.157 / -0.456 ms per cycle, below the 0.4 ms bar at both loads; killed |
| Unpooler cutoff sweep | 32 users | zero eligible saving |

Outputs differ by up to 2 BF16 ulp from the replicated path, so the change went through the teacher-forced and KL
gates instead of a bit-equality check.

## Tradeoffs and pitfalls

- Not bit-identical: the split GEMM can pick different cuBLAS kernels per slice; expect ulp-level differences and gate
  on quality.
- Depends on the push workspace being reserved at load; on archs where the reservation is gated off the split silently
  stays disabled.
- A lane screen that scores the change alone can miss a real cycle win (LESSONS 80); judge it by cycle time in a
  serving pair.
- Extending the split to the router (Astra, Nov 18) needs the gather to preserve bytes. AF's BF16 multicast gather
  converts zero 16-bit words to negative zero, so pushing raw FP32 router logits through it can corrupt them; the
  proposed diagnostic used the TP group's `all_gather_into_tensor` on a contiguous uint8 record and kept AF's signed-zero
  convention on the pooler field. A changed cuBLAS reduction order can also flip near-tied routes, so the check
  compares ordered top-8 routes, not only logits. The earlier combined pooler+router GEMM that computed all 4,608
  columns on every rank, a full-FP32 router with a pre-fork cast (lost 8.448 / 24.880 us per complete path), and the
  eager FlashInfer 0.7.2 QKV call (lost 8.368 / 19.888 us) were the measured alternatives this design tried to beat.
- Other upstream PRs ranked in the same research: [#45220](<https://github.com/sgl-project/sglang/pull/45220>) fuses the o_proj all-reduce into the next norm kernel (about
  1 us per layer, B300 TP4), [#45462](<https://github.com/sgl-project/sglang/pull/45462>) trims Marlin MoE workspace and route handling, and Spec V2 overlap scheduling
  was noted at +33% in another deployment (kept on by default here).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] \[NVIDIA\] muse-spark: column-split the pooler and small-M unpooler on Hopper](<https://github.com/sgl-project/sglang/pull/45015>)
- [\[Perf\] \[NVIDIA\] muse-spark: Fuse the o_proj all-reduce into the attention boundary](<https://github.com/sgl-project/sglang/pull/45220>)
- [\[Perf\] moe: Preserve Marlin workspace and route-count budgets](<https://github.com/sgl-project/sglang/pull/45462>)

## Related techniques

- [Sharding the drafter's feature projection across TP and SP ranks](<./drafter-projection-tp-sp-sharding.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)

<!-- END GENERATED REFERENCES -->
