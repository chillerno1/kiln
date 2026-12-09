---
id: bitwise-exact-switch-sets
name: Per-architecture bitwise-exact default switch sets with identity gate
category: methodology
secondary_categories:
  - numerics
  - serving-system
summary: Classify every speed switch as bit-exact (its token ids equal the default's on a fixed
  identity gate of 10 prompts plus 4K/20K exact-prompt runs) or rounding-level, measure each with
  interleaved off/on pairs of fresh engines per GPU architecture, turn on by default only the exact
  ones that were faster on that compute capability, and keep everything else opt-in; separately
  document the controls needed for byte-identical repeats.
hardware:
  - RTX 3060 / A4000 / 3090 (sm_86)
  - Tesla P100 (sm_60)
  - V100 (sm_70)
  - RTX 50 / RTX PRO Blackwell (sm_120)
  - GB10 DGX Spark (sm_121)
  - AMD HIP (gfx11/gfx12)
hardware_features: []
model_features:
  - MoE with an adaptive GPU expert tier over RAM
  - CPU expert pool
  - hyper-connections
  - speculative draft windows
models:
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - teacher-forced-reference-accuracy
  - interleaved-paired-ab-order-swap
  - batch-invariant-gemm-numerics
  - deterministic-fixed-order-reductions
  - interleaved-small-batch-mmvq-per-arch-tables
  - competitor-engine-mining
projects:
  - project: other:strata
    status: default
    date: unknown
    result: identity gate IDENTICAL with each whole per-architecture table on; individual switches
      gained small amounts, e.g. STRATA_CPU_IQ_ALL_EXACT1 +0.4 to +2.5% end to end (default only on
      sm_86)
lineage:
  origin: Strata engine by Niko1221 (@coldniko) and Strata contributors (MIT); the per-architecture
    table came from Strata's 148-nv measurement round. the project's projects read it from a
    checkout, not built it.
  credit:
    - Niko1221 / @coldniko
    - Strata contributors (148-nv round; Turing kernels by rafatxf, imanu86, xrip)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

An engine that runs on many GPU generations accumulates dozens of micro-optimizations, each a kernel or scheduling
switch, and each faster on some cards and slower on others. Turning them on everywhere risks changing answers or
losing speed on hardware nobody measured; leaving them all opt-in wastes them. Strata (a third-party MoE engine for
consumer GPUs that the project team ran on the test machine box) resolves this with a classification and a gate. A switch is "exact" when
the engine's token ids with the switch on equal the ids with it off on a fixed identity gate. Only exact switches can
be defaults, and only on the architectures where interleaved whole-engine A/B runs showed them faster. Everything
else, including rounding-level kernels that are faster, stays opt-in with its own variable.

## How it works

**Identity gate.** 10 fixed prompts plus `exact_pp` runs at 4K and 20K tokens, with fixed flags. "Exact" means the gate
with the switch on equals the gate with it off. "Rounding level" means the outputs move in the last bits (they may
still be accurate, measured by KL elsewhere).

**Measurement.** Each switch was measured one at a time and in the stacked set, on an RTX 3060 and an RTX A4000
(sm_86) and a Tesla P100 (sm_60), as 5+ interleaved pairs of fresh engines with a noise arm and equal expert-cache
slots (Strata's 148-nv round, `notes-148-nv.md`). A switch enters a table only when its token ids equal the default's
and it was faster on that architecture.

**Tables** (`engine/include/strata/core/nv_defaults.hpp`), applied once at start before any engine code reads its
switches, and only when every visible CUDA device has the same compute capability:

| Architecture | On by default | Off switch |
|---|---|---|
| sm_86 (RTX 3050-3090, A2000-A6000) | ADAPT_NOWAIT=1, ADAPT_LAG=2, CPU_IQ_ALL_EXACT1=1, SIDE_MIXER=2, ATTN_DAILY=1, GR_UP75=1, GU_SWIGLU=1, QSA_ROWS=1, B6_MMVQ_ROWS=1 | STRATA_SM86_PERF=0 |
| sm_70 (V100, Titan V) | 21 switches incl. ADAPT_OVERLAP, SM70_TABLE, B6_MMVQ_ROWS, GDN_SPLIT, SCORES_HALVE | STRATA_SM70_PERF=0 |
| sm_60 (P100) | ADAPT_NOWAIT, ADAPT_LAG=2, SIDE_MIXER=2, FUSE_WAIT=2, B6_MMVQ_ROWS, FUSE_DECODE, GR_UP75 | STRATA_SM60_PERF=0 |
| sm_120 (RTX 50, RTX PRO Blackwell) | SIDE_MIXER=2, ATTN_DAILY, GR_UP75, GR_DOWN_TG, GU_SWIGLU | STRATA_SM120_PERF=0 |
| sm_121 (GB10) | its own six plus two of the sm_120 set | STRATA_SM121_PERF=0 |

(All names carry the `STRATA_` prefix.) A switch the user set, to anything including 0, is never overridden. Switches
that changed bits, hung, or lost speed on some card (`STRATA_EXCHANGE_ROTATE`, `STRATA_PCIE_BALANCE`,
`STRATA_QSA_WARP`, `STRATA_EXPDEC`, `STRATA_GR_DOWN_TG` on sm_86, ...) are in no table. Turing (sm_75) kernels
contributed by rafatxf, imanu86 and xrip are bitwise equal to what they replace but stay off (`STRATA_SM75_PERF=1`)
because nobody on the team owns an sm_75 card to time them.

**Rounding-level switches** are documented separately with their own verdicts, for example
`STRATA_PROMPT_ATTN_IMMA` (int8-KV prompt attention on INT8 tensor cores; on by default since 0.2.7 on Ampere+ after
+1.1% to +1.8% prompt speed at 8K/16K) and `STRATA_GR_V3` (on only for compute capability 12.0 cards above 13 GiB,
slower on sm_86). The sm_121 table is explicitly labeled as measured speed settings, not bit-exact ones (24 of 24
greedy answers identical; no KL run yet).

**Byte-identical repeats** need more than exact kernels, because the engine's adaptive state changes which experts the
GPU rounds. Strata's "Reproducible output" recipe: `STRATA_IQ_MT_MIN=1` (the CPU rounds one-token and multi-token
i-quant expert groups differently, so with drafting or cache state the same prompt could end differently; this forces
the multi-token kernels everywhere, costing 1-3% IQ3_S decode on a Ryzen 7600), plus `--prompt-cache 0 --adapt-swaps 0
--pcie-frac 0`, `STRATA_PREFILL_CPU_SHARE=0`, a fixed `--expert-cache N` so every run starts with the same number of
expert slots, and the route tail skip off.

## Why it fits the hardware and the model

The gains are per-microarchitecture: a two-cells-per-step decode attention or a row-reusing MMVQ wins on sm_86's
register file and SM count and may lose on another part. A whole-engine interleaved A/B is the only measurement that
includes the interactions with the expert tier, PCIe share and CPU pool. The model property that makes the
reproducibility controls necessary is the MoE expert tier: which experts are resident on the GPU decides which
experts are computed in GPU arithmetic versus CPU arithmetic, so adaptive swaps change rounding even when every
kernel is exact.

## Results

Strata reports the identity gate IDENTICAL with each whole table on. Per-switch effects are small, which is why the
discipline matters: `STRATA_CPU_IQ_ALL_EXACT1` measured +0.4 to +2.5% end to end and is on by default only on sm_86;
`STRATA_ADAPT_OVERLAP` gained +4 to +8% on an RTX A4000 and a Tesla P100 but lost on an RTX 5070 under Windows and an
RTX 5090 Laptop, so it is opt-in everywhere except the sm_70 table. the project's projects did not run this procedure
themselves; qfnx and dsx used Strata's checkout as a baseline engine and reference.

## Tradeoffs and pitfalls

- An exact switch that is not faster on a card still stays out of that card's table; exactness is necessary, not
  sufficient.
- Apply tables only when all visible GPUs share one compute capability; a mixed box gets none.
- Never override a user's explicit setting, including an explicit 0.
- Exact kernels are not enough for byte-identical runs: adaptive expert swaps, PCIe share probing, the CPU prompt share
  and prompt caching all change which arithmetic touches a token.
- Owner decisions can reverse a default. `STRATA_ROUTE_PRIOR=1.5` was turned on by itself for <= 13 GiB cards in 0.2.7
  and taken back in 0.2.8 (2026-10-29) after repetition loops and weaker long agent sessions (4.5 of 10 tasks vs 5.6
  with it off); it changes routing and raises KL, so it was never a candidate for an exact table.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<../gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md>)
- [Competitor engine mining waves](<./competitor-engine-mining.md>)

<!-- END GENERATED REFERENCES -->
