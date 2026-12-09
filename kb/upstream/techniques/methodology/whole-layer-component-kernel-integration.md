---
id: whole-layer-component-kernel-integration
name: Integrating owners' component kernels into one whole-layer submission
category: methodology
secondary_categories:
  - launch-fusion
  - serving-system
summary: One integrator owns the whole decoder-layer submission and pulls each component owner's
  kernel (attention, MoE, dense projections) in verbatim through assert-anchored build scripts,
  judges every import by a paired order-swapped layer A/B plus a routing-margin gate, batches small
  wins until a batch predicts enough to spend a scored run, and freezes the chosen build by hash for
  a one-shot detached submission.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - CUDA graphs
  - PDL griddepcontrol
  - side streams
  - torch load_inline JIT extensions
model_features:
  - MoE layer with side-stream FP32 router
  - sliding and full attention layers
  - dense pooler / unpooler projections
  - speculative verify shapes
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC decode_layer and prefill_layer boards)
bottleneck: other
related:
  - lab-to-engine-transfer-pitfalls
  - interleaved-paired-ab-order-swap
  - timing-only-skeleton-bound-experiments
  - submission-size-dead-code-pruning
  - inline-cuda-build-in-prepare
  - match-reference-rounding-points
  - score-priced-per-shape-targets
  - consolidate-agent-evolved-kernel-file
  - agent-team-organization
  - judge-contract-model
  - side-stream-graph-branches
  - pdl-trigger-wait-placement
  - aa-calibrated-keep-rule
  - predict-confirm-kill-lever-budget
  - megakernel-launch-gap-headroom-bound
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: decode_layer judged 1.148x (v1, SGLang parts + own glue) -> 1.243 (v3, + fused attention) ->
      1.411 (v8, + own MoE) -> 1.568 (v10) -> 1.706 (v17) -> 1.8035 (v35 scored) -> 1.8465 (v38
      scored, best); prefill_layer 1.122 (v2) -> 1.313 (v12, grouped W4A16 MoE) -> 1.395 (v14,
      counting sort); H200, okc judge
lineage:
  origin: "Original to the project's Muse kernel team: the process of Muse Spark Dev 5, the
    decode_layer / prefill_layer owner, with component kernels from Dev 1 and Dev 3 (attention), Dev
    4 and Dev 6 (MoE), Dev 2 (bf16 projections), Codex's attention sprint (v18, v22) and the
    Supervisor's submission rules."
  credit:
    - the project team
    - Muse Spark Dev 5 (integration)
    - Dev 1, Dev 3 (attention)
    - Dev 4, Dev 6 (MoE)
    - Dev 2 (bf16_proj, cuBLASLt picks)
    - Codex attention sprint (v18/v22)
    - Muse Supervisor
  confidence: high
  source_urls: []
---

## What it does

In the Muse Spark Open Kernel Challenge, three component boards (attention decode, MoE W4A16, BF16 projections) each
had an owner, and the decode_layer and prefill_layer boards timed a whole decoder layer built from the same parts.
Dev 5 owned the two layer boards. Its job was not to write the big kernels but to compose the best current version of
every owner's kernel with its own glue (residual boundaries, norms, routing, side-stream router), prove that the
composition helped the layer, and spend the board's limited scored runs on builds that were likely to move it. The
decode layer went from 1.148x on the judge (v1: SGLang's cuBLAS GEMMs, FA3 and Marlin MoE with fused Triton glue) to
1.8465x (v38), and prefill from 1.122x to 1.395x, mostly by importing owners' kernels.

## How it works

**Import verbatim, by script.** Each import is a Python build script that reads the previous layer build and writes
the next one (`build_v38.py` -> `sub_v38.py`) with assert-anchored string replacements, so a script fails loudly if
its anchor moved. Component sources are embedded unchanged, together with their own dispatch rules copied verbatim
(attention's `choose_nsplit` and `choose_variant`, the MoE plan), and the builder asserts that the imported entry
point's signature still matches. `build_swap.py` turned "take the newest MoE or attention head" into one command,
including a changed plan/call signature. When the Codex attention v18 module was embedded whole, its module-level
names were prefixed (`_a18_`) through Python's tokenizer, so the CUDA source strings stayed byte-identical. Every
changed module gets a new extension name so cached builds are not reused.

**Fit the judge's setup limits.** Embedding many modules hit two limits: the 1,000,000-byte file cap (v18 embedded
was 1.16 MB, cut to 950 KB by compile-identical comment slimming) and the 300 s cold `prepare()` limit (nine JIT
extensions compiled one after another; compiling them in threads brought prepare to 60-78 s). See
[submission-size-dead-code-pruning](<./submission-size-dead-code-pruning.md>) and [inline-cuda-build-in-prepare](<../serving-system/inline-cuda-build-in-prepare.md>). Dev 5 refused to compress or encode sources
to fit, because the static pre-run check and the organisers' review both read the source.

**Judge each import in the layer.** Every build must pass all 25 local cases. Then a paired, order-swapped layer A/B
on a judge-like harness (read flush, fresh inputs per replay) decides; standalone board gains are a prediction only.
Changes that touch verify attention also pass a routing-margin gate (`exp/route_margin.py`, 40 seeds, worst dropped
expert margin no worse than SGLang's), because the judge re-checks routing (see [match-reference-rounding-points](<../numerics/match-reference-rounding-points.md>)).
Timing-only builds that delete a kernel give upper bounds before anyone builds a fusion: removing moe_finalize
entirely gave +2.1%, removing the pre-expert RMSNorm +0.5%, removing the side-stream router GEMM 0.0%.

**Batch, check, then score.** The team rule started as "submit any validated >= 1% win now" when it sat at the
overall cutoff, and became "batch until a candidate predicts +2-3%" once single ~1% steps proved unresolvable
against the judge's +-1.5% interval. Candidates go through `okc check` (an off-board judge run, about 35 minutes)
and the highest passing check above the current best takes the scored slot. Local judge-like numbers read about 3-5%
above the judge for this layer, so the comparison is always check-to-check or check-to-scored.

**Freeze and submit once.** The chosen build is copied byte-for-byte into `frozen/` and logged with its sha256 in
`frozen/CURRENT.md`; a detached job sleeps until the daily reset, submits once, and retries only when the failure
text contains "routing:" (the project's single routing-only retry rule). Swapping in a better build later is a file copy plus
a CURRENT.md row, with no job restart.

## Why it fits the hardware and the model

The layer is a chain of about 13 kernels per shape with a side-stream router, so each component is only a share of
the step: on the v40 timeline MoE was 44% of weighted step time, dense projections 30%, attention 17.5%, glue 7.6%
and the router 0.5%. A component's board gain therefore arrives in the layer scaled by its share, and kernels that
run concurrently (pooler and router) or overlap under PDL can lose in the layer what they win alone.

## Results

| Build | What changed | Layer result |
|---|---|---|
| v1 | SGLang kernels + fused Triton glue (QK-norm/RoPE/FP8 q/KV store, BF16 hi/lo router, post-expert norm at every T) | judge 1.148x (local 1.18x) |
| v3 | + Dev 1's fused q_len-1 attention | judge 1.243x |
| v8 | + Dev 4's MoE for T <= 256 | local 1.29 -> 1.45x; judge 1.411x |
| v10 | + MoE v11, attention rebuilt with -DNDEBUG | judge 1.568x |
| v16 | SGLang's cluster norm-residual kernel with explicit cluster_size=8 | +1.1% judge-like; judge 1.587x |
| v17 | MoE v16 (no predicated mma on empty tiles) | +6.3% judge-like; judge 1.706x |
| v19 | MoE v17 (routing inside GEMM prologues) | judge 1.710x (+0.2%, judge-like said +1.7%) |
| v24 | + MoE v20 + attention 72fa51e + Dev 2's cuBLASLt picks at 16-256 tokens | okc check 1.767x |
| v30 | + stock rounding on verify (routing tail) + attention 5a7e6a6 | okc check 1.788x |
| v35 | + exact FP32 router_ffma<8> at verify 1 | okc check 1.810x, scored 1.8035x |
| v37 | hybrid: Codex v18 attention for full verify only | check 1.828x, scored 1.8154x |
| v38 | route before pdl_wait in MoE GEMM1 + early trigger in the Triton RMSNorm | check 1.869x, scored 1.8465x |
| v41 | + v22 full-verify attention, pooler m16 Lt pick, router config | ~+0.8% layer A/B over v38, never submitted |

Integrations that did not move the layer, each measured by layer A/B: Dev 2's bf16_proj v16 for every projection
(1.590 vs 1.600), Dev 2's PDL unpooler (+0-0.5%), MoE v20 and attention heads 4733175 / dev3-ns (1.808-1.812 vs
1.813), the coded pooler at m16 (v26, lost by starving the concurrent router), G1PRE (-0.59%), late PDL triggers
(-0.87%), the finalize-into-unpooler fusion b1 (+7.8 / +1.5 us slower at decode 1). Prefill's integrations: the
grouped NVFP4 W4A16 MoE (v12, 1.189 -> 1.313x) and a stable counting sort for routing bookkeeping (v14, 6-12 us vs
98-182 us for torch sort/scatter/cumsum, 1.313 -> 1.395x).

## Tradeoffs and pitfalls

- **Predict by share, not by board gain.** Codex's attention v18 was +11.7% on its board; Dev 5 predicted ~+11% for
  the layer and got 1.817 vs 1.8201. Attention was ~15% of the layer, so ~+1.5% was the right prediction.
- **Sum of kernel durations is not the layer.** The coded pooler at m16 was faster in the profiler (38.4 vs 42.0 us
  for qkv + pooler) and still lost the layer, because the router beside it stretched from 19.1 to 25.9 us and
  became critical. Judge in-layer components by layer A/B and read a timeline before explaining a miss.
- **Confirm explanations against the rows.** Dev 5 once blamed the side-stream routing edge for G1PRE's miss
  without checking; the v40 timeline showed routing ending 1.7-24.5 us before the RMSNorm at every shape, so the
  explanation and two planned routing-edge fixes were withdrawn.
- **Harness flush matters in-layer too.** Profiles taken with a write flush overstated dense projection time
  (m16 69.7 us vs 64.5 with the judge's read flush), mostly in qkv and o.
- **One check is one draw.** v38's check read 1.869 and its scored run 1.8465; v29 checked 1.758 against a local
  +0.9%. `okc check` refuses byte-identical content, and changing a comment to re-roll was ruled out.
- **The fastest build can fail correctness rechecks.** v27 and v31 failed the judge's routing recheck at verify 32
  full (margins 0.0316 and 0.0308 over a 0.03 tolerance) on speed-neutral changes; hence the routing gate and the
  routing-only retry.
- **Shared formats cost someone.** Serving could hold only one ~56 GB copy of MoE weights per GPU; reading the
  CUTLASS prefill layout would have cost the decode MoE 8-10% at verify sizes against ~5.5 ms saved in prefill, so
  Dev 1 kept the decode owner's format and the CUTLASS grouped kernel stayed board-only.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Patch/submission size caps via proven dead-code pruning](<./submission-size-dead-code-pruning.md>)
- [Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel builds to fit the startup budget](<../serving-system/inline-cuda-build-in-prepare.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Board-price model and water-filled per-shape targets](<./score-priced-per-shape-targets.md>)
- [Rewrite an append-only agent-evolved kernel file into kernel families plus a route table](<./consolidate-agent-evolved-kernel-file.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)

<!-- END GENERATED REFERENCES -->
