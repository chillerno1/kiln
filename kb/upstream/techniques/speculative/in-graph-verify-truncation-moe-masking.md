---
id: in-graph-verify-truncation-moe-masking
name: Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking
category: speculative
secondary_categories:
  - moe
  - launch-fusion
summary: Compute on the GPU how many draft rows are likely to survive (cumulative draft probability
  below tau), write that length to device memory, and have the fixed-width verify graph make the cut
  rows copy the last kept row's expert ids so MoE dedup skips their expert loads while shapes and
  the captured graph stay the same; q4x's VL1 shipped it with tau 0.12 on Qwen4-35B-A3B.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no P2P)
  - 8x H200 (planned)
hardware_features:
  - CUDA graphs with device-side control (length read from device memory)
  - MoE unique-expert dedup kernel
model_features:
  - MoE top-8 routed experts with per-step expert dedup
  - DFlash2 block drafter with top-16 per-position candidates and a Markov selector walk
  - Gated DeltaNet state replay
models:
  - Qwen4-35B-A3B
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 (planned)
bottleneck: memory bandwidth
related:
  - confidence-early-stop-drafting
  - cost-model-per-step-draft-length
  - unique-expert-dedup-token-grouping
  - dflash-candidate-selector-markov-walk
  - dflash-block-diffusion-drafter
  - cuda-graphs-per-verify-width
  - graph-capturable-device-side-params
  - replay-ssm-verify-rollback
  - verify-window-by-batch-size
  - fused-sharded-draft-head-topk
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B: tau 0.12 Pareto winner with no acceptance drop, rust 353.4 / py
      348.8 / prose 284.8 tok/s at 10.87-11.57 ms/step (tau 0.15: py 366.3 at 10.97 ms/step); unique
      experts ~48 -> ~18-24 on low-confidence turns; v0.1.4 live prose T=0 217.8 -> 298.7 tok/s with
      the rest of Wave 5"
  - project: muse-serving
    status: planned
    date: 2026-11-15
    result: "8x H200, Muse Spark + DFlash2: estimated +1.5% at 1 user, +1.3-1.8% at 4, +0.5-1.2% geomean
      (unmeasured); blocked on a rules question"
lineage:
  origin: "Alssndr0's campaign_vl1.py / campaign_vl3.py SGLang patches for Qwen4-35B-A3B on DGX Spark
    (device-side adaptive verify length) and Atlas-Inf/atlas PR #483; the acceptance estimator and
    row-budget ideas the Muse team priced are vLLM PR #52228 (head-free estimator) and Tencent's
    D-Cut (arXiv 2607.14647)."
  credit:
    - Alssndr0 (qwen4-35b-a3b-spark)
    - "Atlas-Inf (atlas PR #483)"
    - Enntity (sparkmodelbench runner board)
    - "@jmacftw (Jason McCartney, tweet that pointed to the board)"
    - "vLLM contributors (PR #52228)"
    - Tencent (D-Cut)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2607.14647
    - https://github.com/Alssndr0/qwen4-35b-a3b-spark
    - https://github.com/Alssndr0/qwen4-35b-a3b-spark/blob/main/files/sglang/srt/layers/moe/campaign_vl1.py
    - https://github.com/Atlas-Inf/atlas/pull/483
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/sgl-project/sglang/pull/44866
    - https://github.com/vllm-project/vllm/pull/52228
    - https://vllm.ai/blog/2026-10-14-adaptive-verification-online-estimator
---

## What it does

A block drafter proposes a fixed number of tokens (DFlash2 in q4x: 8 per step), and the verify step is captured as
one CUDA graph of that width. On hard text only 2-3 of the 8 drafts survive, but the verify still routes all 8
rows through the MoE layers, and on Qwen4-35B-A3B every row brings up to 8 new experts whose weights must be
streamed. Shrinking the verify to the likely-accepted rows saves that bandwidth, but changing the row count per
step would need a graph per width, a host round trip to pick one, or ragged kernels.

This technique keeps the graph at full width and makes the cut rows cheap instead. The drafter's own confidence
decides on the GPU how many rows to keep; the router then gives every cut row the same experts as the last kept
row, so the expert-dedup pass sees no new experts and loads nothing extra. Output is unchanged: the cut rows would
have been discarded anyway, and the accept logic never looks past the kept length.

## How it works

1. **Survival walk (q4x `df2_selector_walk_i4`, one CTA of 512 threads; an nsys trace before VL1 was added measured
   the walk at 14.4 us).** The DFlash2 candidate selector
   walks the 8 positions left to right over each position's top-16 conditional softmax (see
   [dflash-candidate-selector-markov-walk](<./dflash-candidate-selector-markov-walk.md>)). It multiplies the chosen candidates' probabilities into a cumulative
   survival probability. At the first position m where survival drops below `Q4X_VL1_TAU` (default 0.12), it writes
   `LEN[0] = m + 1` to device memory, clamped below by `Q4X_VL1_MIN` (default 2).
2. **Routing mask.** In `router_topk8_publish`, rows t >= LEN[0] copy row LEN[0]-1's expert ids. The unique-expert
   pass `moe_group_unique_experts` then collapses them: ~48 unique experts drop to ~18-24 on low-confidence turns.
3. **Early exits elsewhere.** The GDN, Q80P and MoE kernels take an optional `active_t_dev` pointer and treat
   rows `t >= active_t` as inactive (`moe.cuh` line ~336: `active_t = max(1, min(T, *active_t_dev))`), so Gated
   DeltaNet replay and other per-row work also shrink.
4. **Same graph.** Shapes never change, so the one captured M=8 graph serves every verify length without
   recapture or host sync.

The Muse serving variant (planned, not built) masks cut rows only from expert routing, keeping attention and dense
shapes fixed, because a compact ragged verify had fallen back to a slow FA3 path (2.4 ms at 32 users). Its row
budget would come from vLLM PR [#52228](<https://github.com/vllm-project/vllm/pull/52228>)'s head-free acceptance estimator, which fits each row's acceptance chance from
the drafter's top-1 probability (AUC 0.834, vs 0.819 for DSpark's trained acceptance head), shared across the
batch as in Tencent's D-Cut. The plan was to replay logs offline first: drafter top-1 probability and acceptance per
position, plus active experts per rank.

## Why it fits the hardware and the model

It needs an MoE target with an expert-dedup step: the cost of a verify row is mostly the new experts it touches,
and duplicating expert ids makes that cost zero without touching tensor shapes. On a dense model the trick saves
only per-row compute, which at small M is nearly free, so it would not pay. It needs a drafter whose probabilities
are calibrated well enough that cumulative probability predicts survival; DFlash2's top-16 conditional softmax was.
On 2x RTX 3090 with experts streamed over PCIe, each unique expert avoided is real time.

## Results

| conditions (q4x, 2x RTX 3090, Qwen4-35B-A3B, DFlash2 block 8) | result |
|---|---|
| tau 0.15 | py 366.3 tok/s at 10.97 ms/step |
| tau 0.12 (chosen) | no acceptance drop; rust 353.4, py 348.8, prose 284.8 tok/s at 10.87-11.57 ms/step |
| unique experts on low-confidence turns | ~48 -> ~18-24 |
| projected saving | 400-800 us per step on prose and hard turns |
| v0.1.4 live prose T=0 (VL1 plus the rest of Wave 5: fused 40K draft head, ReplaySSM, Q80P 2-GPU lm_head, GPU1 pre-launch) | 217.8 -> 298.7 tok/s (+37%); VL1 alone not isolated |

Muse serving's estimate for the routing-only variant on 8x H200: +1.5% at 1 user, +1.3-1.8% at 4 users, +0.5-1.2%
geomean. Tencent's D-Cut reported Hy3-295B on 8xH20 at 32 users at 2.48x vs 2.33x for a fixed 8-token DFlash (+6.4%).

## Tradeoffs and pitfalls

- **Cut rows still write state.** In q4x the skipped rows kept writing their K/V into the DFlash2 context ring,
  which poisoned live slots once the context passed 2,048 tokens. the tested revision (v0.1.5) guards the ring wrap under
  VL1. Every kernel that writes persistent state must respect the active length, not only the MoE.
- **Clamp the minimum.** `Q4X_VL1_MIN=2` keeps at least the anchor plus one draft; a too-aggressive tau gives up
  acceptance (tau 0.15 was faster on py but 0.12 was the setting with no acceptance drop across workloads).
- **Rules exposure.** Under the Muse challenge's rules, dropping expert work for rows whose outputs go unused might
  count as forbidden work skipping, so the team held it for a ruling.
- **Ragged alternatives are worse.** Compact verify with variable row counts fell back to a ragged FA3 path costing
  2.4 ms at 32 users; the fixed-shape mask avoids that.
- The other leaders' tricks the Muse note surveyed (sgl-muse-mega megakernel at 1,109 tok/s at 1 user on GB300,
  MegaMoE, TileRT, Humming FP8 MoE, TF32 router) needed SM103/FP4 tensor cores or numerics the rules banned.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](<https://arxiv.org/abs/2607.14647>)
- [Alssndr0/qwen4-35b-a3b-spark-sglang](<https://github.com/alssndr0/qwen4-35b-a3b-spark-sglang>) — [Citation 1](<https://github.com/Alssndr0/qwen4-35b-a3b-spark>), [Citation 2](<https://github.com/Alssndr0/qwen4-35b-a3b-spark/blob/main/files/sglang/srt/layers/moe/campaign_vl1.py>)
- [qwen4-35b-a3b: integrate #462–#470 with main, gfx1151 strict-boot fix](<https://github.com/Atlas-Inf/atlas/pull/483>)
- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [\[Feat\] speculative: Online acceptance estimator for DSpark confidence-scheduled verification](<https://github.com/sgl-project/sglang/pull/44866>)
- [\[Model Runner V2\]\[Spec Decode\] Adaptive Verification without a confidence head](<https://github.com/vllm-project/vllm/pull/52228>)
- [Adaptive Verification Without a Confidence Head](<https://vllm.ai/blog/2026-10-14-adaptive-verification-online-estimator>)

## Related techniques

- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<./fused-sharded-draft-head-topk.md>)

<!-- END GENERATED REFERENCES -->
