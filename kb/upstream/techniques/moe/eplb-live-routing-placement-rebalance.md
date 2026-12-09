---
id: eplb-live-routing-placement-rebalance
name: EPLB expert placement rebalance from live routing
category: moe
secondary_categories:
  - multi-gpu
  - serving-system
summary: "Rebalance which experts live on which expert-parallel rank from the server's own
  all-reduced routing counts on served traffic, and rewrite the model's expert-to-slot maps in place
  so forwards carry no id-mapping kernel; the busiest rank's expert time, not all-reduce bandwidth,
  sets the multi-GPU MoE wait, so placement is the lever. Planned follow-ups: co-activation-aware
  placement, non-blocking one-layer-per-step moves, and FreeBalance-style swaps."
hardware:
  - H200 SXM (sm_90a) 8x NVLink node
hardware_features:
  - NVLink peer-to-peer bulk weight moves (torch.distributed P2P)
  - all-reduce of route counts
model_features:
  - MoE 256 experts top-8, 32 per rank under EP8
  - MoE expert load skew
  - two BF16 expert edge layers (0 and 61)
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - offline-expert-placement-estimate-test
  - per-step-expert-replica-assignment
  - multi-gpu-tiered-expert-placement
  - hot-expert-grid-split
  - prefill-helper-experts-p2p
  - expert-tensor-parallelism
  - device-side-counting-sort-route-grouping
  - routing-precision-changes-expert-load
  - early-eot-output-gate
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Kept in the final stack: one-shot rebalance on live traffic moved 99.5% of experts in 0.07
      s (smoke test); removing placement + rebalancing slowed walls 51.90% / 1.52% / 1.46% / 1.61%
      at 1 / 4 / 16 / 32 users; earlier stock eplb2 only +0.7% (prefill TTFT -5.1% / -6.4% but
      decode +0.41 ms/cycle)"
lineage:
  origin: "DeepSeek's EPLB (expert-parallel load balancer) as integrated into SGLang
    (eplb_algorithms.rebalance_experts, ExpertLocationUpdater, expert distribution recorder),
    adapted by the Muse serving team to its rank-local W4A16 expert path. Planned refinements cite
    MoETuner (arXiv 2502.06643), Occult (ICML 2025), vLLM PR #22179 async EPLB, SGLang PR #45282 and
    FreeBalance (arXiv 2608.14205)."
  credit:
    - DeepSeek (EPLB)
    - SGLang / LMSYS (large-scale EP with EPLB)
    - vLLM contributors (#22179)
    - SGLang contributors (#45282)
    - MoETuner, Occult and FreeBalance authors
    - "Muse serving team: Dev D (eplb, eplb2, eplb3), Dev A (a2 cleanup)"
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2502.06643
    - https://arxiv.org/abs/2608.14205
    - https://github.com/sgl-project/sglang/pull/45282
    - https://github.com/vllm-project/vllm/pull/22179
    - https://icml.cc/virtual/2025/poster/43659
    - https://lmsys.org/blog/2025-05-05-large-scale-ep/
    - https://lmsys.org/blog/2026-08-19-deepseek-v4-pro-engine-optimization-h20/
---

## What it does

Under expert parallelism each GPU holds a fixed slice of the experts (32 of 256 per rank under EP8 for Muse Spark), and
every MoE layer ends in an all-reduce that cannot finish until the slowest rank finishes its experts. Routing is skewed,
so with a static placement one rank is regularly busier than the others. The Muse serving team's decode timing model
(2026-11-17) found that the wait in the post-MoE all-reduce equals the busiest rank's expert time minus the mean, that
this costs 1.2-1.6 ms per decode cycle, and that making the all-reduce transfer itself faster could save at most
0.3-0.8 ms. In prefill the same skew made the busiest rank set the pace at 77.8 ms per chunk, and decode carried
1.4-1.96 ms per cycle of last-rank wait.

EPLB measures how often each expert is routed to, solves for a placement that evens out per-rank load, and moves
expert weights between ranks to match. The Muse version does this once, from counts collected on the requests the
server is actually serving, and then rewrites the model's expert-to-slot tables so normal forwards pay nothing.

## How it works

**Stock SGLang EPLB on Muse (eplb, Nov 13).** Stock EPLB was not wired for Muse at all, but its parts fit Muse's mode.
With `--moe-a2a-backend none`, SGLang resolves `--ep-dispatch-algorithm dynamic` with a rank-invariant pick (all ranks
see the same tokens and sum partial outputs). The `stat` recorder counts physical expert ids per pass and all-reduces
them; the solver is `eplb_algorithms.rebalance_experts`; and `ExpertLocationUpdater` exchanges rows of per-expert
tensors between ranks over torch.distributed P2P. Dev D's 79-line patch added
`get_model_config_for_expert_location`, mapped router ids with `topk_ids_logical_to_physical` and called the
recorder's `on_select_experts` in `_forward_experts`, and exposed `expert_weights_by_slot()` for the Marlin and SM90
W4A16 layouts (weights, block scales, global scales: 27 MiB per expert, 864 MiB per layer per rank). A single-GPU check
that permuted slots through `expert_weights_by_slot()` and remapped ids was bit-identical at 8, 4,096 and 16,384 tokens;
a control without remapping differed by 17-68, proving the exchanged list is the complete per-expert state.

**eplb2.** Run 10 showed the problem with stock EPLB: prefill got faster (602 vs 636 ms per 16K chunk at 32 users) but
decode got slower, because the stock recorder hook (about 8 kernels) and the dynamic id mapping (about 8 kernels) ran in
every MoE layer of every captured decode step, about 1,000 extra kernels per cycle. eplb2 made the dynamic pick a single
lookup when there are no redundant experts, recorded routes only for forwards of at least 1,024 tokens
(`_EPLB_RECORD_MIN_TOKENS`), and skipped a rebalance when the window recorded nothing.

**eplb3.** Experts take logical ids. After each rebalance `update_expert_location_with_recovery` calls the model's
`on_expert_location_updated`, which rewrites `_expert_map` and `_w4a16_local_map` (physical id to local slot) in place
for the exchanged layers. A forward then has no id-mapping kernel at all; only recorded passes of 1,024 tokens or more
map ids, for the recorder. The a2 cleanup by Dev A switched to rebalancing once, from the model's own policy, after
12 x `chunked_prefill_size` tokens of served prefill, with plain `--enable-eplb`. Every rank refits at the same step
from all-reduced counts. A faster bulk move (one chunk of 256) moved the same bytes in 0.297 s against 1.214 s stock in
a component pass. The reason stock is slow: `expert_location_updater._execute_p2p_ops` sorts the moves by logical id
and runs `batch_isend_irecv` over 32 logical experts at a time, waiting after each batch, so 8 waits per layer x 60
layers = 480 batches (about 1.9 ms each, ~49 GB/s per rank for ~47.5 GB). Each production expert slot moves four
tensors (packed gate_up 18,874,368 B, packed down 9,437,184 B, two FP32 global scales). Claude W2's Nov 16 kill test
(`devs/claude-w2/eplb_fast/bench_v2.py`, 8x H200, exact next5l patch, all 60 layers x 32 slots in per-layer
symmetric buffers, 7 of 8 experts moved, every move byte-checked) gave slowest-rank medians of 1.214 s for stock,
0.281 s for copy-engine pulls from the owners' symmetric banks over 4 copy streams into a one-layer scratch with a
symmetric barrier per layer, and 0.297 s for stock with a chunk of 256. Both cleared the registered GO line (<= 0.3 s
byte-exact); by the rule's own clause the default change, not the copy-engine path, was the build. It stayed a
synthetic component result (serving_eligible false), since a serving win needs the real rebalance lifecycle.

**Rules constraint.** The supervisor ruled (Nov 14, 2:40 AM) that counts may only come from requests being served,
which makes this generic load balancing. Fitting a placement on an offline or stored workload would key on the hidden
scoring workload and is disallowed. Warm-up requests are ordinary traffic and get counted.

**Planned refinements (not built).**

- *Co-activation-aware placement.* A decode expert costs about 6.5 us whenever it is active, so the EP wait is set by
  the rank with the most active experts in a step. Balancing per-expert activation probability ignores experts that fire
  together. Keep 1,024 steps of 256-bit active masks per layer and let a `swap_refine` search minimize the measured
  per-step maximum directly, fitting on half the steps and scoring on the other half (needs
  `--expert-distribution-recorder-mode per_token`). Kill line: under 0.15 ms/cycle better than the probability fit at
  4 users. Estimated +0.4-0.7% geomean. It targets the EP imbalance wait at 1-16 users, including about 0.7 ms per
  layer left unexplained at 16 users. The same note pairs it with a combine change (B2): during the wait each rank
  pushes its finished 2 MB partial to the multicast address, then sums the 8 local copies in rank order in FP32 once
  the last one lands, estimated to cut the combine tail from 12.6 + 8.4 to about 8-10 us per layer at 32 users.
- *Non-blocking rebalance.* Move one layer per step on a side stream into pre-allocated, fixed-address staging (CUDA
  graphs capture weight addresses), and switch every rank's maps on the same pass. vLLM [#22179](<https://github.com/vllm-project/vllm/pull/22179>) (async EPLB, merged Nov
  2025): bind the stream to the device, every rank waits for each layer's transfer and all-reduce or the job deadlocks,
  update the map right after each layer. SGLang [#45282](<https://github.com/sgl-project/sglang/pull/45282>): NCCL on a side stream deadlocked DeepGEMM's MoE kernel because
  NCCL held SMs the MoE launch needed; it now uses one-sided Mooncake reads that use no SMs (about 0.5 GB staging per
  layer) and a per-pass all-reduce. Bounded at +0.2-0.45%, and only if truly non-blocking (Dev D's devd-stream2).
- *FreeBalance.* Swap experts between EP ranks during attention for long prefill, from early routing prediction, with
  no replicas: the paper reports max/mean rank load -32.8% and prefill latency -13.1% without EPLB's memory cost.

## Why it fits the hardware and the model

On one 8x H200 NVLink node, moving 27 MiB experts between GPUs is fast, and the all-reduce is cheap enough that skew,
not bandwidth, dominates. Muse's router concentrates load on some experts, so the max/mean ratio under a static
placement is large; at 1 user, where a decode step touches few experts, the busiest rank is especially exposed (removing
placement cost 51.90% at 1 user). Because Muse's W4A16 path already indexes experts through a physical-id-to-local-slot
table, a rebalance can be absorbed into that table with no per-forward cost.

## Results

| Version | Result | Conditions |
|---|---|---|
| eplb (stock, run 10) | 2.124 vs 2.122 score; prefill -5.3% per chunk at 32 users; decode ms/token p50 11.24 vs 10.05 at 16 users; five rebalances (1.03 s, then 0.42 s each) | 8x H200, Modal container, 16 / 32 users |
| eplb2 (run 11) | 16 users x0.991, 32 users x1.023 tok/s/gpu, mean +0.7% against a +1.5% kill line; last first-turn TTFT -5.1% / -6.4%; +0.41 ms per decode cycle from the mapping kernel; about 2 s at 16 users unattributed | same container A/B; superseded |
| eplb3 + a2 one-shot | moved 99.5% of experts in 0.07 s in the smoke test; kept in the final stack | 8x H200 |
| Removal screen | removing placement + rebalancing slowed walls 51.90% / 1.52% / 1.46% / 1.61% at 1 / 4 / 16 / 32 users | short screen |
| Stock solver offline check | fitted on the first 32 forwards of run 9's counts: held-out wait 0.203 vs 0.564 trivial; moves 87.5% of experts (about 47 GB exchanged per rank) | route_counts_holdout.py |
| Fast move | one chunk of 256: 0.297 s vs 1.214 s stock; copy-engine pulls 0.281 s; 47.56 GB moved per rank | component pass, 8x H200, lium-rig-claudew2-eplb-fast2-1116-032634 |
| Upstream prior: LMSYS DeepSeek-V4-Pro on H20 (Aug 2026 blog) | EPLB from measured routing +13.5%; fusing SwiGLU with quantization +44% per GPU in DP32-EP32; MoE-TP chosen over MoE-EP for prefill because expert skew creates stragglers | read by Muse Dev 3's literature subagent on 2026-10-23, not reproduced |

## Tradeoffs and pitfalls

- `--enable-eplb` also flips `ep_dispatch_algorithm` from unset to dynamic: two changes in one A/B (LESSONS 104).
- Costs 0.7 GB of memory headroom.
- The one-shot rebalance pauses serving for about 1.06 s. It lands inside a scored run's first 1-user repetition, and
  inside different user counts of different check jobs, so only compare a 32-user check with a 32-user check.
- Stock EPLB's per-forward recorder and id-mapping kernels cost about 1,000 kernels per decode cycle inside graphs;
  fold the placement into the slot tables instead.
- The stock solver does not limit movement: later rebalances may move as many bytes as the first.
- Early rebalances fitted on warm-up routes (the first came 10 s before the 16-user rung), yet the warm-up placement
  still made first-turn prefill 5% faster.
- Stock EPLB rejects Marlin on Hopper (SGLang #49728) and stock flags alone failed at startup.
- The two BF16 expert layers (0 and 61) keep their placement: the updater sizes one scratch copy from the first layer
  for all layers, and the BF16 layout differs. The TRT-LLM layout is not covered.
- Under sequence parallelism each rank records its T/8 rows, but replicated forwards are counted by all eight ranks and
  weigh 8x in the summed counts.
- Moving an expert changes the BF16 rounding of per-rank partial sums before the all-reduce, so a lossless claim needs a
  rules check (noted for FreeBalance; applies to any rebalance). The SM90 multi-launch slot path at 256-2,048 tokens
  differed in 0.1-0.3% of elements by one BF16 step after a permutation.
- Placement fitted on stored or offline traffic is disallowed under the challenge rules; count only served requests.
- **Split the decode wait before pricing placement for it.** Dev B's clock-free measure on run 23's decode traces
  (Nov 14): for each layer, the busiest rank's segment time minus the mean rank's, summed over 62 layers. Of 1.48 ms
  per cycle at 1 user (1.69 at 4 users), 0.97 (1.14) repeated per (layer, rank) in a split-half test (busiest rank
  picked on half the cycles, measured on the other half), 0.44 (0.48) was per-step routing variance that no static
  placement can touch, and 0.07 was rank jitter measured on the attention and dense segment where every rank does
  identical work. At 1 user about 64 routes land on 256 experts, and uniform sampling alone puts about 3.7 extra active
  experts (about 24 us at 6.5 us per active expert) on the busiest rank of a layer. The repeating part came from decode
  routing (the 1- and 4-user traces correlate at 0.83), but prefill route counts predicted it at only 0.31-0.50
  correlation, so eplb3's prefill-fitted placement leaves about 0.9 / 1.0 ms of it. Removing every repeating
  microsecond bounded at +4.2% (1 user) and +2.4% (4 users), about +1.8% geomean (+1.2% realistic), under the +3% bar,
  so decode-step placement was not built.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MoETuner: Optimized Mixture of Expert Serving with Balanced Expert Placement and Token Routing](<https://arxiv.org/abs/2502.06643>)
- [FreeBalance: Pre-Routing Online Moe Load Balancing via Residual Workload Prediction](<https://arxiv.org/abs/2608.14205>)
- [\[Feat\] eplb: Non-blocking expert rebalance](<https://github.com/sgl-project/sglang/pull/45282>)
- [\[EPLB\] Optimize EPLB for Async Rearrange Experts](<https://github.com/vllm-project/vllm/pull/22179>)
- [ICML Poster Occult: Optimizing Collaborative Communications across Experts for Accelerated Parallel MoE Training and Inference](<https://icml.cc/virtual/2025/poster/43659>)
- [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](<https://lmsys.org/blog/2025-05-05-large-scale-ep/>)
- [Pushing the Limits of Serving DeepSeek-V4-Pro](<https://lmsys.org/blog/2026-08-19-deepseek-v4-pro-engine-optimization-h20/>)

## Related techniques

- [Offline expert placement estimate test from real routing ranks](<../methodology/offline-expert-placement-estimate-test.md>)
- [Per-step expert replica and token-split assignment](<./per-step-expert-replica-assignment.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<../multi-gpu/prefill-helper-experts-p2p.md>)
- [Expert tensor parallelism instead of expert parallelism](<../multi-gpu/expert-tensor-parallelism.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<./routing-precision-changes-expert-load.md>)
- [Per-request early-EOT output gate vs stock](<../methodology/early-eot-output-gate.md>)

<!-- END GENERATED REFERENCES -->
