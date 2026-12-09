---
id: fused-moe-routing-dispatch-chain
name: Fused MoE routing and dispatch chain for prefill
category: moe
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: "Shorten the prefill MoE glue between the router and the grouped expert GEMMs: let the
  existing single-CTA route scan publish the grouped-GEMM problem shapes and pointers (dropping the
  fill_groups launch before each cohort GEMM), and run gather and SwiGLU on persistent grids over
  only this rank's local rows; collapsing the whole turn-1 chain (RMSNorm, routing, three sort
  kernels, plan, gather) into two fused kernels lost and was killed."
hardware:
  - H200 (sm_90a)
hardware_features:
  - single-CTA 1024-thread scan
  - persistent grids
  - grouped GEMM device-side descriptors
model_features:
  - MoE 256 experts top-8 with EP-local expert subset (about 1/6 of slots local)
  - RMSNorm before routing
models:
  - Muse Spark challenge model (prefill_layer)
bottleneck: latency/launch
related:
  - device-side-counting-sort-route-grouping
  - trtllm-fused-routing-glue-kernels
  - in-gemm-routing-no-prep-kernel
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - deepgemm-masked-grouped-gemm-topk-slots
  - fused-router-topk-publish
  - early-pre-expert-norm
  - deferred-rmsnorm-into-consumer-gemm
  - predict-confirm-kill-lever-budget
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v25 persistent gather / SwiGLU over local rows: first turn -98 / -95 / -120 / -111 us, turn
      4 -23 / -14, +0.76% board, kept in bundle v26; fused turn-1 chain v45 +5 us and v45b +62 us,
      killed; Codex descriptor-publication version correct, not promoted; H200"
lineage:
  origin: Original to the Muse kernel team (Dev D's v25 / v45 and Codex's sort-publish and local-rows
    candidates); no outside source cited.
  credit:
    - "Muse kernel team: Dev D"
    - Codex candidate workers (prefill-sort-publish-v1, prefill-local-rows-v1)
  confidence: medium
  source_urls: []
---

## What it does

In the Muse `prefill_layer` board, the MoE half of a layer is a chain of small kernels before any expert math runs:
RMSNorm, routing, three native sort kernels that group routes by expert, a plan kernel, an activation gather, and a
`fill_groups` launch before each of four cohort GEMMs. Each `fill_groups` publishes 32 dynamic problem shapes and the
activation and output pointers for its GEMM, all computed from counts and row starts the sort already had. At turn 1
(short prompts) the routing chain alone took about 22.6 us, mostly latency.

The technique attacks this glue two ways. The kept part is modest: have the route scan publish the GEMM descriptors
itself and run gather and SwiGLU only over the rows this rank owns. The ambitious part, collapsing the whole chain into
two fused kernels, lost and was killed, and the reasons are the useful lesson.

## How it works

**Descriptor publication from the route scan (Codex `prefill-sort-publish-v1`).** The single 1024-thread scan CTA
already computes final per-expert counts and row starts in its 33-bin shared arrays. After the counts are final, it also
writes the four cohort GEMMs' descriptors: 128 problem shapes of 12 bytes and 256 pointers of 8 bytes (3,584 logical
descriptor bytes), with typed shapes, strides and 64-row boundaries, and zeroes for empty groups. That removes four small
launches and their repeated count and prefix loads. The intent file required uniform scan barriers, distinct live
context allocations, no spills, and unchanged GEMM tiles (168 registers, zero spills) as preconditions.

**Local-row-only gather and SwiGLU (`prefill-local-rows-v1`, Dev D's v25).** Under expert parallelism only a fraction of
(token, slot) routes land on this rank: 1,015-1,117 local of 6,024 slots at 753 tokens, and 23,372-23,798 of 131,072 at
16K tokens. The old gather and SwiGLU launched one program per (token, slot) and let nonlocal programs exit immediately.
v25 instead runs both on persistent grids that iterate only over local rows, and v25b adds the CUTLASS-path SwiGLU.

**Fused turn-1 chain (v45, rejected).** Replace RMSNorm, routing, the three csort kernels, plan and gather with:

- `route_rms_k`: per-token routing plus the RMS factor;
- `place_gather_k`: a per-CTA-redundant 33-bin prefix, atomic placement, the plan, and the gather with RMSNorm applied
  during the gather, so the normalized `xn` is never written;
- a memset.

v45b tried warp-only routing and hierarchical placement in 256-route CTA chunks.

## Why it fits the hardware and the model

Top-8 of 256 experts with EP means most route slots are not local, so per-slot grids waste most of their programs;
iterating local rows matches work to what exists. Device-side descriptors fit grouped GEMMs whose shapes are dynamic per
call. Fusing small kernels pays only if the fused kernel keeps the parallelism the separate kernels had: in v45 the
argmax became block-wide syncs and all placement funneled through one hot global counter, and in v45b only 24 CTAs
carried the 25 MB normalized gather, so H200's bandwidth went unused.

## Results

| Variant | Result | Conditions | Status |
|---|---|---|---|
| v25 persistent glue over local rows (vs v23) | first turn -98 / -95 / -120 / -111 us, turn 4 -23 / -14, turn 1 -3 / 0; +0.76% board (priced -350 us per first-turn case, +2.3%) | H200, fast-prefill-9304c228568c, paired, all 8 cases | kept in bundle v26 as a correct, free gain |
| Codex descriptor publication / local rows | passed correctness; timings not promoted | H200 | candidate |
| v45 fused turn-1 chain (vs v43) | turn-1 sliding 0.990 [0.988, 0.992] (+5 us), full 0.994; route_rms_k 11.3 + place_gather_k 14.3 = 25.6 us vs the old chain's 23.0 | H200 | killed |
| v45b warp-only routing, hierarchical placement | 0.899 [0.891, 0.906] (+62 us), full 0.955 | H200 | killed |

The v25 result also corrected the team's model: removing idle per-slot programs was a small part of the glue's excess;
the rest is the kernels' own traffic.

## Tradeoffs and pitfalls

- A fused kernel that serializes on block-wide syncs or one global atomic counter is slower than the chain it
  replaced; v45 lost 5 us that way.
- Fusing the gather into fewer CTAs starves bandwidth: v45b's 24 CTAs moving 25 MB lost 62 us.
- Price before building. v25 was priced at -350 us per first-turn case and delivered about -100 us; the first-turn
  sliding gain (-95 us) sat right at the 100 us kill line.
- The turn-1 glue line was killed by its own stated rule: the first build missed the 15 us kill line and the one fix
  iteration did not save at least 10 us. Write the kill rule before starting.
- Descriptor publication must keep the scan at 1,024 threads without spills; the added stores and shape updates must
  fit the scan CTA's register budget.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [TensorRT-LLM Muse glue kernels: one-kernel routing, 3xTF32 router, fused head norm + gate, norm fused with combine](<../launch-fusion/trtllm-fused-routing-glue-kernels.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<./fused-router-topk-publish.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<../launch-fusion/early-pre-expert-norm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<../launch-fusion/deferred-rmsnorm-into-consumer-gemm.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)

<!-- END GENERATED REFERENCES -->
