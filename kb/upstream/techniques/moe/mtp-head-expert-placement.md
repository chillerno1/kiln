---
id: mtp-head-expert-placement
name: MTP-layer expert placement
category: moe
secondary_categories:
  - speculative
  - offload-memory
summary: Treat the MTP draft block's 512 routed experts as one more routed layer in the placement
  plan, backed by the RAM arena and eligible for the main GPU's adaptive cache but kept out of the
  slow-link GPU's fixed store; pinning them all on the main GPU is an opt-in that trades verify
  cache space for draft speed.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K
  - 128 GB DDR4-3200 (the test machine)
hardware_features:
  - asymmetric PCIe links (Gen4 x16 vs Gen3 x4)
  - pinned host RAM arena
model_features:
  - MTP head with its own full 512-expert MoE (separate 4 bpw experts)
  - MoE top-10 of 512
models:
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - multi-gpu-tiered-expert-placement
  - adaptive-gpu-expert-cache
  - native-mtp-chained-self-speculation
  - miss-burst-adaptive-swap-budget
  - overlapped-expert-cache-swap-timing
  - mtp-layer-identity-hessian-quant
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Draft chain x4 2.30-2.50 ms with 0.00 CPU cold experts per draft step on the test machine
  - project: qfnx
    status: opt-in
    date: 2026-12-08
    result: -0.5 ms per draft chain but +0.8 ms per verify (local measurement), so left off
lineage:
  origin: Original to qfnx. The research pass NEO_ENGINES_RESEARCH_V2 section 2.2 proposed pinning the
    hottest 384-512 MTP experts on GPU1 or on dedicated GPU0 slots; the profile showed no CPU stalls
    in the draft chain, so that proposal was not adopted.
  credit:
    - qfnx agent swarm (the project team)
  confidence: high
  source_urls: []
---

## What it does

Qwen3.8-Flash-Next ships an MTP (multi-token prediction) head that is a full MoE block with its own 512 routed
experts. qfnx drafts 4 tokens per step by running that block 4 times in sequence, then verifies. Because drafting is
sequential, any draft step that has to wait for the CPU to compute a cold expert adds its whole wait to the step.
The question is where those 512 extra experts live in qfnx's three-tier layout (fixed store on GPU1, adaptive cache
on GPU0, CPU-computed RAM arena; see [multi-gpu-tiered-expert-placement](<./multi-gpu-tiered-expert-placement.md>)).

qfnx's answer is to place them like a 49th routed layer: ranked with the main layers, backed by the RAM arena, and
eligible for GPU0's adaptive cache, but never put in GPU1's fixed store, whose 22 GiB budget is sized for the 48
main layers.

## How it works

`ExpertRank::with_mtp_layer(num_layers, num_experts)` in `qfnx-core/src/placement.rs` returns the calibration rank
extended by one routed layer at index `num_layers` (48). Counts come from an optional `mtp` entry in
`calib/expert-rank.json`. If that entry is missing or all zero, every MTP expert gets the average per-expert count
of the busiest main layer (`per_layer_total / num_experts`, at least 1). For rank files that carry only an order (no
counts), the MTP layer is appended at the cold end. `PlacementPlan::build_with` then fills tiers by byte size as
usual, with an option that excludes layer 48 from GPU1.

The result is that hot MTP experts compete for GPU0 cache slots on equal terms with main-layer experts, and the
adaptive cache's decayed usage counts pull in whichever MTP experts the current conversation drafts with.

An alternative, `mtp_experts_gpu0` in `qfnx-cuda/src/engine/config.rs`, pins all MTP experts on GPU0 at load
(`engine/mod.rs` lines 337 and 434). It defaults to `false`.

## Why it fits the hardware and the model

On the test machine, GPU1 sits on a PCIe 3.0 x4 chipset link and holds a fixed set that is never swapped. Putting MTP experts
there would take slots from the hottest main-layer experts, which every token needs, to serve a block that runs only
during drafting. GPU0, on PCIe 4.0 x16, already swaps experts after each step, so letting MTP experts into its cache
lets the drafting working set follow the conversation. Pinning all 512 on GPU0 removes any chance of a CPU wait in
the draft chain, but those slots are then unavailable to the verify pass, which routes up to 5 tokens through 48
main layers.

## Results

| Variant | Conditions | Result |
|---|---|---|
| MTP as layer 48, arena + GPU0 cache (default) | the test machine, live profile | 4-step draft chain 2.30-2.50 ms, 0.00 CPU cold experts in the draft chain |
| `mtp_experts_gpu0 = true` | local measurement | draft chain about 0.5 ms faster, verify about 0.8 ms slower; net loss, left off |
| Pin hottest 384-512 MTP experts (0.9-1.18 GiB) on GPU1 or dedicated GPU0 slots | research proposal | not built: the draft chain already had no CPU stalls |

## Tradeoffs and pitfalls

- **Missing MTP counts.** The first `calib/expert-rank.json` had no MTP entry, so every MTP expert got average
  usage. That is why `with_mtp_layer` needs the uniform fallback, and why placement quality for MTP depends on the
  adaptive cache learning at run time rather than on calibration.
- **Pinning moves the cost.** Draft-chain time saved by pinning shows up as verify time lost, because verify cache
  slots shrink. Measure both halves of a speculative step before pinning anything for the drafter.
- **Research proposals need a profile first.** The research pass predicted CPU stalls in `run_draft` from reading
  `step.rs` (`enqueue_draft` passes `has_g1 = false`), but the measured draft chain had none.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Overlapping expert-cache swaps with the decode step](<./overlapped-expert-cache-swap-timing.md>)
- [MTP draft layer quantized with an identity Hessian at higher bits, plus a calibrated draft vocabulary](<../quant-calibration/mtp-layer-identity-hessian-quant.md>)

<!-- END GENERATED REFERENCES -->
