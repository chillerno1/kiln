---
id: single-cb-pingpong-speculative-rollback
name: Single-command-buffer speculative loop with ping-pong recurrent banks and deferred rollback
category: metal4-nax
secondary_categories:
  - speculative
  - launch-fusion
  - linear-attention-ssm
summary: "Execute deferred previous-step state rollback, multi-token draft (MTP/DFlash2/DSpark), on-GPU token stitch, all target decoder visits, and parallel softcap argmax inside a single MTLCommandBuffer using 2-bank ping-pong conv/recurrent states for 200/200 bit-exact speculative parity."
hardware:
  - Apple M5 Ultra (64 GPU cores, 256 GiB unified memory, Metal 4.0)
hardware_features:
  - Single MTLCommandBuffer + single MTLComputeCommandEncoder
  - Hardware GPUStartTime / GPUEndTime timestamps
model_features:
  - Hybrid Gated DeltaNet (GDN), short/strip convolutions, sliding-window & paged KV
models:
  - Qwen4-35B-A3B
  - Inkling-2-Mini
bottleneck: latency/launch
projects:
  - project: qwen4max
    status: default
    date: 2026-12-08
    result: "394.6 tok/s DFlash2 (6.93x over v0, AL 6.22) and 249.3 tok/s MTP on Qwen4-35B-A3B; 149.0 tok/s DSpark on Inkling-2-Mini with 200/200 bit-exact greedy equivalence"
---

## What it does

Eliminates mid-cycle CPU-GPU round-trips during speculative decoding on hybrid recurrent/conv + attention models:
1. Deferred rollback from the *previous* cycle's accepted count `k_acc` runs in 1–3 batched dispatches at the top of the new `MTLCommandBuffer` against ping-pong state banks (`bank 0 / 1`).
2. The drafter (`MTP`, `DFlash2`, or `DSpark`) emits `d` draft tokens directly into device memory, stitched onto the anchor token on-GPU.
3. The target backbone verifies all `d + 1` rows in one pass using row-deterministic Split-K attention and ordered MoE slot reductions (`metal::precise::fma`), ending with deterministic lowest-index parallel argmax.
