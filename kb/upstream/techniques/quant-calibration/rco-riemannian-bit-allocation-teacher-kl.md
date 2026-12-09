---
id: rco-riemannian-bit-allocation-teacher-kl
name: RCO Riemannian constrained bit allocation on teacher KL
category: quant-calibration
secondary_categories:
  - quant-weights
  - methodology
summary: Choose per-tensor trellis bit widths by gradient descent on softmax logits over width
  options under an exact byte budget (IST-DASLab's RCO), minimizing BF16-teacher KL; in q4x it
  produced lower offline KL than the hand-tuned plan but regressed live sampled coding, so it was
  archived.
hardware:
  - 2x RTX 3090 (sm_86)
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4
  - no NVLink
hardware_features:
  - EXL3 trellis tiles at k2 in {4,6,8,10,12}
  - Trellis k2 = 4/6 SM86 MMA kernels
model_features:
  - MoE routed experts (gate_up and down per depth band)
  - 30 Gated DeltaNet recurrent layers
  - PLE gate in layer 1
  - loss-masked chat-template positions
models:
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - gsq-rco-scalar-grid-quants
  - depth-and-down-proj-weighted-expert-bit-layout
  - agent-coding-gauntlet-e2e
  - teacher-mass-masked-kl-buckets
  - teacher-logit-kl-quality-gate
  - exl3-qtip-trellis-quant
  - noise-injection-kl-sensitivity-bit-allocation
  - runtime-cost-aware-bit-allocation
  - patch-exllamav3-quantizer-new-trellis
  - per-expert-hessian-shrinkage-to-layer-hessian
projects:
  - project: q4x
    status: rejected
    date: 2026-12-06
    result: iso52 (5.20 bpw, 24.51 GB) All-6 KL 0.1236 / top-1 91.25% vs qwen4-best 0.1298 / 90.82%
      offline, but live Pi cube task 79.7 s with crossed cube edges vs qwen4-best 37.4 s clean first
      try; reverted in v0.2.2 (0f4612f)
lineage:
  origin: RCO (Riemannian Constrained Optimization) by Helcig and Alistarh, IST-DASLab (arXiv
    2605.00649, code IST-DASLab/RCO), the bit allocator paired with GSQ (Gumbel-Softmax
    Quantization, arXiv 2604.18556) in IST-DASLab's GSQ-RCO checkpoints. q4x's postmortem expands
    RCO as 'Riemannian Coordinate Optimization'; our source records use 'Constrained'. Applying it
    over EXL3 trellis tile candidates ('Trellis-RCO') is q4x's.
  credit:
    - Helcig and Alistarh / IST-DASLab (RCO, GSQ)
    - "@superalesha (Alexey Fateev; Strata, GSQ-RCO Qwen4 builds)"
    - MiaAI-Lab (exl3-fast-quant)
    - turboderp (exllamav3)
    - q4x
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.18556
    - https://arxiv.org/abs/2605.00649
    - https://github.com/IST-DASLab/GSQ
    - https://github.com/IST-DASLab/RCO
    - https://github.com/MiaAI-Lab/exl3-fast-quant
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

Mixed-precision quantization has to decide how many bits each tensor gets under a total size. Hand-tuned plans (more
bits late, more bits on down_proj) encode experience; an optimizer can instead measure how much each tensor's bit width
moves the model's KL against the full-precision teacher and solve for the allocation. RCO does that as a continuous
optimization on a constraint manifold that keeps the expected size exactly at the budget at every step, then rounds to
a discrete plan with an exact knapsack. q4x ran it over pre-built EXL3 trellis tiles for Qwen4-35B-A3B to see whether
it beat the hand-tuned `qwen4-best.q4x` plan at the same size, and whether it could make a 3.25 bpw single-3090 tier.

## How it works

`quant/rco_trellis.py` (branch `exp/gsq-rco-quant`, commit `[revision omitted]`):

1. Build candidate tiles. Every tensor group is quantized at each trellis width `k2 in {4, 6, 8, 10, 12}` (2-6 bpw)
   with per-expert-Hessian EXL3 (`trellis_pool.py`, tiles made with MiaAI-Lab's `exl3-fast-quant`), about 168 tiles.
2. Measure sensitivities: per depth band (8 bands x {gate_up, down}), the KL change and its Jacobian against the BF16
   teacher on `teacher_eval.bin` when that band moves between widths.
3. Solve RCO (Algorithm 1 of arXiv [2605.00649](<https://arxiv.org/abs/2605.00649>)): softmax logits `alpha` over the width options for each group; the
   budget manifold `sum_i w_i E_p[c] = B` (expected bytes equal the budget); project the gradient onto the tangent
   space; retract with a monotone binary search to `|C - B| < 1e-9`; Adam with vector transport; Gumbel-STE for the
   discrete choice and an exact multiple-choice knapsack DP to finalize.
4. Emit a `json:<plan>` that `quantize_trellis.py` assembles from the tiles.

Three plans came out: `iso52` (5.20 bpw, 24.51 GB, iso-size with `qwen4-best`), `optA` (4.45 bpw, 21.49 GB) and `optB`
(3.25 bpw, 16.65 GB, fits one 3090 with 256K int8 KV).

## Why it fits the hardware and the model

The appeal is real for a two-3090 box with asymmetric links: tiers like 16.65 GB let one GPU hold a whole model and
serve `--replicas 2`. The method assumes teacher-forced KL on a fixed eval is the quantity to protect. Qwen4-35B-A3B
has two properties that break that assumption. Loss-masked system and user positions have chaotic teachers (top-256
mass as low as 0.047) that dominate an unfiltered KL, and the layer-1 PLE gate (`sqrt(|gate|)`) plus 30 recurrent Gated
DeltaNet layers amplify tiny early perturbations in single-step KL, which makes early layers look far more sensitive
than they are for multi-step generation.

## Results

All on q4x's 2x RTX 3090 box (2026-12-06).

| Checkpoint | Size | Offline teacher KL (All-6) | Top-1 | Live / tasks |
|---|---|---|---|---|
| `qwen4-best.q4x` (hand plan `trellis_backhalf_int5.2`) | 5.20 bpw, 24.51 GB | 0.1298 | 90.82% | Pi cube task first try, 37.4 s |
| `rco-iso52` v1 (unfiltered calibration) | 5.20 bpw | 0.1284 | - | worse on code_python (0.2711 vs 0.2473), code_rust, long_qsa, factual |
| `rco-iso52` v2 (mass >= 0.99, floor 5.0) | 5.20 bpw, 24.51 GB | 0.1236 | 91.25% | 12/12 greedy tasks; live cube 79.7 s, crossed cube edges |
| `rco-optA` | 4.45 bpw, 21.49 GB | 0.1402 (PPL 10.21) | - | 10 of 12 tasks |
| `rco-optB` | 3.25 bpw, 16.65 GB | 0.2372 | 86.32% | `--replicas 2` 345.3 tok/s aggregate at N = 8 |

The first calibration reported a ~17x front-heavy sensitivity (layers 0-4 dKL 0.234 / 0.255 vs layers 35-39 0.015 /
0.013 at 3.0 bpw, gate_up / down), the opposite of Unsloth's back-half gradient, and starved layers 30-39 to 3-4 bpw
to pay for 6 bpw on layers 0-14. That came from including the masked prompt positions (the tested revision filtered them).
Even with the filter and a 5.0 bpw floor, the plan still put down_proj at 6.0 on layers 0-14 (and gate_up 6.0 on 5, 7,
8, 9) where `qwen4-best` puts its extra bits on layers 16-39.

Live, in the Pi coding agent driving a two-turn Braille 3D wireframe cube demo at T = 0.7, seven `iso52` runs failed in
different ways: 100-200x bash verification loops, a broken Bresenham step direction, solid blocks instead of Braille
sub-pixels, a missing else branch, and crossed "bowtie" cube edges. Takes 1-5 also had the opt-in refusal control
vector on, which itself causes tool loops, so the clean comparison is take 7 (`iso52` v2, control vector off) against
`qwen4-best` on the identical v0.2.1 binary, DFlash-2 drafter, 1M NVFP4 KV and prompt: 79.7 s with crossed edges vs
37.4 s clean on the first try (323-338 tok/s sustained, 855.1 tok/s peak). Release v0.2.2 (`0f4612f`) restored
`qwen4-best.q4x` and archived RCO to the branch.

## Tradeoffs and pitfalls

- Teacher-forced KL is necessary, never sufficient. A lower aggregate KL and 12/12 short greedy tasks coexisted with
  visibly worse sampled multi-turn coding.
- Calibrate any KL-driven allocation on unmasked, high-teacher-mass generation positions only (see
  [teacher-mass-masked-kl-buckets](<../methodology/teacher-mass-masked-kl-buckets.md>)), and enforce bit floors.
- Vary one axis at a time. `qwen4-best` was quantized with stock exllamav3 (Dec 3) and the RCO checkpoints were built
  from `exl3-fast-quant` tiles (Dec 6), so the quantizer swap and the allocation change are confounded; the cause of
  the regression is unisolated. The two open hypotheses: tile-level rounding differences in `exl3-fast-quant`, or
  front-half vs back-half down_proj placement (multi-step coherence leaning on late-layer down_proj, as in Unsloth
  Dynamic's weighting).
- Run a live end-to-end sampled agent A/B ([agent-coding-gauntlet-e2e](<../methodology/agent-coding-gauntlet-e2e.md>)) before promoting any new quant.
- Offline KL on 7,418 positions is a small gate; domain-split KL showed the code regressions in
  iso52 v1 that the aggregate hid.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](<https://arxiv.org/abs/2604.18556>)
- [Model Compression with Exact Budget Constraints via Riemannian Manifolds](<https://arxiv.org/abs/2605.00649>)
- [IST-DASLab/GSQ](<https://github.com/IST-DASLab/GSQ>)
- [IST-DASLab/RCO](<https://github.com/IST-DASLab/RCO>)
- [MiaAI-Lab/exl3-fast-quant](<https://github.com/MiaAI-Lab/exl3-fast-quant>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [GSQ-RCO scalar-grid IQ1_M quants](<../quant-weights/gsq-rco-scalar-grid-quants.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<../methodology/agent-coding-gauntlet-e2e.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<./noise-injection-kl-sensitivity-bit-allocation.md>)
- [Placement- and kernel-time-aware bit allocation](<./runtime-cost-aware-bit-allocation.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)

<!-- END GENERATED REFERENCES -->
