---
id: fitted-step-time-cross-hardware-cost-model
name: Cross-hardware throughput and cost per token from a step-time model fitted on two measured engines
category: methodology
secondary_categories:
  - moe
  - multi-gpu
  - serving-system
summary: Fit a three-term batched-decode step time (weight bytes at a fitted fraction of peak
  bandwidth, a fixed per-step cost, and a per-token compute cost at a fitted share of bf16 peak) to
  measured runs on two very different machines, then apply it with each candidate box's bandwidth,
  compute, memory and live rental price to rank hardware by tokens/s and dollars per million output
  tokens before renting anything.
hardware:
  - 8x V100-SXM2-32GB (NVLink)
  - MI325X (gfx942)
  - 4x / 8x RTX PRO 6000
  - 8x RTX 5090
  - 4x / 8x H100 SXM
  - 2x H200 NVL
  - 4x H200
  - 1x B300 288 GB
  - 4x A100 SXM 80GB
  - 2x B200
  - 2x RTX 3090 + 128 GB DDR4 (the test machine)
hardware_features:
  - HBM bandwidth per GPU
  - bf16 dense tensor peak
  - VRAM capacity per GPU
  - PCIe all-to-all between GPUs
model_features:
  - MoE 384 routed experts top-6 over 40 layers (touched experts grow with batch)
  - FP8 dense layers replicated per GPU
  - per-session KV / indexer / state memory at 32K context
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - roofline-bytes-per-token-decode-model
  - hardware-fixed-cost-constant-tables
  - step-decomposition-vs-floors
  - serving-throughput-accounting-rules
  - head-to-head-baseline-engines
  - r2-hydrated-ephemeral-gpu-jobs
projects:
  - project: dsx
    status: experimental
    date: 2026-10-27
    result: "fit: memory reads at ~75% of peak bandwidth, ~6 ms fixed per step, per-token compute at
      ~14% of bf16 peak on both machines; matches the MI325X within 8%, 10-40% below volta's
      measured numbers (errs low); ranked 8x V100 spot cheapest at ~$0.03 per million output tokens
      (measured), 8x RTX 5090 and 4x RTX PRO 6000 at ~$0.22/M spot at 256 sessions, H100/H200/B300
      boxes 2-3x dearer per token"
lineage:
  origin: Original to the project's sessions (the pocket-engine session, answering the project team on
    2026-10-27). It extends the bytes-per-token roofline used across dsx, volta and dsx-amd with a
    fitted fixed term and a fitted compute term, and with live spot and on-demand prices.
  credit:
    - the project team
    - pocket-engine Claude session (5a031ab0)
    - dsx-amd and volta sessions (the measured anchors)
  confidence: high
  source_urls: []
---

## What it does

Before renting a new GPU type to serve a model, you want to know roughly what it will do and what a token will
cost on it. A pure bytes-per-token roofline overestimates batched throughput, because real engines lose time to
small kernels and launches every step and to compute that grows with the batch. This method fits those two losses on
engines that were actually measured, on machines as different as possible, and then reuses the fitted constants on
hardware nobody has run yet. The output is a table of tokens/s per box at several batch sizes and dollars per
million output tokens at live prices.

## How it works

The model is for batched decode, one token per session per step, of a top-6-of-384 MoE (DeepSeek-V4.1-Flash-1017,
40 layers):

```
touched(B) = E * (1 - (1 - topk/E)^B)                      # distinct experts read in a step of B sessions
step_ms    = F0
           + (DENSE + L*touched(B)*expert_GB/(L*E) / n) / (eta * BW per GPU)   # weight bytes
           + B * K / (bf16 peak of all GPUs)                                     # per-token compute
           + PCIe all-to-all (boxes without NVLink)
tok/s      = B / step_ms * 1000
```

- `DENSE` (8 GB per GPU per step: FP8 dense 6.7 GB plus the 1.3 GB head) is read by every GPU because each runs its
  own sessions' attention; experts split across the n GPUs.
- Three weight formats carry their own sizes and quality: the native checkpoint (MXFP4 experts plus FP8 dense,
  297 GB), dsx's MXFP4 mix (271.6 GB, KL 0.049 against FP8) and volta's pack (220 GB, KL 0.127).
- The PCIe term charges 3.6 MB per token per step (FP8 dispatch plus bf16 combine over 40 layers) at 25 GB/s per
  GPU, plus about 0.03 ms per layer crossing.
- **Fit.** `eta`, `K` and `F0` came from two anchors: dsx-amd's runner on one MI325X (8.66, 52.3 and 76.4 ms per
  step at 1, 64 and 128 sessions) and volta on 8x V100 (41.7, 69, 105 and 167 ms at 64, 128, 256 and 512). The first
  pass had eta 0.65, K 230 and no fixed term; the refit added the batch-1 anchor and a 6 ms fixed term per step
  ("small kernels and launches, MI325X fit") and settled at eta 0.75, K 250. K came out the same share of bf16 peak (about 14%) on both machines, which is why it was trusted
  on other GPUs.
- **Capacity.** Each box's spare memory is total HBM minus weights, minus the dense copies each extra GPU holds
  (volta's pack already includes them), minus 3 GB of runtime per GPU; a batch only counts if its sessions fit at
  about 50 MB each (32K context of KV, indexer keys and state).
- **Price.** Live Vast bid (interruptible) and on-demand prices, RunPod on-demand, and DigitalOcean for the MI325X,
  turned into dollars per million output tokens at 256 and 512 sessions. A "tuned" column reruns the model with a
  2 ms fixed term, eta 0.85 and K of 90 (FP8-capable GPUs) or 160 (V100/A100), standing for FP8/FP4 tensor cores
  and fused kernels not yet built.

## Why it fits the hardware and the model

DeepSeek-V4.1's batched decode is bound by reading expert weights, and the set of experts touched grows quickly with
batch (`touched(B)`), so bandwidth per GPU and how many GPUs share the experts dominate. That makes hourly price per
TB/s the deciding number: H100, H200 and B300 boxes cost 2-3x more per token because their prices rise faster than
their bandwidth. The fixed and compute terms matter at the ends: the fixed term at batch 1, the compute term at 512
sessions on older GPUs. The 2x RTX 3090 box does not extrapolate at all: most experts sit in host RAM at 39.5 GB/s,
so it stays near 35 tok/s however many sessions run.

## Results

| Box | Weights (KL vs FP8) | 1 session | 256 sessions | 512 sessions | Tuned, 512 | $/h spot / on-demand | $/M at 256, spot |
|---|---|---|---|---|---|---|---|
| 8x V100 | volta pack (0.127) | 53, measured | 2,440, measured | 3,070, measured | ~4,000 | 0.27 / 0.54 | 0.03 |
| 1x MI325X | mxfp4 mix (0.049) | 115, measured | ~2,250 | ~3,100 (shorter contexts) | ~5,700 | - / 3.80 | 0.47 (on-demand) |
| 4x RTX PRO 6000 | native (0) | ~65 | ~2,400 | ~3,500 | ~5,400 | 1.87 / 5.34 | 0.22 |
| 8x RTX PRO 6000 | native | ~65 | ~4,200 | ~6,300 | ~9,700 | 3.73 / 10.67 | 0.25 |
| 8x RTX 5090 | volta pack | ~65 | ~3,400 | ~4,350 (shorter contexts) | ~8,300 | 2.67 / 3.74 | 0.22 |
| 4x H100 | mxfp4 mix | ~105 | ~5,000 | ~7,600 (shorter contexts) | ~13,000 | - / 9.60 | 0.53 (on-demand) |
| 8x H100 | native | ~105 | ~8,150 | ~12,900 | ~22,000 | - / 19.20 | 0.65 (on-demand) |
| 2x H200 NVL | volta pack | ~90 | ~3,400 | ~4,500 | ~8,000 | 4.00 / 8.00 | 0.33 |
| 4x H200 | native | ~115 | ~5,800 | ~8,400 | ~15,400 | - / 11.06 | 0.53 (on-demand) |
| 1x B300 288 GB | mxfp4 mix | ~120 | ~3,250 | ~4,750 (shorter contexts) | ~8,300 | 4.88 / 8.50 | 0.42 |

Tokens/s are one session or the total across sessions, at 32K context per session. The model matched the MI325X
within 8% and came out 10-40% below volta's measured numbers, so it errs low. Measured prefill for comparison: 1,640
tok/s on the MI325X and 2,490 on 8x V100. Against a reseller's $0.12 per million tokens for the same model, 8x V100
spot already cost less; the 5090 and PRO 6000 boxes would get there only with tuned kernels (about $0.09-0.10/M).

## Tradeoffs and pitfalls

- **Spot prices were Vast's minimum bids.** Real interruptible prices clear higher, and supply was thin (5 offers for
  8x V100, 5 for 4x PRO 6000, 34 for 8x 5090). RunPod's API returned no spot prices that day.
- **256 sessions means 10-30 tok/s each.** Agents that need 40 tok/s or more per session should run about 64
  sessions per box, which roughly doubles the cost per token.
- **PCIe boxes were unmeasured.** The 5090 and PRO 6000 rows rest on an estimated 5-10% of each step for all-to-all
  traffic.
- **Two anchors constrain three constants loosely.** Agreement within 8% on one machine and a low bias on the other is
  enough to rank boxes, not to promise a number; the next step proposed was a short 8x RTX 5090 spot rental to
  replace that row's estimates with measurements.
- **Prefill is the bigger gap for agent workloads**, which send far more input than output; this model covers decode
  only.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<./serving-throughput-accounting-rules.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)

<!-- END GENERATED REFERENCES -->
