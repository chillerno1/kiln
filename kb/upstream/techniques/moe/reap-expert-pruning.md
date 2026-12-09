---
id: reap-expert-pruning
name: REAP-style routed-expert pruning
category: moe
secondary_categories:
  - quant-calibration
summary: Delete the least salient routed experts of each layer (REAP scores them by router gate
  weight times activation norm) so the rest fit in memory at a better format; considered twice for
  DeepSeek-V4.1-Flash (a 272-of-384 cut to keep native MXFP4 on 8x V100, and a 12.5-25% cut on
  MI325X) and not built either time.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
hardware_features:
  - HBM capacity (256 GB on both targets)
model_features:
  - 384 routed experts top-6 per layer
  - MXFP4 native expert weights
  - expert redundancy
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - hotness-split-native-mxfp4-cold-requant
  - per-expert-scalar-quant-tiers
  - lloyd-fitted-scalar-codebook-experts
  - rare-expert-calibration-coverage-topup
  - teacher-logit-kl-quality-gate
  - tiered-expert-placement-vram-ram-nvme
projects:
  - project: volta
    status: planned
    date: 2026-10-21
    result: unmeasured; REAP-272E at native MXFP4 ~204 GB vs 289 GB for all experts; not pursued because
      codebook tiers fit the 256 GB instead
  - project: dsx
    status: planned
    date: 2026-10-23
    result: "estimated: pruning 12.5-25% saves 28-55 GB and speeds a batch 128-256 step 1.14-1.33x for
      about +0.02-0.05 KL; not measured"
lineage:
  origin: REAP (Router-weighted Expert Activation Pruning), arXiv 2510.13999, Cerebras
  credit:
    - Cerebras (REAP authors)
    - patrickbdevaney (REAP192 GGUF of V4.1-Flash-1017)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2310.01334
    - https://arxiv.org/abs/2507.23279
    - https://arxiv.org/abs/2510.13999
    - https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF
---

## What it does

Expert pruning removes whole routed experts from each MoE layer. The router keeps choosing its top-k among the
experts that remain. It cuts weight bytes outright, which can let the remaining experts stay in a more exact format
or let a model fit in a memory budget it otherwise misses. Unlike quantization it removes capacity, so its quality
cost has to be measured on the target workload.

## How it works

REAP, as summarized by the dsx research subagent, scores each expert by its router gate weight times the norm of its
activation over calibration data and drops the lowest-scoring ones. The paper reports at most 2% loss on code after
pruning 50% of the experts of Qwen3-Coder-480B and Kimi-K2; Kimi-K2 has 384 experts like V4.1-Flash, which makes it a
close analog. It also reports that merging experts (MC-SMoE, [arXiv 2310.01334](https://arxiv.org/abs/2310.01334))
collapses generative quality, so pruning beats merging. The same research note warns, citing Super Experts ([arXiv 2507.23279](https://arxiv.org/abs/2507.23279)), that a few "super experts"
produce massive activations and must be protected; routing frequency alone does not find them, so check activation
norms before demoting or deleting any expert.

For volta (the project's DeepSeek-V4.1-Flash engine on 8x V100-SXM2-32GB, 256 GB of HBM) the arithmetic was: all 384 experts
per layer in native MXFP4 take ~289 GB, over budget. Keeping 272 of 384 (71%) takes ~204 GB, which fits with room for
KV, so the remaining experts would run at the trained format with no requantization error.

## Why it fits the hardware and the model

It pays where memory capacity, not bandwidth, is the wall and the expert set has redundancy. At batch 1 decode only
6 of 384 experts per layer are read, so pruning saves little time and mainly buys fit. At batch 128-256 nearly every
expert is read each step (384 x (1 - (1 - 1/64)^B) is about 333-380 per layer), so pruning then also cuts bytes per
step proportionally, which is where the MI325X estimate of 1.14-1.33x came from.

## Results

Neither project built it. volta chose codebook tiers that fit ~220 GB at KL ~0.13 instead (the Volta Main transcript
shows the HF checkpoint with 97% of experts in cb3 and 3% in cb2 at 219 GB, KL 0.132, top-1 84.0%). The dsx MI325X plan ranked a cheap-to-decode mixed 2.0/3.0-bit expert format ahead of pruning, with
pruning as a batch-throughput option to measure.

| project | conditions | result |
|---|---|---|
| volta | 8x V100 32 GB, V4.1-Flash-1017 | REAP-272E at MXFP4 ~204 GB vs 289 GB; not built |
| dsx (MI325X research) | batch 128-256, 256 GB HBM | estimated 28-55 GB saved, 1.14-1.33x step speed, +0.02-0.05 KL; not built |
| external | Hugging Face | patrickbdevaney published a REAP192 (192 of 384 experts) GGUF of V4.1-Flash-1017 |

## Tradeoffs and pitfalls

- Pruning changes the model; expect KL on general text to rise more than code accuracy falls. Judge it with the
  teacher-logit KL gate, not with calibration held-out error.
- Cold-expert damage was outsized in dsx: moving only the coldest 10% of experts to a naive 2-bit RTN codebook added
  +0.031 KL, a warning that rarely routed experts still matter.
- Protect super experts (high activation norm) regardless of routing frequency.
- Pruned checkpoints from third parties are a different model from the official weights; quality numbers from the
  full model do not carry over.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy](<https://arxiv.org/abs/2310.01334>)
- [Unveiling Super Experts in Mixture-of-Experts Large Language Models](<https://arxiv.org/abs/2507.23279>)
- [REAP the Experts: Why Pruning Prevails for One-Shot MoE compression](<https://arxiv.org/abs/2510.13999>)
- [patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF](<https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF>)

## Related techniques

- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<../quant-weights/lloyd-fitted-scalar-codebook-experts.md>)
- [Routing-aware calibration top-up for rare experts](<../quant-calibration/rare-expert-calibration-coverage-topup.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)

<!-- END GENERATED REFERENCES -->
