---
id: tiny-synthetic-model-test-rigs
name: Tiny / synthetic model rigs for cheap engine validation
category: methodology
secondary_categories:
  - speculative
  - moe
summary: Validate engine and serving patches on tiny or synthetic checkpoints (random weights shaped
  like the real model, tuned so routing skew or draft acceptance resemble the real one) on one GPU
  or a small TP group, but only count a rig run as proof when its workloads cross every threshold
  the patch branches on, its weights are in each new kernel's numeric domain, its outputs are
  nonzero, and the log shows each new path ran.
hardware:
  - 1x GPU (local RTX 5090 for qfnx)
  - TP4 H200 rig vs 8x H200 target (Muse serving)
hardware_features:
  - CUDA graph replay vs eager paths
model_features:
  - MoE routing skew across GPU/CPU tiers
  - MTP head
  - DFlash block drafter
  - PLE n-gram table
  - multimodal input_embeds
models:
  - synthetic Qwen3.8-Flash-Next packs (qfnx)
  - synthetic Qwen3ForCausalLM target + DFlash2DraftModel drafter
  - tiny Muse Spark checkpoint on TP4
bottleneck: other
related:
  - teacher-forced-reference-accuracy
  - exact-spec-batch-invariant-verify
  - drafter-only-changes-under-greedy-verify
  - golden-reference-kernel-parity-gates
  - adaptive-gpu-expert-cache
  - lab-to-engine-transfer-pitfalls
  - background-page-cache-prewarm-mmapped-tables
  - batch-invariance-score-test
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Rig rules caught several false passes (expert helpers silently on Marlin, all-zero
      bit-equality, 16,384-token crash hidden a day); DFlash rig: 16/16 single-request runs
      token-identical to plain greedy, 21/32 concurrent (bf16 near-ties)"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 16-layer synthetic model at router skew 1.75 reproduced tier shares locally (GPU0 26%, GPU1
      68%, CPU 6% of picks); spec fallback bench 329 tok/s vs 339 with --spec none vs 72 always
      speculating at 0% acceptance
lineage:
  origin: "Original to the project's projects: the Muse serving team (Claude and Codex devs under a
    Supervisor session) wrote the rig rules as numbered LESSONS after specific false passes on Nov
    13-14 2026; the qfnx engine agent added router_skew and --force-accept to its synthetic
    generator on 2026-12-08. No outside source is cited."
  credit:
    - Muse serving team (Dev B, Dev C, Dev D, Supervisor)
    - qfnx engine agent (the project team agent swarm)
    - the project team
  confidence: high
  source_urls: []
---

## What it does

The real targets are expensive to run: the Muse Spark serving challenge model (816B-A42B NVFP4) needs 8x H200, and
qfnx's Qwen3.8-Flash-Next runs on the project's shared the test machine box. Most patches can be exercised on a small model with the same
architecture and random weights, on one GPU or a TP4 group, in minutes. The risk is that a cheap rig passes because
it never exercised the patch: it stayed below a size threshold, its weights fell outside a new kernel's domain so a
fallback ran, or its outputs were all zero so bit-equality held trivially. The technique is the rig plus a short
checklist that turns a rig pass into evidence.

## How it works

**Shape the synthetic model to the real one.**

- *qfnx `SynthSpec`* writes full engine packs (main, PLE, MTP, expert-rank file, draft vocab) with random weights in
  the real formats (Q8_0 dense, T16 experts with the real bit plan), default 4 layers, vocab 4096. `router_skew`
  scales router row e by `(1 + rank(e) / (0.05 E))^(-skew / 4)`, with rank from the written `expert-rank.json`, so the
  experts the rank file calls hot really are picked more often. Skew 1.75 approximates the real model's per-tier
  pick shares (about 14% of experts on GPU1 and 29% in GPU0's cache taking 67% / 27% / 5% of picks; ~0.53 cold picks
  per layer at T = 1 and ~2.7 distinct cold experts at T = 5). `engine_smoke --force-accept` verifies the plain
  greedy continuation with drafts corrupted so accepted lengths cycle 4, 2, 4, 0, 4, 1, 4, 3, 0, 2 (3.4 tokens per
  MTP-4 step), because a random MTP head never gets accepted.
- *Muse DFlash one-GPU rig*: target `Qwen3ForCausalLM`, 4 layers, hidden 512, vocab 8192, a synthetic WordLevel
  tokenizer; drafter `DFlash2DraftModel`, 2 layers, block 8, `target_layer_ids [0, 1, 2]`. Random weights never
  repeat themselves (0% of 1,600 output tokens predictable from an 8-token suffix match at gain 1.0), so
  `--attn-gain` (env `E2E_ATTN_GAIN`) scales the target's attention output projection: at 0.02, 19.2% of positions
  become suffix-predictable (308 / 1,600; 4.5-32.5% per prompt); 0.05 gave 5.7%.

**The rig gate (Muse LESSONS 86-88).**

1. List the real-checkpoint features the rig lacks (multimodal `input_embeds`, layer types, quant formats, sizes,
   host memory: hicache 16 GB on the rig vs 128 GB) and force them in the rig where possible.
2. Size workloads past every threshold the patch branches on (for example the balanced split's 16,384-token KV
   threshold), and cover both eager and CUDA-graph replay paths.
3. Require a one-shot log line from each new path in every rig run; a run proves a path only if the log shows it
   engaged.
4. Correctness microbenches use packed, real-shaped, in-domain weights and assert outputs are nonzero and finite
   before comparing.

**Identity checks at concurrency 1.** For speculative decoding, the DFlash rig compares the speculative server's
tokens with plain greedy decoding, one request at a time.

## Why it fits the hardware and the model

MoE engines with tiered expert placement branch on routing statistics (how many cold experts per layer), and
speculative paths branch on acceptance. A uniform random router or a random drafter would exercise neither; the skew
and gain knobs restore the statistics that decide which code runs, at a cost of seconds of pack generation. The rig
cannot reproduce effects that depend on real data sizes, such as page faults on a 50.7 GiB mmapped PLE table.

## Results

| Rig | Measured |
|---|---|
| qfnx 16-layer synthetic, skew 1.75, CUDA graphs on (local) | Tier shares GPU0 26% / GPU1 68% / CPU 6% of picks; 3.30 tokens per speculative step; CPU cold experts 0.6 per layer at T = 1, 3.0 at T = 5. Found the CPU tier at 19% of verify on GPU0, and that pinning all MTP experts on GPU0 saves 0.5 ms per draft chain but costs 0.8 ms per verify (so `mtp_experts_gpu0` defaults off) |
| qfnx synthetic, 0% acceptance | Spec fallback: 329 tok/s with fallback, 339 with `--spec none`, 72 always speculating; with static placement greedy output identical across `--spec none`, `--spec mtp` and `--no-spec-fallback` |
| Muse DFlash one-GPU rig (2026-11-12) | 16/16 single-request runs token-identical to plain greedy; 21/32 concurrent runs match (bf16 near-ties flip with batch composition); random drafter acceptance 0 (tokens per verify step 1.005, 9,600 tokens / 9,550 verify steps) |
| Muse TP4 rig gate | Caught Dev D's helper split "passing" bit-equality on raw random bank bytes that made every output zero (Dev B); caught every TP4 rig run of the expert helpers silently serving Marlin because the tiny checkpoint's FP8 scales were outside the grouped kernel's domain (Dev C, before the 8-GPU run) |

## Tradeoffs and pitfalls

- The rig's text-only checkpoint never ran the real multimodal `input_embeds` path: mb2b's startup pass died on 8
  GPUs (Nov 13 run 21) after passing two TP4 rig runs.
- Dev D's 12K-token prompts never reached the 16,384-token KV threshold of the balanced split, which hid a crash for
  a day.
- qfnx's synthetic model seeds cache usage from the same rank file its routing follows, so its cache starts warm and
  cannot show cold-cache swap behaviour; measuring the swap planner needs a rank file that disagrees with routing.
- The synthetic PLE table is 618 KB and never page-faults, while the real 50.7 GiB mmapped table faulted on random
  170-byte rows at ~70 us each; PLE prewarm fixes could only be confirmed on the test machine.
- Concurrency above 1 is not a reliable token-identity check with bf16 kernels whose rounding depends on batch
  composition; use concurrency 1 for identity and score-based comparisons for batching.
- A random drafter gives 0% acceptance, so speedup numbers from a rig are meaningless; use forced acceptance patterns
  for timing and the real drafter for acceptance.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Drafter-only changes are lossless under greedy verification](<./drafter-only-changes-under-greedy-verify.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)

<!-- END GENERATED REFERENCES -->
