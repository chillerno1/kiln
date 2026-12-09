---
id: mixed-verify-prefill-step
name: "Mixed step: speculative verify rows and prefill chunks in one forward"
category: speculative
secondary_categories:
  - prefill-batching
  - moe
  - serving-system
summary: Each scheduler iteration drafts for the decoding sessions, then runs one target forward
  whose token list holds every decoding session's full verify width plus prompt chunks of sessions
  still prefilling, so MoE weights are read once for both populations and decoders never stall
  behind a prefill; Volta ships it on 8x V100, while Muse serving rejected stock mixed-chunk and
  prefill-beside-decode and only priced the full verify-merged form.
hardware:
  - 8x V100-SXM2-32GB (DGX-1 hybrid cube-mesh NVLink2)
  - 8x H200 SXM (NVLink)
  - 2x B200 (SGLang PR measurement)
hardware_features:
  - CUDA graphs for a bounded set of step shapes
  - persistent MoE kernels (Muse, the reason concurrent streams fail)
model_features:
  - MoE where one step already streams most local experts (Muse 32 local experts, 906 MB per layer
    on an 80K-context append)
  - block drafter (DFlash2, DSpark) with full verify width per decoder
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2
  - DeepSeek-V4-Flash (SGLang PR numbers)
bottleneck: memory bandwidth
related:
  - flat-token-budget-continuous-batching
  - two-stream-prefill-microbatch-overlap
  - verify-rows-in-weight-bound-regime
  - unique-expert-dedup-token-grouping
  - dspark-builtin-block-draft-layers
  - dflash-block-diffusion-drafter
  - exact-speculative-rejection-sampling
  - cuda-graphs-per-verify-width
  - verify-window-by-batch-size
  - spatial-prefill-decode-multiplexing
  - prefill-delayer-coalesce-later-turns
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "8x V100, DeepSeek-V4.1-Flash through the API at temperature 1 with drafts: 1 / 8 / 32
      streams 93 / 72 / 39 tok/s per stream (84 / 343 / 967 total), first token 0.33 / 0.5 / 1.0 s;
      loop profile at 4 greedy sessions: draft 3.2 ms, main step 33.5 ms, rewind 0.09 ms, rest 0.01
      ms"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "8x H200: prefill beside decode stretched a 10.3 ms verify cycle 3.7-4.9x against a 1.5x
      limit (killed); two-stream chunks estimated +1.2-1.5% but dropped at review (scheduler
      rewrite, NCCL deadlock risk against persistent experts); stock mixed chunk +0.9% stock, -0.1%
      on the stack (rejected twice)"
  - project: muse-serving
    status: planned
    date: 2026-11-17
    result: "8x H200: verify-merged mixed step estimated to remove about one 29 ms verify cycle of stall
      per append prefill; prefill beside decode stretched a 10.3 ms verify cycle 3.7-4.9x (killed);
      stock --enable-mixed-chunk +0.9% stock and -0.1% on the stack (rejected twice); verify rows in
      first-turn chunks priced at +2-2.5% geomean but not built (50-100 KB of patch vs ~28 KB of
      room)"
lineage:
  origin: "Chunked prefill mixed with decode is Sarathi-Serve's stall-free batching (Agrawal et al.,
    arXiv 2403.02310); putting a speculative decoder's full verify width into the prefill forward is
    SGLang PR #41893 (DSPARK only, SGLANG_ENABLE_MIXED_PREFILL_SPEC_COORDINATION=1). Volta's
    scheduler came from the project's pocket-engine continuous-batching scheduler, dsx's HTTP layer,
    and DeepSeek's DeepInfer async scheduler (plan step N+1 while step N runs) and
    confidence-scheduled DSpark verify."
  credit:
    - "SGLang contributors (PR #41893)"
    - Agrawal et al. (Sarathi-Serve)
    - project contributors (Volta Main session; pocket-engine scheduler)
    - DeepSeek (DeepInfer)
    - the project's Muse serving team
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2403.02310
    - https://arxiv.org/abs/2511.04791
    - https://flashinfer.ai/2024/02/02/cascade-inference.html
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/sgl-project/sglang/pull/41893
---

## What it does

A speculative server has two populations each iteration: sessions decoding (each wants to verify an anchor plus K
drafts) and sessions prefilling (each has a prompt or an appended turn to ingest). Running them in separate forwards
means each forward streams the MoE weights once, and decoders sit idle while a long prefill pass runs. On the Muse
node, 27 decoders stalled for each 90-145 ms append prefill.

The mixed step puts both into one forward: verify rows for every decoding session at its full speculative width,
followed by prompt chunks of the prefilling sessions. The expert weights are read once for both, and every decoder
advances by its accepted tokens every iteration. The math per row is unchanged, so the output is the same.

## How it works

Volta's server loop (`engine/src/server/volta.rs`), one iteration:

1. **Draft step.** Observe the main tokens the last step kept, then draft for every decoding session (DSpark
   draft layers, see [dspark-builtin-block-draft-layers](<./dspark-builtin-block-draft-layers.md>)).
2. **Main step.** One forward whose token list is each decoding session's anchor + drafts followed by up to
   `--chunk` (default 32) prompt tokens per prefilling session.
3. **Emit, stop, rewind.** Accept drafts (greedy match, or speculative sampling for sampled requests: a one-hot
   draft d is kept with probability p(d) under the request's temperature and top-p, and a miss samples from p
   without d), stream tokens, stop finished sessions, rewind rejected positions.

Supporting choices in Volta: every request takes a session slot on the least loaded GPU (default 4 slots per GPU at
8,192 context; `--slots` and `--ctx` trade sessions for context, 2 x 131,072 fits). Step shapes vary more than in
benchmarks, so at most 4 step shapes are kept as CUDA graphs, and a graph that fails to instantiate (out of memory)
turns capturing off instead of failing the step. A finished session's slot keeps its tokens, and a new prompt that
shares at least 64 tokens with it is rewound to that point instead of prefilled. `VOLTA_LOOP_PROF=n` reports draft
call, main step, rewind and the rest per pass.

The SGLang PR [#41893](<https://github.com/sgl-project/sglang/pull/41893>) version, which the Muse team priced for DFlash: draft the running rows first, then one target
forward covers prefill rows plus a full verify width per running row. Constraints the team wrote down for porting
it to DFlash on TP8: DFlash drafting and acceptance inside the mixed step have to be written; verify rows keep the
stock FP8 query quantization and FP32 accumulation of the extend path; mixed steps run eagerly or on prefill graphs;
every decision must be identical on all 8 TP ranks.

## Why it fits the hardware and the model

The payoff comes from MoE weight streaming. On a 900-token append over an 80K context, Muse's prefill already
streams all 32 local experts (906 MB per layer), so adding 27 decoders times W verify rows adds only a few tokens per
expert and almost no bytes. On Volta's V100s the main step is 33.5 ms against 3.2 ms of drafting, so folding prefill
chunks into it costs little per decoder.

It does not help when prefill is rare or short, or when the prefill chunk is large enough that the mixed step turns
compute-bound and stretches every decoder's inter-token latency; Volta's 32-token chunk keeps steps short.

## Results

| project | conditions | result |
|---|---|---|
| Volta | 8x V100, DeepSeek-V4.1-Flash, API, temperature 1 with drafts, 300-token answers (8 streams: --slots 1 --ctx 131072; 32: --slots 4 --ctx 32768) | 1 / 8 / 32 streams: 93 / 72 / 39 tok/s per stream, 84 / 343 / 967 total, first token 0.33 / 0.5 / 1.0 s |
| Volta | first server version, before GPU sampling | 1 / 8 / 32 streams 38 / 29 / 20 tok/s per stream (169 and 500 total); repeated 1,655-token prompt reused 1,654 cached tokens, first token 39 ms |
| Volta | VOLTA_LOOP_PROF, 4 greedy sessions | draft 3.2, main step 33.5, rewind 0.09, rest 0.01 ms per pass: host work not worth fusing |
| SGLang PR [#41893](<https://github.com/sgl-project/sglang/pull/41893>) (external) | DeepSeek-V4-Flash on 2x B200 | P99 ITL 118 -> 37 ms at 7 req/s; 1.13x / 1.12x at concurrency 8 / 16, 0.90x at 32 |
| Muse (estimate) | 8x H200, Muse Spark + DFlash2 | removes about one 29 ms verify cycle of stall per append; verify rows in first-turn chunks ~-4% of 32-user wall time, +2-2.5% geomean; re-priced later at +0.04 (unit not stated in the record) |

Rejected on the Muse node:

| variant | why |
|---|---|
| Prefill beside decode on a second stream | stretched a 10.3 ms verify cycle 3.7-4.9x, above the 1.5x limit: killed |
| Two streams for two requests' chunks | estimated +1.2-1.5%, but needed a scheduler rewrite and could deadlock two NCCL communicators against persistent experts: dropped at review |
| Stock `--enable-mixed-chunk` with DFlash | gives each running request 1 token, not a speculative block: +0.9% stock, -0.1% on the stack, rejected twice |
| Sarathi-style chunking | re-streams MoE weights per chunk, up to 25% prefill overhead at chunk 512 |
| pdmux green-context SM split | minimum 8 SMs on sm_90, no spec/EP coverage, removed upstream in SGLang #43898 |
| DuetServe libsmctrl SM split | both populations are HBM-bound, so splitting SMs does not add bandwidth |
| POD-Attention | A100 only, no Hopper/FA3 path |
| FlashInfer cascade attention | nothing shared across requests to cascade over |

NanoFlow's lesson, recorded with these: its gain comes from overlapping collectives with compute (1.07x alone), and
nano-batching alone costs 13.2%.

## Tradeoffs and pitfalls

- **Persistent MoE kernels own every SM.** Any concurrent stream (prefill beside decode, two-stream chunks) starves
  or deadlocks against them. Mixing rows into one forward is the only safe form on such a stack.
- **Stock mixed chunk is not this technique.** It gives a speculative decoder one token per pass, throwing away the
  verify width; measure what your framework's mixed mode actually puts in the batch.
- **Patch size and scope.** In the Muse contest the full form needed 50-100 KB of patch against ~28 KB of room, so it
  was never built; PR [#41893](<https://github.com/sgl-project/sglang/pull/41893>) itself supports only DSPARK.
- **Shape variety.** Mixed steps have many shapes; Volta caps graphs at 4 and falls back to eager when instantiation
  runs out of memory.
- **TP determinism.** Every rank must make identical mix and accept decisions, or the collectives desynchronize.
- **Large batches.** PR [#41893](<https://github.com/sgl-project/sglang/pull/41893>)'s own numbers turn negative at concurrency 32 (0.90x).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>)
- [DuetServe: Harmonizing Prefill and Decode for LLM Serving via Adaptive GPU Multiplexing](<https://arxiv.org/abs/2511.04791>)
- [Cascade Inference: Memory Bandwidth Efficient Shared Prefix Batch Decoding](<https://flashinfer.ai/2024/02/02/cascade-inference.html>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)
- [\[Perf\] dsv4: Verify-merged mixed step for DSPARK, deterministic C4 top-k ties, and eager ragged indexer](<https://github.com/sgl-project/sglang/pull/41893>)

## Related techniques

- [Flat token-budget continuous batching step](<../prefill-batching/flat-token-budget-continuous-batching.md>)
- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Spatial prefill/decode multiplexing on a second stream or green context (killed by per-layer cross-rank syncs)](<../prefill-batching/spatial-prefill-decode-multiplexing.md>)
- [Stock prefill delayer to coalesce later-turn prefill passes (hold admissions until a queue builds)](<../prefill-batching/prefill-delayer-coalesce-later-turns.md>)

<!-- END GENERATED REFERENCES -->
