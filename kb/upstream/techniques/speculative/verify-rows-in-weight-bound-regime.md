---
id: verify-rows-in-weight-bound-regime
name: Spend spare weight-bound step capacity on verify rows
category: speculative
secondary_categories:
  - prefill-batching
summary: A decode step costs about the same until its GEMMs turn compute-bound (about 96 rows on an
  RTX 5090, 256 on an H100, ~256 tokens per step for batched MoE on 8x V100), so fill that flat
  region with draft verification (and prefill chunks) and stop drafting once the rows would cross
  it; pocket-engine's per-GPU row cap took Qwen3.5-9B with 3 drafts at 32 in flight on an H100 from
  2,574 to 3,418 tok/s, and volta's drafts at 8 sessions took code from 28.9 to 82.6 tok/s per
  session.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a) (same arch == 90 setting, not measured)
  - 8x V100-SXM2-32GB, DGX-1 hybrid cube-mesh NVLink2
hardware_features:
  - FLOP-per-byte ratio of the GPU (where GEMMs leave the weight-bound regime)
  - CUDA graphs per uniform step shape
model_features:
  - weight-streaming-bound decode
  - MoE where a batched step reads the whole expert set
  - hybrid GDN models that save a recurrent state per draft
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - verify-window-by-batch-size
  - speculation-on-off-governor
  - cost-model-per-step-draft-length
  - mixed-verify-prefill-step
  - verify-on-multitoken-decode-kernels
  - dspark-builtin-block-draft-layers
  - native-mtp-chained-self-speculation
  - cuda-graph-per-decode-step-shape
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "H100, Qwen3.5-9B, 3 drafts, 32 in flight: 2,574 -> 3,418 tok/s (vLLM 0.31.0 with MTP:
      2,657); RTX 5090: 3 drafts x 32 sequences (128 rows) ran 6% slower than plain decode, hence
      the 96-row cap"
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100, greedy, code: 8 sessions 28.9 -> 82.6 tok/s per session at k=5; 64 sessions 18.3
      -> 26.0 tok/s at k=3 (25.0 at k=5), later 27.2 with adaptive drafts; a 6-token-per-session
      step at 64 sessions costs ~157 ms vs ~55 ms for 1"
lineage:
  origin: The 'step time is flat up to ~256 tokens, fill it with draft tokens' observation is from
    DeepSeek's DeepInfer deployment Q&A, which volta applied. pocket-engine's per-GPU-class row cap
    is its own heuristic, prompted by vLLM's measurement that Qwen3.5 MTP ran slower than no MTP at
    batch 64.
  credit:
    - DeepSeek (DeepInfer deployment Q&A)
    - the project team (volta process change)
    - pocket-engine Claude sessions
    - Indras-Mirror (Xolotl / Strata-DSV4.1, GLM port)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
---

## What it does

Decode is bound by reading weights: a step that feeds 1 token per sequence and a step that feeds 4 read the same
weight bytes, so they cost nearly the same, until the extra rows make the GEMMs compute-bound. Past that point every
extra row costs real time. Speculative verification adds rows (each drafting sequence feeds its last token plus its
drafts), so drafting is close to free inside the flat region and expensive outside it.

The technique is to know where the flat region ends for the GPU and model, fill it with draft verification (and,
in volta, mixed-in prefill chunks), and turn drafting off for any step whose rows would leave it. This makes
speculation self-limiting at high concurrency without any acceptance measurement.

## How it works

**pocket-engine (continuous batching, Qwen3.5 family).** Each step the scheduler counts sequences with drafts
(`drafting`) and the rows a verifying step would feed, `drafting * spec`, where `spec` is 1 + the draft count. The
step verifies only if all of these hold:

- `drafting * spec <= verify_rows` (the weight-bound cap);
- free state slots can hold the recurrent states saved after each draft (`free_slots >= drafting * (spec - 1)`),
  since verification on a hybrid GDN model keeps a state per fed token;
- at least half the drafting sequences have a real guess (the n-gram quorum, see [speculation-on-off-governor](<./speculation-on-off-governor.md>)).

It is all or nothing: either every drafting sequence verifies, so the step has a uniform shape and can replay a
captured CUDA graph, or none do and the step decodes plainly. `VERIFY_ROWS` is 96, set on an RTX 5090 where
3 drafts for 32 sequences (128 rows) ran 6% slower than plain decoding. On Hopper (`gpu.arch == 90`) the engine
sets `with_verify_rows(256)`, because an H100 does about 2.5x the matmul work per byte read of a 5090.

**volta (DeepSeek-V4.1 on 8x V100).** A batched MoE step reads the whole expert set whatever the token count, so
step time is roughly flat up to about 256 tokens per step. the project team moved DSpark drafting up to right after batched
decode for that reason. The DSpark draft runs on the GPUs with up to 64 tokens per GPU per step. At high session
counts verification stops being free, so the draft length k has to follow acceptance.

## Why it fits the hardware and the model

The crossover row count is roughly the GPU's FLOP-per-byte ratio scaled by the weight format: a GEMM with M rows
over a weight matrix does 2M FLOPs per weight element, so it stays bandwidth-bound while M stays below the machine's
FLOPs per byte (adjusted for bytes per weight). An H100 has about 2.5x the ratio of a 5090, hence 256 against 96. A
batched MoE layer is the extreme case: until enough tokens arrive to make every expert's GEMM non-trivial, the step
just streams all experts once. The rule does not help at batch 1 on a dense model, where everything is far below the
crossover anyway, and it is not enough on machines where extra rows cost something else (CPU experts, recurrent
state memory); those need a measured governor.

## Results

**pocket-engine, H100, Qwen3.5-9B, 3 drafts per step, 32 requests in flight:** 2,574 tok/s with the 5090's 96-row
cap, 3,418 tok/s with 256 rows, against vLLM 0.31.0 with its MTP at 2,657. The earlier MTP commit (`7da5da0`) that
introduced the cap reported Qwen3.5-9B on an RTX 5090 at 152 tok/s for one request instead of 85, and 1,274 instead
of 917 at 16 in flight. The motivating outside number: vLLM measured Qwen3.5 MTP slower than no MTP at batch 64,
the failure a fixed draft length produces at high batch.

**volta, DeepSeek-V4.1-Flash-1017, 8x V100, greedy, 24 passes after a 256-token prompt:**

| Text | Sessions | k | Tokens per pass | tok/s per session |
|---|---:|---|---|---|
| prose | 64 | 0 / 1 / 3 / 5 | 1.00 / 1.57 / 1.92 / 2.02 | 17.5 / 17.9 / 15.3 / 12.0 |
| code | 64 | 0 / 1 / 3 / 5 | 1.00 / 1.88 / 3.23 / 4.21 | 18.3 / 21.7 / 26.0 / 25.0 |
| code | 8 | 0 / 3 / 5 | 1.00 / 3.40 / 4.28 | 28.9 / 69.8 / 82.6 |

At 8 sessions the step is deep in the flat region and k=5 nearly triples per-session speed. At 64 sessions a step
feeding 6 tokens per session (384 rows) costs about 157 ms against about 55 ms for one, so prose loses with any k
above 1 and code peaks at k=3. A later volta build with adaptive drafts reached 27.2 tok/s per session on code at 64
sessions.

## Tradeoffs and pitfalls

- **The cap is per GPU class.** A cap tuned on one GPU is wrong on another: the 5090's 96 rows cost the H100 about
  25% of its MTP throughput at 32 in flight. Derive or measure it per architecture.
- **The cap was tuned for one drafter.** With prompt-lookup drafts at 16 concurrent copy-heavy requests, pocket-engine
  first saw no gain at all (2,011 vs 2,015 tok/s) until the cap was revisited; a cap tuned for MTP acceptance and
  draft count does not transfer to n-gram drafts with different lengths.
- **Rows are not the only cost.** On hybrid models each draft row also needs a saved recurrent state slot; the free
  slot check is part of the same condition.
- **Flat region shrinks with sessions.** volta's 64-session numbers show that the flat region is shared across
  sessions: more sessions leave fewer free rows for drafts, which is why k must follow load and acceptance.
- **All-or-nothing keeps graphs.** Letting only some sequences verify produces ragged step shapes that cannot replay
  a single captured graph; pocket-engine chose uniform steps.

- **With experts streamed from host memory there may be no flat region at all (Xolotl, GLM-5.3-Flash, MTP rejected).**
  A k-token verify on an offloaded MoE touches about k times as many distinct experts (GLM has 288 per layer), so the
  memory-bound expert fetch grows with k. Measured against a 55.8 ms sequential decode step on the same flags, a
  batched forward cost 95.1 ms per token at 6 tokens (1.70x), 88.4 at 8 (1.58x), 69.8 at 16 (1.25x) and only 6.0 at
  1,024 (0.107x), where experts finally recur; experts took 8,016 of 8,491 ms in the 8-token run. With acceptance 0.72
  the predicted speedup E[accepted] / (k x r_verify) was 0.31x at k = 6, 0.26x at 8 and 0.18x at 16, so the MTP pipeline
  was not built. Measure the per-token cost of a k-token batch on the real residency before planning speculation on
  an offloaded MoE.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Strata-DSV4.1>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/deepinfer>) — [Citation 1](<https://github.com/deepseek-ai/DeepInfer>), [Citation 2](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)

## Related techniques

- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<./mixed-verify-prefill-step.md>)
- [Speculative verify through multi-token decode kernels with a cost gate](<./verify-on-multitoken-decode-kernels.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
