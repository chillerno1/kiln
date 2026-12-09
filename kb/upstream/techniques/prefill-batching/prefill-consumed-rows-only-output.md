---
id: prefill-consumed-rows-only-output
name: Compute final layer and LM head only for consumed prefill rows
category: prefill-batching
secondary_categories:
  - methodology
  - offload-memory
summary: During prefill, run the final layer's output path and the vocabulary head only for rows
  whose outputs something consumes (usually the last row), while still writing all KV; bound the
  gain first by finish-time accounting, which in Volta showed at most 1.52-2.58% and stopped the
  work before it was built.
hardware:
  - 8x V100-SXM2-32GB, DGX-1 hybrid cube-mesh NVLink2
  - H200 SXM (sm_90a), 8x NVLink node
hardware_features: []
model_features:
  - large vocab head (129, 280 for V4.1-Flash)
  - DFlash auxiliary hidden-state taps
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: compute
related:
  - screened-lm-head-exact-argmax
  - predict-confirm-kill-lever-budget
  - timing-only-skeleton-bound-experiments
  - prefill-dependency-cone-late-layers
  - truncated-draft-vocabulary-head
projects:
  - project: volta
    status: rejected
    date: 2026-10-24
    result: upper bound 247.15 ms of 16.236 s (1.52%) fixed, 702 ms of 27.22 s (2.58%) mixed, under the
      5% gate; not built
  - project: muse-serving
    status: experimental
    date: 2026-11-18
    result: "component run hit an FA3 illegal access; real-serving peaks 137.80 / 137.81 GB vs 134.52 GB
      limit: parked for memory; prototype unverified on GPU"
lineage:
  origin: Skipping the LM head for non-sampled prefill rows is standard in serving engines (vLLM and
    SGLang compute logits only at the last prompt position by default); the final-layer
    row-selection variant and the finish-time bound are original to these projects.
  credit:
    - project contributors (Volta six-hour run)
    - Muse serving team (agents B and C)
  confidence: medium
  source_urls: []
---

## What it does

Prefill produces a hidden state for every prompt position, but usually only the last position's logits get
sampled. Two pieces of work after that can be trimmed:

- the vocabulary head (output norm, head GEMM over a large vocab, sampler) for rows nobody samples;
- the final transformer layer's post-attention path for rows whose output is never read, as long as every KV
  write future decoding needs still happens.

Both are exact if the set of consumers is computed correctly. The second lesson is about method: compute an upper
bound on the saving from existing timings before writing the kernel.

## How it works

**Volta (V100, DP slots 1).** The finish operation ran output normalization, head projection, GPU sampler and
download on all 64 rows of a prefill step. The proposed change would offset the input pointer to the last row and
remap the sampler's row index, in the DP-slots-1 path only. Before building it, the agent bounded the gain: from
the profile run's own ordered step observations (joined to its stderr lines, idle t0 records skipped, provenance
checked), sum the per-step maximum eligible finish time across GPUs. Finish includes more than the head, so this
over-estimates the saving. Typical 64-row finish was 3.53-3.75 ms.

**Muse serving (SGLang, 8x H200).** Two variants under an organizer rule that allowed computing the final layer's
remaining prefill work only for rows needed for logits, "implemented generally": all KV for future decoding and all
rows required by requested logprobs, hidden states, embeddings or other outputs must stay correct, the set must be
chosen from actual output consumers, and a full fallback must exist when consumers need more rows. Dropping the
whole final layer or skipping cache writes was not allowed.

- Final-layer output-row selection: keeps all prompt KV, computes the final layer's output path only for consumed
  rows.
- Selected-row logits gather (prototype `[revision omitted]` on base `c752de89`, 391,457 normalized bytes): gathers only the
  consumed final-hidden rows while preserving every DFlash auxiliary prompt row and all KV writes; explicit
  full-final-hidden capture and other unsupported consumers keep full gathering. Four CPU test groups check the
  forward, pruning and capture methods and BF16 byte ownership.

## Why it fits the hardware and the model

The saving scales with vocab size times prefill rows: a 129,280-entry head on 64 rows is real work. It matters most
when prefill is a large share of request time and the head is a large share of prefill. With many layers and a
modest chunk, it is a few percent at best, which is what Volta measured.

## Results

| Project | Interval | API wall | Eligible finish upper bound | Fraction | Outcome |
|---|---|---:|---:|---:|---|
| Volta | fixed (sequences 100..393) | 16.2360 s | 247.15 ms | 1.52% | rejected, below 5% gate |
| Volta | mixed | 27.22 s | 702 ms | 2.58% | rejected |

Muse serving: the row-selection component run hit an FA3 illegal memory access (no performance verdict), and the
separate real-serving quick/TF peaks were 137.80 / 137.81 GB against a 134.52 GB limit, so it was parked for
memory. The tested KV and AF changes could not both fit in the 400,000-byte patch budget. The selected-row gather
prototype has CPU-level checks only; GPU collectives, replay, memory and timing were unverified and nothing landed.

## Tradeoffs and pitfalls

- Generic chunk-1 teacher evaluation would not exercise the proposed DP-slots-1 sampler dispatch in Volta; any real
  version needs a hidden-row and full-head comparison before sampling.
- Logprobs, prompt logprobs, embeddings, hidden-state capture and speculative drafter taps (DFlash auxiliary rows)
  are all consumers. Miss one and outputs are silently wrong; keep a full fallback.
- In SGLang the change interacted with FA3 metadata (illegal access) and raised peak memory past the limit, even
  though it removes work.
- The finish-time bound requires a profile parser that matches step records to the right run; Volta's had to join
  ordered positive-t observations because `VOLTA_STEPT` text omitted t.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [Prefill dependency cone: run late layers only on positions still attended to](<./prefill-dependency-cone-late-layers.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)

<!-- END GENERATED REFERENCES -->
