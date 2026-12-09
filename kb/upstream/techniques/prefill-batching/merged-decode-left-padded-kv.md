---
id: merged-decode-left-padded-kv
name: Merge varied-length prefills into one decode batch with left-padded KV
category: prefill-batching
secondary_categories:
  - kv-cache
summary: "Newly prefilled rows of different lengths join the running decode batch: their KV
  histories are left-padded to a common length with an attention mask, each row gets RoPE at its own
  absolute position, recurrent state is stacked per row, and finished rows are compacted out; on an
  RTX 5090 this beat decoding equal-length cohorts separately by 38.5-45.3%."
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - CUDA index_select gather
model_features:
  - RoPE
  - hybrid Gated DeltaNet + attention (per-row recurrent and convolution state)
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: memory bandwidth
related:
  - fixed-batch-window-bounded-queue
  - flat-token-budget-continuous-batching
  - paged-kv-16-token-blocks-refcounted
  - snapshot-recurrent-state-rollback
projects:
  - project: switchyard
    status: default
    date: 2026-10-11
    result: merged vs cohort decode 221.76 vs 160.12 tok/s (0.8B), 179.56 vs 123.60 (2B), 98.59 vs 68.11
      (4B); per-row median first token 0.303 -> 0.123 s (0.8B); F32, warm
lineage:
  origin: Continuous batching (Orca, Yu et al., OSDI 2022) as done with padded caches in Hugging Face
    Transformers; the left-pad, per-row RoPE and compaction implementation is Switchyard's own
    (Codex agents).
  credit:
    - Orca (Yu et al.)
    - Hugging Face Transformers
    - Codex agents (switchyard)
  confidence: medium
  source_urls:
    - https://huggingface.co/docs/transformers/main/en/continuous_batching
---

## What it does

A simple batched engine prefills a group of requests and then decodes that group, a "cohort", until it finishes.
When requests arrive at different times or with different prompt lengths, the GPU ends up decoding several small
cohorts one after another, which wastes the weight reads that a single bigger batch would share and makes late
arrivals wait. Merged decode puts every live row into one decode batch regardless of its history length.

## How it works

Without paged attention, a batch's KV tensor must be rectangular. Merged decode makes it rectangular by padding
on the left:

- **Left-pad KV to the longest active position.** A row at position 8 and a row at position 32 share a KV
  tensor 32 wide: the first row has 24 masked leading entries and 8 valid entries, the second 32 valid entries.
  Ends are aligned, so the next token appends at the same column for every row. An attention mask hides the
  padding.
- **Per-row RoPE positions.** Rotary embeddings gather cosine and sine at each row's absolute position (8 and 32
  above), not at the shared storage width.
- **Stack recurrent state.** GDN recurrent and convolution states are gathered along the batch dimension when the
  merged batch is built.
- **Validate before mutating.** Each decode checks the supplied positions against the owned state; selection
  rejects duplicate and invalid row indices; restoration assembles every replacement tensor before updating the
  model.
- **Compact finished rows.** When rows finish, `index_select` keeps the survivors, and the leading KV columns that
  every remaining row has as padding are cropped. Exported state strips the left padding so a row can resume on
  its own.
- A 2 ms batch wait gathers arrivals (see [fixed-batch-window-bounded-queue](<./fixed-batch-window-bounded-queue.md>)).

## Why it fits the hardware and the model

Small-model decode on a big GPU is weight-bandwidth bound, so one batch of 6 rows costs about the same as one of
2. Merging the cohorts turns several serial small-batch passes into one. The padding costs some attention compute,
which is cheap at the short contexts this engine served (context bound 128).

## Results

Warm F32 generation on an RTX 5090, six requests with output budgets 16/12/4/10/8/2 (52 tokens total, EOS
ignored), five samples per mode in alternating order; compilation, loading, HTTP, admission and hydration
excluded, prefill included. Full generated token arrays matched across all modes.

| Model | Independent tok/s | Cohort tok/s | Merged tok/s | Merged over cohort |
|---|---:|---:|---:|---:|
| 0.8B | 102.24 | 160.12 | 221.76 | +38.5% |
| 2B | 87.02 | 123.60 | 179.56 | +45.3% |
| 4B | 50.32 | 68.11 | 98.59 | +44.8% |

Latest per-row median first-token time, cohort -> merged: 0.303 -> 0.123 s (0.8B), 0.391 -> 0.139 s (2B),
0.710 -> 0.251 s (4B), on one outer clock that includes waiting for earlier work. Active decode rows ran
6, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1.

## Tradeoffs and pitfalls

- CUDA `index_select` rejected the strided (cropped) KV view on the first GPU attempt. Make K/V contiguous before
  selecting surviving rows, as was already done for GDN state.
- Left padding wastes attention work until compaction can crop it; one long row keeps everyone padded to its
  length. Paged attention removes the need for padding, which is why this engine was superseded by the paged,
  flat-token engine ([flat-token-budget-continuous-batching](<./flat-token-budget-continuous-batching.md>)).
- F32 equality was the gate here; BF16 runs are a separate, weaker parity test.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Continuous batching · Hugging Face](<https://huggingface.co/docs/transformers/main/en/continuous_batching>)

## Related techniques

- [Fixed short batch window with bounded queue and batch bounds](<./fixed-batch-window-bounded-queue.md>)
- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)

<!-- END GENERATED REFERENCES -->
