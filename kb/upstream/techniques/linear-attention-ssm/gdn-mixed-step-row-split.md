---
id: gdn-mixed-step-row-split
name: Split mixed-step rows between GDN recurrence and chunked scan
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
summary: In steps that contain prompt tokens, run the leading decode and draft-verify rows through
  the shared-memory-free GDN recurrence and give only the prompt rows to the smem-heavy chunked
  scan, so each kernel runs at its natural occupancy.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
hardware_features:
  - occupancy (shared memory per block)
  - two launches per layer instead of one
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - 16 key heads, 32 (9B) or 48 (27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - flat-token-budget-continuous-batching
  - gdn-two-pass-prep-scan-prefill
  - gdn-decode-register-resident-state
  - gdn-decode-persistent-prefetch
  - mixed-verify-prefill-step
  - varlen-block-sequence-lookup-prefix-sum
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Qwen3.8-27B bf16 load test on an H100: linear-attention time 1,178 -> 1,031 ms of a 7.4 s
      run; throughput at 64 requests +2%"
lineage:
  origin: original to pocket-engine (no external source cited in the commit or transcript)
  credit:
    - project contributors (pocket-engine)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine runs continuous batching with a flat token budget, so one forward step can mix decoding sequences
(one token each), sequences verifying speculative drafts (a few tokens each, run as decode tokens), and prompt
chunks. Before this change, any step that contained prompt tokens sent every sequence's GDN work through
`gdn_scan`, the chunked prefill kernel. Its blocks are sized for the chunked scan's shared memory (tens of KB, one
or two blocks per SM), and the one-token and verifying rows ran the token-by-token path inside those blocks. Those
rows were therefore throttled to the scan's low occupancy, even though the decode recurrence needs no shared memory
and runs many blocks per SM.

The fix launches two kernels per GDN layer in mixed steps: the decode recurrence for the leading one-token and
verifying rows, and `gdn_scan` for the prompt rows only.

## How it works

The scheduler (`src/sched.rs`) puts one-token and verifying rows at the head of the step. The model records how many
there are (`v.head`). In the GDN layer, with `s` sequences in the step and `d = v.head.min(s)`:

```
if d > 0:  launch decode recurrence over sequences 0..d
if d < s:  offset cu_seqlens, slots, fresh, outs pointers by d rows
           split = gdn_split(s - d, hv, gpu)
           launch gdn_scan[split] over sequences d..s
launch gdn_norm over all tokens
```

Pointer offsetting keeps the scan's per-sequence arrays (`cu`, `slots`, `fresh`, `outs`) aligned with its new first
sequence, and `gdn_split` sizes the column split by the number of prompt sequences only, not the whole step. At the
commit the decode-row kernel was `gdn_recurrent`; current code routes those rows to `gdn_decode`, the later decode
kernel, with the same reasoning.

## Why it fits the hardware and the model

The two kinds of row have opposite resource shapes. Decode rows are bandwidth-bound reads and writes of the full
state with no shared memory; they want as many blocks resident as possible to keep loads in flight. Prompt rows are
latency-bound sequential chunk walks with large shared-memory tiles; they want few, fat blocks. Putting both in one
kernel forces the decode rows into the scan's occupancy class. Sorting rows by type in the scheduler makes the split
a single integer, so the cost is one extra launch per layer in mixed steps only.

## Results

| Conditions | Before | After |
|---|---:|---:|
| H100, Qwen3.8-27B bf16, load test, linear-attention time in a 7.4 s run | 1,178 ms | 1,031 ms |
| same, throughput at 64 requests | baseline | +2% |

## Tradeoffs and pitfalls

- The split relies on the scheduler's row order; if a future scheduler interleaves row types, the single-offset
  split silently sends decode rows back into the scan (still correct, just slow) or needs a gather.
- One extra launch per GDN layer in mixed steps (not measured separately).
- The gain is modest end to end (+2%) because linear attention is about 1 s of the 7.4 s run on 27B. The commit
  measured only this one configuration; no record covers other prompt mixes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Flat token-budget continuous batching step](<../prefill-batching/flat-token-budget-continuous-batching.md>)
- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Mixed step: speculative verify rows and prefill chunks in one forward](<../speculative/mixed-verify-prefill-step.md>)
- [Block-wide prefix sum to map blocks to sequences in varlen prefill](<./varlen-block-sequence-lookup-prefix-sum.md>)

<!-- END GENERATED REFERENCES -->
