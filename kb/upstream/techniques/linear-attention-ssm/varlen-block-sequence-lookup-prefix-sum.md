---
id: varlen-block-sequence-lookup-prefix-sum
name: Block-wide prefix sum to map blocks to sequences in varlen prefill
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
summary: Each gdn_prep block finds its (sequence, chunk) by having every thread count the chunk
  units of a slice of the step's sequences and prefix-summing the counts, so steps with hundreds of
  short prompts cost a few loads per thread instead of one thread walking every sequence.
hardware:
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - warp shuffle inclusive scan (__shfl_up_sync)
  - block-wide scan through shared memory
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gdn-two-pass-prep-scan-prefill
  - gdn-mixed-step-row-split
  - flat-token-budget-continuous-batching
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "bench-gdn, 48 heads, 256 prompts of 130 tokens: gdn_prep 2,312 -> 1,641 us on an RTX 5090,
      7,958 -> 4,937 us on an MI325X; outputs unchanged (bench-gdn --check)"
lineage:
  origin: original to pocket-engine (no external source cited in the commit or transcript); the block
    scan itself is a standard GPU primitive
  credit:
    - project contributors (pocket-engine)
  confidence: high
  source_urls: []
---

## What it does

In a varlen prefill step, the kernel grid is laid out over flat work units (here: 32-token chunks of every prompt
sequence in the step), and each block must first find which sequence and which chunk of it it owns. pocket-engine's
`gdn_prep` used to do this with one thread walking `cu_seqlens` from the start, accumulating chunk counts until it
passed its own index. With 256 short prompts in a step, that is hundreds of dependent global loads before any real
work, in every block. The cost showed up while profiling many-prompt steps on the MI325X, where the fix later
cut `gdn_prep` by 38%.

`block_find_unit` spreads the search across the block: each thread counts the units in a contiguous slice of the
sequences, a block-wide prefix sum gives each slice's starting unit, and the one thread whose slice contains the
target walks only its slice.

## How it works

```
per  = ceil(seqs / blockDim)          # sequences per thread
mine = sum over my slice of units(i)  # units(i) = ceil(len_i / unit), 0 for 1-token or verifying rows
incl = warp inclusive scan of mine    # __shfl_up_sync, 5 steps
warp_sum[w] = incl of lane 31; __syncthreads()
incl += sum of warp_sum[0..w-1]       # block-level prefix
if target in [incl - mine, incl):     # my slice holds the target unit
    walk my slice to find (sequence, local unit); write to shared found[0..1]
__syncthreads(); everyone reads found
```

Sequences with one token, or sequences verifying drafts, contribute zero units, because they take the decode
recurrence path rather than the chunked scan. If the target is past the last unit, the result is -1 and the block
exits. Every thread must call the helper, since it contains block barriers.

## Why it fits the hardware and the model

The lookup is pure latency: a chain of dependent loads with no arithmetic to hide behind. Splitting it across 256
threads turns it into a few independent loads per thread plus a log-depth scan in registers and shared memory. The
benefit is largest when many short prompts share a step (agentic or batch-eval traffic with 100-200-token prompts)
and on GPUs with high load latency such as MI325X. For one long prompt the old walk was already short.

## Results

| Conditions (bench-gdn, 48 heads, 256 prompts x 130 tokens) | Before | After |
|---|---:|---:|
| RTX 5090, gdn_prep | 2,312 us | 1,641 us |
| MI325X, gdn_prep | 7,958 us | 4,937 us |

Outputs were unchanged under `bench-gdn --check`.

## Tradeoffs and pitfalls

- All threads must call it (barriers inside); calling it from a divergent branch deadlocks.
- The unit definition must match exactly how the grid was sized and which rows other kernels handle (one-token and
  verifying rows excluded); a mismatch shifts every block's assignment.
- Two `__syncthreads` per block start; negligible next to a chunk's work, but not free for tiny chunks.
- An alternative is to precompute a unit -> (sequence, chunk) table on the host or in a tiny kernel once per step
  and share it across layers; pocket-engine chose the in-kernel scan, which needs no extra buffer or launch.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [Split mixed-step rows between GDN recurrence and chunked scan](<./gdn-mixed-step-row-split.md>)
- [Flat token-budget continuous batching step](<../prefill-batching/flat-token-budget-continuous-batching.md>)

<!-- END GENERATED REFERENCES -->
