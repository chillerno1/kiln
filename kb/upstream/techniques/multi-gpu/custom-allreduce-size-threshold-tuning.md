---
id: custom-allreduce-size-threshold-tuning
name: Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull,
  multicast two-shot)
category: multi-gpu
secondary_categories:
  - methodology
summary: "Pick the all-reduce algorithm per message size and TP degree from measurements on the
  target node; SGLang's SM90 TP8 table uses one-shot push up to 128 KB, two-shot pull at 256-384 KB
  and two-shot pull with NVLS multicast from 512 KB, and an SM100-only 2shot_push row from SGLang
  #42811 suggested the SM90 table had room."
hardware:
  - 8x H200 SXM (sm_90a) NVSwitch
  - GB200 TP4 (upstream numbers)
hardware_features:
  - NVLink P2P custom all-reduce (one-shot push, two-shot pull, two-shot push)
  - NVLS multicast
  - CUDA-graph-captured collectives
model_features:
  - many small decode all-reduces per step (about 124-125 per verify graph)
  - o_proj all-reduce of [T, 8192] BF16
  - MoE output all-reduce of [T, 4096] BF16
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - allreduce-read-result-in-workspace
  - nvls-multimem-collectives
  - flag-in-data-small-allreduce-ll-lamport
  - fused-allreduce-residual-rmsnorm
  - symmetric-buffers-without-multicast
projects:
  - project: muse-serving
    status: default
    date: unknown
    result: "Reference: o_proj all-reduce at 8 tokens (128 KB) uses one-shot push; 16-24 tokens two-shot
      pull; 32+ tokens two-shot pull with multicast"
  - project: muse-serving
    status: experimental
    date: 2026-10-23
    result: "Lead only: priced at about 0.5-0.7 ms per step at concurrency 16/32 if H200 behaves like
      GB200; no sweep result recorded"
lineage:
  origin: "SGLang's custom all-reduce v2 and its per-size config tables (SGLang team); the 2shot_push
    row for SM100 came from SGLang PR #42811."
  credit:
    - SGLang team (custom_all_reduce_v2)
    - "SGLang PR #42811 author(s)"
  confidence: medium
  source_urls:
    - https://github.com/sgl-project/sglang/pull/35192
    - https://github.com/sgl-project/sglang/pull/42811
    - https://github.com/sgl-project/sglang/pull/43296
---

## What it does

A custom all-reduce library has several algorithms with different latency/bandwidth tradeoffs, and the best one
changes with message size and the number of ranks. SGLang's custom all-reduce v2 picks the algorithm from a table
keyed by architecture, TP size and byte count, and the table is baked in at graph-capture time. Tuning that table for
the actual node (rather than inheriting one measured on another architecture) is the technique.

On Muse Spark decode, one verify graph runs about 125 small all-reduces, and all-reduces took about 1.2-3.5 ms of
each decode step, so a few microseconds per call matter.

## How it works

The algorithms in the v2 table:

- **one-shot push**: each rank writes its whole input into every peer's buffer, then each rank sums all 8 locally.
  Lowest latency (one exchange), but every rank receives 7x the message, so it wins only for small messages.
- **two-shot pull**: reduce-scatter then all-gather; each rank pulls and reduces 1/8 of the message from all peers,
  then the reduced slices are gathered. Two exchanges, but each link carries about 2x the message instead of 7x.
- **two-shot pull with multicast**: the gather phase writes the reduced slice once to an NVLS multicast address
  (`st.multimem`) so the switch replicates it to every rank.
- **two-shot push** (the SM100 row added by [#42811](<https://github.com/sgl-project/sglang/pull/42811>)): the reduce-scatter phase pushes instead of pulling.

Stock SM90 TP8 thresholds (`custom_all_reduce_v2.py` L290-293): one-shot push up to 128 KB, two-shot pull at
256-384 KB, two-shot pull with multicast from 512 KB. For Muse's o_proj all-reduce of [T, 8192] BF16 that means
one-shot push at 8 tokens (128 KB), two-shot pull at 16-24 tokens, and multicast two-shot at 32+ tokens. The MoE output
all-reduce of [T, 4096] BF16 follows its own rows.

The tuning method is a sweep: for each message size seen in serving (here 128 KB to 4 MB at verify widths), time each
algorithm inside a captured graph on the target node and write the winner into the table for that arch and TP size.

## Why it fits the hardware and the model

On NVSwitch nodes, small messages are bound by synchronization latency (barriers, flag round-trips), which favors
one-shot; large messages are bound by per-GPU NVLink bytes, which favors two-shot and multicast. Hopper and Blackwell
differ in NVLink bandwidth and multicast support, so a table tuned on one arch can be wrong on the other. Speculative
decoding multiplies the token count per step (verify blocks of 8+ tokens per request), which pushes decode all-reduces
into the 128 KB-4 MB range where the crossovers sit.

## Results

- Upstream [#42811](<https://github.com/sgl-project/sglang/pull/42811>) on GB200 TP4: 1 MB 7.9 -> 6.4 us, 2 MB 12.5 -> 8.2 us, 4 MB 18.7 -> 13.0 us. Dev 3's literature
  subagent (2026-10-23) attributed these GB200 TP4 numbers (1 MB 7.92 -> 6.44 us, 2 MB 12.50 -> 8.21, 4 MB 18.73 ->
  13.00, -19 to -34%) to SGLang PR [#35192](<https://github.com/sgl-project/sglang/pull/35192>), with [#42811](<https://github.com/sgl-project/sglang/pull/42811>) being the merged change that added the SM100-only row.
- The same note sized Muse's decode all-reduce at 16 KB per row, so a DFlash verify step moves about 128 KB at c=1,
  512 KB at c=4, 2 MB at c=16 and 4 MB at c=32, right in the band where the algorithm choice changes. The only H200
  point it found upstream was SGLang [#43296](<https://github.com/sgl-project/sglang/pull/43296>), which forced `2shot_pull` on H200 TP4: 8 MB in 42.4 us inside a CUDA
  graph, with no numbers below 8 MB.
- Muse priced porting a 2shot_push row to SM90 at about 0.5-0.7 ms per step at concurrency 16/32, if H200 behaved
  like GB200. No SM90 sweep result was recorded, so the gain on Hopper is unmeasured.
- The stock thresholds above were then used as the reference when the team built the read-once all-reduce, which only
  applies on the multicast two-shot path (32+ tokens on the o_proj).

## Tradeoffs and pitfalls

- A world size whose graph table has no multicast range never exercises multicast code; Muse had to widen TP4's table
  to test a multicast-only change on a TP4 rig.
- Thresholds are captured with the graph; changing them requires recapture, and a mismatch between capture-time and
  run-time sizes silently falls back to another algorithm.
- Raising the custom all-reduce workspace above 16 MB to cover prefill sizes lost to NCCL (custom 0.63 vs NCCL 0.56 ms
  at 128 MiB, 1.26 vs 1.05 ms at 256 MiB) and was killed: custom all-reduce wins only at decode sizes.
- Upstream numbers from another arch and TP size are a lead, not a result; measure on the node.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Kernel\] Barrier-free 2shot_push custom all-reduce for the mid-size band](<https://github.com/sgl-project/sglang/pull/35192>)
- [\[Perf\] \[NVIDIA\] custom-all-reduce: Add 2shot_push all-reduce and retune SM100 TP4/TP8](<https://github.com/sgl-project/sglang/pull/42811>)
- [\[CustomAllReduceV2\] Replace threshold heuristics with ordered dispatch tables](<https://github.com/sgl-project/sglang/pull/43296>)

## Related techniques

- [Read-once all-reduce: consume the result in place from the custom all-reduce workspace](<./allreduce-read-result-in-workspace.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<./flag-in-data-small-allreduce-ll-lamport.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)

<!-- END GENERATED REFERENCES -->
