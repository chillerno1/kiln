---
id: cuda-graphs-per-verify-width
name: CUDA graphs per speculative verify width (dual-GPU decode + verify)
category: launch-fusion
secondary_categories:
  - speculative
  - multi-gpu
summary: Capture a separate CUDA graph of the whole target forward for every verify width M (1..8 or
  1..16 tokens), for greedy and sampled modes and dense/sparse attention variants, on both GPUs with
  cross-GPU waits as stream wait-value nodes, keep positions and sampling parameters in device
  buffers, and cap draft length so every speculative step replays a captured graph.
hardware:
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P
  - RTX 5090 (sm_120)
hardware_features:
  - CUDA graphs (multi-device capture)
  - cuStreamWaitValue32 / WriteValue32 nodes inside graphs
  - device-side position pointers (pos_ptr)
  - in-graph flag reset
model_features:
  - MTP head
  - DFlash2 block drafter
  - prompt-lookup drafts
  - Gated DeltaNet (replay-based verify)
  - hyper-connections
  - dense vs sparse (QSA) attention modes
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Nanbeige4.3-33B
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - cuda-graph-lifetime-safety-rules
  - graph-capturable-device-side-params
  - graph-replay-safe-flags-and-dependency-counters
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - in-graph-verify-truncation-moe-masking
  - cuda-graph-draft-loop
  - prompt-lookup-ngram-drafting
  - burst-edit-predicted-outputs
  - side-stream-graph-branches
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: "M=1 103.1 -> 118.1 tok/s and DFlash2 88.0 -> 102.0 tok/s when graphs landed (2026-12-03);
      24/24 bit-exact vs eager; draft cap b0ef5c5: eager misses 10-34 -> 0, code_rust 307.6 -> 345.9
      tok/s"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (port of the q4x pattern to the dense 27B engine)
  - project: other:nanbeige
    status: rejected
    date: 2026-10-25
    result: "identical output IDs; rust/sql/reason 72.63/68.53/69.89 TPS with verify graphs vs
      72.65/66.98/70.25 without on an RTX 5090: no consistent gain, left off"
lineage:
  origin: "original to the project's engines: extends the per-step-shape decode graphs of
    switchyard/pocket-engine/Volta/dsx to speculative verify widths on two GPUs; built on the CUDA
    driver graph API"
  credit:
    - the project team + q4x agent sessions (Antigravity/Claude)
    - q38x agent sessions (port)
    - Codex agent (Nanbeige engine)
    - NVIDIA (CUDA graph API)
  confidence: medium
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html
---

## What it does

With speculative decoding, every step verifies a different number of tokens M: the drafted tokens plus one bonus
token, varying with how many drafts the drafter produced. A decode graph captured for M = 1 does not fit a step that
verifies 8 tokens, and an eager verify step on the q4x two-GPU rig is 600 to 1,600 kernel launches, several
milliseconds of host time at a step of about 10 ms.

So q4x captures one graph per verify width, M = 1..8, in each mode the step can run in (greedy or sampled, dense or
sparse attention), on both GPUs, and replays the one that matches. The draft length is capped so that M never
exceeds the largest captured width. A step that misses every graph silently falls back to eager and costs about
twice as long.

## How it works

**Device-resident step inputs.** Every position-dependent kernel reads its position from a device pointer
(`const int* pos_ptr`) instead of a kernel argument. Tokens, positions, `verify_len` and sampling parameters live in
fixed device buffers that the host fills before each replay. Split-KV verify attention uses the device position too.

**Two GPUs, one step.** GPU0's graph holds about 40 layers of attention, Gated DeltaNet, hyper-connection and
MoE-local work plus the lm_head; GPU1's graph holds its expert kernels bracketed by flag waits and publishes. The
cross-GPU handoff uses `cuStreamWaitValue32` / write-value nodes on mapped memory inside the graphs (see
[lock-free-cross-gpu-handoff-mapped-host-wait-value](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)). Flags are static per layer slot and reset by a per-layer
`zero_u32_buf` node at the graph tail, so each replay starts clean.

**Graph cache.** The first version (2026-12-03) captured M = 1 and M = 8 only. Commit [revision omitted] (2026-12-04) replaced
them with a cache keyed by `(t_len in 1..=8, use_sparse)`, built lazily as `GraphExec` objects (RAII-owned), with
separate greedy and non-greedy variants once top-k moved to the GPU so sampled requests (T > 0) also replay graphs.
Wide verify (M = 16..128, used by BurstEdit) has its own graphs or runs eagerly. A failed capture falls back to the
eager `forward_chunk` path.

**Keep every step inside the cache.** Prompt-lookup drafting with `max_draft = 8` could return 8 drafts, which with
the bonus token is M = 9, while `try_run_graph_step` only had graphs for 1..=8. the tested revision caps lookup drafts at
`max_draft.min(7)` (except for long matches, `mlen >= 10`, which take the full `max_draft`). Inside a fixed M = 8
graph, q4x's adaptive VL1 verify length truncates on the device instead of changing the graph
([in-graph-verify-truncation-moe-masking](<../speculative/in-graph-verify-truncation-moe-masking.md>)).

**q38x** keys its cache by `{t, save_replay, logit_out}` with buffers sized for `MAX_GRAPH_TOKENS = 16`, plus a
separate MTP graph map; prefill, eval and BurstEdit with M > 16 run eagerly, and non-graphed eager calls use a
sequence counter for the flags. (The module header comment still says M = 1..=8.)

**Nanbeige (rejected).** With `DSX_NB_SPEC_GRAPHS=1` the Nanbeige engine captures verification batches of at most 9
rows that read position from device memory, keyed by row count, attention split/GQA geometry, int8-PV GQA flag and
the all-logits flag. Algorithm selection for every layer's projections runs on the host before capture.

## Why it fits the hardware and the model

The q4x rig has two RTX 3090s with no P2P, a slow PCIe 3.0 x4 link to GPU1, and a hybrid MoE model with many small
kernels per layer. At batch 1 with an 8-token verify, the GPU work per step is about 10 ms and launch overhead would
add several ms more. Capturing per width trades memory and capture time for removing that overhead on every step.
On a single GPU running larger kernels (Nanbeige on an RTX 5090) the verify step was already GPU-bound, and graphs
did not help.

## Results

| Project | Condition | Result |
|---|---|---|
| q4x, first dual-GPU graphs (2026-12-03) | 2x 3090, Qwen4-35B-A3B, batch 1 | 1,460-1,600 launches per token had cost ~8 ms of CPU; M=1 decode 103.1 -> 118.1 tok/s; DFlash2 88.0 -> 102.0 tok/s; 24/24 bit-exact vs eager |
| q4x, generic (t_len, use_sparse) cache with sampled graphs ([revision omitted]) | same | 24/24 bit-exact; Live API Rust at T=0.6 now graphed at 142.9 tok/s; graph step 10.1-11.4 ms for M=8 with drafting |
| q4x, prompt-lookup cap (b0ef5c5, v0.1.5) | same, code_rust benchmark | eager misses 10-34 -> 0; 307.6 -> 345.9 tok/s; an M=9 eager step was 19.4 ms |
| q38x | 2x 3090, Qwen3.8-27B | unmeasured |
| Nanbeige ([revision omitted]) | RTX 5090, Nanbeige4.3-33B | identical token IDs; 72.63/68.53/69.89 TPS with verify graphs vs 72.65/66.98/70.25 without (rust/sql/reason); left off, single-token graphs stay on |

## Tradeoffs and pitfalls

- **Silent eager fallback is the main failure mode.** Any host-side condition that disables the graph path (an
  M outside the captured range, or a sampling option such as a `presence_penalty` default the graph path did not
  handle) sends the step to eager `forward_chunk` with a large slowdown and no error. Count graph misses as a metric.
- **The graph body is a second code path.** In q4x `enqueue_graph_body` is separate from eager `forward_chunk`. A
  later change (Q8 hyper-connections) stopped writing `hc_normed_bf16`, which the graph body still read: evals (eager)
  passed while graph-mode acceptance fell from 5.37 to 2.59 tokens per step. Test graph mode, not only eager.
- **Kernels sized by `max_ctx` inside graphs launch huge empty grids** every replay; size grids from a fixed
  persistent shape instead (see the persistent indexer grid in q4x).
- **Keys must include every host decision baked into the capture.** In Nanbeige, a key without the attention
  algorithm would silently keep replaying the old kernel.
- **Any kernel taking position by value breaks replay.** Make positions device-resident first.
- Graph sets multiply: widths x greedy/sampled x dense/sparse x two GPUs. Memory per set matters on 24 GB cards.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [6.21. Graph Management — CUDA Driver API Reference Manual 13.5 documentation](<https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<./graph-capturable-device-side-params.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<../speculative/in-graph-verify-truncation-moe-masking.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [BurstEdit: predicted-output burst drafting for edits](<../speculative/burst-edit-predicted-outputs.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)

<!-- END GENERATED REFERENCES -->
