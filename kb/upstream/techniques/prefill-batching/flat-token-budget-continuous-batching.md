---
id: flat-token-budget-continuous-batching
name: Flat token-budget continuous batching step
category: prefill-batching
secondary_categories:
  - serving-system
summary: "Each engine step is one forward pass over a flat token list: every running sequence's next
  token first, then prompt chunks of newly admitted requests up to a token budget (4,096 by
  default), so arrivals start next step and long prompts spread over steps."
hardware:
  - H100 SXM (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features: []
model_features:
  - fixed-size recurrent state per request (Gated DeltaNet hybrid)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - conservative-kv-admission-no-preemption
  - async-overlap-scheduler-unneeded
  - merged-decode-left-padded-kv
  - fixed-batch-window-bounded-queue
  - prefill-cadence-vs-decode-latency
  - paged-kv-16-token-blocks-refcounted
  - cuda-graph-per-decode-step-shape
  - varlen-block-sequence-lookup-prefix-sum
projects:
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: "H100, 64 in flight: 7,502 tok/s vs vLLM 0.31.0 5,467 (median TTFT 0.056 vs 0.13 s); RTX
      5090: 5,554 tok/s vs native Candle engine 282"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "H100, 0.8B bf16, 64 in flight: 9,114 tok/s vs vLLM 6,057 (TTFT p50 0.065 vs 0.166 s)"
lineage:
  origin: Iteration-level scheduling from Orca (Yu et al., OSDI 2022) and chunked prefill with
    stall-free batching from Sarathi-Serve (Agrawal et al.); the no-preemption admission rule is
    Switchyard's simplification.
  credit:
    - Orca (Yu et al.)
    - Sarathi-Serve (Agrawal et al.)
    - Claude Code (switchyard-cuda)
    - project contributors (pocket-engine)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2403.02310
---

## What it does

The engine runs in steps, and each step is one forward pass over a flat list of tokens from many requests. The
list starts with the next token of every running (decoding) sequence. The scheduler then tops it up with prompt
tokens from newly admitted requests until the step holds `--max-batch-tokens` tokens (4,096 by default). A new
request starts on the very next step instead of waiting for a batch to finish, and a prompt longer than the
leftover budget simply continues in later steps.

It replaced batch-at-a-time engines in which arrivals waited for the current batch and long prompts stalled
decode; in Switchyard's native engine the mean active rows were 4.7 of 8.

## How it works

The scheduler (`src/sched.rs` in pocket-engine) is pure CPU code with unit tests and no GPU dependency. Per
step it emits a token list plus, for every token, its sequence id and position:

```
step = []
for seq in running:                 # decode rows first
    step.push(seq.next_token, seq.id, seq.pos)
budget = max_batch_tokens - len(step)
for req in admitted_prefilling:     # then prompt chunks, oldest first
    n = min(budget, req.remaining_prompt)
    step.extend(req.prompt[req.done : req.done+n], req.id, positions)
    budget -= n
    if budget == 0: break
admit new requests if prompt+max_tokens fits KV and a state slot is free
```

Execution then treats the list as one big batch:

- Projections and MLPs are plain GEMMs over all tokens at once (switchyard-cuda fused the linear-attention
  inputs q, k, v, z, b, a into one GEMM, the attention q/k/v into one, gate and up into one).
- Attention and Gated DeltaNet kernels index per sequence: paged KV for attention, a per-request recurrent
  state for GDN. Decode rows lead the list so kernels can route them to a decode-specialized path (for
  example `gdn_recurrent`) and the prompt rows to the chunked path.
- Decode-only steps replay a CUDA graph captured at startup per padded batch size.
- Sampling runs on the GPU; only token ids return to the host.

Admission is whole-request and conservative (see [conservative-kv-admission-no-preemption](<./conservative-kv-admission-no-preemption.md>)): KV blocks for
prompt + `max_tokens` plus one recurrent-state slot, so nothing is preempted. `--max-seqs` caps concurrency and
is lowered automatically to fit memory.

## Why it fits the hardware and the model

Decode rows are weight-bandwidth bound; adding prompt tokens to the same step reuses each weight read for many
more rows at almost no extra cost, until compute saturates. The token budget bounds how long one step can take,
so a long prompt cannot stall decode for more than one budget's worth of compute. Hybrid GDN models fit well
because the per-request state is fixed size and the chunked GDN prefill form works on any slice of a prompt.

## Results

switchyard-cuda against vLLM 0.31.0 on one RunPod H100 SXM, and on an RTX 5090, streamed chat completions with
60-200-token prompts and 16-64 output tokens, greedy, default flags (`docs/cuda-engine.md` at bf4d257; output
tok/s, median TTFT):

| In flight | H100 switchyard-cuda | H100 vLLM 0.31.0 | RTX 5090 switchyard-cuda | RTX 5090 native Candle engine |
|---:|---|---|---|---|
| 1 | 415, 0.044 s | 346, 0.028 s | 306, 0.043 s | 96, 0.11 s |
| 8 | 2,258, 0.046 s | 1,633, 0.060 s | 1,812, 0.043 s | 167, 1.0 s |
| 64 | 7,502, 0.056 s | 5,467, 0.13 s | 5,554, 0.051 s | 282, 5.3 s |
| burst of 64 | 4,939 | 4,299 | 4,593 | 283 |

pocket-engine on one H100, Qwen3.5 0.8B bf16 (`docs/benchmarks.md`): 590 / 3,142 / 4,586 / 7,087 / 9,114 tok/s
at 1 / 8 / 16 / 32 / 64 in flight, against vLLM's 440 / 1,911 / 3,124 / 4,855 / 6,057; TTFT p50 at 64 was
0.065 s against 0.166 s. These are whole-engine comparisons (kernels, graphs and GPU sampling included), not an
isolated measurement of the scheduling rule.

pocket-engine on an MI325X (Qwen3.8-27B bf16, matched output lengths, 2026-10-14) shows the admission tradeoff at
high concurrency. With 256 requests in flight, steady-state steps carried 240-256 decode rows, but ramping from 36
to 256 rows took about 4 s of prompt work, with single mixed steps up to 1 s, so prompt speed set the 128 and 256
rows of the table. Because pocket-engine admits new prompts into decode steps sooner, its median first token at 256
was 0.49 s against vLLM's 1.20 s, while median request latency was 5.78 s against 5.25 s and throughput 6-11% lower
(1,402 vs 1,485 at 128, 1,492 vs 1,669 at 256). vLLM compiles graphs for up to 16,384 tokens per step against
pocket-engine's default budget of 4,096. A `--max-batch-tokens` sweep at 256 in flight found that 8,192 tied vLLM's
throughput but worsened latency, so the default stayed at 4,096. An earlier test of 16,384 on the 9B left throughput
at 2,620 tok/s; that run's slowdown turned out to be the load client, not the budget.

## Tradeoffs and pitfalls

- Reserving `max_tokens` up front packs fewer requests than optimistic admission when outputs end early; at
  256K context it would cap concurrency hard.
- A large token budget raises throughput for prompt-heavy load but lengthens the steps that carry prompt
  chunks, which every decoder waits on. The budget is the same knob discussed in
  [prefill-cadence-vs-decode-latency](<./prefill-cadence-vs-decode-latency.md>).
- Kernels must handle ragged per-sequence segments; a mixed step needs varlen indexing in attention and GDN
  (see [varlen-block-sequence-lookup-prefix-sum](<../linear-attention-ssm/varlen-block-sequence-lookup-prefix-sum.md>)).
- Host time per step stayed at 0.01-0.04 ms, so no overlap scheduler was needed (see
  [async-overlap-scheduler-unneeded](<./async-overlap-scheduler-unneeded.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>)

## Related techniques

- [Conservative KV admission: reserve prompt plus max output, no preemption](<./conservative-kv-admission-no-preemption.md>)
- [Overlap (async) scheduler unnecessary when host time per step is tiny](<./async-overlap-scheduler-unneeded.md>)
- [Merge varied-length prefills into one decode batch with left-padded KV](<./merged-decode-left-padded-kv.md>)
- [Fixed short batch window with bounded queue and batch bounds](<./fixed-batch-window-bounded-queue.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Block-wide prefix sum to map blocks to sequences in varlen prefill](<../linear-attention-ssm/varlen-block-sequence-lookup-prefix-sum.md>)

<!-- END GENERATED REFERENCES -->
