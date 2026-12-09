---
id: prefill-expert-streaming-staging-buffers
name: Prefill expert streaming from host RAM through rotating VRAM staging buffers
category: prefill-batching
secondary_categories:
  - offload-memory
  - moe
  - launch-fusion
summary: During chunked prefill, copy only the routed experts that no GPU holds from a pinned host
  arena into a ring of event-gated VRAM staging buffers (four in dsx), so each copy overlaps the
  grouped GEMM of the expert before it, and order each layer's work so the copies start without the
  host blocking first.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine
  - GPU0 PCIe 4.0 x16 (24.7 GB/s measured)
  - GPU1 x4
  - i7-12700K
  - 128 GB DDR4-3200
  - RTX 5070 12 GB (Strata)
  - Radeon AI PRO R9700 gfx12 (Strata)
hardware_features:
  - CUDA copy engine on a side stream
  - cuEventRecord / cuStreamWaitEvent gating
  - pinned hugepage host memory for H2D at link speed
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120"
  - most experts resident only in host RAM
  - long-prompt chunks touch nearly every expert
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - prefill-expert-streaming-across-multiple-host-links
  - hugepage-pinned-host-arena
  - prefill-cpu-share-few-token-experts
  - large-prefill-chunk-size
  - layer-major-whole-prompt-moe-prefill
  - pcie-streaming-of-missed-experts-to-gpu
  - stream-ordered-pinned-ring-uploads
  - batched-expert-dma-cudamemcpybatchasync
  - dequant-then-cublas-prefill
  - engram-prefill-chunk-dedup-and-prefetch
  - hadamard-128-expert-rotation
  - dram-contention-ceiling-host-expert-streaming
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: 8K prompt 16.66 -> 15.84 s with four buffers; with the host-stall reorder 478 -> 505 tok/s
      (v2 quant, 2x RTX 3090, 4K chunks), identical logits; cross-layer prefetch on top (a24272a)
      rejected, 1002.2 -> 950.7 tok/s warm 8K
  - project: other:strata
    status: default
    date: unknown
    result: "docs claim: Qwen3.8-Flash-Next Q2_0 prompt 2,171 tok/s at 32K on RTX 5070 12 GB + 64 GB
      DDR5; gfx12 ring tuning +16% at 4K on R9700, bit-identical; gfx12 32K chunks 20K +12%"
lineage:
  origin: "The four-buffer ring, the host-stall reorder and the rejected cross-layer prefetch are
    original to the project's dsx engine (Claude Code session 1ca18e01, 2026-10-18, and a later
    session on 2026-10-25); no outside source is cited in the commits or transcripts. Overlapping
    H2D copies with compute through multiple buffers and events is a standard CUDA pattern. Copying
    only the experts a batch routes to, and sending few-token experts to the CPU instead, come from
    llama.cpp PR #15346 and ik_llama.cpp PRs #698 / #842. Strata (Niko1221) ships its own
    ring-of-slots prompt stream."
  credit:
    - the project team
    - dsx Claude Code sessions
    - "ggml-org (llama.cpp #15346)"
    - "ikawrakow (ik_llama.cpp #698, #842)"
    - Niko1221 (@coldniko) and Strata contributors
    - Indras-Mirror (Xolotl)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp/pull/15346
    - https://github.com/ikawrakow/ik_llama.cpp/pull/698
    - https://github.com/ikawrakow/ik_llama.cpp/pull/842
---

## What it does

dsx runs DeepSeek-V4.1-Flash-1017 on a desktop where most of the 384 x 40 routed experts live in a pinned host RAM
arena (about 104-108 GB of them on the test machine). Decode can afford to compute those experts on the CPU, but a long prompt
chunk routes tokens to nearly every expert in every layer, so prefill streams the non-resident experts' weights to
GPU0 over PCIe and runs them there as grouped GEMMs over all of the chunk's tokens. Each chunk re-streams the whole
arena. At GPU0's measured 24.7 GB/s that is a floor of about 4.2 s per chunk, and on 2026-10-18 dsx was losing
another ~1.7 s per 4K chunk on top of it.

The technique makes the stream run as close to that floor as possible. It does three things. Weights go through a
small ring of VRAM staging buffers, so the copy engine fills buffer i+1..i+3 while the SMs compute on buffer i. Only
experts that at least one token of the chunk routes to are copied. And each layer's work is ordered so the first
copy is queued before the host ever has to wait on the GPU.

## How it works

**Per layer, in dsx's `prefill.rs`:**

1. The router runs on GPU0 in exact f32. The host groups token picks by expert into spans `(expert, offset, count)`.
   Experts with no tokens get no span, so they are never copied. All spans' token rows and routing weights go up in
   one upload, so the per-expert kernels then run without host syncs.
2. The spans are split four ways: GPU0-resident experts, experts resident on an aux GPU (computed there on shipped
   activations), a CPU share (few-token experts, only for chunks of at most 512 tokens), and the rest, which are
   streamed. With a streaming aux GPU, each streamed expert goes to whichever link frees up first (see
   [prefill-expert-streaming-across-multiple-host-links](../offload-memory/prefill-expert-streaming-across-multiple-host-links.md)).
3. At the start of the layer's expert loop the main stream records every `ev_free[b]`, so the side (copy) stream
   cannot start overwriting a buffer before the main stream has reached this layer's experts.
4. For the n-th streamed expert, `b = n % NSTAGE`. `stage_expert` makes the side stream wait on `ev_free[b]` (the main
   stream is done with that buffer's previous expert), issues three async H2D copies (gate, up, down) from the arena
   into `estage[b]`, and records `ev_ready[b]`. The main stream waits on `ev_ready[b]`, runs the gather, gate/up GEMM,
   SwiGLU, down GEMM and scatter for that expert, then records `ev_free[b]`.

Each staging buffer is sized for the largest expert format,
`3 * inter * dim / 32 * 34 + 4096` bytes (Q8_0-sized blocks), which is about 37.6 MB for this model. Four buffers
cost about 150 MB of GPU0 VRAM, and an aux GPU that streams gets its own four (`aux_prefill_bytes` reserves
`NSTAGE * stage_bytes` when `stream` is set).

**Why four and not two.** With two buffers the copy engine can run only one expert ahead. Per-expert compute time
varies with token count, so one hot expert with many tokens holds its buffer long enough that the copy for the next
one finishes and the link sits idle. Four buffers let copies run up to three experts ahead and absorb that variance.
The commit is a 13-line change: `[Buf; 2]` became `[Buf; NSTAGE]` and `nstaged % 2` became `nstaged % NSTAGE`.

**The host-stall reorder.** Before the fix, each layer's MoE step blocked the host twice before any expert weights
started copying. The first block was a full sync behind the shared expert, needed to read back the activations x to
ship to GPU1. The second was GPU1's pre-handoff sync. During both, the copy engine had nothing queued. The fix moves
the token-row and weight uploads early, while GPU0 is free, and passes them through pinned host buffers so they
queue without a host sync. The host now waits only on an event recorded right after the x copy
(`event_sync(pb.ev_x)`), not on the rest of GPU0's queue, and enqueues the shared expert and the expert loop behind
events. The code comment records the lesson: "a full sync here stalled every layer behind the shared expert while
no weights were copying".

**Strata's version** (a third-party engine, read from its docs) uses the same shape with more knobs. Prompt chunks
are large (8,192 tokens by default, 32,768 on one NVIDIA card or on gfx12), and the streamed ring is sized in bytes
for the model pack: on gfx12 it is 256 slots for chunks below about 6K tokens, 192 up to 12K and 96 above. Its docs
say the next layer's experts stream over PCIe while the current layer's attention runs. With
`STRATA_PREFILL_ROUTED_STREAM=1` an issuer thread keeps at most 16 copies (`..._DEPTH`) queued ahead of the link,
receives each layer's routing as soon as the router has run, and drops any not-yet-copied expert that no token of
the chunk routes to. Routed experts land in the same slots as before, so outputs are bit-identical. When the page
cache is smaller than the model's file set, a host planner picks the chunk and ring sizes that minimize predicted
bytes read per prompt and prints lines like `chunk 8192 -> 3840, ring 96 -> 96`.

## Why it fits the hardware and the model

The model has 384 experts per layer and 6 picks per token, so a chunk of a few thousand tokens touches nearly every
expert. Streaming each one once per chunk and running it over all of its tokens turns hundreds of thousands of
per-token expert GEMVs into a few thousand grouped GEMMs. The link becomes the floor: about 104 GB per chunk over
PCIe 4.0 x16. The copy engine runs independently of the SMs, so the copies and the GEMMs can overlap fully if the
copy queue never runs dry. Two things drain it: the host waiting on the GPU before it queues copies, and too few
buffers to run ahead of uneven compute. The pinned hugepage arena ([hugepage-pinned-host-arena](../offload-memory/hugepage-pinned-host-arena.md))
is what makes the copies run at link speed at all.

The same reasoning says when not to stream an expert. A copy costs the link the expert's whole weight however few
tokens use it. The dsx survey put a streamed expert at about 0.39 ms against about 0.05 ms per token for a CPU int8
GEMM, a break-even of roughly 6-8 tokens per expert. That is why short chunks give their few-token experts to the
CPU ([prefill-cpu-share-few-token-experts](prefill-cpu-share-few-token-experts.md)) and why skipping unrouted experts
matters most for short follow-up turns. Once later kernel work made prefill GPU0-compute-bound, the link was no
longer the critical path, and moving more copies earlier stopped paying (see the cross-layer prefetch below).

## Results

| Project | Change | Conditions | Before -> after |
|---|---|---|---|
| dsx | Host-stall reorder alone | 2x RTX 3090 (the test machine), v2 quant, 8K prompt in 4K chunks, 32K ctx | 16.74 -> 16.55 s (~1%), identical logits and tokens |
| dsx | Four staging buffers ([revision omitted]), on the reorder | same | 16.66 -> 15.84 s, same logits |
| dsx | Reorder + four buffers together | same | 478 -> 505 tok/s; expert loop at ~75% of the PCIe floor |
| dsx | With tensor-core attention and Engram dedup (FINDINGS section 5) | same box, 8K prefill | 478 -> 508 tok/s |
| dsx | Whole 8K prompt as one chunk (flag only, for comparison) | same | 499 -> 607 tok/s, but GPU0's expert cache shrank 1,106 -> 814 experts and decode slowed |
| dsx | Cross-layer prefetch, `DSX_PREFILL_XLAYER_GB=1.0` (a24272a), **rejected** | the test machine, 8,000-token prompt, 8K chunk, 256K ctx, DSX_ADAPT=0, warm | 1002.2 -> 950.7 tok/s; equal-VRAM baseline 998.5 |
| dsx | CPU share of few-token experts, chunks <= 512 tokens | the test machine server turns of 60-300 tokens | 1137 -> 738 ms, 2227 -> 1698 ms; 2% slower at 1024 tokens, 5-20% slower at 2048-3000 |
| Strata | Ring prompt stream, `--prefill auto` (docs) | RTX 5070 12 GB, Ryzen 5 7600, 64 GB DDR5-5200, Windows, Qwen3.8-Flash-Next Q2_0, engine 0.1.26 | 536 tok/s at 1K, 1,299 at 4K, 2,171 at 32K |
| Strata | gfx12 ring 256/192/96 slots (was 96) (docs) | R9700 | prompt 4K +16%, 2K +2%, 8K +3%, bit-identical |
| Strata | gfx12 bare `--prefill auto` takes 32,768-token chunks (was 16,384) (docs) | R9700, IQ3_S | 20K +12%, 32K +1.3%, 64K +2.6% (UD-Q4_K_XL 20K +26%); first-token KL vs 16,384 at most 5e-5 |

The reorder alone gained only 1%, which told the agent that host stalls were not the main loss. Profiling the
reorder build then showed the expert loop at about 75% of the PCIe floor, which led to the buffer count. The two
together gave the 6%. The commit message records the state afterwards: "The expert loop is now ~75% of the PCIe
floor." A later survey (2026-10-22) estimated that raising the stream to ~95% of the link would add about 20%.

The cross-layer prefetch (2026-10-25) copied the next layer's first streamed experts (lowest ids first) into a
separate pool during the current layer's tail, so the link could work through the next layer's attention. It was
exact against an equal-placement baseline and about 5% slower. nsys showed why. By then prefill on the test machine was bound by
GPU0's compute (kernels busy 73% of the time) and not its link (busy 40%, 72 GB per round at ~22 GB/s), so the
link's idle time during attention was not on the critical path. The prefetch also queued the layer's own staging
copies behind it and wasted some copies, so GPU0 waited on copies longer. In that warm 8K round, ~6.2 s of GPU0's ~8 s
was kernels (a cuBLAS-internal `Kernel2` 1.4 s, `dequant_t16_f16_specialized` 1.0 s, `indexer_score` 0.7 s,
`sparse_attn_tc` 0.6 s, f16 GEMMs ~1.3 s), and ~0.53 s was idle at the end of each of 21 full-length layers waiting
for GPU1's share over its x4 link (~25 ms per layer). Strata streams the next layer during attention by default,
which suggests its prompt path is link-bound where dsx's no longer was.

The routed-only copy and CPU share have outside numbers that dsx did not reproduce. ik_llama.cpp PR [#698](<https://github.com/ikawrakow/ik_llama.cpp/pull/698>) claims
GPT-OSS-120B pp4096 244 -> 411 tok/s at ubatch 1024 and 761 -> 1015 tok/s at ubatch 4096. Xolotl claims a
272-token follow-up turn went from 33.5 to 12 s. ik only sends MoE work to the GPU when
`batch * active >= 32 * total`, which for 6-of-384 is 2048 tokens.

## Tradeoffs and pitfalls

- **VRAM.** Four ~37.6 MB buffers per streaming GPU, plus the prefill activation buffers. The buffers come out of
  the expert cache budget, and so does a bigger chunk: the 8K single chunk cost GPU0 292 cached experts.
- **Each chunk re-streams the whole arena.** Small chunks multiply the PCIe floor, which is why bigger and
  layer-major chunks are the next lever ([large-prefill-chunk-size](large-prefill-chunk-size.md),
  [layer-major-whole-prompt-moe-prefill](layer-major-whole-prompt-moe-prefill.md)).
- **"Streaming" time may not be streaming.** On the UD-IQ1_M build (2026-10-21) the expert loop looked link-bound at
  ~13 GB/s, but nsys at 340 tokens showed `dequant_f16` taking 8.4 s of GPU time (25,260 calls at 333 us each) with
  the H2D copies running underneath it. The fix (3f42d90, `dequant_f16_iq8`: one thread per 8-weight group, one
  16-byte store) took a 3000-token prefill from 10.5 to 7.68 s (285 -> 390 tok/s) with identical logits. Check the
  timeline before blaming the link ([dequant-then-cublas-prefill](../gemm-gemv/dequant-then-cublas-prefill.md)).
- **Event discipline.** The side stream must not start a layer's copies until the main stream reaches that layer's
  experts (record every `ev_free` first), or it overwrites a buffer still in use. Every copy must be gated on the
  buffer's `ev_free` and every consumer on `ev_ready`.
- **Host syncs hide anywhere.** A full device sync to read back a small tensor stalls the whole queue. Sync on the
  event that covers just that copy, and use pinned staging for small uploads so they queue asynchronously.
- **Prefetching earlier is not free.** Copies issued ahead of time queue in front of the layer's own critical copies
  on the same engine. Measure whether the link or the SMs bind before adding lookahead.
- **Determinism.** Which device computes an expert changes the order of the f32 sums. dsx quantizes link speeds (to
  quarters of the main link, and the CPU-share link to 4 GB/s steps) so startup measurement noise does not move
  experts between devices and change the last bits.
- **CPU share limits.** Above ~512 tokens few experts have few tokens, the x download stalls the stream, and the CPU
  competes with the link for DRAM bandwidth ([dram-contention-ceiling-host-expert-streaming](../offload-memory/dram-contention-ceiling-host-expert-streaming.md)).
- **A misattributed result.** One harvest summary listed "rotating activations instead of weights: 3K 217 -> 300
  tok/s" with this technique. That change (995d115 / cf7752f) is unrelated to staging. It made prefill rotate the
  activations of Hadamard-rotated experts instead of un-rotating their dequantized weights (3K 217 -> 300 tok/s, 8K
  338 -> 472 on the v4 quant) and belongs to [hadamard-128-expert-rotation](../quant-weights/hadamard-128-expert-rotation.md).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [sched : copy only the used experts when offloading prompt processing](<https://github.com/ggml-org/llama.cpp/pull/15346>)
- [Offload only activated experts to the GPU](<https://github.com/ikawrakow/ik_llama.cpp/pull/698>)
- [Make only-active-expert-offload on by default and add to llama-bench](<https://github.com/ikawrakow/ik_llama.cpp/pull/842>)

## Related techniques

- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<./prefill-cpu-share-few-token-experts.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<../offload-memory/stream-ordered-pinned-ring-uploads.md>)
- [Batched expert uploads via cudaMemcpyBatchAsync](<../offload-memory/batched-expert-dma-cudamemcpybatchasync.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)

<!-- END GENERATED REFERENCES -->
