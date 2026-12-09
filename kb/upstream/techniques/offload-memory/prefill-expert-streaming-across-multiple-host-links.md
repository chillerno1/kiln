---
id: prefill-expert-streaming-across-multiple-host-links
name: Prefill expert streaming split across every fast host link
category: offload-memory
secondary_categories:
  - multi-gpu
  - prefill-batching
summary: During prefill, stream the RAM-resident experts no GPU holds over several GPUs' host links,
  sending each expert to whichever GPU's queued copies finish first with the main GPU's link counted
  twice, round-robin enqueue across GPUs, and link speeds quantized so the split is deterministic;
  skip slow x4 links, where it measured slower.
hardware:
  - 2x RTX 3090 on PCIe 3.0 x16 CPU lanes (i9-10900X / X299, 156 GB DDR4)
  - 2x RTX 3090 with GPU0 PCIe 4.0 x16 and GPU1 PCIe 3.0 x4 (i7-12700K, 128 GB DDR4)
hardware_features:
  - two independent PCIe x16 host links (12.4 GB/s each measured)
  - per-GPU H2D copy queues and staging buffers
  - CUDA stream launch queue (~1K entries)
model_features:
  - MoE where every long-prompt chunk touches nearly every expert (384 experts x 40 layers)
  - non-resident experts in a host RAM arena
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - prefill-expert-streaming-staging-buffers
  - slow-pcie-slot-second-gpu-options
  - large-prefill-chunk-size
  - multi-gpu-tiered-expert-placement
  - adaptive-gpu-expert-cache
  - tiered-expert-placement-vram-ram-nvme
  - layer-major-whole-prompt-moe-prefill
  - interleaved-paired-ab-order-swap
  - measured-network-cpu-aware-placement
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "dual PCIe 3.0 x16 host, arena 110: 64K prefill 441 -> 505 tok/s; with adaptive GPU1 at
      arena 135: 64K 503 tok/s (+14%), 3K 335 tok/s (+23%), teacher-forced decode 28.8 tok/s (+11%);
      on the x4 reference box it stays off (bit-identical to before)"
  - project: dsx
    status: rejected
    date: 2026-10-24
    result: "main weight 2: warm 2,031-token prefill 461.85 -> 423.86 tok/s (-8.23%), 64-token increment
      -3.30%, decode unchanged"
  - project: dsx
    status: experimental
    date: 2026-10-24
    result: "main weight 4: warm full prefill 462.26 -> 472.44 tok/s (+2.2%), increments within 0.3%;
      kept experimental only"
lineage:
  origin: "Andrey Marinov (akmarinov), fork branch gpu1-x16 the tested revision, merged upstream as
    dsx PR #10 / 0b065e3 (authored by him) after a rebase that made it T16-aware. The x4 rejection
    was a Codex agent experiment on dsx's 2026-10-24 gauntlet branch."
  credit:
    - Andrey Marinov (akmarinov)
    - the project team and the dsx sessions (integration, x4 screen)
  confidence: high
  source_urls:
    - https://github.com/akmarinov/dsx/commit/450d5cec525eb9ad8a60674741024fff515d3ffb
---

## What it does

dsx prefills long prompts in chunks. Every chunk routes tokens to nearly every expert, so the experts that no GPU
holds (about 100 GB of the RAM arena) are streamed from pinned host memory to the GPU once per chunk and computed
there with batched GEMMs. On a box where the second GPU sits on its own fast PCIe link, a single-link stream wastes
half the host-to-GPU bandwidth, and GPU1 is underused: during decode it idled at 0-44% while GPU0 ran at 94-100%. This technique
splits the stream: each non-resident expert of a layer goes to whichever GPU will finish its queued copies first,
and that GPU copies it into its own staging buffers and computes it.

## How it works

1. **Eligibility.** At startup dsx measures each GPU's memory and host-to-device bandwidth. An aux GPU
   whose link is at least half the main GPU's takes part in the stream; a slower one (PCIe 3.0 x4 at 3.3 GB/s against
   24.7 GB/s) does not. `DSX_AUX_STREAM=1/0` overrides.
2. **Assignment.** For each prefill layer, the experts not resident on any GPU are assigned one by one to the GPU
   whose queued H2D copies will complete first, given the bytes already queued and the link speed. The main GPU's
   link counts twice (`DSX_STREAM_MAIN_W`, default 2) because the aux GPU must also compute its own larger resident
   set during the same layer (2,181 experts against GPU0's ~1,100), and at 12.4 GB/s an expert's compute costs about
   as much as its copy.
3. **Determinism.** Link speeds are rounded to quarters of the main GPU's before the assignment, so run-to-run noise
   in the startup measurement never changes which GPU gets which expert. That matters because the GPU that computes
   an expert changes the f32 partial-sum order and therefore the output.
4. **Buffers and streams.** Each aux GPU gets its own four staging buffers and copies on its own side stream, the
   same double-buffered copy-while-computing scheme the main GPU uses (see [prefill-expert-streaming-staging-buffers](<../prefill-batching/prefill-expert-streaming-staging-buffers.md>)).
5. **Round-robin enqueue.** The host issues both GPUs' expert work interleaved, one `queue_expert` per GPU in turn.
   A CUDA stream accepts only about 1K queued operations before `cuLaunch` blocks the host; queueing GPU1's whole
   layer first filled its queue, blocked the host, and left GPU0 idle.
6. **Interaction with swapping.** A fast-linked aux GPU may also run an adaptive expert cache, but only when the arena
   can hold its backing copies (at most 5% of expert bytes pushed to the file); otherwise it keeps a fixed set and
   still streams.

## Why it fits the hardware and the model

Prefill on a hybrid MoE is bound by host-to-GPU copy bandwidth once chunks are large, because each chunk re-reads the
non-resident experts. Two CPU-attached x16 links double that bandwidth only if both GPUs have spare compute for the
streamed experts, which is why the main GPU is weighted: the aux GPU's link is free but its SMs are partly busy with
its resident experts. On a chipset-attached x4 link the copy is ~7x slower than on the main link, and the extra
traffic shares the path GPU1 needs for its per-layer activations, so there is nothing to gain.

## Results

Dual PCIe 3.0 x16 host (i9-10900X / X299, 156 GB DDR4, `nvidia-smi topo` NODE, 12.4 GB/s per GPU even with both
copying), measured with `dsx gen` cold processes and `dsx eval --decode` on 8 x 1023 held-out code tokens:

| Configuration | Prefill 64K | Prefill 3K | Decode, identical text | Perplexity (decode) |
|---|---:|---:|---:|---:|
| Before: GPU1 fixed, GPU0 streams alone, arena 110 | 441 tok/s | 273 tok/s | 25.8 tok/s | 2.305 |
| GPU1 fixed, prefill over both links, arena 110 | 505 tok/s | - | 26.0 tok/s (arena 135) | 2.303 |
| GPU1 adaptive, both links, arena 110 | 443 tok/s | 169 tok/s | 21.6 tok/s | 2.310 |
| GPU1 adaptive, both links, arena 135 | 503 tok/s (+14%) | 335 tok/s (+23%) | 28.8 tok/s (+11%) | 2.318 |

Main-link weight sweep, warm 8K prefill: all streamed experts on GPU0 15.6 s; split by raw link speed 14.4-15.4 s;
main weight 1.5 / 2 / 2.5 / 3 gave 13.3-14.0 / 12.9-13.3 / 13.2-13.4 / 13.5 s, so 2 became the default. The enqueue
bug (GPU1's whole layer first) measured 385 tok/s, slower than no split.

The decode gain in the last row is from GPU1's adaptive cache (CPU share of picks 24-26% -> 17-22%), not from the
stream split; a bigger arena alone with GPU1 fixed did not change decode (25.8 vs 26.0 tok/s).

On the x4 reference box (the test machine), Codex forced `DSX_AUX_STREAM=1` in an off/on/on/off screen with identical expert
membership (1,240 main / 2,750 aux), T16 weights, 14 CPU workers at 125 W, three rounds of a 2,031-token prompt plus
256- and 64-token increments:

| Warm path | Off | On (main weight 2) | Change |
|---|---:|---:|---:|
| Full 2,031-token prefill | 461.85 tok/s | 423.86 tok/s | -8.23% |
| 256-token increment | 159.15 | 159.63 | +0.30% |
| 64-token increment | 108.71 | 105.12 | -3.30% |
| Forced decode after full prompt | 37.37 | 37.35 | -0.05% |

With main weight 4 the full prefill went 462.26 -> 472.44 tok/s (+2.2%) and increments changed less than 0.3%; that
setting was kept experimental only.

## Tradeoffs and pitfalls

- Moving an expert between GPUs changes f32 summation order, which moves an 8K prompt's final logits by up to ~4-5
  (routing near-ties flip downstream). Quantizing link speeds to quarters keeps the assignment, and so the output,
  stable across runs. Prefill-path perplexity on 8K tokens was
  2.313 without the split and 2.308 with it; `dsx cmp` against the CPU reference matched top-1 on 28/32 tokens
  (adaptive, arena 135) against 30/32 before.
- Mind the per-stream launch queue (~1K entries): interleave work across GPUs instead of filling one GPU's queue.
- An idle fraction during decode does not imply spare capacity during prefill. On the x4 box the trace showed extra
  peer traffic and the main GPU waiting.
- An adaptive aux cache needs arena room for backing copies; with arena 110 on a 128 GB host it pushed 3,531 experts
  to the file and both prefill and decode lost (443 / 169 tok/s, 21.6 tok/s decode).
- Halving the per-GPU expert stream exposes the next serial cost: on the dual-x16 host an 8K prefill then spent
  ~4.4 s gathering Engram rows from disk on the host while both GPUs waited (`DSX_PROF`), next to ~2.8 s of attention.
- The contributor's numbers come from one machine and dsx's own code eval; on the test machine it gives no change because GPU1's
  x4 link is below half of GPU0's.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [akmarinov/dsx](<https://github.com/akmarinov/dsx/commit/450d5cec525eb9ad8a60674741024fff515d3ffb>)

## Related techniques

- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<../prefill-batching/prefill-expert-streaming-staging-buffers.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<../multi-gpu/slow-pcie-slot-second-gpu-options.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<../serving-system/measured-network-cpu-aware-placement.md>)

<!-- END GENERATED REFERENCES -->
