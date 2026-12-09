---
id: large-prefill-chunk-size
name: Larger prefill chunks to amortize per-chunk costs
category: prefill-batching
secondary_categories:
  - offload-memory
  - moe
summary: Raise the prefill chunk (or max batched tokens) from 128-4K up to 8K-32K so streamed
  experts, dequantization and other per-chunk costs are paid fewer times and GEMMs run at higher M;
  the limits are activation VRAM, displaced resident experts, engine memory profiling, and decode
  stalls under concurrent load.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - H200 SXM (sm_90a) 8x NVLink
  - i7-12700K + 128 GB DDR4-3200
hardware_features:
  - PCIe H2D bandwidth
  - tensor cores at large M
model_features:
  - MoE with experts in host RAM
  - MoE top-6 of 384 routed experts
models:
  - DeepSeek-V4.1-Flash-1017
  - Nanbeige4.3-33B
  - Qwen3.8-27B (W4A16 AutoRound)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: PCIe
related:
  - layer-major-whole-prompt-moe-prefill
  - prefill-aliased-scratch-arena
  - prefill-cadence-vs-decode-latency
  - prefill-expert-streaming-staging-buffers
  - pcie-streaming-of-missed-experts-to-gpu
  - prefill-cpu-share-few-token-experts
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-25
    result: warm 8K prefill 868.07 -> 981.32 tok/s (4K -> 8K chunk), GPU0 resident experts 1,161 -> 829;
      2x RTX 3090, 256K ctx
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "batch 4096: 3,968 tokens in 1.8862 s (2,103.75 tok/s), 16K in 11.8008 s (1,388.38 tok/s);
      NVFP4 128 -> 512 only 413 -> 437 tok/s at 16K; RTX 5090"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "1.013 / 0.970 relative at 16 / 32 users; 32-user later-turn TTFT p90 6.86 vs 3.26 s stock:
      rejected"
  - project: other:hyperqwen
    status: rejected
    date: unknown
    result: engine fails to boot under the pinned KV_MEM; 2048 stays
lineage:
  origin: "Generic: bigger chunks amortize fixed per-chunk work. The PCIe-amortization argument for
    offloaded MoE came to dsx through @joaosump's single-3090 V4.1-Flash post (2,200 tok/s prefill
    claim) and Strata's --prefill auto, which picks 4K-32K chunks."
  credit:
    - "@joaosump"
    - "@deepseek_ai (1,000 tok/s prefill target)"
    - Niko1221 / @coldniko (Strata)
    - syv-ai (HyperQwen)
    - Codex (dsx prefill-1000 run, Nanbeige run)
    - Muse serving team
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/syv-ai/HyperQwen
    - https://x.com/deepseek_ai/status/2111375640717033777
    - https://x.com/joaosump/status/2112806691750207817
---

## What it does

A prefill chunk is the number of prompt tokens pushed through the model in one pass. Some costs are paid once
per chunk no matter how many tokens it holds: streaming every non-resident MoE expert from host RAM over PCIe,
dequantizing or expanding weights, per-chunk collectives and cache flushes, launch overhead. Making the chunk
bigger divides those costs over more tokens and gives every GEMM a larger M, which moves it from memory-bound
toward tensor-core-bound. The price is activation memory and, under concurrent load, longer stalls for
everyone decoding.

## How it works

The arithmetic for an offloaded MoE is simple. If a long prompt touches nearly every expert in every chunk,
each chunk must move all non-resident expert bytes across the link once:

```
per_chunk_floor = nonresident_expert_bytes / link_bandwidth
per_token_stream_cost = per_chunk_floor / chunk_tokens
```

For dsx on DeepSeek-V4.1-Flash the estimate was ~104 GB at ~25 GB/s, about 4.2 s per chunk, so doubling the
chunk halves the per-token streaming cost. dsx ran 4,096-token chunks by default at about 75% of PCIe speed, with GPU1 on a PCIe x4 link, and its
prefill sat at 300-470 tok/s when the analysis was made (2026-10-21).

What to change, by engine:

- dsx: `--chunk 8192` instead of the default 4096. The larger prefill buffers take VRAM that held resident
  experts on GPU0 (1,161 -> 829 experts); `DSX_PREFILL_REUSE_BUFFERS=1` aliases buffers to win most of it back
  (see [prefill-aliased-scratch-arena](<./prefill-aliased-scratch-arena.md>)).
- Nanbeige (a dsx fork for Nanbeige4.3-33B on an RTX 5090): `DSX_NB_BATCH` raised 128 -> 512 -> 1024 -> 2048 ->
  4096. Keys that leave the BF16 ring during a big chunk fall back to the canonical 3-bit KV, and the scratch
  partitions were resized to fit both the 9-row speculative verify at longest context and the prefill shape.
- SGLang (Muse serving): `--chunked-prefill-size 32768 --max-prefill-tokens 32768` with HiCache write_back.
- vLLM (HyperQwen): `--max-num-batched-tokens 4096 / 8192`.
- Strata picks the chunk itself (`--prefill auto`, 4,096-32,768 tokens) from free memory.

## Why it fits the hardware and the model

It pays when a per-chunk cost dominates: experts in host RAM behind a PCIe link (dsx, and the reason given for
@joaosump's numbers), weights that are dequantized per chunk, or GEMMs too small to fill tensor cores. It does
not pay when prefill is attention-bound at long context: Nanbeige's NVFP4 path moved only 413 -> 437 tok/s at
16K going from 128 to 512 tokens, because attention, not the projections, set the time.

## Results

| Project | Change | Before -> after | Conditions |
|---|---|---|---|
| dsx | chunk 4096 -> 8192 | 868.07 -> 981.32 tok/s warm | 8,000-token prompt, 2x RTX 3090 + i7-12700K, 256K ctx; GPU0 residents 1,161 -> 829 |
| dsx | + buffer reuse, warp Hadamard, fused gate/up | -> 1,007.84 tok/s | same; residents back to 1,048 |
| Nanbeige | batch 128 -> 512 (NVFP4) | 413 -> 437 tok/s | 16K prompt, RTX 5090 |
| Nanbeige | EXL3, larger batch | 16K prompt 16.26 -> 13.87 s (PPL 12.758 -> 12.809), later 12.77 s | RTX 5090 |
| Nanbeige | batch 4096 | 3,968 tokens in 1.8862 s (2,103.75 tok/s); 16K in 11.8008 s (1,388.38 tok/s) | RTX 5090, cold prefix |
| Strata (external) | `--prefill auto` gives 5,632-token chunk instead of 4,864 | 16K prompt 2,592 -> 3,438 tok/s | RTX 5080 16 GB, author's measurement |
| Muse serving | 32K chunk + 32K max-prefill | 1.013 / 0.970 relative at 16 / 32 users; later-turn TTFT p90 6.86 vs 3.26 s | 8x H200, Muse Spark 816B NVFP4 + DFlash2 |
| HyperQwen | 4096 / 8192 batched tokens | does not boot | RTX 3090, pinned KV_MEM |

@joaosump reported 37.5 tok/s decode and 2,200 tok/s prefill at 1M context on one RTX 3090 with Unsloth
UD-IQ1_M; dsx's analysis attributed the prefill to large chunks amortizing expert streaming, and guessed an
8-12 channel DDR5 host. That claim was never verified by us.

## Tradeoffs and pitfalls

- Activation VRAM grows linearly with the chunk and displaces resident experts, which slows decode unless the
  buffers are aliased.
- Engines that profile memory at startup can refuse to start: in HyperQwen (vLLM) 4096 and 8192 both pushed
  the profiled activation peak past the transient floor under the pinned `KV_MEM`, so 2048 stays.
- Under concurrent sessions a big chunk blocks every decoder for the whole chunk. Muse serving rejected 32K
  chunks for more than doubling later-turn TTFT p90 at 32 users; dsx-amd and Volta both moved to small chunks
  while others decode (see [prefill-cadence-vs-decode-latency](<./prefill-cadence-vs-decode-latency.md>)).
- When attention dominates (long context, small model), a bigger chunk barely helps.
- Changing the chunk can change numerics slightly (Nanbeige's 16K perplexity moved 12.758 -> 12.809), so
  re-run the quality check.
- The ultimate form of this idea is not a bigger chunk but a different loop order: run the whole prompt
  through one layer at a time ([layer-major-whole-prompt-moe-prefill](<./layer-major-whole-prompt-moe-prefill.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Post by @deepseek_ai](<https://x.com/deepseek_ai/status/2111375640717033777>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112806691750207817>)

## Related techniques

- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Single aliased scratch arena for prefill buffers](<./prefill-aliased-scratch-arena.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<./prefill-cpu-share-few-token-experts.md>)

<!-- END GENERATED REFERENCES -->
