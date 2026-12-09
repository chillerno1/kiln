---
id: prefill-cpu-share-few-token-experts
name: "Prefill CPU share: CPU computes few-token experts while PCIe streams the rest"
category: prefill-batching
secondary_categories:
  - cpu-kernels
  - moe
  - offload-memory
summary: In a prefill chunk, give the CPU the host-resident experts that only a few tokens route to
  (fewest first) until its estimated or measured finish time matches the PCIe stream's, so CPU
  compute and expert streaming run in parallel; in dsx this cut 60-token server turns from 1137 to
  738 ms.
hardware:
  - 2x RTX 3090 (GPU0 x16 ~24.6 GB/s, GPU1 x4 3.3 GB/s)
  - i7-12700K + 128 GB DDR4-3200 (~42.4 GB/s measured)
  - consumer NVIDIA sm_60-sm_121 and AMD HIP gfx11/gfx12 (Strata)
hardware_features:
  - AVX-VNNI / AVX-512 VNNI multi-token expert kernels
  - DMA copy engine
  - DRAM bandwidth
model_features:
  - MoE with most experts in host RAM
  - Zipf-like routing within a chunk (many experts get 1-8 tokens)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - cpu-gpu-split-of-ram-resident-experts
  - multi-token-cpu-gemv-weight-decode-reuse
  - dram-contention-ceiling-host-expert-streaming
  - prefill-expert-streaming-staging-buffers
  - pcie-streaming-of-missed-experts-to-gpu
  - layer-major-whole-prompt-moe-prefill
  - t16-trellis-avx-vnni-fused-decode-gemv
  - prefill-expert-streaming-across-multiple-host-links
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "server turns on a 2.4-3.4K cached conversation: ~60 new tokens 1137 -> 738 ms, ~300 new
      tokens 2227 -> 1698 ms (with merged CPU kernels, 9be924f); 2x RTX 3090 + i7-12700K"
  - project: qfnx
    status: default
    date: 2026-12-09
    result: "adaptive split unmeasured in isolation; compact CPU partials and dense dispatch tables:
      merge 68 -> 38 ms, host dispatch 81 -> 34 ms (8K, local)"
  - project: other:strata
    status: default
    date: 2026-10-07
    result: "author: 512 tokens -28 to -34% and 1,000 tokens -20 to -26% prompt time (RTX 3060 / P100 /
      RTX 5070), mean KL 0.004; 2K-16K unchanged"
lineage:
  origin: Strata (Niko1221) shipped STRATA_PREFILL_CPU_SHARE on 2026-10-07; Basalt (jesdga95) has
    --prefill-cpu-share. dsx's version (2026-10-22) cites no source and may be independent, though
    the project team ran Strata on the same the test machine box from 2026-10-03. qfnx's adaptive
    split cites Basalt.
  credit:
    - Niko1221 / @coldniko (Strata)
    - jesdga95 (Basalt)
    - DSX Dev 1 (dsx Claude session)
    - qfnx engine agent
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/jesdga95/basalt
---

## What it does

When most MoE experts live in host RAM, a prefill chunk normally streams every expert no GPU holds over PCIe,
while the CPU sits idle. Within a chunk, routing is skewed: some experts get hundreds of tokens, many get one to
eight. For an expert with few tokens, copying ~7.4 MB of weights to the GPU (at ~24.6 GB/s on dsx's GPU0 link) costs more than computing those few rows
on the CPU straight from RAM. The CPU share assigns those low-token experts to the CPU, fewest tokens first, until
the CPU's time matches the link's, and both sides run at once.

## How it works

**dsx (cost model, [revision omitted] and later).** For each layer of a chunk of at most `DSX_PREFILL_CPU_MAX_N` rows (default
512):

1. Take the experts no GPU holds and sort them by token count, ascending.
2. Estimate the link time of streaming an expert as `bytes / link`, with the link speed rounded in 4 GB/s steps
   (later quarters of the main GPU's speed) so measurement noise cannot change the split or the output.
3. Estimate CPU time for an expert with `nt` tokens as `pre_cpu_cost(nt) * DSX_PRE_CPU_US`, where
   `DSX_PRE_CPU_US = 200` µs per expert-token (1.2 ms per 6-expert token at 14 threads on the test machine) and
   `pre_cpu_cost` is a piecewise-linear multiplier measured with `cpubench t16`: x1.0 at 1 token, x1.18 at 2,
   x1.67 at 4, x2.66 at 8, x5.29 at 16, linear beyond. The multi-token kernel (`t16k::gemv_multi`) decodes each
   weight tile once per up to 8 tokens, which is why cost grows sublinearly.
4. Move experts from the stream to the CPU, smallest first, while the CPU's total estimate stays below the
   link's.
5. The CPU worker runs them as a prefill job between decode handoffs, in 16-row windows, using the decode path's
   int8 activations.

`DSX_PREFILL_CPU=0` disables it. Above the cap every non-resident expert streams.

**qfnx (measured finish times, per layer).** The CPU tier takes the arena experts with the fewest rows. After each
layer the host records when the CPU tier finished and when GPU0's expert work (cached + streamed) finished, and
updates the CPU fraction:

```
f = clamp(f * clamp(sqrt(t_gpu0 / t_cpu), 0.8, 1.25), 0.02, 0.95)
```

The square root and the 0.8-1.25 clamp damp the controller. Batch-invariant mode keeps a fixed split for
reproducibility. The CPU writes only rows for touched tokens into a compact partial that a `eng_scatter_add_rows`
kernel adds into GPU0's partial, and `LayerDispatch` uses dense per-expert tables instead of BTreeMaps.

**Strata (auto, per layer).** `STRATA_PREFILL_CPU_SHARE=auto` times both sides per layer and checks sharing pays.
By default the CPU takes experts of at most 8 tokens, in chunks under 3,072 tokens; `_NT=N` (9-256) lets it take
experts up to N tokens, run as jobs of 8 tokens that share weights. On sm_120 the auto rule ties the chunk limit to
the PCIe probe: a chunk streams every missing expert in a time F that does not depend on chunk length, while the
share's cost grows with it, so sharing pays up to a length T* that grows with F. The limit is set to 3.4 x F tokens
(F in ms), between 3,072 and 20,480, scaled down for small pools.

## Why it fits the hardware and the model

Two facts make it work: the PCIe link (12-25 GB/s) is much slower than host DRAM (~40 GB/s on the test machine), and a
multi-token CPU kernel computes an expert's first few tokens for little more than the cost of one. It pays most on
short chunks (agent turns of 60-300 new tokens), where many experts have one or two tokens. On long chunks few
experts are small, and the CPU's DRAM reads slow the copy engine, which reads the same DRAM.

## Results

| Project | Measurement | Conditions |
|---|---|---|
| dsx ([revision omitted]) | 60 tokens 1.36 -> 1.05 s, 300 tokens 2.65 -> 2.05 s; Lucebox KL 0.1960 -> 0.1965 | the test machine, cap 1024 at the time |
| dsx (9be924f, with merged CPU kernels) | ~60 new tokens 1137 -> 738 ms, ~300 new tokens 2227 -> 1698 ms | server turns on a 2.4-3.4K cached conversation, 2x RTX 3090 + i7-12700K; DSX Dev 1 reported ~23% faster generation on that conversation |
| dsx | 2% slower at 1024 rows, 5-20% slower at 2048-3000 | why the cap became 512 |
| qfnx | merge 68 -> 38 ms, host dispatch 81 -> 34 ms | compact partials + dense tables, 8K prompt, local box |
| Strata 0.1.41 (author) | RTX 5070 Q2_0: 1,376 -> 1,019 ms at 512 tokens, 1,788 -> 1,392 at 1,000; RTX 3060 IQ3_XXS 1,620 -> 1,159 and 2,196 -> 1,770; P100 4,805 -> 3,126 and 6,821 -> 5,085 | `--expert-cache 1500`, 10 pairs; 2K/4K/16K unchanged; mean KL 0.004 (max 0.025) |
| Strata (author) | one 1,024-token prompt 1,958 -> 986 ms | 2x RTX 5090 layer split, PCIe 4.0 x2 + x8 board, UD-Q4_K_XL |

## Tradeoffs and pitfalls

- The CPU and the copy engine share DRAM. On the 5090 box copies ran 46 GB/s alone and 35 / 28 / 20 / 13 GB/s with
  2 / 4 / 8 / 16 CPU reader threads; on the test machine raw pinned H2D fell from 12.4 GB/s to 4.1-7.3 GB/s. A split that
  ignores this over-assigns the CPU.
- qfnx's first signal (CPU marked done when the host call returned) broke under host stalls and pushed the CPU share
  to ~87%. Use real finish times of both sides.
- At larger chunks the CPU share loses: few experts have few tokens, the activation download stalls the stream,
  and DRAM contention grows. dsx caps at 512 rows; Strata at 3,072 by default.
- Output changes in the last bits because CPU experts use int8 activations (dsx: ~1% CPU vs GPU difference per
  layer, KL 0.1960 -> 0.1965); Strata documents it can "change an answer slightly". Turn it off for A/B runs.
- Rounding link speeds into coarse steps (dsx) keeps the split, and therefore outputs, stable across runs.
- qfnx's CPU tier was on the critical path at 8K (1.55 s) until a many-row AVX-VNNI kernel landed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)

## Related techniques

- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<../cpu-kernels/multi-token-cpu-gemv-weight-decode-reuse.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)

<!-- END GENERATED REFERENCES -->
