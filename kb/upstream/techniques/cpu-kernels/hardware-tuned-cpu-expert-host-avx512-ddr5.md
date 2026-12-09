---
id: hardware-tuned-cpu-expert-host-avx512-ddr5
name: "Hardware-tuned CPU-expert host: AVX-512 kernels, overclocked DDR5, O_DIRECT hugepage arena"
category: cpu-kernels
secondary_categories:
  - offload-memory
  - hardware-os
  - methodology
summary: "An outside fork of dsx by @joaosump reached 37.5 tok/s decode on one RTX 3090 (dsx: 31.5
  on 2x 3090) at the same KL 0.27 by tuning the CPU-expert side for its host: a Ryzen 9 9950X with
  full AVX-512 CPU expert kernels, two 64 GB DDR5 DIMMs overclocked to 6200-6600 MT/s, and a pinned
  hugepage RAM arena filled with O_DIRECT reads."
hardware:
  - AMD Ryzen 9 9950X (Zen 5, AVX-512)
  - 2x64 GB DDR5 overclocked to 6200-6600 MT/s
  - RTX 3090 (sm_86)
  - RTX 5090 + RTX 3090 at PCIe x8/x8 (his usual setup)
  - compared against i7-12700K + 4x32 GB DDR4-3200 + 2x RTX 3090 (the test machine)
hardware_features:
  - AVX-512 (VNNI)
  - dual-channel DDR5 bandwidth
  - transparent/explicit hugepages
  - O_DIRECT reads bypassing the page cache
  - pinned host memory
model_features:
  - MoE routed experts computed on the CPU from RAM
  - Engram n-gram table streamed from SSD
  - dense half + attention + shared expert on the fastest GPU
models:
  - DeepSeek-V4.1-Flash-1017 (Unsloth UD-IQ1_M experts, Q6/Q8 dense, Engram from the original
    checkpoint)
bottleneck: host RAM
related:
  - dram-refresh-frequency-tuning-cpu-experts
  - hugepage-pinned-host-arena
  - dram-contention-ceiling-host-expert-streaming
  - ggml-kquant-iquant-cpu-expert-kernels
  - vnni-int8-dot-runtime-isa-dispatch
  - multi-gpu-tiered-expert-placement
  - cpu-gpu-split-of-ram-resident-experts
  - interleaved-paired-ab-order-swap
  - bitwise-exact-switch-sets
projects:
  - project: other:joaosump-engine
    status: experimental
    date: 2026-10-21
    result: "Reported: 37.5 tok/s decode on one RTX 3090 + 9950X + OC DDR5 vs dsx 31.5 tok/s on the test
      machine; 2,200 tok/s prefill at 70K-237K token depth (dsx: 283 tok/s at 3K, 470 at 8K); KL
      0.27, same as dsx-ud"
lineage:
  origin: "@joaosump (Vieirowski) on X, building on the project's dsx. dsx itself contributed the
    engine design; the AVX-512 kernels, memory overclock and O_DIRECT hugepage arena are his
    tuning."
  credit:
    - "@joaosump (Vieirowski)"
    - the project team (dsx, the base engine)
    - Unsloth (UD-IQ1_M experts)
  confidence: high
  source_urls:
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://x.com/joaosump/status/2112174352191869067
    - https://x.com/joaosump/status/2112469699867120002
    - https://x.com/joaosump/status/2112502842124542173
    - https://x.com/joaosump/status/2112517666216853893
    - https://x.com/joaosump/status/2112598405532864887
    - https://x.com/joaosump/status/2112806691750207817
    - https://x.com/joaosump/status/2112845645157462135
    - https://x.com/joaosump/status/2112921269632905700
---

## What it does

This page records an outside result rather than a single kernel: what one person gained by tuning the CPU-expert
host of a dsx-derived engine for his own machine. It matters because it shows how much of a hybrid MoE engine's
decode speed is set by host RAM bandwidth and CPU ISA, not by GPU code.

In October 2026 @joaosump posted DeepSeek-V4.1-Flash-1017 numbers from a private engine he described as "mostly
based on the project's one tuned for my hardware". With Unsloth's UD-IQ1_M experts, dense weights at Q6/Q8 and the Engram
table from the original checkpoint, he reported 37.5 tok/s decode on a single RTX 3090 and 2,200 tok/s prefill, at
KL 0.27, the same quality dsx measured for those experts. dsx on the test machine box (2x RTX 3090, i7-12700K, DDR4) was at
31.5 tok/s decode.

## How it works

The pieces he named, in his own words where quoted:

- **Faster RAM.** 128 GB as two 64 GB DDR5 DIMMs, overclocked to 6200-6600 MT/s ("2x64, 4 dimms are too hard on
  the cpu memory controller"). CPU experts are read from RAM every token, so their speed tracks RAM bandwidth: "for
  big moe models where there is significant cpu offload and experts are computed by the cpu what matters is ram
  bandwidth". The dsx agent estimated roughly twice the test machine's measured ~42.6 GB/s of DDR4-3200 on four DIMMs at 2N.
- **AVX-512 CPU expert kernels.** A Ryzen 9 9950X (Zen 5) with full AVX-512; "most of the numbers you see are
  assuming AVX-512 custom kernels". The 12700K cannot run AVX-512, so dsx's kernels top out at AVX-VNNI.
- **Pinned hugepage arena loaded with O_DIRECT.** Experts that do not fit in VRAM live in a pinned RAM arena "loaded
  with O_DIRECT onto huge pages, so no ssd streaming this time (with exception ofc of the ngram)". The Engram n-gram
  table (about 200 GB) stays on the SSD and streams.
- **Placement by measured usage and asymmetric GPU roles.** On his usual RTX 5090 + 3090 build, "the 5090 does all
  the dense work (attention, router, shared expert) and holds the most-used experts"; the 3090 holds only experts,
  and the CPU takes the rest. The single-3090 result runs everything GPU-side on the 3090.
- **Method.** From his method post: point agents at bottlenecks with nsight and per-stage timers, compare measured
  CPU memory bandwidth with what the RAM can deliver, require bit-identical outputs ("Different hash = rejected
  change"), A/B from a cold start in ABBA order, and keep a log of failed attempts.

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash on a 24 GB GPU leaves most routed experts in host RAM, and at batch 1 the CPU computes them in
place. Decode then has a floor of (CPU expert bytes per token) / (RAM bandwidth). Doubling usable RAM bandwidth with
an aggressive DDR5 overclock and keeping kernels at RAM speed with AVX-512 attacks that floor directly. Two DIMMs
instead of four is part of the trick: one DIMM per channel is what lets the memory controller hold such speeds.

The prefill gap is a different effect. His 2,200 tok/s figures come from prompts 70K-237K tokens deep, where each
prefill chunk amortizes streaming experts over PCIe across many tokens. dsx's 283 tok/s was measured on a 3K prompt
(470 tok/s at 8K, with 4K chunks), so the two prefill numbers are not comparable.

## Results

| | @joaosump's engine (reported) | dsx on the test machine (measured) |
|---|---|---|
| CPU | Ryzen 9 9950X, AVX-512 | i7-12700K, AVX2 + AVX-VNNI |
| RAM | 2x64 GB DDR5 at 6200-6600 MT/s | 4x32 GB DDR4-3200, ~42.6 GB/s |
| GPUs | one RTX 3090 for this result | 2x RTX 3090 (one on PCIe 3.0 x4) |
| Experts | Unsloth UD-IQ1_M | Unsloth UD-IQ1_M (dsx-ud) |
| Decode | 37.5 tok/s | 31.5 tok/s |
| Prefill | 2,200 tok/s at 70K-237K depth | 283 tok/s at 3K, 470 at 8K |
| KL vs FP8 teacher | 0.27 | 0.270 |

He summarized the gap himself as "mostly optimised kernels + a heavy dram oc". None of these numbers were
reproduced by the project's projects; they are his reports.

## Tradeoffs and pitfalls

- Prefill numbers at long depth are not comparable with short-prompt numbers. Always state prompt length and chunk
  size next to a prefill rate.
- The engine is tuned to one machine and unreleased; he said dsx is the better fit for multi-3090 rigs.
- Memory overclocks this aggressive are a stability risk; four DIMMs would not hold the speed.
- He filed dsx issue #4 (memory corruption in the prefill indexer on long prompts) while working on it; dsx fixed
  it. Long-prompt testing found a bug dsx's 3K-8K benchmarks had missed.
- What dsx took from it: the main lesson recorded was larger prefill chunks on long prompts. dsx later added O_DIRECT
  reads for its own expert arena (2026-10-22 on the test machine, and the tested revision on a rental box: startup 147 -> 82 s for
  236 GB of experts), but that change was driven by its own measurement (mmap copies stalled to ~1 GB/s from
  page-cache reclaim inside a memory cgroup), not copied from this engine. See [hugepage-pinned-host-arena](<../offload-memory/hugepage-pinned-host-arena.md>) and
  [dram-refresh-frequency-tuning-cpu-experts](<../hardware-os/dram-refresh-frequency-tuning-cpu-experts.md>) for dsx's own host-side work.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112174352191869067>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112469699867120002>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112502842124542173>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112517666216853893>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112598405532864887>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112806691750207817>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112845645157462135>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112921269632905700>)

## Related techniques

- [DDR4 frequency and refresh (tRFC/tREFI) tuning for RAM-bound CPU experts](<../hardware-os/dram-refresh-frequency-tuning-cpu-experts.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<./ggml-kquant-iquant-cpu-expert-kernels.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<./vnni-int8-dot-runtime-isa-dispatch.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)

<!-- END GENERATED REFERENCES -->
