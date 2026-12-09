---
id: layer-major-whole-prompt-moe-prefill
name: Layer-major whole-prompt MoE prefill
category: prefill-batching
secondary_categories:
  - moe
  - offload-memory
summary: Run a large token group (up to the whole prompt) through layer L before layer L+1, so each
  host-RAM expert crosses PCIe (or is read by the CPU) once per layer per group instead of once per
  chunk; in qfnx this took 2x RTX 3090 prefill from 336-521 to 1,014-2,223 tok/s, at the cost of
  holding the group's hidden state.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no P2P"
  - i7-12700K + 128 GB DDR4-3200
  - RTX 5090 (sm_120)
hardware_features:
  - PCIe 4.0 x16 H2D streaming
  - stream-ordered memory pool (cuMemAllocAsync)
  - INT8 tensor cores (mma.sync s8)
model_features:
  - MoE 512 experts top-10 mostly in host RAM
  - long prompts touch almost every expert per layer
  - hyper-connection residual streams
models:
  - Qwen3.8-Flash-Next (177B)
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - large-prefill-chunk-size
  - prefill-cpu-share-few-token-experts
  - prefill-aliased-scratch-arena
  - stream-ordered-pool-for-transient-buffers
  - compressed-activation-exchange-over-pcie
  - dram-contention-ceiling-host-expert-streaming
  - pcie-streaming-of-missed-experts-to-gpu
  - prefill-expert-streaming-staging-buffers
  - vision-tower-host-streaming
  - prefill-dependency-cone-late-layers
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "256 / 512 / 2048 / 8192 tokens: v2 ~336-521 -> 1,014-1,059 / 1,467 / 2,125 / 2,161-2,223
      tok/s on the test machine (with T16Prefill and other prefill changes); KL 0.0078258 unchanged"
  - project: dsx
    status: planned
    date: 2026-10-20
    result: estimated 8K +15-20% (~550 tok/s), 16K ~470 -> 800+, 32K ~1.5x; unmeasured
lineage:
  origin: KTransformers' layer-wise GPU prefill (Chen et al., SOSP '25; kvcache-ai) and Xolotl's
    VRAM-sized prompt batches (Indras-Mirror); in qfnx, the project team proposed reading each
    expert once per layer in his prefill mission message, and the same idea appears in Strata and
    Basalt streamed prefill.
  credit:
    - KTransformers (kvcache-ai, Tsinghua MADSys; Chen et al.)
    - Indras-Mirror (Xolotl)
    - the project team
    - qfnx Claude engine agent ('qfn-claude')
    - jesdga95 (Basalt)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/jesdga95/basalt
    - https://github.com/kvcache-ai/ktransformers
    - https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
---

## What it does

Ordinary chunked prefill is chunk-major: chunk 1 goes through all layers, then chunk 2 goes through all layers,
and so on. With most experts in host RAM, a long prompt's chunk touches nearly every expert in every layer, so
every chunk re-streams the whole expert arena over PCIe. Layer-major prefill swaps the loop order: a big group
of tokens (up to the whole prompt) finishes layer L before any of it starts layer L+1. Each arena expert is
then copied or read once per layer per group. The cost is holding the whole group's hidden state between
layers.

In qfnx before the change, `prefill_chunk = 256` made each chunk touch about 195 of 204 arena experts per
layer and re-stream about 17.6 GiB, a ~730 ms PCIe floor per chunk, which capped prefill at 350-520 tok/s. An
11K prompt re-streamed the arena 44 times.

## How it works

qfnx v3's version (`engine/prefill.rs`, `moe_host.rs`):

1. **Size the group at each prefill from free VRAM.** `alloc_group` reads `cuMemGetInfo` on both GPUs, keeps a
   384 MB reserve, and divides by per-token cost: about 72 KB per token on GPU0 (four hyper-connection streams
   40 KB plus x, shared-expert output and MoE partial at 10 KB each) and about 20 KB per token on GPU1. The cap
   is 8192 tokens (`QFNX_PREFILL_GROUP`). Buffers come from a stream-ordered pool, are freed after the prefill,
   and are trimmed before vision staging.
2. **Dense part in sub-chunks.** Within a layer, attention / GDN / dense projections run over the group in
   sub-chunks of `prefill_dense_tokens` (default 2048, halved until it fits, `QFNX_PREFILL_DENSE`). QSA attention
   runs in causal pieces because its raw-key ring holds only cap+3 tokens; MTP ingest runs in pieces of its
   buffer capacity. The hyper-connection streams for the whole group stay on GPU0.
3. **MoE over the whole group.** While dense sub-chunks run, the MoE input is copied to the host on a side
   stream. Then one MoE pass covers the group: routing builds per-expert row lists, each arena expert is streamed
   (or computed on the CPU) once, expert work is issued in bounded row batches so runner scratch is fixed, and
   GPU1 and GPU0 expert windows are issued alternately so neither waits on host table uploads. Partials are
   merged per sub-chunk.
4. **Fallback.** If not even one dense sub-chunk fits, the old chunked path runs (`QFNX_PREFILL_LAYER_MAJOR=0`
   forces it).

The win needed companion changes, because once each expert sees thousands of rows the expert kernel matters:
an INT8 tensor-core `T16Prefill` kernel that takes any M (15-21x faster than the scalar FP32 `T16Runner` that
ran for >16 tokens), triple-buffered upload tables, pooled prefill VRAM (setup 76.2 -> 0.5 ms), host dispatch
805.7 -> 132.2 ms, GPU1 partials as f16 + row scale pipelined in 512/2048-token windows, and an adaptive CPU
share of the arena experts (see [prefill-cpu-share-few-token-experts](<./prefill-cpu-share-few-token-experts.md>)).

KTransformers' version starts layer-wise GPU prefill at 2048 tokens with 4096-token chunks and overlaps the host
write of expert e+1 with the H2D copy of expert e (`fp8_layerwise_transport.cpp`). Xolotl sizes prompt batches
from free VRAM.

## Why it fits the hardware and the model

The bound is bytes over the link: an expert arena of tens of GB behind a 12-25 GB/s PCIe link. With 512 experts
top-10, a long prompt activates almost all of them per layer, so per-chunk streaming is the same cost whether
the chunk has 256 or 8192 tokens. Layer-major order divides it by the group size and also gives each expert GEMM
far more rows, which is what makes an INT8 tensor-core expert kernel worth writing. It helps little when experts
are VRAM-resident (no link cost to amortize) or prompts are short (one chunk already).

## Results

qfnx on the test machine (2x RTX 3090 + i7-12700K, 128 GB DDR4), engine smoke test, no prefix cache:

| Prompt tokens | v2 chunked | v3a (layer-major) | Round 2 | Round 3 (final) |
|---:|---:|---:|---:|---:|
| 256 | 352 | 834 | 834 | 1,014-1,059 |
| 512 | 336 | 1,137 | 1,192 | 1,467 |
| 2,048 | 420-452 | 1,407 | 1,956-2,020 | 2,125 |
| 8,192 | 501-521 | 1,520 | 2,082-2,112 (group 4096) | 2,161-2,223 (one group) |

Live HTTP server with `cached=0`: ~1,910 tokens 420.2 -> 1,181.1 tok/s; ~14,900 tokens 521.1 -> 1,605.5 tok/s
(14,900 tokens in 9.28 s). Median TTFT on the 21-request suite 0.456 -> 0.351 s (Strata baseline 1.216 s). Eval
KL against the BF16 teacher stayed 0.0078258, bit-identical between rounds. On the local RTX 5090 box a
synthetic 8K prefill went 2,418 -> 7,482 -> 11,815 tok/s.

These numbers include the T16Prefill kernel and the other prefill changes listed above; layer-major order was
not isolated.

The Round 3 profile on the test machine (`[local path]`, profiled runs) shows where the time went at each size. At
short prompts the expert stream still dominates: at 256 tokens "streamed wait" was 111.6 of 228.3 ms of the GPU0
span (48.9%), and at 512 tokens 131.8 of 333.8 ms (39.5%), with the side stream copying 0.86-1.03 GB at only
6.8-7.1 GB/s because the CPU expert threads were reading the same DRAM. At 2,048 tokens the stream fell to 12.1% and
GPU0's cached experts became the largest MoE item (199.4 ms, 21.6%); at 8,192 tokens (two groups, 4,608 + 3,584)
the stream was 3.8% (1.60 GB at 10.6 GB/s), GPU0 cached experts 851.9 ms (23.2%), waiting for GPU1 partials
431.2 ms (11.8%) and host dispatch 132.2 ms (3.6%), while the CPU tier was busy 806.7 ms. Layer-major order
amortizes the stream as designed, and the next costs are expert compute and the GPU1 link.

At 8,192 tokens after v3a, the 5.26 s GPU0 span broke down as: waiting for GPU1 partials 1.90 s (GPU1 experts
1.61 s plus f32 partials over PCIe 3.0 x4 1.22 s), GPU0 cached experts 0.82 s, merge 0.36 s, dense ~1.8 s. GPU0
sat idle 1,902 ms (36.2%) in "wait partials" before the GPU1 transport fixes; f16 pipelined transport cut the
2048-token wait 469 -> 27 ms.

dsx only estimated it. Its 4,096-token chunks each re-streamed ~100 GB of experts (~4 s at 24.7 GB/s). A 3K-prompt v4b profile had the GPU0 expert loop at 7.18 s (58% of the PCIe floor),
attention + indexer 1.23 s, router/shared/ship-to-GPU1 0.84 s, Engram gather 0.56 s, wait for GPU1 0.14 s. Expected gain: 8K +15-20%
(~550 tok/s), 32K ~1.5x; the survey estimated 16K ~470 -> 800+ tok/s, citing Xolotl's claimed 288 tok/s at 16K
on a 4090 at ~10 GB/s. dsx took the bigger-chunk route instead ([large-prefill-chunk-size](<./large-prefill-chunk-size.md>)).

## Tradeoffs and pitfalls

- Activation memory for the group: ~80 KB per token for dsx (650 MB at 8K, 2.6 GB at 32K), ~72 KB + 20 KB for
  qfnx. That competes with resident experts, KV and the vision tower.
- qfnx v3a kept prefill scratch permanent and left too little VRAM for the lazily loaded ViT: all three vision
  requests failed with `cuMemAlloc_v2: out of memory`. The fix was per-prefill allocation plus a vision reserve
  and per-block vision streaming. Keeping dense sub-chunk scratch permanent would cost another 1-2 GB.
- A single 7,168-token group produced 83,240 tasks and overflowed the CPU pool's 16-bit task count (assert
  `n < 0xFFFF` in qfnx-cpu `pool.rs`); fixed with 20-bit fields and batched claims. Large groups break limits
  sized for chunk-sized work.
- Attention layers with a bounded key ring (QSA) cannot take a whole group in one call; split them causally.
- **Issue order across devices matters once each expert call blocks the host.** In Round 2 the host issued GPU1's
  first two expert windows before GPU0's first. Each `T16Prefill` call then waited on the host for its single table
  staging buffer, which sat behind GPU1's input copy over the PCIe 3.0 x4 link, and a blocking wait for the MoE input
  copy also came before any GPU0 work, so GPU0 idled: host dispatch at 8K went from 130.8 ms (v3a) to 805.7 ms, and
  "gpu0 cached" experts ran about 2.1x slower per row in 4,096-token groups than in 2,048-token groups (one window,
  never waited). Round 3 issues GPU0's first cached window right after the dispatch is built, only then waits for the
  input copy, submits the CPU jobs and issues GPU1, and afterwards hands each next window to whichever GPU is ready
  (an expert-kernel call blocks until that GPU's call before last has finished, so a fixed order would hold GPU0 to
  slow GPU1's pace). Triple-buffered table staging in `T16Prefill` (a call waits only when the GPU is two calls
  behind; about 13.8 MB more pinned host memory at 4,096 tokens, no extra VRAM) removed the remaining waits. Host
  dispatch fell to 132.2 ms. GPU1 windows were also reshaped to 512 tokens first, then up to 2,048, then 512, so GPU1
  starts early and the tail GPU0 waits on stays short.
- `QFNX_T16_PREFILL=0` crashed with "rows per expert must be 1..=16" at the time: the old expert path could not
  take the row counts layer-major produces.
- Once streaming is amortized, the CPU's arena readers and the copy engine compete for DRAM (GPU0 H2D 12.4 GB/s
  alone, 4-7 GB/s with arena-reading CPU threads), so the CPU/stream split must be tuned by measured finish
  times.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [kvcache-ai/ktransformers](<https://github.com/kvcache-ai/ktransformers>)
- [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](<https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<./prefill-cpu-share-few-token-experts.md>)
- [Single aliased scratch arena for prefill buffers](<./prefill-aliased-scratch-arena.md>)
- [Stream-ordered memory pool for per-prefill buffers](<../offload-memory/stream-ordered-pool-for-transient-buffers.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<../multi-gpu/compressed-activation-exchange-over-pcie.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Prefill dependency cone: run late layers only on positions still attended to](<./prefill-dependency-cone-late-layers.md>)

<!-- END GENERATED REFERENCES -->
