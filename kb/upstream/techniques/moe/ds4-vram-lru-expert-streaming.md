---
id: ds4-vram-lru-expert-streaming
name: "ds4 design: GPU-only experts streamed from SSD into a VRAM LRU cache, next-layer read-ahead,
  network tensor parallel"
category: moe
secondary_categories:
  - offload-memory
  - multi-gpu
  - quant-calibration
  - serving-system
summary: "antirez's ds4 (DwarfStar) engine never runs experts on the CPU: experts are resident in
  GPU or unified memory or copied from SSD into a VRAM cache (LRU with hits protected on CUDA,
  decayed routing-hotness on Metal), a background thread reads the next layer's experts during long
  prefills, and two machines split the routed experts 50/50 over RDMA."
hardware:
  - Apple M3 Ultra / M5 Max (Metal, unified memory)
  - NVIDIA DGX Spark
  - AMD Strix Halo (ROCm)
  - L40S (multi-GPU CUDA)
hardware_features:
  - unified memory
  - O_DIRECT SSD reads into pinned buffers
  - RDMA send/recv and mailbox ring
  - cudaMemcpyPeerAsync
  - CUDA graphs
model_features:
  - MoE 384 routed experts top-6 (V4.1)
  - Engram n-gram tables (189 GiB on disk)
  - DSpark draft heads
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4-Flash
bottleneck: VRAM capacity
related:
  - tiered-expert-placement-vram-ram-nvme
  - nvme-expert-tier-batched-reads-prefetch
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - predictive-expert-prefetch
  - cpu-gpu-split-of-ram-resident-experts
  - expert-tensor-parallelism
  - ngram-table-paged-from-ssd
  - moe-expert-split-across-gpus
projects:
  - project: other:ds4
    status: default
    date: 2026-10-20
    result: V4.1 one Spark Q2 SSD ~100 t/s prefill (3.2K) / 9.3 t/s decode; 64 GiB cache 85 -> 384 t/s
      prefill (2K -> 32K); two Sparks network TP 209 / 411 t/s prefill, 21.8 t/s decode; M3 Ultra Q4
      resident 18.7 t/s decode (ds4's own QA numbers)
lineage:
  origin: Salvatore Sanfilippo (@antirez), ds4 / DwarfStar engine. Studied, not adopted wholesale, by
    the project's dsx project.
  credit:
    - antirez (Salvatore Sanfilippo)
  confidence: high
  source_urls:
    - https://github.com/antirez/ds4
    - https://huggingface.co/antirez/deepseek-v4.1-flash-gguf
---

## What it does

ds4 is antirez's DeepSeek V4 engine, with Metal as the primary target, the DGX Spark as the main CUDA target and Strix
Halo on ROCm. Its design choice that matters for this library is that it refuses CPU experts entirely: a layout that
would spill experts to the CPU aborts (`ds4.c:71101-71110`). Every routed expert is either resident in GPU (or unified)
memory or copied from the SSD into a GPU-side cache when it is needed. To make that workable on 128 GB machines it
combines a VRAM expert cache, read-ahead of the next layer's experts during long prefills, and tensor parallelism
across two machines that each own half the experts.

dsx (the project's 2x RTX 3090 + 128 GB DDR4 engine) studied it as a contrast to its own CPU+GPU expert split. The dsx
sub-agent's conclusion was that ds4 has nothing to teach about CPU expert kernels, but its half-expert ownership and
its layer-by-layer prefill with lowest-priority read-ahead map onto dsx's problems.

## How it works

**CUDA expert cache** (`ds4_cuda.cu:29100-29170`). VRAM slots hold experts and are evicted least-recently-used. On each
layer, all hits are protected before any miss is allowed to evict, so a miss can never push out an expert that the
same layer is about to use. Misses are copied straight to the device. CUDA SSD streaming requires a single GPU
(`ds4_cuda.cu:29012-29015`).

**Prefill read-ahead** (`ds4_cuda.cu:29324-29420`, reader at `29240-29266`). For prefills above 2K tokens only
(`ds4.c:42625-42640`), a background thread reads every expert of the next layer, on the assumption that a long prompt
touches nearly all of them. It reads in file order and merges adjacent ranges, uses O_DIRECT with two 8 MiB pinned
buffers (falling back to buffered reads plus `fadvise(DONTNEED)`), and publishes read-ahead experts with the lowest
cache priority so they cannot displace experts that decode keeps hot (`29280-29290`). There is no routing prediction
for decode.

**Metal cache** (`ds4_metal.m:15309-15336`, decay at `948`). Eviction is by a routing-hotness score that is halved
every 16 tokens. Misses also increment the score, which avoids the weakness of counting only hits (an expert that keeps
missing would otherwise never earn a slot). Cached experts are computed while misses load, and a static (layer,
expert) hotlist sorted by hits preloads the cache.

**Engram prefetch.** Reads of layer 14's Engram table are issued while earlier layers run (`ds4.c:42600-42604`).

**Tensor parallelism.** In-process CUDA TP (`--cuda-tensor-parallel`) pairs GPUs; each pair owns a range of layers and
each GPU stores half the routed experts, with attention, routers and shared experts replicated and the output head
split by vocabulary. There is no NCCL: partials move by `cudaMemcpyPeerAsync` or a pinned-host bounce, two exchanges per
layer per token, and peer access is enabled only after a multi-size round-trip test because P2P silently corrupted data
on RTX 6000 Ada with recent drivers (`ds4_cuda.cu:2802-2900`). Network TP (`ds4_tp.h`, `ds4_tp.c`) splits experts
50/50 between two machines: the leader mirrors each sync/eval call to the worker, partials go through a registered slab
by RDMA send/recv or TCP with two gates per layer (attention and FFN), and latency-critical commands go into an RDMA
mailbox ring.

**Quantization.** IQ2_XXS for gate/up and Q2_K for down, Q8_0 for attention, shared experts and head. The imatrix is
collected by ds4 itself: squared FFN-norm inputs for gate/up and route-weighted SwiGLU outputs for down, over about 2.9M
tokens, with weight energy (sum of row squares) as fallback. No GPTQ. Upgrading only the last six expert layers to Q4
gave the best size/quality trade in its mixed files.

**Small-batch MoE kernels.** A fused IQ2 gate/up + SwiGLU kernel feeds a fused Q2_K down-and-sum-of-6 kernel, with
activations pre-quantized to Q8_1 (`ds4_cuda.cu:26540-26575`). Each decode layer has 2-3 captured CUDA graph regions:
the first sighting runs eagerly, the second captures, later ones replay.

## Why it fits the hardware and the model

On a Mac or Spark the GPU and CPU share one memory pool, so "CPU experts" would read the same DRAM at similar
bandwidth with worse compute; keeping all compute on the GPU and treating the SSD as the overflow tier is the natural
design. A 128 GB machine cannot hold V4.1 even at Q2 (152 GiB of main weights), so one box needs SSD streaming and two
boxes hold it resident (about 81 GiB per rank). At batch 1 an expert-parallel exchange is a few tens of KB per layer,
so splitting experts across machines is cheap even over a network.

It does not fit a discrete-GPU box with much more host RAM than VRAM (dsx's 2x 3090 + 128 GB), where the host RAM tier
and CPU compute beat SSD-to-VRAM copies. For decode, without routing prediction, every miss is a synchronous SSD read.

## Results

All numbers are ds4's own QA records as read by the dsx sub-agent; dsx did not rerun them.

| Setup | Prefill | Decode | ds4 source |
|---|---|---|---|
| V4.1, one Spark, Q2 SSD, auto cache | ~100 t/s (3.2K prompt) | 9.3 t/s | QA_BEFORE_RELEASES.md:1898-1900 |
| V4.1, one Spark, 64 GiB cache budget | 85 -> 384 t/s (2K -> 32K fresh) | n/a | QA:1879-1894 |
| V4.1, two Sparks, network TP | 209 t/s (1K), 411 t/s (32K) | 21.8 t/s, ~18 at 32K | QA:2125-2143 |
| V4.1, M3 Ultra, Q4 resident | 342-716 t/s | 18.7 t/s | QA:1782-1790 |
| V4 Flash Q2, M5 Max | 790 t/s | 39 t/s | docs/PERFORMANCE.md:132-141 |
| V4 Flash Q2, one Spark | 826 t/s | 19 t/s | docs/PERFORMANCE.md:132-141 |
| Flash 0731 Q2, two Sparks vs one | n/a | 26.0 vs 19.25 t/s | DGX_SPARK.md:81-84 |

Quality: on its general-100 set, Q2 scores NLL 0.365 with 2697/2994 top-token matches and Q4 scores 0.247 with
2896/2994 (QA:1753-1762), a large gap.

## Tradeoffs and pitfalls

- No CPU experts means the GPU or unified memory plus SSD must cover the model; on discrete GPUs with large host RAM
  this leaves bandwidth on the table.
- No routing prediction for decode: cache misses are paid synchronously. Read-ahead exists only for prefills above 2K
  tokens.
- Read-ahead experts must enter the cache at the lowest priority, or a long prefill flushes decode's hot set.
- Protect all of a layer's hits before evicting for its misses.
- Count misses in the hotness score, or never-cached experts can never get in (the Metal design's point).
- Peer-to-peer copies corrupted data silently on RTX 6000 Ada with recent drivers; ds4 round-trip-tests P2P at several
  sizes before enabling it.
- ds4's V4.1 is 384 experts top-6 with 189 GiB of Engram tables on disk; check that a checkpoint matches before reusing
  its numbers (the dsx sub-agent's caveat).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [antirez/ds4](<https://github.com/antirez/ds4>)
- [antirez/deepseek-v4.1-flash-gguf](<https://huggingface.co/antirez/deepseek-v4.1-flash-gguf>)

## Related techniques

- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<../offload-memory/nvme-expert-tier-batched-reads-prefetch.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Expert tensor parallelism instead of expert parallelism](<../multi-gpu/expert-tensor-parallelism.md>)
- [N-gram / Engram table left on SSD and read row by row](<../offload-memory/ngram-table-paged-from-ssd.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<./moe-expert-split-across-gpus.md>)

<!-- END GENERATED REFERENCES -->
