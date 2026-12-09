---
id: hybrid-kv-group-sizing-vllm
name: Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket
category: kv-cache
secondary_categories:
  - serving-system
  - speculative
summary: vLLM sized a hybrid model's KV groups by the smallest bucket of same-type layers, so a
  DFlash2 drafter's 5 sliding-window layers forced the target's 16 attention and 48 GDN layers to be
  padded to 20 and 50; HyperQwen pads the drafter's window groups instead (~7 MB per request),
  promotes their block size when a per-token-head cache breaks the page-size ratio, and pins the KV
  pool by bytes because the V2 runner reported 0 CUDA-graph memory.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - CUDA graphs (V2 model runner)
model_features:
  - hybrid full attention + Gated DeltaNet (16 attention, 48 GDN layers)
  - DFlash2 drafter with 5 sliding-window layers
  - 4 KV heads x 256 (target) vs 8 x 128 (drafter)
models:
  - Qwen3.8-27B W4A16 AutoRound
  - Qwen3.8-27B DFlash2 drafter
bottleneck: VRAM capacity
related:
  - swa-kv-pool-ratio-sizing
  - fixed-kv-byte-budget-skip-profiling
  - free-dead-weight-copies-to-grow-kv-pool
  - dflash-block-diffusion-drafter
  - int8-per-token-head-kv-cache
  - vram-budget-planning-and-fit-checks
  - kvarn-variance-normalized-kv
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-08-19
    result: Pool 105 -> 78 KB per token (MTP 75); 45,383 tokens at a 40K cap -> 69,758 at 64K, start-up
      deterministic; int8 CTX=long drafter context 69,758 -> 138,696 tokens at DFLASH_TOKENS=7
lineage:
  origin: HyperQwen by syv-ai (Mads Henrichsen and contributors), a vLLM patch series for Qwen3.8-27B
    on one RTX 3090. The bug is in vLLM's hybrid KV cache manager grouping.
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM project (hybrid KV cache manager)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/
    - https://github.com/syv-ai/HyperQwen
---

## What it does

vLLM's hybrid KV cache manager puts layers into groups of the same attention type and gives every group the same
page size, so one block table can serve all of them. When HyperQwen added a DFlash2 drafter to Qwen3.8-27B, the
drafter brought 5 sliding-window layers. vLLM sized groups by the *smallest* bucket of same-type layers, which was
now the drafter's 5, so the target's 16 attention layers were padded up to 20 and its 48 GDN layers to 50: 25% more
pool per token of context, spent padding the layers that were not the problem. The first DFlash2 mode capped out at
40K context because of it.

HyperQwen's fix pads the drafter's sliding-window groups instead. Those groups only ever hold window-many blocks, so
padding them costs about 7 MB per request rather than 25% of every token.

## How it works

Three patches and one launcher rule:

1. **`hybrid-kv-groups-v2-cudagraph.patch`, grouping.** Group sizing no longer takes the minimum bucket across
   types; the sliding-window groups (bounded by window length) are the ones padded to match. Result: pool per
   token 105 -> 78 KB (MTP drafter: 75 KB).
2. **Same patch, graph memory.** vLLM's V2 model runner reported 0 bytes for CUDA-graph memory, so about 1.2 GiB of
   graphs landed on top of `--gpu-memory-utilization`: ask for 0.93, run at 0.98. The patch makes it explicit
   through `VLLM_V2_CUDAGRAPH_MEM_MIB`.
3. **Pin the pool by bytes.** The runner's profiled activation peak also swings about 1 GiB between starts, so this
   mode sets the KV pool size directly (`KV_MEM`, 5.2 GiB) instead of deriving it from utilization. Start-up is then
   deterministic: 69,758 tokens on two starts.
4. **`hybrid-sw-block-promote.patch`, page-size ratio.** vLLM equalizes page sizes by scaling a layer's block size by
   an integer ratio. At bf16 the ratio is an integer only by coincidence: the target's 4 KV heads x 256 and the
   drafter's 8 x 128 both come to 4,096 B per token per layer. A per-token-head quantized cache adds one fp32 scale
   per head and breaks it. The drafter's layers then kept a 16-token block while their page was padded to the full
   1.71 MiB primary page: 385 blocks at 1.88% utilization, a constant 5.2 GiB, so int8 KV used more memory than bf16
   (6.82 GiB to serve 32,768 tokens). The patch rounds those layers' block up (16 -> 864 tokens) so their page
   covers its maximum.

## Why it fits the hardware and the model

On a 24 GB RTX 3090 holding a 4-bit 27B model plus a drafter, the KV pool is a few GB and every per-token byte sets
the context limit. Hybrid GDN models make the grouping matter because they mix three layer types (attention, GDN
state, the drafter's sliding window) with very different per-token costs; a dense model with one attention type has
nothing to mis-pad.

## Results

| Change | Conditions | Result |
|---|---|---|
| KV-group fix + V2 graph accounting | RTX 3090, SPEC=dflash2, bf16 KV (`CTX=fast`) | pool 105 -> 78 KB/token (MTP 75); 45,383 tokens at a 40K cap -> 69,758 at 64K |
| `KV_MEM` byte pin | same | 69,758 tokens on two separate starts (deterministic) |
| sw-block-promote + int8 per-token-head KV (`CTX=long`) | same, `DFLASH_TOKENS=7` / 15 | context 69,758 -> 138,696 (136,429 with prefix caching) / 57,669 -> 114,224 |

These changes only fire on the DFlash2 path and are inert in batch mode.

## Tradeoffs and pitfalls

- Utilization-based KV sizing is unreliable when a runner misreports graph memory or the profiled peak moves by a
  GiB between starts. Pinning the pool by bytes trades automatic sizing for reproducibility.
- Integer page-size ratios between layer types can hold at bf16 and break the moment the cache format adds
  per-head scales. Re-check pool utilization per group whenever the KV dtype changes; a quantized cache that uses
  more memory than bf16 is the symptom.
- Padding the wrong group is silent: the server starts and works, with a smaller context than it should have.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hybrid KV Cache Manager - vLLM](<https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<./swa-kv-pool-ratio-sizing.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)

<!-- END GENERATED REFERENCES -->
