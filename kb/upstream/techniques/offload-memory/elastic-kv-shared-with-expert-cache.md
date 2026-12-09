---
id: elastic-kv-shared-with-expert-cache
name: Elastic KV that grows into VRAM on demand while the expert cache returns slots
category: offload-memory
secondary_categories:
  - kv-cache
  - serving-system
summary: Instead of reserving VRAM for the full context's KV up front, map KV memory only for the
  cells requests actually reach (CUDA/HIP virtual memory management) and let the GPU expert cache
  use the rest, handing slots back as the context grows; a sibling mechanism segments the expert
  cache so VRAM can be lent to other programs at runtime.
hardware:
  - GPUs with ~24 GB or less
  - RTX 5070 / RTX A6000 / Radeon AI PRO R9700 (Strata measurements)
  - RTX 3090 (sm_86) (qfnx plan)
  - Blackwell sm_120 and DGX Spark sm_121 (Basalt)
hardware_features:
  - CUDA virtual memory management (cuMemCreate / cuMemMap / cuMemUnmap)
  - HIP VMM
  - cudaMemGetInfo
model_features:
  - MoE with a VRAM expert cache over a RAM copy of all experts
  - hybrid model with few full-attention KV layers (12 of 48 in Qwen3.8-Flash-Next)
models:
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - adaptive-gpu-expert-cache
  - kv-streaming-resident-window
  - vram-budget-planning-and-fit-checks
  - phase-aliased-vram-lending
  - slots-vs-context-capacity-trade
  - vision-tower-in-host-ram-or-cpu
  - fixed-kv-byte-budget-skip-profiling
projects:
  - project: other:strata
    status: opt-in
    date: unknown
    result: "--kv-grow on Radeon AI PRO R9700, Q2_0, --max-context 196608: expert slots 6,213 -> 7,968,
      decode 96.3 -> 98.5 tok/s (5/5 pairs); at 262144 the default engine did not start, --kv-grow
      started with 7,877 slots at 94.4 tok/s"
  - project: other:basalt
    status: default
    date: unknown
    result: no measurement in our sources
  - project: qfnx
    status: planned
    date: 2026-12-08
    result: "not built; supporting data point: alesha-pro measured +3-5% decode from 128K instead of
      262K context (VRAM to experts)"
lineage:
  origin: Two outside engines. Strata (Niko1221 / @coldniko, MIT) ships --kv-grow and the segmented
    --vram-elastic expert cache. Basalt (jesdga95) describes an elastic KV that borrows expert-cache
    VRAM per active slot and pages idle slots' KV to RAM. qfnx's plan names Basalt as its source.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
    - jesdga95 (Basalt)
    - alesha-pro (@superalesha)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/jesdga95/basalt/releases
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
    - https://x.com/cobrax91310/status/2128819242002706695
    - https://x.com/k375u/status/2123778158914949446
---

## What it does

An engine that serves a large MoE from a small GPU splits VRAM between the KV cache and a cache of the most-used
experts. The usual approach reserves KV for the maximum context (128K-262K tokens) at start. Most conversations are
much shorter, so that VRAM sits empty while experts that could have been cached are fetched from RAM or computed on
the CPU. Elastic KV reserves address space for the whole KV but backs it with physical VRAM only as far as requests
reach. The expert cache uses the unbacked remainder and gives slots back when the context grows into it.

The same mechanism, run the other way, lets an outside program borrow VRAM: Strata's `--vram-elastic` allocates the
expert cache in segments that can be unmapped on request.

## How it works

**Virtual memory management.** CUDA's VMM API (and HIP's equivalent) separates address reservation from physical
backing: `cuMemAddressReserve` reserves a contiguous virtual range, `cuMemCreate` allocates physical chunks,
`cuMemMap` / `cuMemSetAccess` bind them into the range, and `cuMemUnmap` / `cuMemRelease` give them back. A KV buffer
reserved for the full context keeps one contiguous pointer for the attention kernels while only its first N cells have
memory behind them. The mechanism below is what Strata's docs describe; the engine source was not read for this page.

**Strata `--kv-grow`** (or `STRATA_KV_GROW=1`). The KV takes VRAM only for the cells requests reach; the expert cache
holds the rest and returns slots as the context grows. It needs one GPU, an expert profile (so the engine knows which
experts to drop first), the whole KV in VRAM (not the KV-streaming mode) and every expert in RAM (so any dropped
expert is still computable on the CPU). Otherwise the engine says so and stays off. On HIP it uses VMM
(`STRATA_HIP_VMM=0` turns that off). Strata says it pays on cards of about 24 GB or less with contexts of 128K and
more. Strata itself targets consumer NVIDIA (sm_60 to sm_121) and AMD HIP (gfx11/gfx12).

**Strata `--vram-elastic`.** The expert cache, normally one `cudaMalloc`, is allocated in segments of
`vram_segment_mib` (default 512, minimum 64). `POST /v1/vram {"reserve_mib": N}` unmaps the last segments until N MiB
of VRAM is free on the card (counting every program's use), or maps them back when more is free;
`{"reserve_mib": null}` returns to the start reserve and `0` takes everything back. Only the expert cache moves: dense
weights, KV, the MTP head, the CUDA context and prompt buffers stay. Experts in returned segments are computed on
the CPU, so answers keep coming, slower. Shrinking stops at a floor of 128 slots plus the smallest prompt-path loan
(a 256-token chunk). Growing back puts the same experts in the same slots, so outputs match those before the shrink.
The command is refused while batch slots are decoding or a prompt's loan is out. It is NVIDIA only, one GPU or a
per-card layer split, and not with `--peer-device` or the resident low-RAM mode. `--vram-elastic` turns `--kv-grow`
off.

**Basalt elastic KV.** From Basalt's README as read in the research pass: KV borrows VRAM from the expert cache per
active slot and swaps idle slots' KV to RAM, so several conversations can share the card.

The same Basalt record in the research pass lists two more Basalt ideas that live on other pages: a CPU share of
streamed prefill experts computed in parallel (`--prefill-cpu-share 0.6`; qfnx exposed an experimental
`--prefill-cpu-share` flag on 2026-12-08, with no measurement in the transcript) and a short-read path that routes
prompts of 64 tokens or fewer through decode windows (`--short-read`). Basalt targets Blackwell sm_120 and DGX Spark
with NVFP4 weights.

**qfnx plan.** Reserve a base KV window and let unused KV VRAM expand GPU0's adaptive expert cache. qfnx today
allocates the 128K q8 KV statically.

## Why it fits the hardware and the model

The win scales with how much VRAM a full-context KV reservation takes relative to the expert cache, and with how
much each extra cached expert saves. On a 24 GB card serving Qwen3.8-Flash-Next, every GiB moved from idle KV to
experts raises the hit rate and cuts CPU or PCIe work per token. Hybrid models with few full-attention layers
(12 of 48 in Qwen3.8-Flash-Next) have small KV per token, so the gain shows only at very long maximum contexts. On
cards that hold every expert, or with KV that is mostly full, there is nothing to lend.

## Results

| Engine | Hardware, model, conditions | Result |
|---|---|---|
| Strata `--kv-grow` (0.1.40) | Radeon AI PRO R9700, `--vram-reserve-mib 17084`, Q2_0, `--max-context 196608`, 5 interleaved pairs | expert slots 6,213 -> 7,968; decode 96.3 -> 98.5 tok/s (5/5) |
| Strata `--kv-grow` (0.1.40) | same card, `--max-context 262144` | default engine did not start; `--kv-grow` started with 7,877 slots, 94.4 tok/s |
| Strata `--vram-elastic` | RTX 5070, Q2_0, 4.3 GiB given back | decode 44 -> 33 tok/s while lent; the call took 78 ms |
| Strata, image encoder on demand with the shrinking cache | RTX A6000 as a 24 GB card, IQ3_S, 8K context, 5 pairs | 8,766 slots vs 8,079 with the encoder resident, but 96.8-99.8 vs 99.7-102.9 tok/s (slower in 4 of 5 pairs), so not default |
| alesha-pro (Strata fork, 4x RTX 3090) | 128K vs 262K max context | +3-5% decode, VRAM moved to experts |
| qfnx | | planned, not built |

## Tradeoffs and pitfalls

- Strata's `--kv-grow` requires every expert in RAM and an expert profile; without them a dropped expert has nowhere to
  run.
- With `--vram-elastic`, a partial shrink still answers HTTP 200. Compare `vram_free_mib` with `reserve_mib` and
  `expert_cache_mib` with `expert_cache_full_mib` yourself.
- Segments are released whole, so free VRAM can land up to one segment (512 MiB) short of the reserve.
- Two failure paths can leave the cache table inconsistent: the driver refusing to release a segment (slot count
  already updated, residency table not repaired), and a refill that fails on regrow. Strata's advice is unload and
  reload; neither path has a fault-injection test.
- A server restart forgets the last reserve; the engine starts with its full cache.
- More expert slots did not mean more speed: the A6000 on-demand encoder case with the shrinking cache had more slots
  but lower tok/s in 4 of 5 pairs (median ratio 0.978). Strata's doc does not say why; it kept the shrinking cache
  off by default.
- The two features conflict in Strata (`--vram-elastic` disables `--kv-grow`); a design that wants both needs one
  allocator that owns KV and expert segments together.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>) — [Citation 1](<https://github.com/jesdga95/basalt/releases>), [Citation 2](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)
- [Post by @cobrax91310](<https://x.com/cobrax91310/status/2128819242002706695>)
- [Post by @k375u](<https://x.com/k375u/status/2123778158914949446>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [KV streaming: full KV in host RAM with only the attended window resident in VRAM](<./kv-streaming-resident-window.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Lend decode-only weights' VRAM to prefill buffers](<./phase-aliased-vram-lending.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<../kv-cache/slots-vs-context-capacity-trade.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<./vision-tower-in-host-ram-or-cpu.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)

<!-- END GENERATED REFERENCES -->
