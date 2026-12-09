---
id: vision-tower-in-host-ram-or-cpu
name: Vision tower kept in host RAM, loaded lazily or run on CPU
category: offload-memory
secondary_categories:
  - model-specific
  - cpu-kernels
  - serving-system
summary: Treat the vision encoder as optional VRAM. Drop it for text-only serving, keep it in host
  RAM and stage it to the GPU only when a request carries images, or run it entirely on the CPU, so
  text traffic never gives up KV or expert-cache memory for it.
hardware:
  - RTX 3090 (sm_86)
  - RTX 3090 (sm_86) x2 with PCIe 4.0 x16 + PCIe 3.0 x4
  - i7-12700K (AVX2 / AVX-VNNI)
  - 7900 XT (Strata report)
hardware_features:
  - pinned host memory
  - bulk H2D copies
  - CPU vision inference via llama.cpp mtmd mmproj
model_features:
  - vision tower used only on image inputs
  - 27-layer 1152-dim ViT (~0.85-0.89 GB BF16)
  - MoE expert cache or KV pool competing for VRAM
models:
  - Qwen3.8-27B (W4A16 AutoRound, Twin Turbo AWQ)
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - vision-tower-host-streaming
  - text-only-checkpoint-drop-vision
  - vram-budget-planning-and-fit-checks
  - fixed-kv-byte-budget-skip-profiling
  - token-embedding-in-host-ram-uva
  - adaptive-gpu-expert-cache
  - elastic-kv-shared-with-expert-cache
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-08-25
    result: "text-only: tower not loaded (model load 15.13 -> 14.26 GiB); with images, resident weights
      891.3 -> 9.0 MiB on an RTX 3090"
  - project: q4x
    status: superseded
    date: 2026-12-09
    result: 0 VRAM when --vision-tower is not passed; ~852 MiB on GPU1 when it is
  - project: q4x
    status: planned
    date: 2026-12-06
    result: Strata fork reports ~0.59 s per image on CPU with 0 MiB VRAM; not built in q4x
  - project: qfnx
    status: superseded
    date: 2026-12-08
    result: worked, but needed a 1,514 MiB load-time reserve that cut the GPU0 expert cache by 574 MiB
      on 2x RTX 3090
lineage:
  origin: "HyperQwen (syv-ai) for the vLLM side: --language-model-only plus a host-RAM vision offload
    (PR #36 by Daniel Donaldson, 2026-08-25). Strata (Niko1221 / @coldniko) for lazy RAM-staged
    vision and the warning about resident towers; the CPU strata-vision encoder (llama.cpp mtmd with
    an F16 mmproj) as packaged in @superalesha's alesha-pro/Strata fork."
  credit:
    - syv-ai HyperQwen (mhenrichsen and contributors) and Daniel Donaldson
    - Niko1221 / @coldniko (Strata)
    - "@superalesha (Alexey Fateev, alesha-pro/Strata)"
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
    - https://x.com/TeksEdge/status/2130344304640176637
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

The vision encoder of a multimodal checkpoint (about 0.85-0.89 GB in BF16 for the 27-layer ViTs of Qwen3.8,
Qwen4 and Qwen3.8-Flash-Next) is needed only when a request carries an image. Agent and coding traffic rarely does.
This family of techniques keeps that ~0.9 GB out of VRAM for text requests, so the KV pool or the MoE expert cache
gets it. There are four levels, from cheapest to most capable:

1. **Do not load it.** Serve the language model only. Images are refused.
2. **Keep it in host RAM and stage it whole on demand.** When an image arrives, upload the whole tower to the GPU,
   encode, and free it after an idle timeout. Text requests pay nothing, but the VRAM for the whole tower plus its
   activations must still be free when an image arrives.
3. **Keep it in host RAM and stream it.** Copy one module or block at a time during the encode. This is the
   refinement described in [vision-tower-host-streaming](<./vision-tower-host-streaming.md>), which cuts the image-time VRAM to a few hundred MiB.
4. **Run it on the CPU.** Encode the image on the host and send only the embeddings to the GPU trunk. VRAM cost is
   zero at all times, and the cost moves to CPU time per image.

## How it works

**Language-model-only (HyperQwen).** vLLM's `--language-model-only` skips the vision weights entirely. HyperQwen
makes it the default in all three of its launchers, and `VISION=1` keeps the tower for a client that sends images.

**Host-RAM weights with per-module copies (HyperQwen `VISION_OFFLOAD=1`).** With `VISION=1`, HyperQwen's
`vision-tower-cpu-offload.patch` wraps the Qwen3-VL vision blocks and merger in vLLM's `UVAOffloader` with a
tower-only budget (`VLLM_VISION_CPU_OFFLOAD_GB`). It forces the bulk-copy path (`uva_offloading = False`), so
each module's weights live in pinned host RAM and are copied to the GPU for the duration of that module's forward.
This is level 3 in vLLM form; details and numbers are on [vision-tower-host-streaming](<./vision-tower-host-streaming.md>).

**Lazy whole-tower staging (qfnx v1-v2, q4x plan).** qfnx's `LazyVision` (`crates/qfnx-cuda/src/engine/vision.rs`)
reads the BF16 `qfn-vision.qfnx` tensors into one pinned host buffer at load and drops the file's page cache. On
the first image request it uploads the encoder to GPU0 and keeps it there until `vision_idle_secs` (default 300 s)
pass without images, unless `vision_resident` is set. Because the whole tower plus worst-case activations must fit
on arrival, qfnx added a load-time reserve: it encodes the largest possible image once, measures the free-VRAM drop,
and shrinks the expert cache to leave that much free. q4x's blueprint planned the same placement for Qwen4-35B-A3B
(vision tower 0.893 GB BF16 in host RAM, "lazy GPU load", counted in a 42.9 GB host-RAM budget beside the PLE table
and embeddings).

**CPU encoder (Strata's strata-vision).** The Strata tree has a CPU vision tool, `strata-vision`
(`terminal/tools/vision`, built on llama.cpp's mtmd), which runs the `mmproj-F16.gguf` ViT-plus-projector on the host and passes the image embeddings to the GPU engine.
@superalesha's Strata fork for Qwen4-35B-A3B on one RTX 3090 uses it to keep 0 MiB of VRAM for vision while all
10,240 experts, a 256K int8 KV cache and a DFlash2 drafter fill the 24 GB card. The fork reports 0.59 s per image.

## Why it fits the hardware and the model

The tower is small next to the trunk but large next to the margins that matter on 24 GB consumer cards. On
HyperQwen's single 3090, the 0.858 GiB tower is 0.85 GiB of a ~1.1 GiB transient margin when the KV pool is pinned
by bytes. On qfnx's GPU0 it is about 350 hot experts. On Strata's 7900 XT a resident tower dropped decode from 70 to
23 tok/s because of the experts it displaced. Because the tower runs once per image and is followed by hundreds to
thousands of image tokens of prefill, moving it off the GPU or staging it costs little end-to-end latency.

The levels trade VRAM at image time against latency per image:

- Whole-tower lazy staging still needs the full tower plus activations free whenever an image arrives. That memory
  must be reserved up front, or the request can OOM, so it saves VRAM only if you accept the risk or reserve the
  space and gain nothing in the worst case. qfnx hit exactly this (see Results).
- CPU encoding has no VRAM spike at all, but it costs hundreds of ms per image and competes with CPU expert threads
  for cores and DRAM bandwidth on a hybrid MoE engine. On qfnx's the test machine box, CPU expert work already shares about
  42 GB/s of DDR4.
- Streaming (level 3) is the middle ground: small VRAM reserve, GPU speed.

## Results

| Project | Configuration | Measured |
|---|---|---|
| HyperQwen | Qwen3.8-27B W4A16 AutoRound, RTX 3090, `--language-model-only` vs not | model loading reads 14.26 GiB vs 15.13 GiB; the tower is 0.858 GiB BF16 (`model.visual.*`), not the 2.7 GB the docs had claimed |
| HyperQwen | RTX 3090 at 250 W, `SPEC=dflash2 VISION=1 CTX=fast` | `VISION_OFFLOAD=0` died in graph capture (`Tried to allocate 960.00 MiB ... 787.50 MiB is free`); `VISION_OFFLOAD=1` boots at the full 69,758-token pool |
| HyperQwen | `SPEC=mtp`, profiling-sized pool | tower's cost hidden in the ±0.87 GiB profiling swing (79,271 vs 80,055 tokens, 1%) |
| qfnx | Qwen3.8-Flash-Next, 2x RTX 3090 (the test machine), whole-tower lazy staging + reserve | 1,514 MiB reserve + 256 MiB runtime reserve; GPU0 expert cache 14,847 -> 14,273 MiB; overall median decode 127.2 tok/s vs 129.1 for v2 in the 21-request live suite |
| qfnx | prefill v3a without the reserve | all 3 vision requests failed with `cuMemAlloc_v2: out of memory` (GPU0 free after load ~1.0 GiB, down from ~1.3 GiB) |
| q4x | Qwen4-35B-A3B | shipped 2026-12-09 as a resident tower loaded only with `--vision-tower`, on GPU1 when two GPUs exist; lazy staging and CPU vision not built |
| Strata fork (external) | Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 1x RTX 3090 | CPU strata-vision 0.59 s per image, 0 MiB VRAM |

## Tradeoffs and pitfalls

- **Lazy staging without a reserve is an OOM waiting to happen.** Any change that raises steady-state VRAM (qfnx
  v3a's permanent prefill scratch) removes the headroom silently, and only image requests fail. Either reserve the
  worst case at load (measured, not estimated) or stream the tower.
- **The reserve can cost more than the tower saves.** Whole-tower staging needs weights plus worst-case activations
  (qfnx: 1,514 MiB, more than the 857 MB of weights), so a reserved lazy tower can take more expert cache than a
  resident one would. Shrink activations by chunking and weights by streaming before reserving.
- **Free an idle staged tower when text needs room.** qfnx frees a staged, non-resident tower when a long text
  prompt needs a full prefill group and VRAM is short (`engine/prefill.rs:52`); the next image re-stages it.
- **Language-model-only is a server-wide choice.** A client that later sends an image gets an error, so HyperQwen
  keeps `VISION=1` as an explicit launcher switch.
- **Profiling-sized KV pools hide the cost.** On vLLM's profiled pool the tower's 0.86 GiB disappears in run-to-run
  noise, while on a byte-pinned pool (`KV_MEM`) it comes straight out of the transient margin. Measure under the
  configuration you ship.
- **Headroom depends on what else is on the card.** HyperQwen's no-offload DFlash2 config booted on a headless 3090
  with 440 MiB free, inside the zone where a burst had died at 396 MiB free, and failed outright with a desktop
  compositor and browser also on the card.
- **CPU vision competes with CPU experts.** On hybrid engines where the CPU computes cold experts, a CPU encode
  steals cores and DRAM bandwidth during the image request's prefill. q4x did not measure this, because it did not
  build CPU vision.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](<https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130344304640176637>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<./vision-tower-host-streaming.md>)
- [Text-only checkpoint without vision tower weights](<../serving-system/text-only-checkpoint-drop-vision.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Token embedding table in pinned host RAM read via UVA / zero-copy](<./token-embedding-in-host-ram-uva.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)

<!-- END GENERATED REFERENCES -->
