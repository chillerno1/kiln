---
id: vision-tower-host-streaming
name: Vision tower weights in pinned host RAM, streamed to the GPU block by block
category: offload-memory
secondary_categories:
  - model-specific
  - serving-system
summary: Keep the ViT weights in host RAM and copy one or two transformer blocks at a time to the
  GPU while an image is encoded, with activations processed in row chunks, so image support needs a
  few hundred MiB of VRAM instead of a resident ~1 GB tower and the expert or KV cache keeps its
  memory.
hardware:
  - RTX 3090 (sm_86) x2
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4
  - RTX 3090 (sm_86) single card at 250 W
  - RTX 5090 (sm_120) for local tests
hardware_features:
  - pinned host memory
  - async H2D on a side stream with events
  - double-buffered device slots
  - cuBLAS BF16 and strided-batched GEMM
  - cuMemGetInfo
model_features:
  - vision tower used only on image requests
  - Qwen3-VL-style 27-block 1152-dim ViT with 2x2 merger
  - DeepSeek-V4.1 32-block 1024-dim ViT with 3x3 aligner
  - MoE expert cache competing for the same VRAM
models:
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-27B (HyperQwen, AWQ / W4A16 AutoRound)
bottleneck: VRAM capacity
related:
  - vision-tower-in-host-ram-or-cpu
  - text-only-checkpoint-drop-vision
  - vram-budget-planning-and-fit-checks
  - adaptive-gpu-expert-cache
  - stream-ordered-pool-for-transient-buffers
  - evict-model-file-page-cache-before-arena
  - unified-memory-oversubscription
  - token-embedding-in-host-ram-uva
  - phase-aliased-vram-lending
  - elastic-kv-shared-with-expert-cache
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: worst-case vision reserve 1,514 MiB + 256 MiB runtime -> 410 MiB + 128 MiB; GPU0 expert
      cache 14,273 -> 14,847 MiB (no shrink); 2x RTX 3090 on the test machine, 21-request live
      suite, 3/3 vision correct
  - project: qfnx
    status: superseded
    date: 2026-12-08
    result: needed a 1,514 MiB reserve that cut the GPU0 cache by 574 MiB; overall median decode 129.1
      -> 127.2 tok/s vs v2
  - project: dsx
    status: default
    date: 2026-10-19
    result: no expert VRAM given up; ~0.5-1 GB scratch only while encoding; ~1.7-2.2 s per image,
      1,005-token image prompt in 9.6 s; 2x RTX 3090
  - project: other:hyperqwen
    status: default
    date: 2026-08-25
    result: "isolated tower, RTX 3090 PCIe 4.0 x16, 8192-patch image: resident weights 891.3 -> 9.0 MiB,
      peak 1,160.5 -> 308.2 MiB, encode 296 -> 333 ms, bit-exact"
lineage:
  origin: "Two independent lines. dsx streamed its ViT per block from host memory on 2026-10-19 with
    no outside source cited (original to dsx). HyperQwen (syv-ai) had already shipped a per-module
    bulk-copy vision offload for vLLM in PR #36 by Daniel Donaldson on 2026-08-25. qfnx's two-slot
    pinned streaming came from Strata v0.2.29's release-note warning that a resident vision tower
    evicted hot experts (70 -> 23 tok/s on a 7900 XT), read in qfnx's neo-engines research pass,
    plus the qfnx coordinator's own design after the vision reserve cost 574 MiB of experts."
  credit:
    - Niko1221 / @coldniko (Strata)
    - "syv-ai HyperQwen and Daniel Donaldson (PR #36)"
    - project contributors (dsx)
    - the project team qfnx agent swarm (coordinator + engine agent)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/syv-ai/HyperQwen
    - https://x.com/TeksEdge/status/2130344304640176637
---

## What it does

Multimodal checkpoints ship a vision encoder of roughly 0.85-1 GB in BF16 (Qwen3-VL-style towers: 0.858 GiB; the
DeepSeek-V4.1 tower: about 0.97 GB). On a 24 GB card that already holds a quantized MoE trunk, a GPU expert cache
and a KV cache, a resident tower is a real cost for something most requests never use. On qfnx it would displace
about 350 hot experts from GPU0. On HyperQwen's single-3090 DFlash2 profile, it is the difference between booting
and an out-of-memory crash in graph capture.

Host streaming keeps the tower's weights in host RAM and copies them to the GPU only while an image is being
encoded, one transformer block (or a pair of blocks) at a time, into a small reusable device buffer. Because the
activations of a large image can also reach hundreds of MiB, the row-wise stages (QKV, projections, MLP, merger) and
the attention scores are processed in chunks too. The VRAM an image needs falls from "whole tower plus full
activations" to "two block buffers plus chunked activations", and text-only traffic pays nothing.

## How it works

The common structure, which every implementation below shares:

1. **Load.** Read the vision tensors (a sidecar file such as `vision.safetensors` or `qfn-vision.qfnx`) into host
   memory once. qfnx copies them into one pinned (`cuMemHostAlloc`) buffer with a name -> (offset, length) index
   and then drops the file's page cache so the weights do not sit in RAM twice (the same trick as dsx 31351a8).
2. **Allocate small device buffers.** Allocate either one buffer sized to the largest block matrix (dsx) or two
   slots each holding one whole block (qfnx, ~30 MB each for a 1152-dim 27-block ViT). Small non-block tensors
   (patch embedding, position embedding, merger) can stay resident; on qfnx they are about 75 MB.
3. **Per block.** Copy the block's weights into a slot, then run its kernels from the slot pointers. The kernels and
   the bytes are the same as for a resident tower, so the output is bit-identical (qfnx asserts this in its vision
   test; HyperQwen measured it).
4. **Chunk activations.** Process the row-wise stages in fixed patch chunks and the attention in query-row chunks
   sized to a fixed score scratch, so peak activation memory stops growing with the square of the patch count.
5. **Free.** Free the slots and scratch after the image (dsx), or keep the encoder staged until an idle timeout
   (qfnx `vision_idle_secs`, default 300 s; a text prompt longer than one chunk also frees an idle staged tower when
   VRAM is short of a full prefill group, `engine/prefill.rs:52`).

**qfnx: double-buffered pinned streaming.** `BlockStream` (`crates/qfnx-cuda/src/ops/vision.rs:805`) holds the
pinned host address and length of each of the 12 tensors of each block, two device slots, and two pairs of CUDA
events (`copied[2]`, `freed[2]`). Before the block loop the main stream records both `freed` events and the side
stream copies blocks 0 and 1. For block `i` the main stream waits on `copied[i % 2]` and runs the block from slot
`i % 2`. After that slot's last kernel it records `freed[i % 2]`, and the side stream, after waiting on that event,
copies block `i + 2` into the same slot. The copy of the next block overlaps the compute of the current one:

```text
side stream:  copy b0->s0, copy b1->s1 | wait freed[s0], copy b2->s0 | wait freed[s1], copy b3->s1 ...
main stream:  wait copied[s0], block 0 (s0), record freed[s0] | wait copied[s1], block 1 (s1), record freed[s1] ...
```

Activations go through `VIS_ROW_CHUNK = 1024` patch rows (a multiple of merge^2) for QKV + 2D RoPE, the output
projection, the MLP and the merger. Attention runs as head-batched cuBLAS strided GEMMs (S = scale K Q^T, softmax,
O = V P) over query chunks sized so the scores fit `vision_attn_scratch_mb` (64 MiB in the engine config; the ops
default is 192 MiB). These GEMMs replaced the scalar attention kernel inherited from q38x, and need a private cuBLAS
handle because the shared `Gpu` wrapper has no strided-batched or BF16-output GEMM. The residual stays FP32 and the projections are BF16 cuBLAS GEMMs. `vision_resident = true`
(`--vision-resident`) keeps the old behavior of uploading the whole tower.

The streaming sits inside qfnx's budget machinery (see [vram-budget-planning-and-fit-checks](<./vram-budget-planning-and-fit-checks.md>)). At load,
`LazyVision::measure_need` stages the tower, encodes a synthetic image of the largest size the preprocessor allows,
and reads the drop in `cuMemGetInfo` free memory, so kernels, cuBLAS workspaces and 2 MiB allocation rounding all
count. The expert-cache plan is then shrunk by whatever is missing. Before each image request, `vision_room`
(`engine/api.rs:273`) checks free VRAM against `need_bytes(n)` + 16 MiB for that image's patch count. If it falls
short, the check first trims the stream-ordered prefill pool, then drops the captured CUDA graphs (they are
recaptured on demand), and if there is still not enough room it fails with a clear error instead of an allocation
failure halfway through the tower.

**dsx: synchronous per-matrix streaming.** dsx's DeepSeek ViT (32 blocks, d = 1024, 16 heads, MLP 2816, 2D RoPE,
then a 3x3 aligner; `nvidia/src/gpumodel/vision.rs`) keeps the BF16 weights as ordinary host `Vec`s. It allocates
one device weight buffer sized to the largest block matrix (`max(2 * INTER * D, 3 * D * D)` BF16) plus one for the
MLP down projection. Inside each block it `htod_sync`s each matrix into that buffer just before its GEMM. Nothing
overlaps, and the host memory is pageable. Activations are FP32 with BF16 GEMM inputs, and attention runs in
`QC = 256` query rows (scores H x 256 x n FP32), the MLP in `MC = 2048` rows. Everything is freed after the image.
The simplicity was acceptable because the vision tower is a once-per-image cost (about 2 s) next to roughly
1,000 image tokens of prefill.

**HyperQwen (vLLM): per-module bulk copy.** The patch wraps the Qwen3-VL vision blocks and merger with vLLM's
`UVAOffloader`, driven by a tower-only budget `VLLM_VISION_CPU_OFFLOAD_GB`, and forces `uva_offloading = False` so
each module's weights are bulk-copied to the GPU for the duration of that module's forward. It is independent of
`--cpu-offload-gb`, which could not reach the tower anyway because vLLM installs that offloader only in
`make_layers()`.

## Why it fits the hardware and the model

The trade is a weight copy per image against permanent VRAM. Over PCIe 4.0 x16, 0.86 GB takes roughly 70 ms at
~12 GB/s (qfnx measured 12.4 GB/s pinned H2D on the test machine's GPU0 in a copy-only test). That is small next to the
tower's own compute on a large image (HyperQwen: 296 ms for 8,192 patches on a 3090) and next to the prefill of the
hundreds to thousands of image tokens that follow. With the copy of block `i + 1` overlapped with block `i`, the
added latency is close to zero whenever a block's compute takes longer than its copy, which holds for large images.
For tiny images it does not hold, and the copy is the latency.

The payoff depends on what the freed VRAM buys. On qfnx and dsx it holds hot MoE experts, and every expert evicted
to RAM or CPU slows every decoded token, including text-only ones. On HyperQwen it is the transient margin that CUDA
graph capture and the split-KV verify buffers need. On a card with plenty of headroom, or a server that only serves
images, a resident tower is simpler and saves the copy.

Pinned memory matters for the overlapped version: an async H2D from pageable memory is staged through a driver
bounce buffer and does not overlap reliably. Bulk copy matters more than pinning. HyperQwen measured vLLM's UVA
zero-copy mode, where GEMMs read weights straight from host memory over PCIe, at 3,327 ms per image against 333 ms
for bulk copies, because the GEMM re-reads operand tiles across the link inside its inner loop.

## Results

| Project | Hardware | Before | After | Notes |
|---|---|---|---|---|
| qfnx | 2x RTX 3090 (the test machine), Qwen3.8-Flash-Next | whole-tower lazy staging: 1,514 MiB vision reserve + 256 MiB runtime reserve, GPU0 cache 14,847 -> 14,273 MiB (-574 MiB) | 2-slot streaming + 1024-patch chunks: 410 MiB reserve + 128 MiB runtime, GPU0 cache keeps 14,847 MiB | worst-case image activations 564 -> 264 MiB; slots ~61 MB total |
| qfnx | same, 21-request live suite | Round 2 overall median decode 127.2 tok/s (v2 129.1) with the 574 MiB cache shrink | v3 final: 3/3 vision correct; vision-request median decode 109.0 (v2) -> 120.1 tok/s (v3) | the v3 gain also includes many unrelated prefill and decode changes |
| qfnx | RTX 5090, resident tower timing (first tower version, `bench_full_depth`) | | 27 blocks: 512x512 in 10.7 ms, 1024x1024 in 95.7 ms, 1440x1440 in 354 ms | encode cost the streamed copy has to hide |
| dsx | 2x RTX 3090, DeepSeek-V4.1-Flash-1017 2-bit | | 0 VRAM at rest, ~0.5-1 GB scratch while encoding; ~1.7-2.2 s per image; 1,005-token image prompt in 9.6 s | `docs/placement.md`: the tower costs no experts |
| HyperQwen | RTX 3090 at 250 W, PCIe 4.0 x16, one 8,192-patch image, median of 10 | resident: 891.3 MiB weights, 1,160.5 MiB peak, 296 ms | offload: 9.0 MiB weights, 308.2 MiB peak, 333 ms, bit-exact | UVA zero-copy instead: 3,327 ms |
| HyperQwen | RTX 3090, `SPEC=dflash2 VISION=1 CTX=fast` | `VISION_OFFLOAD=0`: OOM in graph capture (`Tried to allocate 960.00 MiB ... 787.50 MiB is free`) | `VISION_OFFLOAD=1`: boots at the full 69,758-token KV pool and reads images | default on |

The qfnx reserve figures come from the engine's own load log on the test machine. The 410 MiB is close to the coordinator's
estimate before the change (75 MB resident non-block weights + 61 MB slots + 264 MiB activations, about 420 MiB).

dsx's vision accuracy came mostly from the preprocessing (see pitfalls): with a bit-exact Pillow resize its tower
is within 2.5% of DeepSeek's FP32 reference (mean cosine 0.9995), closer than DeepSeek's own BF16 run (4.5% off).

## Tradeoffs and pitfalls

- **Host RAM.** The tower lives in RAM permanently (~1 GB), pinned in qfnx. That counts against the expert arena on
  a 128 GB box.
- **Per-image copy.** Every staged encode re-copies the tower. qfnx amortizes it by keeping the staged encoder until
  an idle timeout, but that holds the slots and scratch, so the load-time reserve must cover them.
- **Activation chunking changes bits.** qfnx's 1024-patch chunks are not bit-identical to unchunked execution,
  because cuBLAS picks different kernels by row count. They are within the test tolerance, but block streaming
  alone is bit-exact and chunking is not, so test them separately.
- **Reserve for the worst case, not the common case.** A large image's activations can exceed the weights. Measure
  by encoding the largest image the preprocessor can produce, using free-memory deltas rather than a formula, so
  module loads, cuBLAS handles and allocation rounding are included.
- **Other buffers steal the headroom.** qfnx prefill v3a made T16Prefill tables (~80 MB per GPU), QSA indexer
  scratch and dense prefill scratch permanent. GPU0 free after load fell from ~1.3 GiB (v2) to ~1.0 GiB (23,097 MiB
  used), and all 3 vision requests in the project's live 21-request bench failed with `cuMemAlloc_v2: out of memory` while
  text was fine. The fix was to make prefill scratch per-prefill from a stream-ordered pool and trim it before vision
  staging, plus the load-time reserve, the per-image check and a ballast test. Exercise the image path after a long
  prompt, under the real headroom.
- **Zero-copy is the wrong offload.** UVA/managed reads from inside GEMMs were 10x slower than bulk copies
  (HyperQwen). Copy whole modules.
- **Measure what the tower really costs.** HyperQwen's docs had carried a 2.7 GB figure for the tower that no one
  could reproduce; summing `model.visual.*` gives 0.858 GiB. On profiling-sized KV pools, the run-to-run swing of the
  profiled activation peak (about 0.87 GiB) hides the tower's cost, so compare at a fixed KV byte budget.
- **Boots is not the same as safe.** Without the offload, HyperQwen's DFlash2 profile did boot on a headless 3090,
  but with 440 MiB free, inside the zone where a concurrent burst had died at 396 MiB free. A desktop compositor and
  browser on the same card turn that into a hard boot failure.
- **Preprocessing must match the reference exactly** (dsx). An approximate bicubic resize differed by 0.26% in
  pixels, but the tower amplified that to 28% output error on text-heavy images. dsx ported Pillow's BICUBIC bit for
  bit (753dd9e) and added a `DSX_VIT_LAYERS=k` bisect switch plus `vision_ref.py --fp32 / --layers` to localize
  divergence block by block.
- **Image token spelling** (dsx). The DeepSeek-V4.1-Flash-1017 tokenizer spells the image token `<｜deepseek_image｜>`
  while the template library wrote `<｜image｜>`. Only the end-to-end test caught it.
- **Model integration details** (dsx). Image embeddings replace token embeddings in prefill, image positions are
  kept out of Engram, the router uses the checkpoint's vision bias (`exp_probs_b_vl`), and the prefix-cache key
  hashes image content so cached images are not re-encoded.
- **Tensor names.** qfnx's spec named vision tensors `V.blocks.{i}.` while `extract_vision_qfn.py` wrote HF names
  (`model.visual.*`); the loader accepts both.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130344304640176637>)

## Related techniques

- [Vision tower kept in host RAM, loaded lazily or run on CPU](<./vision-tower-in-host-ram-or-cpu.md>)
- [Text-only checkpoint without vision tower weights](<../serving-system/text-only-checkpoint-drop-vision.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Stream-ordered memory pool for per-prefill buffers](<./stream-ordered-pool-for-transient-buffers.md>)
- [Evict model-file page cache before allocating the pinned arena](<./evict-model-file-page-cache-before-arena.md>)
- [CUDA unified/managed memory to oversubscribe VRAM](<./unified-memory-oversubscription.md>)
- [Token embedding table in pinned host RAM read via UVA / zero-copy](<./token-embedding-in-host-ram-uva.md>)
- [Lend decode-only weights' VRAM to prefill buffers](<./phase-aliased-vram-lending.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)

<!-- END GENERATED REFERENCES -->
