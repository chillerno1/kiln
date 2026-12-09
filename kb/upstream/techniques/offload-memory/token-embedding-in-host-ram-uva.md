---
id: token-embedding-in-host-ram-uva
name: Token embedding table in pinned host RAM read via UVA / zero-copy
category: offload-memory
secondary_categories:
  - serving-system
summary: Decode reads only a few embedding rows per step, so keep the token embedding table in
  pinned, device-mapped host memory that the GPU gathers from over PCIe (or gather the rows on the
  CPU into pinned staging), freeing 0.7-2.5 GB of VRAM for KV or experts at no measured speed cost;
  skip it for tied embeddings.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4)
  - 2x RTX 3060 (HyperQwen contributor)
hardware_features:
  - pinned device-mapped host memory (cuMemHostAlloc DEVICEMAP / CUDA UVA view)
  - PCIe 4.0 x16
  - pinned staging + async H2D
model_features:
  - large untied vocabulary (248, 320 tokens)
  - embedding only gathered by token id
  - MTP module with its own embedding
models:
  - Qwen3.8-27B (W4A16 AutoRound / AWQ, HyperQwen)
  - Qwen3.8-27B-Twin-Turbo-709
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - ngram-embedding-table-off-gpu-async-row-gather
  - pinned-staging-for-per-token-h2d-inputs
  - free-dead-weight-copies-to-grow-kv-pool
  - vision-tower-in-host-ram-or-cpu
  - vision-tower-host-streaming
  - vram-budget-planning-and-fit-checks
  - unified-memory-oversubscription
  - write-combined-host-store-coalescing
projects:
  - project: other:hyperqwen
    status: opt-in
    date: unknown
    result: "RTX 3090 PCIe 4.0 x16, SPEC=mtp CTX=long: KV pool 204,336 -> 236,479 tokens (+15.7%) by
      freeing ~1.25 GiB, decode and prefill unchanged, ~2.1 GiB host RAM and ~20 s more boot;
      contributor measured 155k -> 200k context on two RTX 3060s"
  - project: q4x
    status: default
    date: 2026-12-03
    result: ~1.02 GB of VRAM saved on GPU0; one 4 KB row per token, negligible latency
  - project: q38x
    status: default
    date: 2026-12-08
    result: saves 2.54 GB of VRAM per GPU under TP=2; part of the 15.9 / 14.6 GiB per-GPU footprint at
      262K context
  - project: qfnx
    status: default
    date: 2026-12-08
    result: ~0.68 GB of GPU0 VRAM freed for the expert cache (Q8_0 248,320 x 2560 table); speed effect
      unmeasured
lineage:
  origin: HyperQwen (syv-ai, maintainer Mads Henrichsen / mhenrichsen); the patch credits a script by
    @rodrigocsousa (syv-ai/HyperQwen#281), who measured it first on two RTX 3060s. The q38x session
    named the HyperQwen patch as its model in its design notes. q4x and qfnx reached the same
    placement independently or by analogy with their host-RAM PLE tables; no source is cited in
    those repos.
  credit:
    - "@rodrigocsousa (HyperQwen #281)"
    - syv-ai / mhenrichsen and HyperQwen contributors
    - the project's q4x, q38x and qfnx agent sessions
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

A modern Qwen tokenizer has 248,320 tokens, so the token embedding is a large table: 1.02 GB in BF16 at hidden size
2048, 2.54 GB at 5120, 0.68 GB in Q8_0 at 2560. Every step reads only the rows of the current tokens, a few KB per
token. Keeping the table in VRAM spends gigabytes on bytes that are almost never touched. These engines move it to host
RAM and fetch the needed rows over PCIe per step, and give the VRAM to the KV pool or the expert cache.

There are two ways to fetch the rows:

- **GPU zero-copy (UVA).** The table lives in pinned, device-mapped host memory; the embedding kernel indexes it
  through a device pointer and reads the rows across PCIe directly. HyperQwen and qfnx do this.
- **CPU gather plus upload.** The table stays in (mmapped or pinned) host memory; the host copies the needed rows into
  a pinned staging buffer and issues an async H2D copy. q4x and q38x do this, together with their PLE rows.

## How it works

**HyperQwen (`VLLM_EMBED_UVA=1`).** After weights load, the packed (quantized) embedding table of the main model and
of the MTP module is moved to the CPU, pinned, and replaced by a device view of the pinned tensor:

Move the weight tensor to CPU memory, pin its backing allocation, and replace the original weight data with a CUDA-accessible view of that pinned tensor. Release unused CUDA allocator cache before sizing the KV pool so the freed device memory is visible.


The existing embedding kernel runs unchanged on the view. It is applied only when the table is quantized
(`weight_packed` from HyperQwen's embed-quant patch; otherwise a warning leaves it in VRAM) and never for tied
embeddings. The knob is registered in `envs.py` so it is part of the `torch.compile` cache key.

**qfnx (`embed_in_host_ram`, default true).** `load_model` copies the Q8_0 `embed_tokens` bytes into a `HostBuf`
(`cuMemHostAlloc` with `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) and stores `EmbedTable::Host`; the
embedding kernel reads the current tokens' rows through the mapped device pointer.

**q4x and q38x.** The BF16 table stays on the host (q38x maps the file and returns `&[u16]` slices from
`embed_row_bf16(tok)`); the host copies each token's row into the pinned `embed_stage` buffer and enqueues
`htod_async` on the compute stream with the PLE rows (see [pinned-staging-for-per-token-h2d-inputs](<./pinned-staging-for-per-token-h2d-inputs.md>)). For q38x under
TP=2 this saves the table on both GPUs, 2.54 GB each.

## Why it fits the hardware and the model

The access pattern is a gather of one row per token: at decode, 4-10 KB per step; even a 2,048-token prefill chunk
needs only ~8 MB from a 2048-wide BF16 table. PCIe 4.0 x16 moves that in microseconds, so the latency hides behind
the rest of the step. It pays most when VRAM is the binding limit, as on one 24 GB card at long context (HyperQwen's
KV pool) or on a hybrid MoE GPU where every freed MB holds more cached experts (qfnx: "every MB of GPU0 VRAM is worth
more as expert cache").

It does not fit when the embedding is tied to the output head: the head is a GEMV over the whole table every step,
which would then read the full table across PCIe per token.

## Results

| Project | Setup | Result |
|---|---|---|
| HyperQwen | RTX 3090 (PCIe 4.0 x16, 250 W cap), Qwen3.8-27B W4A16, SPEC=mtp CTX=long | KV pool +32,143 tokens (204,336 -> 236,479, +15.7%); decode and prefill unchanged; ~2.1 GiB host RAM, ~20 s more boot |
| HyperQwen #281 (@rodrigocsousa) | 2x RTX 3060 | 155k -> 200k context |
| q4x | RTX 3090 GPU0, Qwen4-35B-A3B | ~1.02 GB of VRAM saved; one 4 KB row per token |
| q38x | 2x RTX 3090, Qwen3.8-27B TP=2, 262K context | 2.54 GB saved per GPU; footprint 15.9 / 14.6 GiB |
| qfnx | 2x RTX 3090, Qwen3.8-Flash-Next | ~0.68 GB freed for GPU0's expert cache; speed effect not measured |

## Tradeoffs and pitfalls

- Never for tied embeddings: HyperQwen's patch checks `tie_word_embeddings` and skips them.
- Zero-copy is right for a row gather and wrong for a GEMM. HyperQwen measured vLLM's UVA zero-copy offload of the
  vision tower at 3,327 ms per encode against 333 ms with bulk copies of each module before its forward, because the
  GEMMs re-read operand tiles over PCIe inside the inner loop. Use a bulk copy (or CPU gather plus upload) whenever a
  kernel touches the data more than once.
- dsx's rule from a failed prefetch experiment applies to the zero-copy path too: zero-copy loads occupy the reading
  kernel's SMs while they wait on PCIe. A few rows per step is fine; large zero-copy transfers during attention are
  not.
- Host RAM cost: HyperQwen's pinned copy takes ~2.1 GiB; pinned memory cannot be swapped and adds boot time.
- UVA host and device addresses are equal on native Linux but not under WSL2: HyperQwen's offload tier faulted because a
  Triton kernel dereferenced the host address of a `cudaHostRegister`ed region. Always ask
  `cudaHostGetDevicePointer` for the device address instead of assuming identity. vLLM's V2 runner also aborts with
  `RuntimeError: UVA is not available` under WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`.
- The MTP module has its own embedding; move both, or the saving is halved.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<./pinned-staging-for-per-token-h2d-inputs.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<./free-dead-weight-copies-to-grow-kv-pool.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<./vision-tower-in-host-ram-or-cpu.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<./vision-tower-host-streaming.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [CUDA unified/managed memory to oversubscribe VRAM](<./unified-memory-oversubscription.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)

<!-- END GENERATED REFERENCES -->
