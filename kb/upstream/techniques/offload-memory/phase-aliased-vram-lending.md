---
id: phase-aliased-vram-lending
name: Lend decode-only weights' VRAM to prefill buffers
category: offload-memory
secondary_categories:
  - prefill-batching
summary: Weights used only while generating (the output head, the MTP draft layer's experts) and
  buffers used only while reading a prompt never run at the same time, so the engine frees the
  former during long prefill, lays prompt buffers or ring slots into that VRAM, and reloads the
  weights before the first generated token; on 8 GB cards this buys 4x larger prefill chunks.
hardware:
  - RTX PRO 2000 Blackwell Laptop 8 GB (sm_120, Windows WDDM)
  - RTX 2060 SUPER 8 GB
  - Tesla P100 limited to 8 GB
hardware_features:
  - small VRAM
  - PCIe host-to-device reload
  - CUDA graphs that capture weight addresses
model_features:
  - large-vocab output head (417 MiB Q5_K)
  - MTP draft layer with its own 512 experts (~675 MiB)
  - MoE expert cache sized to free VRAM
models:
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - prefill-aliased-scratch-arena
  - large-prefill-chunk-size
  - vram-budget-planning-and-fit-checks
  - mtp-head-expert-placement
  - adaptive-gpu-expert-cache
  - stream-ordered-pool-for-transient-buffers
  - elastic-kv-shared-with-expert-cache
  - free-dead-weight-copies-to-grow-kv-pool
projects:
  - project: other:strata
    status: opt-in
    date: unknown
    result: "29,854-token prompt on an 8 GB RTX PRO 2000: prefill 292.5 -> 667.1 tok/s (2,048-token
      chunks instead of 512); reads of up to 512 tokens cost 0.6-0.75 s more; MTP-expert lending +17
      to +23% prompt on an RTX 2060 SUPER"
lineage:
  origin: Strata (Niko1221 / @coldniko and Strata contributors); both switches are documented in
    Strata's docs with the author's own measurements. Not used in the project's engines yet.
  credit:
    - Niko1221 / @coldniko
    - Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

On a small card, prefill speed follows the prompt chunk size, and chunk size follows free VRAM. Some of the largest
VRAM users are needed only in one phase. The output head (417 MiB for Qwen3.8-Flash-Next's Q5_K head) turns the last
hidden state into logits, so only generation needs it. The MTP draft layer's 512 experts (~675 MiB) only draft
during decode. The prompt path's activation buffers are needed only while a prompt is read. Strata time-shares that
VRAM: during prefill the decode-only weights are dropped and their memory holds prompt buffers or extra staging-ring
slots; before the first decode window they are read back from host RAM.

## How it works

**`--prefill-head-alias`** (Strata, one GPU, `--serve`):

1. At start, after the MTP draft layer has copied its draft-head rows out of the output head, the head is unloaded.
   The auto expert cache is then sized with the head's VRAM counted as free (on the test card 749 slots instead of
   508). The prompt path borrows cache slots 1 to N (slot 0 stays); whatever does not fit is allocated by the prompt
   path itself, a "hybrid" layout. The chunk is the largest of 2,048, 1,536, 1,024 and 512 tokens whose buffers fit in
   the borrowed slots plus free VRAM with 512 MiB to spare.
2. Per request: if the head is loaded, unload it and lay out the prompt path again (median 20 ms); read the prompt;
   refill the lent cache slots and free the prompt path's own buffers; load the head again (median 255 ms over 2,717
   restores, p90 261 ms, max 495 ms) before the first decode window.
3. Graph safety: the verify windows' CUDA graphs are captured during the first decode and hold the head's address. If
   a reload puts the head at a different address the engine stops with an error and the server restarts it, rather
   than replaying graphs that point at freed memory. In practice `cudaMalloc` returned the same address every time.

The flag is refused (with the reason) without `--serve`, with more than one GPU or a layer split, with `--batch`,
`--pipeline-windows`, `--short-read` above 0, a fixed `--expert-cache` above 1, without `--mtp`, or without the
native output head.

**`STRATA_MTP_ROOM_MIN=TOKENS`** (CUDA, `--serve --mtp`, no `--batch`): a request that reads at least TOKENS prompt
tokens uses the draft layer's 512 decode-only experts' VRAM as extra prompt staging-ring slots while it is read, then
gets them back.

## Why it fits the hardware and the model

It needs a model with a large decode-only tensor (a big-vocabulary head, a separate draft layer) and a card where that
tensor is a large fraction of free VRAM. On an 8 GB card 417 MiB is the difference between 512-token and
2,048-token chunks. The reload is a host-to-device copy of a few hundred MB over PCIe (about a quarter second), so it
pays only when the prompt is long enough that the bigger chunk saves more than that. On a larger card the chunk is
already large and Strata's author expects the gain to be small.

## Results

Strata's measurements, RTX PRO 2000 Blackwell Laptop (8,151 MiB, Windows 11 WDDM, CUDA 13.0), Core Ultra 9 285H,
64 GiB RAM, Qwen3.8-Flash-Next IQ3_XXS, 262K max context, q4_0 KV, `--spec 4`, MTP:

| Prompt chunk | How | Prefill on a 29,854-token prompt | Free VRAM after start |
|---:|---|---:|---:|
| 256 | auto | 185.5 tok/s | 383-443 MiB |
| 512 | auto, tuned 590 MiB reserve | 292.5 tok/s | 137-365 MiB |
| 1,024 | reserve lowered | 442.9 tok/s | 0 MiB |
| 1,792 | reserve lowered | 631.4 tok/s | 0 MiB |
| **2,048** | **head alias, 590 MiB reserve kept** | **667.1 tok/s** | **289 MiB** |

Engine prompt time by fresh tokens read in a production agent loop (medians): 1-64 tokens 671 -> 1,311 ms; 65-512
1,703 -> 2,453 ms; 513-2,048 4,062 -> 3,331 ms; 2,049-8,192 15,206 -> 6,876 ms. The break-even is somewhere between
513 and 2,048 fresh tokens; 614 of 2,717 agent requests read 64 tokens or fewer. Production prefill median 256 -> 583
tok/s within 16K-token context bands; decode 24.8 -> 29.2 tok/s, though the default run alternated between ~27.5 and
~19.5 tok/s plateaus for unknown reasons and the binary was rebuilt between runs, so the author does not claim the
decode gain. Port check on 0.1.43.1: cold 29,842-token prompt 276.5/277.1 -> 643.1/649.7 tok/s; a 31-token
follow-up 632 -> 1,721 ms.

`STRATA_MTP_ROOM_MIN`: +17 to +23% prompt speed on an 8 GB RTX 2060 SUPER; on a P100 limited to 8 GB (ring 8 to 311
slots) +0.5% with the CPU share off and nothing with defaults.

## Tradeoffs and pitfalls

- Short reads get slower: every request pays the head reload (~255 ms) and the layout rebuild (~20 ms), and the
  prompt path lends and refills almost the whole expert cache (748 of 749 slots instead of 328 of 508) even for a few
  tokens. A fresh-token threshold below which the head stays loaded would remove this; Strata lists it as open.
- The verify graphs get captured with 0 MiB free. Over 2,717 requests (about 26 hours) no paging appeared under WDDM,
  but this is the main risk on other cards and drivers. Without the flag, getting chunks above 768 tokens meant
  lowering the reserve to 0 MiB free, the state in which Windows starts paging.
- CUDA graphs capture weight addresses. A reloaded tensor must land at the same address or the graphs must be
  recaptured; Strata detects a move and restarts. A cleaner design keeps the virtual range and swaps backing with CUDA
  VMM, or lays prompt buffers directly into the head's allocation instead of freeing it.
- The draft head rows must be copied out of the output head before it is unloaded, or MTP loses its head.
- Measured only on one 8 GB Windows laptop GPU; Linux, multi-GPU, HIP and SYCL were not tested.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Single aliased scratch arena for prefill buffers](<../prefill-batching/prefill-aliased-scratch-arena.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Stream-ordered memory pool for per-prefill buffers](<./stream-ordered-pool-for-transient-buffers.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<./free-dead-weight-copies-to-grow-kv-pool.md>)

<!-- END GENERATED REFERENCES -->
