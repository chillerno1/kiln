---
id: native-vision-tower-mrope
name: Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions
category: model-specific
secondary_categories:
  - serving-system
summary: Run the Qwen-VL ViT inside the text engine (processor-exact resize, patch embedding with
  interpolated learned positions, 2-D rotary attention, 2x2 patch merger), encode at admission into
  a reserved embedding pool, give image tokens interleaved 3-D (t,h,w) M-RoPE positions and carry
  the rope delta into decode; pocket-engine matched Transformers on 91 of 91 teacher-forced
  image-prompt picks for Qwen3.8-27B.
hardware:
  - H100 / H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120)
  - MI325X (gfx942)
  - RTX 3090 (sm_86)
hardware_features:
  - cuBLAS BF16 tensor cores (batched / strided-batched attention)
  - pinned host memory for streamed vision blocks
model_features:
  - Qwen3.5 / Qwen3.8 ViT (patch 16, 2x2 spatial merge, 48x48 learned position grid)
  - interleaved M-RoPE, mrope_section [11, 11, 10]
  - MTP head continuing after image tokens
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - vision-tower-host-streaming
  - vision-tower-in-host-ram-or-cpu
  - tokenizer-parity-probe
  - teacher-forced-reference-accuracy
  - segment-aware-chat-template-tokenization
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "teacher-forced image prompts, top-1 agreement with Transformers: 0.8B 85/87, 2B 87/87, 4B
      62/62, 9B 85/85, 27B 91/91"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "0.8B encoder vs HF: max abs diff 0.000064 on 64x1024 embeddings; RTX 5090 generation: 16/16
      greedy tokens match, rope delta -56 in both"
  - project: q38x
    status: default
    date: 2026-12-07
    result: 878.8 MiB on GPU0; text KL unchanged (0.001844); 640x384 OCR answer in 929 ms at 136.4 tok/s
      MTP decode; 1920x1080 multi-chunk image read correctly at 133.7 tok/s
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "27 blocks on an RTX 5090: 512x512 in 10.7 ms, 1024x1024 in 95.7 ms; 3/3 vision requests
      correct in the 21-request live suite"
lineage:
  origin: "Qwen's vision-language design: M-RoPE from the Qwen2-VL paper (arXiv 2409.12191), the
    Qwen3.5/3.8 ViT and processor from Hugging Face Transformers. switchyard adapted Candle's
    Qwen3-VL vision module; pocket-engine, q38x and qfnx wrote their own CUDA versions against the
    Transformers reference."
  credit:
    - Qwen team (Alibaba)
    - Hugging Face Transformers
    - Candle contributors (huggingface/candle qwen3_vl)
    - project contributors (pocket-engine, switchyard)
    - the project team agent sessions (q38x, qfnx)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2409.12191
    - https://github.com/huggingface/candle/blob/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-transformers/src/models/qwen3_vl/vision.rs
---

## What it does

Qwen3.5 and Qwen3.8 models are vision-language models: a ViT encodes an image into a run of embeddings that replace
image-placeholder tokens in the prompt, and the text model gives those tokens 3-D rotary positions. Serving images
without a separate encoder service (vLLM, a HyperQwen sidecar, an mmproj tool) means implementing the encoder and
the position scheme inside the engine, and matching the reference closely enough that image prompts produce the
same tokens as Transformers. Four of the project's engines did this.

## How it works

**Preprocessing.** The image is decoded on the CPU and resized with Qwen's `smart_resize`: both sides become
multiples of 32 (patch 16 x merge 2) while keeping aspect ratio inside a pixel budget. q38x uses 65,536 to
2,097,152 pixels (at most 2,048 visual tokens, matching HyperQwen's `max_image_tokens = 2048`); switchyard caps at
262,144 pixels with a default of 65,536. RGB is normalized with mean 0.5 and std 0.5, the static frame is repeated
twice (the temporal patch size), and 16x16 patches are emitted in 2x2 spatial-merge-block order, so the four
patches that merge into one token are adjacent. The resize filter must match the reference: switchyard uses
integer fixed-point CatmullRom weights to reproduce Pillow/Torchvision pixels exactly; qfnx uses PIL-style bicubic.

**Encoder.** Patch embedding is a GEMM (`[N, 1536] x [1152, 1536]^T` in q38x) plus bias plus learned positions,
bilinearly interpolated from a 48x48 grid with `align_corners = true` to the image's patch grid. Then 27 ViT blocks
(hidden 1152, 16 heads of 72, MLP 4304, eps 1e-6 in Qwen3.8; 12 blocks for Qwen3.5-0.8B) with axial 2-D rotary
embedding (theta 10,000, rotate-half) and bidirectional attention, run as batched cuBLAS BF16 GEMMs or a
shared-memory tiled attention kernel. The merger concatenates each 2x2 block and projects to the text width (5,120
for Qwen3.8-27B, 2,560 for Flash-Next, 1,024 for 0.8B). Switchyard's notes: the merger uses exact GELU, the block MLP
the tanh approximation.

**Admission and the embedding pool (pocket-engine).** The encoder runs when the request is admitted, and its
outputs go into a pool reserved at admission. The embedding lookup reads row `emb_src[t]` of the image pool instead
of the token table whenever `emb_src[t] >= 0`, so prompt steps need no special path. q38x instead expands image
placeholders across its 1,024-token prefill chunks and injects visual embeddings into both the backbone and the
MTP warm-up.

**3-D M-RoPE.** Text tokens use one position on all three axes, which reduces to ordinary 1-D RoPE. Image tokens get
(t, h, w) from their merged-grid coordinates. Qwen3.5/3.8 interleave the axes over the 32 rotary pairs of a 64-dim
rotary head, `mrope_section = [11, 11, 10]` (q38x `q38_mrope_pos`):

```
axis(pair) = 1 (h)  if pair % 3 == 1          # pairs 1, 4, ..., 31   (11)
           = 2 (w)  if pair % 3 == 2 and pair < 30   # pairs 2, 5, ..., 29 (10)
           = 0 (t)  otherwise                 # pairs 0, 3, ..., 30   (11)
```

After an image, text positions advance by the image's longest merged-grid side, not by the number of image tokens,
so the rotary position and the physical KV length diverge. Engines store that difference as `rope_delta` and add it
in decode: q38x keeps `[kv_pos, rope_delta]` in a device buffer so graphed and eager decode both read it, saves it
in snapshots and restores it, and continues MTP from the post-image 1-D position. qfnx ports Transformers'
`get_rope_index`.

**APIs and caching.** q38x accepts OpenAI `image_url` / `input_image` parts and Anthropic image blocks, base64 or
http URLs, and raised the HTTP body limit from 2 MiB to 64 MiB. switchyard accepts only inline PNG/JPEG data URLs.
Image tokens are not hashed, so image requests bypass the text prefix cache in pocket-engine and switchyard.

**Memory.** q38x keeps the BF16 tower resident (878.8 MiB on GPU0). qfnx, short on VRAM next to a 177B MoE, streams
the tower per block from pinned RAM into 2 GPU0 slots with 1,024-patch activation chunks (410 MiB reservation) and
keeps a 1,514 MiB worst-case image reserve, which cost its adaptive expert cache 14,847 -> 14,273 MiB.

## Why it fits the hardware and the model

The ViT is small (hundreds of millions of parameters) and dense, so it is compute-bound GEMM work that tensor cores
handle well at any image size; the hard part is exactness, not speed. M-RoPE is what lets the text model treat an
image as a 2-D grid, and it is the piece most often gotten slightly wrong, because errors only show as degraded
answers, not crashes. Running the encoder in-process avoids a second server and a copy of embeddings over HTTP.

## Results

| project | hardware | measurement | result |
|---|---|---|---|
| pocket-engine | CUDA (H100/H200/B200/5090 targets) | teacher-forced image prompts, top-1 agreement and median / p95 log-prob diff vs Transformers | 0.8B 85/87 (0.0007, 0.054); 2B 87/87; 4B 62/62; 9B 85/85 (0.0000, 0.040); 27B 91/91 (0.0001, 0.050) |
| switchyard | CPU | 0.8B F32 mmproj encoder+merger vs HF, 256x256 fixture | max abs diff 0.000064, mean 0.0000014 |
| switchyard | RTX 5090 | full generation vs HF | 16/16 greedy tokens, rope delta -56 in both, max argmax-logit diff 0.000029 |
| switchyard | CPU | 2B / 4B F16 projectors vs HF | max abs < 0.001, relative L2 < 0.0001 |
| q38x | 2x RTX 3090 | text parity with vision loaded | KL 0.001844, unchanged |
| q38x | 2x RTX 3090 | 640x384 OCR prompt | answer in 929 ms, 136.4 tok/s MTP decode |
| q38x | 2x RTX 3090 | 1920x1080 multi-chunk image | read correctly, 133.7 tok/s |
| qfnx | RTX 5090 | 27-block tower | 512x512 10.7 ms, 1024x1024 95.7 ms; 2-block tower vs FP32 reference 5.4e-3 relative RMS |
| qfnx | 2x RTX 3090 | live 21-request suite vs Strata | 3/3 vision correct; vision decode 77.46 vs 74.33 tok/s (v1) |

## Tradeoffs and pitfalls

- **Round half to even in `smart_resize`.** HF's `smart_resize` (factor 32, aspect ratio under 200) rounds each side
  with Python's `round`, which rounds halves to even. q38x's Rust port rounded halves differently, so an 80-pixel side
  became 96 instead of 64 and the image got a different patch grid; qfnx's vision agent caught it with
  Python-checked `smart_resize` cases (including the round-half ones) in its CPU tests and follows round-half-to-even.
- **Resize drift.** switchyard's vision outputs drifted from the reference until the resize matched Pillow exactly;
  a different bicubic implementation changes pixels, then patches, then answers. Its receipts do not cover every
  JPEG decoder or image size.
- **Missing M-RoPE pointer.** In q38x, some kernel paths (MTP, vision prefill) were found without the M-RoPE
  position pointer; a path that silently falls back to 1-D positions gives wrong image answers, and a stale
  pointer can fault.
- **Rope delta must survive everything:** CUDA-graph replays, snapshots and restores, MTP drafts. Track it with the
  KV position, not in host-only state.
- **Image tokens and the prefix cache.** Placeholder token ids are the same for every image, so a text-token prefix
  cache would match different images; pocket-engine and switchyard bypass the cache for image requests.
- **Admission latency.** pocket-engine runs the encoder synchronously at admission, which adds to that request's
  time to first token.
- **VRAM.** A resident BF16 tower costs about 0.9 GiB (q38x); on tight boxes stream it from host RAM (qfnx) and
  reserve worst-case activation memory.
- **mmproj completeness.** switchyard notes that loading only an mmproj's projection matrices does not give usable
  embeddings; the encoder blocks and position table are needed too. Its packed mmproj weights are expanded to dense
  once at load.
- Multiple image requests in switchyard run as separate single-row sessions, not one GPU image batch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](<https://arxiv.org/abs/2409.12191>)
- [huggingface/candle](<https://github.com/huggingface/candle/blob/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-transformers/src/models/qwen3_vl/vision.rs>)

## Related techniques

- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<../offload-memory/vision-tower-in-host-ram-or-cpu.md>)
- [Tokenizer parity probe via /tokenize before routing](<../serving-system/tokenizer-parity-probe.md>)
- [Teacher-forced accuracy against a reference implementation](<../methodology/teacher-forced-reference-accuracy.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<../serving-system/segment-aware-chat-template-tokenization.md>)

<!-- END GENERATED REFERENCES -->
