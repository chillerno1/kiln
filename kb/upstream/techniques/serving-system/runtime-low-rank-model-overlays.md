---
id: runtime-low-rank-model-overlays
name: "Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps"
category: serving-system
secondary_categories:
  - model-specific
  - launch-fusion
summary: Serve fine-tune and abliteration variants from one resident backbone by extracting the
  variant's actual difference as either a swapped lm_head or an exact rank-k projection on
  residual-stream writer outputs (y <- y - s B(B^T y)), selectable per request with no reload and no
  CUDA graph recapture.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
hardware_features:
  - CUDA graphs with device-side control switches
  - Q80P bit-split dual-GPU lm_head
model_features:
  - residual-stream writers (embed, attention/GDN out, MoE/MLP down)
  - hyper-connections (project before hc_write)
  - PLE value projection
  - untied lm_head
  - large vocab (248, 320)
models:
  - Qwen4-35B-A3B
  - Gryphe/Qwen4-35B-A3B-StyleTune
  - AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
  - OpenUncensored/Qwen4-35B-A3B-Uncensored
  - orcarouter/Qwen4-35B-A3B-abliterated-GGUF
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
bottleneck: VRAM capacity
related:
  - runtime-control-vector-steering
  - dense-weight-edit-overlay-gguf
  - adapter-overlay-reference-parity
  - screened-lm-head-exact-argmax
  - graph-capturable-device-side-params
  - batched-unmerged-multi-lora
  - on-demand-adapter-loading
  - looped-recurrent-depth-inference
  - speculative-state-in-prefix-cache
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-06
    result: 4 overlays resident with 1M-token NVFP4 KV + DFlash2 (GPU0 23,268 / 24,576 MiB); StyleTune
      head +240 MiB GPU0 / +292 MiB GPU1, 157.7 vs 158.4 tok/s; writer projections <20 us/step over
      40 layers, 8 KB to 2 MiB VRAM each
  - project: q38x
    status: default
    date: 2026-12-07
    result: Vanilla Qwen3.8-27B backbone + Twin-Turbo-709 lm_head (1,288.3 MiB Q8_0) as a named overlay,
      same decode speed as base; head swap shifts logits by KL 0.082
lineage:
  origin: The variants are Hugging Face community fine-tunes and abliterations (Gryphe, AtomicChat,
    OpenUncensored, orcarouter; DavidAU's Twin-Turbo-709 merge). Abliteration itself is
    refusal-direction ablation (Arditi et al., arXiv:2406.11717). Recognizing the variants as exact
    low-rank writer projections or head-only changes, and serving them as runtime overlays, is
    original to q4x, then ported to q38x.
  credit:
    - Gryphe
    - AtomicChat
    - OpenUncensored
    - orcarouter
    - DavidAU
    - Arditi et al.
    - the project team / q4x and q38x agent sessions
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11717
    - https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
    - https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune
    - https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored
    - https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF
    - https://x.com/QwenAIFans/status/2129234638447194183
---

## What it does

Community variants of a model (style fine-tunes, "uncensored"/abliterated edits) are usually shipped as full
checkpoints: 31-33 GB GGUFs or a 113 GB BF16 model each. On a 2x3090 box that already uses almost all of GPU0 for the
backbone, KV cache and drafter, serving a second variant means unloading the first.

Most such variants change very little. q4x measured what each one actually changes and found two cheap shapes:

1. **lm_head-only.** Gryphe's StyleTune trained only `lm_head.weight`. Download just that tensor, keep both heads
   resident and pick one per request.
2. **Low-rank projection on residual writers.** Abliteration edits every layer that writes into the residual stream as
   W' = (I - s U U^T) W, which removes a rank-k direction from the writer's output. That can be applied at runtime as
   y <- y - s U (U^T y) on the writer's output, using a few KB to a few MB, instead of loading new weights.

Variants are exposed as virtual model ids (for example `Qwen4-35B-A3B+styletune+uncensored`) or a per-request
`overlays` field, and each combination gets its own prefix-cache fingerprint. Switching costs no reload and no CUDA
graph recapture.

## How it works

**Find out what the variant changes.** `quant/extract_overlays.py` avoids downloading full models. It range-requests
only the tensors it needs over HTTP and compares them against local BF16 base weights:

- StyleTune: only `lm_head.weight` [248320, 2048] differs (at byte offset 0 of shard 32). 970 MiB BF16 -> 515 MiB Q8_0
  `.q4x`. It differs from base by 10.0% relative L2 (cos 0.9950, 79.5% of Q8 bytes changed).
- AtomicChat Uncensored LoRA GGUF (107 MB, 244 tensors = 122 rank-1 LoRA sites across all residual writers:
  `token_embd`, layer 1 `ple_value`, 10 `attn_output`, 30 `ssm_out`, 40 stacked 256-expert `ffn_down_exps`, 40
  `ffn_down_shexp`): every `lora_b`, across all sites and all 256 experts, is bit-for-bit the same unit vector r, and
  `lora_a = -r^T W`. So the whole LoRA equals W' x = (I - s r r^T) W x: a rank-1 projection in 8 KB (f32[2048]). The
  loader verifies that every `lora_b` matches r before collapsing it.
- Gryphe/OpenUncensored `edit.safetensors`: a per-layer rank-2 edit, stored as `<name>.B` [D, k] and a scalar
  `<name>.s`, on 52 sites.
- orcarouter's 33 GB abliterated GGUF: diffed by HTTP range requests against BF16. An SVD of the difference on
  `blk.1.ple_value.weight` gave singular values 0.92, 0.88, 0.83 then 0.0039: one global rank-3 orthonormal subspace,
  identical at all layers. Extracted to a 2.89 MiB edit.

**Apply writer projections in the kernels.** A writer site is any op whose output is added into the residual stream:
`embed_tokens`, layer 1's `ple.value_proj`, `attn_out`/`ssm_out` (attention and Gated DeltaNet outputs) and the MoE
combine (`moe_combine_hc_and_norm`). At each site, after the projection and before `hc_write` (the hyper-connection
write into the residual streams), the kernel computes t = B^T y (k dot products of length D = 2048) and y -= s B t.
Up to 8 overlays of rank up to 8 sit in a GPU descriptor table (`MAX_WRITER_OVERLAYS = 8`, `MAX_WRITER_RANK = 8`).
Whether each overlay is on, and its scale, live in a small device-side control block (the transcripts describe an 8-byte
device control switch and a 4-byte device scale pointer), so the same captured CUDA graph serves every combination. Scale 0.0 is off.

**Swap lm_heads.** The StyleTune head is repacked into the same 42/58 dual-GPU Q80P bit-split layout as the base head
(see [screened-lm-head-exact-argmax](<../sampling/screened-lm-head-exact-argmax.md>)), plus a matching 40,960-row draft-vocabulary head so DFlash2 speculation verifies
against the active head and stays lossless. Each head has its own CUDA graph bucket, so switching is a pointer choice
(0 us). Base and StyleTune share all 40 layers of KV and GDN prefix cache, since the backbone is identical; writer
overlays do change hidden states, so they get separate prefix-cache fingerprints. When a `:styletune` model is selected,
the server applies Gryphe's sampling defaults (T=1.0, top_p 0.95, presence penalty 0.25).

**q38x port.** q38x (Qwen3.8-27B dense, Dec 2026) copied q4x's `overlay.rs` (its header still says "for q4x") and
added a `writer_overlay` kernel in `tp2_q38.cuh`. Its main use is the opposite direction: serve the vanilla
Qwen3.8-27B backbone and load Twin-Turbo-709's lm_head (`twin-turbo-lm-head.q38x`, [248320, 5120] Q8_0, 1,288.3 MiB) as
the `twinturbo` overlay (default in `serve-q38x.sh` since `[revision omitted]`). Because two full backbones (~8.8 GiB/GPU each)
plus 262K KV do not fit in 24 GB per GPU, this is the only way to offer both names at once. The MTP CUDA graphs are
keyed by the active head so a head switch never replays a stale graph.

## Why it fits the hardware and the model

The fit is mathematical. Abliteration removes a refusal direction from what each layer writes into the residual
stream, so the edit is an output-space projection; applying it to the output is exact, costs O(k D) per token per site,
and needs no per-expert weights even though the original LoRA touched all 256 experts' `down_proj`. With
hyper-connections the projection must sit on the writer output before `hc_write`, because that is where weight
abliteration acts. A head-only fine-tune changes only the final GEMV, which on these models is already a separate,
split, screened kernel.

The hardware constraint is VRAM: GPU0 runs at 23.3 of 24.6 GB with 1M-token NVFP4 KV and the drafter. A second
backbone is impossible; 8 KB to 2 MiB per writer overlay and 240-292 MiB per extra head fit.

## Results

q4x, Qwen4-35B-A3B on 2x3090 (the test machine), `qwen4-best.q4x` backbone, Dec 2026:

| Overlay | Shape | VRAM | Measured |
|---|---|---|---|
| `styletune` (Gryphe) | lm_head swap, Q80P + 40K draft head | +240 MiB GPU0, +292 MiB GPU1 | T=0 decode 157.7 tok/s base vs 158.4 with StyleTune; 12.8% trigram overlap with base output |
| `uncensored` (AtomicChat) | rank-1 projection, 82 sites after collapsing (the LoRA's 122 tensor sites include separate routed and shared expert downs), default scale 1.8 | 8 KB | collapsed from a 107 MB LoRA |
| `openuncensored` (Gryphe/OpenUncensored) | rank-2 per-layer projection, 52 sites | < 1 MiB | |
| `orcarouter` | rank-3 global projection, 82 sites | ~2 MiB | orcarouter's own card reports 91.9% -> 7.2% harmful refusal |
| all writer overlays | | | < 20 us/step over 40 layers; T=0 decode 167.4 tok/s with StyleTune + uncensored, 163.8 tok/s with StyleTune + openuncensored |

On a 10-sample creative-writing cliche benchmark (T=1.0, top_p 0.95, presence 0.25, thinking off), StyleTune produced
0.38 cliches per 100 words against 0.63 for base (5 hits in 1,330 words vs 9 in 1,439), inside Gryphe's published
-35% to -58% range. On a refusal test prompt the base model refused, the uncensored, openuncensored and orcarouter
overlays complied.

q38x, Qwen3.8-27B on 2x3090 (230 W cap): the head overlay runs at the same decode speed as base; the vanilla head on the
Twin-Turbo backbone shifts logits by KL 0.082 against Twin-Turbo. The alternative, a full `.q38x` hot swap from RAM or
NVMe, takes about 5-6 s.

## Tradeoffs and pitfalls

- **Exact only for projection-type edits.** A general LoRA is not a projection and needs real low-rank matmuls on
  inputs (see [batched-unmerged-multi-lora](<./batched-unmerged-multi-lora.md>)). Verify the structure (shared `lora_b`, singular value gap) before
  collapsing.
- **Project the writer output, not the mixed state.** Projecting writer outputs before `hc_write` matches weight
  abliteration; projecting the mixed hyper-connection state (what a control vector does) does not. See
  [runtime-control-vector-steering](<../model-specific/runtime-control-vector-steering.md>) for that separate technique.
- **A head-only overlay on a full-rank merge gives a hybrid.** Twin-Turbo-709 is a full-rank merge of the whole
  backbone, so `:qwen38` (Twin-Turbo backbone + vanilla head) or `:twinturbo` (vanilla backbone + Twin-Turbo head) is
  neither model. Check what the fine-tune changed before calling a head swap "the other model".
- **Reserved names.** In q38x an overlay named `base` collided with the reserved null overlay; it was renamed `qwen38`.
- **Key graphs and caches by the active variant.** MTP graphs keyed by head (q38x), a graph bucket per head and a
  prefix-cache fingerprint per writer-overlay combination (q4x). Sharing a prefix cache across writer overlays would
  serve wrong KV.
- **Revert checks.** q4x's zero-bleed check caught a T=0 difference on base output after running overlays ("three days"
  vs "eleven days"); it was investigated as GPU reduction tie-breaking versus stale overlay state. Run base before and
  after overlays at T=0 whenever overlay state is device-resident.
- **Third-party claims stay third-party.** The 91.9% -> 7.2% refusal number is orcarouter's; q4x checked behavior on a
  handful of prompts, not a benchmark.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Refusal in Language Models Is Mediated by a Single Direction](<https://arxiv.org/abs/2406.11717>)
- [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](<https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF>)
- [Gryphe/Qwen4-35B-A3B-StyleTune](<https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune>)
- [OpenUncensored/Qwen4-35B-A3B-Uncensored](<https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored>)
- [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](<https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF>)
- [Post by @QwenAIFans](<https://x.com/QwenAIFans/status/2129234638447194183>)

## Related techniques

- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<../model-specific/runtime-control-vector-steering.md>)
- [Weight-edit overlay GGUF carrying only changed dense tensors](<./dense-weight-edit-overlay-gguf.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [Looped recurrent-depth inference (repeat a middle layer block T times)](<../model-specific/looped-recurrent-depth-inference.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
