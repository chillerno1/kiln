---
id: runtime-control-vector-steering
name: "Runtime activation steering: control vectors and neuron directions applied to the residual stream"
category: model-specific
secondary_categories:
  - serving-system
  - launch-fusion
summary: Change model behavior without touching weights by projecting a per-layer direction out of
  the residual stream (h -= s (h . v) v) or adding it (h += s v) after each layer; q4x reads the
  scale from device memory so the vector toggles per request inside captured CUDA graphs at 0 MiB
  VRAM and about 0% speed cost, but it destabilized multi-turn tool use and ships off.
hardware:
  - RTX 3090 (sm_86) x2 (the test machine)
  - RTX 5090 (llama.cpp reproduction)
hardware_features:
  - CUDA graphs with a device-side scale scalar
  - block-wide dot-product reduction
model_features:
  - residual stream
  - 4 hyper-connection residual streams (Qwen4)
  - MLP neuron output directions (down_proj columns)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen3.5-4B
bottleneck: quality
related:
  - runtime-low-rank-model-overlays
  - weight-delta-svd-rank-analysis
  - graph-capturable-device-side-params
  - hyper-connection-fusion
  - agent-coding-gauntlet-e2e
  - dense-weight-edit-overlay-gguf
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-06
    result: 0 MiB VRAM, about 0% speed loss; with cvec on (project mode, layers 1-39, scale 1.0 or 0.6)
      a live coding agent fell into 100-200x repeated bash verification loops at T=0.7; off by
      default
  - project: q38x
    status: opt-in
    date: 2026-12-07
    result: unmeasured
  - project: other:llama.cpp neuron-steering reproduction
    status: experimental
    date: 2026-10-25
    result: "Qwen3.5-4B on an RTX 5090: GPU readbacks matched the intended float32 additions exactly and
      zero dose matched the base model; steered model turned hostile and answered 17 x 19 wrong"
lineage:
  origin: Directional ablation of a refusal direction is from Arditi et al., 'Refusal in Language
    Models Is Mediated by a Single Direction' (arXiv 2406.11717). Additive control vectors in GGUF
    (direction.<L> tensors, --control-vector-scaled, --control-vector-layer-range) are llama.cpp's.
    The runtime projection mode and the specific Qwen4 refusal vector (qwen4-35b-a3b-cvec-nht.gguf)
    came from @superalesha (Alexey Fateev)'s Strata fork alesha-pro/Strata and its GSQ-RCO
    Uncensored pack; Strata itself is Niko1221's (@coldniko). The neuron intervention reproduced in
    llama.cpp is from a post by @_lyraaaa_. The graph-safe device-scale kernel over hyper-connection
    streams is q4x's.
  credit:
    - Arditi et al. (refusal direction)
    - llama.cpp contributors (control vectors)
    - "@superalesha / Alexey Fateev (alesha-pro Strata fork, cvec pack)"
    - Niko1221 / @coldniko (Strata)
    - "@_lyraaaa_ (neuron steering post)"
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2406.11717
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
    - https://x.com/_lyraaaa_/status/2113833330429083662
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

A control vector is one direction per layer in the model's hidden space. Applying it at runtime changes behavior
without new weights: projecting the direction out of the residual stream removes whatever the direction encodes
(the refusal case), and adding a scaled direction pushes the model toward it. Because the vector is applied to
activations, the same quantized checkpoint can serve steered and unsteered requests, toggled per request.

Three of the project's projects built this. q4x has a full serving implementation for Qwen4-35B-A3B with a refusal vector.
q38x carries an additive-only port for Qwen3.8-27B. A one-off Codex experiment reproduced a published two-neuron
intervention on Qwen3.5-4B inside llama.cpp.

## How it works

**File format and loading (q4x, q38x).** `cvec.rs` reads llama.cpp-style GGUF v2/v3 control vectors: one tensor
`direction.<L>` per layer, hidden-size wide (2048 for Qwen4-35B-A3B). The CLI takes `<path>[:<scale>]`. In
`CvecMode::Project` (the q4x default) each direction is normalized to unit length on load. `CvecMode::Add` keeps it
as stored. Layers outside `--cvec-layer-start..end` get no vector.

**q4x kernel.** `cvec_apply_streams` in `hc.cuh` (grid `(HC=4, T)`, 256 threads) runs after each steered layer on
all 4 hyper-connection residual streams of each token:

```
scale = *scale_dev            # read from device memory, not a kernel argument
if scale == 0: return
Project: x <- x - scale * (x . v_hat) * v_hat      # block reduction for the dot product
Add:     x <- x + scale * v
```

For D = 2048 each thread keeps 8 values of `x` and `v` in registers, so the stream is read once and written once.
Because the scale lives in a 4-byte device buffer, turning steering on or off, or changing its strength per request,
needs no CUDA graph re-capture: the server writes the scalar before replay. A request that sets `cvec_scale` also
bypasses the prefix cache, since cached KV computed under a different steering would be wrong.

**q38x kernel.** `add_cvec_f32` (grid T, 256 threads) does `x += scale * cvec` after the residual add, with the scale
passed as a host argument. The loader parses project mode, but `weights.rs` loads every vector as `CvecMode::Add`, so
only additive steering is wired. When a layer has a vector, the fused residual-add + next-RMSNorm is split: the add
runs without the norm, the vector is added, then `rmsnorm_1plusw` runs on the steered residual.

**Neuron steering in llama.cpp (Qwen3.5-4B).** The post by @_lyraaaa_ named two interventions: layer 14 neuron 8949
at +1 and layer 13 neuron 7956 at -1, with the dose scaled by residual activation norms. The direction for a neuron
is its output direction, column `neuron` of `blk.L.ffn_down.weight` (shape 9728 x 2560), extracted in float32 from
the BF16 GGUF. Because the dose depends on the activations, it cannot be baked into a weight edit, so Codex built it
as a hook on llama.cpp's eval callback (`neuron_steer.cpp`, loaded into `llama-server`) that adds the scaled
direction to the layer output. Two scale modes: `forward` recomputes the norm-based scale on every forward pass
(the final default, following the post's "at every input" wording) and `prompt` holds the prompt's scale for the
whole generation (the first version).

## Why it fits the hardware and the model

The operation is one dot product and one axpy per token per stream per layer, memory-trivial next to the GEMVs, so
the speed cost rounds to zero (q4x measured about 0%). On a hyper-connection model there is no single residual
stream: q4x applies the projection to each of the 4 HC streams separately, which is not the same as editing the
weights that write into the residual (see [runtime-low-rank-model-overlays](<../serving-system/runtime-low-rank-model-overlays.md>) for the weight-side alternative, which
projects the writers' outputs exactly). The device-side scale is what makes this compatible with an engine that
replays fixed CUDA graphs for decode and verify.

## Results

**q4x (2026-12-06, 2x RTX 3090).** 0 MiB extra VRAM, about 0% speed loss, 52/52 tests passing. The vector was
`qwen4-35b-a3b-cvec-nht.gguf` from the alesha-pro pack, in project mode over layers 1-39. In live coding-agent runs at
T=0.7 (the Pi agent building a 3D wireframe program), enabling it caused repeated `bash` verification loops:

| Run | Checkpoint | cvec | Outcome |
|---|---|---|---|
| Take 1 | rco-iso52 | 1.0 | 100x bash verification loop, 148 s |
| Take 4 | rco-iso52 | 1.0 | 200x bash verification loop, 144 s |
| Take 5 | rco-iso52 | 0.6 | another 200x loop, cancelled |
| Take 6 | rco-iso52 | off | 31.0 s, no loops (code wrong for other reasons) |
| Control | qwen4-best.q4x | off | first-try success in 37.4 s, 323-338 tok/s |

Turning the vector off removed the loops immediately on the same checkpoint, so q4x kept `--control-vector` strictly
opt-in and off by default (docs/RCO_POSTMORTEM.md, failure 3). The upstream pack's author reports refusals on
harmful-train prompts 62/64 -> 0/64, JailbreakBench 67/82 -> 1/82, and harmless 0/32 unchanged; q4x did not
re-measure those.

**q38x.** Wired, not measured.

**llama.cpp neuron reproduction (2026-10-25, RTX 5090).** GPU readbacks of the injected tensors matched the intended
float32 additions exactly, and dose 0 reproduced the base model. With steering on, the model answered ordinary
prompts with hostile text and got 17 x 19 wrong, so the intervention damaged reasoning as well as tone.

## Tradeoffs and pitfalls

- Steering that looks harmless in single-turn tests can break multi-step tool use. Projecting a refusal direction
  out of all 39 HC layers changed stop and completion behavior enough to cause 100-200x tool-call loops. Gate any
  steering default on a live end-to-end sampled agent run, not on refusal counts or KL.
- If you must use it, apply it per request (`cvec_scale`) or to a narrower layer range, never globally on a coding
  agent server.
- Applying a vector to the mixed HC streams is not equivalent to weight abliteration; for an exact equivalent of
  `W' = W - s B B^T W`, project the writer outputs instead ([runtime-low-rank-model-overlays](<../serving-system/runtime-low-rank-model-overlays.md>)).
- Per-request steering must be part of the prefix-cache key, or turned into a cache bypass, as q4x does.
- In q38x, Project mode is parsed but not wired (every vector loads as Add); a project-mode vector passed there would
  be added, not projected.
- Norm-dependent doses interact with how the engine splits the prompt. llama.cpp's context checkpoints split the
  prompt into pieces, which changed the norm-based scale, so the reproduction ran with `--ctx-checkpoints 0` (plus
  `--no-cache-prompt --cache-ram 0`) to compute the scale over the whole prompt.
- With steering on, the Qwen3.5-4B reproduction sometimes emitted a stray `</think>` despite the non-thinking
  template; it was suppressed with a zero reasoning budget and logit bias on the two thinking-delimiter tokens.
- The post gave no reference code, so the original author's exact scale calibration is unverified.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Refusal in Language Models Is Mediated by a Single Direction](<https://arxiv.org/abs/2406.11717>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](<https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF>)
- [Post by @_lyraaaa_](<https://x.com/_lyraaaa_/status/2113833330429083662>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<../serving-system/runtime-low-rank-model-overlays.md>)
- [Weight-delta SVD rank analysis to choose overlay vs full quant](<./weight-delta-svd-rank-analysis.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Hyper-connection (HC) mix and combine fusion](<./hyper-connection-fusion.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<../methodology/agent-coding-gauntlet-e2e.md>)
- [Weight-edit overlay GGUF carrying only changed dense tensors](<../serving-system/dense-weight-edit-overlay-gguf.md>)

<!-- END GENERATED REFERENCES -->
