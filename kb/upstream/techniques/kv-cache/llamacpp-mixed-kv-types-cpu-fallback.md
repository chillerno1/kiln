---
id: llamacpp-mixed-kv-types-cpu-fallback
name: llama.cpp mixed K/V cache types silently fall back to CPU attention
category: kv-cache
secondary_categories:
  - methodology
  - attention-kernels
summary: "Pitfall: a llama.cpp CUDA build given different K and V cache formats (q8_0 keys, q4_0
  values) ran attention on the CPU at about 15 tok/s, so keep K and V types matched or confirm the
  GPU flash-attention path before benchmarking."
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - llama.cpp CUDA flash-attention kernels (fattn)
model_features:
  - dense GQA attention
models:
  - Nanbeige4.3-33B
bottleneck: other
related:
  - hadamard-q4-and-k8v4-kv-formats
  - int8-per-token-head-kv-cache
projects:
  - project: other:nanbeige
    status: superseded
    date: 2026-10-25
    result: -ctk q8_0 -ctv q4_0 ran attention on the CPU, about 15 tok/s in the Doom gauntlet preflight;
      matched -ctk q4_0 -ctv q4_0 restored GPU attention, then Q5_K_M at a 98,304-token context
lineage:
  origin: "llama.cpp behavior (ggml-org): its CUDA flash-attention dispatch only compiles kernels for
    a limited set of K/V type pairs unless built with GGML_CUDA_FA_ALL_QUANTS; the pitfall was found
    by our Codex session"
  credit:
    - ggml-org/llama.cpp
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

This page records a trap, not a speedup. Before the project's Nanbeige4.3-33B work moved to the custom dsx-based runner, the
model ran in llama.cpp for the Doom coding gauntlet on an RTX 5090. The server script quantized keys and values to
different formats (`-ctk q8_0 -ctv q4_0`) to save VRAM for a long context. llama.cpp accepted the flags, loaded every
layer on the GPU (53/53) and served requests, but attention ran on the CPU. Decode sat around 15 tok/s and nothing in
the startup output said why.

## How it works

llama.cpp's CUDA backend decides per operation whether it can run `GGML_OP_FLASH_ATTN_EXT` on the GPU. Its
flash-attention kernels are template instances over (K type, V type, head size). To keep compile time and binary size
down, a default build only instantiates a few quantized pairs, essentially K and V of the same type plus F16. The
build option `GGML_CUDA_FA_ALL_QUANTS` instantiates every combination. When the requested pair is missing, the
backend reports the op as unsupported and the ggml scheduler quietly places that op on the CPU backend. Every layer's
attention then copies Q, K and V to host memory and back.

The fix used on 2026-10-25 was to change `run-server.sh` to `-ctk q4_0 -ctv q4_0`, restart the service and confirm
GPU attention. The session then switched to a Q5_K_M GGUF with a 98,304-token context and GPU attention, verified that
Pi's captured requests carried `max_tokens: 65536`, and reran the tool round trip.

## Why it fits the hardware and the model

The trap exists for any GPU running llama.cpp with quantized KV. The urge to mix types is natural: keys are usually
more sensitive to quantization than values, so K8V4 layouts are a common quality/size trade (Strata ships one, see
[hadamard-q4-and-k8v4-kv-formats](<./hadamard-q4-and-k8v4-kv-formats.md>)). In a default llama.cpp build that trade costs
the whole GPU attention path.

## Results

| Setting | Attention | Decode |
|---|---|---|
| `-ctk q8_0 -ctv q4_0`, llama.cpp build 8285 (9ef7523ee), RTX 5090 | CPU (silent fallback) | ~15 tok/s |
| `-ctk q4_0 -ctv q4_0` | GPU | restored (not separately timed in the record) |
| Q5_K_M, 98,304-token context, matched KV types | GPU | used for the gauntlet run |

The llama.cpp setup was later superseded by the native Nanbeige runner, which reached 43.9 tok/s with NVFP4 weights
(per the harvest record; that number belongs to the runner, not to the KV setting).

## Tradeoffs and pitfalls

- A mismatched K/V pair fails silently. Check the server log for which backend runs `FLASH_ATTN_EXT`, or compare
  decode speed against a matched-type run, before treating any llama.cpp number as a baseline.
- If mixed types are worth it, build with `-DGGML_CUDA_FA_ALL_QUANTS=ON` and expect a longer compile.
- The same discipline applies to any engine with a type-pair kernel table: an unsupported combination should fail
  loudly, not fall back.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)](<./hadamard-q4-and-k8v4-kv-formats.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
