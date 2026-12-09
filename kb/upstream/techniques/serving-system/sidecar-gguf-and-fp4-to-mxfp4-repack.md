---
id: sidecar-gguf-and-fp4-to-mxfp4-repack
name: MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack
category: serving-system
secondary_categories:
  - model-specific
  - quant-weights
summary: Keep the MTP draft heads and the vision tower in a separate sidecar GGUF so the 152 GiB
  main GGUF never needs rewriting, and convert the checkpoint's FP4 e2m1 experts with E8M0 scales to
  ggml MXFP4 by a pure nibble-order repack, which is lossless.
hardware:
  - any (CPU-only conversion)
hardware_features:
  - ggml MXFP4 block format (block_mxfp4)
model_features:
  - MTP / DSpark draft layers
  - vision tower + aligner
  - routed experts shipped as FP4 e2m1 with E8M0 per-32 scales
  - FP8 e4m3 + E8M0 32x32 dense weights
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - hotness-split-native-mxfp4-cold-requant
  - gguf-container-custom-types-single-file
  - q4x-aligned-json-header-container
  - native-vision-tower-mrope
  - vision-tower-in-host-ram-or-cpu
  - text-only-checkpoint-drop-vision
  - mtp-head-expert-placement
  - exact-fp32-router-ffma-tiny-m
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: MTP experts converted to MXFP4 losslessly; optional MTP/vision components added without
      re-exporting the 152 GiB main file
lineage:
  origin: "The sidecar exporter came from the Xolotl / Strata-DSV4.1 toolchain:
    tools/v41/v41_sidecar.py was added in Indras-Mirror/Strata-DSV4.1 the tested revision (author
    Excidos, 2026-10-12, 'DSpark sidecar export (MXFP4 lossless experts + Q8_0)'). dsx used it on
    the test machine."
  credit:
    - Excidos
    - Indras-Mirror (Strata-DSV4.1, Xolotl repos)
    - Niko1221 (Strata)
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
---

## What it does

DeepSeek-V4.1-Flash ships with optional components next to the language model: MTP (DSpark) draft layers and a vision
tower with its aligner and image embeddings. The main GSQ GGUF used on the test machine is 152 GiB. Putting the optional parts in
the same file means rewriting all 152 GiB whenever one of them changes or is added, and every user downloads them
whether they use them or not.

The sidecar exporter writes them to their own GGUF (`V41-MTP-Vision.gguf`) under their HF names; the main exporter
(`v41_gguf.py`) leaves out `mtp.*`, `vision.*`, `aligner.*` and `image_*`. While converting, it turns the checkpoint's
FP4 routed experts into ggml's MXFP4 without any requantization, because the two formats hold the same values and
scales in a different byte order. dsx applies the same separation for vision by loading `vision.safetensors` beside
the model (`--vision`, on by default when the file is present).

## How it works

**Tensor routing in the sidecar:**

| Source tensor | Sidecar type |
|---|---|
| MTP routed experts: FP4 e2m1 + E8M0 scale per 32 | MXFP4, stacked per role as `mtp.N.ffn.experts.{w1,w2,w3}.weight`, ggml shape [in, out, n_expert], like the main file |
| Other 2-D weights (FP8 e4m3 + E8M0 per 32x32, or BF16) with row length divisible by 32 | Q8_0 |
| Norms, biases, router, mHC, everything else | F32 |

Metadata carries the vision config and image token id from `config.json` for the engine side.

**The lossless repack.** The checkpoint stores an expert matrix as int8 bytes [R, C/2], each byte two FP4 e2m1 values
with the low nibble the even element, plus an E8M0 scale tensor [R, C/32]. ggml's `block_mxfp4` is 17 bytes per 32
values: one E8M0 scale byte `e`, then 16 bytes `qs` where `qs[j] = elem[j] | elem[j+16] << 4`. Same 4-bit e2m1 value
table and same scale byte; only the pairing of elements into bytes differs. The conversion from `v41_sidecar.py`:

```python
b = src_fp4_bytes.reshape(R, nb, 16)          # nb = C/32 blocks per row
c = np.empty((R, nb, 32), np.uint8)
c[..., 0::2], c[..., 1::2] = b & 15, b >> 4    # unpack: low nibble = even element
out = np.empty((R, nb, 17), np.uint8)
out[..., 0]  = e8m0_scales.reshape(R, nb)      # scale byte first
out[..., 1:] = c[..., :16] | (c[..., 16:] << 4) # ggml pairing: j with j+16
```

`--verify` re-reads the sidecar and checks a sample of tensors (`--sample 4`), reporting the MXFP4 experts as
bit-exact against the source FP4 and the worst relative RMS error of the Q8_0 tensors; `--mtp 0,1,2` and `--no-vision`
select components.

## Why it fits the hardware and the model

This is a property of the model's release format: DeepSeek already shipped the experts in an OCP-microscaling FP4 with
E8M0 scales over 32-element blocks, which is exactly MXFP4's definition, so MXFP4 kernels can run them at their native
precision. Draft layers are the component most sensitive to routing, because a draft that picks different experts from
the target loses acceptance, which is why the router stays F32.

## Results

The MTP expert conversion is lossless by construction (bit-identical values and scales). No speed or acceptance
numbers were recorded for the sidecar itself; its benefit is operational: optional MTP and vision support added to a
152 GiB deployment without rewriting or re-downloading the main file.

## Tradeoffs and pitfalls

- Keep the router F32 in the sidecar: its top-k choice is what the draft depends on (stated in the exporter's
  docstring). See [exact-fp32-router-ffma-tiny-m](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>) for the same concern in the main model.
- The repack is only lossless when the source really is e2m1 with E8M0 over 32-element blocks. The exporter asserts the
  source dtype (`I8`), scale dtype (`F8_E8M0`) and scale shape before converting.
- Q8_0 conversion requires row lengths divisible by 32; other tensors fall back to F32.
- A sidecar is one more file to version against the main GGUF; a mismatched pair loads but drafts badly.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/indras-mirror/xolotl>) — [Citation 1](<https://github.com/Indras-Mirror/Strata-DSV4.1>), [Citation 2](<https://github.com/Indras-Mirror/Xolotl>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<./gguf-container-custom-types-single-file.md>)
- [Single-file Q4X container: magic + JSON header + 64-byte-aligned mmap tensor sections](<./q4x-aligned-json-header-container.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [Vision tower kept in host RAM, loaded lazily or run on CPU](<../offload-memory/vision-tower-in-host-ram-or-cpu.md>)
- [Text-only checkpoint without vision tower weights](<./text-only-checkpoint-drop-vision.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)

<!-- END GENERATED REFERENCES -->
