# Qwen4-35B-A3B Vision Reference & Golden Generator

Offline Python reference for kiln's native Qwen4 vision path (`engines/qwen4/src/vision*.zig`, `image_input.zig`, `shaders/qwen4_vision.metal`). It is a development tool only: `kiln` never imports or shells out to Python at runtime.

## Requirements

`mlx`, `mlx_vlm`, `transformers`, `tiktoken`, `numpy` and `Pillow` (for example the Python bundled with oMLX). Run it isolated (`python3 -I`) and pass the checkpoint directory with `--model`.

## Subcommands

1. **`golden`**: preprocesses one image exactly like the Hugging Face Qwen2-VL slow image processor (`smart_resize`, Pillow bicubic, float64 `1/255` rescale, mean/std `0.5`, temporal tiling, 2×2 merge-block patch order). It then runs the MLX vision tower in BF16 and FP32 and writes to `--out`:
   - `meta.json`, which holds the grid, the token count and the MLX BF16-vs-FP32 precision floor;
   - `pixels.f32` (`[N, 1536]`, HF `[c, t, ph, pw]` order);
   - `embeds.f32` and `embeds_fp32.f32` (`[N/4, 2048]`);
   - a copy of the input image.
2. **`generate`**: renders a chat with the checkpoint's own `encoding_qwen4.py`, expands each `<|image_pad|>` to `grid_h * grid_w / 4` tokens and greedy-decodes with `mlx_vlm`, which applies 3-D M-RoPE through `get_rope_index`. It prints JSON with the prompt token count, the generated ids and text, and the first-step top-5 log-probs, for end-to-end comparison against `kiln qwen4 serve --vision-model auto` at `temperature=0`.

## GPU Parity Test

```sh
python3 -I tools/qwen4_vision/vision_reference.py golden --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --image /path/to/screenshot.png --out /path/to/golden/screenshot_png
QWEN4MAX_MODEL_DIR=/path/to/Qwen4-35B-A3B-oQ4e-mtp \
QWEN4MAX_VISION_GOLDEN=/path/to/golden/screenshot_png:/path/to/golden/photo_jpg \
  zig build test-qwen4 -Doptimize=ReleaseFast --summary all
```

The env-gated test `vision: GPU tower matches the Python reference golden` decodes the copied image with ImageIO and runs kiln's preprocessing and Metal tower. It then checks:

- preprocessing: zero pixel mismatches for PNG inputs (JPEG decoders may differ by a few LSBs);
- embeddings against the FP32 reference: global cosine, per-row minimum cosine and relative RMS error must stay within the measured MLX BF16-vs-FP32 floor.
