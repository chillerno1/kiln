#!/usr/bin/env python3
"""Offline Python reference for the Qwen4 vision path (development only; kiln never imports Python).

Subcommands:
  golden    Preprocess one image exactly like the Hugging Face Qwen2-VL slow image processor
            (smart_resize, Pillow bicubic, 1/255 rescale, mean/std 0.5, temporal tiling, merge-block
            patch order) and run the mlx_vlm vision tower in BF16 and FP32. Writes `meta.json`
            (including the MLX BF16-vs-FP32 precision floor), `pixels.f32` (`[N, 1536]` in HF
            `[c, t, ph, pw]` order), `embeds.f32` / `embeds_fp32.f32` (`[N/4, 2048]`) and a copy of the
            image to `--out`. The env-gated Zig GPU test `QWEN4MAX_VISION_GOLDEN=<out>` compares
            kiln's ImageIO preprocessing and Metal tower against these files.
  generate  Render a chat with the checkpoint's own `encoding_qwen4.py`, expand `<|image_pad|>` to
            `grid_h * grid_w / 4`, and greedy-decode with mlx_vlm (3-D M-RoPE via `get_rope_index`).
            Prints JSON with prompt token count, generated ids/text and first-step top-5 log-probs.

Requires the `mlx`, `mlx_vlm`, `transformers`, `tiktoken`, `numpy` and `Pillow` packages (for example
the Python bundled with oMLX). Run it with `-I`, passing the checkpoint directory via `--model`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PATCH = 16
MERGE = 2
TEMPORAL = 2
FACTOR = PATCH * MERGE
MIN_PIXELS = 65536
PIXELS_PER_TOKEN = FACTOR * FACTOR
IMAGE_PAD = "<|image_pad|>"


def smart_resize(height: int, width: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize (factor 32)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return h_bar, w_bar


def preprocess(path: Path, max_tokens: int) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int]]:
    """Returns HF-order `pixel_values [N, 1536]` (float32), `(t, gh, gw)` and the resized `(h, w)`."""
    img = Image.open(path)
    img = img.convert("RGB")
    w, h = img.size
    rh, rw = smart_resize(h, w, MIN_PIXELS, max(max_tokens, MIN_PIXELS // PIXELS_PER_TOKEN) * PIXELS_PER_TOKEN)
    if (rh, rw) != (h, w):
        img = img.resize((rw, rh), resample=Image.BICUBIC, reducing_gap=None)
    # transformers `rescale` multiplies in float64 before the float32 cast; after the bf16 cast this
    # equals the fast processor's fused `(v - 127.5) / 127.5` for every uint8 value.
    arr = (np.asarray(img, dtype=np.float64) * (1.0 / 255.0)).astype(np.float32)
    arr = (arr - np.float32(0.5)) / np.float32(0.5)
    chw = arr.transpose(2, 0, 1)[None]  # [1, C, H, W]
    patches = np.tile(chw, (TEMPORAL, 1, 1, 1))  # [T, C, H, W]
    gt, gh, gw = 1, rh // PATCH, rw // PATCH
    patches = patches.reshape(gt, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = patches.reshape(gt * gh * gw, 3 * TEMPORAL * PATCH * PATCH)
    return np.ascontiguousarray(flat, dtype=np.float32), (gt, gh, gw), (rh, rw)


def compare(got: np.ndarray, ref: np.ndarray) -> dict:
    """Global cosine, worst per-row cosine, relative RMS error and max |diff| of `got` vs `ref`."""
    g = got.astype(np.float64)
    r = ref.astype(np.float64)
    row_cos = (g * r).sum(1) / np.sqrt(np.maximum((g * g).sum(1) * (r * r).sum(1), 1e-30))
    return {
        "cos": float((g * r).sum() / np.sqrt((g * g).sum() * (r * r).sum())),
        "min_row_cos": float(row_cos.min()),
        "rel_rms": float(np.sqrt(((g - r) ** 2).sum() / (r * r).sum())),
        "max_abs": float(np.abs(g - r).max()),
    }


def load_model(model_dir: Path):
    """Loads `qwen4_exp` through mlx_vlm, preferring oMLX's vendored implementation when present."""
    try:
        from omlx._torch_stub import install as install_torch_stub
        from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

        install_torch_stub()
        configure_qwen4_exp_runtime(str(model_dir))
    except ImportError:
        pass
    import mlx_vlm.utils as vlm_utils

    vlm_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    return vlm_utils.load_model(model_dir)


def cmd_golden(args) -> None:
    import mlx.core as mx

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pixels, grid, resized = preprocess(Path(args.image), args.max_tokens)
    model = load_model(Path(args.model))
    tower = model.vision_tower
    dtype = tower.patch_embed.proj.weight.dtype
    grid_arr = mx.array([list(grid)])
    hidden, _ = tower(mx.array(pixels).astype(dtype), grid_arr)
    emb = np.array(hidden.astype(mx.float32))
    # FP32 run of the same tower: the precision floor that bf16 implementations are judged against.
    tower.set_dtype(mx.float32)
    hidden32, _ = tower(mx.array(pixels), grid_arr)
    emb32 = np.array(hidden32.astype(mx.float32))
    ref_stats = compare(emb, emb32)
    image_name = "image" + Path(args.image).suffix.lower()
    shutil.copyfile(args.image, out / image_name)
    pixels.tofile(out / "pixels.f32")
    emb.astype(np.float32).tofile(out / "embeds.f32")
    emb32.astype(np.float32).tofile(out / "embeds_fp32.f32")
    meta = {
        "image": image_name,
        "grid_t": grid[0],
        "grid_h": grid[1],
        "grid_w": grid[2],
        "resized_h": resized[0],
        "resized_w": resized[1],
        "n_patches": int(pixels.shape[0]),
        "n_tokens": int(emb.shape[0]),
        "max_tokens": args.max_tokens,
        "embed_rms": float(np.sqrt(np.mean(emb.astype(np.float64) ** 2))),
        "mlx_bf16_vs_fp32": ref_stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def load_tokenizer(model_dir: Path):
    """Load the checkpoint's own tokenizer class.

    AutoTokenizer(trust_remote_code=True) refuses to import it because the module
    lazily references optional packages (xgrammar) that chat encoding never uses,
    so the bundled modules are loaded directly as a synthetic package.
    """
    import importlib.util
    import types

    if not (model_dir / "tokenization_qwen4.py").exists():
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    pkg = "_qwen4_checkpoint"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(model_dir)]
        sys.modules[pkg] = mod
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        full = f"{pkg}.{name}"
        if full in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(full, model_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[f"{pkg}.tokenization_qwen4"].Qwen4Tokenizer.from_pretrained(str(model_dir))


def cmd_generate(args) -> None:
    import mlx.core as mx
    from mlx_vlm.generate.ar import generate_step

    model_dir = Path(args.model)
    tok = load_tokenizer(model_dir)
    images = [Path(p) for p in args.image]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": args.prompt}]
    messages = [{"role": "user", "content": content}]
    kw = {}
    if args.effort:
        kw["reasoning_effort"] = args.effort
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kw)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    pad_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    all_pixels, grids = [], []
    for p in images:
        px, grid, _ = preprocess(p, args.max_tokens)
        all_pixels.append(px)
        grids.append(list(grid))
    expanded: list[int] = []
    gi = 0
    for t in ids:
        if t == pad_id:
            g = grids[gi]
            expanded.extend([pad_id] * (g[0] * g[1] * g[2] // (MERGE * MERGE)))
            gi += 1
        else:
            expanded.append(t)
    model = load_model(model_dir)
    input_ids = mx.array([expanded])
    pixel_values = mx.array(np.concatenate(all_pixels, axis=0)) if images else None
    extra = {"image_grid_thw": mx.array(grids)} if images else {}
    out_ids: list[int] = []
    top5 = []
    for step, (token, logprobs) in enumerate(
        generate_step(input_ids, model, pixel_values, None, max_tokens=args.max_new, temperature=0.0, **extra)
    ):
        t = int(token.item() if hasattr(token, "item") else token)
        if step == 0 and logprobs is not None:
            lp = np.array(logprobs.astype(mx.float32)).reshape(-1)
            order = np.argsort(-lp)[:5]
            top5 = [[int(i), float(lp[i])] for i in order]
        out_ids.append(t)
        if t in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")):
            break
    text = tok.decode([t for t in out_ids], skip_special_tokens=False)
    print(json.dumps({"prompt_tokens": len(expanded), "tokens": out_ids, "text": text, "top5": top5}))


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("golden")
    g.add_argument("--model", required=True)
    g.add_argument("--image", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-tokens", type=int, default=2048)
    r = sub.add_parser("generate")
    r.add_argument("--model", required=True)
    r.add_argument("--image", action="append", default=[])
    r.add_argument("--prompt", required=True)
    r.add_argument("--max-new", type=int, default=48)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--effort", default=None, help="reasoning_effort passed to the chat encoder (e.g. off, low)")
    args = ap.parse_args(argv)
    {"golden": cmd_golden, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
