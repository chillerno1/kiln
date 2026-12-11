#!/usr/bin/env python3
"""
Selective oQ8 (8-bit, group_size=64) LoRA overlay merger for Qwen4-35B-A3B-oQ4e-mtp.

Why selective oQ8 instead of re-quantizing to 4-bit?
  - Re-quantizing dequantized oQ4e weights + small LoRA deltas back into 4-bit causes
    severe double-quantization error that destroys fine-grained post-training updates.
  - Kiln's Qwen4 weight loader (`engines/qwen4/src/weights.zig:detectQuantLinear`)
    auto-detects per-tensor quantization modes from `(weight, scales)` shapes and
    executes `mode = 2` (`bits=8, group_size=64`) natively via Metal 4.0 W8A8 INT8 NAX
    prefill and `qmm_decode` with zero runtime adapter overhead.
  - Unmodified base shards (`model-00001-of-00007.safetensors` .. `00007`) are symlinked
    zero-copy; only the adapted linear triples (`weight`, `scales`, `biases`) are written
    to `model-lora-oq8.safetensors` (~520 MiB) and updated in `model.safetensors.index.json`
    and `config.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx


OVERRIDE_SHARD = "model-lora-oq8.safetensors"


def _infer_bits(w_shape: tuple[int, ...], sc_shape: tuple[int, ...], group_size: int) -> int:
    in_dim = sc_shape[-1] * group_size
    packed_u32 = w_shape[-1]
    if packed_u32 * 8 == in_dim:
        return 4
    if packed_u32 * 16 == in_dim * 3:
        return 6
    if packed_u32 * 4 == in_dim:
        return 8
    raise ValueError(f"Unsupported packed shape w={w_shape}, scales={sc_shape}, gs={group_size}")


def _paired_fusion_siblings(module_prefixes: set[str]) -> set[str]:
    """Ensure pairs requiring identical `mode` in Kiln (`shared_expert.{gate,up}_proj`
    and HC `{input_mix_weight_down, block_inject_weight}`) are always upgraded together."""
    extra: set[str] = set()
    for p in module_prefixes:
        if p.endswith(".mlp.shared_expert.gate_proj"):
            sib = p[: -len(".gate_proj")] + ".up_proj"
            if sib not in module_prefixes:
                extra.add(sib)
        elif p.endswith(".mlp.shared_expert.up_proj"):
            sib = p[: -len(".up_proj")] + ".gate_proj"
            if sib not in module_prefixes:
                extra.add(sib)
        elif p.endswith("_hyper_connection.input_mix_weight_down"):
            sib = p[: -len(".input_mix_weight_down")] + ".block_inject_weight"
            if sib not in module_prefixes:
                extra.add(sib)
        elif p.endswith("_hyper_connection.block_inject_weight"):
            sib = p[: -len(".block_inject_weight")] + ".input_mix_weight_down"
            if sib not in module_prefixes:
                extra.add(sib)
    return module_prefixes | extra


def merge_lora_to_oq8(
    base_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    alpha_mult: float = 1.0,
    clean_weights_cache: bool = True,
) -> dict:
    t0 = time.monotonic()
    base_dir = base_dir.resolve()
    adapter_dir = adapter_dir.resolve()
    out_dir = out_dir.resolve()
    if base_dir == out_dir:
        raise ValueError("--out-dir must differ from --base-model")

    adapter_cfg_path = adapter_dir / "adapter_config.json"
    adapter_st_path = adapter_dir / "adapters.safetensors"
    if not adapter_cfg_path.exists() or not adapter_st_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json or adapters.safetensors in {adapter_dir}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    base_scale = float(adapter_cfg["scale"])
    eff_scale = base_scale * float(alpha_mult)

    raw_adapters = mx.load(str(adapter_st_path))
    lora_pairs: dict[str, dict[str, mx.array]] = defaultdict(dict)
    for k, arr in raw_adapters.items():
        norm_k = k if k.startswith("language_model.") else f"language_model.{k}"
        if norm_k.endswith(".lora_a"):
            lora_pairs[norm_k[: -len(".lora_a")]]["a"] = arr
        elif norm_k.endswith(".lora_b"):
            lora_pairs[norm_k[: -len(".lora_b")]]["b"] = arr
        else:
            raise ValueError(f"Unexpected adapter tensor key: {k}")

    for mod, pair in lora_pairs.items():
        if "a" not in pair or "b" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {mod}: keys={list(pair.keys())}")

    target_modules = _paired_fusion_siblings(set(lora_pairs.keys()))

    index_path = base_dir / "model.safetensors.index.json"
    index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_obj["weight_map"])

    cfg_path = base_dir / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    quant_cfg = cfg_obj.get("quantization") or {}
    default_gs = int(quant_cfg.get("group_size", 64))

    by_shard: dict[str, list[str]] = defaultdict(list)
    for mod in sorted(target_modules):
        w_key = f"{mod}.weight"
        if w_key not in weight_map:
            raise KeyError(f"Adapted module {w_key} not found in base weight_map")
        by_shard[weight_map[w_key]].append(mod)

    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_weights_cache:
        cached_w = out_dir / "qwen4max.weights"
        if cached_w.exists() or cached_w.is_symlink():
            cached_w.unlink()

    # Symlink all untouched base files except config.json, index.json, and qwen4max.weights
    skip_names = {
        "config.json",
        "model.safetensors.index.json",
        "qwen4max.weights",
        OVERRIDE_SHARD,
        "__pycache__",
    }
    for entry in base_dir.iterdir():
        if entry.name in skip_names:
            continue
        dst = out_dir / entry.name
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        os.symlink(entry, dst)

    override_tensors: dict[str, mx.array] = {}
    new_cfg = copy.deepcopy(cfg_obj)
    new_q = new_cfg.setdefault("quantization", {})
    new_qc = new_cfg.get("quantization_config")

    merged_count = 0
    max_rel_delta = 0.0

    for shard_name, mods in sorted(by_shard.items()):
        shard_tensors = mx.load(str(base_dir / shard_name))
        for mod in mods:
            w_q = shard_tensors[f"{mod}.weight"]
            sc_q = shard_tensors.get(f"{mod}.scales")
            bi_q = shard_tensors.get(f"{mod}.biases")

            mod_qcfg = quant_cfg.get(mod) if isinstance(quant_cfg.get(mod), dict) else {}
            gs = int(mod_qcfg.get("group_size", default_gs))

            if sc_q is not None and bi_q is not None:
                bits = int(mod_qcfg.get("bits") or _infer_bits(w_q.shape, sc_q.shape, gs))
                w_fp32 = mx.dequantize(
                    w_q, sc_q, bi_q, group_size=gs, bits=bits, mode="affine"
                ).astype(mx.float32)
            else:
                w_fp32 = w_q.astype(mx.float32)

            if mod in lora_pairs and eff_scale != 0.0:
                la = lora_pairs[mod]["a"].astype(mx.float32)
                lb = lora_pairs[mod]["b"].astype(mx.float32)
                delta = (eff_scale * lb.T) @ la.T
                w_norm = float(mx.linalg.norm(w_fp32).item()) + 1e-8
                d_norm = float(mx.linalg.norm(delta).item())
                max_rel_delta = max(max_rel_delta, d_norm / w_norm)
                w_fp32 = w_fp32 + delta

            w_bf16 = w_fp32.astype(mx.bfloat16)
            oq8_w, oq8_sc, oq8_bi = mx.quantize(w_bf16, group_size=64, bits=8, mode="affine")
            mx.eval(oq8_w, oq8_sc, oq8_bi)

            override_tensors[f"{mod}.weight"] = oq8_w
            override_tensors[f"{mod}.scales"] = oq8_sc
            override_tensors[f"{mod}.biases"] = oq8_bi

            weight_map[f"{mod}.weight"] = OVERRIDE_SHARD
            weight_map[f"{mod}.scales"] = OVERRIDE_SHARD
            weight_map[f"{mod}.biases"] = OVERRIDE_SHARD

            oq8_spec = {"bits": 8, "group_size": 64, "mode": "affine"}
            new_q[mod] = oq8_spec
            if isinstance(new_qc, dict):
                new_qc[mod] = oq8_spec
            merged_count += 1

    override_path = out_dir / OVERRIDE_SHARD
    mx.save_safetensors(str(override_path), override_tensors)

    new_index = dict(index_obj)
    new_index["weight_map"] = weight_map
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8"
    )

    dt = time.monotonic() - t0
    shard_mb = override_path.stat().st_size / (1024 * 1024)
    report = {
        "out_dir": str(out_dir),
        "adapted_modules": len(lora_pairs),
        "exported_oq8_modules": merged_count,
        "alpha_mult": alpha_mult,
        "effective_scale": eff_scale,
        "max_rel_delta_l2": round(max_rel_delta, 6),
        "override_shard_mib": round(shard_mb, 2),
        "elapsed_s": round(dt, 2),
    }
    (out_dir / "lora_merge_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[merge_oq8] Exported {merged_count} oQ8 modules ({shard_mb:.1f} MiB) in {dt:.2f}s | max_rel_delta={max_rel_delta:.5f}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge QLoRA adapters into selective oQ8 overlay shard for Kiln.")
    ap.add_argument("--base-model", type=Path, required=True, help="Path to base Qwen4-35B-A3B-oQ4e-mtp directory")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Directory with adapters.safetensors and adapter_config.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination checkpoint directory (base shards symlinked)")
    ap.add_argument("--alpha-mult", type=float, default=1.0, help="Multiplier applied to LoRA scale at merge time")
    args = ap.parse_args()
    merge_lora_to_oq8(args.base_model, args.adapter_dir, args.out_dir, alpha_mult=args.alpha_mult)


if __name__ == "__main__":
    main()
