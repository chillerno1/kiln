#!/usr/bin/env python3
"""
40-Layer Differentiable MLX QLoRA Trainer for Qwen4-35B-A3B-oQ4e-mtp.

Key mechanics:
  1. Loads `qwen4_exp` via `omlx`'s vendored `mlx_vlm` model implementation WITHOUT
     inference-only non-VJP Metal kernels (`qwen35_verify_linear`, `qwen35_verify_attention`,
     `hc_fused`, `attn_fused`, `_DEPTHWISE_CONV_STATE`, `gated_delta_kernel`, `_EAGER_DISPATCH`).
  2. Memory-maps the frozen 11.9 GiB PLE n-gram table (`mode="mmap"`) and freezes all 256
     routed MoE experts, Hyper-Connection mixers, and routers.
  3. Attaches `LoRALinear` adapters across configurable 40-layer target presets:
       - `trunk_shared` (250 modules): QSA `{q,k,v,o}_proj` + GDN `{in_proj_qkv,in_proj_z,out_proj}`
         + all 40 layers' `mlp.shared_expert.{gate,up,down}_proj`.
       - `attn_only` (130 modules): QSA `{q,k,v,o}_proj` + GDN `{in_proj_qkv,in_proj_z,out_proj}`.
       - `trunk_shared_plus_router_free` (290 modules): adds GDN `{in_proj_a,in_proj_b}`.
  4. Trains with FP32 cross-entropy over `Qwen4ChatEncoder` loss-masked assistant tokens,
     true variable-length gradient accumulation (zero padding waste), cosine LR decay with
     linear warmup, global L2 gradient clipping, validation loss tracking, and a live
     40-layer `KL(P_base || P_tuned)` catastrophic-forgetting guardrail.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten


IGNORE_INDEX = -100

NEUTRAL_KL_TEXTS = [
    "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nExplain why TCP uses a three-way handshake instead of two packets.<|im_end|>\n<|im_start|>assistant\n<think>Let's briefly recall SYN, SYN-ACK, ACK sequence number synchronization and stale duplicate connection prevention.</think>TCP uses a three-way handshake so both endpoints synchronize initial sequence numbers and confirm bidirectional reachability before exchanging data.",
    "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWrite a short Zig function that checks whether a usize is a power of two.<|im_end|>\n<|im_start|>assistant\n<think>A positive integer x is a power of two iff x != 0 and (x & (x - 1)) == 0.</think>```zig\npub fn isPowerOfTwo(x: usize) bool {\n    return x != 0 and (x & (x - 1)) == 0;\n}\n```",
    "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWhat is the time complexity of building a binary heap in-place from n elements?<|im_end|>\n<|im_start|>assistant\n<think>Floyd's bottom-up heapify sifts down from n/2 to 0, summing O(n / 2^h * h) = O(n).</think>Building a binary heap in-place using bottom-up sift-down runs in O(n) worst-case time.",
    "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nIn SQL, what is the difference between WHERE and HAVING?<|im_end|>\n<|im_start|>assistant\n<think>WHERE filters rows before GROUP BY aggregation; HAVING filters aggregated groups after GROUP BY.</think>`WHERE` filters individual rows before grouping and aggregation, whereas `HAVING` filters groups after `GROUP BY` aggregates are computed.",
]


def load_differentiable_qwen4(model_dir: Path):
    """Load 40-layer Qwen4-35B-A3B-oQ4e-mtp in pure differentiable MLX mode."""
    from omlx._torch_stub import install as install_torch_stub
    import omlx.patches.mlx_vlm_qwen4_exp_compat as compat

    install_torch_stub()
    import mlx_vlm
    import mlx_vlm.models
    import mlx_vlm.utils as vlm_utils

    vendor_dir = Path(compat.__file__).resolve().parent / "vendor" / "mlx_vlm"
    if not vendor_dir.exists():
        raise FileNotFoundError(f"Could not locate vendored mlx_vlm at {vendor_dir}")

    if str(vendor_dir) not in mlx_vlm.__path__:
        mlx_vlm.__path__.insert(0, str(vendor_dir))
    models_dir = str(vendor_dir / "models")
    if models_dir not in mlx_vlm.models.__path__:
        mlx_vlm.models.__path__.insert(0, models_dir)
    vlm_utils.MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"

    from mlx_vlm.models.qwen4_exp import attn_fused, hc_fused, language as q4_lang
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    # Switch off inference-only async_eval & custom Metal kernels lacking VJPs
    q4_lang._EAGER_DISPATCH = False
    if isinstance(getattr(q4_lang, "_DEPTHWISE_CONV_STATE", None), dict):
        q4_lang._DEPTHWISE_CONV_STATE["enabled"] = False
    q4_lang.Qwen4ExpNGramEmbedding.schedule_host_inputs = lambda self, input_ids, cache: None

    hc_fused._DISABLED = True
    hc_fused._WRITE_DISABLED = True
    for attr in dir(attn_fused):
        if "compatible" in attr or "enabled" in attr:
            obj = getattr(attn_fused, attr)
            if callable(obj):
                setattr(attn_fused, attr, lambda *a, **k: False)
    if hasattr(attn_fused, "_DISABLED"):
        attn_fused._DISABLED = True

    orig_gd = q35_lang.gated_delta_update

    def _pure_mlx_gated_delta(*args, **kwargs):
        kwargs["use_kernel"] = False
        return orig_gd(*args, **kwargs)

    q35_lang.gated_delta_update = _pure_mlx_gated_delta
    q4_lang.gated_delta_update = _pure_mlx_gated_delta

    q4_lang.configure_ple_runtime(str(model_dir), mode="mmap")
    q4_lang.configure_mtp_runtime(str(model_dir), enabled=False)

    vlm = vlm_utils.load_model(model_dir, lazy=False)
    lm = vlm.language_model
    lm.freeze()
    return lm


def load_qwen4_tokenizer(model_dir: Path):
    import transformers.dynamic_module_utils as dmu
    from transformers import AutoTokenizer

    dmu.check_imports = lambda f: []
    return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)


def attach_lora_modules(
    lm: nn.Module,
    preset: str,
    rank: int,
    scale: float,
    dropout: float,
) -> list[str]:
    from mlx_lm.tuner.lora import LoRALinear

    attn_suffixes = {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
    }
    shared_suffixes = {
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    }
    gdn_gate_suffixes = {
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
    }

    if preset == "attn_only":
        wanted = attn_suffixes
    elif preset == "trunk_shared":
        wanted = attn_suffixes | shared_suffixes
    elif preset == "trunk_shared_gdn_ab":
        wanted = attn_suffixes | shared_suffixes | gdn_gate_suffixes
    else:
        raise ValueError(f"Unknown --targets preset: {preset}")

    adapted: list[str] = []
    for layer_idx, layer in enumerate(lm.model.layers):
        for suffix in sorted(wanted):
            parts = suffix.split(".")
            parent = layer
            ok = True
            for p in parts[:-1]:
                if not hasattr(parent, p):
                    ok = False
                    break
                parent = getattr(parent, p)
            if not ok or not hasattr(parent, parts[-1]):
                continue
            leaf_name = parts[-1]
            base_lin = getattr(parent, leaf_name)
            if not isinstance(base_lin, (nn.Linear, nn.QuantizedLinear)):
                continue

            out_dims = base_lin.weight.shape[0]
            if isinstance(base_lin, nn.QuantizedLinear):
                in_dims = int(base_lin.scales.shape[-1] * base_lin.group_size)
            else:
                in_dims = int(base_lin.weight.shape[1])

            lora_mod = LoRALinear(
                input_dims=in_dims,
                output_dims=out_dims,
                r=rank,
                dropout=dropout,
                scale=scale,
                bias=("bias" in base_lin),
            )
            lora_mod.linear = base_lin
            setattr(parent, leaf_name, lora_mod)
            adapted.append(f"language_model.model.layers.{layer_idx}.{suffix}")

    return adapted


def enable_gradient_checkpointing(lm: nn.Module, ckpt_ctx: dict[str, Any]) -> None:
    """Wrap all 40 decoder layers in `nn.utils.checkpoint` and stop gradients into the frozen QSA sparse indexer."""
    from mlx.nn.utils import checkpoint as nn_checkpoint

    # Stop gradient into frozen discrete top-k Sparse QSA indexer (required for L > 2048)
    for lyr in lm.model.layers:
        if not lyr.is_linear and hasattr(lyr["self_attn"], "indexer"):
            idx_cls = type(lyr["self_attn"].indexer)
            if not getattr(idx_cls, "_qlora_stop_grad_patched", False):
                orig_idx_call = idx_cls.__call__

                def _idx_no_grad(self, x, *a, _orig=orig_idx_call, **kw):
                    return _orig(self, mx.stop_gradient(x), *a, **kw)

                idx_cls.__call__ = _idx_no_grad
                idx_cls._qlora_stop_grad_patched = True
            break

    layer_cls = type(lm.model.layers[0])
    orig_layer_call = getattr(layer_cls, "_qlora_orig_call", layer_cls.__call__)
    layer_cls._qlora_orig_call = orig_layer_call

    for lyr in lm.model.layers:
        def _make_ckpt(l):
            def _fwd(h):
                m = None if l.is_linear else ckpt_ctx["mask"]
                return orig_layer_call(
                    l, h, ckpt_ctx["inp"], mask=m, cache=None, position_ids=ckpt_ctx["pos"]
                )

            return nn_checkpoint(l, _fwd)

        lyr._ckpt_fwd = _make_ckpt(lyr)

    def _patched_call(
        self,
        hidden_states,
        input_ids,
        mask=None,
        cache=None,
        position_ids=None,
        gdn_sink=None,
        target_verify=False,
        write=None,
        defer_write=False,
    ):
        if (
            hasattr(self, "_ckpt_fwd")
            and ckpt_ctx.get("active", False)
            and cache is None
            and gdn_sink is None
            and not target_verify
            and write is None
            and not defer_write
        ):
            if not self.is_linear:
                ckpt_ctx["mask"] = mask
            return self._ckpt_fwd(hidden_states)
        return orig_layer_call(
            self,
            hidden_states,
            input_ids,
            mask=mask,
            cache=cache,
            position_ids=position_ids,
            gdn_sink=gdn_sink,
            target_verify=target_verify,
            write=write,
            defer_write=defer_write,
        )

    layer_cls.__call__ = _patched_call


def load_jsonl_dataset(path: Path, max_seq_len: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            ln = raw.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            ids = obj["ids"]
            labels = obj["labels"]
            if len(ids) != len(labels):
                raise ValueError(f"{path}:{line_no} mismatched ids/labels lengths")
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
                labels = labels[:max_seq_len]
            n_sup = sum(1 for y in labels[1:] if y != IGNORE_INDEX)
            if len(ids) >= 8 and n_sup >= 4:
                items.append(
                    {
                        "ids": ids,
                        "labels": labels,
                        "n_sup": n_sup,
                        "id": obj.get("id", f"row_{line_no}"),
                        "category": obj.get("category", "general"),
                    }
                )
    return items


def make_example_arrays(ex: dict[str, Any]) -> tuple[mx.array, mx.array, int, mx.array, mx.array, int]:
    ids = ex["ids"]
    labels = ex["labels"]
    shifted = labels[1:]
    first_sup = next((i for i, y in enumerate(shifted) if y != IGNORE_INDEX), len(shifted) - 1)
    sup_slice = shifted[first_sup:]
    seq_len = len(ids) - 1
    inp = mx.array([ids[:-1]], dtype=mx.int32)
    pos = mx.tile(mx.arange(seq_len, dtype=mx.int32)[None, None, :], (3, 1, 1))
    tgt_sup = mx.array([[y if y != IGNORE_INDEX else 0 for y in sup_slice]], dtype=mx.int32)
    mask_sup = mx.array([[1.0 if y != IGNORE_INDEX else 0.0 for y in sup_slice]], dtype=mx.float32)
    n_tok = sum(1 for y in sup_slice if y != IGNORE_INDEX)
    return inp, pos, first_sup, tgt_sup, mask_sup, n_tok


def eval_validation(lm: nn.Module, val_items: list[dict[str, Any]]) -> tuple[float, float]:
    if not val_items:
        return 0.0, 0.0
    total_nll = 0.0
    total_correct = 0
    total_tok = 0
    for ex in val_items:
        inp, pos, first_sup, tgt_sup, mask_sup, n_tok = make_example_arrays(ex)
        hidden = lm.model(inp, position_ids=pos)[:, first_sup:, :]
        logits = lm.lm_head(hidden).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt_sup, reduction="none") * mask_sup
        preds = mx.argmax(logits, axis=-1)
        corr = mx.sum((preds == tgt_sup).astype(mx.float32) * mask_sup)
        nll = mx.sum(ce)
        mx.eval(nll, corr)
        total_nll += float(nll.item())
        total_correct += int(corr.item())
        total_tok += n_tok
    if total_tok == 0:
        return 0.0, 0.0
    return total_nll / total_tok, 100.0 * total_correct / total_tok


def build_kl_probes(lm: nn.Module, tok, tail_positions: int = 24) -> list[tuple[mx.array, mx.array]]:
    """Cache base model log-probabilities on neutral reference texts before attaching LoRA."""
    probes: list[tuple[mx.array, mx.array]] = []
    for text in NEUTRAL_KL_TEXTS:
        ids = tok.tokenize_segment(text, allow_special=True)
        inp = mx.array([ids[:-1]], dtype=mx.int32)
        logits = lm(inp).logits[:, -tail_positions:, :].astype(mx.float32)
        log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(log_p)
        probes.append((inp, log_p))
    return probes


def compute_neutral_kl(lm: nn.Module, probes: list[tuple[mx.array, mx.array]], tail_positions: int = 24) -> float:
    """Compute exact 40-layer KL(P_base || P_tuned) in nats across neutral reference positions."""
    kls: list[float] = []
    for inp, base_log_p in probes:
        logits = lm(inp).logits[:, -tail_positions:, :].astype(mx.float32)
        tuned_log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        base_p = mx.exp(base_log_p)
        kl = mx.mean(mx.sum(base_p * (base_log_p - tuned_log_p), axis=-1))
        mx.eval(kl)
        kls.append(float(kl.item()))
    return sum(kls) / max(len(kls), 1)


def save_adapter_checkpoint(
    lm: nn.Module,
    out_subdir: Path,
    adapter_cfg: dict[str, Any],
) -> None:
    out_subdir.mkdir(parents=True, exist_ok=True)
    flat_trainable = tree_flatten(lm.trainable_parameters())
    tensors: dict[str, mx.array] = {}
    for k, arr in flat_trainable:
        norm_k = k if k.startswith("language_model.") else f"language_model.{k}"
        tensors[norm_k] = arr
    mx.save_safetensors(str(out_subdir / "adapters.safetensors"), tensors)
    (out_subdir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8"
    )


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(warmup_steps, 1))
    if total_steps <= warmup_steps:
        return peak_lr
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    ap = argparse.ArgumentParser(description="40-Layer MLX QLoRA trainer for Qwen4-35B-A3B-oQ4e-mtp.")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--targets", choices=["trunk_shared", "attn_only", "trunk_shared_gdn_ab"], default="trunk_shared")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0, help="Effective scale = lora_alpha / rank")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=6)
    ap.add_argument("--steps", type=int, default=60, help="Optimizer update steps")
    ap.add_argument("--grad-accum", type=int, default=6, help="Examples accumulated per optimizer step")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--max-kl-nats", type=float, default=0.15, help="KL guardrail threshold for best checkpoint")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    mx.random.seed(args.seed)

    train_items = load_jsonl_dataset(args.train_jsonl, args.max_seq_len)
    val_items = load_jsonl_dataset(args.val_jsonl, args.max_seq_len)
    if not train_items:
        raise ValueError(f"No valid training items found in {args.train_jsonl}")
    print(f"[train_qlora] Loaded train={len(train_items)} examples, val={len(val_items)} examples (max_seq_len={args.max_seq_len})")

    t_load = time.monotonic()
    tok = load_qwen4_tokenizer(args.model_dir)
    lm = load_differentiable_qwen4(args.model_dir)
    print(f"[train_qlora] Loaded 40L differentiable Qwen4 in {time.monotonic() - t_load:.2f}s")

    kl_probes = build_kl_probes(lm, tok)
    scale = float(args.lora_alpha) / float(args.rank)
    adapted_modules = attach_lora_modules(
        lm, preset=args.targets, rank=args.rank, scale=scale, dropout=args.dropout
    )
    n_trainable = sum(v.size for _, v in tree_flatten(lm.trainable_parameters()))
    print(f"[train_qlora] Attached LoRA ({args.targets}, r={args.rank}, scale={scale:.3f}) to {len(adapted_modules)} modules ({n_trainable:,} trainable params)")

    base_val_loss, base_val_acc = eval_validation(lm, val_items)
    base_kl = compute_neutral_kl(lm, kl_probes)
    print(f"[train_qlora] Step 0 (base) | val_loss={base_val_loss:.4f} | val_tok_acc={base_val_acc:.2f}% | neutral_KL={base_kl:.5f} nats")

    ckpt_ctx: dict[str, Any] = {"active": False, "inp": None, "pos": None, "mask": None, "first_sup": 0}
    enable_gradient_checkpointing(lm, ckpt_ctx)

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    def step_loss_fn(model: nn.Module, tgt_sup: mx.array, mask_sup: mx.array) -> mx.array:
        first_sup = ckpt_ctx["first_sup"]
        hidden = model.model(ckpt_ctx["inp"], position_ids=ckpt_ctx["pos"])[:, first_sup:, :]
        logits = model.lm_head(hidden).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt_sup, reduction="none") * mask_sup
        return mx.sum(ce)

    loss_and_grad_fn = nn.value_and_grad(lm, step_loss_fn)

    adapter_meta = {
        "targets": args.targets,
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "scale": scale,
        "dropout": args.dropout,
        "num_adapted_modules": len(adapted_modules),
        "trainable_params": n_trainable,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = base_val_loss
    best_step = 0
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "val_loss": round(base_val_loss, 5),
            "val_tok_acc": round(base_val_acc, 2),
            "neutral_kl_nats": round(base_kl, 6),
        }
    ]
    # Initialize `best` with step-0 zero-delta adapter so `best/` always exists
    save_adapter_checkpoint(lm, args.out_dir / "best", {**adapter_meta, "step": 0, "val_loss": base_val_loss, "neutral_kl_nats": base_kl})

    order = list(range(len(train_items)))
    random.shuffle(order)
    cursor = 0

    for step in range(1, args.steps + 1):
        t_step = time.monotonic()
        lr_t = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup_steps)
        optimizer.learning_rate = lr_t

        accum_grads = None
        accum_nll = 0.0
        accum_tokens = 0

        for _ in range(args.grad_accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            ex = train_items[order[cursor]]
            cursor += 1

            inp, pos, first_sup, tgt_sup, mask_sup, n_tok = make_example_arrays(ex)
            ckpt_ctx["active"] = True
            ckpt_ctx["inp"] = inp
            ckpt_ctx["pos"] = pos
            ckpt_ctx["first_sup"] = first_sup
            try:
                sum_nll, grads = loss_and_grad_fn(lm, tgt_sup, mask_sup)
                mx.eval(sum_nll, grads)
            finally:
                ckpt_ctx["active"] = False
                ckpt_ctx["inp"] = None
                ckpt_ctx["pos"] = None
                ckpt_ctx["mask"] = None

            accum_nll += float(sum_nll.item())
            accum_tokens += n_tok
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(accum_grads)

        denom = float(max(accum_tokens, 1))
        mean_grads = tree_map(lambda g: g / denom, accum_grads)
        flat_g = tree_flatten(mean_grads)
        grad_norm_sq = sum(float(mx.sum(g.astype(mx.float32) ** 2).item()) for _, g in flat_g)
        grad_norm = math.sqrt(grad_norm_sq)
        if grad_norm > args.max_grad_norm:
            clip_coef = args.max_grad_norm / (grad_norm + 1e-8)
            mean_grads = tree_unflatten([(k, g * clip_coef) for k, g in flat_g])

        optimizer.update(lm, mean_grads)
        mx.eval(lm.trainable_parameters(), optimizer.state)
        if step % 4 == 0:
            mx.clear_cache()

        train_loss = accum_nll / denom
        dt = time.monotonic() - t_step
        peak_gb = mx.get_peak_memory() / 1e9
        print(
            f"[train_qlora] step {step:3d}/{args.steps} | lr={lr_t:.2e} | train_loss={train_loss:.4f} "
            f"| grad_norm={grad_norm:.3f} | sup_tok={accum_tokens:4d} | {dt:.2f}s | peak={peak_gb:.1f}GB",
            flush=True,
        )

        rec: dict[str, Any] = {
            "step": step,
            "lr": lr_t,
            "train_loss": round(train_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "sup_tokens": accum_tokens,
            "step_time_s": round(dt, 2),
        }

        if step % args.eval_every == 0 or step == args.steps:
            val_loss, val_acc = eval_validation(lm, val_items)
            kl_nats = compute_neutral_kl(lm, kl_probes)
            rec["val_loss"] = round(val_loss, 5)
            rec["val_tok_acc"] = round(val_acc, 2)
            rec["neutral_kl_nats"] = round(kl_nats, 6)
            improved = (val_loss < best_val_loss) and (kl_nats <= args.max_kl_nats)
            tag = " *BEST*" if improved else ""
            print(
                f"  --> [eval step {step:3d}] val_loss={val_loss:.4f} (base {base_val_loss:.4f}) "
                f"| val_tok_acc={val_acc:.2f}% | neutral_KL={kl_nats:.5f} nats{tag}",
                flush=True,
            )
            if improved:
                best_val_loss = val_loss
                best_step = step
                save_adapter_checkpoint(
                    lm,
                    args.out_dir / "best",
                    {**adapter_meta, "step": step, "val_loss": val_loss, "val_tok_acc": val_acc, "neutral_kl_nats": kl_nats},
                )

        history.append(rec)

    final_val_loss = history[-1].get("val_loss", best_val_loss)
    final_kl = history[-1].get("neutral_kl_nats", 0.0)
    save_adapter_checkpoint(
        lm,
        args.out_dir / "final",
        {**adapter_meta, "step": args.steps, "val_loss": final_val_loss, "neutral_kl_nats": final_kl, "best_step": best_step},
    )
    summary = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "adapter_meta": adapter_meta,
        "base_val_loss": round(base_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "best_step": best_step,
        "final_val_loss": round(final_val_loss, 5),
        "final_neutral_kl_nats": round(final_kl, 6),
        "history": history,
    }
    (args.out_dir / "training_log.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[train_qlora] Done! best_step={best_step} best_val_loss={best_val_loss:.4f} (base {base_val_loss:.4f})")


if __name__ == "__main__":
    main()
