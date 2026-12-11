# Qwen4-35B-A3B Local Trace QLoRA & Selective `oQ8` Hillclimbing Pipeline

End-to-end post-training and evaluation toolkit for `Qwen4-35B-A3B-oQ4e-mtp` on Apple Silicon (Metal 4.0 / MLX).

## Components

1. **`harvest_traces.py`** — Multi-source local engineering trace harvester (`godmode` multi-agent run logs, Claude Code project logs, T3 SQLite `orchestration_v2_projection_turn_items`) + on-policy `<think>` rationalizer + execution-verified on-policy Rejection Fine-Tuning (RFT) rollout builder.
   - Enforces a zero-leakage blocklist against held-out evaluation tasks.
   - Scrubs local home directory paths and credential patterns.
   - Encodes conversations with `Qwen4ChatEncoder` (`reasoning_effort="low"`, `preserve_thinking=False`) and masks `IGNORE_INDEX = -100` on all tokens prior to the verified target assistant turn.

2. **`train_qlora.py`** — 40-layer differentiable MLX QLoRA trainer for `Qwen4-35B-A3B-oQ4e-mtp`.
   - Loads `qwen4_exp` with memory-mapped frozen PLE n-gram embeddings (`mode="mmap"`) and pure-MLX differentiable Gated DeltaNet / Hyper-Connection / QSA paths.
   - Trains LoRA adapters across all 40 decoder layers (`trunk_shared`: 250 modules covering QSA `q/k/v/o_proj`, GDN `in_proj_qkv/z` & `out_proj`, and `mlp.shared_expert.{gate,up,down}_proj`).
   - Tracks validation token NLL/accuracy and a 40-layer neutral-prompt `KL(P_base || P_tuned)` guardrail at every evaluation step.

3. **`merge_oq8.py`** — Zero-double-quantization selective `oQ8` (`bits=8, group_size=64`) overlay merger.
   - Avoids destructive 4-bit re-quantization by exporting ONLY the adapted linear modules as `mode = 2` (`Q8_gs64`) into `model-lora-oq8.safetensors` (~520 MiB) while symlinking untouched base shards zero-copy.
   - Supports instant merge-scale sweeps via `--alpha-mult` without retraining.
   - Runs at native Metal 4.0 `W8A8` INT8 NAX prefill and `qmm_decode` speed in `kiln` with 0 ms adapter overhead.

4. **`eval_checkpoint.py`** — Automated merge, temporary `kiln qwen4 serve` startup (`--kv-mode q8 --spec dflash2`), multi-seed held-out benchmark execution, and cache cleanup.
