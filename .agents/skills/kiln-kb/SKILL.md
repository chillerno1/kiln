---
name: kiln-inference-optimisation
description: Procedure for building and hill-climbing Zig 0.17.1 + Metal 4.0 (NAX) local model engines inside the kiln monorepo on Apple Silicon Unified Memory (UMA).
---

# `kiln` Inference Optimization Playbook

Every engine inside `kiln` (`engines/<family>/`) follows one disciplined engineering loop combining the roofline methodology of `sybil-solutions/inference-optimisation-skill` with the 798-card empirical knowledge base in `kb/upstream/techniques/` and our native Metal 4.0 NAX cards in `kb/metal4-nax/`.

## 1. Pre-Implementation Checklist (Before Writing Kernel Code)

1. **Measure the Host Roofline First (`kiln bench-hw`)**:
   - Read (or create/update) `engines/<family>/THEORY.md` and root `THEORY.md` with measured non-zero streaming copy bandwidth (`GB/s`), BF16/FP16 NAX (`TFLOP/s`), and INT8 NAX (`TOP/s`).
   - Derive exact physical ceilings:
     - **Decode ceiling (`M = 1..4`)**: $\text{active weight + state bytes per token} \div \text{measured copy GB/s}$.
     - **Prefill ceiling (`M \ge 512`)**: $\text{GEMM FLOPs per token} \div (0.75 \times \text{measured NAX TFLOP/s})$.
     - **UMA working-set ceiling**: weights (`mmap` `wrapNoCopy`) + paged/ring KV + recurrent state + scratch $\le$ `recommendedMaxWorkingSetSize` (with random-indexed host tables like Qwen4 PLE kept in CPU-only `mmap` + `MADV_RANDOM`).
2. **Query `kiln kb` & Check `kb/TRAPS.md`**:
   - Run `./zig-out/bin/kiln kb "<mechanism or bottleneck>"` before implementing any non-trivial kernel, quant format, or speculative drafter.
   - Read matching **`[NATIVE-METAL4]`**, **`[TIER-A (1:1)]`**, and **`[TIER-B (MSL/NAX)]`** cards—paying special attention to `[NEGATIVE/REJECTED]` cards and `kb/TRAPS.md`.
   - Ignore **Tier-C** PCIe/NVLink/DDR4-offload/AVX-VNNI/SASS cards unless explicitly studying cross-platform references (`--all`): splitting active MoE experts across CPU+GPU or staging H2D DMA rings is an anti-pattern on Apple Silicon UMA.
3. **Pre-Declare Prediction & Kill Line**:
   - State `binding_resource` (`bandwidth` | `nax_compute` | `launch_latency` | `sram_occupancy`), `predicted_speedup`, and `kill_threshold_speedup` before editing shaders.

## 2. Kernel & Runtime Rules in `kiln`

1. **Static Pipeline Resource Gate (`PipelineInfo.checkGate`)**:
   - Every new Metal kernel must pass `PipelineInfo.checkGate(required_threads, max_sram_bytes)` at load time. Kill any specialization whose register pressure drops `max_threads_per_threadgroup` below the dispatch block size.
2. **Single-Command-Buffer Zero-Malloc Execution**:
   - Encode entire decode steps (including speculative rollback + draft + stitch + target verify + deterministic 2-stage argmax) inside **one** `MTLCommandBuffer` and **one** `MTLComputeCommandEncoder` (`begin(false)` serial or `begin(true)` concurrent + `barrier()`), with `errdefer ctx.discard()`.
3. **Order-Swapped `A-B-B-A` Non-Zero Flush Timing (`core.bench.pairedAbba`)**:
   - Never trust sequential `before -> after` runs (Mac thermal/power drift is 2–8%).
   - Always use `pairedAbba` (`A-B-B-A` / `B-A-A-B` order swap with **non-zero** read-only SLC flush buffers—zero-filled buffers trigger Apple Silicon hardware zero-page compression and fake bandwidth!).
   - Keep a candidate only if `rel_gain > max(1%, 2 * aa_noise_ratio)` and no regression exceeds 3%.

## 3. Mandatory Verification Gates (`verify`)

Every engine must clear five gates before merging or recording verified benchmark runs (e.g. via `--ledger <file>.jsonl`):
1. **Tokenizer & Chat/Tool Protocol Parity**: Bit-exact token IDs against upstream Python reference.
2. **Golden Logit / Latent / Waveform Parity**: Cosine $\ge 0.9997$ (or top-1 + margin match) against reference MLX/PyTorch fixtures.
3. **Lossless `200/200` Speculative Equivalence**: Bit-exact token sequence across `d=0 == d=k == auto` (row-invariant reductions, lowest-index tie-breaking argmax, deferred ping-pong state rollback, and Leviathan `verifyDraftToken`).
4. **Long-Context Needle & Ring-Wrap Parity**: Exact needle retrieval past sliding-window / sparse-indexer boundaries across `BF16` / `Q8` / `Q4` / `K8V4` KV modes and multiple prefill chunk sizes.
5. **Reasoning-Length Overthinking Check** (for quantized reasoning LLMs): Verify `T=0.6..1.0` CoT token length on hard math/code prompts does not inflate $>1.25\times$ vs BF16 reference.
