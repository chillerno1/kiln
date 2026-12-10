---
id: factored-affine-w4a8-int8-nax-prefill
name: Zero-copy hybrid W4A8/W6A8/W8A8 INT8 Metal 4.0 NAX prefill and quantized/sparse GQA8 NAX FlashAttention
category: metal4-nax
secondary_categories:
  - quant-weights
  - attention
  - moe
summary: "Accelerate cold prefill (M > 64) by 2.85x on existing oQ4e checkpoints with zero extra weight RAM and untouched BF16 speculative decode: quantize Layer 1..39 activations on-the-fly to gs=64 INT8 with exact algebraic bias cancellation, unpack Q4/Q6/Q8 weights into 10 KiB 3x-occupancy Ws[2] INT8 tiles for mpp::tensor_ops::matmul2d INT8xINT8->INT32, and keep Q8/Q4 KV and pos>=2048 8:1 GQA sparse QSA on Metal 4.0 NAX matrix cores."
hardware:
  - Apple M5 Ultra (64 GPU cores, 256 GiB unified memory, Metal 4.0)
hardware_features:
  - mpp::tensor_ops::matmul2d (int8_t x int8_t -> int32_t and bfloat FlashAttention)
  - 10.0 KiB threadgroup SRAM tiling (3x threadgroup occupancy within 32 KiB per GPU core)
model_features:
  - MLX oQ4e affine group quantization (Q4/Q6/Q8, gs=64/128)
  - Hybrid GDN + Paged QSA (top-512 compressed block sparse attention past 2,048 tokens) + 256-expert MoE
models:
  - Qwen4-35B-A3B-oQ4e-mtp
bottleneck: compute
projects:
  - project: kiln
    status: default
    date: 2026-12-10
    result: "Lifted Qwen4-35B-A3B-oQ4e Q8-KV serving prefill from 2,955.7 to 8,429.8 tok/s at 2K (2.85x) and from 2,745.3 to 7,859.0 tok/s at 4K (2.86x; 8,973.5 tok/s at 2K and 8,161.5 tok/s at 4K with BF16 KV) with 0 GiB extra weight RAM and 200/200 lossless speculative decode preserved"
---

## What it does

1. **Zero-Copy Hybrid `W4A8` / `W6A8` / `W8A8` `INT8` NAX Prefill (`M > 64`, Layers `1..39`):**
   - Keeps the single `19.57 GiB` zero-copy `oQ4e` weight trunk untouched (`394.6 tok/s` `C=1` DFlash2 decode and `M <= 64` verify steps remain `100%` `BF16`, while Layer `0` and `ple_gpu` stay `BF16` to avoid the `~35x` Layer-1 PLE signed-sqrt gate noise amplification).
   - Quantizes normalized activations dynamically per `gs = 64` group (`q4_act_quant_i8_gs64`) into `int8_t` plus `float2(x_sc, x_sum)` where `x_sum = x_sc * float(sum_k q_k)` is computed from the **quantized** integers rather than raw `BF16` inputs.
   - Unpacks unsigned affine codes directly into `int8_t` threadgroup tiles `Ws[2]` (`u8 ^ 0x80808080u` for `Q8` with shifted bias `b' = b + 128*s`, `(u6 - 32)` for `Q6` with `b' = b + 32*s`, and `u4 in [0..15]` directly as positive `int8_t` for `Q4` MoE `W13`/`W2`), guaranteeing exact algebraic shift cancellation:
     $$(s_x s_w)\sum_{k=0}^{63} q_{x,k}(u_{w,k} - c) + (b_w + c s_w)\Big(s_x \sum_{k=0}^{63} q_{x,k}\Big) \equiv (s_x s_w)\sum_{k=0}^{63} q_{x,k} u_{w,k} + b_w\Big(s_x \sum_{k=0}^{63} q_{x,k}\Big).$$

2. **`3x` Threadgroup Occupancy (`10.0 KiB` SRAM) & Hoisted Cooperative Coordinates:**
   - Sizing `q4_qmm_i8_nax_64` at `BM = 64, BN = 64, BK = 64` (`10.0 KiB` total SRAM vs `19.0 KiB` at `BN = 128`) fits **3 concurrent threadgroups (`12` simdgroups) per `32 KiB` Apple M5 Ultra GPU core**, hiding `threadgroup_barrier` and DRAM prefetch latency (`+10%` higher sustained `TOP/s`).
   - Hoisting `cTmp.get_multidimensional_index(0)` outside the K-loop eliminates `32` per-step coordinate intrinsics and unlocks vectorized `float4` SRAM scale/bias loads.

3. **Quantized-KV & 8:1 GQA Sparse Metal 4.0 NAX FlashAttention (`prefill_chunk = 4096`):**
   - `q4_qsa_attn_nax_prefill_qkv` unpacks `Q8` / `Q4` paged KV tiles once per `32`-token step into `s_KV[32 * 256]`, eliminating the `15.7x` scalar fallback penalty on `Q8` KV (`134.9 ms -> 24.0 ms` at `2K`).
   - Single `4,096`-token prefill chunks split `[0 .. dense_M)` onto causal NAX FlashAttention and `[dense_M .. M)` (`pos >= 2,048`) onto `q4_qsa_attn_nax_sparse_gqa8`, where each threadgroup serves all `8` GQA query heads of a token across `8` selected 4-token blocks (`BKV = 32`) on NAX matrix cores (`335.3 ms -> 95.3 ms` sparse `QSAatn`, `3.52x` faster).
