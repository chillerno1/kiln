# `kiln` — Hardware Roofline & Metal 4.0 (NAX) Engineering Notes

All rooflines and memory budgets in `kiln` are derived from live hardware measurements (`./zig-out/bin/kiln bench-hw`) using **non-zero pseudo-random buffers** (`core.bench.fillNonZeroPattern`) so Apple Silicon hardware zero-page compression cannot inflate synthetic bandwidth or compute figures.

---

## 1. Uncompressed Hardware Baseline (Apple M5 Ultra, 64-Core GPU)

| Probe (`shaders/include/kiln_roofline.h`) | Measured (`ReleaseFast`) | Notes |
|---|---:|---|
| **Unified-Memory Working Set** | **`240.00 GiB`** (`180 GiB` max single `MTLBuffer`) | `256 GiB` physical unified RAM |
| **Non-Zero Streaming Copy (`uint4`)** | **`882.5 GB/s`** *(up to 1,058 GB/s large window)* | `256 MiB -> 256 MiB` (`512 MiB` uncompressed R+W) |
| **Dense FP16 NAX (`4096³` `matmul2d`)** | **`75.35 TFLOP/s`** | Non-zero IEEE FP16 inputs, FP32 accumulate |
| **Dense BF16 NAX (`4096³` `matmul2d`)** | **`49.35–57.3 TFLOP/s`** *(97.5 zero-page)* | Real-weight sustained vs zero-compressed ceiling |
| **Dense INT8 NAX (`4096³` `matmul2d`)** | **`157.89–164.5 TOP/s`** | `int8_t × int8_t -> int32_t` cooperative tensor |
| **Dense FP32 `matmul2d` (`kiln_gemm_f32_nax`)** | **`18.3+ TFLOP/s`** | `22.8×` faster than hand-tiled `simdgroup_float8x8` (`0.80 TFLOP/s`) |

---

## 2. Why Static Single-CB Engines Outperform Generic Graph Runtimes

Dynamic op-by-op tensor frameworks pay per-operator host dispatch overhead, repeated `MTLComputeCommandEncoder` transitions, shape-padding allocations, and unfused HBM round-trips. `kiln` eliminates all four while sharing ~80% of the surrounding systems stack:

1. **Single-Command-Buffer Speculative & Recurrent Loops:**
   - Entire decode cycles—**deferred ping-pong state rollback (`1–3` dispatches) + multi-token draft (`MTP` / `DFlash2` / `DSpark`) + on-GPU token stitch + all target layers + deterministic 2-stage 64-bit argmax**—execute inside **one** `MTLCommandBuffer` and **one** `MTLComputeCommandEncoder` (`zero-malloc=on`).
2. **Zero-Copy Page-Aligned `mmap` + Access-Aware `madvise`:**
   - Pre-packed `.weights` / `.kiln` (`KILNW001`) containers align tensor payloads to `16,384`-byte Apple Silicon pages for `newBufferWithBytesNoCopy` (`<320 ms` warm startup on `15–20 GiB` trunks).
   - Hash-indexed host tables (such as Qwen4's `20.48B`-parameter / `11.92 GiB` PLE n-gram shards) stay in **CPU-only `mmap` with `MADV_RANDOM`** (`0 GiB` wired GPU VRAM, zero 128 KiB page-fault readahead amplification).
3. **Factored Affine `xsum` NAX & Split-Plane `Q8_0` GEMV:**
   - Group-quantized affine weights (`oQ4e` `Q4`/`Q6`/`Q8`, `NVFP4`) hoist per-group activation sums `[M, K/gs]` once per layer so double-buffered `Ws[2]` threadgroup tiles feed `mpp::tensor_ops::matmul2d` directly without inner-loop zero-point FMA stalls.
   - GGUF `Q8_0` weights repack 34-byte blocks once on upload into 64B-aligned split `int8` + `fp16` planes, reaching **`882–1,082 GB/s`** isolated decode GEMV bandwidth across multi-branch CFG rows.
4. **Hybrid Recurrent + Sparse/Sliding KV Memory Scaling:**
   - **`Qwen4-35B-A3B`:** `30` Gated DeltaNet layers use fixed `60 MiB/seq` FP32 state (constant at any context length), while only `10` QSA layers allocate paged KV (`6.25 KiB/tok` in `Q4`, `10.63 KiB/tok` in `Q8`), fitting `131K` context + trunk in **`20.41 GiB`** total GPU VRAM.
   - **`inkling-2-mini`:** `40` of `48` looped visits use bounded `4,096`-slot sliding rings (`0.18 GiB` in `Q4`), and only `8` full causal visits scale with context (`9.00 GiB` at `1,048,576` tokens in `Q4`), fitting **`1M` context + model + DSpark in `24.32 GiB`**.
   - **Audio & Music (`SA3`, `YuE2`, `ACE-Music-V1-Flash`):** Step-invariant cross-attention KV and conditioning are hoisted once per generation (`-87.5%` cross-KV GEMMs), `17×51` differential SWA indexes contiguous memory zero-copy in strict FP32/TF32 (`104×` realtime at `120s`), `YuE2` retains AR + Flow + SnakeBeta VAE warm (`6.70 GiB` in `Q8_0`), and `ACE-Music-V1-Flash` combines a `Q8_0` 32-visit looped Qwen3.5 LM, 5-layer DSpark drafter, split-KV GQA-4 attention, fused BF16 NAX DiT, and a single-pass ConvNeXt vocoder (`28.19 s` / `7.42×` RT for a `210 s` `cot=full` song; see [`engines/audio/THEORY.md`](./engines/audio/THEORY.md)).
   - **Typed Decisions (`jev` & `clef`) and Speech (`speech`):** Single-pass decision engines evaluate structured schemas without autoregressive decoding (`6.58 ms` on `jevos-v4` with prefix state snapshots; `64.7–122.6 ms` on `clef-flash`), while `engines/speech` couples zero-copy `AVAssetReader` demux with a fused in-SRAM STFT+Mel kernel (`32.3×` faster than unfused), hoisted-`Q` NAX FlashAttention-2, and `W8A8` INT8 NAX encoders (see [`engines/speech/THEORY.md`](./engines/speech/THEORY.md)).
