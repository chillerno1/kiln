# ACE-Music V1 Flash performance notes

The M5 Ultra probe measured 440.33 GB/s for a streaming copy, 38.21 TFLOP/s for BF16 NAX, 76.06 TFLOP/s for FP16 NAX and 161.57 TOP/s for INT8 NAX. The recommended working set was 240 GiB. The copy probe counts both reads and writes. Its rate varies with system load.

The depth-two target visits 32 layers. Summing the tensor sizes once per visit gives 3.662 GB of layer weights per token. The loop projection and restricted tied head bring that to 3.805 GB for music and 4.687 GB for planning. At the measured copy rate these correspond to 8.64 and 10.64 ms. This is a bandwidth estimate for streaming copies. Read-only GEMV can exceed that rate. For large prefill batches the corresponding compute estimate is about 0.128 ms per token at 75% of measured BF16 throughput, excluding attention, recurrence and the output head.

## Measurement

Use the same caption, seed, duration and CoT setting in both arms. Run fresh processes for cold measurements. For resident measurements warm each server once, then require zero tower load on subsequent jobs. Cold process runs can still use the OS file cache. With mapped weights, first access can fall in the score and encode timers. Compare wall times as well as load times.

Use order-swapped paired trials with a 256 MiB nonzero cache flush. Compare the output WAVs byte for byte. For a single window at default settings there are 16 velocity evaluations. Subtract text encoding and window preparation from the resident sample timer before dividing by 16. Music throughput includes prefix processing, and decoder throughput includes chunk overlap.

## Implementation constraints

- Keep the file mappings alive until Metal releases the corresponding buffers. Use the tensor offsets in the validated header. Fuse only adjacent pairs for a single input row. Other shapes and layouts use independent projections.
- The window repetition penalty only decreases logits. A group of finite logits below the current heap minimum cannot enter the top k. Keep equal scores eligible for the token ID tie break.
- Parallel loop initialization preserves both halves of the original Threefry counter space and both BF16 rounding steps.
- Each GDN SIMD group owns two independent value rows. Their FP32 dot products retain the same reduction order.
- `model.proj_out.weight` comes from a 1×1 `ConvTranspose1d` (`[in, out, 1]`), so it is transposed once into `[out, in]` at DiT load time before NAX `B^T` GEMM dispatch.
- The decoder rounds the convolution output to FP16 before applying Snake or adding the shortcut. Grouped transposed convolutions write disjoint output phases directly.

## Hill-climb architecture (Metal 4.0 + Q8_0 + DSpark)

Local inference latency is dominated by four bottlenecks across full-song (`210 s`, ~5,250 music tokens) requests: autoregressive looped-LM weight bandwidth (`3.81–4.69 GB` per BF16 token), long-context single-row GQA-4 attention starvation (`8` query heads occupying `8` of `64` GPU cores at `4,000–7,000` KV tokens), multi-kernel BF16 NAX launch and intermediate traffic in the 2.0B DiT backbone, and redundant multi-window overlap decoding in the 48 kHz stereo vocoder.

1. **Q8_0 Looped LM + 5-Layer `Qwen3DSparkModel` Speculative Decoding (`1` Command Buffer / Round)**:
   - Target LM projection matrices, `loop_proj`, and `lm_head` are packed once at load time in parallel across CPU cores (`@Vector(16, f32)` SIMD) into 32-element Q8_0 (`int8` quants + `f16` scales), halving per-visit weight traffic (`~2.02 GB` across 32 visits, `M=7` cosine similarity `0.9999981` vs BF16). Prefill batches (`M >= 32`) decompress on-GPU into a reusable `f16` tile buffer and dispatch through the 76 TFLOP/s FP16 NAX `matmul2d` pipeline; verify batches (`M in 1..8`) use register-tiled SIMD Q8 GEMV/GEMM with fused `QKV`, `QKV+Z`, and single-loop `gate+up+SwiGLU`.
   - The 5-layer bidirectional `Qwen3DSparkModel` drafter (`drafter/`) shares the target's BF16 `embed_tokens` and Q8_0 `lm_head` without duplicating the 2.15 GiB vocabulary tables (`~439 MiB` unique Q8 drafter + Markov footprint). Target residual taps at visits `[1, 6, 23, 26, 29]` are captured on-GPU (`am_ace_tap_copy_bf16`) and projected via `drafter.fc` into persistent drafter context KV slots.
   - Each speculative round (`K = 7` for `plan`/`abc`, `K = 4` for `music`) encodes the entire pipeline into **one `MTLCommandBuffer`**: `<0.04 ms` zero-recompute GDN/conv state commit (`am_ace_gdn_commit_verify`) from the previous round's `[32, 8, ...]` history ring, drafter tap append, 5-layer drafter block forward, chained GPU Q8 Markov transitions (`markov_w2 @ markov_w1[prev]`) + 2-stage GPU penalized Top-K/Top-P proposal sampling (`am_ace_topk_stage1/2` writing `[anchor, d_0..d_{K-1}]` directly into `target_scratch.ids`), 32-visit target verification (`am_ace_gdn_scan_verify_bf16`), and target Top-K extraction.
   - Host FP64 rejection sampling (`min(1, p(d_j) / q(d_j))` with residual draw from `norm(max(0, p - q))`) preserves the exact target token distribution while reusing the prefix KV, GDN, and drafter tap caches across `plan -> abc -> music`.
2. **GQA-4 Split-KV Flash-Decoding (`am_ace_sdpa_gqa_split_bf16` + `am_ace_sdpa_gqa_reduce_bf16`)**:
   - Partitions long causal KV caches (`kv_len >= 256`, `n_tokens <= 8`) across up to `32` KV splits (`256` threadgroups across all 64 GPU cores) with online log-sum-exp reduction (`max_err = 9.54e-7`), keeping music generation flat at **`405–417 tok/s`** from `5 s` through `210 s` instead of degrading to `99.5 tok/s` at long context.
3. **Zero-Copy Metal 4.0 NAX FlashAttention-2 & Fused BF16 DiT Projections**:
   - Replaces per-head scalar SDPA in prefill and DiT (`n_tokens >= 16`, `head_dim = 256`) with `matmul2d` cooperative-tensor FlashAttention-2 (`am_ace_flash_attn_nax_bf16`, `max_err <= 4.88e-4`).
   - Fuses `Step = 128` zero-copy BF16 NAX `gate+up+SwiGLU` (`am_ace_gemm_bf16_swiglu_2048/1024`, zero-ULP identical to unfused BF16), `Q+K+V` (`am_ace_bf16_qkv_nax_2048`), GDN `QKV+Z` (`am_ace_bf16_qkv_z_nax_2048`), and skinny GDN `in_proj_a + in_proj_b -> FP32` (`am_ace_bf16_ab_f32`).
4. **Single-Pass Continuous Multi-Window Vocoder + 16-Column `output_conv7x7_f32`**:
   - Decodes arbitrary-length latents in one continuous pass without redundant 256-frame sliding-window re-decoding or intermediate host buffer copies, and tiles `am_ace_output_conv7x7_f32` across 16 time frames per threadgroup in shared `half4` memory (`5.1×` fewer feature-map reads, identical 5-decimal reference samples).

## Measured results

All paired M5 Ultra measurements below use seed `42`, default 15-step APG DiT sampling (`16` NFEs/window), and prompt `"Warm city-pop synth groove with crisp drums and bright electric piano, 112 BPM"`.

| Workload | Baseline (s) | Hill-climbed (s) | Speedup | Music tok/s | DiT ms/NFE | Decoder × RT | Realtime × |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5 s` `cot=off` (cold) | 3.98 | **3.02** | **1.32×** | — | — | — | 1.65× |
| `5 s` `cot=off` (warm) | 2.76 | **1.33** | **2.08×** | 373 | 18.9 | 64.1× | 3.76× |
| `10 s` `cot=off` (warm) | 5.03 | **1.71** | **2.94×** | 410 | 24.3 | 45.1× | 5.84× |
| `10 s` `cot=full` (warm) | 16.94 | **4.29** | **3.95×** | 361 | 23.5 | 45.4× | 2.33× |
| `30 s` `cot=off` (warm) | 7.57 | **3.70** | **2.05×** | 406 | 49.0 | 52.4× | 8.10× |
| `30 s` `cot=full` (warm) | 12.41 | **4.78** | **2.60×** | 405 | 47.9 | 52.4× | 6.28× |
| `210 s` `cot=off` (warm) | — | **25.06** | — | 417 | 49.4 | 53.3× | **8.37×** |
| `210 s` `cot=full` (warm) | 88.55 | **28.19** | **3.14×** | 411 | 48.2 | 53.7× | **7.42×** |

On the default `210 s` (`3.5`-minute) `cot=full` song workload, `plan + abc` dropped from `19.86 s` to **`3.76 s`** (`5.28×`), `music` token generation dropped from `52.74 s` (`99.5 tok/s`) to **`12.71 s`** (`411 tok/s`, `4.15×`), 10-window DiT flow matching dropped from `10.01 s` to **`7.81 s`** (`1.28×`), and 48 kHz stereo decoding dropped from `5.92 s` to **`3.89 s`** (`1.52×`).

An offline BF16 probe splitting the DiT input into dynamic and static projections changed 14,830 of 32,768 values before the backbone, and packing DiT weights into FP16 with FP32 NAX accumulation ran on the same compute pipe while adding `2.75 GiB` of memory; both were rejected in favor of zero-copy fused BF16 NAX kernels.
