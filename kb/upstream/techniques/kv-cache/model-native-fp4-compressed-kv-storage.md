---
id: model-native-fp4-compressed-kv-storage
name: Exact packed FP4 storage of model-native compressed KV rows and indexer keys
category: kv-cache
secondary_categories:
  - model-specific
  - quant-weights
  - numerics
summary: When the model itself rounds its compressed KV rows and indexer keys to FP4
  (DeepSeek-V4.1's sparse MQA), store the FP4 codes and their scales directly, next to a small FP8
  sliding window, which is lossless relative to the reference and costs about 0.9 KB per token
  instead of 3.2 KB in bf16.
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
  - MI325X (gfx942)
hardware_features:
  - FP8 MFMA k=32 on CDNA3 (FP4 -> FP8 exact upconvert)
  - fp16 tensor cores (mma) for FP4-decoded tiles
model_features:
  - MQA sparse attention with 128-token window + top-512 compressed rows
  - compressed KV rounded to FP4 with E4M3 scale per 16
  - indexer keys FP4 with E8M0 scale per 32
  - compressed KV produced by 4 source layers and reused by later layers
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - cross-layer-kv-source-layers
  - sparse-indexer-tensor-core-scoring
  - e2m1-to-e4m3-exact-upconvert
  - nvfp4-qat-matched-kv-cache
  - slots-vs-context-capacity-trade
  - longest-common-token-prefix-reuse
  - fused-qk-norm-rope-kv-store
  - compressed-window-kv-speculative-rewind
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: KV 890 B/token, 117 MB at 128K; MI325X single session 111.8 tok/s at 256K; 0.23 GB per
      session at 256K vs 0.85 GB bf16
  - project: volta
    status: default
    date: 2026-10-22
    result: 3.2 -> ~0.9 KB/token/session (0.12 GB at 128K, 0.23 GB at 256K); KL 0.1287 vs 0.1273 bf16
      (run-to-run spread); enabled 16 sessions of 128K or 8 of 256K on 8x V100
lineage:
  origin: DeepSeek's V4.1 architecture and reference model.py, which round compressed KV and indexer
    keys to FP4. DeepSeek's DeepInfer also stores main KV as FP4 per-16 E4M3 and the indexer as
    MXFP4. Storing the codes exactly in our engines is the project's projects' work.
  credit:
    - DeepSeek
    - the project team
    - Claude (dsx and Volta sessions)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py
---

## What it does

DeepSeek-V4.1-Flash attends with MQA over two sources: a 128-token sliding window of recent keys/values and up to 512
compressed rows chosen by a sparse indexer from a pooled ("compressed") history. The reference implementation does not
keep that history in full precision. It rounds each compressed KV row to FP4 with an E4M3 scale per 16 values, and each
indexer key to FP4 with an E8M0 (power-of-two) scale per 32 values, before attention ever reads them.

So an engine that stores those rows in bf16 spends 3.5x the bytes on information the model has already thrown away.
Storing the FP4 codes and scales directly is exact (bit-identical to the reference's dequantized values), and it makes
KV small enough that long agent contexts and many sessions cost almost no memory: about 0.9 KB per token per session,
890 B in dsx's accounting, so 128K tokens take ~117-120 MB.

## How it works

**Layout (Volta `vstore_fp4_rows`).** A compressed KV row is stored as packed nibbles plus one E4M3 scale per 16
values: 288 bytes per row in total instead of 1,024 in bf16 (dsx's AMD notes describe the same row as 256 B of codes
plus E4M3 scales). An indexer key row of 128 values is
64 bytes of nibbles plus 4 E8M0 scales, 68 bytes instead of 256. The kernel takes the float rows the compressor
produced, the destination row index per row, and writes codes and scales into the pool, applying the same rounding the
reference applies, so storing is not an extra quantization step.

**Readers.** Attention and the indexer decode FP4 on the fly.

- Volta (V100): `vattn_mma` / `vattn2` decode FP4 rows into the fp16 shared-memory tile that feeds the tensor-core
  attention; `vindexer_score4` / `vindexer_mma` read FP4 keys directly.
- dsx AMD runner (MI325X): the indexer runs on FP8 MFMA over FP4 keys. FP4 to FP8 E4M3 is an exact upconvert, and the
  32-wide E8M0 scale block matches the FP8 MFMA k of 32, so one scale multiplies one MFMA's partial sum.
- dsx NVIDIA runner: KV norm + RoPE + FP8 quantize + store are one fused decode kernel; the attention merge, inverse
  RoPE and the reference's "fake FP8" activation rounding are one launch (`sparse_attn_merge_rf`).

**Only the source layers store anything.** In V4.1 only 4 layers produce compressed KV; the other compressed-attention
layers read a source layer's rows ([cross-layer-kv-source-layers](<./cross-layer-kv-source-layers.md>)). Only those 4 layers' compressed rows and indexer keys grow with
context, which is where the ~0.9 KB/token comes from; the window is a fixed cost per session.

**Repacking single-sequence state into FP4 slots (dsx AMD `pack_fp4_rows`).** The AMD runner prefills a prompt
through the single-sequence path, whose caches hold bf16 rows whose values are already FP4 times a scale, and then
moves them into a batched slot's packed FP4 rows (`load_slot`). The values are exact FP4 multiples, but the original
scale is not stored, so the kernel (one thread per group of G values) searches for any scale that represents every
value of the group exactly: it tries amax / {6, 4, 3, 2, 1.5, 1, 0.5} in the scale's format (E4M3 for compressed rows,
E8M0 for indexer keys), keeps the first that round-trips, and counts groups with no exact scale in `*bad`.
`unpack_fp4_rows` is the inverse, and `ring_remap` moves window rows between the lane ring (row = pos % WIN) and the
slot ring (row = pos % SRING).

**Toggle.** Volta keeps the old path behind `VOLTA_KV=bf16` for A/B checks.

## Why it fits the hardware and the model

It only works because the model was built this way: the FP4 rounding is part of the model definition, not an engine
approximation. On a model whose reference keeps bf16 KV, the same layout would be lossy and would need its own quality
gate (see [nvfp4-qat-matched-kv-cache](<./nvfp4-qat-matched-kv-cache.md>) for the QAT-trained case in Qwen4).

The payoff depends on attention cost staying flat with context. Per token, attention reads the window plus top-512
rows regardless of history length, so the only context-proportional cost is memory and the indexer scan. That is why
dsx's MI325X runner decodes one session at 111.8 tok/s at 256K, and why on Volta the memory saved goes straight into
more or longer sessions ([slots-vs-context-capacity-trade](<./slots-vs-context-capacity-trade.md>)). The indexer is the exception: it scores every earlier
compressed key, so FP4 keys also cut the dominant long-prefill read, and tensor-core scoring
([sparse-indexer-tensor-core-scoring](<../attention-kernels/sparse-indexer-tensor-core-scoring.md>)) matters more than the storage format there.

## Results

| Project | Conditions | Result |
|---|---|---|
| Volta | 8x V100-SXM2-32GB, KL harness | ~0.9 KB/token instead of 3.2 KB; 0.12 GB per 128K session, 0.23 GB per 256K session; KL 0.1287 (FP4) vs 0.1273 (bf16), within run-to-run spread |
| Volta | capacity | made `--slots 2 --ctx 131072` (16 sessions of 128K) and `--slots 1 --ctx 262144` (8 of 256K) fit |
| dsx | RTX 3090, NVIDIA runner | 890 B/token, 117 MB at 128K; long context barely slows decode |
| dsx | MI325X, AMD runner | 0.23 GB per session at 256K (bf16: 0.85 GB); 1 session at 256K 8.95 ms/token (111.8 tok/s); batched ~0.058 GB of KV traffic per session per step |
| dsx | MI325X, as stated in the dsx-quant harvest record | decode 110-114 tok/s, flat from 4K to 256K context |

Indexer cost is what grows: on Volta at 40K context the indexer took 99 ms of a 294 ms prefill step (64 tokens per
GPU) before moving to tensor cores (`vindexer_mma`, 5.7x faster). dsx's prefill slows at 128K (1,160 vs 1,640 tok/s,
per the harvest record) for the same reason.

## Tradeoffs and pitfalls

- The format is exact only relative to the reference. Verify by KL against the bf16 path, as Volta did; a difference
  beyond run-to-run spread means the rounding (scale choice, tie handling) differs from `model.py`.
- dsx issue #4: the prefill indexer's `topk_scratch` was sized for one row (the decode case) but prefill passes 256
  rows. Once a row sees more than 16,384 compressed positions, multi-level top-k writes megabytes past the ~0.3 MB
  buffer (Xid 13 on an RTX 5090). Long-context support needs scratch sized for prefill rows, not only the KV pool.
- A lossless repack check is also a bounds check. On the MI325X (rental 6, 2026-10-23) all four batch sweeps failed in
  `load_slot` with "pack_fp4_rows: 144 groups without an exact FP4 scale": `load_slot` packed pos/ratio + 1 rows, one
  past what prefill writes, and earlier profiling runs had left random values there. The fix packs pos/ratio rows and
  skips empty packs. Failing loudly on a non-representable group caught the off-by-one that a lossy repack would have
  hidden.
- Keep a bf16 escape hatch (`VOLTA_KV=bf16`) for debugging attention numerics.
- The window is still FP8 per 32 values and must be stored separately; only the compressed history is FP4.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/deepinfer>) — [Citation 1](<https://github.com/deepseek-ai/DeepInfer>), [Citation 2](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [deepseek-ai/DeepSeek-V4.1-Flash-1017](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>) — [Citation 1](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>), [Citation 2](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py>)

## Related techniques

- [Store compressed KV only at the model's KV-source layers](<./cross-layer-kv-source-layers.md>)
- [Sparse-attention indexer scoring on tensor cores](<../attention-kernels/sparse-indexer-tensor-core-scoring.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<../quant-weights/e2m1-to-e4m3-exact-upconvert.md>)
- [NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT](<./nvfp4-qat-matched-kv-cache.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<./slots-vs-context-capacity-trade.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<../launch-fusion/fused-qk-norm-rope-kv-store.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)

<!-- END GENERATED REFERENCES -->
