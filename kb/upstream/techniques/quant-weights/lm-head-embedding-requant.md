---
id: lm-head-embedding-requant
name: Output head and embedding requantization at load
category: quant-weights
secondary_categories:
  - offload-memory
  - serving-system
summary: Large-vocabulary models with untied embeddings carry two big 16-bit matrices that published
  low-bit quants leave alone; requantize the lm_head to int8 (or 6/4-bit) with small group scales
  and either quantize embed_tokens with a dequant-on-gather kernel or read its rows from a
  host-mapped file, giving the freed VRAM to the KV cache.
hardware:
  - RTX 5090 (sm_120, 32 GiB)
  - RTX 3090 (sm_86, 24 GB)
hardware_features:
  - host-mapped (mmap) memory
  - int8 activations x int8/6/4-bit weights in a CUDA-core head GEMV
  - vLLM dequant-on-gather embedding kernel
model_features:
  - untied embeddings
  - large vocabulary (Nanbeige4.3 166, 912 rows x 7, 168; Qwen3.8-27B 248, 320)
models:
  - Nanbeige4.3-33B
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: VRAM capacity
related:
  - token-embedding-in-host-ram-uva
  - screened-lm-head-exact-argmax
  - free-dead-weight-copies-to-grow-kv-pool
  - sensitivity-tiered-mixed-precision-plan
  - pinned-staging-for-per-token-h2d-inputs
  - quantized-draft-model
  - coarse-block-int8-activation-quant
projects:
  - project: dsx
    status: default
    date: 2026-10-26
    result: "RTX 5090: 4-bit head + host embeddings fit 256K context with a 3-bit KV cache and a 2K BF16
      recent window in 32 GiB; 8-bit head alone saves ~1.1 GiB with unchanged isolated quality"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "RTX 3090, 64 concurrent, 128 in / 512 out: 370 -> 516 tok/s e2e (2.6 GB of KV pages back);
      GPTQ-int4 lm_head single-stream 107 / 109 -> 109 / 112 tok/s"
lineage:
  origin: Common practice. The Nanbeige runtime head quantization and host embedding gather were
    written in dsx by a Codex agent for the project team (2026-10-25). The int8 g128 requant of both
    matrices plus the two-line vLLM embedding patch come from HyperQwen by syv-ai (Mads Henrichsen
    and contributors), which the project team forked and ran on the test machine.
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM (CompressedTensorsEmbeddingWNA16Int)
    - dsx Nanbeige Codex agent
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Published W4A16 and EXL3 quants usually leave `lm_head` and `embed_tokens` in BF16. With a tied, small vocabulary that
does not matter, but Nanbeige4.3-33B (166,912 x 7,168) and Qwen3.8-27B (248,320 rows, about 2.5 GB per matrix) have
untied embeddings, so the two matrices together are 4.8-5 GB on a 24-32 GB card. That memory is better spent on KV
cache pages or on recurrent state, which bound context length and concurrency.

Two moves recover it. The output head, read once per decode step, is requantized to int8 (or 6- or 4-bit) with small
group scales; this also cuts the bytes the head GEMV reads. The embedding table, of which only one row per token is
read, is either quantized with a kernel that dequantizes on gather, or left in host memory and read row by row.

## How it works

**dsx, Nanbeige4.3 on an RTX 5090** (`--head-bits`, `--host-embed`): the pack stores the head in BF16. At load the
BF16 head is uploaded and quantized on the GPU by `nb_quant_head{,6,4}`: one warp per 64-weight group, warp-max of
|w|, BF16 scale `d = amax / 127` (8-bit), `/31` (6-bit, stored offset by 32, four codes in 3 bytes) or `/7` (4-bit,
offset by 8, two per byte), round-to-nearest with clamp. `nb_head_int` then runs the head GEMV on int8 activations
with their own scales against the unpacked integer weights, one warp per row, applying the BF16 group scale per 64.
`--head-bits 0` keeps the 16-bit head. With `--host-embed` the embedding table is never uploaded; each step the host
reads the exact BF16 rows for the new tokens from the mmapped model file and uploads only those rows. The VRAM
accounting in `nanbeige.rs` subtracts `1196425216 * head_bits / 8 + 37388288` bytes for the head (codes plus scales)
and the whole 2,392,850,432-byte table when embeddings live on the host. Weights are also pooled into one 256-byte
aligned arena (`WeightArena`) to cut per-allocation overhead.

**HyperQwen, Qwen3.8-27B on an RTX 3090**: `prepare/quant_lm_head.py` and `prepare/quant_embed.py` rewrite both
tensors in the checkpoint to int8, group-128, symmetric, in compressed-tensors pack-quantized format, in place
(shard, then config.json, then the safetensors index last, each through a temp file and rename, so a killed run
resumes cleanly). vLLM already has a dequant-on-gather embedding kernel (`CompressedTensorsEmbeddingWNA16Int`), but
the qwen3_5 model code never passes `quant_config` to `VocabParallelEmbedding`. `patches/qwen3_5-embed-quant.patch`
adds two lines to the main model and two to the MTP draft module. A later variant calibrates a GPTQ-int4 lm_head.

## Why it fits the hardware and the model

The head is one of the largest matrices read every decode step, so at batch 1 it is a bandwidth cost as well as a
capacity cost, and int8 halves its read. Logit quality is tolerant: the round trip error of int8 g128 is 0.56-0.64%
(Frobenius), and q4x measured a Q8_0 head on Qwen4-35B-A3B at 0.00001 KL against BF16 (`quant/PARETO_REPORT.md`).
Embeddings are a gather of a few rows per step, so either dequant-on-gather or a host read costs almost nothing; the
host path makes the table free in VRAM at the price of a small per-step upload. On hybrid models such as Qwen3.8-27B
(48 of 64 layers Gated DeltaNet) the freed memory turns into more resident requests, not only longer context.

## Results

**dsx Nanbeige4.3-33B, RTX 5090 (32 GiB), i7-13700 + 128 GiB DDR5:**

| Configuration | Result |
|---|---|
| `--ctx 262144 --kv-bits 3 --host-embed --head-bits 4` (default) | 256K context fits; 3-bit KV ~10.16 GiB plus a BF16 recent window |
| 8-bit head | saves ~1.1 GiB; isolated quality test essentially unchanged on the sample; with weight pooling, enough room for the 2K BF16 recent cache |
| smaller head together with the new cache | ppl 10.60 vs 10.30 for the original cache/head baseline (several changes at once, not isolated) |

The 4-bit head saves about 1.8 GB against BF16 (2.39 GB -> 0.60 GB + 37 MB of scales). The receipts do not isolate
the 4-bit head's KL; the records only say it adds measurable KL against source logits.

**HyperQwen Qwen3.8-27B, RTX 3090, `vllm bench serve` random, cumulative steps** (from `docs/optimizations.md`):

| Step | e2e output tok/s | Note |
|---|---:|---|
| W4A16 AutoRound body as published + FP8 KV | 370 | measured at 48 concurrent, 256 in / 256 out |
| + lm_head / embed_tokens int8 | 516 | 64 concurrent, 128 / 512; 2.6 GB of cache pages back, ~585 steady-state decode, 37 requests resident |
| single stream, + GPTQ-int4 lm_head (calibrated) | 109 / 112 (from 107 / 109) | per-prompt pair, MTP drafting on |

The 370 baseline row was taken at a different concurrency and length than the 516 row, so the two numbers are not a
clean A/B. `quant_lm_head.py` alone is documented as "+12% aggregate throughput".

## Tradeoffs and pitfalls

- **Load-time quantization needs the BF16 head on the GPU first.** dsx uploads the BF16 head and quantizes it there,
  so load briefly needs its 2.4 GB on top of everything else.
- **Every token's logits depend on the head.** Measure KL against unquantized logits before going below 8 bits; the
  4-bit head was accepted on ppl together with other changes, not alone.
- **Model code may ignore the quantized table.** vLLM's qwen3_5 code dropped `quant_config` for the embedding; without
  the second hunk, single-user (MTP) mode crashes on load with `no parameter named 'embed_tokens.weight_packed' in
  Qwen3_5MultiTokenPredictor`. The patch must be reapplied after vLLM upgrades.
- **Rewrite checkpoints atomically.** HyperQwen writes the index last because its prepare step decides state from the
  index alone; a killed run otherwise leaves a half-rewritten checkpoint (#195), and it validates the config schema
  before touching any shard (#241).
- Host embeddings move a page-cache read and an H2D copy onto every step; keep the rows in pinned staging.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Token embedding table in pinned host RAM read via UVA / zero-copy](<../offload-memory/token-embedding-in-host-ram-uva.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<../quant-calibration/sensitivity-tiered-mixed-precision-plan.md>)
- [Pinned staging buffers for per-token host-to-device inputs](<../offload-memory/pinned-staging-for-per-token-h2d-inputs.md>)
- [Quantizing the draft model (INT8, INT4 and codebook drafters)](<./quantized-draft-model.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)

<!-- END GENERATED REFERENCES -->
