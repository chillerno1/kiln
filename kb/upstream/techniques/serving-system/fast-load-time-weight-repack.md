---
id: fast-load-time-weight-repack
name: Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)
category: serving-system
secondary_categories:
  - quant-weights
summary: Repack quantized expert weights into the kernel layout at server start in batches of tiles
  per call, with the column permutation cached per device and the per-bit shift/mask/OR loop
  replaced by a lookup-table gather-sum, instead of a Python loop of small eager torch ops with a
  forced sync per tile.
hardware:
  - 8x H200 SXM (sm_90a), NVLink, TP8
hardware_features:
  - pageable vs pinned host-to-device copies (stream sync)
model_features:
  - MoE with 32 local experts per rank, NVFP4 expert banks repacked to a custom W4A16 layout
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: latency/launch
related:
  - graph-safe-custom-w4a16-expert-kernel
  - cache-postprocessed-weights-across-loads
  - prequantized-fp8-w4a16-marlin-serving
  - sidecar-gguf-and-fp4-to-mxfp4-repack
  - trim-vllm-startup-warmups
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Batched packer (16 tiles per call): PACK_AB byte-identical and 9x faster; TP8 weight load
      about 118 -> 30 s. Further fixes (cached permutation, LUT gather, flattened experts) proposed:
      about 0.03-0.05 s per layer estimated, not measured"
lineage:
  origin: "The batched packer was written by Dev B of the project's Muse serving team; the remaining
    fixes were proposed in the 2026-11-14 deep-start research, citing vLLM #24154 (cache permute
    indices for MXFP4 MoE loading) and vLLM #59719 (one empty_cache after
    process_weights_after_loading) as precedents."
  credit:
    - Muse serving team (Dev B packer, Dev C pack_ab proof)
    - "vLLM contributors (#24154, #59719)"
  confidence: high
  source_urls:
    - https://github.com/vllm-project/vllm/pull/24154
    - https://github.com/vllm-project/vllm/pull/59719
---

## What it does

The Muse serving stack replaced Marlin with its own W4A16 grouped expert kernel, which needs the NVFP4 expert banks
rearranged into its own bit and column layout. That repack ran at server start in Python and took about 100 s of
single-core CPU. On the 8x H200 TP8 node, `prepare` took 28.8 of 29.2 s in `_process_weights_for_marlin` per
layer, which counts against the judge's cold-start checks and the 90-minute run.

The fix is to treat the repack as a bulk tensor job: pack many tiles per call, stop rebuilding and synchronously
uploading the same permutation for every tile, and replace a bit-by-bit loop with one table lookup. The output must
stay byte-identical, and a dedicated A/B script proves that before anything ships.

## How it works

**Where the time went** (per layer: 32 experts x (32 gate/up + 16 down) = 1,536 `_pack_tile` calls; about 92,000
calls over 60 NVFP4 layers):

| Hot spot | Cost per tile |
|---|---|
| `_scatter_code_bits`: 4 columns x 2 halves x 4 bits = 32 iterations of `(code >> bit & 1) << pos`, then `word \|=` | about 128 elementwise int64 kernels |
| `_stage_column_order().to(codes.device)`: rebuilds a 256-entry permutation on the CPU (about 15 CPU ops, `tolist()`, a `sorted` assert) and copies it from pageable memory | one stream sync per tile, so the CPU cannot run ahead |
| int64 upcast of every nibble, 4 permute/contiguous copies, a cat, 2 `index_select`, a slice `copy_` | more small launches |

About 160 launches plus one sync per tile at about 1.7 ms CPU gives about 2.5 s per layer, matching Dev B's
measured 2.57 s.

**Fix 1, built: batch tiles.** Dev B's batched packer handles 16 tiles per `_pack_tile` call, so a layer takes 96
calls instead of 1,536, with the same bytes.

**Fix 2, proposed: cache the permutation per device** (for example `functools.cache` keyed on device). This removes
the remaining 96 pageable copies and syncs per layer. It is the same fix as vLLM [#24154](<https://github.com/vllm-project/vllm/pull/24154>).

**Fix 3, proposed: LUT instead of the bit loop.** The 32 target bit positions in `_CODE_BITS` are disjoint (exactly
0-31), so OR of the shifted bits equals their sum. Precompute

```
lut[c*2 + h, v] = sum(((v >> b) & 1) << _CODE_BITS[c][h][b] for b in 0..3)   # v = nibble value 0..15
word = lut.view(-1)[16 * arange(8) + nib8].sum(-1)                           # then wrap to int32
```

About 4 ops instead of 128, and about 8x less transient memory, so one call can take 64-128 tiles within the +2 GB
limit (16 tiles already need about 0.15 GB).

**Fix 4, proposed: flatten experts x tiles** into one row gather per projection, chunked, for about 12-24 calls
per layer. Also call `torch.cuda.empty_cache()` once after loading instead of 3 times per layer (about 4 ms each,
0.7 s per start), as vLLM [#59719](<https://github.com/vllm-project/vllm/pull/59719>) does.

**Proof.** `pack_ab.py` packs a real-shaped layer (gate/up [32, 8192, 2048], down [32, 4096, 2048]) with the old
and new packers, asserts byte-identical output and times both. Random uniform codes are the stronger test, since
the packer only permutes bits and random codes put every nibble value in every position.

## Why it fits the hardware and the model

The repack is pure data movement, a fixed bit permutation, so the GPU could do it in microseconds; the cost was
entirely Python dispatch and host-device syncs. A wide MoE (32 local experts x 60 layers x several tiles per
projection) turns a per-tile overhead into minutes. Pageable host-to-device copies synchronize the stream, which
removes any overlap of CPU launches with GPU work, so hoisting the constant permutation is worth more than its size
suggests.

## Results

| Measurement | Before | After |
|---|---|---|
| Pack per layer (estimate from profile, then Dev B measurement) | about 2.5 s (2.57 s measured) | about 0.3 s estimated with 16-tile batching, about 20 s per start, saving roughly 100-130 s per start |
| `pack_ab.py` on H200 | old packer | byte-identical, 9x faster (PACK_AB PASS, 2026-11-14 3:21 PM) |
| TP8 weight load (server log "Load weight end") | about 118 s | about 30 s |
| Fixes 2-4 | | estimated 0.03-0.05 s per layer, 2-3 s per start (stock vLLM loads in about 20 s total); not measured |

A separate serving arm built on the packed stack (speed3pack) produced one damaged 1-user answer and was held, but
the packing itself stayed for startup because its banks are byte-identical. For comparison, vLLM [#24154](<https://github.com/vllm-project/vllm/pull/24154>) used the
same permutation-caching pattern to cut gpt-oss-20b load from 94 s to 5.9 s and 120b from 568 s to about 120 s.

## Tradeoffs and pitfalls

- Never trust a faster packer without a byte-identity proof; a bit permutation error would silently damage every
  expert.
- Pageable `.to(device)` copies of small constant tensors inside a hot loop each synchronize the stream.
- Bigger batches raise transient memory; the bit loop's int64 temporaries are the limit, which is why the LUT
  matters for going past 16 tiles.
- A cold JIT build in `kernel.build()` adds about 13.5 s per cold start separately; it only matters if the
  container starts with an empty JIT cache.
- `setup_layer` collectives (`_all_ok` waits) shrink once the pack is fast, because most of that time was waiting
  for slower ranks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[gpt-oss\] Cache permute indices for faster MXFP4 MoE layer loading](<https://github.com/vllm-project/vllm/pull/24154>)
- [\[Bugfix\] Release cached allocator memory after fastsafetensors weight loading / repacking](<https://github.com/vllm-project/vllm/pull/59719>)

## Related techniques

- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)
- [Serving FP8 / W4A16 checkpoints with Marlin kernels on 48 GB cards](<./prequantized-fp8-w4a16-marlin-serving.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)

<!-- END GENERATED REFERENCES -->
