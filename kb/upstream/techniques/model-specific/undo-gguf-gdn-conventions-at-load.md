---
id: undo-gguf-gdn-conventions-at-load
name: Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled
  value-head order)
category: model-specific
secondary_categories:
  - serving-system
  - linear-attention-ssm
  - quant-weights
summary: llama.cpp's Qwen3.5 GGUF converter stores RMSNorm weights with the +1 already added, stores
  the GDN decay as A = -exp(A_log), and reorders GDN value heads from HF's grouped order to a tiled
  order; an engine that serves GGUF files unchanged must map all three at load and either index
  value heads in tiled order inside the GDN kernel or permute activations around packed matmuls, so
  quantized weights are used as they are.
hardware:
  - any (pocket-engine tested on H100, H200, B200, RTX 5090, MI325X; switchyard on RTX 5090 and CPU)
hardware_features: []
model_features:
  - Gated DeltaNet linear attention with more value heads than key heads (e.g. 16 key / 48 value
    heads)
  - A_log decay parameterization
  - zero-centred (1 + w) RMSNorm weights
  - MTP nextn tensors in Unsloth GGUFs
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.5-9B
  - Qwen3.8-27B
bottleneck: quality
related:
  - gguf-native-block-decoders
  - tiled-gguf-mma-layout
  - gdn-output-gate-type-from-checkpoint
  - adapter-overlay-reference-parity
  - teacher-forced-reference-accuracy
  - weight-delta-svd-rank-analysis
  - gguf-container-custom-types-single-file
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: GGUF bases match Transformers within their quantization error; dequant bit-exact against
      gguf-py for all 15 formats in the test files
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "Teacher-forced top-1 agreement with llama.cpp on the same GGUF: 0.8B Q4_K_M 254/256, 0.8B
      Q8_0 253/256, 2B Q4_K_M 254/256, 4B Q4_K_M 256/256 (RTX 5090)"
lineage:
  origin: "The conventions are llama.cpp's Qwen3.5 converter (conversion/qwen.py and
    src/models/qwen35.cpp at the tested revision). Undoing them at load without a dense conversion
    is the engines' own work: switchyard's THIRD_PARTY.md says its adapter implements the name
    mapping, folded norms, negative exponential decay and tiled head layout independently from that
    documented contract."
  credit:
    - llama.cpp contributors (Qwen3.5 converter and graph)
    - project contributors (pocket-engine)
    - project contributors (switchyard)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp/blob/f2cc7282ce0042641df55e0e563b75e824e2b647/conversion/qwen.py
    - https://github.com/ggml-org/llama.cpp/blob/f2cc7282ce0042641df55e0e563b75e824e2b647/src/models/qwen35.cpp
    - https://github.com/huggingface/candle/tree/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-core/src/quantized
---

## What it does

A GGUF file made by llama.cpp's converter is not the Hugging Face checkpoint with different tensor names. For
Qwen3.5-family models (Gated DeltaNet linear attention plus full attention) the converter changes three things:

1. **Norm weights.** HF stores RMSNorm weights zero-centred and the model multiplies by `(1 + w)`. GGUF stores
   `1 + w`. This applies to the non-GDN norms (input / post-attention layernorm, q/k norm, final norm, MTP norms),
   not to the GDN gated output norm.
2. **Decay.** HF stores `A_log`; the GDN decay uses `A = -exp(A_log)`. GGUF stores `ssm_a` as `A` itself.
3. **Value-head order.** HF groups the value heads under their key head (value head h reads key head
   `h / (Hv/Hk)`). The converter tiles them instead, so value head h reads key head `h % Hk`. This touches the V
   rows of `in_proj_qkv`, the rows of `in_proj_z`, `in_proj_a` and `in_proj_b`, the `dt` and `A` vectors, the V
   channels of the causal conv, and the input columns of `out_proj`.

An engine that wants to serve existing GGUF quants as they are (keeping the memory benefit of the packed weights)
has to account for all three. Applying the HF preparation again (adding 1, taking `-exp`) silently corrupts the model,
and a wrong head order passes every shape check but produces garbage.

## How it works

**pocket-engine: one internal convention, tiled order in the kernel.** `src/source.rs` handles the norms and the
decay in one place by converting toward the GGUF convention: `norm()` returns `w + 1` for safetensors and `w`
unchanged for GGUF, and `neg_a()` returns `-exp(A_log)` for safetensors and the stored value for GGUF. The RMSNorm
kernels then take the f32 multiplier directly. For head order, `tiled_value_heads()` is true for GGUF sources, and the
gated delta rule kernel takes an int `tiled` argument and picks the key head per value head:

```
kh = tiled ? h % Hk : h / (Hv / Hk);
```

So all GDN tensors stay in tiled order end to end, and no weight is moved. `cfg.tiled_v` is only set when value and
key head counts differ. LoRA adapters trained against HF weights have grouped order, so `src/lora.rs` reorders their
factors into tiled order with `tiled_order(hk, hv)` (`tiled head t holds grouped head (t % hk) * (hv/hk) + t / hk`) and
`permute_blocks` over the affected rows or input columns (added in 626da03, 2026-10-13). The name map also maps
Unsloth GGUF MTP tensors (`blk.N.nextn.*`) to the HF MTP names.

**switchyard: permute activations, never weights.** `gdn::HeadOrder` computes the channel map arithmetically,
without allocating a permutation tensor:

```
ratio = Hv / Hk
grouped_to_tiled(c) = ((head % ratio) * Hk + head / ratio) * width + c % width      # head = c / width
tiled_to_grouped(c) = ((head % Hk) * ratio + head / Hk) * width + c % width
```

The GGUF adapter tags each GDN projection with a `Permutation`: `Qkv` (only the V rows of `in_proj_qkv`), `Value`
(`in_proj_z`), `Heads` (`in_proj_a` / `in_proj_b`, one value per head) and `Output` (`out_proj`'s input columns). For
the first three the packed matmul runs as stored and its output is permuted into HF grouped order before the GDN
kernel; for `Output` the activation is permuted back to tiled order before the packed `out_proj`. Small dense tensors
(`dt`, `A`, conv weights) are permuted at load. Norms and decay are consumed as stored. `Qwen35Requirements::inspect`
checks the recurrent metadata and tensor shapes (including equal K/V head widths) before admitting a file, and rejects
quantized vector, norm and convolution tensors.

## Why it fits the hardware and the model

The point is to keep packed quantized weights untouched. Permuting whole rows of a packed matrix is possible without
re-quantizing, but permuting input columns can cross quantization blocks, which would need a dequantize and
requantize or a separately validated conversion. Moving the permutation to the activations (switchyard) or into
the kernel's head indexing (pocket-engine) costs a gather of a few thousand floats or a different integer division,
and it works for every GGUF block format. It only matters for models where value heads outnumber key heads; with
`Hv == Hk` both orders coincide.

## Results

**switchyard** (RTX 5090, existing Unsloth GGUFs, same artifact in both engines, F32 llama.cpp K/V state, explicit
token prompts):

| GGUF | Load | Warm 8-row x 32-token decode | Teacher-forced top-1 vs llama.cpp | Mean / max expected logprob diff |
|---|---|---|---|---|
| 0.8B Q4_K_M | 0.500 s | 0.233 s | 254 / 256 | 0.0260 / 0.8025 |
| 0.8B Q8_0 | 0.542 s | 0.227 s | 253 / 256 | 0.0086 / 0.0809 |
| 2B Q4_K_M | 0.640 s | 0.263 s | 254 / 256 | 0.0126 / 0.1247 |
| 4B Q4_K_M | 0.911 s | 0.436 s | 256 / 256 | 0.0078 / 0.1495 |

Against an independent `gguf-py` decode plus Transformers eager F32 CPU oracle on the 0.8B Q4_K_M file, native packed
CUDA matched 252/256 top-1 positions (mean logprob difference 0.02150, max 0.89764). A dense diagnostic expansion of
the same decoded weights run through switchyard's own F32 CPU arithmetic matched 256/256 (mean 3.46e-5, max 1.56e-4),
which shows the layout mapping is right and the remaining gap comes from packed-kernel activation quantization.
These runs do not pass switchyard's unchanged 1e-4 logprob gate, so exact-parity admission remains open.

**pocket-engine**: GGUF bases match Transformers within their quantization error; the new `dequant` subcommand is
bit-exact against `gguf-py` for all 15 formats in its test files.

## Tradeoffs and pitfalls

- Do not apply HF preparation to GGUF tensors: adding 1 to already-folded norms or taking `-exp` of a stored `A`
  changes the model without any shape error.
- The +1 fold applies to the non-GDN RMS norms only. The GDN gated output norm (`linear_attn.norm` / `ssm_norm`) is
  a plain weight in both formats.
- A file passing shape checks does not establish head order, norm semantics, tokenizer identity or gate activation
  (switchyard's docs). Check against a reference forward, not only shapes.
- Adapters and overlays built on HF weights must be reordered to the base's layout: pocket-engine reorders LoRA
  factors for GGUF bases. The same trap shows up when diffing a GGUF fine-tune against an HF base (see
  [weight-delta-svd-rank-analysis](<./weight-delta-svd-rank-analysis.md>), where a GGUF `ssm_out` looked like a full-rank delta until a column-order-invariant check was used; tiled order is the likely cause).
- Arbitrary column permutations of packed matrices cross quantization blocks; handle them on the activation side.
- Test the head maps for several value/key ratios: switchyard's tests cover ratios 1, 2 and 3 (16 key heads with 16,
  32 and 48 value heads), including the inverse property and the 2-key / 6-value example `[0, 2, 4, 1, 3, 5]`.
- Free-generation comparisons against llama.cpp are fragile: only 3/16 complete sequences matched in switchyard's first
  run, partly because two reference sequences stopped at EOG despite `ignore_eos`. Teacher-forced top-1 is the
  better check.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>) — [Citation 1](<https://github.com/ggml-org/llama.cpp/blob/f2cc7282ce0042641df55e0e563b75e824e2b647/conversion/qwen.py>), [Citation 2](<https://github.com/ggml-org/llama.cpp/blob/f2cc7282ce0042641df55e0e563b75e824e2b647/src/models/qwen35.cpp>)
- [huggingface/candle](<https://github.com/huggingface/candle/tree/c68b24997319b8d76e5a4e775dab197c7f26322a/candle-core/src/quantized>)

## Related techniques

- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<../quant-weights/tiled-gguf-mma-layout.md>)
- [Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)](<../methodology/gdn-output-gate-type-from-checkpoint.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [Teacher-forced accuracy against a reference implementation](<../methodology/teacher-forced-reference-accuracy.md>)
- [Weight-delta SVD rank analysis to choose overlay vs full quant](<./weight-delta-svd-rank-analysis.md>)
- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<../serving-system/gguf-container-custom-types-single-file.md>)

<!-- END GENERATED REFERENCES -->
