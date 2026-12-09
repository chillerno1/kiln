---
id: prefill-aliased-scratch-arena
name: Single aliased scratch arena for prefill buffers
category: prefill-batching
secondary_categories:
  - offload-memory
summary: Carve every prefill intermediate whose lifetime does not overlap another's out of one
  shared work arena (per-phase layouts at the same offsets), so large prefill chunks fit in fixed
  VRAM and the memory saved goes to resident experts or KV.
hardware:
  - RTX 3090 (sm_86)
  - "2x RTX 3090: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4"
  - i7-12700K + 128 GB DDR4-3200
hardware_features:
  - tensor cores become the bound once tokens per expert is large
model_features:
  - MoE 256 experts top-8 (Qwen4)
  - MoE 384 experts top-6 (V4.1-Flash)
  - GDN recurrent state per chunk
  - PLE and hyper-connection buffers
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - large-prefill-chunk-size
  - layer-major-whole-prompt-moe-prefill
  - phase-aliased-vram-lending
  - stream-ordered-pool-for-transient-buffers
  - vram-budget-planning-and-fit-checks
  - gdn-chunked-wy-tensor-core-prefill
  - compressed-activation-exchange-over-pcie
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: chunk 256 -> 2048 fits beside 1M-token NVFP4 KV; 4K prefill 1,796 -> 3,244 tok/s, pp8192
      1,271 -> 3,242, flat to 16K (3,203); 2x RTX 3090
  - project: dsx
    status: opt-in
    date: 2026-10-25
    result: "recovers ~1.91 GB: GPU0 resident experts 829 -> 1,048; 993.05 -> 994.72 tok/s warm 8K
      prefill; 387,840 logits match"
lineage:
  origin: In q4x, taken from Strata (Niko1221), whose prefill engine uses an aliased attention/MoE
    scratch arena with --prefill auto chunks of 4,096-32,768; dsx's buffer reuse cites no source.
  credit:
    - Niko1221 / @coldniko (Strata)
    - the project team
    - q4x agents (Antigravity)
    - Codex (dsx prefill-1000 run)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Prefill needs large temporaries: projections, attention inputs and outputs, MoE gate/up intermediates, and so on,
each sized `chunk_tokens x width`. Allocated separately, they cost the sum of all of them and quickly eat the VRAM
that holds experts or KV. But within one layer they are live at different phases. An aliased arena allocates one
buffer sized for the largest phase and lays every phase's buffers out at overlapping offsets, so the cost is the
maximum, not the sum. That lets the chunk grow (amortizing weight reads, see [large-prefill-chunk-size](<./large-prefill-chunk-size.md>)) without
giving up resident experts or context.

## How it works

q4x (`crates/q4x-cuda/src/model.rs`, commit [revision omitted]) computes a layout per phase, every offset 256-byte aligned,
starting each phase at offset 0 of `_work_arena`:

| Phase | Buffers (per token) | Notes |
|---|---|---|
| A: PLE | ple_key, ple_val, ple_emb_f32, ple_gated, ple_conv_in (~112 KB) | |
| B: HC up | hc_up_out (32 KB) | |
| C: GDN | gdn_qkv, gdn_qkv_conv, gdn_z, gdn_o, gdn_a, gdn_b (~96.5 KB) | gdn_y aliases the dead gdn_qkv after conv1d |
| D: QSA | q_full, q, k, v, indexer qk/q, sel_pos, n_sel, attn_out (~82 KB) | |
| E: MoE + shared | moe_x_had, moe_gu_inner, moe_dn_inner (~96 KB) | moe_dn_inner aliases dead moe_x_had + moe_gu_inner |
| F: DFlash2 ingest | drafter tap buffers | |

The arena size is the largest phase end. Buffers that must survive across phases (positions, embeddings, the
hyper-connection streams, the PLE embedding kept for CUDA-graph pre-upload, the Q8 exchange buffer) stay dedicated.
Each aliased buffer is a non-owning `ArenaSlice` view. Other changes in the same commit: `qsa_part_o` shrank to
4 MB (it is decode-only), `w_dequant_f16` widened to 40 MB, and `PREFILL_CHUNK = MAX_PP_TOKENS = 2048`. The doc
comment records ~684 MB of total GPU0 scratch, leaving ~1.85 GB free on the 3090 with full 1M-context NVFP4 KV.

dsx (`DSX_PREFILL_REUSE_BUFFERS=1`) does a smaller version: query, attention output and temporary storage share
one buffer at separate stages; query expansion is ordered after the indexer's scratch use so it can reuse that
space; the tiny Engram GEMVs keep a separate source buffer because they overlap.

The rule for both: list each buffer's first write and last read within a layer, and only alias buffers whose
intervals do not overlap. Order operations to create that gap when needed (dsx moved query expansion after the
indexer for this).

## Why it fits the hardware and the model

On 24 GB RTX 3090s that already hold experts and a huge KV cache, prefill scratch is the flexible part of the
budget. In q4x all experts are VRAM-resident, so prefill at 256-token chunks gave each of the 256 experts about 8
tokens: MoE prefill stayed bandwidth-bound and the 10,240 layer-experts (256 x 40 layers) were re-read 16 times for
a 4K prompt; GDN state was loaded and stored per chunk; the expert split across GPUs paid 40 hops per chunk. A 2048
chunk divides all of that by 8, and the arena is what made 2048 fit. In dsx the experts streamed from RAM and the
saved VRAM went back to resident experts.

## Results

| Project | Change | Result | Conditions |
|---|---|---|---|
| q4x | arena + chunk 256 -> 2048 (with keyhead GDN, N64 Trellis MMA, ALU NVFP4 QSA, Q8 exchange in the same commit) | 4K prefill 1,796 -> 3,244 tok/s; pp8192 1,271 -> 3,242; 16K 3,203; nsys total 2,280 -> 1,263 ms | 2x RTX 3090, Qwen4-35B-A3B, 1M NVFP4 KV allocated |
| q4x | same commit | dequant_q8r_f16 87.6 -> 11.2 ms; expert-split round trips 640 -> 80 | 4K prompt |
| q4x | README, later | cold prefill 3,346-3,640 tok/s sustained | 2,048-token chunks |
| q4x | preceding the tested revision (2026-12-03: GQA-8 shared-KV QSA, split-KV DFlash2; not the arena) | +18.7% 4K prefill | 2x RTX 3090 |
| dsx | buffer reuse on top of 8K chunk | 993.05 -> 994.72 tok/s; GPU0 residents 829 -> 1,048 (~1.91 GB recovered) | warm 8K prefill, 2x RTX 3090, 256K ctx |

dsx's direct speed gain is tiny; the point was getting back resident experts: the 8K chunk had cut GPU0's
residents from 1,161 to 829 (332 displaced), and buffer reuse won back 219 of them (to 1,048), which matters for decode. Correctness: at fixed expert placement the dsx reuse matched 387,840 full-model logits
on a 3K prompt with 8- and 1-token additions. q4x's gains bundle several kernel changes; the arena alone was not
isolated.

## Tradeoffs and pitfalls

- Aliasing bugs are silent: a buffer read after a later phase overwrote it produces wrong numbers, not a crash.
  Gate on logits equality at fixed placement (dsx) or full eval.
- Anything used by CUDA graphs across phases (q4x's `ple_emb_bf16`) must stay dedicated.
- Decode-only buffers sized for prefill waste space; q4x shrank `qsa_part_o` to 4 MB.
- VRAM stays tight: GPU0 read 23,822 / 24,576 MiB at 1M context in q4x.
- dsx kept the reuse opt-in (all four prefill options in that profile are off by default).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Lend decode-only weights' VRAM to prefill buffers](<../offload-memory/phase-aliased-vram-lending.md>)
- [Stream-ordered memory pool for per-prefill buffers](<../offload-memory/stream-ordered-pool-for-transient-buffers.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<../multi-gpu/compressed-activation-exchange-over-pcie.md>)

<!-- END GENERATED REFERENCES -->
