---
id: fused-gated-attention-call
name: One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention,
  merge, norm-gate)
category: launch-fusion
secondary_categories:
  - attention-kernels
  - kv-cache
  - numerics
summary: Run every step of a gated-attention decode or verify call (Q/K RMSNorm, RoPE, E4M3 quantize
  and append of the new K/V, paged FP8 split-KV attention, split merge, output RMSNorm x
  sigmoid(gate)) in one launch, so a latency-bound shape costs one graph node; in serving it must
  round exactly where stock FA3 rounds to stay inside stock's own split-to-split spread.
hardware:
  - H200 (sm_90a)
  - H200 SXM 8x NVLink (TP8)
  - H100 SXM
  - RTX 5090 (sm_120a)
hardware_features:
  - CUDA graphs
  - cp.async multi-stage pipelines
  - FP8 E4M3 wgmma
  - FP16 mma
  - FP32 global atomics
  - thread-block clusters with DSMEM
  - cooperative launch
model_features:
  - gated attention output (RMSNorm(attn) * sigmoid(gate))
  - QK-norm
  - sliding-window (2048) + RoPE layers interleaved with full-attention layers (46 sliding + 16 full
    in Muse)
  - GQA (8 query heads per KV head; 16 query heads / 2 KV heads per GPU at TP8, head_dim 64)
  - FP8 E4M3 paged KV cache
  - DFlash 8/16-row verify blocks
  - partial rotary (Qwen3.5)
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - Qwen3.5-0.8B / 2B / 4B
bottleneck: latency/launch
related:
  - fused-qk-norm-rope-kv-store
  - attention-output-gate-fused-epilogue
  - fixed-reference-max-atomic-split-merge
  - split-kv-flash-decoding
  - split-kv-multi-query-verify-attention
  - gqa-packed-decode-attention
  - shape-based-attention-launch-planner
  - fused-split-merge-epilogue
  - pdl-in-decode-attention
  - match-reference-rounding-points
  - cuda-graph-lifetime-safety-rules
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: vjeux v298 won all 12 cases against our kernel (+11.4% weighted locally); scored 2.630x
      (1,432.0 us) on the attention_decode board
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: attention block 25 -> 9 us (sliding) and 39 -> 17 us (full) at 1 request, 73 -> 36 us (full)
      at 4; with glue items cycle -1.98 / -1.95 ms at 1 / 4 users; teacher-forced agreement 0.966 /
      0.966, decode KL 0.013
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: "two kernels per full-attention layer (prep: q/k norm + RoPE + paged KV write; paged
      attention + sigmoid gate); not measured in isolation"
lineage:
  origin: "Our Muse team built a fused decode kernel first (Dev 1 / Dev 3,
    work/attention_decode/fused.cu). vjeux (Christopher Chedeau) independently published a stronger
    one-kernel design in okc-2026 on 2026-10-27, which we adopted under Apache-2.0. Xuefeng Zhu's
    OKC repo supplied the fused-prologue variant (norm + interleaved RoPE + E4M3 Q + KV append in
    one Triton kernel). The serving port and its stock-matching rounding are ours. Underlying
    pieces: online softmax (Milakov & Gimelshein), FlashAttention split-KV decoding, vLLM paged
    attention, SGLang's FA3 path as the reference."
  credit:
    - vjeux (Christopher Chedeau)
    - Xuefeng Zhu (OKC participant)
    - the project's Muse kernel team (Dev 1, Dev 3, Codex Infra)
    - the project's Muse serving team (Dev A)
    - colinlikescode
    - Lurrobert (Robert Lukoszko, guild forum)
    - Tri Dao (FlashAttention)
    - vLLM
    - Claude Code for the project team (switchyard)
  confidence: high
  source_urls:
    - https://github.com/colinlikescode/Open-Inference
    - https://github.com/vjeux/okc-2026
---

## What it does

Gated attention, as in Muse Spark and Qwen3.5, computes `O = rmsnorm(softmax(Q K^T * scale) V) * sigmoid(gate)`
with Q and K RMS-normalized first, RoPE applied (on sliding layers in Muse), and the new K/V quantized and appended
to an FP8 paged cache. Stock SGLang runs this as a chain: QK-norm, casts, `store_cache`, FA3 prepare, FA3 main, FA3
combine, then the norm-gate. At batch 1 and on sliding-window layers each call is a few microseconds of real work,
so every extra graph node (about 1.1 us each on an 8.5 us call) is a large fraction. In Muse serving at 1 user the
stock attention block was ~22 / 35 us per sliding / full layer, about 1.6 ms of each 1-user cycle, mostly launches
and glue around 8-16 verify rows. The fused design does all of it in one launch.

## How it works

vjeux's kernel (the Muse kernel-board base after 2026-10-27):

- **Work unit:** one CTA per (request, pair of KV heads = 16 query heads, split-KV split).
- **Prologue in every CTA:** each CTA rebuilds the block's new K/V rows itself: RMS-normalize, RoPE on sliding
  layers, round to E4M3, write into the paged cache. Q is normalized, scaled by `qk_scale_factor` and rounded to
  E4M3 as FA3 does.
- **Main loop:** stream the CTA's key range of the paged FP8 cache through shared memory in 64-key tiles with a
  multi-stage cp.async ring; QK^T on FP8 tensor-core MMAs; online softmax; PV on FP16 MMAs (P in FP16, V exact in
  FP16), except q_len 8 on sm_90 where PV is an FP8 wgmma with P in E4M3, matching SGLang's FA3 FP8 path.
- **Merge:** split partials are rescaled to a fixed reference max (QK-norm bounds the logits, so a fixed reference
  is safe) and added with FP32 atomics into a global workspace. The last CTA per (request, KV pair) normalizes,
  applies RMSNorm x sigmoid(gate), stores BF16 output and zeroes the workspace for the next call.
- **Launch modes:** per-request split-KV, per-request clusters (DSMEM reduction), a flat kernel (one CTA pass over
  all requests' keys, for full layers) and a cooperative finalize for grids known resident. The host picks one in
  `_plan()`. Each mode is a separate template instantiation (the `MODE` parameter), so each build carries only its
  own epilogue. Header constants: `TILE_KEYS 64`, `PLAN_HEADROOM 21/22` (per-request grids run just under the CTA
  target to leave room for the finalize tail).
- **Graph safety:** no host syncs; module caches hold only device properties, the RoPE table and scratch, never
  call inputs or results.

**Serving port (Dev A, verify_attention.cuh).** The kernel-track kernel (1,299-line .cu plus a 172-line wrapper)
was rewired into SGLang v0.5.23's model and re-engineered to round where stock FA3 rounds:

- Q and K: FP32 -> BF16 -> (RoPE) -> BF16 -> E4M3. Rounding FP32 straight to E4M3 flipped 4.8% of Q bytes and moved
  outputs 4-6% relative L2.
- P is `exp2(score*scale - (running_max*scale - 8))`, and the denominator is the FP32 sum taken before P is rounded
  to E4M3 (sgl-attn f89bc23, `hopper/softmax.h:64-155`).
- Split-KV partials combine with atomics in arrival order (allowed by the serving rules as a summation-order
  change).
- `plan()` picks per-request grids: `PerRequest<one_tile,1>` for batch 1-8 sliding, `split_tiles` for batch 10-32.

**Fused prologue only (Xuefeng Zhu).** One Triton kernel replaces FusedQKNorm, three FP8 casts and `store_cache`
before FA3: per-head RMSNorm, interleaved RoPE that loads the partner column with `cols^1` so each thread rotates
its pair without shuffles, cos/sin from a table computed only from config, outputs rounded to BF16 where SGLang
rounds, and the 5.473 qk factor folded into FA3's `softmax_scale`.

**switchyard (Qwen3.5, two kernels).** Kernel 1 per token/head: RMSNorm q and k, partial RoPE, scatter K/V into
block-table slots. Kernel 2: warps split the KV range with per-warp running max/sum, combine across warps, multiply
by the sigmoid gate, write output.

## Why it fits the hardware and the model

QK-norm is what makes the fused design simple: it bounds the logits, so splits can merge against a fixed reference
max with plain FP32 atomics instead of a separate combine kernel. GQA with 8 query heads per KV head lets one CTA
serve 16 query heads from one pass over a KV-head pair's cache. The output gate and its RMSNorm are per head and
need the finished attention output, which only the last-arriving CTA has, so the norm-gate lives in the
last-arriver epilogue. Sliding layers at batch 1 are launch-latency bound (~5-8 us), so removing nodes is the lever;
full layers at batch 32 are bandwidth bound (~0.65 GB of FP8 KV), where the split balance across all 132 SMs matters
more (the inferred leader design: GQA-packed verify tiles, in-kernel combine, 16 B cp.async gathers because page
size 1 defeats TMA). That inference reads the board score as a geomean over six loads of 46 x sliding + 16 x full
layer time, credits GQA packing alone (8 verify tokens x 8 query heads as one 64-row tile, so each KV row is read
once per step) with ~2,430 -> 1,790 us, and has FP8 E4M3 queries with QK and PV on FP8 tensor cores and
shape-specialized kernels without host syncs; the leaders appeared to be agent loops (Pi agent / Open-Inference,
Codex, Claude Code) with strict local verifiers.

## Results

| project | conditions | result |
|---|---|---|
| muse-kernel, vjeux v298 vs our cb7/c94d | H200, attention_decode board, 12 cases | v298 won all 12 (+11.4% weighted locally); scored 628928f6 at 2.630x (1,432.0 us) |
| muse-kernel, our own kernel at batch 1 | H200 | d1f 10.9 us, v1f 14.5 us, matching vjeux's at batch 1 (knowledge note section 2); the harvest also records our fused kernel at 8.7 us vs 18-19 us for FA3 / FlashInfer at b1, not re-checked |
| inferred board leader (colinlikescode / research agent, low confidence) | H200 | 1,592 us vs SGLang 3,766 us and ours 2,427 us at the time |
| muse-serving, fused verify attention with FA3 rounding | 8x H200 TP8, Muse Spark Open NVFP4 + DFlash2 | block 25 -> 9 us sliding, 39 -> 17 us full at 1 request, 73 -> 36 us full at 4; cycle -1.98 / -1.95 ms at 1 / 4 users (x0.876 / x0.917) with glue items; block rel L2 0.005-0.0105 vs stock-vs-itself 0.005-0.015; teacher-forced 0.966 / 0.966; went into stack-bhsa -> next2 (official 2.527x) |
| muse-serving, kernel-track rounding as delivered | same | 4-6% rel L2 off stock; rejected |
| Xuefeng Zhu fused prologue (external) | H200, Muse attention board | V1 sliding 23.39 -> 16.82 us; V16 / V32 sliding 29.25 -> 22.48, 34.58 -> 27.86 us; V1 full 35.40 -> 30.49 us; D1 full 31.87 -> 27.43 us; full D16 / V16 / V32 paired cuts 3.8%, 4.1%, 2.4% |
| switchyard | H100 SXM, RTX 5090, Qwen3.5 | not measured alone; part of ~220 launches per step |

## Tradeoffs and pitfalls

- **Round where the reference rounds.** In serving the lossless rule forced stock's rounding points; a kernel that
  is "more accurate" (FP32 straight to E4M3) fails the comparison against stock. Stock moves 0.8-1.5% against itself
  when only FA3's split count changes; a matched kernel sits inside that.
- **Atomic merges are not run-to-run deterministic,** so pass-to-pass token identity stops being a valid gate. Use
  teacher-forced agreement and KL instead (serving LESSONS 108). A deterministic split merge was not built; it was
  not needed once teacher-forced agreement passed.
- **Never cache a per-forward tensor on the forward batch.** The first serving build faulted under graphs because it
  cached seqlens: the graph runner warms up on the same object before capture and the graph replays the warm-up's
  value. Test every patch with graphs on and off on the same inputs.
- **Workspace must self-zero** and survive back-to-back graph replays; module caches may hold only device props, the
  RoPE table and scratch (the board's fresh-input rule).
- **Cache slot 0 is live.** Vendor FusedQKNorm's fused KV store skips `loc == 0`; call `store_cache(...,
  reserved_skip_index=-1)` with mask `0 <= loc < capacity`. FP8 cache writes must use a direct cast; a saturating
  clamp mismatched the reference (Xuefeng Zhu).
- **Code size.** vjeux's source is ~154 KB, sm_90a only, with many template instantiations; cold instruction cache
  slows hot paths, which is why each launch mode is built separately.
- switchyard's prompt path reads each sequence's cached keys once per query token, which slows prompts of several
  thousand tokens.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [colinlikescode/Open-Inference](<https://github.com/colinlikescode/Open-Inference>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<./fused-qk-norm-rope-kv-store.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<../attention-kernels/attention-output-gate-fused-epilogue.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<../attention-kernels/fixed-reference-max-atomic-split-merge.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<../attention-kernels/gqa-packed-decode-attention.md>)
- [Host launch planner that picks attention mode and splits from shape](<../attention-kernels/shape-based-attention-launch-planner.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<../attention-kernels/fused-split-merge-epilogue.md>)
- [PDL in decode attention and the cost of splitting attention into more kernels](<../attention-kernels/pdl-in-decode-attention.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
