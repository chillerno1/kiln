---
id: fused-split-merge-epilogue
name: "Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine"
category: attention-kernels
secondary_categories:
  - launch-fusion
summary: Fold the post-attention work that every split-KV decode step needs anyway (inverse RoPE on
  the output, FP8 output quantization, RMSNorm x sigmoid(gate)) into the kernel that merges the
  split partials, one CTA per head, so two or three small launches per layer and an intermediate
  global round trip disappear.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - AMD MI325X (gfx942, 304 CUs)
  - H200 (sm_90a)
hardware_features:
  - launch overhead
  - register-resident epilogue math
  - FP8 E4M3 conversion
model_features:
  - inverse RoPE on the attention output (DeepSeek V4.1 MQA sparse attention)
  - FP8 activation emulation
  - per-head output gate (Muse Spark)
  - split-KV decode partials
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - attention-output-gate-fused-epilogue
  - fused-gated-attention-call
  - explicit-fma-chains-rounding-match
  - split-kv-split-count-policy
  - decode-small-kernel-fusion-sweep
  - last-arriver-split-merge-ticket
  - hybrid-custom-attention-dispatch
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: RTX 5090 back-to-back merge+rope+fake-FP8 5.52 -> 3.67 us per layer; whole decode +0.5%
      (FINDINGS step Y, window 34); bit-identical at positions 0..60000 on 3090 and 5090
  - project: dsx
    status: default
    date: 2026-10-25
    result: kept; 54 attention-fusion equivalence cases pass; B4 ctx~4000 whole-step screens noisy
      (merge-out off 64.5/62.5/62.6 vs on 64.3/64.1/63.2 tok/s per session); finer splits attn 1.34
      -> 0.97 ms/step but merge 0.35 -> 0.51 ms, 64.7 -> 65.6 tok/s per session in one pair
  - project: muse-kernel
    status: experimental
    date: unknown
    result: "ScrashOff's Triton split-KV FP8 decode with gate in the combine: sliding D1 7.75 vs 20.7 us
      (FA3), V1 8.25 vs 22.9, full D1 21.8 vs 31.3; loses full V16 237 vs 205 us, so it is
      dispatched per shape"
lineage:
  origin: Original to dsx for the inverse-RoPE + fake-FP8 merge (the tested revision by the project
    team with Claude, no outside source cited); the AMD variant was designed by the Codex AMD
    session from a B4 profile. The gated-combine form for Muse Spark appears independently in
    ScrashOff's public Open Kernel Challenge repo and in the Muse team's own fused.cu.
  credit:
    - project contributors (dsx sessions)
    - Codex AMD session
    - ScrashOff (OKC Muse kernels)
  confidence: high
  source_urls:
    - https://github.com/ScrashOff/okc-muse-kernels
---

## What it does

Split-KV decode attention ends with a combine step: each split leaves a partial output plus its running max and
sum, and a merge kernel rescales and adds them. In most models the attention output then goes through more small
per-head work before the next GEMM. DeepSeek V4.1 applies an inverse rotary embedding to the attention output and
emulates FP8 activations (quantize, then dequantize) before `wo`. Muse Spark applies RMSNorm and a sigmoid output
gate. Each of these is its own tiny launch over the same `[tokens, heads, head_dim]` tensor, so at decode a layer
pays two or three launches and a full write and re-read of the output for a few microseconds of math.

The technique moves that work into the merge kernel's epilogue. The CTA that finishes merging a head already
holds the head's final output in registers, so it applies the rotation, quantization or gate there and writes the
finished activation once.

## How it works

dsx `sparse_attn_merge_rf` (CUDA, one-token decode): the merge kernel reads all split partials for a head, computes
the final output, applies the inverse RoPE to the rotated dimensions in registers, then does the FP8 round trip the
model expects and writes BF16 for `wo`. Before the fusion, the window-30 trace showed merge 3.55 us, rope 1.76 us
and fake_fp8 1.82 us, plus two ~0.8 us launch gaps, per layer across 40 layers.

dsx AMD runner (E13, `attn_merge_out_b`): one 128-thread CTA per head. Each thread merges four neighbouring output
dimensions, the softmax denominator is computed once and reused for all of them, inverse RoPE runs in registers,
and the CTA writes FP8 codes, FP8 scales and the exact BF16 quantized activations directly. It removes 40 launches
per step and the intermediate global read. The cost is per-head trigonometry: the old separate kernel shared its
sin/cos across 8 heads. E21 (`DSXA_ATTN_FINE=1`) then split attention at 32 rows instead of 64, doubling blocks
from 40 to 80 on the MI325X's 304 CUs while keeping all 640 possible keys, at the price of 168 MB more scratch at
128 rows and a heavier merge (predicted attention 1.3 -> 1.0 ms, about 2% of the B4 step). The same session's E24
applied the same launch-removal logic outside attention: routed and shared SwiGLU preparation in one
row-dispatched kernel removed 40 more launches per step (64 synthetic cases bitwise equal across B1/4/8/32, K3/6,
saturated and zero rows; about 0.25 ms of GPU kernel time saved, whole-step B4 65.6 vs base 65.3/64.6 tok/s per
session, recorded as a small, noisy gain).

Muse Spark (gated attention): the combine for each (token, head) computes the merged output, rounds it to BF16
"as FA3" does, then applies RMSNorm x sigmoid(gate) before the store. ScrashOff's version runs a Triton grid of
(batch, KV head, split), each program covering 8 query heads x L query rows, with E4M3 K/V bitcast to FP16 for the
dots and an exp2 online softmax. The split count is `next_pow2(cdiv(528, 2*batch))` clamped to [2,16] for sliding
layers and [2,128] for full layers. The Muse team's own `fused.cu` goes further and puts QK-norm, RoPE, the FP8
cache store, split-K attention, the combine and the gate into one launch (see [fused-gated-attention-call](<../launch-fusion/fused-gated-attention-call.md>)).
ScrashOff's standalone board version also folds work in on the front side: each CTA rebuilds its queries from the
fused projection (QK RMSNorm + RoPE in the kernel), one CTA serves both KV heads so each 128 B cache row is read
whole, an extra split CTA norms and ropes the new keys, casts them to E4M3, stores them and attends to them causally
from registers (so no CTA reads a row another CTA writes), page-table rows are fetched two tiles ahead and K/V one
tile ahead, and small-batch sliding and verify shapes use FP8 queries.

## Why it fits the hardware and the model

At batch 1 to 4, decode attention epilogues are latency-bound: the work per launch is a few KB per head, so launch
and dependency gaps dominate. The fusion pays when the post-attention op is per-head and elementwise (rotation,
quantize, norm-gate), so it fits inside the merge CTA with no new cross-CTA dependency. It pays less on AMD at B4,
where the step is 15-16 ms and the saved launches are a fraction of a millisecond, and the gain sits inside run
noise.

## Results

| Project | Hardware, conditions | Before | After |
|---|---|---|---|
| dsx `sparse_attn_merge_rf` | RTX 5090, back-to-back per-layer kernels | 5.52 us | 3.67 us |
| dsx `sparse_attn_merge_rf` | whole decode, FINDINGS step Y (window 34) | baseline | +0.5% |
| dsx AMD E13 | MI325X, B4, ctx ~4000, three interleaved pairs | 64.5 / 62.5 / 62.6 tok/s per session | 64.3 / 64.1 / 63.2 tok/s per session |
| dsx AMD E21 | MI325X, B4, ctx ~4000, two pairs | 65.0 / 64.7 tok/s per session | 65.0 / 65.6 tok/s per session |
| ScrashOff gated combine | H200, decode shapes vs FA3 | sliding D1 20.7 us, V1 22.9, full D1 31.3 | 7.75, 8.25, 21.8 us |
| ScrashOff gated combine | H200, full V16 | FA3 205 us | 237 us (loss) |

In E21 the attention kernel itself dropped from 1.34 to 0.97 ms per step, but the finer merge grew from 0.35 to
0.51 ms, so most of the saving went into the merge. The AMD write-up records "small individual gains" and keeps
both changes; the end-to-end evidence there is the fixed coding replays, not these screens. On the quality
side, E13 at batch 8 measured PPL 8.8700 -> 8.8256 and top-1 agreement 0.886 -> 0.883 against the teacher, which
is within run noise. Bitwise checks did not cover every case: in `attn-merge-isolated.txt` some intermediate q
values differ by 1 FP32 ulp (qmax 1.19e-7), while the FP8 codes, scales and BF16 bytes match exactly.

## Tradeoffs and pitfalls

- FMA contraction breaks exactness differently per architecture. The companion fusion (q_b RoPE in the GEMV
  epilogue) was 1 ulp off in about 700 of 4096 rotated values on sm_86 and exact on sm_120, so it stays off
  (`DSX_QB_ROPE=1` to enable). The merge fusion passed on both. Write explicit `fma_rn` chains where two paths must
  agree bit for bit.
- Per-head trigonometry costs more than sharing sin/cos across heads in a separate kernel. Fine at small batch,
  worth re-measuring at large batch.
- Finer splits move work into the merge. E21 doubled attention blocks but the merge grew by 0.16 ms, so tune split
  count and merge cost together.
- The first AMD timings overlapped weight loading and were thrown out as evidence. Time only after the model is
  resident.
- A fused gated combine is not a win everywhere. ScrashOff kept a variant only if it ran under 0.97x of FA3's time
  on that shape (twelve configs timed under CUDA graphs), and full V16 stayed on FA3.
- 168 MB of extra scratch at 128 rows for the fine-split layout on AMD.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ScrashOff/okc-muse-kernels](<https://github.com/ScrashOff/okc-muse-kernels>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)
- [One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate)](<../launch-fusion/fused-gated-attention-call.md>)
- [FMA contraction differences and explicit fma chains](<../numerics/explicit-fma-chains-rounding-match.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)

<!-- END GENERATED REFERENCES -->
