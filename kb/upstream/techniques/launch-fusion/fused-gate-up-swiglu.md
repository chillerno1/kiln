---
id: fused-gate-up-swiglu
name: Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - moe
summary: Compute the gate and up projections from one read of x and apply silu(g)*u before anything
  is written, either in one decode GEMV/GEMM kernel that keeps both accumulators per output row or
  in the W13 GEMM epilogue after repacking gate and up rows so each MMA tile holds matching pairs;
  wins at T=1 decode on RTX 3090 / 5090 in dsx, q4x and qfnx, but every epilogue version on the H200
  Muse prefill board lost to a standalone SwiGLU.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - H200 (sm_90a)
hardware_features:
  - dp4a INT8 dot products
  - mma.sync m16n8k32 INT8
  - mma.sync m16n8k16 BF16
  - cp.async.cg
  - GEMM epilogue register pairing
model_features:
  - SwiGLU shared expert
  - SwiGLU routed experts with gate/up concatenated as w13
  - SwiGLU with clipping limits
  - Hadamard-rotated T16 expert weights
  - sigmoid shared-expert gate
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - fused-projections-shared-input
  - swap-ab-mma-sync-tiny-token-tiles
  - producer-epilogue-activation-quant
  - deferred-rmsnorm-into-consumer-gemm
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - decode-small-kernel-fusion-sweep
  - explicit-fma-chains-rounding-match
  - shared-expert-overlap-with-cross-gpu-hop
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: F2 decode +0.3% (window 33, 2x RTX 3090, exact); prefill post-processing fusion 994.72 ->
      1,006.43 tok/s on an 8K prompt (controls without it 997.73 / 996.14), all 129,280 final logits
      match
  - project: q4x
    status: default
    date: 2026-12-05
    result: shared gate/up was 0.84 ms/step before the 8-warp rewrite (Wave 4 step 2); after-number not
      isolated
  - project: qfnx
    status: default
    date: 2026-12-08
    result: T=1 fused 16.1 vs 16.7 us on RTX 3090 (bit-identical); T=2..8 fused 19-35 us vs INT8 MMA
      18.7-19.2 us, so fused only at T=1 or batch-invariant mode; shared expert T=1 0.29-0.30 ->
      0.17-0.19 ms (RTX 5090 synthetic)
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "sw1 SwiGLU in W13 epilogue: W13 grouped GEMM 1,952.2 -> 2,122.2 us (+170, +8.7%), killed;
      Codex shared-pair fused G1 T753 +3.296%, T16384 +3.002% slower, rejected; register-pair
      successor +1.667% / +2.231%, rejected; tanh SwiGLU inconclusive"
lineage:
  origin: "Fusing gate, up and the GLU activation is standard practice (SwiGLU itself is Shazeer's
    GLU-variants FFN). The decode kernels in dsx, q4x and qfnx are original to the project's
    projects (no outside source cited). The epilogue-repack designs on the Muse board came from
    public OKC repos: lee101's 16-row [8 gate | 8 up] repack and Aravind-11's swap-AB GEMM1 +
    SiLU*up kernel."
  credit:
    - the project team + dsx agents (F2, DSX_T16_FUSED_POST_GU)
    - the project team + q4x agents
    - the project team + qfnx agent swarm (dense port agent)
    - Muse kernel team (Dev B sw1, Dev D pricing, Codex team G1)
    - lee101
    - Aravind-11
  confidence: medium
  source_urls:
    - https://github.com/Aravind-11/muse-moe-w4a16
    - https://github.com/lee101/openkernels
---

## What it does

A SwiGLU MLP or expert computes `h = silu(x W_g^T) ⊙ (x W_u^T)` and then `y = h W_d^T`. Run naively that is three
kernels (gate GEMV, up GEMV, activation) plus two intermediate vectors of width `inter` written and read back, and
x read twice. Fusing gate, up and the activation means x is read once, both dot products for an output index are
accumulated side by side, and only the activated `h` is written. At decode the gain is mostly launches; in prefill
the hope is to drop the `[T, 2*inter]` intermediate and the activation kernel.

## How it works

**Decode GEMV, one warp per output row (q4x `shared_gu_swiglu_q8_t1`, qfnx `shared_expert_fused`).** Grid
`ceil(inter / 4)`, 128 threads, so each warp owns one output index r. The weights stay as two separate Q8 matrices
(INT8 values with an FP16 scale per 32); the warp walks K in 16-byte chunks, loads the gate row chunk, the up row
chunk and the shared Q8 x chunk, and does `dp4a` on both:

```
for i in lane*16 .. K step 512:
    wg = gate[r][i:i+16]; wu = up[r][i:i+16]; xr = xq[i:i+16]   # int4 loads
    ig = dp4a x4(wg, xr);  iu = dp4a x4(wu, xr)
    ag += d_g[r][i/32] * xd[i/32] * ig;  au += d_u[r][i/32] * xd[i/32] * iu
g = warp_sum(ag); u = warp_sum(au)
if lane == 0: h[r] = silu(g) * u
```

**Small-T tensor-core version (q4x `shared_gu_swiglu_q8_mma_t8`, T = 2..8).** 8 warps, double-buffered 128-byte
`cp.async.cg` loads, `mma.sync.m16n8k32` INT8, alternating gate (stage 0) and up (stage 1) tiles in
`s_w[8][2][16][144]` (36 KB, reused for the gate/up accumulators before the activation). This is the kernel
`model.rs` dispatches for T = 2..8. q4x also carries a dp4a variant for T = 2..8 (`shared_gu_swiglu_q8_t8`, 128
CTAs with 512-byte coalesced loads per warp; its source comment claims "~5 us vs 18 us" against the MMA kernel's 32
CTAs), which is loaded but not on the dispatch path, and an INT4_G128 8-warp version
(`shared_gu_swiglu_i4g128_mma_t8`, 20 KB smem) for the DFlash2 drafter's gate/up weights.

**qfnx dispatch.** At T=1 or in batch-invariant mode, the fused-rows kernel; at T >= 2 the unfused INT8 MMA path,
because the fused kernel was slower there. The down projection then applies the shared expert's sigmoid gate
scalar in its epilogue.

**dsx.** Step F2 runs the shared expert's gate, up and SwiGLU as one launch (and folds wo_a's output rounding into
its GEMV epilogue). In prefill, `DSX_T16_FUSED_POST_GU=1` fuses the routed experts' post-GEMM work into one launch:
sum the split partials, apply the 128-point Hadamard and per-row scale of the T16 format
(`had128(sum_s part) * svh`), then
`h = bf16(silu(min(g, lim)) * clamp(u, ±lim) * w_j)` with the model's clipping limit and routing weight, removing two
launches per routed expert.

**Prefill GEMM epilogue (Muse attempts).** With w13 stored as `[gate; up]`, gate row i and up row i land in
different tiles, so an epilogue cannot pair them. The fix is to repack at prepare time so every 16-row MMA tile
holds 8 gate rows and the 8 matching up rows (lee101); then rows g and g+8 of one accumulator fragment are a
(gate, up) pair, SwiGLU finishes in registers, and the epilogue stores a half-height D. lee101 also paired lanes l
and l^4 with a shuffle to build bf16x2 stores. Aravind-11's W4A16 GEMM1 puts weights on the M side of
`mma.sync.m16n8k16` and tokens on N (swap-AB); one warp owns 16 gate rows and the matching 16 up rows, so
SiLU*up also finishes in registers.

## Why it fits the hardware and the model

At decode the shared expert is a pair of skinny GEMVs over the same x, so one pass with two accumulators halves x
traffic and removes two launches; on a 3090 that is worth about half a microsecond per call at T=1. Beyond T=1 the
fused rows kernel loses to a proper tensor-core GEMM (qfnx measured 19-35 us fused vs 18.7-19.2 us MMA at T=2..8),
so the right design is either a fused MMA kernel (q4x's t8) or no fusion.

The epilogue form needs the accumulator layout to pair gate and up. QuACK's gated epilogue (`acc_pair`) pairs
adjacent accumulator registers, i.e. adjacent kernel-N columns; in the Muse W4 swap-AB path kernel N is tokens, so
it would pair two tokens, not gate and up. A real fused version needs a custom CuTe epilogue pairing rows g and g+8,
a per-expert `gs13` scale and a half-height store. CUTLASS EVT works per element and keeps the output width, so it
cannot express this.

## Results

| project | conditions | result |
|---|---|---|
| dsx F2 | DeepSeek-V4.1-Flash decode, 2x RTX 3090 + i7-12700K, window 33 | +0.3%, exact, on by default |
| dsx DSX_T16_FUSED_POST_GU | 8K-token prompt prefill, 2x RTX 3090, 8K chunk, 256K context allocation | 994.72 -> 1,006.43 tok/s; closing controls without it 997.73 / 996.14; all 129,280 final logits and 64-token forced-continuation fingerprints match; opt-in |
| q4x shared_gu_swiglu | Qwen4-35B-A3B on RTX 3090 | shared GU was 0.84 ms/step before the 8-warp rewrite; part of Wave 4 step 2, not isolated |
| qfnx shared_expert_fused | Qwen3.8-Flash-Next | T=1: 16.1 vs 16.7 us on RTX 3090, bit-identical; T=2..8: fused 19-35 us vs MMA 18.7-19.2 us; shared expert T=1 0.29-0.30 -> 0.17-0.19 ms on an RTX 5090 synthetic run |
| Muse sw1 (Dev B) | H200, prefill_layer case 5, first turn | 0.978 sliding / 0.986 full at ctx0, past the 30 us kill line; window 8,773.8 -> 8,976.8 us; W13 grouped GEMM 1,952.2 -> 2,122.2 us (+170, +8.7%); compaction 216.3 us vs SwiGLU 179.9 us; W2 unchanged (1,007 us); best case for stage (b) ~-45 us net; sw2 cancelled |
| Muse QuACK-epilogue SwiGLU (priced) | H200, v43 traces | removing SwiGLU moves W2's start only to dab2's end: -21 us sliding, -29 us full at turn 4, ~0-5 us at turn 1; ~+0.5% on the geomean, under the 1% line; not built |
| Muse Codex shared-pair fused G1 | H200, T753 / T16384 sliding | 792.352 -> 818.470 us (+3.296%), 9,149.760 -> 9,424.478 us (+3.002%); register-pair successor +1.667% / +2.231%; both rejected |
| Muse chunked standalone SwiGLU (v46s), tanh-sigmoid SwiGLU | H200 | v46s killed; tanh 760.704 -> 760.051 us and 9,052.928 -> 9,060.929 us, inconclusive |
| lee101 (external) | prefill MoE, lee101's own notes | removing the act2 kernel worth 14-210 us; the l / l^4 bf16x2 store pairing targeted a W2 epilogue that was 7-13% of span |
| Aravind-11 (external) | H200, Muse W4A16 MoE board | 1.629x board (D1 47.5, D16 120.3, D32 154.8, V8 96.8, V128 246.7, V256 327.6 us) |

## Tradeoffs and pitfalls

- The fused decode kernel only wins at T=1 (or when batch invariance needs one kernel shape for every T). Dispatch
  on T; qfnx keeps both paths.
- The Muse prefill fused G1 lost because removing the global `h` intermediate and one launch did not pay for shared
  pair reads, compact staging, extra synchronization, masks and SFU work inside persistent G1 CTAs. Removing SwiGLU
  only helps if W2 can actually start earlier; in the Muse traces another kernel (dab2) held the SMs after W13
  anyway.
- Library epilogues pair the wrong registers under swap-AB; check which accumulator elements are neighbours before
  planning an epilogue fusion.
- Interleaving gate/up rows at load changes the weight layout every other consumer sees (LoRA, quant tools, tuning).
- Clipping models (DeepSeek-V4.1's `silu(min(g, lim)) * clamp(u, ±lim)`) need the limits inside the fused epilogue,
  and the fused path must keep the reference rounding order to stay exact (dsx kept bit-equal logits).
- The standalone SwiGLU it targets on the Muse prefill board is ~180 us at first turn and 42 / 48 us (sliding / full) at turn 4
  in the v43 traces, and it also delays W2's start; that ceiling is why the pricing came out near +0.5%.
- lee101's notes from the same prefill work list neighbouring tricks that did not all pay: a 2-CTA TMA multicast with
  per-warp `mbarrier.arrive.release.cluster` ran 3x slower per stage, and plain `mbarrier.arrive.shared::cluster`
  fixed that but still lost (523 vs 455 cycles); they also used setmaxnreg (producer 32/40, consumers 112-232) and
  an mbarrier watchdog (2^22 polls, then an error flag).
- Aravind-11's GEMM1 decodes W4 with `AND 0x81C081C0` plus funnelshift rotations 3 and 6, turns the E4M3 scale into
  bf16x2 through a LUT code (`b*0x00100010 + 0x58805880`, i.e. scale*2^60) and applies gs*2^66 in the epilogue, feeds
  tiles from a 5-6 stage cp.async ring and takes its work list from `moe_align_block_size`.
- Aravind-11's first swap-AB attempt was 4-8x slower than Marlin, and atomic split-K measured 0.982x, so it stayed off.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Aravind-11/muse-moe-w4a16](<https://github.com/Aravind-11/muse-moe-w4a16>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)

## Related techniques

- [Fuse projections that share an input into one launch](<./fused-projections-shared-input.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [FMA contraction differences and explicit fma chains](<../numerics/explicit-fma-chains-rounding-match.md>)
- [Early ROUTE signal to overlap the shared expert with the cross-GPU expert hop](<../multi-gpu/shared-expert-overlap-with-cross-gpu-hop.md>)

<!-- END GENERATED REFERENCES -->
