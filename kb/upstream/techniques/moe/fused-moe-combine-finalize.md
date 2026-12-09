---
id: fused-moe-combine-finalize
name: Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)
category: moe
secondary_categories:
  - launch-fusion
  - multi-gpu
summary: Fold the MoE tail (summing per-expert or per-device partial outputs with router weights,
  any post-expert norm, the shared expert, the residual or hyper-connection update and the next
  norm) into one kernel, into the expert GEMV's last-arriving block, into the next GEMV's prologue,
  or into the all-reduce, instead of separate reduce / combine / norm / copy launches that each
  round-trip the hidden state through global memory; several projects won with it, and many deeper
  folds on the Muse decode board lost.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K AVX-VNNI + 128 GB DDR4-3200 (dsx CPU partials)
  - H200 (sm_90a)
  - H200 SXM 8x NVLink node
  - B200 (SGLang FP4 MoE reference)
hardware_features:
  - __threadfence + atomicAdd last-block arrival
  - red.release / ld.acquire last-arriver counters
  - PDL (griddepcontrol)
  - thread block clusters + DSMEM
  - push all-reduce (SGLang custom AR v2)
  - 16-byte stores
model_features:
  - per-(token, expert) post-expert RMSNorm before the weighted top-8 combine (Muse)
  - hyper-connections (DeepSeek-V4.1, Qwen4)
  - shared expert
  - partials from GPU0, GPU1 and CPU
  - deferred CPU experts
  - SwiGLU experts with Hadamard-rotated in/out (T16)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Muse Spark challenge model (decode_layer)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - last-arriver-fused-moe-finalize
  - bulk-reduce-topk-combine
  - fused-allreduce-residual-rmsnorm
  - hyper-connection-fusion
  - expert-deferral-one-layer-late
  - dp4a-int8-expert-kernels
  - in-gemm-last-cta-split-k-reduce
  - cluster-dsmem-split-k-combine
  - cooperative-finalize-grid-barrier
  - early-eot-output-gate
  - pdl-chain-vs-megakernel
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "combine_post (GPU0 + GPU1 + CPU partials, deferred injection, 16-byte post copy in one
      launch): +0.6% decode, exact; fused t16d_post_gu / t16d_post_down cut 7 -> 4 launches per
      layer per GPU (-288 launches/step)"
  - project: q4x
    status: default
    date: 2026-12-05
    result: Down-reduce folded into combine + HC + RMSNorm + Q8 emission; shipped in Wave 4 step 3
      (moe_trellis 6.27 ms aggregate target) but not timed on its own; RTX 3090
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Last-block post-processing in the gate_up and down GEMVs; part of T16Fast 1.86-2.33x on
      t16_bench, RTX 3090
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v72 chunked finalize at M > 132 (2 CTAs/SM): v32 sliding x1.0065, full x1.0038, kept;
      fusion b1 skip bound +2.1%; post-MoE cluster fold (S1) and a dozen finalizer rewrites lost
      (-0.05 to -3.0%); H200"
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: "Repaired FAR: +0.28% / -0.71% at 16 / 32 users, kept at the 16-row cutoff; Triton
      post-expert norm at all sizes 27-45 -> 1.9-5.2 us at 1-31 tokens (fork measurement); 8x H200"
lineage:
  origin: A family, not one origin. The dsx, q4x and qfnx combine kernels are the project's projects'
    own; the last-arriver pattern is the CUDA threadFenceReduction idiom, also used by DeepGEMM and
    MonoMoE; SGLang's fused finalize + all-reduce (#46724, Blackwell) and ischencheng's SGLang fork
    (fused post-expert norm at small T) supplied the serving versions; OKC competitors chenwainuo,
    tommyyliu, bigboateng and infraax published finalize fusions for the Muse kernel board; advprop
    documented SGLang's FP4 MoE shuffle+combine fusion.
  credit:
    - the project team + dsx / q4x / qfnx agents
    - SGLang maintainers (#46724)
    - ischencheng (SGLang fork 7a4f0b9)
    - DeepSeek (DeepGEMM)
    - MonoMoE authors
    - chenwainuo, tommyyliu, bigboateng, infraax (OKC teams)
    - advprop (Substack)
    - "Muse team: Dev B (bundle3, FAR2), Dev 5 (fusion b1), hj Codex lanes"
  confidence: high
  source_urls:
    - https://advprop.substack.com/p/the-142-tflops-gap-why-fp4-moe-kernel
    - https://arxiv.org/abs/2609.04244
    - https://github.com/chenwainuo/okc
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/ischencheng/sglang.git
    - https://github.com/sgl-project/sglang/pull/46724
---

## What it does

After the experts run, a MoE layer still has a tail of small, dependent steps: sum the k expert outputs with their
router weights (or sum the partials that different GPUs and the CPU produced), apply any post-expert norm, add the
shared expert, update the residual or hyper-connection streams, and produce the next layer's normalized (often
quantized) input. Written as separate kernels, each step reads and writes the hidden state in global memory and pays a
launch, which at batch 1 costs more than the arithmetic.

Fusing that tail is the technique. Where the fusion goes depends on the engine: a single combine kernel after
all partials arrive (dsx, q4x), the last-arriving block of the expert GEMV itself (qfnx, Muse fusion b1), the prologue
of the next GEMV (Muse fusion b1 at T <= 8), or the all-reduce that already crosses GPUs (Muse serving FAR).

## How it works

**Single combine kernel after cross-device partials (dsx combine_post).** dsx's experts for one layer are split
across GPU0, GPU1 and the CPU. `combine_post` waits for every flag via stream waits, then one launch reads all partial
slots, including the `y_cpu2` / `y_cpu3` slots of the previous layer's deferred CPU experts, applies `hc_add_post`
with the deferred layer's own hyper-connection post weights, and writes the residual streams with 16-byte stores.
dsx's T16 path also fused the expert post-processing (`t16d_post_gu`, `t16d_post_down`), cutting 7 to 4 launches per
layer per GPU.

**Combine with HC + norm (q4x moe_combine_hc_and_norm).** Instead of `moe_trellis_down_reduce` writing a reduced
hidden and a combine kernel reading it, q4x's combine kernel reads the per-expert down outputs, applies the top-8
weights, adds GPU1's BF16 or Q8 write-combined return and the shared-expert output, then does the hyper-connection
update, RMSNorm and Q8 emission for the next layer.

**Last-arriving block (qfnx T16Fast).** Each (job, 128-output group) has an arrival counter. Blocks write outputs,
`__threadfence`, `atomicAdd`; the last arrival resets the counter, reads the group's outputs in a fixed order and runs
the post work (`T16F_POST_GU`: gate/up finish, SwiGLU, `suh_down` scaling, Hadamard, int8 quantization of down's input;
`T16F_POST_FINISH`: `svh * H128`). The fixed read order keeps results independent of block scheduling. The table
holds up to 256 jobs x 32 group slots.

**Muse finalize designs.** The Muse MoE output is `m = sum_e w_e * rmsnorm(expert_e(x)) * (1 + post_expert_norm)`, so
each (token, expert) needs its own sum of squares before the weighted sum.

- *Chunked finalize at M > 132 (v72, from Dev B's bundle3):* a small `moe_finalize_c2<false>` kernel, 64 registers,
  0 spills, 512 B shared memory, built for 2 CTAs per SM. Kept as the new base.
- *Fusion b1 (spec for Dev 5):* delete the `moe_finalize` node. At T <= 8, each unpooler `gemv12` CTA, after its
  `griddepcontrol.wait`, builds its K-slice of the combined output
  `y[t,k] = sum_r g_r * rsqrt(ss[r]/4096 + eps) * (1 + w[k]) * y_r[k]` by reading only `y_r[:, kslice]` from L2; its
  weight stream before the wait is unchanged. The per-route sum of squares comes free at m=1 (each CTA reads full route
  rows anyway); at T=8 a per-(route, row-block, N-tile) last-arriver in GEMM2 (`red.release` on a tile counter after
  the y atomics; the last arriver `ld.acquire`s, reads the tile back and `red.add`s its sum of squares). At T > 8, a
  per-route counter lets the CTA that completes a route read its 16 KB fp32 row from L2 and `red.add`
  `g * scale * (1 + w) * y` into an fp32 token accumulator; a per-token counter of finished routes lets the last one
  convert to BF16 for cuBLAS. Counters use parity flips, so no memset node is needed (the MonoMoE / DeepGEMM pattern).
- *Small-batch fusions in competitor repos:* chenwainuo fused finalize; tommyyliu used a per-token Triton finalize;
  bigboateng a slot-parallel rstd plus PDL combine. Along with it, capping SGLang Marlin's `block_size_m` at
  `min(stock, 16)` for M <= 256 avoids padding each expert to 64 rows (`block_size_m = 64` re-reads 28 MB per M-block;
  bs256 ran at 0.84 TB/s).

**Serving (SGLang).** Below 32 tokens SGLang's Muse post-expert norm + top-8 weighted sum ran as about 8 eager ops, and
a Triton kernel above. ischencheng's fork forced the fused kernel at every size (`_MIN_TOKENS_FOR_FUSED = 1`), so verify
batches of 8-24 rows also use `fused_post_expert_norm_weighted_sum`. FAR enables SGLang's fused post-expert finalize +
2-shot push all-reduce (Blackwell-only in v0.5.23, cf. upstream [#46724](<https://github.com/sgl-project/sglang/pull/46724>)) on Hopper for up to 16 tokens at TP8, which
covers every 1-user verify. On B200, SGLang's FP4 MoE fuses input/output shuffles with the top-k weighted sum
(`apply_shuffle_mul_sum`) for 5 launches per pass against vLLM's 7 (advprop's write-up).

## Why it fits the hardware and the model

At decode, every byte the tail touches is already in L2 (the Muse notes measured the post-MoE window at 3.6% DRAM
utilization), so the cost is launches, PDL waits and dependent reductions. Fusion removes launches and global
round-trips. Models with a per-expert post-norm (Muse) or hyper-connections (V4.1, Qwen4) have more tail steps, so more
to fuse. Multi-device partial sums (dsx's GPU0 + GPU1 + CPU, Muse's TP8 all-reduce) make the combine a natural sync
point to hang the rest on.

It stops paying when the fused kernel's work layout is worse than the separate kernels': the Muse decode board showed
that once the tail is three dependent reductions across PDL boundaries with everything in L2, the existing kernels are
a local optimum, and folding them into one cluster kernel or a grid-barrier kernel lost.

## Results

| Project | Variant | Result | Conditions |
|---|---|---|---|
| dsx | combine_post (step C) | +0.6% decode, exact | 2x RTX 3090 + i7-12700K, window 33 |
| dsx | fused t16d post kernels | 7 -> 4 launches per layer per GPU (-288 launches/step) | T16 |
| qfnx | last-block post in T16Fast | part of 1.86-2.33x on t16_bench | RTX 3090 |
| q4x | moe_combine_hc_and_norm | not isolated; shipped in Wave 4 step 3, whose -30% / -1.00 ms/step came from the separate moe_trellis_inner_mma_mul1_t8 expert kernel; the same step added a block-32 Q8_0 PCIe exchange to this kernel to halve GPU1's 28.3 us/layer transfer | 2x RTX 3090, Qwen4-35B-A3B |
| muse-kernel | v72 chunked finalize at M > 132 | v32 sliding x1.0065, full x1.0038; kept | H200 decode_layer |
| muse-kernel | fusion b1 | predicted x1.017 (T <= 8 alone x1.010); skip bound x1.023 (measured +2.1%); older base folding finalize into the unpooler +7.8 / +1.5 us, rejected then | H200 |
| muse-kernel | S1: finalize + unpooler + finish in one 16-CTA cluster kernel with DSMEM reductions (0.21-0.25 us hops) | nine attempts, five layouts: every correct fold lost paired timing; earlier global last-CTA variants +12-14 us; upper bound if the three nodes cost nothing 3.88 board % (knockout 1.31% at T <= 8); corrected knockout bound 3.4-3.8 us at d1/v1 | H200, Nov 3 |
| muse-kernel | finalizer rewrites (chunked c2, warp-factor c2, two-pass / position-published, published reader route positions, two warps per route, whole-CTA sequential, shared staging, expert-ready, bulk-DMA staging) | -1.31%, -0.96%, -2.44%, -1.705 / -1.174% at M16 / M32 (-0.697 / -0.386% with coherent preloads), -0.05 to -0.13%, -0.26 to -0.37%, -0.93 / -0.49%, -1.79 to -2.97%, ~0.992; all rejected | H200 |
| muse-kernel | per-expert-ready normalizers overlapped with the MoE | -1.24 / -0.74% at WGS 18x96; parallel route normalization 0.949-0.981 | H200 |
| muse-kernel | post-FFN norm_residual fused into the unpooler via an in-kernel grid barrier (infraax idea) | 10.0 vs 10.0 us; barrier-free last-CTA variant 10.7 us | H200 |
| muse-kernel | older bases: position-free finalize, chunked finalize > 132, M=1 bitset routing | bitset routing bs1 34.6 -> 30.4 us; superseded | H200 |
| OKC competitors | chenwainuo fused finalize | 1.46x / 1.29x / 1.23x at M = 1 / 8 / 16 | their measurements |
| OKC competitors | tommyyliu finalize | 3.0-3.3 us, -8.8 to -16.9% at T <= 16; Marlin cap 16: -9.8 to -16.2% at T128/256 (cap 8: +7.7% worse) | their measurements |
| muse-serving | Triton post-expert norm at all sizes | fork: 27-45 -> 1.9-5.2 us at 1-31 tokens; ours eager 38-50 vs fused 7-9 us; priced ~-1.0 ms/step at c=1 | 8x H200 |
| muse-serving | FAR2 (fused finalize + push AR, <= 16 tokens) | +0.28% / -0.71% at 16 / 32 users, kept; 24 / 32-row extension saved medians 2.60 / 1.56 us but ranges overlapped, killed | 8x H200 |
| SGLang (B200) | FP4 MoE shuffle + combine fusion | 1.34-1.84x faster than vLLM at batch 1-16 (attribution not separated) | advprop, GPT-OSS-20B NVFP4 |

## Tradeoffs and pitfalls

- **A decode-only fault can pass teacher-forced checks.** The first FAR enable (speed2) broke the two BF16 edge
  layers: 4 of 13 1-user requests collapsed to 1.2-1.3 tokens per verify and ended in runs of 135-164 `<|eot|>` tokens,
  while teacher-forced agreement passed, because TF scores prefill only. Any change to a decode or small-batch path
  needs a per-request output gate (LESSONS 97-98). FAR2 fixed the BF16-layer handling.
- **Split-K breaks epilogue sums of squares.** Fusion b1's first design summed partial squares in GEMM2's epilogue,
  which is wrong wherever GEMM2 splits K (ksplit2 = 4 at M <= 8, 2 at M <= 32), because CTAs hold K-partials.
- Changing the sum-of-squares order changes rounding; check a per-row 5x error bound at T = 1 / 8 / 256.
- Read last-block outputs in a fixed order to stay deterministic; reset arrival counters in the last arrival (or use
  parity flips) so no memset node is needed per graph replay.
- Register and occupancy budgets bite: the per-expert-ready normalizer at 5x96x32 left 1,024 registers in two SMSP
  partitions, too few for a 79-register warp.
- The Muse traps file's rule: the existing finalizer is a local optimum; do not repeat chunking, geometry or
  notification-placement-only retunes without a new overlap mechanism.
- A grid barrier inside a fused kernel needs every CTA co-resident; infraax's version bounded the spin at 2^19 polls so
  a non-co-resident CTA produces a wrong answer instead of a hang, with a `prepare()` self-check.
- Marlin's default `block_size_m = 64` pads each expert to 64 rows at small M; cap it at 16, but 8 is worse.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [The 142 TFLOPS Gap: Why FP4 MoE Kernel Engineering Matters on Blackwell](<https://advprop.substack.com/p/the-142-tflops-gap-why-fp4-moe-kernel>)
- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [ischencheng/sglang](<https://github.com/ischencheng/sglang.git>)
- [\[Perf\] \[NVIDIA\] muse-spark-open: Fuse MoE finalize with the 2shot_push all-reduce](<https://github.com/sgl-project/sglang/pull/46724>)

## Related techniques

- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [TMA bulk-reduce top-k combine](<./bulk-reduce-topk-combine.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<./dp4a-int8-expert-kernels.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Per-request early-EOT output gate vs stock](<../methodology/early-eot-output-gate.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)

<!-- END GENERATED REFERENCES -->
