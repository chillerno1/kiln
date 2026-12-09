---
id: exact-fp32-router-bf16-hi-lo-split
name: Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores
category: gemm-gemv
secondary_categories:
  - moe
  - numerics
summary: Write each FP32 router weight as the sum of two BF16 numbers (hi = bf16(w), lo = bf16(w -
  hi)), multiply both against the BF16 activation on tensor cores and accumulate in FP32, so a 256 x
  8192 MoE router gets FP32-grade logits (about 3e-6 relative error) at tensor-core speed; the two
  halves can run as one stacked GEMM, as two B tiles into one accumulator, or K-concatenated, with
  the K-combine picked by row count.
hardware:
  - H200 SXM (sm_90a)
  - 8x H200 NVLink node
  - RTX 5090 (sm_120)
hardware_features:
  - mma.sync m16n8k16 BF16 with FP32 accumulate
  - wgmma
  - TMA
  - warp specialization
  - cluster DSMEM reduction
  - atomic ticket (last-arriver) split-K combine
  - CUDA streams
model_features:
  - FP32 MoE router 256 experts x 8192 hidden with sigmoid + bias top-8
  - MoE top-10 of 512 router (BF16 weights, FP32 activations)
  - near-tie top-k expert selection
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - exact-fp32-router-ffma-tiny-m
  - full-k-per-cta-small-m-gemv
  - token-count-kernel-dispatch
  - swap-ab-mma-sync-tiny-token-tiles
  - cluster-dsmem-split-k-combine
  - in-gemm-last-cta-split-k-reduce
  - last-arriver-split-merge-ticket
  - fused-router-topk-publish
  - fused-router-latent-projection-gemm
  - side-stream-graph-branches
  - cublaslt-hard-to-beat-dense-bf16-m128
  - l2-x-reread-model-skinny-gemm
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200, muse_bf16_proj board: router m128 / m256 17.2 / 18.5 -> 12.4 / 13.3 us (stacked
      cuBLAS, v16) -> router_wg m128 8.09, m256 11.18 us judged; router_mma m8 / 16 / 32 6.35 / 6.59
      / 6.68 us (v20, +1.5% on the judge)"
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "SGLang v0.5.23 on 8x H200, 62 routers in one CUDA graph: 14.8 -> 9.0 us at 16 rows, 16.5 ->
      9.9 at 136, 18.1 -> 15.1 at 512; bit-equal at 7 of 10 sizes, <= 3.2e-5 otherwise"
  - project: muse-serving
    status: experimental
    date: 2026-11-16
    result: "8x H200: -2.648 / -2.601 / -2.649 us per layer at 16 / 24 / 32 rows, bit-exact; kept at the
      component stage, frozen submission unchanged"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: cluster probe M16 19.0 / 22.6 us and M256 119.4 / 102.0 us vs a 7.10 us cold read of the
      same 8.39 MB; cuBLASLt variants missed the m128 <= 8.0 / m256 <= 9.5 us budget by > 40%
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "RTX 5090 prefill: 2.7e-6 relative error, top-10 equal to the FP32 decode router on all 300
      test tokens; router + shared gate 20% -> 4% of an 8K prefill"
lineage:
  origin: Error-compensated splitting of a higher-precision operand into a sum of lower-precision
    tensor-core operands is old (Markidis et al. 2018 did it for FP16 on Volta; CUTLASS and
    TensorRT-LLM ship 3xTF32 / BF16x3 variants). For Muse Spark the hi/lo router came from SGLang's
    reference model code, which runs the FP32 router as two BF16 GEMMs above 8 tokens; the challenge
    rules then explicitly allowed it at every batch size. The per-row-count kernels (router_mma,
    router_wg, the stacked and one-GEMM forms) were built in the project's Muse sessions; several
    OKC competitors built parallel versions.
  credit:
    - SGLang / LMSYS (reference Muse Spark model code)
    - Stefano Markidis et al. (KTH / ORNL)
    - NVIDIA TensorRT-LLM (BF16x3 / 3xTF32 router)
    - vjeux (Christopher Chedeau)
    - chenwainuo
    - lee101
    - infraax
    - iyerramji
    - ZhimaoL
    - NathenFernandes
    - Akshaysanthosh
    - Kushagrabainsla
    - ozgureyilmaz
    - bobrenjc93
    - the project's Muse team (Dev 2, Dev 5, Dev A)
    - the project's qfnx agent swarm
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/21356
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
    - https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://github.com/ozgureyilmaz/okc-muse-kernels
    - https://github.com/vjeux/okc-2026
    - https://lmsys.org/blog/2026-10-15-meta-muse-spark-open
---

## What it does

Muse Spark's MoE router is a 256 x 8192 matrix stored in FP32 (8.4 MB). Its logits go through sigmoid + bias and a
top-8, and the challenge judge checks them tightly: BF16 router weights alone fail the 0.01% bound, and about one
row in eight of the activation is a single power of two, which turns that output row into a scaled copy of a weight
column and forces the weights to be exact. An FP32 GEMM on CUDA cores is exact but becomes FFMA-bound past about 10
rows, and TF32 tensor cores are not precise enough.

The fix is to store each weight as two BF16 numbers whose sum is very close to the FP32 value:

```
hi = bf16(w)          // round to nearest
lo = bf16(w - hi)     // the rounding residual, also BF16
w ≈ hi + lo           // ~16 significant bits instead of 8
```

Then `x @ w ≈ x @ hi + x @ lo`. With a BF16 activation every product `x * hi` and `x * lo` is exact in FP32, and
the tensor core accumulates in FP32, so the only error left is the residual `w - hi - lo` (about 2^-17 relative per
weight) and FP32 summation order. Measured error is about 3e-6 relative (ozgureyilmaz's notes; qfnx 2.7e-6), which
passes the judge's router bound. The cost is twice the weight bytes of a BF16 matrix (the same bytes as FP32: 8.4
MB) and twice the MMAs, but on tensor cores instead of CUDA cores.

The same split works on the other operand. qfnx's Qwen3.8-Flash-Next router has BF16 weights and an FP32
activation, so it splits the activation instead: `x = x_hi + x_lo`, two BF16 GEMMs, FP32 sum.

## How it works

The arithmetic is fixed; the engineering is how to lay out the two halves and how to combine the K split, and the
best answer changes with the row count m (tokens). the project's Muse team ended with this dispatch on H200:

| rows m | kernel | layout of hi/lo | K combine |
|---|---|---|---|
| 1-4 (later 1-8) | router_ffma: plain FP32 FFMA, no split ([exact-fp32-router-ffma-tiny-m](exact-fp32-router-ffma-tiny-m.md)) | none | none (full K per CTA) |
| 4 < m <= 32 | router_mma: mma.sync m16n8k16 | hi and lo rows both in each K slice | in-kernel atomic ticket: the last CTA of each tile sums the partials |
| 32 < m <= 256 | router_wg: wgmma, x as A (tokens), hi and lo as two B tiles into the same accumulators | two B tiles per stage | 4 expert groups x 32 K slices, ticket-meet + distributed sum |

**Stacked GEMM (first version, v16, the tested revision).** Stack `[hi; lo]` as a 512 x 8192 weight, run one cuBLAS
GEMM with N = 512, then add the two 256-column halves in FP32. This replaced two separate GEMMs and took router
m128 / m256 from 17.2 / 18.5 to 12.4 / 13.3 us. It still pays a splitKreduce kernel and an elementwise add node
(about 2 us). Doing the add inside cuBLAS as `mm + addmm(out_dtype=fp32)` gained nothing over `mm + mm + add`.

**router_mma (m up to 32 and the first m128/256 attempt).** Each CTA owns 64 experts x all m tokens x a 256-wide K
slice, taking both the hi and the lo rows of that slice. Weights are the MMA A operand and x the B operand from
shared memory (swap-AB, so the 64 weight rows fill the M side); 8 warps = 4 expert row tiles x 2 token halves; FP32
accumulators take 64 registers per thread at m256. The grid is 4 x 32 = 128 CTAs. The planned combine was clusters of
8 CTAs along K reducing through DSMEM, then the 4 cluster partials meeting at a last arriver that sums them in
parallel. A run with the MMAs removed (NOMMA, loads kept) cut the math phase only from 3.0 to 2.3 us at m128: the
kernel is load-bound, not MMA-bound.

**router_wg (m 33-256).** A DeepGEMM-style SM90 mainloop with tokens as the wgmma A operand and the hi and lo halves as
two B tiles per stage feeding the same FP32 accumulators, so one pass over x covers both halves. TMA loads, split-K
over 32 K slices, router_mma's ticket meet and distributed sum for the combine. Its m256 trace: first k-block 2.6 us,
math 2.8, partial store 1.5, meet 1.3, distributed reduce 1.3, so about 4.1 us of the 11.18 us is the combine.
At m128 / m256 the router is combine-bound (3.1 / 4.9 us of combine).

Dev A's m128 router_wg variant (32 experts x 16 K slices, x1.124) could not run at m256 because it loads the whole K
slice up front, which needs 256-384 KB of shared memory. Dev B built a staged-K-ring version for m256 (Oct 27,
`bf16-claude-devB/pkg_r256.py` 8e93b41: a 5-stage ring of about 200 KB against 320 KB for all 8 K-blocks, the combine
shrunk from 32 to 16 partials, ring depth compile-time so variants whose slice fits keep their code). In-job against
pkgF's m256 router call it ran 10.80 us vs 11.22 (x1.045 [1.037, 1.053]), short of the Supervisor's 9.5 us kill line,
so it was reported as a kill with the option to bank it.

**One-GEMM forms in serving.** Stock SGLang v0.5.23 runs the router above 8 rows as two `torch.mm` calls (each
with its own split-K reduce) plus an add: 5 kernels. The serving team replaced the two hi and lo buffers with one
`[hidden, 2 x experts]` buffer (no extra memory), ran one `torch.mm` and added the two output halves. A later
"router fold" moved that add (same FP32 add order) and the top-k into the existing routing kernel body.

**K-concatenation.** Another layout concatenates hi and lo along K (`[hi | lo]`, K = 16384) and feeds `[x | x]`; the
FP32 accumulator then sums both halves for free. ozgureyilmaz's v011 did this with a fresh `[x, x]` built inside the
timed call; the cost is the extra activation copy (`CatArrayBatchedCopy` showed up in his m128/256 profile).

**Placement.** In the decode layer the router only depends on the post-attention hidden state, so the project's
decode_layer ran the split-K hi/lo Triton router on a side stream beside the pooler GEMM. At the all-shape mean it
was fully hidden (skipping it entirely changed nothing, v19), but at 1-token shapes the router chain became critical
again (v30 timelines: MoE started about 5 us late at decode 1), which is why the small-m kernels mattered.

## Why it fits the hardware and the model

H200 has about 67 TFLOP/s of FP32 FFMA and close to 1 PFLOP/s of dense BF16 tensor math. At m1 the router is
pure weight streaming (8.4 MB) and either path works; by m16-m256 FFMA is the bottleneck (vLLM's own kernel
comment says the shape goes FFMA-bound past m≈10), while two BF16 MMAs per weight cost almost nothing. The split
keeps the bytes the same as FP32 and moves the math onto the unit that has headroom.

It pays when the weight must stay FP32-exact (a rule, or a top-k with near ties) and the row count is large enough
that FFMA throughput matters. At very small m (1-4, and with care up to 8) a plain FFMA kernel with no combine is
faster ([exact-fp32-router-ffma-tiny-m](exact-fp32-router-ffma-tiny-m.md)). When the weight is natively BF16 and
only the activation is FP32 (qfnx), split the activation instead.

## Results

| project / source | hardware | case | before -> after |
|---|---|---|---|
| muse-kernel v16 | H200, pod judge-like | router m128 / m256, stacked [hi; lo] cuBLAS vs two GEMMs | 17.2 / 18.5 -> 12.4 / 13.3 us; v16 judge-like 1.1708x vs v11 1.1410x |
| muse-kernel router_mma (v20) | H200 | m8 / m16 / m32 | 6.35 / 6.59 / 6.68 us; v20 judged 1.2100x (+1.5% on the judge vs +2.75% on the pod) |
| muse-kernel router_wg (v21) | H200 | m128 / m256 | 12.4 -> 9.1 us at m128 (lab notes); judged m128 8.09, m256 11.18 us (+1.6%) |
| muse-kernel rk_m | H200 | m128 | 8.3 vs 9.4 us (-12%), but board_bf2 landed inside noise at 1.532 |
| muse-kernel decode_layer | H200 | T=256 router in the layer | Triton split-4 router 11.3 us + top-k 4.2 us; router_wg ties at 11.18 |
| muse-serving one-GEMM | 8x H200, SGLang v0.5.23, 62 routers in one graph | 16 / 136 / 512 rows | 14.8 -> 9.0, 16.5 -> 9.9, 18.1 -> 15.1 us per call; at 16,384 rows 227.1 -> 225.1 |
| muse-serving one-GEMM + pre-expert norm reorder | 8x H200 | cycle | -0.5 ms per cycle at 4 users, -0.55 at 16 / 32 users, 0 at 1 user (predicted from the per-layer savings) |
| muse-serving router fold | 8x H200 | 16 / 24 / 32 rows | -2.648 / -2.601 / -2.649 us per layer, bit-exact; early-turn 1-user pair +1.30%; kept at the component stage, not in the frozen submission |
| qfnx router_prefill | RTX 5090 | 8K-token prefill | router + shared gate 20% -> 4% of prefill; replaced an FP32 weight copy + SGEMM |

Rejected attempts, with the reason:

- **cuBLASLt-only router at m128 / m256 (attempt C, [revision omitted]).** hi GEMM + lo GEMM with beta = 1 into one FP32
  output, an Lt algorithm search including no-split configs, and a K-concatenated single GEMM. All missed the budget
  (m128 <= 8.0 us, m256 <= 9.5 us) by more than 40%.
- **Cluster split-K router probe (Dev A, 2026-10-26).** Ran 2.68x the time of a cold read of the same bytes (M16
  19.0 / 22.6 us, M256 119.4 / 102.0 us against a 7.10 us cold read of the 8.39 MB weight). The
  probe also showed that an 8.4 MB read really takes 7.1 us cold, not the 3.8 us a linear scale-down from a 16 MB
  read suggested: a single-kernel read has about a 5 us cold intercept, so small router cases were already near the
  floor.
- **FP32 GEMV router for T <= 32 in decode_layer.** 15-48 us vs about 9 us for the hi/lo split-K Triton router.
- **Router folded into the pooler GEMM (FP32 output, v10).** 1.467x vs v9 1.475x; small T slower.
- **Exact FP32 router at up to 32 rows in serving.** 15-16 us per layer slower (the kernel's split layout was sized
  for 8 rows); killed in favour of the hi/lo one-GEMM path above 8 rows.
- **wgr in the layer (lee101's two-B-tile kernel).** Lost inside the layer (T128 38.5 vs 35.5 us) because it needs
  128 resident CTAs while the pooler holds the SMs.

Competitor numbers that informed the work (H200, OKC boards; from read-only extraction of public repos on
2026-11-01): chenwainuo's warp-specialized one-node TMA router (warps 0-3 a consumer warpgroup, warp 4 lane 0
issuing 3 TMA boxes per stage, warp 5 zeroing the split-K buffer) ran m256 12.42 vs cuBLAS 14.85 us and m128 10.34
vs 11.49, judge -2.42 / -0.48 us (board 3293.9 -> 3278.6). It replaced a cp.async kernel (see pitfalls); chenwainuo
also measured a 1024-thread m=1 variant at -0.29 us, split-K at m=8 / 16 / 32 at -1.1 to -1.3 us, and pairing v2
reductions into v4 at -0.4 us, while tensor folding for the small m8 router lost 2.6 us. lee101's rr1 read the FP32
weight directly at m1 (a CTA per 1-2 rows, 512 threads, 3.96 us); his wgr kernel (hi and lo as two B tiles into one
FP32 accumulator, split-K) used a never-reset monotonic arrival counter (wait for the next multiple of S) instead of
resetting it. infraax's RPAR at T=1 (256 CTAs write FP32 partials, take an
`atomic_add(acq_rel, gpu)` ticket, the last CTA per tile sums in slice order and resets) took the router 11.8 ->
6.9 us but was worse at T=8-32 (19-24 us). One cuBLAS mm on `[W_hi^T | W_lo^T]` (N=512) + add measured m256 11.4
vs 17.7 us and M16 15.07 -> 9.48 us. ZhimaoL's 1-token hi/lo GEMV ran 8.3 us vs 13.5 us for the FP32 path.
NathenFernandes' v18 lineage (as extended by Akshaysanthosh and Kushagrabainsla) put hi/lo in one kernel at 12.3
vs 17.9 us at m128, and found that interleaving hi and lo along K into one dot product lost (0.47-0.57x); its
per-m router family ran m1 rr_scalar 2.8 us GPU time (3.80 judge; SGLang 10.50), m8 / m16 routertail_small 3.5 / 3.7
(4.18 / 4.04; SGLang 26.27 / 15.09), m32 TMA rr_kernel 4.1 (5.05) and m128 / m256 rwdl 5.8 / 7.7 (5.94 / 7.84).

## Tradeoffs and pitfalls

- **Not bit-exact FP32.** Two BF16 terms hold about 16 significant bits, not 24. The residual costs about 3e-6
  relative; if a rule demands true FP32, use three terms (TensorRT-LLM's BF16x3) or FFMA. Different FP32 summation
  orders also move logits: the serving one-GEMM was bit-equal at only 7 of 10 sizes (up to 3.2e-5 on logits up to
  9).
- **Keep the activation at the reference precision.** SGLang feeds the router an FP32 input and runs FP32
  `F.linear` up to 8 tokens, and BF16 hi/lo only above 8. alygg77 counted a BF16 router activation at T <= 8 as not
  following the reference, and one of the project's candidates (cand88b) fed BF16 h to the hi+lo router at every T; that had
  to be fixed before submitting, priced at about 3.8% on the v1s / v1f loads. The b1 router copy had to stay unrounded (5e-8
  error vs 2e-3 for a BF16 copy).
- **BF16 router alone breaks routing.** BF16 weights fail the 0.01% bound, and q4x's tensor-core router that
  rounded activations to BF16 produced near-tie expert mismatches against the CPU reference, which is why qfnx kept
  the FP32 decode router and used the split only in prefill. bobrenjc93 saw the same effect with plain E4M3 queries
  for attention/router scores (a judge routing-tolerance failure about once in 30 runs, near-tie top-8 flips in
  about 1 of 4,000 inputs) and fixed it with a hi + lo FP8 pair at about 1% cost. the project's own attention queries
  were plain E4M3 at the time (attention.cu L1662-1681), and the research sweep recommended a 28,800-input routing
  soak to check exposure.
- **Combine dominates at large m.** At m128 / m256 most of the remaining time is the split-K combine (3.1 / 4.9 us).
  Cluster DSMEM combines are limited by residency: at about 200 KB of shared memory only 15 eight-CTA or 30 four-CTA
  clusters fit, so the grid must stay at or below 120 CTAs.
- **Side-stream co-residency.** A router on a side stream competes with the pooler for SMs. infraax found the
  pooler's 147 KB/CTA blocked the router's 127 KB CTAs; shrinking the pooler to 74 KB cut main-stream idle 12.5 ->
  2.3 us at 2 <= T <= 8 for +1 us on the pooler (overlapped, the router took 13-21 us against 7 alone). Running the router concurrently with the pooler at 256 tokens stretched it from 11.3 to
  45-46 us (v39a), so router-first stayed at >= 256 tokens.
- **Strided views.** The router fold v2 fixed a singleton-stride bug: the hi and lo column views of the [2E] buffer
  have stride (512, 1), not (256, 1).
- **Old cp.async router.** A cp.async router stalled 3.7-11 us issuing into a full LSU queue before its first MMA;
  start-to-first-data stayed at about 2.2 us even with TMA (DRAM queueing of the 24 MB first wave). `prefetch.tensormap`
  was neutral. A fused router + top-8 Triton kernel lost 10%.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[TRTLLM-17146\]\[feat\] Add the Muse Spark Open decoder fast paths](<https://github.com/NVIDIA/TensorRT-LLM/pull/21356>)
- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [ozgureyilmaz/okc-muse-kernels](<https://github.com/ozgureyilmaz/okc-muse-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [SGLang and Miles Add Day-0 Support for Muse Spark Open](<https://lmsys.org/blog/2026-10-15-meta-muse-spark-open>)

## Related techniques

- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Fused router GEMV + top-k + shared-expert gate + activation publish](<../moe/fused-router-topk-publish.md>)
- [Router logits and latent/pooler projection in one GEMM launch](<./fused-router-latent-projection-gemm.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [L2 activation re-read model for m128/256 projection tiles](<./l2-x-reread-model-skinny-gemm.md>)

<!-- END GENERATED REFERENCES -->
