---
id: pdl-weight-preload-before-wait
name: "PDL: stream the consumer's weights before griddepcontrol.wait"
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: A PDL-launched GEMV/GEMM issues its weight loads (TMA or cp.async into shared-memory ring
  stages, registers, or the whole one-wave share) before griddepcontrol.wait and reads activations
  only after it, so its weight stream overlaps the producer's tail; the depth that pays depends on
  whether DRAM is idle while the producer finishes.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
  - B200 / B300 / GB300 (published numbers)
  - Rubin / DGX Spark (TRT-LLM GLM-5 kernel, read only)
  - RTX 5090 (sm_120a, proposed only)
hardware_features:
  - programmatic dependent launch (griddepcontrol.wait / launch_dependents)
  - TMA (cp.async.bulk.tensor) into smem ring stages
  - mbarrier
  - register file + smem capacity (256 KB regs + 228 KB smem per H200 SM)
  - cp.async.bulk.prefetch.L2
  - CUDA graphs
  - CUTLASS sm90 collectives with GDC
model_features:
  - token-independent dense projection weights (o 16.8 MB, router 8.4 MB, unpooler slice 8.4 MB) at
    T <= 8
  - serial glue kernels (norms, route) between projections at batch 1
models:
  - Muse Spark challenge model (decode_layer)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - pdl-trigger-wait-placement
  - pdl-edge-selection-co-residency
  - pdl-chain-vs-megakernel
  - l2-weight-prefetch-into-idle-bubbles
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - activation-before-weight-flood
  - early-expert-weight-tma-before-routing
  - vllm-dsv4-hopper-specialized-decode
  - hazy-paged-smem-megakernel
  - cohere-moe-megakernel
  - trtllm-decode-schedule
  - in-gemm-last-cta-split-k-reduce
  - lab-to-engine-transfer-pitfalls
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200: PDL unpooler n1024 adds 4.35-4.45 us behind a producer vs 5.79-5.89 plain (m1),
      5.06-5.25 vs 6.37-6.59 (m8); 2 pre-wait stages is the tuned depth (4 stages +3..+8 us, 6
      +0.5..+1.5, 8 +0..+1.6 in the layer); CUTLASS-GDC variant (a) layer x1.0067, variant (b)
      killed (+0.3..+1.2 us); in a synthetic idle-DRAM bubble 8 stages recover 2.43 of 4 us"
  - project: sass
    status: planned
    date: 2026-10-13
    result: unmeasured; targets the 4-8% decode gap to cuBLAS on RTX 5090 (about 1 us of TMA ramp and
      tail on a 20 us transfer)
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: "T16 unpooler: 1 stage loses ~.9%; 3 vs 2 stages 1.0094/1.0077; 5 vs 3 1.0041/1.0050; static
      5 as a constant 1160 -> 920 instructions 1.0011/1.0018"
lineage:
  origin: "NVIDIA TensorRT-LLM min-latency kernels (bf16_gemv_pdl.py; llama4 GEMVs that load or
    L2-prefetch the whole weight share before cudaGridDependencySynchronize; tinygemm2 weight-loader
    warps that never wait) and SGLang's Muse Spark router_gemm (whole FP32 router weight in
    registers before PDLWaitPrimary). The persistent-kernel form (loader warps that never wait on
    the dependency) is HazyResearch's Megakernels, Cohere's megakernel and vLLM PR #64893. Depth
    limits, the bubble rule and the CUTLASS-GDC subclass are Muse-team measurements; '2 stages is
    optimal' was found independently by alygg77."
  credit:
    - NVIDIA TensorRT-LLM team
    - SGLang (sgl-project)
    - HazyResearch
    - Cohere
    - "vLLM (PR #49791, PR #64893 authors)"
    - FlashInfer
    - alygg77
    - Kushagrabainsla
    - Ranoobaba
    - Ash Hart (TensorFold)
    - Muse kernel team (Dev 2, Dev 5, Dev 6, Dev A, smallt lane)
  confidence: high
  source_urls:
    - https://cohere.com/blog/megakernels
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
    - https://github.com/Ranoobaba/okc-campaign
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/ashhart/TensorFold/releases
    - https://github.com/flashinfer-ai/flashinfer/pull/6552
    - https://github.com/sgl-project/sglang
    - https://github.com/vllm-project/vllm/pull/49791
    - https://github.com/vllm-project/vllm/pull/64893
    - https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
    - https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode
---

## What it does

At batch-1 decode a transformer layer is a serial chain of short kernels, and each boundary exposes the next
kernel's weight-stream ramp: launch, barrier setup, the first TMA round trip, and the time before DRAM is busy
again. Under programmatic dependent launch (PDL) the next kernel's CTAs can be resident before the previous kernel
finishes. Weights do not depend on the previous kernel, so the dependent can issue its weight loads at once and call
`griddepcontrol.wait` only before it touches the activation. The weight stream then overlaps the producer's tail, and
by the time the activation is ready part of the weight is already on chip.

How much a boundary hides is bounded by the consumer's weight bytes held on chip when the wait returns. A
shallow smem ring that holds one or two stages per CTA gives about 0.4 us, which is what Dev 5's first A/B saw and
matches the published 0.4-0.5 us per plain PDL edge. To hide more, the consumer has to hold more: the whole one-wave
weight share, as in TRT-LLM's `bf16_gemv_pdl`, or deep staging into a window where DRAM is idle. Staging during a
window where the producer saturates DRAM loses.

## How it works

**Structure.** Split the loads by dependency, not by warp role alone.

- Weight-loader warps (or the TMA producer warp) start filling ring stages at kernel entry and never call
  `griddepcontrol.wait`.
- Only the activation-loader warps wait. The activation `x` is loaded one ring stage at a time into the same slot as
  that stage's weights, with its own mbarrier that only the compute warps wait on, so the first MMA needs only stage
  0's `x` tile. TRT-LLM's tinygemm2 does this with warps 4-7 issuing weight TMA, warps 8-11 issuing activation TMA, and
  only the activation warps calling `cudaGridDependencySynchronize()`, so the weight warps fill all 16 x 4 x 2 KB =
  128 KB of stages at once.
- Simpler GEMVs load the whole weight row into registers before the wait (TRT-LLM `llama4Bf16Bf16Gemm.cu:51-63`), or
  issue `prefetch.global.L2` of the CTA's whole weight share before it (`llama4Fp8Bf16GemmPerBlockTemplate.cuh:63-90`).
- SGLang's `muse_spark_router_gemm_kernel` has each thread issue 16 `__ldg` float4 of the FP32 router weight, then
  call `PDLWaitPrimary`. Its 128 CTAs hold the whole 8.4 MB router in registers. The source comment: "All weight
  loads go out before the PDL wait; one load per iteration was 2x slower." `__ldg` is fine here because weights are
  constant; predecessor outputs must not use it (see [pdl-trigger-wait-placement](<./pdl-trigger-wait-placement.md>)).

**Capacity.** Size the grid so the consumer's share fits on chip in one wave. On H200 the inferred ceiling is 132 x
(256 KB registers + 228 KB smem), about 60 MB in theory and 20-30 MB in practice. That covers the Muse o projection
(16.8 MB), router (8.4 MB) and unpooler slice (8.4 MB) at T <= 8, but not the 67 MB pooler; qkv (37.7 MB) would need
an L2 prefetch for its tail. TRT-LLM's `bf16_gemv_pdl.py` uses one wave of 640 CTAs on sm_103.

**Depth depends on the window.** If the producer is streaming at full DRAM bandwidth when the dependent's loads go
out, extra pre-wait stages only add contention. If the producer's tail is a serial bubble (a norm or router running on
one CTA while DRAM idles), deep staging fills it. The smallt lane's rule from `bubble_prefetch.cu`: stage at most
bubble_length x 4.4 MB/us across the GPU, earliest-needed rows first, only into a window where DRAM is idle, and fire
the producer's trigger at the start of that window (its last weight issue), not at its entry.

**Co-residency.** The dependent's CTAs must fit beside the producer's. The smallt design for the O projection keeps
its shared memory at about 160 KB per CTA so one O CTA fits beside a 58 KB attention CTA, and stages the whole 127 KB
per-CTA slice (16.8 MB / 132) before the wait during the QKV tail and attention.

**Vendor GEMMs.** cuBLASLt/nvjet kernels are not PDL-aware in the Muse setup. Dev A made the CUTLASS sm90 dense GEMM
PDL-aware by subclassing its collective rather than patching CUTLASS headers. Variant (a), cuta, waits before any TMA,
which hides only the launch, prologue and descriptor setup. Variant (b), cutb2, issues the first tile's weight (A)
TMAs into the pipeline stages before the wait and the `x` (B) TMAs after it, on the same barriers. Both use 64 x T x
128 tiles on 128 CTAs. Built without `CUTLASS_ENABLE_GDC_FOR_SM90`, the SASS shows 168 registers, no spills, one
`ACQBULK` (the wait), `PREEXIT` 2 -> 0 and `UTMALDG` 4 -> 36 from the unrolled pre-wait loop.

```
// weight-loader warp                     // activation warp           // compute warps
for s in 0..PRE-1: tma(W[s] -> ring[s])   griddepcontrol_wait();       for s: wait(bar_w[s]); wait(bar_x[s]);
// never waits on the dependency          for s: tma(x[s] -> ring[s])  mma(ring[s]); release(s)
for s in PRE..: wait(free[s]); tma(W[s])
```

## Why it fits the hardware and the model

H200 decode at T <= 8 is HBM-bound per kernel but latency-bound across the chain: on Muse d1 sliding, memory sat
below 25% of peak for 18.3 of 60.6 us, in six 1-5.5 us windows at kernel boundaries. The dense projections' weights
are known before the token's activations exist, so they are the natural thing to move into those windows. Hopper's
TMA lets one elected thread keep many KB in flight per stage without occupying compute warps, and the large register
file plus smem per SM makes a whole one-wave weight share feasible for the 8-17 MB projections.

It does not pay when there is no predecessor to overlap: the OKC judge replays a single-kernel graph after an L2 flush,
so the board-level kernel gains nothing (a PDL pre-warm kernel added about 1 us there). It also does not pay when the
producer occupies every SM, or when the producer is itself streaming at full bandwidth.

## Results

Muse kernel team, H200:

| Experiment | Measured | Verdict |
|---|---|---|
| `pdl_patch.py` ([revision omitted]): gemv12 issues its whole ring before the wait, `x` after | unpooler n1024 behind a 3/10 us producer adds 4.35-4.45 us vs 5.79-5.89 plain (m1), 5.06-5.25 vs 6.37-6.59 (m8); output bit-identical; an empty PDL dependent adds 0.8 us | default |
| Dev 5 `ab_pdl.py`: boundary trigger at entry, ring before the wait | 0.4 / 0.3 / 0.1 / -1.2 us saved at T = 1 / 8 / 16 / 32 (decode-layer-fusion.md infers 2-4 us per boundary once the whole weight share is on chip; cuBLAS o takes 7.0 us against a 3.5 us floor, the target) | baseline |
| cand88a: `BFP_PDL_N` 2 -> 4 (sk2 issues its whole ring before the wait) | +3..+8 us on every case | rejected |
| cand55: fused pooler 6 pre-wait stages (with and without an early norm trigger) | +0.5..+1.5 us | rejected |
| cand94 / cand95: 8 pre-wait stages for the unpooler / fused pooler only | +0..+1.4 / +0.3..+1.6 us | rejected; depth 2 tuned for every sk2 launch |
| trunk1102-044223 (after the bubble result) | depth 5 kept for the T16 unpooler | kept |
| G1PRE2 (Dev 6): MoE GEMM1 issues 2 weight stages before the wait, M >= 8 | MoE board -1.55 / -2.77 us behind a 2.5 us predecessor; in the layer mean -0.26 us over 10 shapes, inside +-0.5% noise | killed, cause unexplained |
| v43a: gemv12 PDL o at T <= 8 | d1 sliding/full +0.6 / +0.8 us (x0.9905) | killed: waiting gemv12 CTAs slow attention's merge |
| cuta, CUTLASS-GDC (a) for o/unpooler at T = 16/32 | layer x1.0067 in-pod (d16/d32 -2.6..-4.1 us), fast path +0.31%; adding the o edge -1..-2 us more; T = 128 x1.011/1.004; T = 256 with 64 x 256 tiles +22.0/+18.5 us vs nvjet | kept at T = 16/32/128 |
| cutb2, CUTLASS-GDC (b), first weight TMAs before the wait | v44 vs v41 +0.37% (v43 +0.59%); per shape +0.3..+1.2 us vs v43 against a predicted -2.5..-6.5; v44e with evict-first +1.11% vs +1.28%; v47a (evict-first dense weights) +0.89% and v47b +1.41% vs v41, (b) over v47a saving 0.4/0.4/0.4/3.4 us at d16/d32 (mean 1.15, below the 1.5 kill line), so the eviction hypothesis was not confirmed | killed three times |
| CUTLASS-GDC unpooler vs cuBLASLt behind a finalize stand-in | -0.95 us | kept |
| v9b: per-256-column chunks with CTA-wide barriers | +1.7 us | rejected |

The synthetic `bubble_prefetch.cu` chain (S then G under PDL in a graph, 256 MB flush, 41 interleaved reps; G is a
TMA-fed BF16 GEMV over 28 MB, one 16 KB row per stage, 12.0 us cold alone):

| Bubble D | S busy phase | Trigger | 2 stages | 8 stages | Gain |
|---|---|---|---|---|---|
| 0 | none | late | 13.60 | 13.79 | -0.19 |
| 2 us | none | late | 14.94 | 13.76 | 1.18 |
| 4 us | none | late | 16.83 | 14.40 | 2.43 |
| 4 us | 24 MB | early | 38.82 | 38.75 | 0.07 |
| 4 us | 24 MB | late | 38.78 | 36.42 | 2.36 |
| 8 us | none | late | 20.70 | 18.46 | 2.24 (warm L2: 18.43) |

Eight stages (128 KB per CTA, 17 MB across the GPU, about 3.9 us of DRAM time) recover the bubble up to their byte
capacity. Twelve stages (25 MB in flight) were slower than eight everywhere: +0.2 us for G alone, +1.0-1.3 us in the
bubble cases. An L2 prefetch of all 28 MB at D = 8 saved 0.09 us against 2.27 us for a warm L2. From this the lane
predicted d1 sliding 60.1 -> 50-53 us and v1 sliding 101.9 -> 90-93 us for a four-step design (O staged during
attention, route inside the pooler, MoE issuing experts at launch, unpooler staged inside the MoE); not built at the
time of these notes.

Others:

| Source | Change | Measured |
|---|---|---|
| alygg77, H200 decode layer | pre-wait stages | 2 optimal; 4-6 slow attention 1.7 us and boundary b1 0.9 us |
| Kushagrabainsla, H200 | every kernel issues weights, scalars, page-table rows before the wait; unpooler writes into a persistent zero-padded buffer (no `F.pad`); MoE reads `local_start` from device memory (no remap kernel) | layer 1.439 -> 1.478, MoE 1.432 -> 1.497, no-remap 1.4705 -> 1.4883; a wait inside a chunk loop made multi-chunk configs 15-25% slower (pooler m16 19.9 -> 25.0 us); splitting the pooler's first chunk out to load before the wait lost (18.9 -> 20.2 us) |
| Ranoobaba, H200 | fused local-ids kernel + unpooler into a zeroed buffer | 1.131 -> 1.1675; fusing router + pooler into one Triton launch lost because the Triton pooler is slower than cuBLAS at m16/32 |
| alygg77, H200, T <= 8 | glue-launch budget (`H200_MEASURED_FACTS.md:53,73-75`) | the layer is one serial PDL path and the next GEMV already streams 2 pre-wait stages during each glue kernel, so skipping one glue launch saves only 1.2-2.0 us (4.0-4.8 us for all three); glue is 8.8 of 154.1 us at d32s, 18.4 of 305.6 at v32s, and d1s runs 73.5 us vs a 44.6 us floor. Side results from the same extraction: LE's glue fused into GEMV epilogues by a last-arriver CTA lost (decode1 83.4 -> 90.2 us; o 5.4 -> 14.8); IX's norm-residual fused into the unpooler with an in-kernel grid barrier gained ~0; residual kernels with one 1024-thread CTA/SM reach ~2.5 TB/s vs 3.4-3.9 TB/s for <512,2>/<256,2>, and cp.async rings were 10-25% slower |
| TRT-LLM `bf16_gemv_pdl` (sm_103) | whole weight on chip in one wave before the wait | attention tail 13.5 us vs 14.6 at 1 CTA/SM, 15.6 at 2-3 |
| FlashInfer [#6552](<https://github.com/flashinfer-ai/flashinfer/pull/6552>) (SM100) | `_pdlb`: weight TMA boxes, then wait, then A | 42.62 -> 39.09 us on one cell; adopted on 1 of 76 screened rows |
| vLLM [#49791](<https://github.com/vllm-project/vllm/pull/49791>) (B300) | weight prefetch before the PDL wait in a 6144 x 12288 GEMV | M=1 28.87 -> 20.85 us (not isolated from other changes) |
| SGLang router_gemm | all weight loads before the wait vs one per iteration | "2x slower" the other way (source comment) |

**Decode-layer depth series (Muse hj, Nov 2, 2026).** On the T16 unpooler, one pre-wait stage lost about 0.9%, three stages beat two by 1.0094/1.0077, five beat three by 1.0041/1.0050, and compiling the depth of five as a constant cut 1160 to 920 instructions for 1.0011/1.0018. Loading O32 weights at attention entry (full four-stage prewait) moved O's entry from 10.9 to 3.4 us but slipped the QKV end from 8.86 to 9.30 us and the attention end from 13.07 to 14.24 us, because the O traffic landed in QKV's saturated phase (.9951/.9966). Small pre-wait moves on the one-token path (U1 weights held as BF16 register pairs, 85 -> 52 registers; helper coefficients loaded before the partial wait) saved 0.1-0.3 us in components and were flat in the layer.

## Tradeoffs and pitfalls

- **Deeper is not better when the producer is streaming.** The pre-wait stream competes with the producer for DRAM;
  this is why depth 2 won every in-layer A/B and why 4-8 stages lost 0.5-8 us. Deep staging only pays in measured
  idle-DRAM windows with a late trigger.
- **Oversized queues lose.** At 25 MB in flight DRAM serves requests without regard to which rows a consumer needs
  first, so the first MMA waits longer.
- **The activation can queue behind the weight flood.** At m <= 32 an input-ready wait of about 3.5 us was
  hypothesized to be `x` requests queued behind about 13 MB of in-flight weight requests; the fix is ordering
  ([activation-before-weight-flood](<../low-level-gpu/activation-before-weight-flood.md>)) or per-stage `x` with its own barrier.
- **Waiting CTAs are not free.** gemv12's CTAs, resident and waiting, slowed attention's merge (v43a +0.6/+0.8 us);
  qkv -> attention co-residency cost +1.8 us at d1 full. Variant (b)'s pre-wait A TMAs (about 21 MB for the unpooler,
  default L2 policy) were suspected of evicting lines the predecessor re-reads; an evict-first hint did not rescue it.
- **A producer that never triggers caps the gain.** SGLang's `fused_norm_residual` never calls `launch_dependents`, so
  a PDL pooler behind it could hide only the ~0.4 us exit-to-launch gap; the pooler (b) variant was killed on paper.
- **No predecessor, no gain.** Single-kernel benchmark graphs show 0; measure inside the layer.
- **Don't patch vendor headers.** cuta's first version wrote a patched CUTLASS header to disk in `prepare()`, which the
  challenge's static rules flagged; subclassing the collective avoids it.
- **Cap the pre-wait loads at the pipeline depth, or it deadlocks.** In Dev A's first variant (b) mainloop, the
  number of pre-wait weight TMAs (`npre`) was bounded only by the k-tile count. The unpooler has 32 k-tiles but only
  about 10 pipeline stages, so the producer would block on a stage that the consumers cannot free until the
  activation (B) tiles arrive after the wait. Bound it by `min(k_tiles, stages)`. The same build failed once on CuTe:
  its coordinate iterator cannot be reassigned, so each loop needs its own iterator.
- **L2 prefetch is not a substitute.** Side-stream prefetch of o + pooler (20 MB) during sliding attention cost +10 /
  +9 / +25 us (attention is DRAM-latency bound); GEMM1 prefetching GEMM2's weights with `cp.async.bulk.prefetch.L2`
  evict_last went 45.4 -> 50.5 us at bs1; alygg77 measured 2.6-5.1 us slower; FlashInfer's cake_w8a8_megamoe turned
  its L2 prefetch off as "a net cost". About 30 MB (+-15) of dense weights survived a 256 MB read flush per replay
  anyway (166 MB measured traffic vs 195 MB logical), putting the T=1 byte floor near 37 us at 4.5 TB/s. In the
  bubble microbenchmark an L2 prefetch of a 58 MB weight at D = 4 gave at most -0.7 us and cost 0.8-1.4 us during a
  busy phase.
- **Why the PDL chain stays.** The same 2026-11-01 study measured in-kernel dependencies on H200 at 132 blocks: counter
  barrier 0.92 us, last-arriver hand-off 1.35 us, single flag broadcast 0.73 us, cluster barrier 0.21-0.25 us, against
  0.56 us for an empty PDL kernel boundary, so it kept the PDL chain and moved weights into the boundaries instead.
- **Predictions run hot.** The Muse ledger puts realized/predicted at about 0.17 for new mechanisms.
- TRT-LLM's GLM-5 fused-A decode GEMM (read, not built) adds two refinements: it paces warps (lane 0 of warp w delays w
  x 250 ns via `%globaltimer`) to leave HBM bandwidth to an all-reduce running beside it, and L2-prefetches follow-on
  weights in 16 KB pieces, piece q on CTA q % grid, because one SM issues bulk prefetches at a limited rate. It loads
  all its weight stages (smem and register stages) and prefetches tensor maps before `cudaGridDependencySynchronize`,
  because no kernel of the step writes weights; after the wait it loads only activations and triggers dependents at
  once. TensorFold's `l2pf.cu` `experts_kernel` prefetches the first bytes of the router-picked experts into L2 right
  after top-k (graph-capturable, writes nothing), and `l2pace.cu` paces prefetch to a GB/s target.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)
- [Ranoobaba/okc-campaign](<https://github.com/Ranoobaba/okc-campaign>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [ashhart/TensorFold](<https://github.com/ashhart/TensorFold/releases>)
- [perf(cake_kimi_k3_fp8_projection): round 11 — static / grid-stride GEMM schedules, PDL-after-weights loader, 19 table adoptions (SM100a, SM103a)](<https://github.com/flashinfer-ai/flashinfer/pull/6552>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [\[Kernel\] Extend CuTe DSL skinny GEMM to GLM-5.2](<https://github.com/vllm-project/vllm/pull/49791>)
- [\[Perf\]\[DSv4.1\] DeepSeek-V4.1-Flash specialized decode on Hopper (H200 TP4)](<https://github.com/vllm-project/vllm/pull/64893>)
- [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>)
- [SGLang Low-Latency Mode: Kernels and Runtime](<https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode>)

## Related techniques

- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)
- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<../low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [Issue the activation load before the weight ring flood](<../low-level-gpu/activation-before-weight-flood.md>)
- [Early expert-weight streaming before routing finishes](<../moe/early-expert-weight-tma-before-routing.md>)
- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)
- [HazyResearch low-latency megakernel: per-SM instruction lists and paged shared memory](<./hazy-paged-smem-megakernel.md>)
- [Cohere MoE decode megakernel (H100, batch 1)](<./cohere-moe-megakernel.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
