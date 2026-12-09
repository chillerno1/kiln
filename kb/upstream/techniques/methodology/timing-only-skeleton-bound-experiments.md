---
id: timing-only-skeleton-bound-experiments
name: Timing-only skeleton builds that compile out work to bound gains
category: methodology
secondary_categories:
  - low-level-gpu
  - attention-kernels
  - moe
  - gemm-gemv
summary: Build deliberately wrong-output variants of a kernel (or a whole layer) that skip loads,
  math, dequant, softmax, exponentials, an epilogue, duplicate work or an entire kernel, time them
  in place under the real harness, and use the differences to split time into stream vs compute
  terms and to bound what a redesign or fusion could ever gain, against a kill line written down
  before the run.
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - compile-time macro / env knobs
  - CUDA graph replay timing
  - in-kernel timestamps where ncu is unavailable
model_features:
  - MoE W4A16 NVFP4 experts
  - sparse/full attention decode and verify
  - BF16 dense projections
  - GQA prompt attention
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.5 Q4_K GGUF matmuls
bottleneck: other
related:
  - tensor-core-mma-microbenchmarks
  - megakernel-launch-gap-headroom-bound
  - fixed-cost-decomposition-streaming-kernel
  - perturbation-slope-binding-resource
  - hand-sass-headroom-gate
  - per-weight-instruction-budget
  - synthetic-floor-kernel-trellis-decode
  - mufu-exp-offload-polynomial-lut
  - dead-end-map-of-killed-levers
  - in-kernel-globaltimer-phase-stamps
  - decode-once-rs-wgmma-expert-weights
  - dequant-to-smem-ss-wgmma
  - work-conserving-sm-packing-bound
  - lab-to-engine-transfer-pitfalls
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "Killed wgmma for BF16 m8-32 (stream-only 25.4 vs full 27.1 us at pooler m32), TPC-paired
      split-K (mainloop alone 22.3 us > 21.0 gate), decode-once hot experts (DUPSKIP ceiling ~-9%
      bs256, <= +1.8% geomean); priced four cross-kernel fusions from skip bounds (+2.1%, +0.5%,
      +1.8%: x1.066 all four)"
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200 prompt attention: no-loads 876 -> 1,500 TFLOPS (load-bound -> TMA multicast); later no
      loads 1,319 / minimal softmax 1,290 / neither 1,489 vs 1,077-1,085 real; RTX 5090 no loads 992
      / no exp 941 TF did nothing, 128-key tiles without loads 1,500 TF (smem operand traffic)"
  - project: sass
    status: default
    date: 2026-10-13
    result: "qtile_q4_k_32 on RTX 5090: weights only 17.1 us (1.70 TB/s), math only 17.9 us, full 27.5
      us -> ~10 us lost to overlap, not SASS control bits"
  - project: dsx
    status: opt-in
    date: 2026-10-21
    result: added with the commit that reports the per-block codebook-table fill at 11-21 us of the
      IQ2_XS / IQ2_S expert tiles on an RTX 3090; the uint4 table copy that followed cut gate x6
      IQ2_XXS 47 -> 40, IQ2_XS 51 -> 43, IQ2_S 65 -> 49 us; the DSX_KS / DSX_ROWT sweep kept the
      defaults
lineage:
  origin: A long-standing performance-engineering practice (remove a component, re-time, attribute the
    delta). In our sources it appears independently in several projects; the Muse attention kernel
    inherited '(probe)' compile-time knobs such as OKC_XNOWAIT and OKC_XP_NOTR/NOEXP/NOMASK from
    vjeux's public okc-2026 kernels, and public OKC repos by trxphxle (exact-gather ceiling) and
    infraax (attention cost bisection) used the same method.
  credit:
    - Muse kernel team (Dev 1-6, A-claude; the project team supervising)
    - vjeux / Christopher Chedeau (okc-2026 probe flags)
    - trxphxle (attention exact-gather ceiling)
    - infraax (attention bisection, FA4 exp2 split refuted)
    - alygg77 (glue-launch skip measurement)
    - project contributors (pocket-engine, sass-lab sessions)
  confidence: high
  source_urls:
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/trxphxle/okc-2026-muse-kernels
    - https://github.com/vjeux/okc-2026
    - https://tridao.me/blog/2026/flash4/
---

## What it does

Before spending days on a kernel redesign or a fusion, measure the most it could possibly gain. The cheapest way is to
build variants of the existing code that simply do not do some of the work (skip the weight decode, skip the MMA,
skip waiting for copies, skip a whole kernel) and time them in the same harness. The outputs are wrong, so these
builds are timing-only and never ship. The differences answer concrete questions: is this kernel stream-bound or
compute-bound; how much does the softmax bookkeeping cost; if this kernel were fused away for free, how much would the
layer gain. A redesign whose ceiling is below its kill line is dropped without being written.

## How it works

**A ladder of variants.** Start from the real kernel and strip work one piece at a time, keeping launch geometry,
occupancy and memory traffic otherwise identical. The Muse MoE cost ladder (A-claude, 2026-10-28, MoE-only graph,
judge routings, T = 32 / 128 / 256):

| Variant | Time (us) |
|---|---|
| raw stream of the same bytes | 79 / ~130 / 149 |
| skeleton: no wgmma, no dequant, no scale | 84.4 / 138.6 / 170.0 |
| no wgmma only | 84.4 / 140.9 / 169.3 |
| no dequant only | 88.9 / 148.6 / 171.2 |
| no scale only | 89.4 / 144.3 / 173.2 |
| full | 97.1 / 153.4 / 185.5 |

The second pass (cand13abl2) went below the skeleton: no x copies, no epilogue / fixups / x waits, no final combine
(73.8 / 128.6 / 154.4, under the raw stream), then put each piece back under the full math (`OKC_ABL_NOWAIT`,
`OKC_ABL_NOEPI`, `NOFIN`) to see which costs survive once math runs.

**Common switches seen across projects.**

| Knob | What it removes | Where |
|---|---|---|
| `MODE` 0 / 1 / 2 | stream only / stream + decode / full | Muse bf16proj GEMV |
| `NORED`, `_nored` | the split-K reduce epilogue (mainloop only) | Muse sk.py split-K |
| `EP_STOP` ep1..ep4 | epilogue truncated after successive phases | Muse MoE |
| `OKC_NOCOMPUTE`, `OKC_NOCOMP8` | consumer compute; consumers release each stage as it lands (q_len 1 / q_len 8 paths) | Muse attention |
| `OKC_XNOWAIT` | the wait for a tile's copies (compute-bound tile time) | vjeux okc-2026 attention, inherited |
| `OKC_XP_NOTR / NOEXP / NOMASK` | transposes / exponentials / masking in the softmax path | vjeux okc-2026 attention, inherited |
| `DUPSKIP=1 / 2` | math, or math + bytes, of an expert's second and later 32-token route groups | Muse moe_w4a16 v20 |
| `NOX` | activation copies | Muse moe_w4a16 |
| no-decode probe | E2M1 -> BF16 conversion replaced by a pass-through | Muse prefill MoE |
| skip build / knockout / NORED arm | an entire kernel removed from the layer | Muse number1 fusions |
| `TC_NOLOAD / TC_NOSOFT / TC_NOEXP` | K/V loads / softmax (no reads, no exp) / exponentials | pocket-engine attn_sm100.cuh |
| weights-only / math-only | all math / all weight traffic, same occupancy | sass-lab quant.cuh |
| `ABL` bits 1 / 2 / 4 / 8 / 16 | IQ codebook grid lookups (the index stands in for the grid entry) / sign lookups / weight loads (constants instead) / the int8 mma (cheap integer ops instead) / the shared-memory table fill | dsx expert_fast.cuh IQ tiles, build-time `DSX_KDEFS=-DABL=n`, never for real runs |

**Reading the result.** If the stripped build is barely faster, the removed piece was hidden (overlapped) and
optimizing it is pointless. If max(stream-only, math-only) is far below the full time, the loss is overlap, and only a
structural change (more warps, deeper pipelining) recovers it. A skip build that removes a whole kernel gives the
fusion's upper bound; the Muse team priced a realistic fusion at a fraction of it (75%, or half).

**Scaled-class builds for whole-layer questions.** To test whether component wins add up inside the layer before the
components exist, run each class's kernels on a reduced problem that emulates its target speed (MoE with 1/1.141 of
the expert work, dense GEMMs with 1/1.157 of N), keep the rest of the layer intact, and A/B against the base. The
written kill line: if the scaled build gains less than 80% of the priced ratio, the layer's overlap structure, not
the kernels, is binding (planned in `number1/decode_layer.md`).

**Kill lines first.** Predictions and kill criteria were written before each run (bf16proj: "Kill criterion applies";
split-K: gate 21.0 us; DUPSKIP: Research predicted -15% / -6%).

## Why it fits the hardware and the model

On H200, B200 and the 5090, the binding resource of a tuned kernel is often not visible in counters: ncu was blocked
in rented containers for pocket-engine, ncu's 29% DRAM figure on the Muse BF16 GEMV at m32 was low because a third of
the kernel's time came after the stream ended, and in-layer timing differs from standalone timing because kernels
overlap through PDL and share SMs. Removing work in place measures the actual exposure. Dequant-fused MoE and
attention kernels have several overlapping pipelines (copy, decode, MMA, softmax, epilogue), which is exactly where
attributing time by reasoning goes wrong.

## Results

**dsx expert tiles (RTX 3090, 2026-10-21).** The ablation mask went in with commit [revision omitted] next to two tile-shape
knobs (`DSX_KS` warps per 16-row tile, default 2; `DSX_ROWT` 16-row tiles per block, default 1, so the IQ tiles fill
their shared codebook tables once per block). The commit reports the per-block table fill (the u64 grid split into
u32 halves one word per thread, sign masks computed per entry) at 11-21 us of the IQ2_XS and IQ2_S tiles; making the
sign masks a precomputed table and the fill a 16-byte-per-thread copy cut the six-expert gate call from 47 to 40 us
(IQ2_XXS), 51 to 43 (IQ2_XS) and 65 to 49 (IQ2_S). The 3090 sweep of the two shape knobs kept the defaults.

**Muse kernel challenge (H200):**

- *BF16 projections, MODE switch (2026-10-25):* pooler m1 16.4 / 17.0 / 17.4 us (stream / + decode / full); m16 20.7 /
  21.0 / 21.6; m32 25.4 / 25.7 / 27.1; unpooler m32 25.7 / 26.4 / 27.8. The MMA path wgmma would replace costs <= 1.5 us
  at m32, and streaming alone at m32 is 9 us slower than at m1 because of the cross-CTA epilogue. wgmma for m8-32 was
  killed before it was built.
- *TPC-paired split-K (2026-10-23):* without the reduce-add epilogue the mainloop alone took 22.3 us, above the 21.0 us
  gate; killed.
- *Decode-once hot experts (DUPSKIP, 2026-10-23):* bs256 v20 279.9 / 216.7 / 263.6 us (three seeds) -> DUPSKIP=2
  251.6 / 195.3 / 247.0 (-10.1, -9.9, -6.3%); bs128 at most -7.1%. Ceiling ~-9% bs256, ~-2% bs128 = <= ~+1.8% geomean
  before overhead, against Research's predicted -15% / -6%. ncu: about half the duplicate bytes hit L2. Rejected.
- *NOX and ring depth:* NOX bs256 -4.6 / -5.0%, bs128 -4.2 / -4.5%; KSW=2 (16 consumer warps, 1 CTA/SM, 6-stage ring)
  0.998 at bs32 / bs128; combined ceilings ~13% at bs256 (~228 us).
- *MoE cost ladder (2026-10-28):* skeleton over raw stream +5 / +9 / +21 us; math +13 / +15 / +16 us and not additive
  (dropping the wgmma alone recovers all of it at T 32 / 256). Under full math, removing x waits gains nothing; the
  epilogue stores cost 4.0 / 4.2 / 3.2 us and the final combine 3.4 / 4.5 / 5.7 us, which set the next targets.
- *Attention verify vs decode (OKC_NOCOMP8, 2026-10-28):* verify 32 / 16 full 177.4 / 93.1 us without consumer compute
  vs decode full ~168 / ~90: of verify 32 full's ~16 us gap, ~9 us is the q_len 8 kernel's stream (3.80 vs 3.96 TB/s)
  and ~7 us consumer compute.
- *Prefill no-decode probe (2026-10-25):* T = 3012 MoE 988 -> 843 us (-15%), T = 16384 3239 -> 2955 us. Conversion was
  not the main term, so the producer-warpgroup SS-wgmma redesign (predicted +5.2%) was not built.
- *Fusion skip bounds (number1/layer-breakthrough.md):* MoE finalize into the unpooler prologue +2.1% measured;
  pre-expert RMSNorm into the GEMM1 prologue +0.5%; unpooler slice into finalize / GEMM2 tail +1.8%; all four fusions
  priced x1.066. Later knockout: MoE finalize + unpooler + finish 1.31% at T <= 8.
- *Consumer-issue bound (2026-11-01):* the MoE consumer loop with weights already in shared memory sustained 22.7 B per
  SM per clock (5.4 TB/s at 1.8 GHz, 1.25x the 4.3 TB/s target), and a 23% clock cut cost only 16-19% time, so the
  2.9 TB/s large-T MoE was memory/latency bound, not decode-issue bound. The real kernel measured alone under ncu
  streamed 3.43 TB/s at 128 tokens (3.30 at 256), 15.3 B per SM per clock or 67% of the replica's ceiling, at 57% issue;
  its largest stall was long_scoreboard (waiting on memory) at 16-18%, which the replica did not show. The next
  measurement planned was the weight-full barrier wait per warpgroup (`research/fp4-decode-1101.md`).
- *Perfect-prefetch ceiling at batch 1 (Dev B, Oct 30):* instead of building an L2 prefetch of the routed experts'
  W2, Dev B timed the MoE at batch 1 with the weights already in L2 (16 routings, gate + flush, graph). Cold 29.10 us;
  W2 warm 27.74 (-1.44 us); W13 warm 27.19 (-1.70 us), so even a perfect prefetch fell under the 2 us build line and
  nothing was built. A no-compute build at two local experts went 24.61 us cold to 19.10 us with both GEMMs warm
  (full compute 28.13 -> 26.34), which put the design's structure floor at or below about 19 us; at two experts the
  routed weights (56.6 MB) exceed the 50 MB L2, so that "both warm" number is only partly warm.
- *Scaled-class pricing (2026-10-23, planned):* MoE GEMMs at the MoE board leader's rate (x1.141) plus BF16 dense
  projections at that board's leader rate (x1.157) priced the decode layer at 2.030 against the 1.936 needed for #1;
  the scaled-class build was the planned check that those gains add in the layer.

**Public OKC repos read by the team:** trxphxle replaced full attention with an exact KV gather: V16f 100.065 ->
83.584 us, V32f 184.064 -> 163.328 us, but projected onto the full layer only 1.006258x decode (+0.626%), so their PM
stopped the lane. Their D1f critical-path landmarks (entry to first tile ready 3.168 us, last-arrival publication to
last output issue 1.104 us) are overlapping landmarks, not removable stages. infraax bisected decode attention by removal: loads alone 53% of the kernel, exp2 7%, FP8 convert
1-4% (13% at b1); the FA4-style split of exponentials between MUFU ex2 and an FMA polynomial then lost 12% / 21%. alygg77
measured that skipping glue launches at T <= 8 saves only 1.2-2.0 us.

**pocket-engine (B200, RTX 5090, 2026-10-14):** no-loads 876 -> 1,500 TFLOPS showed load-boundness (led to cluster
TMA multicast and more stages); after Q-in-TMEM, no-loads 1,289 pointed at K/V loading (led to 2-CTA pairs); after the
ring, no loads 1,319 / minimal softmax 1,290 / neither 1,489 vs 1,077-1,085 real showed pipeline latency. On the 5090,
removing loads (992 TF) or exponentials (941 TF) did nothing, but 128-key tiles without loads reached 1,500 TF:
shared-memory operand traffic was the limit (per 64-key tile, 1,024 smem cycles vs 1,024 math cycles). The same
method ran on MI325X with in-kernel timestamps.

**sass-lab (RTX 5090, 2026-10-13):** `qtile_q4_k_32` weights only 17.1 us (1.70 TB/s), math only 17.9 us (HMMA at
measured peak would need 12.9 us), full 27.5 us; max(17.1, 17.9) << 27.5, so ~10 us is lost to overlap at 3 blocks/SM.
Cutting ALU instructions 30% bought 1.3%; the headroom is not in SASS control bits.

## Tradeoffs and pitfalls

- Savings from removing pieces add up when the kernel is also issue-bound (removing instructions frees issue slots),
  so additive ablation savings do not prove a serial latency chain.
- No-math skeletons and standalone proxies do not predict timing in tuned MoE kernels (MODEL.md invariant 6): growth
  with m was mma.sync issue that the no-math skeleton could not show.
- Synthetic stand-ins can mislead by a lot: one predicted about 6.6x the real PDL gain (alygg77).
- Code layout moves timing: any added code in a tuned kernel can cost 2-4 us through instruction-fetch placement even
  when never executed (MODEL.md invariant 3). A knob compiled in but turned off is not a free control; diff the hot
  loops' SASS against the base.
- A skip bound is an upper bound on a fusion; price the real fusion at a fraction and require the predicted gain to
  clear the noise floor.
- In-layer realization of component wins ran 30-100% (v26: a dense pooler that took SMs from the concurrent router
  lost in the layer although its kernel time dropped); that is why the scaled-class build exists.
- Keep experiment hooks behind compile flags or on the pod copy: a `git checkout` during the pocket-engine experiments
  reverted the uncommitted Q-in-TMEM kernel, recovered only because the pod held a copy.
- Some knobs exist only on some paths (`OKC_NOCOMPUTE` only in the q_len 1 path: verify full ran normally at 1.002 /
  1.003 and the first probe measured nothing). Check the knob engaged.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [mma.sync and wgmma throughput/latency microbenchmarks](<./tensor-core-mma-microbenchmarks.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<./fixed-cost-decomposition-streaming-kernel.md>)
- [Perturbation slopes to find the binding resource (issue vs latency vs bytes)](<./perturbation-slope-binding-resource.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<./per-weight-instruction-budget.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<./synthetic-floor-kernel-trellis-decode.md>)
- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<../numerics/mufu-exp-offload-polynomial-lut.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Work-conserving SM-microsecond packing bound](<./work-conserving-sm-packing-bound.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
