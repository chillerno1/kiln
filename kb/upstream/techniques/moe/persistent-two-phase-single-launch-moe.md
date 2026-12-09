---
id: persistent-two-phase-single-launch-moe
name: Persistent two-phase single-launch MoE (gate/up then down)
category: moe
secondary_categories:
  - launch-fusion
  - gemm-gemv
  - low-level-gpu
summary: Run the whole small-batch MoE (routing, gate/up GEMM + SwiGLU, down GEMM, weighted combine)
  as two phases of one resident launch with one CTA per SM, in-kernel redundant routing, a ticketed
  or grid-barrier hand-off between phases and the first down-projection slab prefetched before the
  hand-off, instead of a chain of PDL-linked kernels whose boundaries cost residency ramps and
  rebuilt routing.
hardware:
  - H200 (sm_90a)
hardware_features:
  - persistent cooperative kernel, one CTA per SM (132 CTAs)
  - software grid barrier
  - atom.add.acq_rel tickets with sense-reversing generation
  - TMA cp.async.bulk + mbarrier ring
  - mma.sync m16n8k16
  - wgmma RS
  - L2 prefetch
  - PDL (baseline)
model_features:
  - MoE top-8 of 256 experts, EP8 (32 local experts)
  - SwiGLU experts
  - NVFP4 experts 3x4096x4096, 28.3 MB each
  - per-route post-expert RMSNorm with (1 + post_norm_w)
models:
  - Muse Spark challenge model (MoE W4A16 and decode_layer boards)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - monomoe-weight-major-persistent-moe
  - pdl-chain-vs-megakernel
  - software-grid-barrier-parity-counters
  - last-arriver-fused-moe-finalize
  - stream-k-weight-streaming-moe
  - heaviest-first-atomic-moe-work-queue
  - in-gemm-routing-no-prep-kernel
  - readiness-ordered-phase-b-scheduling
  - pdl-weight-preload-before-wait
  - token-count-bucketed-expert-kernels
  - cooperative-finalize-grid-barrier
  - whole-block-persistent-layer-kernels
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: vjeux's file scores 2.3267 vs ours 2.3288 on the judge; alygg77 derivative 2.4015
  - project: muse-kernel
    status: superseded
    date: 2026-10-23
    result: "Judge: v2 1.475x, v6 1.625, v11 1.734, v15 1.739, v16 1.995, v17 2.038 (#9; leader 2.326)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Correct but 13% slower at bs1: v22 45.3 us vs v17 40.0 us"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Concurrent G1/G2 lost to the PDL chain: M8 66.6 -> 74.6 us, M128 198.3 -> 200.3 us"
  - project: muse-kernel
    status: experimental
    date: 2026-11-01
    result: Estimated 2-4 us at d32 (+0.2-0.35%), not landed; a full phase-A grid-rendezvous fusion of
      the reader GEMMs lost 3.0-3.4%
lineage:
  origin: vjeux (Christopher Chedeau)'s public okc-2026 repo (Apache-2.0) for the two-phase persistent
    W4A16 MoE that the Muse kernel base was rebuilt on; ZhimaoL's SGLang fork commits 7637dc20 and
    13b358c5 ('st fused v2', shipped default-on in ffcabb4e) for the small-T 132-CTA cooperative
    form with ticketed hand-off and W2 first-slab prefetch. The PDL-chained v2-v17 design, the bs1
    continuous stream and the concurrent G1/G2 test are the project's teams' own.
  credit:
    - vjeux (Christopher Chedeau)
    - ZhimaoL
    - alygg77
    - the project's Muse kernel team (Dev 1, Dev 4, Codex structural round)
  confidence: high
  source_urls:
    - https://github.com/ZhimaoL/sglang
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

A small-batch MoE layer (1 to 256 tokens) is HBM-bound but carries large fixed costs per call: routing and
token-list building, the boundary between the gate/up GEMM (GEMM1) and the down GEMM (GEMM2), and the final
weighted combine. Run as separate kernels, even PDL-chained ones, each boundary costs a ramp: the next kernel's CTAs
become resident only as the previous kernel's CTAs exit, and each kernel rebuilds the routing tables it needs.

The persistent two-phase form runs everything in one launch with one CTA per SM. Every CTA computes routing itself,
runs phase A (gate/up + SwiGLU), hands off to phase B (down projection) through a grid barrier or per-CTA ticket, and
the combine follows. Because the grid stays resident, phase B can start streaming its first weights before phase A
has fully finished.

## How it works

### vjeux's two-phase W4A16 MoE (the base the Muse kernel team adopted)

From `hj/knowledge/muse_moe_w4a16.md` section 2:

- **Routing in every CTA.** `route()` runs redundantly in each CTA: from `topk_ids` it builds per-expert token
  counts, offsets, a sorted (token, slot) list and a job list. No separate routing kernel and no broadcast.
- **Job classes.** An expert with more than `SKINNY_MAX_TOKENS` tokens becomes "fat" jobs (chunks of
  `FAT_MAX_TOKENS`), listed first, largest first. The rest are skinny.
- **Phase A.** Gate/up + SwiGLU, writing `inter` in BF16. A skinny unit is 16 rows x full K, with warps splitting K on
  `mma.sync`; a fat unit is 256 rows x full K, streamed through shared memory in K stages.
- **Phase B.** Down projection. The epilogue multiplies by `(1 + post_norm_w)` and writes FP32 `ybuf` plus each
  route's sum of squares to `ss`, double-buffered by launch generation so it needs no reset.
- **Combine.** A grid barrier precedes the final pass `out[t] = sum_s w * rsqrt(ss/H + eps) * ybuf`.
- **Scheduling.** Fat units go round-robin over CTAs. Skinny units are split by cost so every CTA carries the same
  total, plus a small stream-K pool of tail units claimed atomically.
- **Phase overlap.** With no fat jobs, phase A's last ring refills prefetch the CTA's first phase-B units.
- **Builds.** Four compile-time builds (MAIN / TINY / TINY2 / MID) are chosen by token count; at large batch the main
  band switches to RS-wgmma (`OKC_WGS`). `kernel_fn` runs in chunks of `CHUNK_TOKENS = 384`.

### ZhimaoL's small-T cooperative form (ST_FUSE)

ZhimaoL's SGLang fork (commits `7637dc20`, `13b358c5`, "st fused v2") runs small-T gate/up and down GEMMs as two phases
of one 132-CTA cooperative kernel. Their serving traces showed the two-launch form losing about 7 us per call after
K1 ends: "K1 holds the whole register file, so K2's CTAs become resident only as K1's CTAs exit, then rebuild the
routing table". Version 2 adds three details:

1. One `atom.add.acq_rel` ticket per CTA with a sense-reversing generation, so the counter never needs a reset and
   there is no reset race.
2. 32-bit slab ranges, which removed an `I2F.U64` CALL from the hot path.
3. An L2 prefetch of phase 2's first W2 slab issued before the arrive. The slab is a weight-only read, so it is legal
   before the ticket completes.

It shipped default-on (`ffcabb4e`). Source: `git -C research-repos/ZhimaoL_sglang show
13b358c5:python/sglang/kernels/ops/muse_spark_v12/okc_patch/_cuda_src_stf.py`.

### Our earlier designs, for contrast

- **v2-v17 PDL chain** (`work/moe_w4a16/submission.py`, Dev 4). `prepare()` losslessly repacks NVFP4 codes and scales
  into one contiguous 4.6 KB block per 128 rows x 64 K, so one producer warp loads each K stage with a single TMA bulk
  copy; eight consumer warps decode NVFP4 in registers and run `mma.sync m16n8k16`. A 1-CTA route-prep kernel builds
  groups; persistent GEMM1+SwiGLU CTAs claim items (expert row block x token group of up to 32 tokens); persistent
  GEMM2 uses split-K with FP32 atomics at small batch; a finalize kernel does the per-route norm and weighted sum.
  Later versions added an atomic work queue, PDL between kernels and routing inside the GEMM prologues for up to 512
  tokens.
- **bs1 continuous stream** (`dev/stream_skel3.cu`, `sub_v22_bs1.py`, Dev 1 then Dev 4; recommendation #1 of the
  team's research pass `pass2-moe.md`). One kernel streams
  expert-major units with W2 TMAs right behind W13 in the same ring: contiguous static W13 runs per CTA (1-2 group
  releases per call: `bar.sync` + `fence.acq_rel` + `red`), each W2 stage's 4 KB partial chunk read after an
  `ld.acquire` of its chunk counter plus `fence.proxy.async`, K-quarter GEMM2 units with per-slice sums of squares, and
  a one-CTA last-arriver weighted sum. Buffers alternate by call parity; each call zeroes the other parity.
- **Concurrent G1/G2** (Codex structural round). An 8-CTA ready-ring pipeline where an independent GEMM2 consumes
  captured GEMM1 output, to test whether overlapping the two GEMMs beats the serial PDL chain. Canonical checks
  passed on 20 rows. After it lost, the round's next fallback (a Dev 2 producer-decoded shared-operand SS-wgmma
  asymmetric ring, as an N8/N32 diagnostic) was held without a positive leader forecast.

## Why it fits the hardware and the model

On H200 one CTA per SM with a large register and shared-memory footprint is the natural shape for a weight-streaming
kernel, and it makes in-kernel grid synchronization safe (all CTAs are resident). Top-8 of 256 experts at EP8 gives 32
local experts with very uneven token counts, so routing must be rebuilt per call; doing it redundantly in every CTA is
cheaper than a kernel boundary. The phase boundary matters most at small T, where the whole MoE takes tens of
microseconds and a 7 us residency ramp is a large fraction. At large T the GEMMs dominate and the gain shrinks.

## Results

| Design | Conditions | Result |
|---|---|---|
| vjeux two-phase file | Muse MoE W4A16 board, judge | 2.3267 (ours 2.3288; alygg77 derivative 2.4015) |
| alygg77 per-load timings | d1 / d16 / d32 / v1 / v16 / v32 | 24.64 / 92.27 / 123.96 / 63.61 / 175.24 / 207.76 us; touched-floor ratio 1.17-1.34x per load |
| vjeux TINY2 at v1 (cand6 census) | | 47.4 us vs 27.0 us stream floor; top stall barrier (37.7% of not-issued cycles); fixed cost 12.74 us, prologue 2.05 us per CTA duplicated on all 132 |
| Our v2-v17 PDL chain | judge | v2 1.475x, v6 1.625, v11 1.734, v15 1.739, v16 1.995, v17 2.038 (#9 at the time; leader 2.326) |
| SGLang Marlin baseline | bs1 / bs256 | two Marlin launches 56.8 of about 80 us at bs1 plus ten small torch kernels; 1.15 TB/s at bs256 |
| bs1 continuous stream, no-math skeleton | 2 experts | NOZERO (invalid: stale counters skip every wait) 18.88 us, correct 25.63 us; v3c with finalize 3.07 us, total 22.27 us |
| bs1 continuous stream with real decode (v22) | bs1 | 45.3 us vs v17 40.0 us (13% slower): killed |
| Concurrent G1/G2 ready ring | M8 / M128 | beat a capped serial control (114.7 -> 74.8 us, 256.7 -> 200 us) but lost to the PDL chain (66.6 -> 74.6, 198.3 -> 200.3 us): stopped |
| ZhimaoL ST_FUSE | serving traces | about 7 us per call saved |
| ST_FUSE port estimate | our d32 (three nodes: gate/up +7.2 us, down +4.5, finalize +2.4 over floors) | 2-4 us at d32 (+0.2-0.35%), because down already overlaps gate/up by 14.55 us; not landed (absent in the best decode file, partial in the alygg/glue lanes) |
| Full phase-A grid rendezvous fusion of the reader GEMMs | M32 | -3.385%; with publication fences cut from nine warps to one still -3.039% |

## Tradeoffs and pitfalls

- **One kernel is not automatically faster.** The bs1 continuous stream was correct and still 13% slower than the
  PDL chain, and the concurrent G1/G2 pipeline also lost. Skeleton (no-math) stream speed did not carry over to real
  decode, because NVFP4 decode takes 72-80% of issue slots at full bandwidth.
- **Full grid rendezvous costs more than it saves.** A grid-wide barrier between phases at M32 lost about 3%. Per-CTA
  tickets (ST_FUSE) or per-expert completion credits are the forms that paid.
- **Ring capacity.** At 3 or more experts the bs1 stream's W2 stages exceeded the 5-stage ring.
- **Load batching.** Loads used immediately inside runtime-bounded loops serialize as L2 round trips; issue all loads
  first, then use them.
- **Finalizer cost breakdown** (bs1 stream): release fence 0.32 us, atomic 0.32, acquire fence 0.42, y read + reduce
  0.93, out write 0.54, exit 0.51. Fences are a visible share at this scale.
- **Build-variant traps.** TINY / TINY2 trap if any job is fat (count > 8). The torch extension name is a sha1 of the
  defines only, so give each variant its own `TORCH_EXTENSIONS_DIR`. The source file is capped at 1,000,000 bytes.
- **Compile time and size.** The vjeux-style file has hundreds of KB of SASS; prepare took 208-311 s against a 300 s
  cap, and its progress and deadlock arguments are hard to review.
- **Reset races.** Counters reused across launches need parity or sense-reversing generations (the bs1 stream zeroes
  the other parity each call; ST_FUSE uses a generation), never a reset at kernel end.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel](<./readiness-ordered-phase-b-scheduling.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Whole layer or block as one or two persistent launches (TileRT, sgl-muse-mega, FlyDSL)](<../launch-fusion/whole-block-persistent-layer-kernels.md>)

<!-- END GENERATED REFERENCES -->
