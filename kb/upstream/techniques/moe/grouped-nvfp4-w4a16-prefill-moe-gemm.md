---
id: grouped-nvfp4-w4a16-prefill-moe-gemm
name: Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE
category: moe
secondary_categories:
  - gemm-gemv
  - prefill-batching
  - quant-weights
summary: Run prefill-sized MoE as grouped (ideally one persistent) mixed-input wgmma GEMMs over all
  local experts, with NVFP4 E2M1 weights converted to BF16 in registers, group-16 E4M3 scales, and
  tile N chosen per expert from its row count, so each pass over an expert's weights serves up to
  128-256 tokens.
hardware:
  - H200 (sm_90a)
  - H200 SXM 8x NVLink node
hardware_features:
  - wgmma RS (A operand from registers)
  - TMA
  - warp specialization (producer + 2 consumer warpgroups)
  - CUTLASS ptr-array grouped GEMM
  - setmaxnreg
  - PRMT decode
  - thread block clusters / DSMEM
model_features:
  - "NVFP4 experts: E2M1 codes, E4M3 scale per 16, FP32 tensor scale"
  - 32 local experts per EP8 rank
  - hidden 4096, SwiGLU (W13 gate/up + W2 down)
  - large prefill chunks (753-16,384 tokens)
models:
  - Muse Spark challenge model (prefill_layer)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: compute
related:
  - graph-safe-custom-w4a16-expert-kernel
  - per-expert-token-tile-selection
  - size-dispatched-moe-paths
  - token-count-bucketed-expert-kernels
  - device-side-counting-sort-route-grouping
  - k-permuted-nvfp4-scale-layout-wgmma
  - nvfp4-e2m1-bf16-shift-mask-decode
  - setmaxnreg-producer-consumer-register-split
  - decode-once-rs-wgmma-expert-weights
  - ptxas-wgmma-serialization-avoidance
  - match-reference-rounding-points
  - moe-last-wave-tail-splitting
  - heaviest-first-atomic-moe-work-queue
  - hot-expert-grid-split
  - large-prefill-chunk-size
  - cluster-dsmem-split-k-combine
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: CUTLASS grouped W13 at 16K tokens 717 TF/s after -DNDEBUG; QuACK single expert 810-836 TF/s
      at M>=1024 (about 2.5x Marlin); v24a whole MoE on QuACK +1.82% (T<=1024 only); v33b 1.6234x;
      turn-4 MoE 986 us vs ~380 us floor
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "16,384 tokens balanced, one rank, layer level: Marlin 7.30 -> 2.64 ms; skewed 16,384
      (120,120 routes) 53.3 -> 18.7 ms; part of stack-bh 1.626x official"
lineage:
  origin: NVIDIA CUTLASS SM90 mixed-input and ptr-array grouped GEMM (examples/55, cooperative
    warp-specialized schedule); QuACK (Tri Dao / Dao-AILab, CuTe DSL gemm_w4a16 with
    wformat='nvfp4'); vjeux's okc-2026 moe_fused_persistent prefill MoE (the tested revision);
    alygg77's KPERM scale-pair sharing and 2-CTA split-merge. The group-16 scale overlay for CUTLASS
    and the per-expert TN64/TN128 split are the Muse team's own.
  credit:
    - NVIDIA CUTLASS
    - Tri Dao / Dao-AILab (QuACK)
    - vjeux (Christopher Chedeau), okc-2026
    - alygg77
    - Muse kernel team (Dev 5, Dev D, Codex prefill lane)
    - Muse serving team (Dev B port, Dev D QuACK bridge)
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/quack
    - https://github.com/NVIDIA/cutlass
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
---

## What it does

At prefill, each EP rank's 32 local experts receive tens to hundreds of tokens each, and the expert GEMMs move from
bandwidth-bound to compute-bound. A Muse Spark prefill layer streams 32 local experts x 3 x 4096^2 x 0.5625 B = 906 MB
of NVFP4 expert weights per rank. At turn 1 (T=753, about 23.5 tokens per expert) that is still bandwidth-bound; at
turn 4 (T=3,012, about 94 rows per expert) and at 16K-token chunks it is compute-bound. Small-tile decode kernels
(Marlin, or the 64-row W4A16 decode kernel) re-stream every expert's weights once per 64 rows, so their cost grows
with the token count.

The fix is a grouped mixed-input GEMM: one launch (ideally a persistent one) that covers every local expert, decodes
E2M1 to BF16 in registers right before a register-sourced wgmma, and uses tiles of 128-256 tokens so each pass over an
expert's weights serves many rows. Per-launch costs matter as much as the math: one launch per expert costs at least
15 us inside a graph (32 W13 launches took 0.49 ms at T=753), so the experts have to share a grouped or persistent
launch.

## How it works

Three implementations were built or adopted, all on the same format: E2M1 codes, one E4M3 scale per 16 weights, one
FP32 tensor scale.

**CUTLASS ptr-array grouped mixed-input GEMM with a scale overlay (Dev 5, `work/w4a16`).** CUTLASS 4.5's SM90
mixed-input collective converts the narrow operand to BF16 in the same consumer warpgroups that issue RS wgmma
(`KernelPtrArrayTmaWarpSpecializedCooperative`). Stock CUTLASS needs the scale group to be a multiple of TileK. Dev 5's
header overlay makes the scale shared-memory tile `(TileM, TileK/16)` per stage, loaded as one M-contiguous,
128-byte-aligned TMA box, partitions a stride-0 `(TileM, (16, TileK/16))` view on the MMA side and copies scales per
k-block (group size 16 only). Weights are shuffled offline with `compute_memory_reordering_atom`, so each 32-bit word
is one lane's MMA A fragment for one 16x16 tile, a 16x16 tile is 128 contiguous bytes, and tiles are k-tile-major.
Problem sizes and pointers live on the device, so the call is graph-capturable. Tile `(256, 128)` is used up to
4,096 tokens and `(128, 256)` above.

**Per-expert tile N (`sub_v17.py`, `_W4MOE_CU`).** `fill_groups` builds the group arguments and sends experts with at
most 64 rows to a TN64 grouped call and the rest to a TN128 call, which cuts padding on lightly routed experts. The
glue around it gathers rows, applies `swiglu_scale` and combines.

**QuACK `gemm_w4a16(wformat='nvfp4')` (Dev D, v21 / v24a / v33b).** Tri Dao's CuTe DSL kernels ship in the judge image
(quack-kernels 0.6.5) and read E2M1 + E4M3/16 + FP32 tensor scale bit-exactly. The design is swap-AB (the weights are
the register-sourced wgmma A operand), an offline lossless repack into fragment order, PRMT-based decode with one
`bf16x2` multiply, TMA and warp specialization, plus a persistent tile scheduler with varlen `cu_seqlens` per expert,
which makes one grouped launch over per-expert token ranges straightforward.

**vjeux's persistent consumer loop on our packed bank (serving, Dev B, x18/x19).** vjeux's okc-2026
`moe_fused_persistent` uses 384 threads (1 producer + 2 consumer warpgroups), wgmma `m64n256k16` RS with token tiles
of 32-256 rows, and a gather + plan launch in front that plans tiles per expert. Dev B ran their consumer loop on his
own packed bank, changing only the scale load and `convert8 -> decode_nvfp4_word`; the producer copies 2 pieces x
(2,048 B codes + 1,024 B scales) per k-block (`WBLK` 6144, `SLOT` 45056). The serving fixes were applied: Marlin's two
BF16 roundings, exact `expf` SiLU, no `--use_fast_math`. Dispatch is a static threshold on expected local routes
(`tokens * topk * local / global experts > 3,072`), fixed per CUDA-graph batch size so each graph has one path. The
generated kernel was later pruned from 2,198 to 1,436 lines (x19) with the same times, and the `y` buffer aliases `xt`
to keep memory under stock. Above 3,072 rows the packed routes are also sorted by expert (16K time 4.23 -> 3.54 ms;
smaller cases lost).

**Register split for the large-T core (cand64, experimental).** Replacing an 18-warp, 96-register design with one
wgmma group in flight by CUTLASS-style 2 MMA warpgroups at `setmaxnreg` 232 plus a producer warpgroup at 40 (pool
exact at 384 threads, each consumer doing two 64-row pieces; GS 2, depth 1, named barriers 3+wg). The idea came from
the CUTLASS SM90 cooperative schedule, picked up in X Digest pass 22 (`work/decode-wf/STRATEGIES-20261029.md`).

## Why it fits the hardware and the model

Hopper's wgmma can take A from registers, so a 4-bit operand can be decoded in registers and fed straight in; making
the weights the A operand (swap-AB) puts the decode on the operand that must be converted anyway. Large token tiles
amortize one decode of each weight over 128-256 rows, which is what moves prefill MoE from 17-24% of the FLOP floor
under Marlin/CUTLASS at T=753 and 3,012 toward cuBLAS-BF16 rates. NVFP4's group-16 scales are finer than CUTLASS's
stock mixed-input assumption (scale group a multiple of TileK), which is why the overlay was needed.

Routing skew changes the right tile per expert. With balanced routing one tile size fits, but at T=753 most experts
have 20-30 rows and a 128-token tile is mostly padding, while at 16K tokens a skewed expert can get thousands of rows.
Hence TN64/TN128 by row count, per-expert tile N in the plan, and the 3,072-route threshold between the decode kernel
and the grouped kernel.

## Results

| Build | Conditions | Result |
|---|---|---|
| CUTLASS single expert, 128x256, shuffled layout | H200, M 512-16,384 | 552-625 TF/s; shuffled layout 1.3x plain (407 vs 310 TF/s at 128x128x64) |
| CUTLASS grouped W13, 32 experts, 1/3 empty | H200 pod, 16K tokens, after `-DNDEBUG` | 717 TF/s at 128x256 (day-3 target was >= 650); T=753 W13 395 us vs ~83 us floor |
| CUTLASS full MoE | T=753 | 487 us vs ~108 us floor (about 1 TB/s of packed weights at small T) |
| sub_v17 TN64 + TN128 | turn-4 sliding, T=3,012 | GEMM1 133 + 500 us, GEMM2 81 + 272 us = 986 us vs ~380 us floor (GEMM1 about 320 TF/s, ~49% of BF16 peak per tile; ~27% padding with 128-token tiles at ~94 rows/expert) |
| sub_v17 | turn 1, T=753 | 444 us vs ~200 us byte floor |
| sub_v18 = v17 + 256-token w4moe tiles (Claude Dev 2, Oct 26) | turn 4, T=3,012 | MoE GEMMs 988 -> 824 us (sliding) and 1,017 -> 858 us (full); layer spans 2,270 -> 2,114 and 3,869 -> 3,711 us (-156 / -158 us); output bitwise equal; predicted 820-900 us; score estimate +2.0%; whether this is the same TM256 build Dev 5 later judged at 1.272 vs 1.276 (lab-to-engine-transfer-pitfalls) was not checked |
| QuACK single expert | H200, M >= 1024 | 810-836 TF/s (about cuBLAS BF16, 2.5x Marlin) |
| v21 (W13 on QuACK), v24a (whole MoE on QuACK) | prefill_layer judge cases | v24a +1.82%, helps only at T <= 1024 |
| v33b (QuACK at turn 4 too) | prefill_layer | +0.25% / +0.46%, scored 1.6234x |
| QuACK vs CUTLASS at the first turn | prefill_layer | first read as a match at about 600 TF/s grouped, later corrected to about 820 / 770 TF/s in-layer |
| v26 turn-1 MoE | T=753 | 107 GFLOP / 368 MB in 296 us (2.7x floor); QuACK W13 486 TF/s, W2 415; SwiGLU waits about 64 us for SMs |
| One persistent grouped launch, per-expert tile N | turn 1 | planned; priced -60 to -110 us per turn-1 case, board +2.7 to +4.7% (unmeasured) |
| cand64 setmaxnreg 232/40 core | microbench per 594 MB, N = 8/16/32/48/64 | 140.5 / 140.2 / 151.9 / 168.7 / 196.1 us vs old 158.1 / 168.0 / 186.1 / 208.8 / 231.4 (bare stream 137.2); in the real kernel 213 us vs cand52 ~195 at v32: lost |
| alygg77 prefill expert kernel, KPERM per-64K scale-pair sharing + 2-CTA cluster split-merge | H200, t1s / t1f | -7.1 / -6.9 us (+0.35% prefill board); fine-plan build 2048 <= T < 4096 t4s -4.0 us; KPERM at T=16,384 costs 0.4-0.5%, so KPERM only below T=2,048 |
| Serving grouped kernel (x18/x19) | 16,384 tokens balanced, one rank, layer level | Marlin 7.30 ms -> 2.64 ms (2.60-2.66); x20 route positions in kernels 2.49-2.56 ms (held, not exported) |
| Serving grouped kernel | cost model | 0.156 us/route + 0.1 ms vs Marlin 0.444 us/route; skewed 16,384 (120,120 routes) 18.7 vs 53.3 ms |
| vjeux's kernel as published vs port | 16,384 | published 2.13 ms; with lossless fixes their layout 2.46-2.51 ms vs port 2.45-2.48 ms |
| Dev D grouped large-M path (QuACK, Marlin bank bridge) | 16,384 | 4.38 ms; model 1.65 ms + 0.165 us/route; parked (ties Dev B at 16K) |

alygg77 found the T=753 expert kernel consumer-instruction bound: removing loads saved 3%, removing 12 instructions per
k-block saved 5.8%.

## Tradeoffs and pitfalls

- **Scale TMA alignment.** CUTLASS's stock 8-row scale atom produced 64-byte TMA boxes and misaligned-address faults;
  the overlay's M-contiguous 128-byte box fixed it.
- **Ping-pong schedule.** The ping-pong builder static-asserts "Scale bytes must be a multiple of 128" at 64-row tiles;
  at 128 rows ping-pong matched cooperative at T=753 (526 vs 522 us) but was pathological at T=16,384 (39 ms). Tile
  256x256 at 16K was also pathological (43 ms).
- **`-DNDEBUG` is mandatory.** Never-executed device-assert paths made ptxas serialize wgmma (C75xx warnings). Check
  `ptxas -v` on every CUTLASS build.
- **Per-stage bookkeeping can eat a microbench win.** cand64's register split was 10-15% faster in isolation, but
  per-stage bookkeeping in the real kernel made it slower; deeper pipelines at 232 registers serialized (cand65).
- **Hot experts split into many groups re-decode the same weights.** With 32-token groups, bs256 decode split 24.8
  experts into 29.5 groups, re-decoding the same weights (+19% decode at bs256, +6% at bs128); wide-N groups of 64-128
  tokens for hot experts were the proposed fix.
- **Published kernels break serving exactness.** vjeux's build as published uses `tanh.approx` SiLU, fast-math and a
  single rounding; restoring stock numerics cost their kernel 7-19%.
- **Two kernels are needed.** The grouped kernel loses 15-21% below about 500 local routes, so serving keeps the decode
  kernel and a static threshold, plus ~100+ KB of extra source against the patch cap.
- **Bench bug that looked like a kernel bug.** A small-T NaN in the A/B came from passing a strided view of routing ids
  to raw-pointer bindings.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Graph-safe custom W4A16 expert kernel in the serving stack](<./graph-safe-custom-w4a16-expert-kernel.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<../quant-weights/k-permuted-nvfp4-scale-layout-wgmma.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<../gemm-gemv/cluster-dsmem-split-k-combine.md>)

<!-- END GENERATED REFERENCES -->
