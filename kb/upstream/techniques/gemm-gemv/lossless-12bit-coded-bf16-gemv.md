---
id: lossless-12bit-coded-bf16-gemv
name: Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs
category: gemm-gemv
secondary_categories:
  - quant-weights
  - numerics
  - low-level-gpu
summary: Stream BF16 projection weights in a lossless 12-bit code (low byte raw plus a 4-bit
  exponent-window code, rare exceptions patched exactly) through per-warp bulk-async rings and
  decode them in registers (about 2 integer ops per weight plus PRMT) straight into mma.sync A
  fragments; this cuts weight bytes 25% at m <= 32 but loses at m >= 128, where the decode ALU stops
  overlapping the tensor pipe.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - cp.async.bulk 1D TMA
  - mbarrier expect_tx
  - mma.sync m16n8k16 BF16 with weights as A
  - PRMT byte permute
  - wgmma RS m64nNk16 (tested)
  - thread block clusters / DSMEM (split-K combine)
  - HBM bandwidth
model_features:
  - BF16 dense projections whose exponents cluster in a narrow window (exceptions 0.007-0.050% on
    real checkpoints)
models:
  - "Muse Spark Open 816B-A42B (Open Kernel Challenge bf16_proj board: qkv, o, router, pooler,
    unpooler)"
bottleneck: memory bandwidth
related:
  - lossless-12bit-bf16-weight-codec
  - lossless-bf16-in-gemm-large-m
  - coded-weight-exception-correction
  - lossless-codec-exactness-gates
  - entropy-coded-lossless-weights
  - hardware-generic-memory-compression
  - in-gemm-last-cta-split-k-reduce
  - cluster-dsmem-split-k-combine
  - full-k-per-cta-small-m-gemv
  - wgmma-rs-vs-ss-small-n
  - dequant-to-smem-ss-wgmma
  - mixed-input-rs-wgmma-mainloop
  - exact-fp32-router-bf16-hi-lo-split
  - fixed-cost-decomposition-streaming-kernel
  - in-kernel-globaltimer-phase-stamps
projects:
  - project: muse-kernel
    status: superseded
    date: 2026-10-23
    result: "bf16_proj board: first coded submission 4,399.7 vs SGLang 4,830.8 us/step (1.098x); v16
      1.192x, v20 1.2100x, v22 (gemv_xs for pooler m <= 8) 1.2502x judged, H200; later superseded
      when the bf16 base was rebuilt on vjeux okc-2026 v141"
  - project: sass
    status: rejected
    date: 2026-10-23
    result: "every fixed-cost switch killed: EARLY -2% on qkv/pooler m1, FOLD v1 +0.5..+1.6 us at m1 and
      +3.4 us router m32, XFIRST x1.2059 -> x1.2039 alone"
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: "Packed 12-bit decode QKV on exact AF dropped without a GPU job: both codecs fit all 496 TP8
      banks (worst warp 39 dictionary / 45 window repairs), but unpacking all 62 layers for every
      prefill and M24 fallback priced at -0.676% (Lium fit), and keeping BF16 for layers 0-41 with
      20 packed layers gave a 4-user advance of only 0.025574 ms vs a 0.200 ms gate and -0.225% /
      -0.010% on the two fits, with +1.05 GB/rank against ~1.6 GB headroom"
lineage:
  origin: Original to the project's Muse Spark kernel team (Dev 2's gemv12 kernel, Dev 5's 12-bit
    format, Dev 1's gemv_xs, SASS GEMM session's fixed-cost work), built after measuring the judge
    weights' exponent entropy; the lossless-BF16 idea itself follows DFloat11, Cloudflare Unweight
    and ZipServ, none of which win on HBM GPUs.
  credit:
    - Muse Spark Dev 1
    - Dev 2
    - Dev 5
    - SASS GEMM session
    - Cloudflare Research (Unweight)
    - DFloat11 authors (LeanModels)
    - ZipServ authors (HPMLL)
  confidence: high
  source_urls:
    - https://blog.cloudflare.com/unweight-tensor-compression
    - https://github.com/HPMLL/ZipServ_ASPLOS26
    - https://github.com/LeanModels/DFloat11
---

## What it does

On the Muse Spark Open Kernel Challenge's `bf16_proj` board (H200, October 2026), the dense BF16 projections at
m = 1 to 32 tokens read every weight once and do almost no math per byte. Their time is weight bytes over HBM
bandwidth plus a fixed cost for launch, ramp and the split-K combine. The rules allowed only lossless changes, so
the team stored each weight in a 12-bit code (the format is described in
[lossless-12bit-bf16-weight-codec](../quant-weights/lossless-12bit-bf16-weight-codec.md)) and wrote a GEMV that
streams the coded bytes and rebuilds exact BF16 in registers just before the tensor-core MMA. A qkv matrix drops
from 37.7 MB to 28.3 MB.

This page is about the kernel that consumes the code: how the stream, decode and MMA are arranged, where it was
dispatched, and the long list of variants that lost. The short version is that the coded GEMV wins only where the
kernel is weight-byte bound (m <= 32). At m >= 128 the integer decode competes with the tensor pipe and loses; that
regime has its own page, [lossless-bf16-in-gemm-large-m](lossless-bf16-in-gemm-large-m.md).

## How it works

**Packing at prepare time (gemv12).** `prepare()` packs each matrix into `[RT][Q][1536 B]` steps: per 16-row tile
and per 64-column K step, two planes of low bytes plus one plane of 4-bit codes, laid out exactly as the
mma.m16n8k16 A fragment (which is also the per-warp A register layout of wgmma RS m64nNk16). Columns inside each
64-column step are permuted so that a lane's x fragment for that step is 16 contiguous BF16 values. Exceptions
(weights whose exponent falls outside the 8-value window) go to a side list or a per-step trailer and are corrected
exactly; see [coded-weight-exception-correction](coded-weight-exception-correction.md).

**Kernel structure (gemv12, Dev 2).**

- One CTA per SM holds one K range (`kcta`) of x in shared memory and loops over units of R row tiles.
- R x KW warps split rows and K. Each warp streams its own tiles through an S-stage ring of CH-step
  `cp.async.bulk` copies (per-warp rings, mbarrier `expect_tx` completion).
- Each lane decodes its fragment in registers, about 2 integer ops per weight plus PRMT to interleave the low and
  high bytes, and issues `mma.sync m16n8k16` with the weights as A and the tokens as N.
- The KW partials reduce in shared memory. When K is split across CTAs (KC > 1), each range stores partials into
  its own slice and the last CTA of the unit sums them (see
  [in-gemm-last-cta-split-k-reduce](in-gemm-last-cta-split-k-reduce.md)).

**Dispatch table.** A measured table, `PLANS_H200`, picks the coded kernel per (layer, m) only where its pod time
was at most 0.88x SGLang's; everywhere else the submission falls back to SGLang's or cuBLAS's path. At m = 32 the
table ran cuBLAS on every shape except the router, because the coded kernel's global split-K path lost there.

**gemv_xs (Dev 1, v22).** A stage-split variant using Dev 2's layout with an x ring, used only for pooler m <= 8:
pooler m1 16.64 -> 16.26 us and m8 18.83 -> 17.79 us (CHW2 NS4, -5.5%), correct to relerr 2.8e-4. It got slower
with m (m32 21.02 -> 29.76 us; qkv m32 14.85 -> 38.32 us) because mma.sync issue (4 x MT HMMA plus the x LDS per
step) grows with m, a term the no-math skeleton could not show.

**C12 qkv at M = 32 through wgmma RS (Dev A, 2026-10-26).** A different dataflow priced on the decode_layer
board: decoded C12 weights in registers as wgmma A, x as B in shared memory, 256 rows per CTA, persistent split-K
over 132 CTAs, `red.global.add.v2.f32` reduction. At M = 32 it ran 15.20 us against cuBLASLt's 16.90 (+11%); the
stream sat 0.7 us over the 12.16 us TMA read floor and the reduction cost 2.3 us. The earlier gemv12-dataflow QKV32
had lost at 18.10 vs 15.06 us (0.83x), because the x-from-smem-per-16-row-tile traffic grows with M.

## Why it fits the hardware and the model

H200 HBM delivers about 3.25 TB/s judge-like cold, roughly 13.7 bytes per clock per SM. At m <= 32 the BF16
tensor cores and the integer pipes are mostly idle while the weights stream, so spending about 2 integer ops per
weight on decode is free and the 25% byte cut turns directly into time. The trained model makes it possible:
BF16 weight exponents cluster, and a window of 16 consecutive exponent values covers 99.993% of the judge's
weights, so 4 bits (sign plus a 3-bit window offset for exponent bits 7..1) plus the raw low byte rebuild almost
every weight exactly.

It does not fit when m grows. Once the tensor pipe is busy, the decode's integer work does not hide under it (see
the large-m page), and the split-K combine and x traffic that grow with m eat the byte saving.

## Results

All numbers are H200, judge or "judge-like" pod timing (graph replay, cold L2 after a read flush).

| Variant | Shape | Result | Status |
|---|---|---|---|
| gemv12, first coded submission d5a5cb59 | bf16_proj board | 4,399.7 vs SGLang 4,830.8 us/step (~1.098x) | shipped |
| gemv12 + router and o kernels, v16 / v20 | bf16_proj board | 1.192x / 1.2100x judged | shipped |
| v22 = v21 + gemv_xs for pooler m <= 8 | bf16_proj board | 1.2502x judged (best on the board then) | shipped |

The raw harvest marks gemv12 as superseded: it carried submissions v1-v22, and the team later rebuilt its bf16
base on vjeux's public okc-2026 v141 files (per the sources index).
| ncu on gemv12 | pooler m1 / m32 | 21.4 us at 50% DRAM / 37.6 us at 29% DRAM (time after the stream ends) | diagnosis |
| C12 wgmma RS + red.global.add | qkv M = 32 | 15.20 vs cuBLASLt 16.90 us (+11%) | cleared |
| C12 wgmma RS + split-K | qkv M = 128 | 27.04 vs 19.74 us (-27%); compute-bound, 11 us of FP32 atomics (~19 MB) | killed |
| gemv12 at m16 inside the decode layer | decode_layer | lost in-layer: it starved the concurrent router of bandwidth (v26) | killed |
| rs12 + CL2 pair-cluster epilogue | pooler m128 | 22.11 vs cuBLASLt 23.20 us (x1.052), board ~+0.2% | not merged |

**Rejected designs for m = 8 to 32 (Dev 1, BUDGET.md sections 20-33).**

- *SS wgmma with decoded W in shared memory (gwg, 2026-10-24).* x as the A operand padded to 64 tokens, decoded
  12-bit W stored to shared memory as B (n32), `wgmma m64n32k16` SS, KC1. Correct and flat in m but 2x slow:
  pooler m8/16/32 38.4 / 39.9 / 43.1 us against v21's 18.9 / 20.4 / 21.0. Phase stamps showed decode plus B stores
  ~0.24 us and wgmma issue ~0.24 us per stage, serialized on one 4-warp warpgroup. Independent accumulator chains
  (NCH 1-8) and ring depth (NSTG 4-6) changed nothing. A ping-pong between two consumer warpgroups (gwg2) halved
  the per-stage cost, 26.3 / 27.2 / 33.2 us, and was still killed.
- *R1, RS wgmma with decoded W in registers (2026-10-25).* Bit-exact against the plain encode. The full kernel was
  2.5x off. Fixing the parts in turn: Dev 2's split W/x rings, which free the W slot right after decode, were worth
  3.7 us; contended shared-memory float atomics for the partial sums cost 3.4 us; a serial per-output exception
  gather that issues one global x load per match cost ~25 us. r1d 33.06 -> r1f 29.36 us at pooler m32, against
  v21's 20.35, and even with x free it sat at 22.3 us, over the 20 us park line. About 8 us of MMA plus decode
  stayed unexplained; RS occupies its own warpgroup, so decode cannot overlap.

**Rejected fixed-cost switches (SASS GEMM session, 2026-10-23, `BF12_*`).** These targeted the x DRAM round trip
under the weight flood, the cold start after the judge's L2 flush, and the stream ramp that dominate m1/m8:

| Switch | What it did | Result |
|---|---|---|
| `BF12_EARLY` | issue the whole ring before waiting for x | -2% on qkv/pooler m1, dropped |
| `BF12_FOLD` v1 | each warp scans its row tile's exception slots serially and adds x*dw | +0.5..+1.6 us at m1, router m32 +3.4 us, killed |
| `BF12_FOLD` v2 | ballot over slots, owner lanes pull matches by shuffle | mixed (pooler m1 -0.9, router m32 +2.8 us), kept only for overflow tests |
| `BF12_FUSE` | writer / cluster push sums the KW partials | about neutral |
| `BF12_XFIRST` | x copy issued before the CTA barrier, `expect_tx` without arrive | x1.2059 -> x1.2039 alone; x1.2313 -> x1.2161 on top of TRAILER+PUSH |

On the serving track (exact AF, 8x H200, Nov 18) the same 12-bit QKV idea failed on the whole workload rather than
on the kernel. Decode at M16 and M32 could have read the packed bank, but every prefill forward, every M24 verify and
every decode above M32 keeps the stock BF16 path, so a packed layer must be expanded back to BF16 for those calls:
20 packed banks read and 20 BF16 banks written is 1,326,464,000 logical bytes, about 0.289621 ms per forward at 4.58
TB/s before launches and joins. In the observed 4-user mix (23 M32 and 15 M24 verifies) the signed advance was
(23 x 0.231136 - 15 x 0.289621) / 38 = 0.025574 ms per verify even with a 10.8 us packed kernel target. Keeping BF16
originals for layers 0-41 costs 1,054,390,784 B/rank more than AF. The Supervisor dropped the lane, and the CPU
codec proofs (real-bank roundtrips with 2,122 and 5,954 corrections) were kept only as history.

## Tradeoffs and pitfalls

- **Pod ratio is not the judge.** A pod ratio near 0.95 could be a judge loss; the team used a 0.88 pod-ratio bar
  for `PLANS_H200` entries, or ran the official check.
- **A plain stream needs many loads in flight.** A plain read needs about 64 warps per SM of outstanding loads to
  reach full bandwidth; 8 warps per SM reached only 1.1 TB/s. Per-warp bulk rings are how gemv12 gets enough bytes
  in flight with few warps.
- **Real weights have more exceptions than generated ones.** On the real checkpoint the exception count was 1-7x
  the generated judge weights' (router lo up to ~25x), so the exception epilogue costs more than the generated
  board suggests. Router lo ran 0.086-0.181% exceptions.
- **A faster isolated kernel can slow the layer.** The coded gemv12 at m16 won alone and lost in the decode layer
  because it starved a concurrent router of bandwidth. Judge such changes only by a layer A/B.
- **Decode costs grow with m on mma.sync.** HMMA issue and x loads scale with the token count, so a kernel that is
  flat in a no-math skeleton is not flat once the math is in.
- **Serial exception walks are poison.** Any per-output exception gather that serializes global loads loses tens
  of microseconds; keep exceptions in a trailer patched in the main loop, or fold them in parallel.
- **Contended shared-memory float atomics** for partial sums cost about 3.4 us for 2,048 per CTA at the tail.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Unweight: how we compressed an LLM 22% without sacrificing quality](<https://blog.cloudflare.com/unweight-tensor-compression>)
- [HPMLL/ZipServ_ASPLOS26](<https://github.com/HPMLL/ZipServ_ASPLOS26>)
- [LeanModels/DFloat11](<https://github.com/LeanModels/DFloat11>)

## Related techniques

- [Lossless fixed-length 12-bit BF16 weight codec](<../quant-weights/lossless-12bit-bf16-weight-codec.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<./lossless-bf16-in-gemm-large-m.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<../quant-weights/entropy-coded-lossless-weights.md>)
- [Hopper generic compressible memory for weights](<../hardware-os/hardware-generic-memory-compression.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<./dequant-to-smem-ss-wgmma.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<./exact-fp32-router-bf16-hi-lo-split.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)

<!-- END GENERATED REFERENCES -->
