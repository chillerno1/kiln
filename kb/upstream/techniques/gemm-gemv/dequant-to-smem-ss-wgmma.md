---
id: dequant-to-smem-ss-wgmma
name: Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)
category: gemm-gemv
secondary_categories:
  - quant-weights
  - moe
  - low-level-gpu
summary: A producer warpgroup decodes 4-bit weights once into BF16 shared-memory tiles that the MMA
  warpgroups read with SS wgmma; on H200 the shared-memory traffic this needs (~144 B/clk per SM
  against 128 available) exceeds the hardware, LiquidGEMM built it and measured it slower, and our
  SS staging variants lost 33-47%, so 4-bit weights are decoded in registers for RS wgmma instead.
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma SS vs RS operand sourcing
  - shared-memory bandwidth 128 B/clk/SM
  - warp specialization
  - stmatrix
model_features:
  - NVFP4 (E2M1 + E4M3 block scale) MoE expert weights
  - small tokens-per-expert N at decode
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge muse_moe_w4a16 and decode_layer boards)
bottleneck: memory bandwidth
related:
  - mixed-input-rs-wgmma-mainloop
  - small-m-w4a16-cta-stage-schedules
  - nvfp4-e2m1-bf16-shift-mask-decode
  - fp4-bf16-converter-census
  - smem-lut-fp4-decode
  - k-permuted-nvfp4-scale-layout-wgmma
  - early-smem-stage-release
  - per-weight-instruction-budget
  - activation-tma-multicast-cluster
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "ruled out on paper (~144 vs 128 B/clk smem); measured SS variants of the WGS MoE kernel
      lost: two-CTA SS operand staging -45 to -47% at M128/M256, scale expansion in the activation
      producer -40 to -43% at M256, an independent third scale producer -33%"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "prefill_layer fused co-resident MoE on an SS base (decode warpgroup -> smem, SS-HGMMA): v37
      +67/+55 us, v37c +40/+39 us, v37g (2 decode warpgroups) +64/+60 us, all over the +18 us kill
      line; killed as smem-bound (~68 KB per k-tile, ~530 cycles, vs ~512 wgmma cycles)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: producer-side SC6 decode .573/.599/.591; helpers .909/.913
lineage:
  origin: LiquidGEMM (arXiv 2509.01229, W4A8 on H800) built the separate dequant warpgroup as a
    baseline and rejected it for its register-to-shared round trip and synchronization; AsyncSparse
    (arXiv 2604.17834) measured a regression from 2-CTA weight multicast. The bandwidth pricing for
    our H200 shapes is the Muse team's own.
  credit:
    - LiquidGEMM authors
    - AsyncSparse authors
    - the project's Muse kernel team (research agent of 2026-10-23, Dev 4, the moe-2cta lane)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2509.01229
    - https://arxiv.org/abs/2604.17834
---

## What it does

This is a design for a 4-bit-weight x BF16-activation (W4A16) GEMM on Hopper that looks attractive and does not
work. A producer warpgroup reads packed 4-bit weights (here NVFP4: E2M1 codes with E4M3 block scales), decodes them
once into BF16 tiles in shared memory, and the consumer warpgroups run `wgmma` with both operands sourced from shared
memory (SS mode). The appeal is that decode happens once per tile no matter how many consumer warpgroups use it, and
the consumers' registers stay free for accumulators.

The Muse kernel team priced it before building and rejected it, prior art had already measured it slower, and every
SS-staging variant the team later did build lost by a third or more. The page records why, so the next engine does
not rebuild it.

## How it works

The proposed pipeline per K-stage:

1. TMA (or cp.async) lands the packed FP4 weight tile and its scales in a shared-memory ring.
2. The dequant warpgroup loads the packed bytes into registers, expands each E2M1 code to BF16 and applies the block
   scale, and stores the BF16 tile back to shared memory (`st.shared` or `stmatrix`), in the swizzled layout wgmma's
   shared-memory descriptor expects.
3. A barrier hands the tile to the MMA warpgroups, which issue `wgmma.mma_async` with A and B both described by
   shared-memory descriptors.

The pricing that killed it is a shared-memory bandwidth budget per SM. At full HBM rate on an H200 an SM receives
about 18 B/clk of FP4 weights. Writing those weights back as BF16 is 4x the bytes, and wgmma then reads the BF16 tile
again, so the design needs about 144 B/clk of shared-memory bandwidth for the weights alone (before activations
and the TMA landing writes), against 128 B/clk per SM. It cannot keep up with HBM even in the ideal case.

The second cost is the SS instruction itself at small N. The team's H200 microbenchmarks (`h200/sections/2-compute.md`
2.2) measured 20 clocks per `m64n16k16` SS wgmma against 13 for RS, because SS reads A from shared memory every
time. Decode-time MoE gives each expert only a few tokens (the Muse bs128/bs256 boards average 8.5 tokens per expert),
so N is small and that penalty is paid on every MMA.

What works instead is RS wgmma: decode the packed weights straight into the register A fragment of
`wgmma.mma_async` (weights as A with M = output features, tokens as N), overlapped with the previous fragment's
wgmma in flight. That is what CUTLASS, Machete, TensorRT-LLM, Triton, QuACK and Humming all do, and it is the Muse
kernel's design (see [mixed-input-rs-wgmma-mainloop](<./mixed-input-rs-wgmma-mainloop.md>)). At very small M, Humming and the Muse kernel switch to
`mma.sync` instead.

## Why it fits the hardware and the model

It does not fit, and the reasons generalize. The design converts an HBM-bandwidth problem into a shared-memory
bandwidth problem with 4x amplification (4 bits in, 16 bits written, 16 bits read). It can only work where shared
memory has several times the per-SM HBM rate to spare. On H200 the ratio is about 7x (128 vs ~18 B/clk) and the
round trip alone takes 8x. A narrower format (8-bit weights, 2x amplification) or a GPU with a lower HBM-to-SM ratio
would move the line. A large-N prefill GEMM reuses each decoded tile across many tokens, which lowers the SS cost per
MMA, but the Muse prefill build (v37, below) still hit the same shared-memory wall at QuACK's tile shape, so prefill
is not an escape either.

## Results

| Variant (Muse WGS MoE kernel, H200) | Measured | Verdict |
|---|---|---|
| Dequant warpgroup -> BF16 smem -> SS wgmma | priced: ~144 B/clk needed vs 128 B/clk per SM | ruled out before building (2026-10-29) |
| Two-CTA SS WGMMA operand staging, 128-row / FT32 / GS4 tiles, scalar stores | M128 -45.43%, M256 -46.64% | rejected |
| Same with `stmatrix` stores | M128 -44.91%, M256 -46.31% | rejected |
| WGS scale expansion in the activation producer (BF16 operand single / double buffers) | M256 -42.70% / -40.14%; three plain-byte buffers -40.87% | rejected |
| Independent third WGS scale producer warp with exact SC6-to-plain-byte slabs | M256 0.666 of control (-33.42%) | rejected |
| LiquidGEMM's separate dequant warpgroup (W4A8, H800, published) | slower than their in-register dequant | rejected by its authors |
| Prefill v37: fused co-resident MoE on QuACK SS-HGMMA with 1 decode warpgroup (prefill_layer board) | turn-1 sliding 564.6 -> 632.0 us, full 980.9 -> 1036.4 us (+67 / +55 us) | over the +18 us kill line |
| Prefill v37c (block-0 LDS of both halves first, per-half fragments) | +40 / +39 us | over the kill line |
| Prefill v37g (2 decode warpgroups, one half each) | +64 / +60 us, worse than one decode warpgroup | killed 2026-10-26: smem-bound |

The prefill runs isolated the cause. Adding a second decode warpgroup made v37 slower, so decode issue rate was not the
limit. Per k-tile per CTA the SS consumers read 48 KB (A 8 KB + B 16 KB per warpgroup), the decode warpgroup writes
the 16 KB BF16 A tile, plus about 4 KB of packed blob and strip: about 68 KB, roughly 530 cycles at 128 B/clk/SM,
against about 512 cycles of wgmma. QuACK's RS kernel keeps A in registers and moves about 36 KB (about 280 cycles).
A second decode warpgroup only adds `stmatrix` traffic to the bottleneck. A 640-thread variant (v37b, v37e) hung
until the consumers stopped raising their register count with `setmaxnreg.inc` (v37f). With RS needing at least
158 registers (no room for a co-resident role) and SS smem-bound, the fused co-scheduled MoE had no viable base.

The two-CTA SS staging runs used 80-89 registers, no spills, 256 asynchronous MMAs and 64 fences; segment-entry-only
fences serialized 256 of 256 MMAs. The scale-producer runs show what ncu saw when extra work sat in a producer: HBM
traffic unchanged (651 vs 656 MB), instructions 98.61M vs 93.25M, and eligible warps per cycle 0.80 vs 1.44, so the
added expansion work serialized activation delivery.

**Same failure on the Muse decode layer (Nov 2, 2026).** Moving SC6 scale expansion into the activation producer warp lost .573-.599 (eligible warps 1.44 -> .80), a third producer warp .666, and independent helper warps through a three-slot shared ring .909/.913. Expansion and release publication load the same SM resources the consumers need.

## Tradeoffs and pitfalls

- **Do the byte arithmetic first.** The decisive number (bytes per clock through shared memory per SM, against the
  hardware's 128 B/clk) takes a minute to compute and would have saved the staging experiments. Every decode
  placement should be priced in smem bytes per clock and ALU ops per weight before building.
- **Amortizing decode across consumers is the wrong goal for streaming-bound kernels.** Decode in registers costs about
  7-9 ALU ops per 8 weights (LiquidGEMM's winner: 7 instructions per 8 weights; DeepGEMM #473 also 7; the Muse decoder
  9 ALU ops, 12-13 SASS instructions in all) and runs on otherwise idle integer pipes; the smem round trip costs bandwidth that is already the limit.
- **"Free" producer warps are not free.** Moving scale expansion or decode work into a producer warp made the producer
  the bottleneck that the consumers wait on (eligible warps 1.44 -> 0.80).
- **Store/fence/ring retunes do not rescue SS staging.** The traps file closes the door on store-width, fence-placement
  and ring-only retunes of this SS pipeline; a different consumer issue structure would be needed.
- **2-CTA multicast of weight tiles has the same problem in another form.** It pays only when two CTAs need the same
  weight stage; with stream-K giving each stage to one CTA (all of a job's tokens as N), it was ruled out, and
  AsyncSparse measured a regression from it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving](<https://arxiv.org/abs/2509.01229>)
- [AsyncSparse: Accelerating Sparse Matrix-Matrix Multiplication on Asynchronous GPU Architectures](<https://arxiv.org/abs/2604.17834>)

## Related techniques

- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<./small-m-w4a16-cta-stage-schedules.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<../quant-weights/fp4-bf16-converter-census.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<../quant-weights/smem-lut-fp4-decode.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<../quant-weights/k-permuted-nvfp4-scale-layout-wgmma.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<./early-smem-stage-release.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [TMA multicast of activations across a CTA cluster for small-M dense GEMM](<./activation-tma-multicast-cluster.md>)

<!-- END GENERATED REFERENCES -->
