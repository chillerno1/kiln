---
id: decode-once-rs-wgmma-expert-weights
name: Decode-once register-sourced wgmma for expert weights
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - quant-weights
summary: Dequantize a hot expert's FP4 weights once into wgmma register-sourced (RS) A fragments and
  reuse them across all of that expert's tokens (N=64-128) instead of re-decoding per 8- or 32-token
  mma.sync group; competitors made it pay at T=128-256, but in the project's Muse MoE kernel it lost
  every time to the 96-register cap at 2 CTAs/SM, ptxas wgmma serialization, and tails.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
hardware_features:
  - wgmma m64nNk16 with A from registers (RS)
  - 128B-swizzled K-major B descriptors (SBO 1024)
  - __launch_bounds__(288,2) register cap 96
  - ptxas C7512 / C7513 / C7515 / C7520 wgmma serialization warnings
  - uniform datapath descriptors (__reduce_max_sync)
  - setmaxnreg
model_features:
  - NVFP4 (E2M1 + E4M3 block-16 scale) routed experts
  - skewed routing where some experts get 17-80+ tokens at bs128/256 or T=753 prefill
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - mixed-input-rs-wgmma-mainloop
  - swap-ab-mma-sync-tiny-token-tiles
  - launch-bounds-register-cap-occupancy
  - setmaxnreg-producer-consumer-register-split
  - unique-expert-dedup-token-grouping
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - dequant-to-smem-ss-wgmma
  - moe-last-wave-tail-splitting
  - stream-k-weight-streaming-moe
  - size-dispatched-moe-paths
  - per-expert-token-tile-selection
  - warpgroup-pingpong-moe-gemm
  - taller-tiles-amortize-activation-reads
  - hot-expert-grid-split
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Attempt A killed at SASS (N=96/64: 28.0 instr/tile vs kill line 21; N=128 C7512). Attempt B
      (swap-AB N=64, experts >= 17 tokens): bs128 254.6 vs 195.7 us, bs256 366.9 vs 256.4 us on H200
      (-30% / -43%)"
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: 21.4 weights/clk/SM microbench; 1.40x per weight-clock at N32 but bs256 287 vs 265 us (v17)
      on the MoE board -> killed; prefill port at T=753 priced ~400 vs CUTLASS 445 us, on hold
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: "Open: <= -15 us estimated at bs256 but needs > 112 registers. Competitor references: lee101
      wx path v16 218 us / v32 258 us; infraax stage-once MoE 1.436 -> 1.486"
  - project: muse-serving
    status: rejected
    date: 2026-10-23
    result: Killed on the kernel track before serving, which reused the vjeux design. Decode-once
      (DUPSKIP) ceiling <= 9% at bs256; MoE board closed at v17 2.038x
lineage:
  origin: The RS-wgmma mixed-input mainloop (decode low-bit weights into register A fragments, overlap
    with in-flight wgmma) is CUTLASS's and Machete's (Neural Magic / Red Hat). The decode-once
    hot-expert items in the Muse kernel (attempts A and B, moe_rs) are original to the project's
    Muse kernel team (Dev 4). Public OKC competitors lee101 (openkernels wx path) and infraax
    (32-token hot-expert chunks) shipped working large-M variants that the team read on 2026-11-01.
  credit:
    - NVIDIA CUTLASS
    - Neural Magic / Red Hat (Machete)
    - Muse kernel team Dev 4 (attempts A, B, moe_rs)
    - lee101 (openkernels)
    - infraax (okc-kernel-challenge)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/
---

## What it does

A W4A16 MoE kernel built on mma.sync decodes each 16x16 FP4 weight tile into FP16/BF16 fragments and multiplies it
against 8 tokens (m16n8k16, one mma per 8 tokens). An expert with 64 tokens re-decodes the same weights eight times.
At bs128/256 decode and mid-size prefill the Muse kernel was issue-bound on that decode plus one mma.sync per 8
tokens.

Decode-once flips the loop: decode an expert's weight tile once into registers in the exact layout wgmma's
register-sourced A operand expects, then run `wgmma m64nNk16` with N = 64-128 tokens from shared memory. Weight
decode is amortized over N tokens instead of 8, and tensor work moves to the faster wgmma pipe. In the project's Muse kernel
it applied only to "hot" experts (17+ or 33+ tokens); cold experts stayed on mma.sync.

## How it works

**Step 1, fragment identity (passed).** The team's v15 decode output is already a valid wgmma m64nNk16 A fragment
with no format change. B (activations) goes to shared memory K-permuted to undo the weights' K permutation and
128-byte swizzled (`wg_pair_off`), descriptor K-major with SBO 1024 and swizzle 1. Versus an FP32 product of the
dequantized weights: rel L2 2.1e-8 to 6.4e-8 (attempt A, N=64/128) and 6e-8 (attempt B's swizzle-free image layout,
LBO 1024 / SBO 128).

**Attempt A (decode-once items, N<=128, experts >= 33 tokens).** One item = expert x 128 weight rows x all its
tokens. Consumer loop in CUTLASS order: `wait_group 3 -> decode slot j -> fence -> wgmma -> commit`, 4 A register
slots, stage release two slots late. Per tile at N=96: decode 12 + scale ~1 + HGMMA/ARRIVE/DEPBAR 3 + 3 uniform
descriptor ops + ~8 slot overhead (mbarrier wait/parity, release, wrap, rematerialized smem base, loop) = 28.0
instructions, against a kill line of 21.

**Attempt B (swap-AB, N=64, experts >= 17 tokens).** Hot experts split into ceil(c/56) balanced groups of <= 56 tokens
(one N=64 tile from `row0 & ~7`). A hot item = (group, 128-row block, K split); a 128-K stage holds 9,216 B of packed
weights plus two 8 KB B slabs inside the existing 35 KB stage slots (3 stages, 2 CTAs/SM). GEMM1's consumers write a
sorted X image after routing (published with release/acquire plus `fence.proxy.async`); GEMM1's hot epilogue writes
GEMM2's input image directly. 2 A slots, `wgmma x4, commit, wait<1>, decode next slab`. Moving descriptors to
32-bit halves, a constant high word, a pinned smem base and branch-free release took the hot loop from 26.6 to 21.12
/ 21.0 instructions per tile, at the kill line, so it went to timing.

**moe_rs (Dev 4, 2026-10-25).** A standalone kernel: decode each expert's weights once per group of <= 64 routes into
registers and run RS-wgmma at N=64. Microbench: 21.4 weights/clk/SM with streamed weights, 1.40x the mma.sync
kernel per weight-clock at N=32. Priced for prefill at T=753 (~36 routes per expert, one group each): 1.61 G weights
at 21.4 x 132 SMs x 1.8 GHz = 5.08 T weights/s, ~317 us compute-bound above a ~200 us byte floor.

**What competitors did (lee101 openkernels wx path, T=128-256).** One pass per (expert, 128-row block) over all its
tokens, dequantized A in registers feeding wgmma RS. 4-chunk group slots `[activation tiles | weights]` of 69.6 KB x 3;
16 consumer warps (4 per scheduler) at 95-96 registers. WXG2: one wgmma group per 64-K chunk with two A register sets
alternating by chunk parity and `wait_group 1` (27.9 -> 23.5 instructions per word). UDESC: slot base via
`__reduce_max_sync` so descriptor math runs on the uniform datapath (23.5 -> 22.9). Issuing all W13 loads before any
W2 (LAG 64) was 1.57x faster on H100; Little's law said 37 KB in flight per SM caps at ~2.4 TB/s and ~147 KB per SM
is needed. infraax decoded each hot expert's weights once per 32-token chunk, had one CTA loop several n-blocks over
one staged activation tile ("stage-once"), and used `__launch_bounds__(128,3)` for residency.

## Why it fits the hardware and the model

The payoff needs many tokens per expert. Routing at bs256 over the Muse model's local experts put 66% of routes on
experts with >= 17 tokens (6.8 such experts per call), 44% at bs128 and 10% at bs32. The cost is registers: an RS A
fragment set for m64 plus N/2 FP32 accumulators per thread competes with the cold mma.sync path's state. On H200
with 288 threads and 110 KB smem, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` gives 2 CTAs/SM only at <= 94
registers (104+ drops to 1), and ptxas caps `__launch_bounds__(288,2)` at 96, not 112. The Muse kernel needed 2
CTAs/SM to keep enough bytes in flight, so the hot path had to fit beside the cold path in 96 registers.

Tensor time does not improve: m64n64k16 RS is 32 SM clocks, 8 clocks per warp tile, versus 1.5 clocks per (warp tile,
8 tokens) for mma.sync. A 17-24-token expert padded to N=64 costs 8 vs 4.5 clocks per tile on the tensor pipe. At
N=96 attempt A was tensor-bound anyway (384 SM clocks per CTA-slab vs ~224 issue); the only gain was issue slots,
which the DUPSKIP dedup experiment already bounded at <= 9% at bs256.

## Results

| Variant | Conditions | Result |
|---|---|---|
| Attempt A, N=128 | H200, 288 threads, 2 CTAs/SM | C7512: ptxas serializes wgmma for lack of registers (94 regs) |
| Attempt A, N=96 / N=64 | same | 90 / 74 regs, clean, 28.0 instr/tile (kill 21); unrolling 2 slots/iter reaches 26.25 but triggers C7513. Killed, not benched |
| Attempt B (swap-AB N=64, >= 17 tokens) | H200, 8 seeds x 8 reps, graph replay, 256 MB flush, vs head b40641f | bs128 254.6 vs 195.7 us, bs256 366.9 vs 256.4 us (both orders agree). Killed |
| Attempt B isolation | bs256, hot path compiled out | HEAD launch bounds 262.0 (plumbing free); `__maxnreg__(112)` alone 318.1 (-18%); compiled in, 1 CTA/SM 372.7 |
| Attempt B hot on vs off, same binary | 6 seeds x 8 reps | bs128 hot 1.2% slower, bs256 5% slower, bs32 neutral |
| moe_rs | MoE board bs256 | 287 vs 265 us (v17): killed; lost ~64 us to tails (~42), overrun (13), permute (4.7), routing (4) |
| moe_rs prefill port | T=753, priced | ~330-360 us, revised to ~400 vs CUTLASS 445 (full kernel ~12% under microbench rate plus wave tails; busy experts with 60-80 routes split into 64 + rest and re-read weights; refuses M > 512). On hold |
| Token-dimension weight reuse | bs256, estimate | <= -15 us, needs > 112 registers; open |
| lee101 wx path | H200 MoE board | board 1.607 -> 1.874 from WXG2; final verify16 218 us, verify32 258 us |
| infraax | H200 MoE board | 1.255 -> 1.436; `__launch_bounds__(128,3)` +1-3%; stage-once +8-13% -> 1.486; Marlin stays at T=32 (0.87-0.92x) |

## Tradeoffs and pitfalls

- **Register caps tax every path in the kernel.** A `__maxnreg__(112)` set for the hot path slowed the unchanged cold
  mma.sync loops by 18% even though their SASS loops looked the same. Put hot items in their own kernel with their
  own register budget (untried follow-up), or run them as a second persistent grid. A third untried follow-up was
  unrolling the stage index so the wgmma descriptors become immediates.
- **Check the real register cap.** With 288 threads at 2 CTAs/SM the cap is 96, not the 112 the team assumed; measure
  with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (dev/wg_occ.cu).
- **ptxas serialization warnings decide feasibility before any timing.** C7512: wgmma serialized for lack of
  registers (any register prefetch can trigger it). C7513: an A set or descriptor redefined while wgmma is in flight,
  or a stage release inside the k16 sequence (so three rotating A sets are impossible). C7515: zero-initialized
  accumulators; use scale-d = 0 on the first step. C7520: wgmma on a divergent path inserts a warpgroup arrive.
- **N padding wastes tensor time** for 17-56-token experts; smaller N instantiations (N=24-56) were the untried fix.
  On H100 wgmma per SM costs 7.5-8.7 ns at N8/16, 9.2-10.5 at N32, 18.2-19.2 at N64, so padding to N8 is free at
  N<=32 but N64 doubles the cost.
- **Per-k16 fence/commit/wait loses everywhere** (lee101: d1 75 vs 55 us). Two A sets by parity with `wait_group 1`
  is the working pattern.
- **Hot items re-read sorted activations from L2** at ~2.7x the weight bytes; L2 can bind if all SMs run hot items.
- **Tails and glue eat the inner-loop win.** moe_rs's 1.40x per weight-clock vanished into wave tails, permute and
  routing at bs256.
- **Warps per scheduler beat instruction count** in lee101's runs: 4 warps per scheduler at 19.9 instructions per
  word beat 2 per scheduler at 16.9 by ~6%. SM clock dropped 1979 -> 1808 MHz under dequant + mma power draw (~9% of
  the gap).
- **Related dead ends (Muse):** raising mma.sync grouping to 64 tokens hit 96 registers with 140-236 B of spill stores
  (compile gate fail); per-group readiness flags cost 2 CTAs/SM; a bs1 single-kernel stream was 1.13x slower.
- **Competitor dead ends.** infraax: a per-warp cp.async 8-stage ring was +11% per CTA but -22% net from residency
  3 -> 2; a warp-specialized MoE was parked because ~80 lane-varying 1-D `cp.async.bulk` copies per stage serialize
  as an ELECT / R2UR / UBLKCP loop (1.7-3x slower), and repacking to 2 copies per stage still gave 0.82x. lee101: 2-CTA
  TMA multicast with `mbarrier.arrive.release.cluster` was 3x slower per stage, a plain `.shared::cluster` arrive
  still lost (523 vs 455 cycles), and the mbarrier watchdog fires after 2^22 polls.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs](<https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/>)

## Related techniques

- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)](<./warpgroup-pingpong-moe-gemm.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<../gemm-gemv/taller-tiles-amortize-activation-reads.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)

<!-- END GENERATED REFERENCES -->
