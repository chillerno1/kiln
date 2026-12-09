---
id: swap-ab-mma-sync-tiny-token-tiles
name: Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)
category: gemm-gemv
secondary_categories:
  - moe
  - low-level-gpu
  - quant-weights
summary: For decode-sized M, compute Y^T = W . X^T so weight rows fill the 16-row MMA M side and the
  few tokens sit in an n8 tile; with mma.sync m16n8k16 this issues as many MMAs per weight as wgmma
  m64n8k16 without fence/commit/wait or descriptor work, so keep mma.sync for experts with up to
  ~32-48 tokens and avoid narrow wgmma variants.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16
  - ldmatrix.x2 / ldmatrix for the token operand
  - wgmma m64nNk16 RS (comparison)
  - ld.global.nc.L1::no_allocate register prefetch
model_features:
  - MoE with few tokens per expert at decode (top-k routing spreads a small batch over many experts)
  - dense projections at batch 1-64
models:
  - Qwen3.5-9B
  - Qwen3.6-27B
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - wgmma-rs-vs-ss-small-n
  - small-n-bf16-mma-gemv
  - cp-async-cg-ldmatrix-small-m-gemv
  - mixed-input-rs-wgmma-mainloop
  - decode-once-rs-wgmma-expert-weights
  - small-m-w4a16-cta-stage-schedules
  - tensor-cores-win-exact-gemv
  - token-count-kernel-dispatch
  - per-weight-instruction-budget
  - nvfp4-e2m1-bf16-shift-mask-decode
  - warp-interleaved-weight-layout
  - instruction-cache-hot-code-budget
  - ptxas-wgmma-serialization-avoidance
  - decode-gemv-split-k-sizing
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: RTX 5090 decode shapes at 89-97% of 1.68 TB/s DRAM, 0.93-0.99x of cuBLAS best (e.g.
      27b.gateup M=1 213.4 vs 217.7 us); the remaining gap is ~1 us of per-launch TMA ramp/tail
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "H200: mma.sync 16.6 instr per 16x16 weight tile at 1 n8 tile vs ~24.5 flat for a CUTLASS RS
      wgmma loop; Dev 4's wgmma RS build at N=32 lost 1.8x (592 vs 442 us at bs256); narrow N32
      wgmma per-issue branch T753 758.448 -> 767.674 us (rejected)"
lineage:
  origin: "The orientation is standard in small-M mixed-input kernels: cuBLAS's small-M kernels (seen
    in disassembly by sass-gemm), Marlin, Machete and TensorRT-LLM. The mma.sync-below-a-threshold
    policy is in vLLM's Humming (mma.sync for dense M <= 16 and MoE tiles <= 32 rows) and Novita's
    Chord (mma.sync swap-AB below 18.75 routed rows per expert). The instruction-count analysis per
    16x16 tile and the narrow-wgmma negative results are the project's Muse team's."
  credit:
    - NVIDIA cuBLAS
    - IST-DASLab (Marlin)
    - Neural Magic / Red Hat (Machete)
    - vllm-project / inclusionAI (Humming)
    - Novita AI (Chord)
    - infraax
    - alygg77
    - sass-gemm session (project contributors)
    - Muse kernel team (project contributors / Codex)
  confidence: high
  source_urls:
    - https://blogs.novita.ai/ar/novita-chord-w4a16-moe/
    - https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel
    - https://github.com/IST-DASLab/marlin
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/inclusionAI/humming
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/vllm-project/humming
    - https://github.com/vllm-project/vllm/pull/63265
    - https://raw.githubusercontent.com/novitalabs/chord/main/docs/design.md
---

## What it does

A normal GEMM `Y = X . W^T` puts tokens (rows of `X`) on the MMA's M side. Tensor-core MMAs have a minimum M of 16
(`mma.sync m16n8k16`) or 64 (`wgmma m64nNk16`), so at decode, with 1-8 tokens, most of every MMA is padding and the
grid has too few CTAs. Swap-AB computes the transpose, `Y^T = W . X^T`: weight rows (output features) fill the M
side and tokens sit on N, whose minimum is 8. With 1-8 tokens, an `m16n8k16` MMA does 16 output features times 8
token slots, and only the token side is padded.

The second half of the technique is the instruction choice. On Hopper, `wgmma` with N = 8 issues exactly as many MMAs
per weight as `mma.sync m16n8k16` with swap-AB, but adds warpgroup fences, commit/wait groups and descriptor or
uniform-datapath bookkeeping, and has a fixed issue floor. So for tiny N the cheaper instruction is the older one.
Several independent kernels (Humming, Chord, infraax's, the Muse team's) arrived at the same rule: mma.sync for
experts with up to ~20-48 tokens, wgmma only for hot experts with more.

## How it works

**Operand mapping.** The weight tile is the A operand (16 rows of output features x 16 k). The token activations are
B (16 k x 8 tokens), loaded with `ldmatrix` (sass-gemm uses `ldmatrix.x2` for one n8 fragment per warp). The
accumulator fragment holds 16 features x 8 tokens in fp32. For more tokens, a warp keeps several n8 accumulators and
reuses each decoded A fragment across them, so the weight decode cost is paid once per weight per warp whatever the
token count (up to the register budget).

**Weights pre-permuted into fragment order.** Because the weights are constant, they can be stored so a lane's A
fragment is one contiguous load:

- Muse's NVFP4 kernels: one 32-bit word holds the 8 E2M1 codes a lane needs for one 16x16 A fragment, so a 128-bit
  load feeds four MMAs (the Marlin-style offline permutation); each fragment needs two NVFP4 scales (rows g and g+8).
- infraax's W4A16 MoE: the same u32-per-fragment packing, two batches of weights prefetched straight into registers
  with `ld.global.nc.L1::no_allocate.v4.u32` (no shared-memory ring), activations through `ldmatrix`, split-K with a
  last-CTA fix-up and SwiGLU fused.
- Chord (Novita): INT4 group-32, decode `lop3 -> hsub2 -> hmul2`, 4-6 stage `cp.async` ring, `(8|16|24) x 256 x 64`
  tiles at 3 CTAs/SM, scales lane-permuted so rows r and r+8 arrive as one BF16 pair.

**Filling the GPU.** With weights on M, the grid is `out_features / tile_M` CTAs, which at decode may still be too
few. sass-gemm adds runtime split-K over `gridDim.y` (fp32 partials, reduced by a second kernel) to fill 170 SMs.
Its autotuned decode configs look like `bf16_swap_w128xt8x128B_s5_8x1_sk4`: 128 weight rows by 8 tokens per CTA,
128-byte k-blocks, 5 stages, 8x1 warps, split-K 4.

**Choosing the MMA by token count (Muse cost model, H200).** Count warp instructions per 16x16 weight tile per warp:

| Path | Instructions per 16x16 weight tile | Scaling with tokens |
|---|---|---|
| mma.sync v15 (weights as A, tokens n8) | 16.6 at one n8 tile, 23.5 at four | about +2 per extra 8-token tile |
| CUTLASS-style RS wgmma loop | ~24.5 | flat (15 decode, 1 HGMMA, 2 WARPGROUP, ~7 uniform-datapath) |

Break-even is near N = 48-64 tokens per expert. At bs128 the busiest expert sees at most 60 tokens and at bs256 at
most 115 (mean 8.5), so wgmma helps only for the few hot experts at large batch. Humming's sm90 policy uses mma.sync
for dense M <= 16 and MoE tiles of <= 32 rows; Chord switches to wgmma above ~18.75 routed rows per expert. Chord also
makes the first N=8 token tile unconditional and guards later ones ("semi-static": 186 vs 216 us against a fully
dynamic token loop, -7% cycles), picks block-M from tokens per expert over a sampled routing, adds stream-K on the K
tail, does not split hot experts, and keeps one packed layout in register-fragment order for every schedule. Red Hat's
Machete write-up likewise says Machete (wgmma) is best only at batch 128 and above.

## Why it fits the hardware and the model

Decode GEMMs are weight-bandwidth-bound: the job is to stream each weight byte once and spend as few issue slots as
possible decoding it. Swap-AB makes the decoded weight fill all 16 MMA rows, so tensor-core work per weight is
constant and tiny. On H200 at 4.3 TB/s, the Muse team's issue budget is ~0.078 warp-instructions per weight, and the
mma.sync path sits at 0.077, flat to N = 8.

MoE amplifies the case: top-k routing turns a batch of 32-256 tokens into a few tokens per expert, so nearly every
expert GEMM is a tiny-N GEMM even at large batch. Dense models only need this at small batch.

It stops paying once N is large enough that wgmma's single instruction per 64 rows beats mma.sync's per-16-row
issue, or when a kernel can decode weights once into shared memory for several consumer warpgroups (SS wgmma).

## Results

| Project | Setting | Measured |
|---|---|---|
| sass (RTX 5090, bf16) | 9b / 27b projections, M = 1, 16, 64 | 89-97% of 1.68 TB/s; 0.93-0.99x of cuBLAS exhaustive best (27b.gateup M=1: 217.7 us ours vs 213.4 cuBLAS, 97% BW); the 4-8% gap is fixed per-launch TMA ramp-up and tail, ~1 us on ~20 us |
| muse-kernel (H200), Dev 4 | wgmma RS at N = 32 instead of mma.sync | lost 1.8x: NOREARR 592 vs 442 us at bs256; no instruction saving at N = 32 (mma.sync 26.6 vs wgmma 25.9 + 10.4 per tile, v11-era) |
| muse-kernel, 2026-10-25 | narrow N32 wgmma chosen per issue for experts with <= 32 routes, inside the N64 tile (prefill_layer) | T753 758.448 -> 767.674 us (factor 0.988), 16K 0.9994; rejected. 168 registers, no spill, but extra per-issue control and twelve backend N8 sites |
| muse-kernel | width chosen once per tile (complete N32/N64 loops with their own tail drains) | T753 758.752 -> 752.901 us (1.0078), 16K 1.0009 with mixed orders; inconclusive, not shipped. Static instructions +17.3% |
| alygg77 (H200, negative results "prefill #3") | narrower wgmma instantiations, composite tiles | ptxas C7511/C7512 (serialized wgmma); ~10 ns per extra wgmma per k16 step; N32 items floor ~9.2 us whether or not decode or MMA is removed |
| infraax (public OKC repo) | streaming split-K W4A16 MoE on mma.sync | MoE board 1.175 -> 1.255; bs1 43.7 us (GEMM1 17.0 + GEMM2 13.2 + epilogue 4.8 + route 1.1); ~1.7 TB/s at small M. Knob twins at T=1, none won: grid z 2 -> 8 -1.4 us, PDL trigger after the k-loop -0.5 us (the early trigger was right), 8-row x staging -6 us; small-M route on a side stream +1.1 us (kept) |
| Chord (Novita, H200 EP8 decode) | INT4 group-32 MoE | 1.16-1.24x over Humming; streams 3.2-3.6 TB/s, below the Muse kernel's ~4.35. Muse's read of its decode floor: ~4 LOP3 + 1-3 SHF + 4 HMUL2 = 9-11 instructions per 8 weights against the Muse kernel's 12; at bs256 with N = 16 two MMAs share one decoded tile, halving decode per MMA (analysis only, unmeasured by us) |
| Humming (vLLM PR [#63265](<https://github.com/vllm-project/vllm/pull/63265>), H200) | mma.sync at M 1-16 | 0.61-0.69x of Machete's time at M 1-16, 0.81-0.88x at 32-128 |

The Muse 2026-10-29 strategy log adds a supporting datapoint: the MID path's 8-token jobs on mma.sync ran 11% fewer
instructions per decoded word than WGS's wgmma path (no warpgroup fence/wait or descriptor work) and were 13% faster on
identical routings, and 65-75% of large-T bytes are 8-token jobs.

## Tradeoffs and pitfalls

- **Do not branch between MMA widths per K step.** The rejected narrow-MMA build reconverged different asynchronous
  wgmma widths at every K operation; the control flow, extra warpgroup operations and i-cache growth cost more than
  the padded MMA work saved. If a width switch is tried at all, choose it once at group entry with complete
  per-width loops and tail drains (the width-region build), and expect a small, noisy result.
- **Narrow wgmma instantiations and deep waits trigger ptxas serialization warnings** (C7511/C7512): check ptxas output
  for them before timing.
- **Extra bulk copies per stage slow every N32 item** even when they move fewer bytes (alygg77).
- **mma.sync on H100/H200 caps throughput at large M.** pocket-engine saw its mma.sync path top out near 1 TB/s of
  3.35 on H100 for mid-size batches, so bf16 cuBLAS (wgmma) wins above ~8 rows there; keep a wgmma or cuBLAS path for
  large M and dispatch by token count.
- **Split-K needs its own reduction pass** (sass-gemm uses a second kernel) or an in-kernel last-CTA fix-up
  (infraax); the fix-up must stay cheaper than the SM fill it buys.
- **Per-launch fixed cost dominates at decode.** sass-gemm's remaining 4-8% gap to cuBLAS was TMA ramp-up and tail,
  not bandwidth; PDL or fusion addresses that, not the MMA shape.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vLLM x Novita AI: Chord W4A16 INT4 MoE Kernel لنماذج Kimi K2.x - Novita](<https://blogs.novita.ai/ar/novita-chord-w4a16-moe/>)
- [Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs](<https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vllm-project/humming](<https://github.com/vllm-project/humming>) — [Citation 1](<https://github.com/inclusionAI/humming>), [Citation 2](<https://github.com/vllm-project/humming>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [\[Quantization\] Prefer Humming before Machete for 4-bit weights on SM90](<https://github.com/vllm-project/vllm/pull/63265>)
- [novitalabs/chord](<https://raw.githubusercontent.com/novitalabs/chord/main/docs/design.md>)

## Related techniques

- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<./cp-async-cg-ldmatrix-small-m-gemv.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<./small-m-w4a16-cta-stage-schedules.md>)
- [Tensor cores beat CUDA-core GEMV at every M>=1 when the result must be exact](<./tensor-cores-win-exact-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<./warp-interleaved-weight-layout.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)

<!-- END GENERATED REFERENCES -->
