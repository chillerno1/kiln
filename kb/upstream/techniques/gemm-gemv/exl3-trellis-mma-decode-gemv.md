---
id: exl3-trellis-mma-decode-gemv
name: EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs
category: gemm-gemv
secondary_categories:
  - moe
  - quant-weights
  - low-level-gpu
summary: Decode EXL3 mul1 trellis codes straight into the register layout of an FP16
  mma.sync.m16n8k16 B fragment (no dequantized weights in memory or shared memory), feed the 1-8
  tokens as the A operand, split K four ways across the warps of a CTA with a fixed-order
  shared-memory reduce, and keep 2-3 cp.async.cg stages of packed tiles in flight per warp, so M=1
  and M=5-8 verify widths cost the same bandwidth on an RTX 3090.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P)
  - i7-12700K AVX-VNNI
hardware_features:
  - mma.sync.m16n8k16 FP16 tensor cores
  - cp.async.cg multi-stage pipeline
  - dp4a
  - lop3
  - __funnelshift_r
  - __ldcs streaming loads
  - shared-memory split-K reduction
model_features:
  - EXL3 mul1 trellis weights (cb=2, k2 = 10 or 12, i.e. 5 or 6 bpw)
  - Hadamard-128 input/output rotation
  - MoE routed experts with unique-expert grouping
  - speculative verify widths up to 8
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - funnelshift-trellis-state-extract
  - integer-k-trellis-branchless-decode
  - trellis-tile-position-order-for-gemv
  - hadamard-128-expert-rotation
  - hadamard-in-register-gemv-input
  - exl3-int8-gemv-pf4-prefetch
  - trellis-int8-dot-product-gemv
  - unique-expert-dedup-token-grouping
  - cp-async-weight-staging-bytes-in-flight
  - decode-gemv-split-k-sizing
  - swap-ab-mma-sync-tiny-token-tiles
  - synthetic-floor-kernel-trellis-decode
  - verify-pass-expert-gemv-tuning
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B: 4-way split-K took M=1 trellis MoE 5.41 -> 3.87 ms/token;
      persistent 2-N-tile 3-stage kernel -30% kernel time, -1.0 ms/step"
  - project: q38x
    status: default
    date: 2026-12-07
    result: "RTX 3090, Qwen3.8-27B dense: ~820 GB/s for M=1 and M=5..8 per the kernel comment (936 GB/s
      peak); __ldcs variant 660-760 GB/s"
  - project: dsx
    status: rejected
    date: 2026-10-22
    result: "RTX 3090, DeepSeek-V4.1 6-expert decode GEMV: T16 100 / 107 / 126 us vs the better mul1
      kernel 149 / 135 / 162 us; ExLlamaV3 exl3_moe_coop 209 / 196 / 239 us per layer vs dsx 124 /
      122 / 136"
lineage:
  origin: "EXL3 format, the mul1 / mcg / 3inst codebooks and the 16x16 tile order are turboderp's
    ExLlamaV3 (itself derived from QTIP, Cornell RelaxML). The register-fragment decode into
    mma.sync, the 4-way warp split-K and the 2-N-tile 3-stage kernels were written in the project's
    q4x agent sessions; the persistent cp.async MoE idea came from seppia PR #22, and the cp.async
    staging lesson from dsx's t16.cuh. q38x ported the q4x kernels to a dense model."
  credit:
    - turboderp (ExLlamaV3)
    - Cornell RelaxML (QTIP)
    - sfumato-ai (seppia)
    - the project's q4x / q38x agent sessions
    - dsx sessions (project contributors)
  confidence: high
  source_urls:
    - https://github.com/Cornell-RelaxML/qtip.git
    - https://github.com/sfumato-ai/seppia/pull/22
    - https://github.com/turboderp-org/exllamav3
---

## What it does

EXL3 stores each 16 x 16 weight tile as a trellis bit stream: every weight is a k-bit step in a shift register, and
the 16-bit window at each position is hashed through a fixed "codebook" function into an FP16 value. Decoding costs
a handful of integer ops per weight, so a scalar GEMV that decodes and then does FMAs is ALU-bound before it reaches
DRAM speed, and every extra verify token multiplies the FMA work.

The q4x engine (Qwen4-35B-A3B on two RTX 3090s) and q38x (Qwen3.8-27B on an RTX 3090) avoid both problems: the
decode writes its FP16 outputs directly in the register layout of an `mma.sync.m16n8k16` B fragment, and the tensor
core does the multiply for 1-8 tokens at once. One decoded tile feeds two MMAs per 16 x 16 tile regardless of
whether one or eight tokens are present, so verify widths up to 8 cost almost exactly what M = 1 costs. The rest of
the design is about keeping enough bytes in flight: K is split four ways across the warps of a CTA, each warp keeps
2-3 packed tiles in flight with `cp.async.cg`, and the partials are reduced in shared memory in a fixed order.

## How it works

**Format (q4x spec #14, bit-identical to exllamav3).** A `[N, K]` matrix (K and N multiples of 128) is stored as
`[K/16, N/16]` tiles of `8 * k2` u16 words (k2 = 2 x bits: 10 for 5 bpw, 12 for 6 bpw; odd k2 gives half-integer
rates), plus `suh [K]` and `svh [N]` FP16 sign/scale vectors. Forward is
`y = had128(had128(x * suh) @ W_inner) * svh`: the input is rotated once by a 128-point Walsh-Hadamard transform and
stored as FP16, the GEMV runs on the rotated basis, and the output transform is applied afterwards (q38x also has a
kernel that fuses a split-K reduce with the output transform, `had128_splitk_f32`).

**Decode (`exl3_dq8<K2, CB>`).** For 8 consecutive positions of a tile, extract the 16-bit trellis windows from the
packed words (a funnel shift of two 32-bit words per window), then apply the codebook. For mul1 (cb = 2, the
default):

```cpp
uint32_t x = w * 0x83DCD12Du;                     // hash
uint32_t s = __dp4a(x, 0x01010101u, 0x6400u);     // byte sum + FP16 exponent bias -> FP16 bit pattern
__half h  = __ushort_as_half((uint16_t)s);
h = __hfma(h, k_inv /*0x1eee = 1/147.7*/, k_bias /*0xc931 = -10.39*/);
```

The byte sum of four uniform bytes is an Irwin-Hall(4) variable, which approximates a Gaussian; the other codebooks
(mcg: multiply + `lop3` + `hadd`; 3inst: multiply-add + `lop3` + `hadd`) are also supported. The 8 outputs come out
as four `__half2` in exactly the order the B fragment needs (`frag[0..1]` for the lower 8 output columns,
`frag[2..3]` for the upper 8), so they are reinterpreted as `uint32_t` and passed to the MMA with no shuffle.

**MMA (M <= 8).** The A operand is the rotated FP16 activation: lane `gid = lane >> 2` loads row `gid` (one token),
two `uint32` (`a0`, `a2`) per 16-wide K step; rows 8-15 of A are zero registers. Each 16 x 16 tile becomes two
`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (one per 8-column half), and only the `d0, d1` outputs (rows
0-7) are kept.

**4-way split-K inside a CTA.** A 128-thread CTA owns one (q4x grouped kernel) or two adjacent (n32 kernels) 16-row
N tiles. Warp w takes K tiles `w, w+4, w+8, ...`, accumulates in registers, then writes partials to
`sh_red[4][...]`; after `__syncthreads` threads sum the four partials in fixed order and store FP32 (no atomics,
deterministic). Before this, q4x's gate_up launched only N / 16 = 64 tiles per expert (about 3 warps per SM on 82
SMs) and each walked 128 K steps serially, leaving GDDR6X latency exposed.

**2-N-tile, 3-stage cp.async pipeline (`trellis_splitk_mma_n32_t8_impl`, q4x [revision omitted]; same body in q38x).** Tiles
`(kb, nb0)` and `(kb, nb0 + 1)` are contiguous in memory (320 B at 5 bpw, 384 B at 6 bpw), so one coalesced
`cp.async.cg` burst uses 20-24 lanes instead of 10-12. Each warp has a private 3-deep ring `s_tile[warp][3][96]`;
it issues two stages ahead, then per step issues the next pair and `cp.async.wait_group 2` (1 or 0 at the tail),
`__syncwarp`, decodes from shared memory and runs four MMAs reusing the same A registers for both N tiles. Shared
memory is 4.5 KB of tiles + 4 KB of reduce buffer = 8.5 KB, so 6 CTAs fit per SM (`__launch_bounds__(128, 6)`).

**Earlier q4x expert kernels (7b5b120, 2026-12-04).** `moe_trellis_inner_mma_mul1` (M = 2-16) and
`moe_trellis_inner_m1_mul1` (M = 1) iterate the step's unique experts, each warp decoding 16 x 16 tiles into
`exl3_dq8` fragments; register use was kept low to hold occupancy, and the down projection's partials are reduced by
`moe_trellis_down_reduce`.

**Expert loop (q4x MoE).** `moe_trellis_inner_mma_mul1_t8` runs grid `(N / 32, min(max_uniq, 24))` and each CTA row
loops `for u = blockIdx.y; u < *n_uniq; u += gridDim.y` over the step's unique experts (read from device memory, so
the CUDA graph stays fixed), taking each expert's slot list. This replaced a grid sized to `max_uniq = 64` that
launched mostly empty CTAs when only 10-15 experts were active.

**q38x `__ldcs` variant.** 8 warps split K inside the CTA, each warp owns 4 adjacent N tiles (64 columns) and loads
their 160 or 192 words with full 32-lane `__ldcs` (streaming, evict-first) into a 2-deep register prefetch ring,
with the per-lane bit-extraction offsets precomputed outside the loop. It uses the FP16-accumulate MMA
(`f16.f16.f16.f16`, twice the GeForce sm_86 rate) and folds the FP16 accumulators into FP32 every 4 K tiles.

**Prefill.** Separate kernels (`trellis_n64_mma_prefill64`, `moe_trellis_inner_mma_prefill_mul1`) use 64 x 64 tiles
with no split-K: 4 warps own 4 adjacent N tiles and share a double-buffered FP16 activation tile, so each trellis
tile is decoded once per 64 tokens (8 MMAs per decode), avoiding an 89 MB FP16 weight dequant round trip for the
27B.

## Why it fits the hardware and the model

The RTX 3090 has 936 GB/s and strong FP16 tensor cores but a decode step at M = 1-8 has almost no reuse. Doing the
multiply on tensor cores turns the per-weight cost into the decode alone (about 4 integer/FP16 ops per weight for
mul1), and the mma.sync B-fragment layout matches EXL3's 16 x 16 tile order, so no data movement is needed between
decode and MMA. Speculative decoding (MTP in q4x) verifies up to 8 tokens; with the
tokens in one MMA row block, verify costs about the same weight bandwidth as a single token.

It is a poor fit where the decode itself dominates: on CPU, and in GPU kernels where a different codebook packs more
work per instruction. dsx's T16 codebook packs two products into one dp4a, which mul1 cannot (it needs a dp4a per
weight plus a 16-bit mask per window), so dsx kept T16.

## Results

| project | hardware | case | before -> after |
|---|---|---|---|
| q4x 4-way split-K (2026-12-03) | 2x RTX 3090 | M=1 trellis MoE per token | 5.41 -> 3.87 ms (-28.5%); M=1 step total 10.98 ms (hc 2.27, gdn 2.56, qsa 0.95, moe 3.87, ple 0.54, head 0.79) |
| q4x v0.1.0 pass (7b5b120, SM86 tensor-core kernels + graphs) | 2x RTX 3090 | graphed M=8 verify; M=1 decode | 20.8 -> 13.75 ms; 105.1 -> 127.7 tok/s (expert split across GPUs); several changes, not this kernel alone |
| q4x wave-3 nsys (before [revision omitted]) | 2x RTX 3090 | moe_trellis_inner_mma_mul1 | still the top kernel: 27.7 us average x 160 calls per step, about 2.22 ms per GPU vs about 1.2 ms at pure bandwidth; after Wave 4 step 2 it read 6.27 ms aggregate (about 3.13 ms per GPU) just before the rewrite |
| q4x persistent 2-N-tile 3-stage ([revision omitted]) | 2x RTX 3090 | trellis MoE kernel, T <= 8 | -30% kernel time, -1.0 ms per step |
| q38x trellis_dense_splitk_mma_t8 ([revision omitted]) | RTX 3090 | dense 27B projections | ~820 GB/s for M=1 and M=5..8 (kernel comment; 936 GB/s peak) |
| q38x __ldcs FP16-acc variant | RTX 3090 | M=1 and M=5 | 660-760 GB/s (kernel comment) |

The q38x bandwidth figures come from the kernel's header comment; no separate benchmark log was checked for this
page.

**Negative result (dsx, 2026-10-22, on the test machine).** dsx built mul1 twins of its T16 kernels (same bit streams, tiles
and fusion; only the codebook differs). CPU, ms per 6-expert call at 14 threads, T16 vs mul1: K 1.5 1.16 vs 1.98, K 2
1.37 vs 2.02, K 2.5 1.67 vs 2.21 (T16 32-71% faster; mul1 tops out at 20-30 GB/s, below RAM speed). ExLlamaV3's own
CPU MoE kernel (AVX2 tier, no AVX-VNNI path): 3.65 / 2.09 / 2.94 ms. GPU decode GEMV on an RTX 3090 (6 experts,
gate + up + down): T16 100 / 107 / 126 us vs the better of two mul1 kernels 149 / 135 / 162 us (T16 26-48% faster).
ExLlamaV3's decode MoE kernels (`exl3_moe_coop`, its bsz <= 8 path, v1.6.4 built for sm_86) took 209 / 196 / 239 us
per layer against dsx's whole T16 MoE step at 124 / 122 / 136 us. dsx stayed on T16.

## Tradeoffs and pitfalls

- **Half the MMA is wasted at M <= 8.** m16n8k16 has 16 A rows; with at most 8 tokens rows 8-15 are zero. That is
  fine because the kernel is bandwidth-bound. The grouped kernel (`trellis_splitk_mma_grouped_impl`) fills all 16
  rows and handles larger counts.
- **Split-K count is a balance.** 4-way split fills the SMs at N / 16 = 64 tiles per expert; more splits cost a
  larger reduce, fewer leave latency exposed. The reduce is deterministic because the four partials are summed in a
  fixed order.
- **Grid sizing for MoE.** Launching `max_uniq` (64) expert rows when only 10-15 experts are active wasted most of
  the grid; looping over the device-side unique count with a capped grid fixed it without breaking graph capture.
- **Specialization.** The fast n32 kernels handle only `cb = 2`, `k2` in {10, 12}, `N % 32 == 0` and `cnt <= 8`;
  other formats fall back to the generic grouped kernel. Two adjacent N tiles must exist (`nb0 + 1 < n_tiles`).
- **FP16 accumulation.** The q38x `__ldcs` variant accumulates in FP16 for the 2x MMA rate and must fold into FP32
  every 4 K tiles to bound the error.
- **Exactness to upstream.** The decode is bit-identical to `exllamav3/quant/codebook.cuh`; any change to the
  window extraction must be checked against it (q4x's format is frozen to match).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip.git>)
- [800+ tok/s RTX 4090 & 516 tok/s RTX 3090: DFlash2 shortlist + TC attention, FP16 GDN snapshots, HC epilogue fusion, persistent MoE](<https://github.com/sfumato-ai/seppia/pull/22>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Trellis state extraction with one 32-bit funnel shift](<../quant-weights/funnelshift-trellis-state-extract.md>)
- [Integer-bit trellis rates for branchless GPU decode](<../quant-weights/integer-k-trellis-branchless-decode.md>)
- [Column-major position order inside 16x16 trellis tiles](<../quant-weights/trellis-tile-position-order-for-gemv.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<./hadamard-in-register-gemv-input.md>)
- [ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)](<./exl3-int8-gemv-pf4-prefetch.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<./trellis-int8-dot-product-gemv.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)

<!-- END GENERATED REFERENCES -->
