---
id: trellis-int8-dot-product-gemv
name: Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
  - numerics
  - moe
summary: "Skip the fp16 decode of trellis weights: a T16 weight is an affine function of b = lo +
  hi, the two bytes of low16(state * 0x3A2F), so pair those two bytes against a duplicated int8
  activation and one dp4a (T=1) or INT8 mma.sync m16n8k32 (T=2..16) computes b*x for two weights at
  once, with the offset folded per group; GPU expert GEMVs got 1.4-2.3x faster than the codebook or
  fp32 kernels they replaced."
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - dp4a.u32.s32 (IDP4A)
  - PRMT / __byte_perm
  - SHF funnel shift
  - IMAD
  - mma.sync m16n8k32 u8.s8 INT8 tensor cores
  - cp.async double buffering
  - 16-byte vector loads
model_features:
  - MoE experts quantized to a trellis code (T16 / EXL3-style, 1.5-2.5 bpw)
  - Hadamard-128 rotated inputs (suh / svh)
  - few tokens per expert at decode and verify
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - trellis-tile-position-order-for-gemv
  - patch-exllamav3-quantizer-new-trellis
  - funnelshift-trellis-state-extract
  - integer-k-trellis-branchless-decode
  - t16-trellis-avx-vnni-fused-decode-gemv
  - avx2-exact-vpdpbusd-emulation-t16
  - cpu-trellis-decode-port-limit-analysis
  - exl3-int8-gemv-pf4-prefetch
  - exl3-trellis-mma-decode-gemv
  - dp4a-int8-expert-kernels
  - per-weight-instruction-budget
  - synthetic-floor-kernel-trellis-decode
  - cp-async-weight-staging-bytes-in-flight
  - hadamard-in-register-gemv-input
  - last-arriver-fused-moe-finalize
  - gpu-power-cap-throttles-microbenchmarks
  - nvfp4-dp4a-integer-gemv
  - token-count-kernel-dispatch
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "RTX 3090 at 285 W, 6 experts, nsys: T16 v4 gate x6 / down x6 29.5 / 27.9 us at K=2 (29.3 /
      27.9 at K=1.5, 34.7 / 32.1 at K=2.5) vs IQ2_XXS tiles 42.5 / 39.1 us; plain-read floor 22.5
      us"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "RTX 3090 t16_bench vs the fp32 T16 kernels: T=1 5 experts 59.9 -> 32.3 us; T=5 50 picks
      over 10 experts 175.2 -> 75.1 us; full eval KL 0.00849 -> 0.00783, 150.5 -> 192.0 rows/s"
lineage:
  origin: The trellis format is QTIP (Tseng et al., Cornell RelaxML) as implemented in turboderp's
    ExLlamaV3 (EXL3); T16 is dsx's 16-bit-multiply codebook (0x3A2F) patched into exllamav3's
    quantizer. The integer dot product with paired weight bytes, the column-major tile order that
    enables it, and the cost model are original to dsx (DSX Dev 3, 2026-10-21/22). The closest
    published kernel is exllamav3's int8 GEMV for its mul1 codebook (one IMUL and one dp4a per
    weight). qfnx ported dsx's kernel and added the INT8 MMA multi-row path and exact integer group
    sums.
  credit:
    - Albert Tseng et al. (Cornell RelaxML, QTIP)
    - turboderp (ExLlamaV3 / EXL3)
    - DSX Dev 3 (project contributors)
    - qfnx 'agent A' (Claude subagent)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip.git
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50
---

## What it does

A trellis code (QTIP, EXL3) stores each weight as a K-bit step in a bit stream; the weight's value comes from the
16-bit window ("state") ending at its position, through a hash-like codebook. In exllamav3's `mul1` codebook as patched
for T16, the state `s` maps to `p = low16(s * 0x3A2F)` and the value is
`fp16(fma(1024 + lo(p) + hi(p), 0x20e6, 0xca1e))`, about `(lo + hi - 255) / 104.51`. A stock GPU kernel decodes that
to fp16 per weight and runs fp16 math, which on an RTX 3090 made the GEMV integer-bound at ~8 instructions per weight.

The key observation: the value is an affine function of the integer `b = lo(p) + hi(p)` (0..510). So a dot product
`sum_k w_k x_k` equals `C0 * sum_k b_k x_k + OFF * sum_k x_k`, and the inner loop only needs integer `b_k * x_k`
products. With int8 activations, `dp4a` sums four byte products, so feeding it the two bytes `lo, hi` of a weight
against the same activation byte twice yields `lo*x + hi*x = b*x` with no decode at all. Two weights per `dp4a`, one
multiply per weight, and the whole decode collapses to a window cut, one IMAD and half a dp4a.

## How it works

**Exact affine form.** `C0 = 1254 / 131072` (fp16 0x20e6 = 0.009567260742) and `OFF = 1024 * C0 + fp16(0xca1e) =
-2.4375`. `w = C0 * b - 2.4375` equals exllamav3's fp16 decode up to fp16 rounding (|err| <= 2^-10). dsx's first
kernels used `(b - 255) / 104.51`, which is off by a small constant bias from exllamav3's values; the exact affine
form costs nothing extra and both projects use it now.

**Activation prep (one warp per (row, group)).** Multiply `x` by `suh` (per-input signs times scales), apply the
128-point Walsh-Hadamard transform in registers (warp shuffles), find the group amax, quantize to int8 with
`s = amax / 127` (round to nearest), and write **pair words**: word `q` of a 16-input tile row is
`[x_2q, x_2q, x_2q+1, x_2q+1]` (built with byte ORs in dsx, `__byte_perm(.., 0x4400)` in qfnx). Store the group scale
and the integer `sum(q)` (dsx, per 256-group) or `sq = s * sum(q)` (qfnx, per 128-group).

**Column-major tiles.** exllamav3 stores 16 x 16 tiles with positions in tensor-core fragment order. dsx changed the
order inside each tile to column-major (position t = row t % 16, column t // 16): then a tile column's 16 positions are
16 consecutive input rows of one output, a lane walking one column reads one contiguous bit stream, and two
consecutive positions are two consecutive inputs, which is what the pair word needs. In exllamav3's quantizer only
`tensor_core_perm` changes. CPU-friendly layout stays on disk and RAM; tiles are reordered at GPU upload.

**GEMV inner loop (dsx `t16d_gemv`, T = 1).** One warp per (pick, pair of tile columns, k-split). Per tile column, the
lane loads three consecutive 32-bit words, builds two funnel-shifted 32-bit views, and extracts 16 windows with
`__funnelshift_r`; each window is multiplied by `0x3A2F` without masking (only the low 16 bits of the product are
used). Then for each pair of positions:

```c
// p[j] = window_j * 0x3A2F; bytes 0,1 of p[2q] and p[2q+1] -> [lo0 hi0 lo1 hi1]
ac[q & 3] = dp4a_u32_s32(__byte_perm(p[2*q], p[2*q+1], 0x5410), xw[q], ac[q & 3]);
...
f += xd[g] * (0.009567260742f * (float)acc - 2.4375f * (float)xs[g]);   // per 256-group
```

Four independent dp4a chains (an exact integer sum in any order) keep dependent-dp4a latency off the critical path.
The warp's two tile columns for a whole 256-group are staged in shared memory with `cp.async`, double buffered,
together with the group's 16 activation rows (ncu had put 47% of warp stalls on dp4a waiting for its per-iteration
`x` load from global). Other details of v4: a running pointer per tile instead of `(kb*nbs+nb)*WT` in 64-bit math,
and one 16-byte `x` load per 8 rows. Each expert's 256-groups are split into S parts (gate/up and down); the per-split
float partials are summed by `t16d_post_gu` (Hadamard, `svh`, SwiGLU, pick weight) and `t16d_post_down` (Hadamard,
`svh`, sum of the token's picks in pick order). dsx's MoE dispatch is device-driven: picks read expert ids from the
router and skip experts not resident on this GPU.

**Multi-row path (qfnx T16Fast, T = 2..16).** `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` with the hash bytes
`[lo, hi]` as the u8 A operand and int8 activations as B: k32 covers 16 weights (two bytes each). `t16f_gemv_mma_m8`
serves 2-8 rows and `_m16` 9-16; `T16F_MMA_PF = 4` tiles of weights are prefetched ahead per lane and column; blocks
hold up to 10 warps (default split 10 / 5 warps). Each 128-group's sum is an exact int32 and float sums run in group
order, so any warps-per-block choice (tested (1,1), (3,1), (7,4), (10,5)) gives identical bits. The last block per
(job, group), found by a `__threadfence` + `atomicAdd` arrival counter that the last arrival resets, runs the fused
post: gate/up finish, SwiGLU, `suh_down`, Hadamard and int8 quantization of the down input, or the down finish
`svh * H128`. The grid is (columns, 32 job lanes) and blocks loop over jobs, so padding slots cost almost nothing.
Each warp issues all of a group's weight loads before computing (~2-2.5 KB per warp in flight). Templates are
specialized for k2 = 8 and 10 (the Flash-Next bit plan); the fp32 `t16_gemv` stays for other k2, the prefill fallback
and `--exact-spec`. The kernels serve GPU0's expert cache, GPU1's expert store and the MTP experts, on the same record
layout as the RAM arena so a cache swap is a plain memcpy.

**Per-pipe budget (dsx docs/t16.md).** On the 3090 at ~850 GB/s, K = 2 bits/weight is 3.4 T weights/s, so the ALU
pipe (SHF, LOP3, PRMT: 64 lanes/clk/SM) and the FMA-heavy pipe (IMAD, IDP4A, HFMA2: 64 lanes/clk/SM) may each spend at
most ~2.2 ops per weight (1.6 at K = 1.5, 2.7 at K = 2.5) before decode, not memory, sets the time. T16's floor is
1.5 ALU + 1.5 FMA-heavy per weight. A data-dependent shared-memory lookup runs at 16 lanes/clk (4 ALU ops' worth), which
is why codebook formats like IQ2_XXS are compute-bound on this GPU.

## Why it fits the hardware and the model

`dp4a` exists on every NVIDIA GPU since sm_61 and runs on the FMA-heavy pipe at full rate on sm_86; PRMT and funnel
shifts are full-rate ALU ops. The trick turns the decode into work those pipes do at 64 lanes per clock and avoids
fp16 conversion and shared-memory lookups. The model side: MoE experts at 1.5-2.5 bpw are read a few tokens at a time
at decode, so the expert GEMV is streaming and decode instructions per weight decide whether it hits bandwidth.

The cost: a decoded weight is 9 bits (0..510), so an exact integer dot needs two int8 MACs per weight. On the INT8
tensor-core path the usable 3090 int8 rate halves, ~142 TOPS of model ops rather than 284, and the CPU `vpdpbusd`
floor is ~4.1 us per row (qfnx analysis). At T = 1 this does not matter because the GEMV is bandwidth-bound.

## Results

**dsx, RTX 3090 (GEMV kernels alone, 6 experts per call, nsys medians at 285 W, interleaved, two rounds within 0.3 us):**

| Kernel | gate x6 | down x6 |
|---|---:|---:|
| dsx IQ2_XXS tile | 42.5-42.7 us | 39.1-39.3 us |
| dsx IQ1_S tile | 41.0 | 39.5 |
| dsx IQ2_XS tile | 50.2-50.4 | 42.7 |
| dsx IQ2_S tile | 51.7-51.8 | 49.2-49.3 |
| T16 v4, K = 1.5 | 29.3 | 27.9 |
| T16 v4, K = 2 | 29.5 | 27.9 |
| T16 v4, K = 2.5 | 34.7 | 32.1 |

Pair-major tile storage gave 25.5 / 25.2 us at K = 1.5. The plain read of the same bytes takes 22.5 us (DRAM floor at
936 GB/s 19 us). SASS per weight: v3 (column-major tiles, lo/hi gather, per-tile 64-bit addressing) 2.85 ALU + 1.6
FMA-heavy, ALU 75% busy, 39.4 us at ncu clock; v4 1.66 ALU + 1.72 FMA-heavy, limited by load latency (long scoreboard)
at DRAM 60%. The road there: exllamav3's stock layout ran 55.2 / 54.4 us (f16 mma) and 57.8 / 56.5 us (int8 mma),
about 30% slower than the IQ tiles; 1x256 strips per row ran 69 us (dead end); the first column-major kernel ran
44 / 43 us. In the DSX Dev 3 session, one layer's 6 experts in the full engine took 125 vs 161 us (-22%).
The same CPU tier ran 6 experts per token in 1.55 ms (K = 1.5), 1.57 ms (K = 2) and 1.78 ms (K = 2.5,
memory-bound), against 1.73 ms for dsx-ud's Unsloth IQ mix and 1.69-1.75 ms for exllamav3's stock layout, so the
column-major tile order also holds up on the CPU. In v3's SASS, per 32 weights the old kernel issued 30 SHF.R.W, 32
PRMT, 36 IMAD, 16 IDP.4A, 14 LDG and ~30 address ops (2.85 ALU ops per weight; ncu counted 3.05).

T16 adds 2.4 us of activation prep (had128 + int8) and ~3.6 us of output had128 * svh per call, against ~2 us of
activation quantization for the IQ tiles, unless folded into existing kernels. The k-split default became 3 / 1 on
sm_86 later (93ae7a5): one decode expert layer 149.7 -> 140.9 us on a 3090 + CMP 170HX box and 132 -> 123 us on 2x 3090.

**qfnx, RTX 3090 (t16_bench, int8 kernels vs the fp32 T16 kernels they replaced):**

| Case | fp32 | T16Fast |
|---|---:|---:|
| T = 1, 5 experts | 59.9 us | 32.3 us (1.86x) |
| T = 5, 12 experts | 133.7 | 71.6 (1.87x) |
| T = 5, 10 experts / 50 picks | 175.2 | 75.1 (2.33x) |
| T = 5, 25 experts | 285.2 | 138.1 (2.07x) |

On the 5090 at T = 16 with 64 experts the session reported 253 -> 124 us. Full 49-sequence eval vs the BF16 teacher:
KL 0.00849 -> 0.00783, top-1 98.59%, 150.5 -> 192.0 rows/s. Live decode went from v1 96.19 to v2 129.07 median tok/s
with this and other changes. Measured issue cost of the dp4a kernel: 3.5-3.8 instructions per weight, ~30-35% of the
3090's issue rate at 880 GB/s. GPU experts had been 35% of verify time before.

## Tradeoffs and pitfalls

- **Int8 activations are lossy**: ~1.03-1.1e-2 relative L2 per expert vs f32 (the same as the CPU AVX-VNNI tier).
  Must pass the KL gate; in qfnx KL improved slightly. Exact / batch-invariant modes keep fp32 because dp4a (T = 1)
  and MMA (T > 1) round differently.
- **Prove speed on the real layout first.** T16's early speed win was measured on a simplified row layout that the
  real quantizer does not write; on exllamav3's real 16 x 16 tensor-core-order tiles plus Hadamards it lost by 30%.
  Reading the on-disk layout is free; do it before spending pod money proving quality.
- **Tile order costs no quality.** Column-major vs tensor-core order on 12 experts each of layers 5 and 20:
  calibration error within 0.3%, eval +2.7% (layer 5) and -1.3% (layer 20) with per-expert medians at 1.00.
- **Power cap fakes benchmarks.** dsx-serve.sh's 230 W cap throttles a 3090 within ~1 s of back-to-back GEMVs
  (44 -> 65 us), and a sequential before/after at different power limits once faked a 5% win. Interleave A/B runs at
  the same power limit, one GPU config per process, after a pause.
- **Fused-post counters are per kernel-object instance** (qfnx): launches sharing one `T16FastKernels` must be
  stream-ordered.
- A fully persistent grid was slower in qfnx. ggml's row-local block types cannot hold 16-row tiles, so this layout
  needs its own format plumbing.
- Changing the k-split changes float partial-sum order: outputs can differ in the last bits (`DSX_T16_SPLIT=0` keeps
  the old 4 / 3 numerics for KL comparisons).
- The first CPU port spent half its time assembling vectors element by element; the CPU side is its own page
  ([t16-trellis-avx-vnni-fused-decode-gemv](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Column-major position order inside 16x16 trellis tiles](<../quant-weights/trellis-tile-position-order-for-gemv.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)
- [Trellis state extraction with one 32-bit funnel shift](<../quant-weights/funnelshift-trellis-state-extract.md>)
- [Integer-bit trellis rates for branchless GPU decode](<../quant-weights/integer-k-trellis-branchless-decode.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<../cpu-kernels/avx2-exact-vpdpbusd-emulation-t16.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)](<./exl3-int8-gemv-pf4-prefetch.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<./hadamard-in-register-gemv-input.md>)
- [Last-arriver fused MoE finalize](<../moe/last-arriver-fused-moe-finalize.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<./nvfp4-dp4a-integer-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)

<!-- END GENERATED REFERENCES -->
