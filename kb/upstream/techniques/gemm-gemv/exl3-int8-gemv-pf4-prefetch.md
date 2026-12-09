---
id: exl3-int8-gemv-pf4-prefetch
name: ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
summary: Run EXL3 mul1 trellis weights through upstream ExLlamaV3's int8-activation GEMV
  (Hadamard-rotated activation quantized to int8, codebook evaluated by one dp4a per weight, single
  cooperative launch), size its grid from measured occupancy, and in the latency-bound 2.5 bpw
  single-token kernel issue prefetch.global.L1 for the packed trellis row four iterations ahead
  (pf4); full-wave launches, L1/shared carveout changes, warp-shuffle loads and fixed blocks-per-SM
  all measured slower.
hardware:
  - RTX 5090 (sm_120, 32 GiB)
  - i7-13700 + 128 GiB DDR5-5200 host
hardware_features:
  - dp4a.u32.s32
  - prefetch.global.L1
  - cp.async shared-memory staging
  - cooperative grid.sync
  - shared-memory carveout
  - occupancy query
model_features:
  - EXL3 mul1 (cb=2) trellis weights at 2-4 bpw
  - sign-Hadamard input/output transforms (suh/svh)
  - dense Llama-style GQA model
models:
  - Nanbeige4.3-33B
bottleneck: latency/launch
related:
  - l1-prefetch-ahead-packed-weight-rows
  - trellis-int8-dot-product-gemv
  - exl3-trellis-mma-decode-gemv
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - cp-async-weight-staging-bytes-in-flight
  - littles-law-bytes-in-flight-weight-streaming
  - software-prefetch-next-k-step
  - launch-bounds-register-cap-occupancy
projects:
  - project: dsx
    status: default
    date: 2026-10-25
    result: "RTX 5090, 2.5 bpw, one 30-token coding prompt, 256 output tokens: serial decode 62.05 ->
      65.91 tok/s, with prompt lookup (width 3) 64.51 -> 68.61 tok/s; 3-prompt suite 69.88 tok/s;
      mean KL vs baseline 0.0018954"
  - project: dsx
    status: default
    date: 2026-10-25
    result: "standalone EXL3 checks at 1.5-4 bits: zero packed-decode mismatches vs an independent CPU
      reference; int8 GEMV vs BF16 reference about 0.6-0.7% RMS; ncu narrow kernel 24 us, 38.68%
      DRAM, latency-bound"
  - project: dsx
    status: rejected
    date: 2026-10-25
    result: "2.5 bpw M=1 decoder projections: pf4 11.50 ms vs pf4wave 11.71, pf8 12.46, wave 13.42,
      shuffle 14.06; carveout 0 / 25 cost 18.21 / 14.80 ms; carveout 50 full model 68.55 vs 68.61
      tok/s"
lineage:
  origin: The int8 GEMV kernel, EXL3 format, mul1 codebook and Hadamard transforms are ExLlamaV3 by
    turboderp (MIT), vendored at [revision omitted]. The occupancy-derived C entry points, the pf4 /
    pf8 L1 prefetch, the full-wave and carveout experiments and the measurements are original to
    dsx's nanbeige branch (provenance.json lists the changes).
  credit:
    - turboderp (ExLlamaV3)
    - project contributors agent (dsx nanbeige branch)
  confidence: high
  source_urls:
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50
---

## What it does

dsx's nanbeige branch serves Nanbeige4.3-33B (a dense Llama-style GQA model) from ExLlamaV3 EXL3 packs on one RTX
5090, in a Rust/CUDA engine with no PyTorch at inference. Instead of writing its own EXL3 kernel it vendors
upstream's int8-activation GEMV and calls it through C entry points. At 2.5 bpw and one token, that kernel was
latency-bound: ncu showed one projection at 24 us, DRAM at 38.68% of peak (681.72 GB/s) and 67.7% of scheduler
cycles with no eligible warp. Adding an L1 prefetch of the packed trellis row four iterations ahead ("pf4") raised
DRAM use and cut stalls, and lifted end-to-end decode by about 6%.

## How it works

**The upstream kernel (turboderp).** EXL3's mul1 codebook (cb = 2) maps a 16-bit trellis window x to a weight that
is affine in the byte sum of `x * 0x83DCD12D`. With the activation quantized to int8, one
`dp4a(x * M, splat(a_int8), acc)` evaluates `codebook(x) * a` with exact int32 accumulation, and the output is
recovered as

```
y[n] = k_inv * (q * acc1[n] + q2 * acc2[n]) + (1024 * k_inv + k_bias) * (q * sum1 + q2 * sum2)
```

In residual mode the int8 rounding error `r = a - q * i` (range +/- q/2) is quantized again with the fixed scale
`q2 = q / 254` and accumulated by a second dp4a that reuses the decoded products, giving about 15-16 bits of
effective activation precision. Everything runs as one cooperative launch of persistent 256-thread blocks: phase
1a applies the input sign-Hadamard (suh) and zeroes accumulators (for m = 1 also a per-block partial max of the
transformed activation); phase 1b (m > 1) computes per-row scales and exact int sums; phase 2 walks
(256-column x k-slice) units, quantizing activation splats inline while staging them to shared memory; phase 3
applies the affine correction, output Hadamard and svh. Two inner loops exist: a "narrow" unit that extracts
trellis windows by pointer straight from global memory, and a shared-memory-staged unit that copies a warp's rows
with cp.async first (upstream uses it for K = 3, 5, 7, where scattered extraction leaves the most latency exposed).

**dsx's launch geometry (`exl3_geometry` in nanbeige.rs).**

- `maxrows = min(80 KB / (32 + 64 M) rounded down to 8, 512)` packed 16-row tiles per block.
- `rows_for(grid)`: the k/16 x n/256 tile units divided over the grid, then `max(r, min(2r, 32))` (the "2r, min 32"
  rule), rounded up to 8, clamped to [16, maxrows].
- Shared memory per block = `rows*32 + rows*64*M + staging + 2*M*128*4`.
- Grid = (active blocks per SM from the occupancy API at that smem size) x SMs, capped at 1024; the workspace split
  is capped at 64 K-slices.
- Entry points exist for M = 1 (decode) and M = 4 (verification batches for prompt lookup).
- `DSX_NB_EXL3_NARROW=1` passes a FORCE_NARROW template argument so the 2.5 bpw M = 1 kernel uses direct cached
  loads instead of the cp.async staging; M = 4 keeps the staging.

**pf4.** Inside the narrow unit, before the row loop, each warp issues `prefetch.global.L1` for rows 0..PREFETCH-1 of
its adjacent block pair; inside the loop, row `kb + PREFETCH` is prefetched before row `kb` is processed. One lane
per 32-byte sector covers the packed tile pair (`lane < (2 * TWORDS + 7) / 8`), and the prefetch has no register
result, so it adds no dependency to the dp4a chain:

```cpp
auto prefetch_row = [&](int row) {
  if (row < nrows && lane < (2 * TWORDS + 7) / 8)
    asm volatile("prefetch.global.L1 [%0];" :: "l"(bp + (size_t)row * row_stride + lane * 8));
};
for (int row = 0; row < PREFETCH; row++) prefetch_row(row);
for (int kb = 0; kb < nrows; ++kb) { prefetch_row(kb + PREFETCH); /* decode + dp4a row kb */ }
```

`DSX_NB_EXL3_EXPERIMENT=pf4` selects `nb_exl3_sq5_m1_pf4` (PREFETCH = 4); `pf8` uses 8 rows; `wave` and `pf4wave`
add FULL_WAVE, which drops the 2r / min-32 rule so `rows_per = r` gives an exact full wave.

## Why it fits the hardware and the model

At 2.5 bpw a 16 x 16 trellis tile is only 80 bytes, so a warp's pointer-based extraction issues small, dependent
loads and waits on each one; the DRAM pipe sits at under 40% while warps stall. An L1 prefetch several rows ahead
puts bytes in flight without spending registers (a register-held prefetch ring would cut occupancy, and upstream
already notes that natural register allocation beats forced occupancy here). The RTX 5090's 1.8 TB/s GDDR7 needs a
lot of bytes in flight per SM, which a single-token GEMV with small per-warp loads does not reach on its own.

It would not help a kernel that already stages through cp.async with enough depth, or a weight format with large
contiguous rows; it was only wired for the 2.5 bpw (bits2 = 5) M = 1 path.

## Results

All on one RTX 5090 in dsx's nanbeige branch, 2026-10-25.

**Kernel profile (ncu, one projection, 2.5 bpw, M = 1):**

| kernel | grid | duration | DRAM throughput | no-eligible cycles |
|---|---|---|---|---|
| nb_exl3_sq5_m1_narrow | 850 | 24 us | 38.68% (681.72 GB/s) | 67.70% |
| nb_exl3_sq5_m1_pf4 | 680 | 21.34 us | 43.08% | 54.75% |

The grid differs between the two profiles (the occupancy-derived grid changes with the kernel), so the gain is
not from prefetch alone.

**End to end (30-token coding prompt, 256 output tokens, 262,144-token allocated context, 2.5 bpw):** serial decode
62.05 -> 65.91 tok/s; with prompt lookup width 3, 64.51 -> 68.61 tok/s (16 of 36 drafted tokens accepted in 12
attempts). A follow-up suite of three 512-token generations (Rust 49 input tokens, SQL 56, a probability
explanation 64) with pf4 and lookup measured 72.65 / 66.98 / 70.25 tok/s, 69.88 tok/s over the combined decode time
(accepted / drafted tokens 79 / 141, 34 / 81, 49 / 116); the same configuration prefilled a cold 3,968-token prefix
at 2,045.60 tok/s. Before pf4, the vendored runtime had passed standalone EXL3 checks (512 x 512) at 1.5-4 bits with
zero packed-decode mismatches against an independent CPU reference, and the int8 GEMV sat about 0.6-0.7% RMS from a
BF16 reference.
Quality on a 3,968-token WikiText prefill with 128 scored targets: perplexity 12.70363 before, 12.70233 after; mean
KL from baseline 0.0018954, top-1 agreement 96.875%.

**Rejected variants (projection-only benchmark: random EXL3 trellises, 256 MiB L2 flush before each timed call;
sum of every decoder projection at 2.5 bpw, M = 1):**

| variant | decoder projection time |
|---|---|
| pf4 (kept) | 11.50 ms |
| pf4wave | 11.71 ms |
| pf8 | 12.46 ms |
| wave (full wave, no prefetch) | 13.42 ms |
| shuffle (warp-register load sharing) | 14.06 ms |
| pf4, carveout 0 / 25 / 50 / 100 | 18.21 / 14.80 / 11.50 / 11.50 ms |
| pf4, fixed blocks per SM 1 / 2 / 3 / 4 / 5 / 6 | 18.21 / 13.38 / 12.89 / 11.93 / 13.31 / 12.96 ms |

Summed over the 2, 2.5 and 3 bpw cases at M = 1 the same runs read pf4 0.4502 ms, pf4wave 0.4506, wave 0.4667,
shuffle 0.4786, carveout 0 / 25 / 50 / 100 0.6469 / 0.5038 / 0.4503 / 0.4503, and blocks 1-6 0.6492 / 0.5076 / 0.4802 / 0.4444 / 0.4741 / 0.4872 (fixed 4 blocks per SM was
slightly better there, but worse at 2.5 bpw, where pf4 applies). Carveout 50 on the full model measured 68.55 vs
68.61 tok/s with lookup, so it was not enabled. The shuffle variant passed the independent decoder checks but was
slower and was removed.

For scale on a different model: dsx's FINDINGS measured ExLlamaV3's m = 1 int8 GEMV at 272-311 us per DeepSeek-V4.1
MoE step on an RTX 3090 (one launch per matrix), against 124-136 us for dsx's own T16 kernels.

## Tradeoffs and pitfalls

- **Occupancy changes logits.** The activation's int8 quantization slices follow the kernel's block layout, so a
  geometry change alters outputs even with identical weight files; that is why a prefetch kernel has a nonzero KL
  (0.0019) against the baseline. Compare quality, not bit equality.
- **Only one kernel benefits.** pf4 is wired for the 2.5 bpw (bits2 = 5) M = 1 kernel. The later 4 bpw deployment
  in the README still sets `DSX_NB_EXL3_EXPERIMENT=pf4`, where it selects nothing.
- **Deeper is not better.** pf8 was slower than pf4 at 2.5 bpw (12.46 vs 11.50 ms). The notes do not say why;
  L1 eviction of rows prefetched too early is a plausible guess, not a measurement.
- **Carveout matters.** A preferred shared-memory carveout of 0 cost 58% (18.21 vs 11.50 ms) and 25 cost 29%
  (14.80 ms); 50 and the default 100 were equal.
- **Verification graphs.** The deploy commit ([revision omitted]) tested `DSX_NB_SPEC_GRAPHS=1`, which captures verification
  batches of up to nine rows: the three suite prompts gave identical token IDs with graphs on and off and measured
  72.63 / 68.53 / 69.89 tok/s, no consistent gain, so the live service leaves verification graphs off (single-token
  graphs stay on). Earlier suite runs overlapped CPU compilation and were excluded from the aggregate numbers.
- **One prompt is not a benchmark.** The README is explicit that the 62 -> 66 tok/s result is one coding prompt and
  that the 100 tok/s target was not reached.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50>)

## Related techniques

- [prefetch.global.L1 of packed weight rows several iterations ahead](<../low-level-gpu/l1-prefetch-ahead-packed-weight-rows.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<./trellis-int8-dot-product-gemv.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV](<./software-prefetch-next-k-step.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
