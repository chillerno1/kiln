---
id: decode-gemv-split-k-sizing
name: Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - moe
summary: Choose how many blocks split the K dimension of a small-N decode GEMV so the grid fills
  every SM with enough bytes in flight, sized per GPU architecture or per launch to a target wave
  count, without oversplitting into partial-sum and atomic overhead.
hardware:
  - RTX 3090 (sm_86)
  - CMP 170HX
  - RTX 5090 (sm_120)
  - AMD Instinct MI325X (gfx942, 304 CUs)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - SM / CU occupancy and wave quantization
  - float atomics or per-split partial buffers
  - vectorized 16-byte loads
model_features:
  - MoE top-6 of 384 routed experts (few picks per token)
  - small-N dense projections
  - long-K down projections
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.5-9B Q4_K_M GGUF
bottleneck: memory bandwidth
related:
  - amd-wvsplitk-gemv-decode-lessons
  - split-k-cost-model-large-m
  - in-gemm-last-cta-split-k-reduce
  - bulk-async-reduce-split-k
  - cluster-split-k-skinny-bf16-gemm
  - stream-k-and-tile-stealing
  - deterministic-fixed-order-reductions
  - per-block-partials-instead-of-contended-atomics
  - full-k-per-cta-small-m-gemv
  - littles-law-bytes-in-flight-weight-streaming
  - t16-trellis-codebook
  - cublaslt-offline-algorithm-search
projects:
  - project: dsx
    status: default
    date: 2026-11-24
    result: RTX 3090 T16 expert layer 149.7 -> 140.9 us (3090 + CMP 170HX box) and 132 -> 123 us (2x
      3090) with gate/up 3, down 1; MI325X decode 107 -> 114 tok/s at 4K context with a 2048-wave
      target
  - project: volta
    status: default
    date: 2026-10-21
    result: "V100 dense 4-bit matmuls at 8 tokens: 250 -> 145 us per layer (91 us floor)"
  - project: q4x
    status: default
    date: 2026-12-05
    result: split-K 3 or 4 on the DFlash2 down_proj and HC q8w MMA; part of Step 4 (12.4 ms/step); ncu
      had shown 0.41 waves before
  - project: sass
    status: experimental
    date: 2026-10-13
    result: "qtile_q4_k_32 on RTX 5090: 27.5 us at split 8 -> 24.7 us at split 16, not counted because
      it changes rounding"
lineage:
  origin: Split-K itself is a standard GEMM decomposition (CUTLASS ships split-K and stream-K
    kernels). The sizing rules here (per-arch k-split tables, a per-launch wave target with a
    minimum work per wave, even K chunks for a minimum blocks-per-SM) were derived by measurement in
    each project; the dsx per-GPU split came from an outside contributor PR.
  credit:
    - "butterwecksolutions (Christian Butterweck), dsx PR #34"
    - DSX Dev 1 (sk1 GEMVs)
    - DSX Dev 3 (MI325X wave target)
    - project contributors, Volta Main session
    - q4x agents
    - NVIDIA CUTLASS (split-K / stream-K as prior art)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cutlass
---

## What it does

A decode GEMV at batch 1 (or a handful of tokens) reads a weight matrix of N output rows by K inputs once. The natural
grid gives each block a few output rows and the whole K. When N is small, as for a long-K down projection, a few
routed experts, or a narrow head, that grid has fewer blocks than the GPU has SMs, or only a fraction of a wave, and
the memory system never reaches its bandwidth. Splitting K across S blocks per row tile multiplies the grid by S;
each block reads K/S of the weights and writes a partial that someone sums.

The work in these projects is about choosing S. Too small leaves SMs idle and too few bytes in flight. Too large adds
partial-sum traffic, atomics or a reduction pass, per-block fixed cost, and launch ramp, and at some point the split
pieces are too short to stream efficiently. The best S depends on the GPU (SM count, latency, bandwidth), on the
shape, and on how many independent products share one launch, so a single global constant was wrong in every project
that started with one.

## How it works

The four projects arrived at three sizing rules.

**Per-architecture table (dsx T16 experts).** The T16 decode GEMVs for DeepSeek-V4.1-Flash experts split each
expert's 256-weight groups into S parts: gate/up has 20 groups and down has 9. The kernel writes partials into
`part[S][T*K][n]` (one warp per pick, pair of tile columns and split; block 128) and a post kernel adds the S float
partials in fixed order, so results are deterministic for a given S. `t16_split(arch, env)` in
`nvidia/src/experts.rs` picks the pair: 3/1 on sm_86 (RTX 3090), 4/3 everywhere else. `DSX_T16_SPLIT=0` forces 4/3 on
every GPU (main's numerics, for KL comparisons), `DSX_T16_SPLIT=GU,D` sets both (gate/up 1..10, down 1..9), and
`DSX_T16_SPLIT=auto` times one decode layer on each expert store's resident experts at startup (gate/up S in 2..10,
then down S in 1..9, three interleaved rounds after a 300 ms warm-up) and logs the pair to pin. The GPU prints
`GPUn: T16 decode splits 3/1` when it uses a non-default split.

**Per-launch wave target (dsx on MI325X).** The AMD decode path launches many small GEMV jobs together. For the jobs
whose split is left open, the runner computes `tiles = sum(ceil(n_j / 16))`, doubles a shared split `s` from 1 while
`tiles * s < TARGET_WAVES` and `s < 64`, then halves it per job while that job's K has fewer than `MIN_UNITS` weight
units per split (`units / s_j < 4`). `TARGET_WAVES` is 2048 and `MIN_UNITS` is 4 (`amd/src/decode.rs` lines 95-97,
1022-1039 and 1116-1132); `waves N` on the dev command line changes it at run time. Partials are summed with float
atomics into outputs zeroed by the grouping kernel.

**Even K chunks for a blocks-per-SM minimum (volta on V100).** `even_kc(k, blocks, want)` lists chunk sizes
`kc = k / z` where z divides K evenly, `kc` is a multiple of 128 and at most 1024, and returns the longest chunk with
`blocks * (k / kc) >= want` (want = 3 blocks per SM on 80 SMs), falling back to the shortest valid chunk. Each warp
handles one row group. Partials go through atomics, or through `zst` copies and a fixed-order `vsum_z` in
deterministic mode.

**Fixed small splits for specific shapes (q4x, pocket-engine).** q4x's DFlash2 `down_proj` zeroes its output, then
launches `gemv_q8r_mma_splitk_t8` on a grid of `(ceil(rows / 16), k_splits)` with `k_splits = 3` when `(cols / 256)`
is a multiple of 12 and 4 otherwise, so each split gets a whole number of 256-column groups. The HC down projection
(K = 6144) uses a q8w MMA split-K. pocket-engine exposes the split as `POCKET_SPLIT_WARPS`.

A related rewrite in dsx (step S of FINDINGS §9b) changed the split-K Q8/T16 GEMVs to issue one vector load per 4
weights and added one-token `*_sk1` variants that skip the multi-token loop; it gave +0.45% decode with exact output.

## Why it fits the hardware and the model

The model property is a small N per launch at decode. DeepSeek-V4.1-Flash routes each token to 6 of 384 experts, so
one token's expert GEMVs are 6 small matrices; down projections and narrow heads have N in the hundreds. On an 82-SM
RTX 3090 or a 304-CU MI325X that grid underfills the device unless K is split.

The best S is a function of the device. The 3090 preferred fewer splits than the 5090 and the CMP 170HX, which the
PR #34 author found by timing on both of the test 3090 boxes; both boxes picked the same 3/1 pair when timed. The MI325X
needed far fewer waves than the first guess: about 2,048 waves across ~540 kernels per token balanced HBM latency
hiding against k-split partial overhead and launch ramp. The V100's best point (3 blocks per SM, one row group per
warp, 64 registers) followed from its lookup kernel being load-latency bound at its occupancy.

When N alone already fills the GPU (a large dense projection at batch 1, or many tokens per expert), splitting only
adds overhead; Muse's measurements on H200 found split-K almost never on the critical path at m16-m256 and stream-K
fix-up tails of 1.5-4 us, which is why the large-M story lives in [split-k-cost-model-large-m](<./split-k-cost-model-large-m.md>).

## Results

| Project | Hardware | Condition | Before -> after |
|---|---|---|---|
| dsx | RTX 3090 + CMP 170HX | one T16 decode expert layer, 4/3 -> 3/1 | 149.7 -> 140.9 us |
| dsx | 2x RTX 3090 | same | 132 -> 123 us |
| dsx | MI325X | decode at 4K context, 8192 -> 2048 waves | 107 -> 114 tok/s (0.5 ms per token) |
| dsx | MI325X | gate/up per layer, wave sweep | 39.5-40.5 us at 2048; 48-49 us at 4096; 54-56 us at 8192 |
| dsx | RTX 3090 + i7-12700K | split-K GEMVs, 4 weights per vector load + `*_sk1` | +0.45% decode (window 33), exact |
| volta | V100-SXM2-32GB | dense 4-bit matmuls at 8 tokens, even K chunks, >= 3 blocks/SM | 250 -> 145 us per layer (91 us floor) |
| q4x | RTX 3090 | DFlash2 down_proj and HC split-K | part of Step 4, 12.4 ms per step (no isolated number) |
| sass | RTX 5090 | qtile_q4_k_32, split 8 -> 16 | 27.5 -> 24.7 us, not bit-exact, not counted |

On the MI325X the prefetch depth (X1U 4/6/8) was flat once the wave count was right, so the wave count, not prefetch,
was the lever. A related tuning on the same GPU's verify pass (one k-unit in flight per wave instead of two in the
expert kernel, so more waves are resident) took the pass from 19.8 to 18.2 ms.

Volta measured uneven chunks as a pitfall: splitting `q_b` as 1024 + 256 left the short chunk's blocks idle and was
about 6 us per layer slower than an even 640 + 640.

## Tradeoffs and pitfalls

- **The split changes the floating-point summation order.** In dsx the integer dot products are unchanged, but the
  per-split float partials are added in a different order, so outputs differ in the last bits between S values;
  `DSX_T16_SPLIT=0` exists to keep main's numerics for KL comparisons. sass-lab excluded pocket-engine's split 16 from
  a bit-exact comparison for the same reason.
- **Atomic partials are not run-to-run reproducible.** The MI325X float-atomic k-split has a nondeterministic sum order.
  qfnx's dense path never auto-selects its split-K atomics variant for this reason and uses a deterministic split-K
  for `out_proj`/`o_proj` at T >= 2. Use per-split partial buffers plus a fixed-order sum when batch invariance or
  reproducibility matters.
- **Timed auto-selection is noisy near its threshold.** `DSX_T16_SPLIT=auto` can choose different pairs on different
  starts when two candidates are within its 3% threshold, so it is not the default; the timed result is used to pick a
  pair to hard-code.
- **Tune on the real GPU.** The dsx k-split chosen on a 5090/CMP was wrong on the 3090. The MI325X's first default
  (8192 waves) cost 0.5 ms per token. Both were found only by timing on the target.
- **Do not split below a minimum work per block.** The MI325X rule halves the split until each wave streams at least 4
  weight units; volta caps chunks at 128-multiples up to 1024. Splits that leave a block a few hundred bytes pay the
  fixed cost without the bandwidth.
- **Even chunks.** A split that leaves one short chunk idles its blocks (volta: ~6 us per layer).
- **Zeroing is part of the cost.** Atomic split-K needs a zeroed output: q4x launches a `zero_u32_buf` kernel first, and
  dsx-amd zeroes outputs inside the grouping kernel to avoid an extra launch.
- **Splitting K is not the only way to add parallelism.** For small-N BF16 projections q4x also used an 8-warp, 256-thread
  double-buffered `cp.async.cg` GEMV (`gemv_bf16_mma_w8_t8`, rows <= 1024) that doubles HBM parallelism per CTA with
  no atomics at all.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)

## Related techniques

- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<./cluster-split-k-skinny-bf16-gemm.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<../low-level-gpu/per-block-partials-instead-of-contended-atomics.md>)
- [Full-K-per-CTA small-M GEMV with warp split-K smem reduce and dedicated loader warps (tinygemm2 pattern)](<./full-k-per-cta-small-m-gemv.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<./cublaslt-offline-algorithm-search.md>)

<!-- END GENERATED REFERENCES -->
