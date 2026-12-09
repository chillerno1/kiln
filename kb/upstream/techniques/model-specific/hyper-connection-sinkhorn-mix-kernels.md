---
id: hyper-connection-sinkhorn-mix-kernels
name: "DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots"
category: model-specific
secondary_categories:
  - launch-fusion
  - numerics
  - low-level-gpu
summary: DeepSeek V4.1 mixes 4 residual streams per sublayer with 24 coefficients from dot products
  over the 20,480-wide stream concat, then a 4x4 matrix normalized by 20 Sinkhorn iterations; dsx,
  dsx-amd and volta compute it by spreading the dots over many blocks (partial + reduce, reading
  each fn row chunk once for all tokens) and running Sinkhorn in one warp with one lane per matrix
  cell and shuffle row/column sums, which took dsx's hc mixing from 6.1 to 1.1 ms per token on a
  3090 and bit-identically matches the serial reference.
hardware:
  - RTX 3090 (sm_86)
  - AMD Instinct MI325X (gfx942)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - warp shuffles (__shfl_xor_sync)
  - AMD DPP and ds_swizzle cross-lane ops
  - many-block split reductions with ticket last-block finish
  - div.rn IEEE divide latency
model_features:
  - hyper-connections hc=4 with 5,120-wide streams (hcd = 20,480)
  - 24 mix coefficients per sublayer (pre[4] sigmoid, post[4] 2*sigmoid, comb[16] softmax + Sinkhorn)
  - 20 Sinkhorn iterations
  - 80 sublayer mixes per token (83 hc_step launches per token on the AMD path)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - hyper-connection-fusion
  - hyper-connection-redundant-work-elimination
  - side-stream-graph-branches
  - low-rank-hyper-connection-tensor-core-kernels
  - decode-small-kernel-fusion-sweep
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: hyper-connection mixing 6.1 -> 1.1 ms per token, 2x RTX 3090 decode (FINDINGS section 5)
  - project: dsx
    status: default
    date: 2026-10-23
    result: 3000-token prefill 5.65 -> 5.42 s on the test machine, bit-identical logits
  - project: dsx
    status: default
    date: 2026-10-18
    result: MI325X hc_step 115 us -> ~10-14 us with partials and lane-parallel Sinkhorn; earlier profile
      had hc_step at 1.94 ms/token (23 us x 83)
  - project: volta
    status: default
    date: 2026-10-21
    result: vhc_dots 16.8 -> 7.7 us; with the other fixed-cost cuts, 64 sessions 58.7 -> 52.7 ms/step on
      8x V100
  - project: volta
    status: experimental
    date: 2026-10-23
    result: t=1 13.2 -> 12.6 us, bit-identical; not integrated; Sinkhorn floor 2.7 us, whole-call floor
      ~7.3 us
lineage:
  origin: The mixing math is DeepSeek V4.x's hyper-connections (model.py hc_split_sinkhorn), which
    build on ByteDance's Hyper-Connections; the GPU decomposition (split dots, warp Sinkhorn) is
    original to dsx and was ported to dsx-amd and volta.
  credit:
    - Defa Zhu et al. (Hyper-Connections, ByteDance)
    - DeepSeek (V4.x model.py)
    - project contributors (dsx, dsx-amd, volta, Volta Scout)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2409.19606
---

## What it does

DeepSeek V4.1 Flash keeps four copies of the 5,120-wide residual stream (hyper-connections, hc = 4). Before each
attention or MoE sublayer it computes, per token:

- `mix[i] = fn[i] . h * rsqrt(mean(h^2) + eps)` for 24 rows `fn[i]` over the concatenated streams `h` (hcd = 4 x
  5,120 = 20,480 floats, 80 KB per token; `fn` is 24 x 20,480, about 2 MB).
- `pre[j] = sigmoid(mix[j] * scale0 + base[j]) + hc_eps` (how the 4 streams combine into the sublayer input),
  `post[j] = 2 * sigmoid(...)` (how the sublayer output is added back), and a 4x4 `comb` matrix: row softmax of
  `mix[8..24] * scale2 + base`, then column normalization, then 19 more row/column normalizations (20 Sinkhorn
  iterations, each dividing by `sum + hc_eps`), giving a near doubly-stochastic stream-to-stream mix.
- `hc_pre`: `y = bf16(sum_k pre[k] * h[k])`; `hc_post`: `h[k] = bf16(post[k] * x + sum_j comb[j][k] * h[j])`.

It is tiny math but it runs before every one of the 80 sublayers of a token (83 hc_step launches per token on dsx-amd), and done naively (one block per token computing 24 dots, then one
thread doing the Sinkhorn) it is all latency: at batch 1 it used only a handful of SMs and the serial Sinkhorn sat
on the critical path of every sublayer. dsx spent 6.1 ms per token on it before these kernels.

## How it works

Split dots (`hc_part`, grid `(25, T, S)`, block 256). Each block computes a partial dot product for one of the 24
rows (or, for `i = 24`, the partial sum of squares) over one of `S` chunks of hcd, with float4 loads, and writes
`part[t][i][s]`. This spreads one token's work over 25 x S blocks instead of one. `hc_reduce_finish` (decode, grid
1, block 32) sums the S partials per row, applies `rsqrt(sum_sq / hcd + eps)`, and runs the finish in the same
warp. For several tokens, volta's `vhc_dots` has each warp handle one token and 4 rows per block group, so each fn
row chunk is read once for all T tokens of the step (fn traffic, not h, dominates at small T).

Warp Sinkhorn (`hc_finish_warp`). One warp per token. Lane `j*4 + k` owns `comb[j][k]` (lanes 0-15); lanes 0-3 and
4-7 also compute pre and post. A shuffle moves the raw mix from lanes 8-23 into lanes 0-15. Row operations use
`__shfl_xor_sync` with offsets 1 and 2 (the 4 lanes of a row: max for the softmax, then sum); column operations use
offsets 4 and 8. Each Sinkhorn half-step is two shuffles, an add and one IEEE divide per lane:

```cuda
for (int it = 0; it < iters - 1; it++) {
  s = c + __shfl_xor_sync(~0u, c, 1); s += __shfl_xor_sync(~0u, s, 2); c = c / (s + hc_eps);  // rows
  s = c + __shfl_xor_sync(~0u, c, 4); s += __shfl_xor_sync(~0u, s, 8); c = c / (s + hc_eps);  // columns
}
```

The summation grouping `(own + xor1) + (xor2 + xor3)` is fixed, so results match the serial reference bit for bit
when the reference uses the same grouping. On AMD (`hc_finish16` in `dsxa.hip`) the same layout uses 16 lanes of a
wave with `__shfl_xor`, and dsx-amd's reductions inside a 16-lane row use DPP (`quad_perm`, `row_half_mirror`,
`row_mirror`) at VALU rate. AMD's `hc_step` gives each block 64 dims of all four streams (grid D/64) and writes
per-block partials (`NPART = D/64`) with no atomics on shared addresses; the last block reduces and finishes.

Ticket fusion (volta `vhc_mix`, T <= 8, grid (S, 6)). Each block does its dots, then `__threadfence` and an atomic
ticket; the last block to finish loads all 25 x S partials with `__ldcg`, sums them with warp reductions and runs the
warp Sinkhorn per token, then resets the ticket. One launch instead of two.

Prefill (`hc_dots_t`, `[revision omitted]`). The old prefill `hc_dots` re-read each token's 80 KB h for every one of the 24
rows (3.5 ms per 3,000-token call). The tiled kernel computes 4 rows x 4 tokens per block so h is read once per
4 rows, keeping the same per-thread accumulation and `block_sum` order, so logits stay bit-identical.

Overlap (`4e1e362`). The mixes for the next sublayer depend only on h, so dsx runs `hc_part + hc_reduce_finish` on a
third GPU0 stream beside attention and MoE, joined before the next h write or mix read; see
[side-stream-graph-branches](<../launch-fusion/side-stream-graph-branches.md>).

## Why it fits the hardware and the model

The dots are memory-bound (2 MB of fn per call: ~2.9 us at V100's ~690 GB/s achieved), so they need many blocks in
flight, which a one-block-per-token kernel cannot provide at batch 1-8. The Sinkhorn is the opposite: 16 numbers, 40
dependent half-steps, so it needs the lowest-latency path, which is registers and shuffles in one warp, not shared
memory and `__syncthreads`. Exactness constrains the design: 20 iterations and IEEE division are part of the
model's numerics, so neither the iteration count nor the divide can be changed without changing outputs.

## Results

| Project | Conditions | Before -> after |
|---|---|---|
| dsx (`[revision omitted]`) | 2x RTX 3090, decode, one token | hc mixing 6.1 -> 1.1 ms per token |
| dsx (`[revision omitted]`) | the test machine, 3,000-token prefill | 5.65 -> 5.42 s total, bit-identical logits |
| dsx-amd | MI325X, decode | hc_step 115 us -> ~10-14 us (partials + 16-lane Sinkhorn + DPP); an early profile had hc_step at 1.94 ms per token (23 us x 83) |
| volta (`[revision omitted]`) | 8x V100-SXM2-32GB, batched sessions | vhc_dots 16.8 -> 7.7 us; with batched vhc_pre/post and other fixed-cost cuts, 64 sessions 58.7 -> 52.7 ms/step (19.0 tok/s per session), KL 0.126 |
| Volta Scout `vhc_mix2` lab | V100, graph-timed, fn in DRAM, hcd 4 x 5,120, S = 32 | t=1 13.2 -> 12.6 us (12.3 with cold icache); t=2 13.2 -> 12.0; t=4 and t=8 unchanged; bit-identical |

The Volta Scout lab's `vhc_mix2` changes only the t=1 path: one (token, fn row) per warp so 7 of 8 warps are not
idle (dots per block 4.9 -> 2.7 us), the 25 chunk sums spread over the last block's 8 warps with loads issued first
(0.7 us vs 1.0 + 1.4), and Sinkhorn partner values fetched with three parallel shuffles added as
`(own + xor1) + (xor2 + xor3)` (4.0 -> 3.4-3.7 us). Volta Main did not integrate it; it moved the mixes to a side
stream instead.

The lab also measured the floor. In `sink.cu` (one warp, 40 half-steps) a half-step costs 103 cycles, about 48 of
them in `div.rn` (with the divide replaced by a multiply: 55 cycles) and ~33 in the 4-lane sum: 2.7 us total.
Per call the floor is ~0.8 us launch + ~2.9 us dots + ~0.9 us ticket, loads and sums + ~2.7 us Sinkhorn, about
7.3 us, against ~12 us achieved.

## Tradeoffs and pitfalls

- There is no faster bit-identical divide: `div.rn` is already the reciprocal-plus-correction sequence. To hide the
  Sinkhorn, move it off the critical path (next kernel's prologue, a side stream), do not shorten it.
- Holding the whole 4x4 in every lane removes shuffles but needs 16 divides per half-step per lane, which issues
  slower; tried and dropped.
- One (token, row) per warp is a t=1 trick only; at t=8 it took 20 us because each warp walks several tasks in
  series. Keep the per-token mapping for t >= 2.
- Loading all 25 per-warp sums at once (`v[25]`) for every t was slower everywhere (t=1: 15.4 us) from register
  pressure and code size.
- `vhc_mix2` grew the kernel from 27 KB to 44 KB of code (both paths in one kernel).
- Volta runs everything in fp32 (no bf16 on sm_70); dsx rounds `hc_pre` and `hc_post` outputs to bf16 like the
  reference. Match those rounding points or KL drifts.
- Measure with fn rotated over several copies (so it comes from DRAM) and h rewritten before each call, as the
  engine does, or the microbenchmark is L2-resident and optimistic. Run-to-run spread on V100 was about +-1 us.
- The AMD launch floor (1.5 us empty, 2.4 us with loads) means the 7-12 us HC kernels are their own work, not launch
  overhead; launch-only fusion saves little there (see [hyper-connection-redundant-work-elimination](<./hyper-connection-redundant-work-elimination.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hyper-Connections](<https://arxiv.org/abs/2409.19606>)

## Related techniques

- [Hyper-connection (HC) mix and combine fusion](<./hyper-connection-fusion.md>)
- [Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn fixed-point exit](<./hyper-connection-redundant-work-elimination.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<./low-rank-hyper-connection-tensor-core-kernels.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)

<!-- END GENERATED REFERENCES -->
