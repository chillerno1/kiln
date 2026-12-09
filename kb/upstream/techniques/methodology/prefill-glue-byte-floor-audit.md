---
id: prefill-glue-byte-floor-audit
name: Prefill glue kernel byte-floor audit and launch-shape tuning
category: methodology
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: Tabulate each small prefill kernel's bytes against an HBM byte floor plus launch cost (or a
  same-bytes copy ceiling), tune launch shape, and price candidate fusions against a fixed kill line
  before building them.
hardware:
  - H200 (sm_90a)
hardware_features:
  - HBM3e copy rate vs transfer size
  - Triton num_warps launch shape
  - CUDA graphs
model_features:
  - MoE prefill with routing/sort/gather/SwiGLU/combine glue
  - FP32 residual stream with per-row RMSNorm boundaries
models:
  - Muse Spark challenge model (prefill_layer board)
bottleneck: memory bandwidth
related:
  - speed-of-light-ceiling-audit
  - step-decomposition-vs-floors
  - achievable-rate-reference-microbenchmarks
  - predict-confirm-kill-lever-budget
  - retro-prediction-ledger-assumption-citations
  - decode-small-kernel-fusion-sweep
  - dead-end-map-of-killed-levers
  - roofline-bytes-per-token-decode-model
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "small fusions (routing_concat+csort ~4 us, fill_groups x4 ~4 us) killed under a 5 us line;
      boundary kernel at 83-87% of same-bytes copy speed; num_warps 32 at large T (~-9 us per
      first-turn case) and 16 at T <= 1024 (v42: turn-1 sliding x1.0060, full x1.0041) kept"
lineage:
  origin: Original to the project's Muse kernel team (Dev 1 wrote the turn-1 glue table, Dev D ran the
    boundary copy-ceiling probes and launch sweeps); no outside source is cited in the notes.
  credit:
    - the project team Muse kernel team (Dev 1, Dev D)
    - Muse Supervisor (kill lines)
  confidence: high
  source_urls: []
---

## What it does

A prefill layer spends most of its time in a few large GEMMs and attention, but between them sits a long tail of
small memory-bound kernels: residual-plus-norm boundaries, the pre-expert RMSNorm, routing concat, the counting sort
that groups tokens by expert, row gathers, CUTLASS group-argument fills, SwiGLU and the expert combine. Each one is
cheap, so nobody looks at it, and together they can be a few percent of the score. This method puts every one of
those kernels in a table with its measured time, the bytes it actually moves, and a floor (bytes divided by an
achievable HBM rate, plus about 2 us of launch cost in a graph). The table shows which kernels sit at their floor
and which are off it. Candidate fusions are then priced from the same table and compared with a fixed kill line
before anyone writes code. Launch shape (Triton `num_warps`) is tuned separately, against a same-bytes copy measured
under the same graph conditions.

## How it works

1. **Trace one case and list every glue kernel.** The Muse team used the turn-1 sliding case (T = 753 tokens) of
   the prefill_layer board on an H200. For each kernel, write the input and output tensors and their sizes, and sum
   the bytes.
2. **Compute the floor.** Floor = bytes / achievable HBM rate (~4.5 TB/s for large transfers) + ~2 us launch. A
   kernel within ~10-20% of that floor is "at floor"; anything at 2-3x is a lead, but the table must say why it is
   off (for example, a kernel that runs beside another stream).
3. **Price each fusion from the table.** A fusion saves the launches it removes and the intermediate bytes it stops
   writing and reading. Compare the saving with a kill line set before pricing (5 us per case for the turn-1 glue
   fusions; a later routing-chain fusion had to save at least 15 us per turn-1 case on its first build).
4. **Measure a copy ceiling at the real size.** For kernels that are already single-pass, time a `copy_` of the
   same bytes (read plus write) under graph conditions. The copy is the practical ceiling; HBM peak is not, and the
   achievable rate falls at small sizes.
5. **Sweep launch shape against that ceiling.** One knob at a time (`num_warps` 4/8/16/32), per size bucket, and
   keep a size-dependent choice if the best value differs between small and large T.

The turn-1 table (T = 753, H200, from `number1/targets-prefill.md`):

| kernel | us | bytes moved | floor us | note |
|---|---:|---|---:|---|
| `_qkv_prep_kernel` | 3.3 | ~3.5 MB in, ~1.5 MB out | ~3 | at floor |
| `norm_gate_kernel` | 2.1 | ~4 MB | ~3 | at floor |
| `_boundary_kernel` #1 (residual + norm) | 20.5 | 74 MB | ~18.5 | near floor |
| `_rmsnorm_kernel` (pre-expert) | 14.6 | 12.3 MB | ~4.7 | 3x floor because the router runs beside it |
| `_routing_concat_kernel` | 6.0 | 1.5 MB | ~2.5 | |
| csort block_hist + scan_bins + place | 6.1 | 24 KB | ~3 as one launch | three launches |
| `_gather_rows_kernel` | 4.7 | 15.7 MB | ~5.5 | at floor |
| fill_groups x4 | 5.5 | tiny | ~1.5 | CUTLASS group-argument setup |
| `_swiglu_scale_kernel` | 8.7 | 28.5 MB | ~8.3 | at floor as a pass; removable only by fusing into W2 |
| `_combine_kernel` | 7.9 | 15.7 MB | ~5.5 | |
| `_boundary_kernel` #2 | 20.6 | 74 MB | ~18.5 | near floor; outputs are required |

The boundary kernel is one Triton program per row: it loads a whole 8,192-wide row, computes both norms and the
residual add in registers and stores once. Dev D counted its bytes per element (12 B/elem: FP32 `s` 4 + BF16 `a` 2
in, FP32 `s1` 4 + BF16 `h` 2 out), which gives 1.61 GB per boundary at T = 16,384. Two boundaries move 3.22 GB; at
~4.0 TB/s achievable that is ~805 us, and the kernels measured 882 us (~91%). That settled a Supervisor proposal for a
"single-pass boundary": the kernel already was one.

## Why it fits the hardware and the model

Every kernel in the table is memory-bound, so bytes over bandwidth is the right model, and launch cost (~1-2 us per
kernel in a graph on H200) is the other term. The method pays off when the GEMMs are already near their practical
rate (the turn-1 dense GEMMs measured ~714-775 TF/s in both cuBLAS and QuACK), so the glue is what remains. It
assumes the floor rate is measured at the size in question. At T = 753 a 74 MB transfer copies at only 3.40 TB/s,
against 4.23 TB/s for 1.61 GB, so a floor built from the large-transfer rate understates small-T glue time.

## Results

All numbers are from the Muse Spark prefill_layer board on one H200.

| Candidate | Priced or measured | Outcome |
|---|---|---|
| routing_concat + csort in one kernel | saves ~3 launches, ~4 us | killed (< 5 us line) |
| fill_groups x4 in one kernel | ~4 us | killed (< 5 us line) |
| SwiGLU into W2's prologue | removes 28.5 MB, ~8 us | not priced further: needs a change inside CUTLASS's mixed-input mainloop |
| Drop the FP32 `s1` round trip (49 MB at T = 753) | would change residual precision | not pursued |
| v29: recompute `s1` in boundary 2 instead of storing it | priced ~-60 us at first turn from bytes | measured +70..87 us, board x0.9907; killed (five 8,192-wide FP32 rows per program instead of three, very likely spills or lost occupancy) |
| Boundary vs same-bytes copy, T = 16,384 | 437.4 us (3.68 TB/s) vs 381.0 us (4.23 TB/s) | 87% of copy speed |
| Boundary vs same-bytes copy, T = 3,012 | 88.9 us (3.33 TB/s) vs 74.0 us (4.00 TB/s) | 83% of copy speed |
| `num_warps` sweep, T = 16,384 | 16: 439.3, 4: 441.5, 8: 452.9, 32: 434.8 us | 32 warps folded into v32c, ~-9 us per first-turn case, ~-8 us at turn 4 |
| `num_warps` sweep, T = 753 | 4/8/16/32: 25.3/26.0/24.8/26.2 us vs copy 21.8 us | 16 warps at T <= 1024 (v42): turn-1 sliding x1.0060 [1.0025, 1.0073] (-2.8 us), full x1.0041; kept, ~+0.2% board |
| v45: fused turn-1 routing chain (memset + `route_rms_k` + `place_gather_k` replacing 7 kernels) | priced ~-11 us | measured +5 us (25.6 us vs the old chain's 23.0; block-wide argmax syncs and one hot global fill counter); v45b warp-only routing +62 us (only 24 CTAs carried the 25 MB gather); line killed by its stated rule |
| First-turn chunked overlap of memory kernels with GEMMs | ceiling audit: ~1.56 ms of memory-bound kernels run in series with GEMMs | probe hid 115 us of a 584 us memory kernel (20%, gate was 40%) because GEMM and memory kernel share HBM; killed |

The later first-turn launch-config sweep (`ft-glue-1`, one knob at a time against v46) concluded that launch configs
do not close the ~230 us first-turn glue gap; closing it needs rewritten kernels.

## Tradeoffs and pitfalls

- **Floors must use the achievable rate at the real size.** The headroom table's ~17 us turn-1 glue floor used the
  4.32 TB/s large-transfer rate. At turn-1 sizes the two boundaries alone take ~44 us at copy speed, so the real glue
  gap was ~120 us against ~60, not ~17.
- **Byte-priced recomputes can come out with the wrong sign.** v29 removed 0.27 GB on paper and lost 70-87 us to
  register pressure. Price register and occupancy effects, not only bytes (LESSONS 37 in `[local path]`).
- **A kernel that is 3x its floor may not be the kernel's fault.** The pre-expert RMSNorm ran at 3x because the
  router GEMM shared the GPU beside it. The real finding of the turn-1 pass was scheduling: the router chain was turn
  1's critical path, starved for 82 us on the side stream.
- **Fusing kernels that each sit at floor saves only launches.** With ~1-2 us per launch, small fusions rarely clear
  a 5 us line. Set the kill line first so the pricing cannot drift toward building.
- **Fused designs add synchronization.** v45's single routing kernel paid block-wide argmax syncs and a hot global
  counter, which cost more than the launches it removed.
- **Overlap of memory kernels with GEMMs is limited by shared HBM,** not only by SMs. The GEMM slowed from 1,398 to
  ~1,875 us beside a capped memory kernel.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)

<!-- END GENERATED REFERENCES -->
