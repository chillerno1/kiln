---
id: custom-paged-verify-attention-dflash
name: Custom paged verify attention replacing stock FA3 for DFlash block verify
category: attention-kernels
secondary_categories:
  - speculative
  - kv-cache
  - launch-fusion
summary: A custom SM90 paged attention op for SGLang's DFlash target-verify step (8 or 16 query rows
  per request over a page-size-1 FP8 cache) that fuses QK-norm, RoPE, the new K/V store and the
  output gate, picks its launch from plan(batch, rows, window, page-table width, SM count), uses one
  flat layout for 2-32 requests and a cooperative finalize, and runs a lone request's 16-row block
  as two virtual 8-row requests in one launch; about 2x faster than stock FA3 per call and -371 us
  per 1-user decode cycle for the one-launch 16-row path.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node (TP4/TP8 serving)
hardware_features:
  - FP8 wgmma (m64n64 PV)
  - cp.async paged gathers
  - software grid barrier (cooperative finalize)
  - CUDA graphs
model_features:
  - DFlash2 block-diffusion drafter with 8- or 16-token verify blocks
  - sliding window 2048 + full layers (46 sliding + 16 full per cycle)
  - FP8 E4M3 KV page size 1
  - QK-norm + RoPE
  - gated attention output
  - GQA 8:1 with 2 KV heads per rank
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - verify-window-by-batch-size
  - dflash-block-diffusion-drafter
  - split-kv-multi-query-verify-attention
  - cooperative-finalize-grid-barrier
  - attention-prologue-load-hoisting
  - batch1-sliding-verify-one-tile-per-cta
  - hybrid-custom-attention-dispatch
  - fused-gated-attention-call
  - match-reference-rounding-points
  - cuda-graphs-per-verify-width
  - shape-based-attention-launch-planner
  - lab-to-engine-transfer-pitfalls
  - bf16-q-with-fp8-kv
projects:
  - project: muse-serving
    status: default
    date: unknown
    result: "per call vs stock FA3: sliding 1 request 25.2 -> 9.25 us, 32 requests 36.9 -> 17.5 us; full
      1 request 38.6 -> 17.1 us, 32 requests 393.3 -> 193.8 us; rel L2 vs stock 0.0049-0.0140; with
      FA3's rounding points, run 6 cycle -1.98 / -1.95 ms at 1 / 4 users"
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "one 1-user cycle (46 sliding + 16 full layers): 75K context 975.8 -> 605.2 us, 20K 841.6 ->
      459.4 us; -371 us per cycle (-3.0% of 12.34 ms); 4-user path unchanged"
lineage:
  origin: "Original to the project's Muse team: a port of the team's own Open Kernel Challenge
    attention-board kernel (itself rebuilt on vjeux's Apache-2.0 okc-2026 v298 in late October) into
    SGLang as a serving op, by an attention port subagent for the serving devs; the one-launch
    16-row design is Dev A's. It replaces Dao-AILab FA3 (as pinned in sgl-attn) on the DFlash verify
    path."
  credit:
    - the project's Muse serving team (Dev A, Dev C assembly, attention port subagent)
    - the project's Muse kernel team (board kernel)
    - vjeux (okc-2026 base)
    - Dao-AILab (FA3, replaced)
    - RadixArk / LMSYS (DFlash2 drafter and serving reference)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sgl-attn
    - https://github.com/vjeux/okc-2026
    - https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2
---

## What it does

Serving Muse Spark Open with the DFlash2 drafter, every decode cycle verifies a block of draft tokens: 8 rows per
request, or 16 when the adaptive verify window grows the block at one running request. In stock SGLang this step is a
QK-norm/RoPE kernel, a KV store and FA3's paged attention, per layer, 62 layers per cycle. FA3's paged path at
page size 1 and these tiny query counts is slow (25-39 us per call at one request).

The team ported its own attention-board kernel into SGLang as a single fused op for the verify step and then extended
it so a lone request's 16-row block runs in one launch. Per call it is about 2x faster than FA3 at every batch from 1
to 32 requests.

## How it works

**Op surface.** `run(qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, cos_sin_cache, softmax_scale, window,
qk_norm_eps, o_norm_eps, out=None, launch_plan=None)`, plus `plan(batch, rows_per_request, window,
page_table_width, sm_count)`, `is_supported(...)` and `build()` (JIT, 8.5-9.9 s). The op takes the raw qkv
projection output, normalizes and rotates Q and the new K, writes the 8 (or 16) new K/V rows to the FP8 cache, runs
split-KV attention, merges and gates the output.

**Instantiations kept.** Per-request kernels in {several tiles per split, one tile per split} x {1, 8 partial
copies}; one flat layout for 2-32 requests (the former Full16/32 layout, 7-13% faster than the generic flat layout at
every batch size); and a finalize kernel. A 2x tile-loop unroll is applied everywhere. The last-CTA finalize was
dropped for a cooperative finalize everywhere (b1_full_3k 18.75 -> 9.2 us, see [cooperative-finalize-grid-barrier](<./cooperative-finalize-grid-barrier.md>)).
PV moved from an n72 wgmma (whose extra ones-row sums were unused) to n64.

**Board specializations dropped for serving.** The board kernel's VerifySlidingOne / VerifyFullOne builds were 1-6%
faster on the bench, but their gain came from guessing `seq = page-table width - 8` (see
[attention-prologue-load-hoisting](<./attention-prologue-load-hoisting.md>)), which misses on serving's static-width page table. Sliding16/32 specializations
were within noise once the model dimensions were folded into every variant. Cost of dropping the guess: 1 request
sliding 9.25 vs 9.06 us, full 17.1 vs 16.85 us.

**One-launch 16-row verify for a lone request (Dev A).** The kernel stays 8-row. A lone request's 16 rows run as two
virtual requests, index (2 * request + half), in one grid; that index already addresses qkv, cache_loc, output,
workspace groups and arrival counters by 8-row request. Only the page-table row, cache_seqlens and the new rows use
the real request. The first half writes its 8 new K/V rows to the cache in the same launch, so the second half's CTAs
cannot read them from the cache; they recompute those 8 rows from qkv (norm, RoPE, E4M3) themselves. Each row is
still stored by exactly one CTA. Shared staging for new rows and RoPE grows to 16 rows (+7 KB). `plan()` gives each
half half of the per-request SM budget (full layers: 126 splits, 8 copies). The earlier version ran 16 rows as two
8-row launches.

## Why it fits the hardware and the model

At batch 1-8 the verify attention call is latency-bound: a few hundred KB to a few MB of FP8 K/V per layer on an H200
with 132 SMs. What costs is launches and dependent chains, so fusing norm, RoPE, store, attention, merge and gate into
one op and planning splits from the real SM count removes most of the stock path's time. DFlash's fixed block sizes
(8, 16) let the kernel compile for exact row counts. The 16-row trick exists because the adaptive window picks 16
only at one request, where two launches or an FA3 fallback were most expensive.

## Results

Per-call times, H200, commit [revision omitted], stock FA3 path vs op (us):

| requests | sliding stock / op | full stock / op |
|---|---|---|
| 1 | 25.2 / 9.25 | 38.6 / 17.1 |
| 2 | 25.8 / 9.41 | 50.2 / 24.1 |
| 4 | 25.8 / 10.5 | 73.2 / 36.1 |
| 8 | 27.9 / 12.6 | 114.1 / 58.1 |
| 16 | 31.6 / 13.6 | 203.3 / 102.6 |
| 32 | 36.9 / 17.5 | 393.3 / 193.8 |

Relative L2 vs stock 0.0049-0.0140 (0.0119 at 16 and 0.0140 at 32 requests full); graph and new-input replay vs eager
<= 8e-5. All 26 GPU cases pass; stored K/V bytes equal stock's.

16-row verify at one user, kill test on H200 (one cycle's 46 sliding + 16 full layers, own caches per layer, L2
flushed), us per cycle:

| context | base: two launches | new: two launches | new: one launch | one launch, full layers kept at two |
|---|---|---|---|---|
| 75K | 975.8 | 978.3 | 605.2 | 721.9 |
| 20K | 841.6 | 841.5 | 459.4 | 586.5 |

At 75K the saving was 371 us per cycle against a 250 us bar (sliding layers 552 -> 295 us, full 431 -> 316). The 4
requests x 8 rows path was unchanged (819.7 vs 816.9 us). Expected -0.37 ms per 12.34 ms 1-user cycle (-3.0%), about
-1.6% of 1-user wall time since decode is ~54% of it. Op vs fp64 error 0.016-0.024 against stock's 0.016-0.025.

Serving lineage records: the 16-row verify as two 8-row launches cost +0.50 ms per cycle vs 8 rows but saved 0.98 ms
vs the FA3 fallback; the FA3 fallback at 32 users cost +2.4 ms per cycle.

## Tradeoffs and pitfalls

- Match stock's rounding points before chasing speed. The board kernel as is rounded Q/K from FP32 to E4M3 at
  different points than stock and gave 4-6% relative L2 vs stock: rejected. With FA3's rounding points it reached
  block rel L2 0.005-0.0105 (stock vs itself 0.005-0.015), run 6 cycle -1.98 / -1.95 ms at 1 / 4 users and passed the
  teacher-forcing check (tf 0.966 / 0.966).
- The first serving build had a CUDA graph fault from cached seqlens; graph replay on new inputs must be in the tests.
- `seq_lens` excludes the new rows (FA3's `cache_seqlens - 8`); off-by-block errors here are silent.
- Do not guess lengths from tensor shapes in serving: page tables are static width there.
- Stock's fused store skips slot 0; this op writes it like any other slot. Wiring must account for that.
- `is_supported` returns False for 33+ requests, 1 row, page size 64, k_scale, 4 KV heads, int32 cache_loc (int64
  required), a RoPE table shorter than the page-table width, and caches >= 4 GiB; those shapes stay on FA3.
- Output is not bit-reproducible across eager, graph and replay runs (up to 15 BF16 elements differ, no more than
  eager differs from itself).
- Not verified at SM counts other than 132. The TP4 rig's full-attention layers never took the fused kernel even on
  the base (graphs on: only window launches), so full-layer 16-row coverage came from tests and the kill bench, not
  from server runs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sgl-project/sgl-flash-attn](<https://github.com/sgl-project/sgl-attn>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [RadixArk/Muse-Spark-Open-DFlash2](<https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2>)

## Related techniques

- [Verify block width chosen by running batch size](<../speculative/verify-window-by-batch-size.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate)](<../launch-fusion/fused-gated-attention-call.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Host launch planner that picks attention mode and splits from shape](<./shape-based-attention-launch-planner.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<./bf16-q-with-fp8-kv.md>)

<!-- END GENERATED REFERENCES -->
