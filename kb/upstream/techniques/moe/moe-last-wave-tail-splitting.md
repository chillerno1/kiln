---
id: moe-last-wave-tail-splitting
name: Last-wave tail splitting for MoE work items
category: moe
secondary_categories:
  - gemm-gemv
summary: When a persistent MoE GEMM's work items don't divide evenly over the SMs, split only the
  final partial wave (quarter-row items, half-K items with FP32 red.add, 2-CTA pair tasks, k-split
  queue units) so no SMs idle at the end; on the Muse Spark W4A16 MoE (H200) every variant lost or
  gained under the 1% bar, e.g. half-K tails gave bs1 +1.1% but bs256 271.5 -> 324.2 us.
hardware:
  - H200 (sm_90a)
  - GB10 (TensorFold)
hardware_features:
  - red.relaxed.gpu.global.add.v2.f32 / red.add FP32 partials
  - PDL
  - TMA
  - 2-CTA clusters (FlashInfer pair tasks)
model_features:
  - MoE top-8 of 256
  - EP8 (~2.6 local experts per token at bs1)
  - routing skew that changes the item count per step
models:
  - Muse Spark challenge model (moe_w4a16 and decode_layer)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - stream-k-weight-streaming-moe
  - stream-k-and-tile-stealing
  - heaviest-first-atomic-moe-work-queue
  - hot-expert-grid-split
  - readiness-ordered-phase-b-scheduling
  - persistent-two-phase-single-launch-moe
  - grid-underfill-more-ctas
  - in-gemm-last-cta-split-k-reduce
  - split-k-cost-model-large-m
  - warp-owned-k-slice-gemv-moe-t1
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: Quarter items 12% slower everywhere (bs1 41.5 vs 36.5 us, bs256 315.0 vs 271.0); half-K bs1
      38.5 vs 38.9 (+1.1%), bs8 +1.5%, bs128 238.6 vs 204.2, bs256 324.2 vs 271.5; M<=8 only ~+0.4%
      geomean, then bs1 +1-2% / bs8 -0.6..-1.1% on the judge harness
  - project: muse-kernel
    status: rejected
    date: unknown
    result: bs1 7-16% slower on the judge harness (35.8 -> 39.1 / 40.2 us, seed 77); bs8/32/256 within
      +-0.5%
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: "WGS whole-unit ranges + cost-deficit stream-K tail: M128 / M256 -9.37 / -10.44%; fixed
      66-unit tail -10.19 / -7.59%; T16 down splits .968-.996; output-column halves .960-.981"
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: "external: TensorFold 1.1.9 +0.6% at one stream, +0.2% at two (GB10); not tried by us"
  - project: muse-kernel
    status: rejected
    date: 2026-11-01
    result: "rejected: each split needs a >= 1.1 us edge; the 1103 map later measured MoE tails of 3.34
      us (d1s) and 7.9-8.7 us (v16/v32)"
lineage:
  origin: "Ours: the quarter-item, half-K and k-split queue variants (Muse Dev 4 and Dev 1) and the hj
    loop's cost-deficit tails. External forms: FlashInfer's tail_split_pairs (SM90 pull-style CuTe
    DSL megakernel TUNING.md), RaMP's routing-histogram wave cost model (arXiv 2604.26039),
    Humming's stream-K tail rule, and TensorFold 1.1.9's even decode waves (GitHub ashhart, PR
    #1351)."
  credit:
    - Muse Spark Dev 4 and Dev 1
    - hj Codex loop
    - FlashInfer
    - RaMP authors
    - Humming (vLLM project)
    - ashhart (TensorFold)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.26039
    - https://github.com/ashhart/TensorFold/releases
    - https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md
---

## What it does

A persistent MoE GEMM hands out fixed-size work items (for the Muse kernel: route group x 128-row block x K split)
to one CTA per SM slot. If the number of items is not a multiple of the CTA count, the last round is partial: some
CTAs run one more full item while the rest sit idle. At bs1 with 3 local experts, GEMM1 had 192 items for 132 CTAs,
so 60 CTAs ran a second full item while 72 idled; the measured GEMM1 exit spread (max minus median) was 7-8.5 us for
those seeds against 0.5-1.8 us for luckier ones.

Tail splitting cuts the final wave into smaller pieces so all SMs share it. Earlier waves stay whole, so they pay no
split overhead. The question these experiments answer is whether the split pieces, their extra reductions and their
bookkeeping cost less than the idle time they recover.

## How it works

Variants tried or studied:

- **Quarter items** (Dev 4): last-round items cover 32 of 128 rows, with 2 of the 8 consumer warps computing.
- **Half-K items** (Dev 4, `sub_v19_tailk.py`): GEMM1's last-round items are split along K; each half writes an FP32
  partial with `red.add`, and the second half to finish applies SwiGLU. A variant (`sub_v19m8.py`) restricts it to
  M <= 8.
- **Balanced M=1 k-split queue** (Dev 1, attempt b): a separate M = 1 instantiation with k-split 8 of KC 512, so each
  queue item is one 36.9 KB stage. The first unit is `blockIdx.x`, the next claimed by `atomicAdd` (later
  round-robin, `USTAT=1`). Gate/up partials accumulate in a persistent FP32 [8][4096][2] buffer via
  `red.relaxed.gpu.global.add.v2.f32` with no fences. GEMM2's producer applies SwiGLU after the PDL wait (later: TMA
  of the FP32 partials into unused activation rows, with 256 consumer threads applying SwiGLU). 8 extra finalize CTAs
  zero the partial rows.
- **Whole units plus a cost-deficit stream-K tail** (hj loop on the WGS decode_layer kernel): main ranges keep whole
  units; a cost table decides how much of the remainder wave is stream-K split. Also a fixed 66-unit tail, T16 down
  splits with four-slab gather or atomic reduction, and output-column halves with no reduction edge.
- **FlashInfer `tail_split_pairs`**: an odd tail block becomes a pair task where both CTAs of a 2-CTA cluster compute
  the one valid token tile against adjacent weight tiles, so the tail is ceil(W/2) tasks instead of W. N72/N80 token
  tiles avoid a second, nearly empty tile that would still pay the full weight load.
- **RaMP**: choose the kernel configuration from the routing histogram with a 4-term wave cost model.
- **Humming's stream-K tail rule**: merge a small leftover partial wave into the previous wave and stream-K it; turn
  stream-K off when the grid is at least 72% full at 1 CTA/SM.
- **TensorFold 1.1.9**: at decode, split NVFP4 routed-expert work into equal waves while keeping each output's
  multiply-adds in the same order (bit-identical results).

## Why it fits the hardware and the model

The tail matters most when the item count is small relative to the SM count (H200: 132 SMs), which is the decode and
small-verify regime, and when routing skew makes the item count vary step to step. RaMP's data shows how sharp the
cliff is: going from 131 to 133 CTAs roughly doubles wall time.

The Muse kernel showed why the simple splits fail on this hardware. The decode loop is issue- and latency-bound per
warp (FP4 -> BF16 decode on the integer ALU pipe feeding mma.sync), so a quarter item computed by a quarter of the
warps lasts as long as a full item. A useful tail split must keep all 8 warps busy on less work, which means splitting
K, and for GEMM1 that requires a partial-sum reduction before SwiGLU. Every split adds a cross-CTA dependency of at
least ~1.1 us, and a whole unit costs 2.5-7x the end spread it is meant to fix (18.5-19.4 us per unit against a
2.7-8.2 us spread in alygg77's measurements), so whole-unit tail claims cannot win.

## Results

| variant | conditions | result |
|---|---|---|
| quarter items | pod H200 vs v17, same process | 12% slower everywhere: bs1 41.5 vs 36.5 us, bs256 315.0 vs 271.0 |
| half-K tail | pod H200 vs v17 | bs1 38.5 / 38.9 (+1.1%), bs8 86.8 / 88.1 (+1.5%), bs16 126.3 / 124.2, bs32 159.3 / 147.1, bs128 238.6 / 204.2, bs256 324.2 / 271.5 (-15%; up to 263 tail items with atomics) |
| half-K, M <= 8 only | judge harness | ~+0.4% geomean (below the 1% bar); re-measured: bs1 +1-2%, bs8 -0.6..-1.1%; at 3 experts -1.6% (predicted -10%), at 4 experts +6%; killed, bs1 parked |
| balanced M=1 k-split queue | judge harness, seed 77 | bs1 35.8 -> 39.1 / 40.2 us (7-16% slower); bs8/32/256 within +-0.5%. It removed the 3-expert tail (GEMM1 max exit -3.9 us) but median GEMM1 exit stayed 17.8 vs 17.7 us; atomic claims slower than round-robin; SwiGLU in a single producer warp cost ~4 us |
| WGS whole-unit + cost-deficit stream-K tail | hj loop, M128 / M256, 16 cases, 3x20 reps | -9.37 / -10.44% (routing-remainder wave); fixed 66-unit tail -10.19 / -7.59% |
| T16 down splits / output-column halves / whole-down splits | hj loop | .968-.996 / .960-.981 / .970-1.002 of baseline |
| FlashInfer tail-split port (external) | FlashInfer TUNING.md | per_tensor 1024-32768 tokens -9..-25% time; blockwise 32 -3% |
| RaMP (external) | H200 FP8 | histogram-driven choice 1.18-1.33x at S=16/32 |
| TensorFold even waves (external) | GB10 served decode | +0.6% at one stream, +0.2% at two |

**Muse decode layer (Nov 1-3, 2026).** Splitting the last wave cost at least a 1.1 us edge per split. The 1103 gap map later priced the MoE tail at 2.63 board % (d1s 3.34 us; at v16s/v32s SMs-active falls to 37-48% across 9.5-12 us tails), with no tail-balancing attempt recorded at T=1/8 or T=128/256 in that form.

## Tradeoffs and pitfalls

- **Issue-bound kernels don't speed up with fewer rows.** Splitting rows while dropping warps leaves each piece as long
  as a full item. Split K and keep all warps busy, or don't split.
- **The reduction edge is the cost.** Each split adds an FP32 atomic or a gather plus a dependency (>= 1.1 us), and at
  large M hundreds of tail items with atomics lose 15%.
- **Predicted gains overshoot.** The 3-expert tail was predicted at -10% and measured at -1.6%. Per-CTA exit stamps
  improved in the k-split queue while harness time did not, and the k-split queue's first numbers used a write-flush
  L2 reset that was later superseded by the judge's read-only flush (write flush adds 0.5-6.3 us to the next kernel).
- **Cost-table changes without per-job timing evidence have lost** (trap 28 in the hj traps list); don't retune tail
  size or cost-deficit rules alone on the same pipeline.
- Splitting changes summation order unless designed like TensorFold's, which keeps each output's multiply-add order.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [RaMP: Runtime-Aware Megakernel Polymorphism for Mixture-of-Experts](<https://arxiv.org/abs/2604.26039>)
- [ashhart/TensorFold](<https://github.com/ashhart/TensorFold/releases>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/TUNING.md>)

## Related techniques

- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel](<./readiness-ordered-phase-b-scheduling.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Fix grid underfill so small kernels cover every SM](<../low-level-gpu/grid-underfill-more-ctas.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<../gemm-gemv/split-k-cost-model-large-m.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)

<!-- END GENERATED REFERENCES -->
