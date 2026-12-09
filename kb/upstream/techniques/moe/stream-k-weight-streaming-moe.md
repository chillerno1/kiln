---
id: stream-k-weight-streaming-moe
name: Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - launch-fusion
summary: For large-T MoE (tens to hundreds of tokens), one persistent warp-specialized CTA per SM
  streams a cost-balanced contiguous range of expert weight stages (TMA producer warps, 4 consumer
  warpgroups running wgmma), with stream-K split-unit fixups and per-stage data flags handing
  gate/up (phase A) to down (phase B) inside one launch; quiet stretches run at the HBM ceiling and
  the residual cost is unit-boundary fences and epilogues.
hardware:
  - H200 (sm_90a)
  - 8x H200 SXM
hardware_features:
  - wgmma m64nNk16 (RS operands)
  - TMA weight ring with mbarriers
  - warp specialization
  - red.release.gpu / ld.acquire flags
  - MEMBAR.GPU / fence.acq_rel.gpu
model_features:
  - MoE 256 experts top-8
  - 32 local experts per GPU under 8-way EP
  - skewed tokens per expert
  - NVFP4 W4A16 experts
  - SwiGLU
  - post-expert RMSNorm per route
models:
  - Muse Spark challenge model (Open Kernel Challenge decode_layer / moe_w4a16)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - stream-k-and-tile-stealing
  - heaviest-first-atomic-moe-work-queue
  - gemm1-gemm2-readiness-signaling
  - readiness-ordered-phase-b-scheduling
  - moe-last-wave-tail-splitting
  - hardware-fixed-cost-constant-tables
  - decode-once-rs-wgmma-expert-weights
  - warpgroup-pingpong-moe-gemm
  - persistent-two-phase-single-launch-moe
  - release-atomic-instead-of-threadfence
  - skinny-moe-weight-ring-tuning
  - token-count-bucketed-expert-kernels
  - split-i-fused-moe
  - size-dispatched-moe-paths
  - last-arriver-fused-moe-finalize
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: Shipped large-T path on H200; v32 196 us vs a 149 us byte floor (651 MB at 4.36 TB/s); every
      core restructure or dynamic assignment lost (2-WG core -9.0%, work stealing +7..+17 us)
  - project: muse-serving
    status: default
    date: unknown
    result: Serving moe_wgs measured 31.1 ms vs 12.6 ms floor in batched prefill on 8x H200 (re-reads
      experts per 64-token job)
lineage:
  origin: "Stream-K decomposition is from Osama et al., 'Stream-K: Work-centric Parallel Decomposition
    for Dense Matrix Multiplication on the GPU' (arXiv 2301.03598), as implemented in CUTLASS. The
    WGS MoE kernel for the Muse Spark challenge is vjeux's okc-2026; keell0renz and lee101 published
    refinements (data-flag hand-off, cost tables, warp-parallel prologue, heaviest-first queue,
    TAILK2); alygg77 published the boundary-cost measurements; VkaZas and nikebp found the
    late-activation slot stall on the guild forum."
  credit:
    - Muhammad Osama
    - Duane Merrill
    - Cris Cecka
    - Michael Garland
    - John D. Owens (Stream-K)
    - NVIDIA CUTLASS
    - vjeux (Christopher Chedeau)
    - keell0renz
    - lee101
    - alygg77
    - trxphxle
    - VkaZas
    - nikebp
    - the project team Muse Codex hj loop
    - Muse serving Dev B
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2301.03598
    - https://github.com/NVIDIA/cutlass
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://github.com/trxphxle/okc-2026-muse-kernels
    - https://github.com/vjeux/okc-2026
    - https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/
---

## What it does

When a MoE step has 8 to 256 tokens per GPU, every local expert gets work but in very uneven amounts, and the step is
still bound by reading expert weights once. WGS ("weight-stream", the `OKC_WGS` path in the Muse Spark kernels) treats
the whole layer's expert weights as one long stream of fixed-size stages and gives each of the 132 SMs one persistent
CTA that streams a contiguous slice of it. Slices are cut by estimated cost, not by count, and a slice may end in the
middle of an expert's unit (stream-K): the CTAs that share a split unit fix up its partial results. Gate/up (phase A)
and down (phase B) run in the same launch; phase B stages wait on per-stage flags that phase A sets, instead of a
kernel boundary or grid barrier.

## How it works

CTA shape. The shipped core is 132 CTAs x (4 consumer warpgroups + producer warps) x 3 weight stages. In the serving
port (`moe_wgs`, 576 threads) warps 0-15 are four consumer warpgroups that decode FP4 weights into registers and run
RS-operand wgmma; warp 16 TMA-copies weight stages into the 3-slot ring; warp 17 gathers token tiles (activation rows
for the expert, by `slot_map`). Route slot `i` reads input row `slot_map[i] >> 3` and writes output slot
`slot_map[i]`. The `WGSMMA` macro is instantiated for token-tile counts NTT = 1..8 (8 tokens per tile), so each
expert's MMA width is exact at compile time.

Units and stages. Each expert job is split into units of 16 weight stages (36 KB stages in the d16 analysis). A stage's
cost is looked up in a static per-unit cost table indexed by its token-tile count (one byte per stage); the stage
stream is cut into per-CTA ranges of equal total cost, separately for phase A (gate/up) and phase B (down). When a
cut falls inside a unit, the unit is "split": each sharing CTA adds its partial with atomics, and the last finisher
(by a split counter) reads back, applies the epilogue and writes. The serving kernel encodes this as `WgsPend` kinds
with owner and last-finisher rules. Block scales are encoded as value x 2^64 so the accumulator is in units of 2^-62.

Phase A to phase B hand-off. When a phase-A warpgroup finishes the epilogue for a stage's slice of `inter`, warp 0
does `red.release.gpu.global.add.s32` on `doneAs[job * 16 + stage]`; the phase-B activation producer spins with
`ld_acquire(doneAs[...]) < 8` plus `__nanosleep(32)` before loading that stage's activations. Phase A's last ring
refills prefetch the CTA's first phase-B units when there are no fat jobs.

Prologue. Computing each CTA's starting stage is a prefix sum over the cost table; keell0renz made it warp-parallel
(`_parallel_prefix256` in our file).

Details that stuck from vjeux's base:

- Free a weight slot as soon as its codes and scales are in registers (early slot release, `OKC_WGSFCI`), and defer
  the previous segment's output flush behind wgmma commit group 3 of the next stage's first pass (+0.5 to 1%).
- Issue all gather loads for a batch of activation rows before any store (`OKC_GATHB = 8` rows per batch): 1.3 to 7 us
  at bs256.

Small-T variant. At T = 8 to 32 the same kernel's units are few and large, so the per-unit end (release fence,
epilogue, split atomics) dominates; see Results.

## Why it fits the hardware and the model

HBM on H200 delivers 4.3 to 4.6 TB/s only to long sequential streams with enough bytes in flight. Giving each SM a
contiguous range keeps its DRAM pages and its ring sequential, and the cost-balanced cut makes all SMs finish
together despite skewed routing (8-way expert parallelism leaves 32 local experts per GPU, 20 to 25 distinct ones at
v32, with heavy tails). wgmma with register-sourced A lets the consumers decode NVFP4 straight into the MMA operand.
The single launch matters because a kernel boundary between gate/up and down would add a second ramp and drain
of the stream, which at these sizes is several microseconds.

The design stops paying when units are too few per CTA (T = 8 to 32, 1.7 to 3.8 units per CTA): each unit end costs
microseconds and cannot be hidden. It also re-reads experts per job: in serving, prefill batches cut into 64-token
jobs made `moe_wgs` read each expert several times (31.1 ms vs a 12.6 ms floor).

## Results

Muse Spark challenge, H200, unless noted. "dN" is decode with N tokens, "vN" verify with N, "MN" the harness's
token count; percentages are score changes in the hj harness (negative = slower) unless given in us.

Where the time goes (alygg77, `H200_MEASURED_FACTS.md` section 6):

- Quiet 1-us stretches stream at 4.39 to 4.64 TB/s, equal to the size-matched ceiling; the steady consumer can take
  4.5 to 5.1 TB/s. Over the stream phase alone the rate is 3.87 to 4.05 TB/s (d32: 396 MB in 100.5 us, 509 MB in
  126.1 us); whole-kernel averages of 2.5 to 3.7 TB/s include routing and tail.
- Every 16-stage unit end stalls a CTA 1 to 7 us (10.5 to 21.7 us per CTA in total), and phase-A ordering lines those
  ends up across 40 to 90 CTAs; the landed rate drops to 1.6 to 3.4 TB/s. Loss budget: ramp 3-6, phase-A waves 3-6,
  shadows 4-12, end 7-11 us.
- A unit end is consumer work, not ring starvation: slot waits ~0.2 us; per whole unit a warpgroup spends 1.8 to
  2.0 us (release `MEMBAR.GPU` in warp 0 0.9 us, epilogue 0.4-0.6, gap 0.3). A split share costs 2.2 to 2.6 us
  (atomic 1.1-1.2), a finisher 3.6 to 4.4 us (atomic 1.2-1.4 plus read-back 1.5-2.2).
- Fence count, not which warp issues it, sets the cost: one `fence.acq_rel.gpu` per phase-A issue in the x-producer
  warp cost 6.8 to 19.5 us, one per four issues 0.9 to 2.6 us. Dropping the fence before split read-back (NOFENCE) gave
  +0.234% on the MoE board, nothing in the layer, and passed 10k replays.
- vjeux's MoE kernel runs at 1.8 to 2.2x the judge's `speed_of_light_ns`.

What competitors' refinements gave (2026-11-01 technique-gap sweep):

| Refinement | Source | Result |
|---|---|---|
| Per-unit cost tables | keell0renz LESSONS section 3 | a 12.5% cost error costs 7-9% |
| Warp-parallel stream-K prologue | keell0renz | +0.9% at T32, +0.5% at T128 |
| Heaviest-first queue + `red.release` per tile | lee101 | 1.371 -> 1.418 score |
| TAILK2: K-split only the last W2 round | lee101 | M8 100.9 -> 95.5 us |
| Phase-B finish balancing | trxphxle | ceiling +1.14 to 1.27%, under their 3% gate |
| Bubble model | VkaZas | 0.764 + 0.1533 x (max/mean tokens per expert) us per expert |

What lost in the project's hj Codex loop (traps file, 2026-10-31 to 11-03):

| Change | Result |
|---|---|
| Reduced core: 2 consumer WGs / 3 WGs | -9.0% / -7.3% |
| Two independent CTAs per SM, 128 rows | -9.9% |
| Two resident K256 CTAs | -12% |
| 2 WGs with 256-row tiles | -8.3% (eligible warps 1.41 -> 0.73, I-cache misses 80k -> 185k) |
| Dual-ring producer | -37% |
| SS-wgmma operand staging (decode to SMEM first) | -45% |
| Consumer-issued DMA | 0.557x |
| cand64 two-WG / ping-pong consumers | +11-19 us (IPC 0.57 vs 0.70); an isolated microbench win (164 vs 190 us) never survived a real build |
| Two-WG GS4 at M256 | -22.8% (0.779x in the layer) |
| Struct rebuilds with ping-pong and incremental counters | +11-17% slower, twice |
| Two CTAs x two WGs on the MoE board | 0.54-0.84x |
| Width buckets (pair/wide/upper) to shrink code | -2.08/-3.03% M128, -6.15/-6.42% M256 |
| Power-of-two MMA widths (HGMMA 512 -> 256, 20592 -> 11352 instructions) | -5.8/-6.2% |
| Power-of-two token tiles | -2.09/-3.10% |
| Complete-unit static assignment (no split fixups) | -4.9% at M256 |
| Whole units plus stream-K tail | -9.4 to -10.4% |
| Cost holes at unit boundaries | flat |
| Max-cost two-CTA pairing | -2.2% |
| Round-robin unit order | +3.4 / +12.6 / +14.3 us at d1 / v1 / d16 |
| `WSDYN` dynamic ranges | +2.9 to +4.6 us |
| Dynamic pool | +7 to +9 us |
| Work stealing | +7 to +17 us |
| Fixed cost-table offsets +-16 | -0.915 / -0.874% |
| Refit per-stage cost table (alygg77: 746-1,328 ns per stage) | halved phase-A spread on held-out seeds, but d32 0.8 to 4.6 us slower on the judge |
| Free the slot before the X wait (VkaZas idea) | -0.42 / -0.26% |
| Fourth weight slot (alygg77) | between 1.0 us slower and 0.9 us faster |
| 32-token job tile (alygg77) | +2.2 to 3.0 us at d32, from the compiler's stage-loop schedule alone |
| Remove the d16 split expert's second weight read (alygg77) | other CTAs only 1% faster; the d16 path is co-bound (issue 51.9%, 0.82 eligible warps per scheduler) |

The Claude Muse MoE team's own WGS probes (model/ledger.md, Oct 30-31) point the same way: the weight stream is not
short of bytes in flight, and the x side and the gather are where start-up time goes.

| Probe (ledger row) | Measured | Reading |
|---|---|---|
| cand69 weight-ring depth: NS 3 -> 4 at d32, 3 -> 5 at d16 | 94.4 -> 97.6 us, 73.3 -> 74.3 us | more weight slots are slower |
| cand69 x-ring depth: NX 3 -> 2 at v16 / v32 | 142.0 -> 151.7 us, 194.4 -> 202.6 us | the per-stage x copies are on the critical path; NS 4 + NX 2 at FT_T 64 does not fit in shared memory |
| MID path ring depth NS 3 -> 4 / 5 | d1 25.2 -> 26.4 / 27.8 us; d16 flat to +1.9 us | deeper rings do not raise the ~4.1 TB/s stream |
| every x-slice copy skipped (OKC_WGSX, math on garbage x) | d32 / v16 / v32: -0.4 / -3.4 / -4.6 us | x reuse is worth at most this; closed |
| gather stores removed (OKC_GATHX=1, wrong outputs) vs gather loads removed (=2) | stores: gather median 7.5 -> 5.2 us, max 9.3 -> 6.3, MoE end -4.7 us; loads: ~0 | the cost is the scattered 4-byte stores that write x into the wgmma B layout (8 rows interleave per 128-byte core matrix) |
| cand83 four k16 steps per wgmma commit group at FT_T 32 | stage loop 295 -> 287 instructions, bit-identical, MoE time unchanged | per-step fence/commit overhead is not binding |
| finalize in the phase barrier's shadow, simulated from per-CTA timestamps | 103 of 128 (v16) and 248 of 256 (v32) tokens ready before the barrier, but one token's finalize costs 3.6-4.7 us; simulated end 157.1 -> 154.8 and 208.9 -> 207.0 us | ~2 us, about 0.2% of the score; closed on paper |

The one open lever found in-house was the 8-token segment. 65 to 75% of large-T bytes are 8-token jobs, and the MID
path's mma.sync kernel ran 11% fewer instructions per decoded word than WGS (no warpgroup fence/wait or descriptor
work) and was 13% faster on identical routings; routing 8-token segments to it was estimated at -6 to -10% on those
stages, about +1.2 to 1.6% score (unmeasured end to end).

## Tradeoffs and pitfalls

- Contiguous ranges are an invariant (Muse invariant 2): every dynamic or interleaved order lost, because it breaks
  page and ring sequentiality. A phase-B unit (18.5 to 19.4 us) is far bigger than the end spread to remove (2.7 to
  8.2 us), so dynamic whole-unit claims cannot win.
- The fine cost-balanced split with fixups beats every coarser scheme even though fixups cost 2.2 to 4.4 us per split.
- Cost tables are a local optimum on the judge's routings; refits that look better on held-out seeds can lose on the
  judge. Stage cost depends on job position, fat-first order and split units, not only n-tile count.
- Late activations hold a weight slot (VkaZas, nikebp on guild t/120): the consumer waits weight-full then X-full and
  frees the weight slot only after its last code load, so a phase-B stage waiting on `doneAs` holds a full weight slot
  and stalls the independent weight producer. Their judge-side fit put large-batch MoE at 84% of floor at bs8 falling
  to 75% at bs256, 8.21 us per expert against a 6.36 us floor (not verified by us). Proposed fixes: load the stage's codes into registers and free the slot
  before waiting on X, or publish phase-A completion earlier. Diagnose with `clock64` around the phase-B activation
  wait at v16/v32. The in-house try of the first fix lost (-0.42 / -0.26%).
- The 96-register ceiling is binding: non-warp-uniform stage offsets spill; widening groups made ptxas serialize
  wgmma.
- Smaller code does not pay: I-cache relief from bucketing never covered the cost of rounded MMA widths and split
  guards. Exact compile-time widths win.
- Every `MEMBAR.GPU` / `fence.acq_rel.gpu` costs ~0.13 us or more inside this kernel; count them.
- Isolated microbenchmarks of consumer structure (ping-pong, two WGs) repeatedly failed to survive a real build.
- Per-64-token jobs in serving re-read experts; a serving port needs job sizes matched to the batch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](<https://arxiv.org/abs/2301.03598>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [CUTLASS Tutorial: Persistent Kernels and Stream-K - Colfax Research](<https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/>)

## Related techniques

- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Readiness-ordered down-projection (phase-B) scheduling in a persistent MoE kernel](<./readiness-ordered-phase-b-scheduling.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [FA3-style warpgroup ping-pong in W4A16 MoE GEMMs (rejected)](<./warpgroup-pingpong-moe-gemm.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Small-M skinny MoE weight-ring micro-tuning](<./skinny-moe-weight-ring-tuning.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Split-I fused MoE: CTA owns an intermediate slice end to end](<./split-i-fused-moe.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)

<!-- END GENERATED REFERENCES -->
