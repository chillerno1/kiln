---
id: per-weight-instruction-budget
name: Free-math-per-weight-byte instruction budget for low-bit formats
category: methodology
secondary_categories:
  - quant-weights
  - gemm-gemv
  - low-level-gpu
  - cpu-kernels
summary: Measure each execution pipe's throughput on the target GPU and CPU, convert memory
  bandwidth into the number of ALU and multiply-pipe operations a decode kernel may spend per weight
  before it stops being memory-bound, and reject or redesign weight formats and kernels whose decode
  exceeds that budget, before tuning anything.
hardware:
  - RTX 3090 (sm_86, 82 SMs, ~1.74 GHz at 285 W)
  - i7-12700K (8P+4E, AVX2 + AVX-VNNI)
  - 128 GB DDR4-3200
  - RTX 5090 (sm_120) for ncu
  - MI325X (gfx942, 304 CUs)
hardware_features:
  - ALU vs FMA-heavy pipe issue rates
  - dp4a
  - PRMT/SHF/LOP3
  - data-dependent LDS bank conflicts
  - vpdpbusd / vpmullw / vpgatherdd throughput
  - ncu issue-slot utilization
  - rocprofv3 SQ_INSTS_VALU
model_features:
  - MoE routed experts at batch 1
  - dense q_b/o_b projections
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - t16-trellis-codebook
  - trellis-int8-dot-product-gemv
  - roofline-bytes-per-token-decode-model
  - achievable-rate-reference-microbenchmarks
  - codebook-screening-gaussian-rd-bound
  - low-bit-format-survey-batch1-gemv
  - littles-law-bytes-in-flight-weight-streaming
  - cpu-trellis-decode-port-limit-analysis
  - dense-projection-sub-q8-quant
  - predict-confirm-kill-lever-budget
  - gpu-power-cap-throttles-microbenchmarks
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: Budget ~2.2 ops/weight per pipe at K=2 on a 3090; T16 v3 at 2.85 ALU + 1.6 FMA ops/weight
      ran 39.4 us (ALU 75% busy), redesigned v4 at 1.66 + 1.72 ran 29.5 us vs dsx IQ2_XXS 42.5 us
      (gate x6, 6 experts)
lineage:
  origin: "Original to dsx: the project team told DSX Dev 3 (~2026-10-22) to stop guess-and-check
    tuning and 'understand exactly the instructions, the assembly, the ISA'; a later the project
    team question via the Supervisor ('why leave the 3090s' compute underused') produced the
    free-math-per-byte section. The reasoning is roofline-style (Williams, Waterman, Patterson 2009)
    applied per execution pipe."
  credit:
    - the project team
    - DSX Dev 3
    - DSX Dev 4
    - dsx AMD runner agent
    - Samuel Williams, Andrew Waterman, David Patterson (Roofline model)
  confidence: high
  source_urls:
    - https://doi.org/10.1145/1498765.1498785
---

## What it does

At batch 1, a decode GEMV reads each weight once and does ~2 FLOPs with it, while an RTX 3090 needs ~76 FLOPs per
byte before compute binds. So the tensor cores sit idle, and the only useful spare resource is the integer and
issue slots the kernel leaves free while it waits on memory. Those slots can be spent decoding a denser weight
format (fewer bits per weight means fewer bytes), but only up to a limit: past it the decode instructions, not the
bytes, set the time.

The technique computes that limit from measured hardware rates: ops per weight per pipe that a format may spend
and still stream at full bandwidth. dsx used it to choose and then rebuild its T16 trellis expert format for
DeepSeek-V4.1-Flash on a 2x3090 + i7-12700K box (the test machine), to rule out lookup-codebook formats, to find which tiers
can drop bits, and on the AMD MI325X port to diagnose why expert GEMVs ran at 1.6 TB/s.

## How it works

**1. Measure per-pipe throughput.** `bench/gpu_isa.cu` runs one 1024-thread block per SM and times dependent chains
with `clock64`; `bench/cpu_isa.c` measures per-core-clock rates, calibrated with a dependent add chain. RTX 3090,
lanes per SM per clock:

| Operation | Lanes / clk / SM | Pipe |
|---|---:|---|
| SHF (funnel shift), LOP3, PRMT | 64 | ALU |
| IMAD, IDP4A, HFMA2 | 64 | FMA-heavy |
| IADD3 | 64 | |
| FFMA | 128 | FMA |
| LDS 4 or 8 bytes, data-dependent index | 16 | shared memory (bank conflicts + address math) |
| LDS 16 bytes, data-dependent | 8 | shared memory |
| int8 mma m16n8k32 | 0.2 per clk (~820 MAC) | tensor |
| f16 mma m16n8k16, f32 accumulate | 0.1 per clk (~205 MAC) | tensor |

i7-12700K P-core (4.8-4.9 GHz), per clock: vpshufb 2, vpsrlvd 2, vpmullw 1.6, vpdpbusd 1.6, vpmaddubsw 1.6,
vpmulld 0.74, vpaddd/vpand 3, vpermd 1, 32-byte load ~2, vpgatherdd (8 dwords) 0.17. E-cores run vpshufb, vpmullw
and vpdpbusd at a quarter of that (0.5) and gathers at 0.03, so they add little.

**2. Convert bandwidth into weights per second, then into ops per weight.** At ~850 GB/s practical and K bits per
weight, the GPU must decode 850e9 x 8 / K weights per second: 3.4 T/s at K = 2, 4.5 T at K = 1.5, 2.7 T at K = 2.5.
Dividing each 64-lane pipe's rate by that weight rate gives the budget; docs/t16.md states it as at most ~2.2 ops per
weight per pipe at K = 2 (1.6 at K = 1.5, 2.7 at K = 2.5) for the ALU and FMA-heavy pipes. (A re-derivation for this
page: 82 SMs x 64 lanes x 1.74 GHz = ~9.1 T lane-ops/s, or ~2.7 ops per weight at K = 2; the doc's 2.2 matches a
~1.4 GHz clock, the ncu clock, so treat it as the conservative figure. The ratios between K values hold either way.) On the CPU, 43 GB/s with 8 P-cores means each
core must decode ~4.5 weights per clock at K = 2 (6 at K = 1.5).

An equivalent issue-slot form (budget-102 section 7): the 3090 issues 82 SMs x 4 schedulers x 1.74 GHz = 571 G
warp-instructions/s; at 880 GB/s that is **0.65 warp-instructions (20.8 thread-instructions) per byte**. The lowest
bits per weight with no slowdown is b_min = (thread-instructions per weight) x 8 / 20.8.

**3. Apply it to formats before writing kernels.**

- A data-dependent shared-memory lookup costs 4 ALU-op equivalents (16 vs 64 lanes per clock), and a P-core gather
  yields ~1.4 entries per clock, so a lookup-based code pays only if one lookup yields >= 4 weights. That rules out
  E8P, the IQ types and ik_llama.cpp's IQ2_KT (4-5 ops per weight) at 2 bits.
- A bitshift trellis has a floor of one window cut (shift), one product (IMAD / vpmullw) and the dot product per
  weight. T16's GPU floor: pack two consecutive rows' products as [lo0 hi0 lo1 hi1] with one PRMT and dp4a them with
  [x_k x_k x_k+1 x_k+1], giving x_k (lo0 + hi0) + x_k+1 (lo1 + hi1) at 1.5 ALU + 1.5 FMA-heavy ops per weight, under
  the K = 2 budget.
- Scalar grids decode at ~0.5-1 op per weight and could reach the DRAM floor, but cost 1.7-2.1x T16's error at the
  same bits.

**4. Validate in SASS and ncu.** Count instructions per weight in the hot loop's SASS and compare with ncu pipe
utilization. If the count is under budget and the kernel is still slow, the limit is something else (loads in
flight, occupancy).

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash on the test machine is a batch-1 MoE decode where expert weights at ~1.5-2.5 bits per weight dominate the
bytes. Low-bit formats move the bottleneck from DRAM to integer decode, and the 3090's 64-lane integer pipes are only
2-3x faster than the weight stream needs at 2 bits, so a format's instruction count decides its speed. The CPU tier
is tighter: AVX2 has no cheap gather and the per-core RAM share is only ~6 GB/s. The method does not apply where
reuse is high (prefill, large batches), where tensor-core compute matters instead.

## Results

**T16 GPU kernel, redesigned from the budget** (6 experts, gate x6, K = 2, RTX 3090 at 285 W):

| Kernel | ALU ops/weight | FMA-heavy ops/weight | GEMV time | Limit |
|---|---:|---:|---:|---|
| v3: column-major tiles, lo/hi gather, per-tile 64-bit addressing | 2.85 | 1.6 | 39.4 us (ncu clock) | ALU 75% busy |
| v4: pair-packed dp4a, running pointer, one 16-byte x load per 8 rows | 1.66 | 1.72 | 29.5 us | load latency (long scoreboard), DRAM 60% |
| dsx IQ2_XXS tile (lookup codebook) | | | 42.5-42.7 us | |

nsys medians, interleaved, two rounds agreeing within 0.3 us: T16 v4 gate x6 29.3 / 29.5 / 34.7 us at K = 1.5 / 2 /
2.5 against IQ2_XXS 42.5, IQ1_S 41.0, IQ2_XS 50.2, IQ2_S 51.7 us. The model predicted v3's ALU binding (39 us at 75%
ALU vs ~28 us predicted for a memory-bound kernel) and guided v4 to about half the ALU instructions per weight.
Before the redesign, Dev 3's first pass of the model put T16 in exllamav3's own tile layout at ~3.5 ALU ops per weight
(window shift + byte gather + index math), about 1.5x over the K = 2 budget, which is why that layout ran ~30% slower
than dsx's IQ tiles on the GPU (the DRAM floor for the same bytes at 936 GB/s was ~19 us). The same model then ranked
candidate formats (T16, LUT trellises such as QTIP HYB, small VQ, residual VQ, IQ types) by ops per weight against
their 2-bpw quality.

**Per-tier floors** (budget-102 section 7, ncu on the 5090 scaled to the 3090; T16 sm_86 and sm_120 SASS differ by
<= 5%):

| Kernel (tier) | warp-inst per byte | 3090 issue use at 880 GB/s | Reading |
|---|---:|---:|---|
| gemv_q8r (dense q/o, Q8_0, 8.5 bpw) | 0.297 (10.1 thread-inst per weight) | 46% | the one tier with headroom |
| gemv_f16 (engram, 16 bpw) | 0.109 | 17% | |
| gemv_fp8b32 (engram FP8) | 0.175 | 27% | |
| t16d_gemv_3 (GPU experts, K 1.5) | 0.66 (4.0 thread-inst per weight) | 102% | at the issue limit |
| t16d_gemv_4 (GPU experts, K 2) | 0.55 (4.4) | 84% | |

- GPU experts: b_min = 1.5-1.7 bpw, but the kernels then ran at only 22-43% of bandwidth on the 5090 (too few loads in
  flight), so fewer bits would gain nothing until that was fixed.
- CPU experts: T16 decode per P-core (2 threads) runs 29.0 / 27.1 / 23.1 G weights/s at K 1.5 / 2 / 2.5 against a RAM
  share of 32.3 / 24.2 / 19.4; K 1.5 is compute-bound, balance at ~1.7 bpw, 12-19% spare compute at K 2-2.5. The UD
  IQ1/IQ2 codebook mix measured 4.8 GB/s per core, slower than T16.
- Dense q_b/o_b (8.0 ms of the critical path): room down to ~1.7 bpw with a trellis, ~2.3-3 bpw with a 4-bit LUT
  scalar, ~3.9 bpw at gemv_q8r's own instruction density. Predicted (lever 11, not built at the pause): 4.5 bpw saves
  ~3.8 ms/token (37.3 -> 43.5 tok/s, +16%); a 3 bpw trellis ~5.1 ms (~46 tok/s, +23%). Kill line: decode eval KL up
  more than 0.005, or the GEMV under 700 GB/s on the test machine.

**AMD MI325X, the same reasoning from counters** (rocprofv3 on the single-session expert gate/up launch, 2026-10-23):
the launch moved 61.4 MB in 38.9 us (1.58 TB/s). SQ_INSTS_VALU 7.37 M per launch = 2,133 per wave over 640 weights per
lane = 3.3 VALU instructions per weight (3-bit unpack, FP8 MFMA operand prep, 16-column scale flush). At 4 cycles per
wave64 VALU instruction on 1,216 SIMDs that is 11.5 us of pure ALU time, exactly the time 57.6 MB takes at 5 TB/s.
MemUnitStalled ~0 and ~2.2 waves resident per CU: the launch is set by per-wave ALU latency at low residency and by
the ALU floor at full residency. A prefetch-depth sweep (4/6/8) was flat, confirming bytes in flight were not the
limit. Proposed, not built: one dwordx3 load per lane, a bit-plane repack so one shift + one and_or yields each
byte group, and a scale flush per 2 units, from 3.3 to ~2.0 VALU per weight, predicted gate/up 39 -> ~15-20 us and
+10-12% decode; kill if a standalone tile does not reach 3 TB/s. The runner also found field unpacking cannot go
much below ~1.5 instructions per weight with VALU bit ops and that MXFP4 is no cheaper (162 vs 171 VALU per 64
weights, with 30% more bytes), so no format change passed the budget rule there.

## Tradeoffs and pitfalls

- Clocks move the budget. The 3090 ran ~1.74 GHz at 285 W but ~1.395 GHz under ncu, and power-cap changes mid-session
  change every rate. Benchmark at a fixed, recorded power limit with pauses; quote which clock a number used.
- Fractional bit rates have smaller budgets (1.6 ops per weight at K = 1.5 vs 2.2 at K = 2).
- Under budget is necessary, not sufficient. T16 v4 met the instruction budget and still reached only DRAM 60%
  (long-scoreboard stalls); the next limit was loads in flight and occupancy (see Little's-law work).
- Instruction counts differ between architectures for some kernels (gemv_q8r's sm_86 SASS is 1.56x larger than
  sm_120's), so scaling 5090 ncu counts to the 3090 is uncertain for those; measure on the target when possible.
- Lookup tables in shared memory look cheap by instruction count but run at a quarter rate because of bank
  conflicts; count them as 4 ALU ops.
- Low-occupancy kernels can look ALU-bound per wave even when the ALU floor is far below the time (MI325X: 11.5 us
  floor vs 38.9 us measured); combine the count with residency.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Roofline](<https://doi.org/10.1145/1498765.1498785>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<../quant-weights/codebook-screening-gaussian-rd-bound.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<../quant-weights/low-bit-format-survey-batch1-gemv.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [Dense attention projections below Q8 (6-bit planes, Q6, planned 3-4.5 bpw)](<../quant-weights/dense-projection-sub-q8-quant.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)

<!-- END GENERATED REFERENCES -->
