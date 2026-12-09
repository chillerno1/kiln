---
id: cpu-trellis-decode-port-limit-analysis
name: Vector-port uop counting to set the CPU trellis-decode floor
category: cpu-kernels
secondary_categories:
  - methodology
  - low-level-gpu
summary: Count the vector uops a trellis decode needs per 8 weights on Alder Lake's two vector ports
  (vpsrlvd 1 + vpmulld 2 + vpdpbusd 1 = 4 uops, so at most 4 weights per cycle per core), build a
  minimal kernel that reaches that bound, and use the gap to decide whether a format can ever be
  fast on this CPU before writing a real decoder.
hardware:
  - i7-12700K (8 P-cores at ~4.9 GHz + 4 E-cores, AVX2 + AVX-VNNI)
  - 128 GB DDR4
hardware_features:
  - vector ports 0 and 1 on Golden Cove P-cores
  - AVX-VNNI vpdpbusd
  - vpmulld (2 uops)
  - vpmullw (1 uop)
  - vpsrlvd
  - perf annotate
  - objdump static instruction counts
model_features:
  - MoE routed experts computed on the CPU from RAM (6 experts per call, gate/up 2304 x 5120, down
    5120 x 2304)
  - EXL3 mul1 bitshift-trellis codebook
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - t16-trellis-avx-vnni-fused-decode-gemv
  - t16-trellis-codebook
  - synthetic-floor-kernel-trellis-decode
  - per-weight-instruction-budget
  - achievable-rate-reference-microbenchmarks
  - exl3-qtip-trellis-quant
  - avx2-exact-vpdpbusd-emulation-t16
projects:
  - project: dsx
    status: experimental
    date: 2026-10-21
    result: "6-expert single-token call, K=2: exllamav3 AVX2 2.07 ms (12 G weights/s per P-core, 2.5
      weights/cycle); minimal mul1 VNNI kernel 1.51 ms (best 1.41, 17.6 G/s, 3.6 weights/cycle)
      against a 1.35 ms port bound; motivated the T16 codebook (39 G/s, 1.24 ms, RAM-bound)"
lineage:
  origin: Original analysis in dsx (2026-10-21), prompted by the project team asking from first
    principles whether a custom kernel could make EXL3 fast on the test machine's CPU. Port and uop
    figures were measured locally with bench/cpu_isa.c; uops.info was consulted later for Alder
    Lake-P entries.
  credit:
    - the project team / dsx agent session (analysis)
    - turboderp (ExLlamaV3 CPU kernel measured as the baseline)
    - uops.info (instruction tables)
  confidence: high
  source_urls:
    - https://github.com/turboderp-org/exllamav3
    - https://uops.info/html-instr/VPDPBUSD_VEX_YMM_YMM_YMM.html
    - https://uops.info/html-instr/VPMULLD_YMM_YMM_YMM.html
    - https://uops.info/html-instr/VPMULLW_YMM_YMM_YMM.html
---

## What it does

Before writing a CPU decoder for a weight format, compute the fastest that format's decode can possibly run on the
target core, then write the smallest kernel that does exactly that work and see how close it gets. If the floor is
already no better than what you have, no amount of kernel work will help, and the format itself has to change.

dsx used this on 2026-10-21 to decide whether EXL3's trellis experts (QTIP-style bitshift trellis with the "mul1"
codebook) could beat the Unsloth IQ experts it was running on the CPU of the test machine desktop. The answer was no, and
the reason (the 32-bit multiply costs half of the port budget) led directly to the T16 codebook.

## How it works

**1. Find where the existing kernel spends cycles.** `perf annotate` of exllamav3's hot AVX2 function
(`avx2_swz2<2, 4>`) showed time spread evenly across an unrolled loop, so a static census with `objdump` followed.
Per 8 weights (one `vpmulld`) it issued about 17 vector instructions: 2 for the multiply, 1 `vpmaddubsw`, 4
`vpmaddwd`, 4 `vpaddd`, 4 to shift and mask out bit windows, about 2 broadcasts, plus about 4 stack loads/stores
(spills) and about 2 branches on the token count. At runtime that was about 10 vector uops per 8 weights. The kernel
spent more on unpacking, accumulation and housekeeping than on decode.

**2. Count the irreducible work per 8 weights.** A mul1 decode of one 32-bit lane per weight needs:

| Step | Instruction | Port 0/1 uops |
|---|---|---:|
| cut eight 16-bit windows from the stream | `vpsrlvd` (+ `vpand`, which can go to port 5) | 1 |
| codebook multiply | `vpmulld` by the mul1 constant | 2 |
| dot with activations (4 product bytes x activation replicated 4x) | `vpdpbusd` | 1 |

Four uops on two ports is 2 cycles per 8 weights, a ceiling of 4 weights per cycle per core. With 8 P-cores at about
4.9 GHz that gives a floor of about 1.35 ms for a 6-expert, single-token call (gate/up 2304 x 5120 and down
5120 x 2304, K=2). The E-cores add maybe 10%: measured `vpdpbusd` and `vpmullw` throughput on an E-core is 0.5 per
clock against 1.6 on a P-core.

**3. Build the minimal kernel.** `bench/trellis_floor.c`: broadcast-load one u32 of the packed stream, `vpsrlvd` +
`vpand` to cut the windows, `vpmulld` by the constant, `vpdpbusd` against activations replicated 4x, 4 rows at a time
for instruction-level parallelism, on synthetic data with the real sizes and a pool of experts larger than the
caches. The layout is simplified (one u32 per 8 weights at K=2), so it measures cost, not format compatibility.

**4. Compare.** The minimal kernel reached 3.6 weights per cycle, within 10% of the bound, so nothing was left to
remove. A real EXL3 decoder adds tile permutations, scales, the activation rotation and a correction term, which
puts it at 1.5-1.6 ms: 5-10% slower than the IQ experts' 1.45 ms, not faster.

**5. Change the function, not the kernel.** The bound says the 32-bit multiply is half the budget. A 16-bit
multiply (`vpmullw`) is 1 uop for 16 weights, so a codebook built on it roughly halves decode cost. That became T16:
state x 0x3A2F mod 2^16, value = sum of the product's two bytes, which reached 39 G weights/s per P-core and 1.24 ms
per call, RAM-bound (see [t16-trellis-avx-vnni-fused-decode-gemv](<./t16-trellis-avx-vnni-fused-decode-gemv.md>) and [t16-trellis-codebook](<../quant-weights/t16-trellis-codebook.md>)).

## Why it fits the hardware and the model

On Golden Cove P-cores, 256-bit integer multiplies and `vpdpbusd` issue only on vector ports 0 and 1, while
shuffles and simple logic can also use port 5 (dsx measured `vpshufb` at 2 per clock and `vpaddd` / `vpand` at 3).
When a decode is ALU-bound, counting port-0/1 uops per weight gives a hard, honest floor. It also needs the memory
budget for comparison: at 43 GB/s and K=2 the CPU must decode about 4.5 weights per P-core clock to keep up with RAM
(6 at K=1.5). mul1's 4 per clock is under that budget even before real-decoder overhead, so EXL3 experts on this CPU
would always be compute-bound.

The method transfers to any SIMD decode: pick the ports, count uops per weight from measured per-instruction
throughput, compare with bytes per weight times RAM bandwidth.

## Results

K=2, 6 experts, single token, whole CPU (i7-12700K):

| Kernel | Weights per cycle, one P-core | G weights/s per P-core | Time per call |
|---|---:|---:|---:|
| exllamav3 AVX2 kernel | 2.5 | 12 | 2.07 ms |
| minimal mul1 VNNI kernel, 1 row at a time | 3.1 | | 1.56 ms |
| minimal mul1 VNNI kernel, 4 rows at a time | 3.6 | 17.6 | 1.51 ms (best 1.41) |
| Unsloth UD-IQ1_M experts, dsx kernels | | | 1.45 ms |
| port bound for mul1 | 4.0 | | ~1.35 ms |
| T16, AVX-VNNI kernel (later) | | 39 | 1.24 ms (43 GB/s, RAM-bound) |

## Tradeoffs and pitfalls

- A synthetic floor kernel measures cost, not compatibility. Its layout is simplified, so the real decoder will be
  slower; budget the extra work (permutations, scales, rotations) explicitly, as dsx did (1.5-1.6 ms estimate).
- Static instruction counts include paths a single token never runs (exllamav3's multi-token branches); confirm with
  runtime uop counts.
- Measure per-instruction throughput on the actual core (`bench/cpu_isa.c`, calibrated with a dependent add chain)
  rather than trusting tables alone; dsx's measured P-core rates were vpshufb 2, vpsrlvd 2, vpmullw 1.6, vpdpbusd 1.6,
  vpmulld 0.74, vpgatherdd (8 dwords) 0.17 per clock.
- The floor answers speed only. Whether a cheaper codebook keeps quality is a separate question; dsx measured T16's
  MSE at 0.0665 vs mul1's 0.0640 on Gaussian data (about 0.03 bits per weight) before committing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [VPDPBUSD_VEX (YMM, YMM, YMM)](<https://uops.info/html-instr/VPDPBUSD_VEX_YMM_YMM_YMM.html>)
- [VPMULLD (YMM, YMM, YMM)](<https://uops.info/html-instr/VPMULLD_YMM_YMM_YMM.html>)
- [VPMULLW (YMM, YMM, YMM)](<https://uops.info/html-instr/VPMULLW_YMM_YMM_YMM.html>)

## Related techniques

- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<../methodology/achievable-rate-reference-microbenchmarks.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<./avx2-exact-vpdpbusd-emulation-t16.md>)

<!-- END GENERATED REFERENCES -->
