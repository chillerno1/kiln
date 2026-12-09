---
id: synthetic-floor-kernel-trellis-decode
name: Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI
category: methodology
secondary_categories:
  - cpu-kernels
  - quant-weights
summary: Write a stripped CPU kernel that does exactly the decode arithmetic per 8 weights of a
  bitshift-trellis expert GEMV (broadcast load, vpsrlvd + vpand windows, vpmulld by the codebook
  constant, vpdpbusd), on synthetic data at the model's real expert shapes, to learn the instruction
  floor and whether decode can keep up with DRAM before writing a production kernel or choosing a
  codebook.
hardware:
  - i7-12700K (8 P-cores + 4 E-cores, AVX-VNNI)
  - 128 GB DDR4-3200
hardware_features:
  - AVX-VNNI vpdpbusd
  - AVX2 variable shifts vpsrlvd
  - vpmulld
  - vpmullw
  - vpshufb
  - OpenMP
model_features:
  - MoE experts executed on the CPU
  - 6 routed experts per token
  - gate/up 2304x5120 and down 5120x2304
models:
  - DeepSeek-V4.1-Flash (expert shapes)
bottleneck: compute
related:
  - t16-trellis-avx-vnni-fused-decode-gemv
  - cpu-trellis-decode-port-limit-analysis
  - exl3-qtip-trellis-quant
  - trellis-int8-dot-product-gemv
  - trellis-tile-position-order-for-gemv
  - avx2-exact-vpdpbusd-emulation-t16
  - achievable-rate-reference-microbenchmarks
  - lab-to-engine-transfer-pitfalls
  - funnelshift-trellis-state-extract
projects:
  - project: dsx
    status: experimental
    date: 2026-10-21
    result: "per 6-expert call at 2 bits/weight: mul1 32-bit lanes 1.51 ms (17.6 G weights/s per P-core,
      port-bound); 16-bit-lane T16 variant 1.24 ms (39 G weights/s per P-core, RAM-bound at 43
      GB/s); exllamav3's own AVX2 kernel 2.07 ms; dsx's UD-IQ1_M experts 1.45 ms"
lineage:
  origin: The floor kernel is original to the project's dsx sessions; the mul1 bitshift trellis it
    measures is from QTIP (Tseng et al., Cornell RelaxML) as implemented in turboderp's exllamav3
    (EXL3)
  credit:
    - the project team
    - dsx Claude session (deepseek-quant)
    - Albert Tseng et al. (QTIP)
    - turboderp (exllamav3)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip.git
    - https://github.com/turboderp-org/exllamav3
---

## What it does

dsx runs most of DeepSeek-V4.1-Flash's routed experts on the i7-12700K of the 2x RTX 3090 desktop, where a token
reads about 6 experts per layer from DDR4. EXL3/QTIP trellis codes give better quality per bit than the
Unsloth IQ mixes dsx used, but each weight must be decoded from a bit stream with an integer multiply, and it was not
known whether that decode could run at RAM speed on Alder Lake. `trellis_floor.c` answers it without writing a real
kernel: it performs exactly the per-weight decode arithmetic on synthetic data of the real sizes, with a simplified
bit layout, and reports ms per 6-expert call, GB/s and G weights/s.

## How it works

**Data.** Synthetic experts of the real shapes: gate and up [2304 x 5120], down [5120 x 2304], K = 2 or 3 bits per
weight, a pool of E experts (default 64) larger than the caches. Each call draws 6 experts at random and runs gate +
up rows, then down rows, under OpenMP (static, or dynamic scheduling with chunk 1 after a fix). Best and average
over calls after 20 warm-up calls.

**mul1 decode per 8 weights (K = 2).** Broadcast-load one u32 of the packed stream; `vpsrlvd` by (0, 2, ..., 14)
and `vpand 0xFFFF` cut eight 16-bit trellis states K bits apart; `vpmulld` by the mul1 constant (any odd 32-bit
constant, since cost is what is measured); `vpdpbusd` (AVX-VNNI) of the product's four bytes against the weight's int8
activation replicated 4x. Two accumulators alternate for ILP. K = 3 loads 8 bytes and builds the window set from two
halves.

```c
__m256i st = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(s[wi]), shK), lo16);
__m256i pr = _mm256_mullo_epi32(st, mul);                      // mul1 codebook
acc = _mm256_dpbusd_avx_epi32(acc, pr, act4);                  // sum of the 4 product bytes x act
```

**4-row variant (`gemv4`).** Each activation load feeds four rows' decodes, so more independent multiplies are in
flight.

**16-bit-lane variant (`gemv16`, "mul16", later T16).** One 32-byte load plus two `vpshufb` build 16-bit windows from
byte pairs; per weight class r = 0..3 one `(lo >> 2r) | (hi << 16-2r)`, one `vpmullw` by a 16-bit constant (0x3A2F),
one `vpdpbusd` of the product's two bytes against activations replicated 2x. 64 weights per load, half-width
multiplies.

## Why it fits the hardware and the model

Alder Lake P-cores have AVX-VNNI (`vpdpbusd` on 256-bit vectors) but not AVX-512, and `vpmulld` is slow (two uops on
ports 0/1), as are variable shifts, so a 32-bit-lane trellis decode competes for the same two ports as the dot
product. The DeepSeek expert shapes and 6 experts per call make the working set far larger than L3, so the question
is simply whether instructions per weight stay below the rate DRAM delivers weights (about 42-43 GB/s at 2 bits per
weight on this box).

## Results

Single token, 6 experts per call, pool of 64 experts in RAM, i7-12700K:

| Kernel | One P-core | Whole CPU per call | Limit |
|---|---:|---:|---|
| exllamav3 AVX2 (EXL3 K2), `exl3bench.py` | 12 G weights/s | 2.07 ms | vector ports 0/1 (+ maddubs/madd, spills) |
| mul1, minimal AVX-VNNI, 4 rows at a time | 17.6 G weights/s | 1.51 ms | ports 0/1: srlv + 2x pmulld + vpdpbusd per 8 weights |
| dsx today, Unsloth UD-IQ1_M experts | | 1.45 ms | table lookups + RAM |
| T16 (16-bit lanes), AVX-VNNI | 39 G weights/s | 1.24 ms (43 GB/s) | RAM bandwidth; six of eight P-cores saturate RAM |

The floor showed that EXL3's 32-bit mul1 decode is port-bound and would make CPU experts slower than the IQ mix
(1.51 vs 1.45 ms), while a 16-bit multiply with a 2-byte sum reaches RAM speed. Together with the codebook MSE study
in the same commit (EXL3 mul1 0.0640, 16-bit multiply + 2-byte sum 0.0665-0.0669, rate-distortion bound 0.0625 at 2
bits per weight), that became dsx's T16 codebook and, later, the AVX-VNNI T16 CPU GEMV used in qfnx.

## Tradeoffs and pitfalls

- **The floor is for a simplified layout.** One bit stream per output row, no Hadamard. On exllamav3's real layout
  (16x16 tiles with circular bitstreams, both Hadamards and suh/svh), T16 measured 1.69-1.75 ms on 14 threads, a tie
  with UD's 1.72-1.75 ms in the same session, not 1.24 ms; the GPU kernel was about 30% slower than UD for the same
  reason (tile index math and a 64-bit funnel shift per 8 positions vs about 3.7 instructions per weight in row
  layout). The verdict was to have the quantizer emit a row-friendly layout (1 x 256 strips along the output
  dimension) instead of adopting exllamav3's tiles. Measure the floor on the layout you will actually ship.
- It measures cost, not compatibility: the bit layout and constant are not EXL3-exact, so outputs are checksums only.
- Thread placement matters on a hybrid CPU: runs swept `OMP_PLACES=cores` vs `threads`, 8-20 threads, static vs
  dynamic scheduling, and an explicit P-core + E-core place list; the dynamic schedule chunk was changed from 64 to 1.
- The first real-layout CPU version (scalar windows, `vpmulld`, tiles 9 KB apart) took 3.2-3.6 ms, and a staging
  buffer that failed store forwarding cost another 1.6x: the floor tells you what is possible, not what a first
  implementation gets.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Column-major position order inside 16x16 trellis tiles](<../quant-weights/trellis-tile-position-order-for-gemv.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<../cpu-kernels/avx2-exact-vpdpbusd-emulation-t16.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Trellis state extraction with one 32-bit funnel shift](<../quant-weights/funnelshift-trellis-state-extract.md>)

<!-- END GENERATED REFERENCES -->
