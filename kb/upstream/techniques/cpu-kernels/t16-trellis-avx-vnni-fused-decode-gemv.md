---
id: t16-trellis-avx-vnni-fused-decode-gemv
name: T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd
category: cpu-kernels
secondary_categories:
  - quant-weights
  - gemm-gemv
summary: "Run T16 trellis-coded experts on the CPU without ever materializing weights: cut 16-bit
  trellis states from the stored bitstream with byte-aligned loads, vpshufb and shifts, multiply 16
  of them at once by the codebook constant 0x3A2F with one vpmullw, and feed the product's two bytes
  straight into vpdpbusd against duplicated int8 activations (two windows per 32-bit lane), because
  each weight's value is an affine function of its product's byte sum; the kernel reads at RAM speed
  on an i7-12700K."
hardware:
  - i7-12700K AVX2 + AVX-VNNI (8 P + 4 E cores) + 128 GB DDR4-3200 (the test machine, ~42.4 GB/s)
  - i7-13700 (DDR5)
  - AVX-512 VNNI CPUs (same kernel family)
  - AVX2-only CPUs via a separate exact path
hardware_features:
  - AVX-VNNI vpdpbusd
  - vpmullw (16 weights per uop)
  - vpshufb
  - vpblendw
  - vpsrlvd
  - packus
  - vector ports 0/1
  - 16-byte unaligned loads
model_features:
  - "T16 codebook: 16-bit trellis state x 0x3A2F mod 2^16, value = C_B x (lo + hi) - 2.4375"
  - Hadamard-128 rotated near-Gaussian expert weights with suh / svh sign-scale vectors
  - "MoE: DeepSeek-V4.1 384 experts top-6, gate/up 2304 x 5120, down 5120 x 2304; Qwen3.8-Flash-Next
    512 experts top-10"
  - 22-26% (dsx) or ~5% (qfnx) of expert picks run on the CPU from a RAM arena
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - t16-trellis-codebook
  - cpu-trellis-decode-port-limit-analysis
  - avx2-exact-vpdpbusd-emulation-t16
  - multi-token-cpu-gemv-weight-decode-reuse
  - barrier-free-small-cpu-expert-schedule
  - trellis-int8-dot-product-gemv
  - exl3-qtip-trellis-quant
  - trellis-tile-position-order-for-gemv
  - funnelshift-trellis-state-extract
  - hadamard-128-expert-rotation
  - coarse-block-int8-activation-quant
  - patch-exllamav3-quantizer-new-trellis
  - synthetic-floor-kernel-trellis-decode
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "v6, 14 threads, ms per 6-expert single-token call: K1.5 1.55, K2 1.57 (33.7 GB/s), K2.5
      1.78 (37.1 GB/s) vs Unsloth UD-IQ1_M mix 1.73 ms (28.6 GB/s); exact against the scalar decode"
  - project: dsx
    status: default
    date: 2026-10-22
    result: "the test machine, 14 threads, 6-expert call: T16 1.5/1.5/2 1.21 ms, 2/2/2.5 1.46 ms vs
      UD-IQ1_M-like mix 1.83 ms; 37-39 GB/s, near RAM bandwidth; ~30% fewer port 0/1 ops"
  - project: dsx
    status: superseded
    date: 2026-10-21
    result: "39 G weights/s per P-core, 1.24 ms per 6-expert call (43 GB/s, RAM-bound): the speed target
      the real layout later approached"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "2 cold experts per layer: 120-135 us locally (8 P-cores, ~40 GB/s), 180-205 us on the test
      machine (~26 GB/s with q38x running); integer-exact vs scalar reference for k2 = 4..13;
      full-expert error vs f32 ~1.3% relative L2 (VNNI), 2.3% (AVX2 fallback)"
lineage:
  origin: "The trellis format is QTIP's bitshift trellis (Tseng et al., Cornell RelaxML) as
    implemented in turboderp's ExLlamaV3 (EXL3, whose quantizer dsx patches). The 16-bit multiply
    codebook and the byte-sum fusion into vpdpbusd are original to dsx: DSX Dev 3 picked them on
    2026-10-21 from measured per-port instruction throughput on the test machine's i7-12700K. qfnx
    ported dsx's kernel design for Qwen3.8-Flash-Next."
  credit:
    - Albert Tseng et al., Cornell RelaxML (QTIP)
    - turboderp (ExLlamaV3 / EXL3)
    - the project team / DSX Dev 3 (T16 codebook, CPU kernel v1-v6)
    - the project team / dsx agents (two windows per lane)
    - qfnx Claude engine agent (port)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/turboderp-org/exllamav3
    - https://uops.info/html-instr/VPDPBUSD_VEX_YMM_YMM_YMM.html
    - https://uops.info/html-instr/VPMULLW_YMM_YMM_YMM.html
---

## What it does

dsx keeps 22-26% of DeepSeek-V4.1's routed expert picks on the CPU, computed in place from a ~110 GB RAM arena. At
43 GB/s of RAM bandwidth and about 2 bits per weight, the CPU must decode roughly 4.5 weights per P-core clock just to
keep up with memory (6 at 1.5 bits). EXL3's trellis format with its "mul1" codebook cannot get there on an
i7-12700K: its 32-bit multiply alone takes half of the vector-port budget (see
[cpu-trellis-decode-port-limit-analysis](<./cpu-trellis-decode-port-limit-analysis.md>)).

T16 is a trellis format whose decode function was chosen for this CPU, and this kernel is its GEMV. It never
produces weight values. The codebook multiply's output bytes go straight into the integer dot product, so
dequantization and multiply-accumulate are the same instruction, and the kernel runs at RAM bandwidth.

## How it works

**The algebra.** A T16 weight comes from a 16-bit trellis state `s` (a window of the bitstream). Compute
`p = s x 0x3A2F mod 2^16`, split into bytes `lo` and `hi`, and let `b = lo + hi`. The weight is affine in `b`:

```
w = C_B * b - C_0        C_B = 0.009567260742 (= 1254 / 131072), C_0 = 2.4375
```

(the reference decode is `fp16(fma(1024 + b, 0x20e6, 0xca1e))`, equal to the linear form within 2^-10, so the kernel
uses the linear form). A dot product with int8 activations `q` then splits into an exact integer part and one offset
term per group:

```
sum_w w_w q_w = C_B * sum_w (lo_w + hi_w) q_w  -  C_0 * sum_w q_w
```

`vpdpbusd` computes `sum of u8 x s8` over 4 bytes per 32-bit lane. Lay the product bytes out as `[lo hi]` and the
activation as `[q q]` and one `vpdpbusd` accumulates `b x q`. The `-C_0 x sum(q)` term is the same for every output
of the group, so it is applied once per group, not per weight.

**Activation prep (`prep`).** `x * suh` (the input sign/scale vector), Hadamard per 128, int8 with round half to even
and `d = amax / 127` per 256 inputs (qfnx: per 128), plus the integer sum of codes per group. dsx stores the codes as
pair words `x4[i/2] = [q_i, q_i, q_i+1, q_i+1]`; qfnx stores them duplicated `[x0,x0,...,x7,x7]` per 16-input tile
row (64 bytes per tile row).

**Stored layout.** 16x16 tiles, tile `(kb, nb)` at `nb x (K/16) + kb` (tiles by column), each tile `16 x k2` bytes
(`k2 / 2` bits per weight; K = 1.5, 2, 2.5 bits use k2 = 3, 4, 5). Stream position `t` of a tile is output `t / 16`,
input `t % 16`. dsx byte-swaps tile words once at load so each tile is its big-endian bitstream in memory.

**Inner loop (dsx v6 plus lane pairing).** Per 4 tile columns:

1. One or two 16-byte loads and one `vpshufb` build each column's 64-bit big-endian view (the views end at byte
   `3c + 3`, `4c + 4` or `5c + 5` for k2 = 3, 4, 5; masks fixed per K).
2. Shifts cut 16 windows (the 16-bit states) from the view.
3. `vpblendw` packs window `j` into the low half and window `j + 1` into the high half of each 32-bit lane.
4. One `vpmullw` by 0x3A2F covers 16 windows (1 uop); one `vpdpbusd` per pair of windows against `[q q q' q']`
   accumulates `q_j b_j + q_j+1 b_j+1`.
5. Accumulators are kept per tile position and folded into the 16 output columns at the end of a tile column; then
   per group `C_B x acc - C_0 x sum(q)`, times the activation and weight scales.

`post` applies the output Hadamard and `svh`. The kernel is exact against a scalar decode with exllamav3's indexing.

**qfnx's version.** Per output column `c`, the 16 states of a tile live in bytes `[c x k2 - 2, c x k2 + k2)`, so one
16-byte load serves k2 up to 14 (`c = 0` wraps to the tile end). Two outputs share a ymm (one per 128-bit lane);
four `pshufb` build 24-bit big-endian windows, `vpsrlvd` aligns them, `packus` gives 8 u16 states per lane, then
`vpmullw` and `vpdpbusd` against duplicated activations as above. One call handles up to 8 tokens with a single weight
decode. An AVX2 fallback uses activations limited to +-63 so `vpmaddubsw` cannot saturate.

## Why it fits the hardware and the model

On a Golden Cove P-core, `vpmullw` is 1 uop for 16 lanes and `vpdpbusd` 1 uop, both on ports 0/1 (measured 1.6 per
clock each), while EXL3's `vpmulld` is 2 uops for 8 lanes (0.74 per clock). Choosing a 16-bit multiply and a 2-byte
sum halves the multiply cost and halves the bytes `vpdpbusd` must sum per weight, so two weights fit in one 32-bit
lane. Shuffles (`vpshufb`) run on other ports. The result is about 4.3-5.1 weights per P-core clock against mul1's
2.4-2.9 on one core after lane pairing (v6 before pairing: ~3.6 weights per clock at K 1.5 / 2 against a modeled 4;
K 2.5 was memory-bound).

The quality cost is small. On Viterbi-quantized Gaussian tiles at 2 bits, T16's MSE is 0.0665 against mul1's 0.0640
(rate-distortion bound 0.0625), worth about 0.03 bits per weight; the constant matters (0xD12D gave 0.0708). The
Hadamard rotation makes expert weights near-Gaussian, which is what a trellis codebook assumes. E-cores add little:
`vpmullw` and `vpdpbusd` run at 0.5 per clock there.

## Results

Kernel history on the i7-12700K (the test machine), 6 experts per single-token call, 14 threads unless noted:

| Version | Layout and loop | ms per call | Weight GB/s |
|---|---|---:|---:|
| exllamav3 AVX2 (EXL3 K2), whole CPU | EXL3 | 2.07 | |
| mul1 minimal VNNI kernel | simplified row layout | 1.51 | |
| T16 row layout, no Hadamard | one 32-byte load, two vpshufb, per class shift + vpmullw + vpdpbusd | 1.24 | 43 (RAM-bound) |
| T16 first tile version | scalar windows, vpmulld, tiles 9 KB apart | 3.2-3.6 | |
| T16 v3, K2 (exllamav3 tile layout) | one vpshufb builds 8 big-endian 24-bit windows per 32 weights; 0.66 instructions per weight | 1.69-1.75 | 31 |
| T16 v5, any K | one tile column per lane, views built lane by lane | 2.6 | |
| T16 v6, K1.5 / K2 / K2.5 | byte-aligned loads + vpshufb per 4 columns | 1.55 / 1.57 / 1.78 | 25.7 / 33.7 / 37.1 |
| T16 v6 + two windows per lane, 1.5/1.5/2 mix | vpblendw pairs | 1.21 | 37-39 |
| same, 2/2/2.5 mix | | 1.46 | |
| Unsloth UD-IQ1_M mix, dsx IQ kernels | ggml i-quants | 1.73 (v6 session), 1.83 (pairing session) | 28.6 |

The row layout result (39 G weights/s per P-core) set the target; the real tile layout reached it once column views
came from byte-aligned loads and two windows shared a lane. With 1-expert calls on the test machine the kernel reads about 36 of
the 42.4 GB/s ceiling.

qfnx (Qwen3.8-Flash-Next, 2 cold experts per layer): 120-135 us locally on 8 P-cores (~40 GB/s), 180-205 us on the test machine
(~26 GB/s while q38x shared the machine). Integer-exact against a scalar reference for k2 = 4-13; whole-expert error
against an f32 reference ~1.3% relative L2 with VNNI and 2.3% with the AVX2 fallback (the int8 activations dominate).

## Tradeoffs and pitfalls

- A staging buffer that failed store-to-load forwarding cost 1.6x in an early version. Build views in registers
  from loads; do not write and immediately re-read narrow pieces.
- v5 built each column's 64-bit view with scalar moves and inserts lane by lane: exact but 2.6 ms, because that cost
  as much as the modeled window math. Read the assembly when a kernel misses its port model.
- Tiles 9 KB apart (row-major tile order) hurt the first version; store tiles by column so a task streams through
  contiguous memory.
- Needs AVX-VNNI for full speed. AVX2-only CPUs need an exact emulation of `vpdpbusd`
  ([avx2-exact-vpdpbusd-emulation-t16](<./avx2-exact-vpdpbusd-emulation-t16.md>)); naive `vpmaddubsw` saturates.
- One thread per physical P-core was 1-2% slower than 14 threads on 7 P-cores with hyperthreads in dsx.
- int8 activations make the CPU tier's numerics differ from GPU tiers (qfnx); speculative decoding with exact
  verification then needs static expert placement.
- T16 needs its own quant: dsx patched exllamav3's quantizer for the new codebook and tile order; it cannot run
  existing EXL3 files.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [VPDPBUSD_VEX (YMM, YMM, YMM)](<https://uops.info/html-instr/VPDPBUSD_VEX_YMM_YMM_YMM.html>)
- [VPMULLW (YMM, YMM, YMM)](<https://uops.info/html-instr/VPMULLW_YMM_YMM_YMM.html>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<./cpu-trellis-decode-port-limit-analysis.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<./avx2-exact-vpdpbusd-emulation-t16.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Column-major position order inside 16x16 trellis tiles](<../quant-weights/trellis-tile-position-order-for-gemv.md>)
- [Trellis state extraction with one 32-bit funnel shift](<../quant-weights/funnelshift-trellis-state-extract.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)

<!-- END GENERATED REFERENCES -->
