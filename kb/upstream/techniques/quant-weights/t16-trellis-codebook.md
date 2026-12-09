---
id: t16-trellis-codebook
name: T16 16-bit-multiply bitshift-trellis codebook
category: quant-weights
secondary_categories:
  - cpu-kernels
  - gemm-gemv
  - quant-calibration
summary: An EXL3/QTIP-style bitshift trellis whose state-to-weight function is one 16-bit multiply
  by 0x3A2F plus a sum of the product's two bytes, so dequantization fuses into vpdpbusd on AVX-VNNI
  CPUs and into dp4a on GPUs at 1.5, 2 and 2.5 bits per weight.
hardware:
  - i7-12700K (Alder Lake, AVX2 + AVX-VNNI, no AVX-512)
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - AVX-VNNI vpdpbusd
  - vpmullw 16-bit multiply
  - vpshufb
  - vpblendw
  - dp4a
  - IMAD
  - PRMT byte permute
  - SHF funnel shift
model_features:
  - MoE 384 routed experts per layer with 6 active
  - expert matrices 2304x5120 and 5120x2304
  - Hadamard-rotated near-Gaussian expert weights
  - CPU-resident cold experts
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - exl3-qtip-trellis-quant
  - trellis-tile-position-order-for-gemv
  - t16-trellis-avx-vnni-fused-decode-gemv
  - cpu-trellis-decode-port-limit-analysis
  - codebook-screening-gaussian-rd-bound
  - patch-exllamav3-quantizer-new-trellis
  - ik-llama-kt-trellis-types
  - trellis-int8-dot-product-gemv
  - funnelshift-trellis-state-extract
  - avx2-exact-vpdpbusd-emulation-t16
  - hadamard-128-expert-rotation
  - hessian-damping-ldlq-calibration-transfer
  - mse-shrinkage-output-gain-correction
  - fast-fractional-k-trellis-viterbi-kernel
  - gguf-container-custom-types-single-file
  - synthetic-floor-kernel-trellis-decode
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "141 GB model, KL 0.196 / top-1 80.9% / ppl 9.54 vs FP8 (dsx-ud at 142 GB: KL 0.272); CPU
      1.16-1.67 ms vs mul1 1.98-2.21 ms per 6-expert call on i7-12700K; GPU MoE step 122-136 us vs
      exllamav3 exl3_moe_coop 196-239 us on RTX 3090"
lineage:
  origin: QTIP's bitshift trellis (Tseng et al., Cornell RelaxML) as implemented in turboderp's
    exllamav3 (EXL3, mul1 codebook). The 16-bit multiplier with a two-byte sum, its constant 0x3A2F
    and the kernels are original to dsx, chosen by a codebook search (bench/cbsearch.c) against the
    measured instruction throughput of the i7-12700K. ik_llama.cpp's IQ*_KT trellis types had
    already used byte-sum trellis values for CPU speed.
  credit:
    - Albert Tseng et al. (QTIP)
    - turboderp (exllamav3)
    - ikawrakow (ik_llama.cpp KT types)
    - project contributors (DeepSeek Quant and DSX Dev 3 sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/ikawrakow/ik_llama.cpp/pull/529
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50
---

## What it does

T16 is the routed-expert weight format dsx ships for DeepSeek-V4.1-Flash-1017. It is a trellis code of the same kind
as EXL3 and QTIP: the weights are rotated by Hadamard blocks, cut into 16x16 tiles, and each tile is stored as one
bit stream whose overlapping 16-bit windows are the weights' "states". What changes is the function that turns a
state into a weight. EXL3's `mul1` codebook needs a 32-bit multiply and a four-byte sum per weight. T16 uses a 16-bit
multiply and a two-byte sum, which a desktop AVX-VNNI CPU executes about twice as cheaply and a GPU can pack two
weights into one `dp4a` lane.

The problem it solves is specific. The 544B routed-expert parameters had to fit about 140 GB at roughly 2 bits per
weight, with around 12,600 of the 15,360 experts living in host RAM and decoded by an i7-12700K (about 40 GB/s of
RAM bandwidth, no AVX-512; about a quarter of a token's expert picks land there), and the rest decoded by RTX
3090s. Lookup codebooks (llama.cpp IQ types, QuIP#'s E8P)
and EXL3's `mul1` were all compute-bound on those decoders. T16 gives up about 4% of codebook MSE against `mul1` to
make CPU decode RAM-bound.

## How it works

**Trellis storage (unchanged from EXL3).** Weights get a 128-wide Walsh-Hadamard rotation on input and output, which
makes them close to Gaussian. The forward is `y = svh * had128(had128(x * suh) @ W_inner)`, where `suh` and `svh`
are per-input and per-output signs times scales. `W_inner` is cut into 16x16 tiles, and each tile is a circular bit
stream of 256*K bits. Position t's state is the 16-bit window ending at bit (t+1)*K, wrapping for the first
positions, so neighbouring windows overlap by 16-K bits and each weight costs only K new bits. Half-integer K (1.5,
2.5) alternates floor(K) and floor(K)+1 bits per position. Because the windows overlap, the quantizer must pick the
whole stream at once: exllamav3's Viterbi search over 65,536 states, with LDLQ (GPTQ-style) error feedback using
each expert's input Hessian.

**The T16 value function.**

```
p = (state * 0x3A2F) mod 2^16
b = (p & 0xFF) + (p >> 8)                  # 0..510
w = fp16(fma(fp16(1024 + b), fp16 0x20e6, fp16 0xca1e))   # ~= (b - 255) / 104.51
```

That gives 511 possible fp16 values with an exactly triangular marginal, so an exact reconstruct is a 511-entry
table. EXL3's `mul1` is `p = state * 0x83DCD12D mod 2^32`, value `(sum of 4 bytes - 510) / 147.7`.

**Why the byte sum matters.** Because the value is a sum of bytes, the dot product with activations is exact
integer math: `sum_w f(s_w) x_w = (sum over bytes of p_w * x_w - 255 * sum x_w) / norm`. Dequantization and the
activation product fuse into one u8 x s8 dot instruction (`vpdpbusd` or `dp4a`) on int8 activations, with a
precomputed `-255 * sum(x)` correction that is the same for every output.

**CPU kernel (i7-12700K).** Per 64 weights: one 32-byte load, two `vpshufb` that build 16-bit windows from byte
pairs, then for each weight class r = 0..3 one `(lo >> 2r) | (hi << 16-2r)`, one `vpmullw` (16 weights per uop) and
one `vpdpbusd`. The shipped version (the tested revision) puts two windows in one 32-bit lane (window j low, j+1 high, via
`vpblendw`) and feeds pair-word activations `[q q q' q']`, so one `vpmullw` and one `vpdpbusd` cover a pair: about
30% fewer port-0/1 ops. `mul1` needs `vpmulld` (2 uops per 8 lanes) plus a mask and one `vpdpbusd` per weight. On
Alder Lake P-cores all vector multiplies and `vpdpbusd` share ports 0 and 1; the port model gives `mul1` about 0.61
p01 uops per weight (about 3.3 weights per clock) against about 0.33 for T16 (about 5.7), while RAM rate needs 4.6-6.1
weights per clock per core.

**GPU kernel (RTX 3090).** Activations are quantized to int8 with a scale per 256 and per-word sums for the -255
offset. Per 4 weights: 4 SHF (windows), 4 IMAD (times 0x3A2F), 4 PRMT (gather low and high bytes), 2 `dp4a`. The v4
kernel packs two consecutive rows' products as `[lo0 hi0 lo1 hi1]` with one PRMT and runs `dp4a` against
`[x_k x_k x_k+1 x_k+1]`, giving `x_k (lo0 + hi0) + x_k+1 (lo1 + hi1)`: 1.66 ALU plus 1.72 FMA-pipe ops per weight,
under the budget of about 2.2 ops per weight per pipe that 850 GB/s allows at K=2. The column-major tile order
(see [trellis-tile-position-order-for-gemv](<./trellis-tile-position-order-for-gemv.md>)) is what lets each lane walk one stream with plain 32-bit loads.

**Making a quant.** `quant/t16/make_mul16_exllamav3.sh SRC DST` copies an exllamav3 v1.6.4 checkout and rewrites its
`mul1` slot: the multiplier, a 16-bit mask before the byte sum, and the normalization constants `k_inv = fp16 0x20e6`
and `k_bias = fp16 0xca1e`. exllamav3's quantizer then emits T16 trellises with the same Viterbi, LDLQ and Hadamard
processing. The shipped build adds three things on top of the codebook: column-major tiles, a damped Hessian
(sigma_reg 2), and a per-output gain correction (x1.13 for 1.5-bit gate/up, x1.04 for 2-bit gate/up). The files are
GGUF with custom type ids 1010/1011/1012 for K = 1.5 / 2 / 2.5.

**Decode splits.** Decode GEMVs split each expert's 256-groups into S parts so a token's few picks fill the GPU:
gate/up 4 of 20 and down 3 of 9 by default, 3/1 on sm_86, where one decode expert layer went 132 -> 123 us on a
2x3090 box. `DSX_T16_SPLIT=0` keeps 4/3 everywhere (for KL comparisons), `DSX_T16_SPLIT=GU,D` pins both, and
`DSX_T16_SPLIT=auto` times one layer at startup. A different S reorders the float partial sums, so outputs can
differ in the last bits.

## Why it fits the hardware and the model

The codebook was picked for measured instruction rates, not for MSE. docs/t16.md's per-core table for the i7-12700K P-core lists
`vpmullw` and `vpdpbusd` at 1.6 per clock and `vpmulld` at 0.74; a later check found `bench/cpu_isa.c` had measured
latency (see the pitfall below) and put the true rates at about 2 and 1 per clock, so the 16-bit multiply keeps
roughly a 2x edge either way. A 16-bit
state also fits the GPU's IMAD plus byte permute without a 32-bit mask per window. The model side makes it pay:
DeepSeek-V4.1-Flash's experts are about 96% of the weights, most picks of cold experts land on the CPU, and the
Hadamard rotation makes the weights Gaussian enough that a computed codebook loses little.

It pays much less when every expert fits in VRAM, since then the GPU path alone matters and EXL3's existing kernels
are an option. The CPU advantage is Intel-client-specific: Zen 3-5 run `vpmulld` at full rate (unmeasured here).

## Results

All on the test machine (i7-12700K, RTX 3090s at 230-285 W caps), DeepSeek-V4.1-Flash-1017 experts, single token unless noted.

| Measurement | T16 | Comparison |
|---|---|---|
| Gaussian MSE at 2 bpw, Viterbi (`bench/cbq.c`, `cbsearch.c`) | 0.0665 | mul1 0.0640, iid Gaussian table 0.0641, rate-distortion bound 0.0625, 0xD12D multiplier 0.0708, scalar Lloyd-Max 0.1175 |
| CPU minimal kernel, one P-core | 39 G weights/s | mul1 17.6 G weights/s, exllamav3 AVX2 12 G weights/s |
| CPU per 6-expert call, simplified row layout | 1.24 ms (43 GB/s, RAM-bound) | mul1 floor 1.51 ms, Unsloth UD-IQ1_M mix 1.45 ms |
| CPU per 6-expert call, 14 threads, mul1 twin kernels (add5116) | K1.5 1.16 / K2 1.37 / K2.5 1.67 ms | mul1 1.98 / 2.02 / 2.21 ms; exllamav3 AVX2 MoE 3.65 / 2.09 / 2.94 ms |
| GPU gate x6 / down x6, first int8-activation dp4a bench (f73db89, `bench/t16_gemv.cu`) | 33.8 / 35.9 us incl. activation quant (first f32 versions 40-44 us) | IQ2_XXS 43 / 39 us (+2 us act quant), IQ1_S 41-42 / 40 us |
| GPU gate x6, K=2, T16 v4 | 29.5 us | dsx IQ2_XXS tile 42.5 us, IQ1_S 41.0 us |
| GPU gate+up+down per layer, mul1 twin (add5116) | 100 / 107 / 126 us | mul1 149 / 135 / 162 us |
| GPU whole MoE step per layer (0438cf5) | 124 / 122 / 136 us | exllamav3 `exl3_moe_coop` 209 / 196 / 239 us; its m=1 int8 GEMV 272-311 us |
| Real experts, relative error, layer 5 eval tokens | 0.106 | mul1 0.102, UD-IQ1_M 0.174 |
| Full model (T16 v1, IQ4_NL Engram) | 141 GB, KL 0.196, top-1 80.9%, ppl 9.54 | dsx-ud 142 GB KL 0.272; Maya-S 178 GB KL 0.195; FP8 ppl 8.56 |
| Decode speed, same-size builds | 34.9 tok/s at KL 0.194 | UD build 28 tok/s at KL 0.272 |
| Experts per layer, model-card comparison | 1.21 / 1.46 ms per 6-expert call at K 1.5/1.5/2 and 2/2/2.5 on the i7-12700K, 14 threads (c191beb, 37-39 GB/s); 125 us on an RTX 3090 | Unsloth IQ mix 1.83 ms; 161 us (20-34% and 22% faster; see the per-byte caveat below) |

The mul1-twin experiment (DSX Dev 3, 2026-10-22) settled the question of whether the custom codebook or just better
kernels made T16 fast. dsx wrote `mul1` versions of its shipped CPU and GPU kernels with the same streams, tiles and
fusion, bit-exact against a scalar decode, and only the codebook changed. T16 came out 32-71% faster on the CPU and
26-48% faster on the GPU. On the CPU `mul1` tops out at 20-30 GB/s, below RAM's 35-40 GB/s. None of the GPU kernels
are memory-bound; `mul1` needs one `dp4a` per weight plus a 16-bit mask per window. ncu on the first T16 GPU bench
put it at integer instruction count and memory latency together. exllamav3's `moe_mul1.cpp` (CPU expert offload
since July 2026) has AVX-512 tiers but no 256-bit AVX-VNNI tier, so Alder and Raptor Lake fall back to AVX2. The
session listed upstream candidates for exllamav3: an AVX-VNNI tier for its CPU MoE (up to 1.85x at 1.5 bits), the
gain correction in convert.py, and T16 as an optional codebook.

Quality came mostly from elsewhere. The DSX Dev 3 session concluded that the KL gain over dsx-ud came from the
EXL3-style quantizer with Hessian damping and the output-gain fix, not from the T16 codebook; the codebook's
contribution was CPU speed. T16 v1 matches Maya-S's KL (0.194-0.196 vs 0.195) at a model 37 GB smaller. The gain fix alone took a half-T16 model from KL 0.31 to 0.25. A calib5 requant on
1,177,600 fit tokens scored KL about 0.202 against v1's 0.196 and did not replace v1.

## Tradeoffs and pitfalls

- About 4-5% more per-expert error than `mul1` (worth about 0.03 bits per weight on Gaussian data).
- Incompatible with the ecosystem: llama.cpp and gguf-py cannot read types 1010-1012, and exllamav3 would decode
  T16 silently wrong because it picks the codebook by the presence of the `mul1` tensor. Only the quantize and
  reconstruct paths of the patched exllamav3 are valid; its inference kernels still say `mul1`.
- Quantization is GPU-heavy: 16.3 s per expert at K 1.5/1.5/2 and 7.5 s at 2/2/2.5 on a 3090, about 50 GPU-hours
  for all 40 x 384 experts. Most of it is exllamav3's fractional-K Viterbi kernel (5.0 s per matrix at K=1.5 vs
  1.4 s at K=2).
- The multiplier constant matters: 0xD12D is 11% worse in MSE than 0x3A2F.
- `quantize_exl3` rewrites its input tensor in place, so a relative-error statistic computed after it read about 1.0
  (fixed in 377104f by comparing against a saved copy of W).
- `bench/cpu_isa.c` first ran only 8 independent chains and measured latency, not throughput; true rates are
  `vpmullw` about 2 per clock and `vpmulld` about 1.
- The model card's "22% faster on GPU" compared against a synthetic IQ mix with more bits per weight; per byte the
  GPU advantage is about 9.5%.
- The first GPU kernel was memory-latency-bound (41-55 us) until prefetching was added.
- A 230 W power cap throttles a 3090 within about a second of back-to-back GEMVs (44 -> 65 us in one process), so
  long benchmark loops understate both formats. Each config was run in its own process with pauses.
- With full-Hessian LDLQ, both trellis formats lose 1.6-2.4x going from calibration to eval tokens (Unsloth's
  experts lose 1.0-1.2x), which is why the shipped build damps the Hessian.
- The first exllamav3 comparison timed `exl3_moe` (the prefill kernel, 366-381 us) by mistake.
- Gaussian MSE figures differ between simulations (0.0665 in `cbq.c`, 0.071 in the QTIP-protocol comparison table
  in docs/t16.md); compare codebooks only within one table.
- The dsx-t16 card notes a later, unresolved KL shift in integrated-kernel checks, separate from the release numbers.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [New IQ2_KT, IQ3_KT and IQ4_KT, V2](<https://github.com/ikawrakow/ik_llama.cpp/pull/529>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Column-major position order inside 16x16 trellis tiles](<./trellis-tile-position-order-for-gemv.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<./patch-exllamav3-quantizer-new-trellis.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Trellis state extraction with one 32-bit funnel shift](<./funnelshift-trellis-state-extract.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<../cpu-kernels/avx2-exact-vpdpbusd-emulation-t16.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<../quant-calibration/hessian-damping-ldlq-calibration-transfer.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<../quant-calibration/mse-shrinkage-output-gain-correction.md>)
- [Fast dense fractional-K Viterbi kernel for trellis quantization](<../quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md>)
- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<../serving-system/gguf-container-custom-types-single-file.md>)
- [Synthetic lower-bound kernel for trellis decode cost on AVX-VNNI](<../methodology/synthetic-floor-kernel-trellis-decode.md>)

<!-- END GENERATED REFERENCES -->
