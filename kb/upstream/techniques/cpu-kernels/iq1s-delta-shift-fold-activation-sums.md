---
id: iq1s-delta-shift-fold-activation-sums
name: "IQ1_S CPU decode: fold the +-1/8 shift into one madd per block via activation sums"
category: cpu-kernels
secondary_categories:
  - quant-weights
summary: ggml's IQ1_S weights are a ternary grid value plus a per-32-weight +-1/8 shift; instead of
  adding the shift to every decoded weight, compute it from per-16 activation sums prepared once per
  token, and in the fastest form apply all eight groups' shifts with one vpmaddwd per 256-weight
  block folded into the integer accumulator, which took IQ1_S from 28 to 35 GB/s on 16 threads.
hardware:
  - i7-12700K AVX2 + AVX-VNNI
  - 128 GB DDR4-3200 (the test machine)
hardware_features:
  - vpmaddwd
  - vpmaddubsw
  - vpsignb
  - vpsignw
  - L1-resident 16 KB codebook table
  - pdep
model_features:
  - "MoE: 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120"
  - Unsloth UD-IQ1_M routed experts (IQ1_S tensors among IQ2_* types)
  - "IQ1_S: 8 ternary weights per 11-bit index into a 2,048-entry grid, 3-bit scale and shift sign
    per 32 weights, fp16 d per 256"
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - ggml-kquant-iquant-cpu-expert-kernels
  - ggml-iq-codebook-expert-kernels
  - unsigned-offset-vnni-signed-codebook
  - coarse-block-int8-activation-quant
  - hybrid-gguf-mixed-tensor-recipes
  - t16-trellis-avx-vnni-fused-decode-gemv
projects:
  - project: dsx
    status: experimental
    date: 2026-10-20
    result: "16 threads from RAM: 28 -> 35 GB/s at T=1; T=6: 7.5 -> 14.3 GB/s (i7-12700K). Not in main:
      the squashed main the tested revision ships the scalar form"
  - project: dsx
    status: superseded
    date: 2026-10-21
    result: IQ1_S CPU 3.7 GB/s per core (llama.cpp IQ1_S 4.1, IQ1_M 4.2); IQ1_S/IQ2 kernels together
      28-39 GB/s on 16 threads
  - project: dsx
    status: planned
    date: 2026-10-21
    result: Not built (T16 replaced the IQ experts); estimated ~15% more RAM (~5 GB) for ternary-kernel
      speed (8.5 GB/s per core vs IQ1_S's ~4)
lineage:
  origin: IQ1_S is ggml's format (llama.cpp), designed by Iwan Kawrakow. The algebraic fold of the
    shift into activation sums, and its one-madd-per-block form, are dsx's (2026-10-20), written
    while porting Unsloth's UD-IQ1_M experts.
  credit:
    - Iwan Kawrakow (ikawrakow, IQ1_S format)
    - ggml-org / llama.cpp
    - Unsloth (UD-IQ1_M experts)
    - the project team / dsx agents (kernel trick)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

IQ1_S stores 1.5625 bits per weight. Each weight is `d x (2s + 1) x (g + delta)`, where `g` in {-1, 0, +1} comes
from an 8-weight row of a 2,048-entry grid, `s` is a 3-bit scale per 32 weights, `delta` is +1/8 or -1/8 chosen by
one sign bit per 32 weights, and `d` is an fp16 scale per 256 weights. A straightforward kernel decodes `g + delta`
for every weight, then multiplies by the activation. On the CPU that per-weight add, or its per-group scalar
bookkeeping, is pure overhead in a kernel that is already slow because of the grid lookups.

The shift does not depend on which grid value a weight has, so its contribution to a dot product is
`delta x (sum of the activations in that group)`. Precompute the activation sums once per token and the shift costs
nothing per weight.

## How it works

For one 32-weight group with scale `l = 2s + 1` and shift sign `sigma`:

```
sum_w l (g_w + sigma/8) x_w  =  l * sum_w g_w x_w  +  (sigma * l / 8) * sum_w x_w
```

Activation prep already computes int8 codes `x` with a scale per 256 inputs and integer sums per 16 inputs (dsx's
offset formats need them anyway). So `sum_w x_w` for a 32-group is two per-16 sums.

**Main-line form ([revision omitted], what dsx's main branch ships).** Per 32-weight group: assemble four 11-bit indices (low
byte from `qs`, high 3 bits from `qh`, with `pdep` where available), load four 8-byte grid rows from the 16 KB
L1-resident table, take `|g|` with `vpabsb`, apply signs to the activations with `vpsignb`, `vpmaddubsw` then
`vpmaddwd` by `l`. The shift is a scalar integer `+-l x (s16_a + s16_b)` per group per token, accumulated in a
separate f32 term with `d x 0.125` once per 256-block.

**One madd per block ([revision omitted], branch ud-experts).** Build all eight groups' signed shift multipliers for a 256-block
at once: load the 16 bytes of `qh`, extract `l = 2((qh >> 12) & 7) + 1` per group as i16, give it the shift's sign
with `vpsignw` (bit 15 of `qh`), and duplicate each group's value for its two 16-sums. Then per token:

```
t8  = (tot << 3) + vpmaddwd(s16[16 per-16 sums of the block], sh[16 signed l values])
acc = fma(cvt(t8), d_weight * d_act / 8, acc)
```

Scaling the grid term by 8 puts both terms in the same integer accumulator, so the separate float shift
accumulator and the per-group scalar work disappear. One `vpmaddwd` covers the shift for 256 weights.

**Alternative proposed, not built: lossless ternary unpack.** Because IQ1_S values are ternary times a scale, they
can be expanded at load into dsx's ternary trit-plane layout (PTQ1_0), about 15% larger (~5 GB more RAM for the
model), and run through the ternary kernel, which did 8.5 GB/s per core against IQ1_S's ~4.

## Why it fits the hardware and the model

IQ1_S on AVX2 is bound by its lookups: every 8 weights need a scalar 11-bit index extraction and a table load, and
AVX2 gathers are no faster than scalar loads (`vpgatherdd` measured 0.17 per clock on a P-core). That leaves little
room for anything else in the loop, so removing per-group scalar work shows up directly in throughput. The trick
needs activation sums at the shift's granularity (per 16 or 32); dsx's int8 activation prep produces per-16 sums,
so the cost is one extra 32-byte load per block per token. At T=6 tokens the gain nearly doubles throughput
(7.5 -> 14.3 GB/s) because the scalar shift work scaled with the token count while the grid decode is shared.

## Results

i7-12700K (the test machine), dsx kernels:

| Measurement | Before | After |
|---|---:|---:|
| IQ1_S, 16 threads from RAM, T=1 ([revision omitted]) | 28 GB/s | 35 GB/s |
| IQ1_S, 16 threads, T=6 ([revision omitted]) | 7.5 GB/s | 14.3 GB/s |

Per-core comparison measured in the same session (GB/s of weights per P-core): llama.cpp IQ2_XXS 5.2, IQ1_S 4.1,
IQ1_M 4.2; dsx IQ2_XXS 6.0, IQ1_S 3.7 -> 4.6; dsx PTQ1_0 (ternary) 8.5, Q2_0 15.4, Q3_K 12.7. On 16 threads from RAM:
ternary 48, IQ2_XXS 40, IQ1_S 28 GB/s before the fold.

## Tradeoffs and pitfalls

- **The fastest version is not on main.** [revision omitted] sits on branch `ud-experts` in `[local path]`; the squashed
  main commit [revision omitted] carries the earlier scalar form (its doc comment says "kept as a scalar"), while
  `docs/techniques.md` lists the 28 -> 35 GB/s result as if shipped. Anyone reviving IQ1_S CPU experts should take
  the kernel from [revision omitted].
- IQ formats were superseded on dsx by T16 experts, which decode faster on both CPU and GPU, so this kernel no longer
  runs by default.
- Benchmark the upstream kernel, not your reimplementation: an early "14-20 GB/s for llama.cpp's IQ kernels" figure
  came from dsx's own `bench/iqdot.c`, not llama.cpp.
- The ternary unpack trades RAM for speed; on a machine already short of RAM for the expert arena it may push experts
  to disk.
- The int16 `vpmaddwd` product is safe: per-16 sums of int8 codes are at most 16 x 127 = 2,032, times `l` at most 15.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<./ggml-kquant-iquant-cpu-expert-kernels.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<./unsigned-offset-vnni-signed-codebook.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<../quant-calibration/hybrid-gguf-mixed-tensor-recipes.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)

<!-- END GENERATED REFERENCES -->
