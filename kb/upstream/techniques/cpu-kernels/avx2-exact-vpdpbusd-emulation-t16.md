---
id: avx2-exact-vpdpbusd-emulation-t16
name: "AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views"
category: cpu-kernels
secondary_categories:
  - numerics
  - quant-weights
summary: On AVX2-only CPUs, emulate vpdpbusd exactly for T16 trellis dots by summing the two product
  bytes with vpmaddubsw against a +1 multiplier (at most 510, so no int16 saturation) and then one
  vpmaddwd against int16 activation pairs, hoist those pair sums out of the token loop, and rebuild
  K=1.5 tiles from a few in-tile loads with derived views.
hardware:
  - Intel Broadwell (Xeon E5-2697 v4 class)
  - Haswell
  - AMD Zen 2 / Zen 3 (Threadripper PRO 5975WX)
  - any AVX2 x86 without AVX-VNNI
hardware_features:
  - vpmaddubsw
  - vpmaddwd
  - vpmullw
  - vpshufb
  - AVX2 256-bit integer SIMD
model_features:
  - T16 trellis-coded routed experts (16-bit state x 0x3A2F, value = byte sum)
  - MoE experts computed on the CPU from RAM
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - t16-trellis-avx-vnni-fused-decode-gemv
  - t16-trellis-codebook
  - multi-token-cpu-gemv-weight-decode-reuse
  - vnni-int8-dot-runtime-isa-dispatch
  - unsigned-offset-vnni-signed-codebook
  - cpu-trellis-decode-port-limit-analysis
projects:
  - project: dsx
    status: superseded
    date: 2026-10-26
    result: Bit-identical to vpdpbusd; 290x (single token) and 443x (16 tokens) faster than the scalar
      T16 decode on one Broadwell core, which had made the CPU expert wait ~8-10 s/token
  - project: dsx
    status: default
    date: 2026-10-26
    result: "Broadwell, per GEMV call: gate 5120x2304 single 3.482 -> 2.017 ms, 16 tokens 36.357 ->
      9.764 ms; serving on the AVX2 host: decode tg128 40.87 -> 45.06 tok/s, 512-token prefill 139
      -> 203 tok/s (TTFT 3.53 -> 2.43 s), 8K/32K prefill unchanged"
  - project: dsx
    status: default
    date: 2026-10-28
    result: "Threadripper PRO 5975WX (Zen 3, one thread, 64 columns of a 5120x2304 matrix): fixed 14.508
      -> 13.006 us, rotating 48 matrices 14.776 -> 13.202 us; a backport into an older engine gained
      only 0.48% whole-model"
lineage:
  origin: "Outside contributors to the project's public dsx repo. PR #16 (branch
    metacoma/fix/t16-avx2-broadwell, merged 2026-10-26) added the AVX2 path (the tested revision)
    and the exact byte-pair-sum dot (the tested revision by Sergey Ryabin). PR #18 (branch
    binbinsh/codex/avx2-t16-k15, merged 2026-11-01) added the compact K=1.5 tile views (the tested
    revision by Binbin Shen). The underlying T16 kernel being emulated is dsx's own."
  credit:
    - "Sergey Ryabin (GitHub metacoma, PR #16)"
    - "Binbin Shen (GitHub binbinsh, PR #18)"
    - the project team / dsx (T16 VNNI kernel being emulated)
  confidence: high
  source_urls: []
---

## What it does

dsx's CPU expert kernel for T16 trellis weights (see [t16-trellis-avx-vnni-fused-decode-gemv](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)) depends on
`vpdpbusd`: it multiplies the two bytes of each 16-bit codebook product by an int8 activation and accumulates four
such products into an int32 lane in one instruction. CPUs without AVX-VNNI (Haswell and Broadwell Intel parts, AMD
Zen 2 and Zen 3) do not have that instruction. Before PR #16, T16 on those CPUs silently fell back to the scalar
decode, and the CPU expert wait dominated each step at roughly 8-10 seconds per token.

This technique is the AVX2 replacement. It produces results bit-identical to `vpdpbusd` for every input, so the AVX2
and VNNI paths give the same model output, and it is cheap enough that Broadwell hosts serve the model at a usable
speed.

## How it works

**Why the obvious emulation is wrong.** The textbook AVX2 stand-in for `vpdpbusd` is `vpmaddubsw` (u8 x s8, adjacent
pairs summed into int16) followed by `vpmaddwd` against ones. With full-range operands a pair can reach
2 x 255 x 127 = 64,770 (or -65,280 with -128), which does not fit int16, and `vpmaddubsw` saturates silently. The
dot is then wrong without any error.

**First exact version (commit [revision omitted], `avx2_dpbusd_exact`).** Widen both operands to int16 (u8 zero-extended with
`vpunpck*bw`, s8 sign-extended with `vpmovsxbw`), multiply with `vpmullw` (each product at most 255 x 128 = 32,640,
fits int16), `vpmaddwd` against ones to get int32 byte-pair sums (at most 65,280), then `vphaddd` to fold pairs
into the four-byte dot (at most 130,560). Every intermediate fits its type, so the result equals `vpdpbusd`. It is
done as two 128-bit halves and costs many port-5 shuffles. It remains in the code as the reference that tests
compare against.

**Byte-pair sums (commit [revision omitted], `avx2_dp_pair`).** T16 does not need a general u8 x s8 dot. A T16 weight's
value is an affine function of the sum of the two bytes of its product `p = state x 0x3A2F mod 2^16`, and the VNNI
kernel multiplies both bytes by the same activation (pair words `[q q q' q']`). So the AVX2 path can first form
the byte sum `lo + hi` exactly with `vpmaddubsw(p, +1)`: the multiplier is +1, so each int16 result is at most
255 + 255 = 510 and cannot saturate. Then one `vpmaddwd` against int16 activation pairs `[q_i, q_i+1]` gives
`q_i b_i + q_i+1 b_i+1` per 32-bit lane (products at most 510 x 128 = 65,280, pair at most 130,560). Two
instructions replace the widen-multiply-madd-hadd chain and use fewer port-5 uops, which the tile decode also
needs (`vpshufb`).

The activation side gains an `x8` array in `Act` (the int16 pairs) and `xm1` for the EXL3 mul1 comparison codebook.
In `gemv_n` (several tokens) the byte-pair sums depend only on the weights, so they are computed once per weight
block and reused for every token, leaving one `vpmaddwd` per token per block.

**Compact K=1.5 tile views (commit [revision omitted]).** At K=1.5 (1.5 bits per weight, 48-byte 16x16 tiles) the
single-token AVX2 path was still compute-bound. Binbin Shen's change rebuilds each 48-byte tile with four in-tile
loads, two low views and high views derived from them, instead of the generic view builder. Window shifts, the
codebook multiply, the exact integer dots and the f32 group accumulation are unchanged. Only the single-token AVX2
K=1.5 path changes; VNNI, scalar, multi-token and other K values keep the generic code, which stays callable for
differential tests.

## Why it fits the hardware and the model

The trick works because of a property of the T16 codebook, not of AVX2 in general: since each weight's value is a
byte sum times a constant, the dot product only ever needs `(lo + hi) x q`, and a byte sum against +1 is the one
`vpmaddubsw` use that can never saturate. A codebook whose value used a 4-byte sum (EXL3 mul1) would need a second
level of pair folding. On a CPU with AVX-VNNI this page does not apply; `vpdpbusd` does the whole thing in one uop.

## Results

| Change | Hardware | Benchmark | Before | After |
|---|---|---|---:|---:|
| AVX2 path vs scalar fallback ([revision omitted]) | one Broadwell core | T16 GEMV | scalar | 290x faster single token, 443x at 16 tokens |
| Byte-pair sums ([revision omitted]) | Broadwell | gate 5120x2304, 1 token | 3.482 ms | 2.017 ms |
| | | gate, 16 tokens | 36.357 ms | 9.764 ms |
| | | down 2304x5120, 1 / 16 tokens | 3.474 / 37.652 ms | 2.103 / 10.169 ms |
| | Broadwell serving host | decode tg128 | 40.87 tok/s | 45.06 tok/s |
| | | 512-token prefill | 139 tok/s (TTFT 3.53 s) | 203 tok/s (TTFT 2.43 s) |
| Compact K=1.5 views ([revision omitted]) | Threadripper PRO 5975WX, 1 thread | fixed region | 14.508 us | 13.006 us |
| | | rotating 48 matrices | 14.776 us | 13.202 us |

The serving numbers come from the contributor's AVX2 host; the commit does not say which GPUs it had. 8K and 32K
prefill did not change (the commit gives no reason). The commit reports 10/10 t16k tests passing, and the PR #16
merge note records a local AVX2 baseline suite of 10 passed and a VNNI regression suite of 9 passed. The K=1.5 benchmark ran A/B/B/A,
warmed each case 150 ms, timed 4,096 calls of 64 output columns, and checked that the final output bits matched.
The two new tests compare 37,120 complete vectors against the generic AVX2 kernel with no tolerance. A separate
backport of the K=1.5 change into an older, locally modified engine passed 4,108 full-vocabulary logit comparisons
but gained only 0.48% end to end; the kernel gain is real but small in the whole model.

## Tradeoffs and pitfalls

- `vpmaddubsw` saturation is the central gotcha. It is safe only when one operand is +-1 or the pair sum is bounded
  below 32,767. A kernel that "works" on random tests can still be wrong for extreme activations; the dsx tests use
  zero, extreme and random activations and every bit of the first and last tiles.
- The AVX2 path is still slower than the VNNI path (two instructions per dot instead of one), and the int16
  activation copy `x8` adds memory per token.
- A CPU that silently takes a scalar fallback looks like a slow model, not a missing kernel. Log which ISA path was
  chosen at startup.
- Kernel microbenchmarks overstate model gains: the K=1.5 change was +11.6-11.9% in the kernel and +0.48% in a whole
  model.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<./multi-token-cpu-gemv-weight-decode-reuse.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<./vnni-int8-dot-runtime-isa-dispatch.md>)
- [Unsigned-offset weights for VNNI on signed codebooks, with an activation block-sum correction](<./unsigned-offset-vnni-signed-codebook.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<./cpu-trellis-decode-port-limit-analysis.md>)

<!-- END GENERATED REFERENCES -->
