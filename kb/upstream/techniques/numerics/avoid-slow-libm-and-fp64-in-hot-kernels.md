---
id: avoid-slow-libm-and-fp64-in-hot-kernels
name: Avoiding slow libm transcendentals and FP64 in hot kernels
category: numerics
secondary_categories:
  - low-level-gpu
  - linear-attention-ssm
summary: Replace log1pf, large-argument sinf and FP64 exp/log1p/pow (1/64 rate on GeForce) in
  per-token kernels with FP32 fast intrinsics, cheap series, or precomputed constant tables, or at
  least compute them once per head instead of once per thread or warp.
hardware:
  - AMD Instinct MI325X (gfx942)
  - RTX 3090 (sm_86)
hardware_features:
  - GeForce 1/64-rate FP64 pipes
  - __expf/__logf hardware approximations
  - __constant__ memory
  - libm software sequences
model_features:
  - sqrt(softplus) router
  - Gated DeltaNet decay g = exp(-exp(A_log) * softplus(a + dt_bias))
  - RoPE theta 1e7 with long context
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - fast-rope-sincos-range-reduction
  - fast-math-intrinsics-activations
  - gdn-decode-decay-hoist-barrier-cut
  - gdn-decode-transposed-zero-barrier
  - move-thread-arrays-to-lds-to-avoid-spill
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: log1pf measured ~267-270 ns per call and large-argument sinf ~120 ns on MI325X; router
      softplus rewritten as __expf + small-e series / __logf (per-token effect not measured
      separately)
  - project: q4x
    status: default
    date: 2026-12-05
    result: gdn_recurrent_f16 147.1 -> 13.1 us per layer on RTX 3090 (M=8 verify step), 16/16 parity
      kept; earlier per-head FP64 hoist (221505d) took GDN 5.39 -> 4.60 ms at T=8 and 8.77 -> 6.63
      ms at T=16
lineage:
  origin: "original to these projects: dsx-amd measured the libm costs on a rented MI325X; q4x found
    the FP64 cost with nsys on the RTX 3090. The 1/64 FP64 rate of GA102 GeForce parts is NVIDIA's
    published spec."
  credit:
    - the project team
    - Claude (DSX Dev 3 session; dsx-amd)
    - q4x agents (Antigravity sessions)
  confidence: high
  source_urls: []
---

## What it does

A few scalar math calls in a per-token kernel can cost more than the matrix work around them. Accurate libm
functions (`log1pf`, `sinf`/`cosf` on large arguments) compile to long software sequences, sometimes with a call
and a local-memory stack frame. Double precision is worse on consumer NVIDIA parts: an RTX 3090 runs FP64 at 1/64
of its FP32 rate, so a `double` `exp` or `pow` that looks harmless in source becomes the slowest thing in the
kernel. The technique is to find these calls in hot code and replace them with FP32 hardware approximations,
cheap series that are accurate in the needed range, or constant tables computed offline, and where FP64 really is
wanted, to compute it once per head and broadcast it instead of in every thread or warp.

## How it works

**Router softplus on AMD (dsx-amd).** DeepSeek V4.1's router scores are `sqrt(softplus(l))`. The first port used
`log1pf(expf(l))`. On gfx942 that `log1pf` measured about 267-270 ns per call. The replacement in
`amd/kernels/dsxa.hip:421` is:

```c
const float ex = __expf(l);
const float sp = l > 20.f ? l : (ex < 1e-3f ? ex * (1.f - 0.5f * ex) : __logf(1.f + ex));
```

The threshold 20 is the reference's softplus threshold. For tiny `e` the two-term series `e(1 - e/2)` keeps the
relative accuracy that `__logf(1 + e)` would lose to cancellation; elsewhere `__logf(1 + e)` is accurate enough.
The same form is used in the prefill path (`prefill.h:1049`). The same session measured large-argument `sinf` at
about 120 ns on gfx942; the AMD RoPE kernels take per-variant inverse frequencies from a precomputed table
(`RopeTab.freqs`) instead of computing `pow` per call, though `sinf`/`cosf` of the angle remain.

**GDN decay on the RTX 3090 (q4x).** Qwen4-35B-A3B's Gated DeltaNet layers (30 of 40) need, per token and value
head, `g = exp(-exp(A_log) * softplus(a + dt_bias))`. q4x first computed it in `double` in every thread of
`gdn_recurrent_f16`. It went through two steps:

1. the tested revision ("GDN FP64 hoist", 2026-12-03) kept FP64 but moved it to `tid == 0`, which wrote `g` and
   `beta` to shared memory for the other 127 threads (128x fewer FP64 ops). GDN time fell from 5.39 to 4.60 ms per
   step at T=8 and from 8.77 to 6.63 ms at T=16 (this commit also cut barriers from 5 to 3 per token and skipped a
   redundant last-token snapshot, so not all of the gain is the hoist).
2. The v0.1.1 zero-barrier rewrite (`[revision omitted]`, 2026-12-05) removed shared memory from the decode kernel, so
   `lane == 0` of each of 2,048 warps called FP64 `exp`/`log1p` again. nsys showed `gdn_recurrent_f16` at
   147 us per layer (4.4 ms per step), with libm stack spills. Switching to FP32 `__expf`/`log1pf`
   (`gdn.cuh:321-322`) brought it to 13.1 us per layer, with parity 16/16 on the golden check.

**RoPE inverse frequencies without `pow` (q4x).** `qsa.cuh` holds `QSA_INV_FREQ_1E7`, a `__constant__ double[32]`
table of `1e7^(-2i/64)` for the 64-dim partial RoPE. `qsa_rope_sincos` indexes it when theta is 1e7 and falls back
to FP64 `pow` for other thetas. `dflash2.cuh` reuses the same table for a 128-dim rotary by multiplying odd pairs by
the constant `10^(-7/64) = 0.7773650302387758`, again with zero `pow` calls.

## Why it fits the hardware and the model

The FP64 problem is specific to GeForce and workstation parts (GA102 FP64 is 1/64 of FP32); on H100/H200 FP64 is
cheap and the same code would not show up in a profile. Decode kernels at batch 1 have few threads doing math, so a
serial ~100-300 ns scalar sequence sits directly on the critical path. Both models apply these functions once per
token per head, which is why computing them once and broadcasting is enough; the expensive part was doing it in
every thread.

## Results

| Project | Change | Before -> after | Conditions |
|---|---|---|---|
| dsx (dsx-amd) | router `log1pf` -> `__expf` + series / `__logf` | `log1pf` ~270 ns per call removed; per-token gain not measured alone | MI325X, decode |
| q4x | GDN FP64 per thread -> FP64 on `tid == 0` (221505d) | GDN 5.39 -> 4.60 ms (T=8), 8.77 -> 6.63 ms (T=16) | RTX 3090, verify steps, with barrier cuts in the same commit |
| q4x | GDN FP64 per warp -> FP32 `__expf`/`log1pf` ([revision omitted]) | 147.1 -> 13.1 us per layer; 15.17 ms per M=8 step, 398.5 tok/s on pp512/gen128 | RTX 3090, M=8 speculative verify |
| q4x | RoPE `pow` -> constant table | not measured alone | RTX 3090 |

The v0.1.1 parity summary moved from mean KL 0.028848 to 0.023508 (16/16 top-1 agreement), but that release
changed many kernels at once, so the KL change is not attributable to the FP32 switch.

## Tradeoffs and pitfalls

- A refactor can silently undo a hoist: q4x's zero-barrier rewrite turned "FP64 once per CTA" into "FP64 once per
  warp" and regressed the kernel by more than 10x. Re-profile after structural rewrites.
- q4x deliberately still uses `double` for the RoPE angle and its mod-2pi reduction before `sincosf`
  (`qsa.cuh`, comment "no 1M-ctx drift"), and the chunked-WY GDN prefill prep still computes the decay in FP64 per
  lane (`gdn.cuh:801-808`). These are judged acceptable because they run once per chunk or need the range; check
  them if prefill profiles point there.
- q4x's `docs/ARCHITECTURE.md` still says "FP64 transcendentals hoisted/parallelized", which describes 221505d, not
  the current FP32 code.
- Non-1e7 RoPE thetas fall back to FP64 `pow` in `qsa_rope_sincos`.
- Approximations like `__expf` change the last bits. Where two paths must agree bit for bit (prefill vs decode,
  verify vs plain decode), both must use the same form. See
  [explicit-fma-chains-rounding-match](../numerics/explicit-fma-chains-rounding-match.md).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory](<./fast-rope-sincos-range-reduction.md>)
- [Fast-math intrinsics for sigmoid, SiLU and normalizers (and when to avoid them)](<./fast-math-intrinsics-activations.md>)
- [Hoist FP64 decay math to one thread and cut barriers in GDN decode](<../linear-attention-ssm/gdn-decode-decay-hoist-barrier-cut.md>)
- [Zero-smem, zero-barrier GDN decode with transposed state and streaming stores](<../linear-attention-ssm/gdn-decode-transposed-zero-barrier.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<../low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md>)

<!-- END GENERATED REFERENCES -->
