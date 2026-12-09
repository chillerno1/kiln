---
id: fast-math-intrinsics-activations
name: Fast-math intrinsics for sigmoid, SiLU and normalizers (and when to avoid them)
category: numerics
secondary_categories:
  - low-level-gpu
  - attention-kernels
summary: Use targeted __expf, __fdividef and rcp.approx for the attention output-gate sigmoid, SiLU
  and the softmax normalizer instead of a global --use_fast_math or tanh.approx forms, measure each
  one on the full objective because most gains vanish there, and keep the MoE router sigmoid exact
  because approximations flip near-tied experts.
hardware:
  - H200 (sm_90a)
hardware_features:
  - MUFU.EX2
  - MUFU.RCP
  - MUFU.RSQ
  - tanh.approx.f32
  - __fdividef
model_features:
  - gated attention output sigmoid(gate)
  - SwiGLU experts
  - sigmoid router with near-ties
  - softmax normalization
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: latency/launch
related:
  - mufu-exp-offload-polynomial-lut
  - packed-f16x2-softmax-exponentials
  - softmax-denominator-accumulation
  - fused-gated-attention-call
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - warp-top-k-expert-router
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: gate rcp +3.1% and normalizer rcp +2.8-3.1% on B1 sliding decode (per case); --use_fast_math
      dropped with identical error (2.54e-3) at 0.2-0.5% cost; tanh.approx sigmoid, native EX2/RSQ,
      final __fdividef and the reciprocal bundle all flat or slower
  - project: muse-kernel
    status: experimental
    date: 2026-11-04
    result: EX2 SwiGLU proof over 2^32 inputs, M256 +the test machine% in 0b260158, M128 flat, M1/M8
      .9995/.9992; native RSQ M32/M128/M256 +.079/+.126/+.252% subfloor; tanh gates Screen
      .9951/.9986
lineage:
  origin: The shipped sigmoid form (1/(1+__expf(-x)) with __fdividef, tanh.approx left off) is from
    vjeux's public okc-2026 kernels; the reciprocal screens, the fast-math removal and the native
    EX2/RSQ/RCP proofs are the project's Muse team's own; the BF16-accurate approximate-math
    allowance comes from the Open Kernel Challenge rules update of 2026-11-03.
  credit:
    - vjeux (Christopher Chedeau)
    - the project's Muse kernel team (Dev 4; Codex dev1/dev2/dev5 agents)
    - Open Kernel Challenge organizers (rules)
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

Decode kernels for small batches spend a surprising share of their time in "cold" epilogue code that runs once per
call: the attention output gate `out * sigmoid(gate)`, the softmax normalization `O / l`, SiLU in the expert
epilogue, the RMSNorm `rsqrt`. Accurate IEEE division and `expf` compile to 10+ instruction sequences, sometimes
with a slow-path call. Hardware approximations (`MUFU.EX2`, `MUFU.RCP`, `tanh.approx`) are one or a few
instructions, accurate to about 2^-22 (ex2/rcp) or 2^-11 (tanh), which is below the BF16 output's rounding. The
technique is to use them selectively at the points where they are both safe and on the critical path, and not to
use them where an approximation changes a discrete decision.

## How it works

**Output gate sigmoid.** vjeux's kernel computes

Evaluate the sigmoid as the reciprocal of `1 + exp(-x)`, using the fast approximate CUDA exponential and division intrinsics rather than the full-precision library implementations.


`__expf` is `ex2.approx` of `x * log2(e)`; `__fdividef` is `rcp.approx` and a multiply. A
`0.5 + 0.5 * tanh.approx(x / 2)` form (3 instructions, abs error ~2^-12) exists behind `OKC_TANHSIG` but is off by
default. Its flag comment says it gives "fewer cold instructions in the finalizes", but vjeux shipped it off, and
the team's own FP32 native-tanh finalizers lost (table below).

**Reciprocal instead of division.** The Codex dev agents replaced the gate divide `1/(1+e)` and the final `O * (1/l)`
with `rcp.approx` plus a multiply (`gate-rcp`, `normalizer-rcp`, `kh-gate-rcp`), and precomputed the K/V input-scale
reciprocals once per call.

**No global fast-math.** For the W4A16 MoE kernel, Dev 4 dropped `--use_fast_math`. SiLU keeps an explicit
`__expf`; the SiLU division and the norm's `rsqrtf` become IEEE / standard. Error against the FP32 reference was
identical with and without the flag.

**Router stays exact.** The OKC rules update of 2026-11-03 allowed approximate math accurate to BF16 (fast exp,
tanh, rsqrt). The team considered a `tanh.approx` sigmoid for the attention gate and SwiGLU's SiLU but kept the router
sigmoid exact: router scores feed top-8 selection, and an approximation can swap near-tied experts.

## Why it fits the hardware and the model

H200's MUFU unit executes ex2/rcp/rsqrt/tanh at 16 per SM per clock, and at batch 1 the epilogue is latency-bound
on a dependent chain, so replacing a 10-instruction divide with RCP + FMUL shortens the chain. The model's gated
attention puts a sigmoid in every attention layer's epilogue, which is why it shows up at all. The approximations are
safe for values that are multiplied into a BF16 output; they are not safe for values that are compared (router
scores, argmax).

## Results

All on H200 against the challenge's judge-style timing; ratios are new speed over old (below 1 is slower).

| Change | Result | Scope |
|---|---|---|
| gate sigmoid divide -> rcp.approx (dev1) | +3.1% (confirmed) | B1 sliding decode case |
| normalizer `O/l` -> rcp.approx (dev1) | +2.8-3.1%; B1 full +1.1-1.6%; verify16/32 sliding +1.6-1.7% | per case |
| KH gate rcp (dev2) | +1.0-1.1%, qualified against official v14 | per case |
| B1 verify input-scale reciprocal | +2.25% on its case, but full 12-case factor 1.0027; reciprocal bundle 0.9992 (flat) | full objective |
| targeted final `__fdividef` | no signal (B1 sliding 7.124 vs 7.040 us, -1.19%) | closed |
| FP32 native-tanh gate finalizers (attempt201028) | lose all 4 B1 shapes (0.93-0.98); grouped8 guard loses 3 of 4 (0.959-0.981) | rejected |
| native EX2 in skinny MoE helpers | 0.9995 / 0.9992 | rejected |
| native RSQ | 0.9985 / 0.9957 | rejected |
| SiLU RCP expression | flat (intrinsic already emits RCP + mul.rn) | rejected |
| drop `--use_fast_math` (MoE W4A16) | errors identical: 2.54e-3 / 2.55e-3 / 2.55e-3 vs FP32 at M=8/256/753 (Marlin 5.5e-3); 0.2-0.5% slower | kept (default) |
| tanh.approx sigmoid for gate and SiLU | ~0 at T <= 32 (not on the critical path) | not adopted |

**Proofs and outcomes (Muse decode layer, Nov 2-4, 2026).** A native EX2 for the SwiGLU denominator was proven bit-exact over all 2^32 FP32 inputs (NaNs equivalent) and gained +the test machine% at M256 (20,384 -> 20,056 instructions), flat at M128 and slightly negative at M1/M8. A direct rcp + mul.rn is what `__fdividef` already emits (MUFU.RCP + FMUL), and mul.ftz is invalid on tiny inputs. Native RSQ for RMS after a filtered-domain proof (inputs >= 1e-8) was subfloor (+.079/+.126/+.252% at M32/M128/M256). A tanh form of the sigmoid gate, 0.5*tanh(0.5x)+0.5 for x >= -8, is within 1 ULP (max relative .00324 over all 65,536 BF16 inputs) but widened the v32 full routing maximum from .00564 to .00734 and lost Screen .9951 (exp tail .9986). A warp-uniform tanh SiLU was if-converted back into predicated EX2/RCP plus TANH; the explicit uniform-branch form emitted BRX with a constant-target LDC.

## Tradeoffs and pitfalls

- Per-case wins on small shapes often vanish in the complete 12-case objective. The input-scale reciprocal is the
  clearest example: +2.25% on one case, 1.0027 overall, and flat when bundled with the other reciprocals.
- Check what the intrinsic already emits before "replacing" it. The team proved over all 2^32 inputs that native
  EX2/RCP sequences are exact enough, then found the existing intrinsics already compiled to them; timing was flat.
- The native-tanh finalizers needed a stable-tail guard for large |x|; the added cold branches outweighed the saved
  SFU operation.
- `--use_fast_math` changes every division and sqrt in the file, including ones that must stay exact; prefer
  explicit intrinsics where intended.
- Keep the router sigmoid (and anything feeding top-k or argmax) exact.
- Re-check numerical tolerance after each swap; the screens all ran the 16 organizer tests.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<./mufu-exp-offload-polynomial-lut.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<./softmax-denominator-accumulation.md>)
- [One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate)](<../launch-fusion/fused-gated-attention-call.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<./avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)

<!-- END GENERATED REFERENCES -->
