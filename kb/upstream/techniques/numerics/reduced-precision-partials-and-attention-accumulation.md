---
id: reduced-precision-partials-and-attention-accumulation
name: BF16/FP16 partial sums and FP16 attention accumulation under precision rules
category: numerics
secondary_categories:
  - attention-kernels
  - methodology
summary: When precision rules loosen to allow BF16/FP16 partial sums and FP16 attention
  accumulation, first map every FP32 partial-sum exchange and price what halving it saves; in the
  Muse decoder-layer submission all five candidates together were at most 0.4-0.5% of board time,
  because most cross-block time was latency, and only the post-router ones were safe to round.
hardware:
  - H200 (sm_90a)
hardware_features:
  - red.global.add.v4.f32 split-KV numerators
  - DSMEM st.async.v4.f32 cluster K-split
  - FP8 wgmma with FP16 accumulate
  - MUFU ex2.approx.f16x2
model_features:
  - MoE router downstream of attention (routing sensitive to near ties)
  - SwiGLU experts whose outputs SGLang rounds to BF16 before the post-expert norm
models:
  - Muse Spark challenge model (decode_layer)
bottleneck: other
related:
  - match-reference-rounding-points
  - packed-f16x2-softmax-exponentials
  - periodic-fp32-fold-low-precision-accumulator
  - softmax-denominator-accumulation
  - split-kv-flash-decoding
  - fixed-reference-max-atomic-split-merge
  - exact-fp32-router-bf16-hi-lo-split
  - routing-precision-changes-expert-load
  - fp32-precision-sensitive-intermediates
  - stream-k-and-tile-stealing
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "ceiling for converting every FP32 partial to BF16: ~0.4-0.5 board %; largest single site
      (attention split-KV numerators) 0.21% and high routing risk; each per-shape saving <= 1.4 us,
      at single-run noise"
  - project: muse-kernel
    status: experimental
    date: 2026-11-03
    result: BF16 numerator partials win sliding verify components (1.0117/1.0285/1.0177) and lose at
      decode-1 full, verify-1 full and decode16 sliding
lineage:
  origin: The partials map and its ranking are original to the project's Muse team (hj research,
    2026-11-03). The rule changes came from the Open Kernel Challenge organizers (Paradigm) in
    llms.txt updates on 2026-11-02 and 2026-11-03. The FP16-accumulation attention that the change
    made legal is ZhimaoL's, republished by keell0renz. arashattar's Guild t/154 post reported which
    neighbouring levers failed.
  credit:
    - Muse kernel team (hj partials map)
    - the project team (precision call)
    - OKC organizers (Paradigm)
    - ZhimaoL
    - keell0renz
    - arashattar (Guild t/154)
  confidence: high
  source_urls:
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://openkernelchallenge.dev/llms.txt
---

## What it does

Fused decode kernels exchange partial sums between CTAs: split-KV attention numerators, split-K GEMM halves,
stream-K fix-ups, per-route expert outputs waiting for a combine. Keeping those in FP32 doubles their bytes against
BF16. When the Open Kernel Challenge organizers allowed BF16 partials and combines (2026-11-03, 2:57 PM PT) and FP16
QK^T / P V accumulation in attention (2026-11-03, 12:15 PM PT update), the obvious move was to halve every partial.

The technique is the step before that: list every FP32 partial store or exchange, compute the bytes it moves per
scored shape, convert that to microseconds at the achieved bandwidth, and classify each by whether it sits before
or after the MoE router. That map showed the lever was small, which saved a round of risky kernel edits.

## How it works

The map (hj/research/partials-1103/MAP.md) ranked five sites in the decoder-layer rewrite:

| Rank | Site | Shapes | Saving from halving | Board % | Router side |
|---|---|---|---|---|---|
| 1 | attention split-KV numerators, `red.global.add.v4.f32` into FP32 copies (`attention.cu:2108-2146`) | all 12; large at v1f, v16s, v32s, v16f, v32f | v1f 1.1 us, v16s 0.6, v32s 0.7, v16f 1.2, v32f 1.4 | 0.21 total | before: high routing risk |
| 2 | MoE reader down-GEMM K-halves, FP32 `partial_output [2*8T, 4096]` (`moe_reader.cu`, ksplit = 2) | d16s, d16f, d32s, d32f | 0.45 us per shape | 0.10 | after |
| 3 | WGS per-route expert outputs, FP32 `down_output [8T, 4096]` (`moe_wgs.cu:979-984`) | v16s, v16f, v32s, v32f | 0.6 us per shape | 0.07 | after |
| 4 | WGS stream-K fix-ups, `red.global.add.v4.f32` into `split_accumulators` | v16s, v16f, v32s, v32f | ~0.2 us per shape | 0.025 | after |
| 5 | T = 128 QKV three-CTA cluster K-split, FP32 DSMEM `st.async.v4.f32` (`dense.cu:1847-1880`) | v16s, v16f | 0.33 us per shape | 0.023 | before, low risk (q, k, v round to E4M3 next) |

Why so small: every scored dense GEMV at T <= 32 keeps full K inside one CTA and reduces its warps' partials in
shared memory, the cuBLASLt plans at T >= 128 have no split-K, and most time in these phases is latency (barriers,
PDL edges, one-CTA-per-token finalizers), which halving bytes does not shorten.

The map also lists what must stay FP32 whatever the rules say: softmax denominators, router input and router
partials, norm statistics, the residual stream, and weight-codec corrections.

Recommended order was rows 2 and 3: they sit after the router, so they cannot change routing, and row 3 only moves
our rounding to where SGLang already rounds (its Marlin down GEMM writes each expert's y in BF16 before
`fused_post_expert_norm_weighted_sum`). A hi + lo query pair for attention was priced at 0.27% and not adopted.

## Why it fits the hardware and the model

On H200 at 4.8 TB/s a few hundred KB of partials is well under a microsecond, so halving bytes matters only where a
phase is bandwidth-bound. The model makes the before/after-router split decisive: attention numerators each receive
4-33 atomic adds (rounding error grows with the add count) and feed the router on verify shapes where the routing
keep rule was already near its limit, while MoE partials come after routing is decided.

For attention accumulation the story differs: FP16 QK^T lets the softmax run packed (see
[packed-f16x2-softmax-exponentials](<./packed-f16x2-softmax-exponentials.md>)), which is an instruction-count lever on a MUFU/issue-bound loop, not a bytes
lever.

## Results

- Ceiling for all FP32 partials -> BF16: about 0.4-0.5 board %. Each per-shape saving <= 1.4 us, at single-run
  noise; measuring it would need >= 4 layout pads and interleaved B V V B arms.
- The rules change re-opened FP16-accumulation donor kernels (ZhimaoL's VP2 / wst) and BF16 partial levers late in
  the challenge. The ZhimaoL port was priced at +0.25-0.5% on the decode board and not built, because the project's
  2026-11-01 call kept "never below SGLang precision" for activations (FP32 where SGLang rounds to BF16 is fine; no
  added BF16 round-trips).
- Tolerance stayed unchanged in the update: the residual must stay within 2.5x the FP8-query reference error
  (3-15%).
- Guild t/154 (arashattar): deeper rings, prefetch, stream-K, megakernels and FMA exp2 all failed for that team;
  two identical-SASS modules differed by +-0.06-0.09 us; 32 KB of straight-line code cost ~1 us from a cold
  instruction cache.

**Muse decode layer (Nov 3, 2026).** After the organizers allowed BF16 partials, BF16 attention numerator storage won the sliding verify components (v16s 1.0117, v32s 1.0285, v1s 1.0177) with routing margins no worse, and lost on decode-1 full (.993), verify-1 full (.996) and decode-16 sliding (.990). 16-byte BF16x8 atomics (1.017/1.015/1.021 vs FP32) were no better than the x4 form.

## Tradeoffs and pitfalls

- Price the lever before building it. A rules change that "allows BF16 partials" says nothing about whether partials
  are on the critical path; here they mostly were not.
- Round after the router, not before. Pre-router partials (attention numerators, router partials) can flip expert
  choices and fail routing checks even within the stated numeric tolerance.
- BF16 atomics accumulate rounding with every add; a site with 33 adds per address is much riskier than a one-shot
  store.
- Paired FP16 exp computed from FP32 scores lost (0.970) on conversion cost; the winning FP16 kernels produce scores
  in FP16 straight out of the MMA.
- Keep the precision call written down with its date and owner. Organizer rulings and the project's stricter rule both
  changed across 2026-11-01 to 11-03, and earlier priced levers had to be re-read against each.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [openkernelchallenge.dev/llms.txt](<https://openkernelchallenge.dev/llms.txt>)

## Related techniques

- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Periodic FP32 fold of a reduced-precision accumulator](<./periodic-fp32-fold-low-precision-accumulator.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<./softmax-denominator-accumulation.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<../attention-kernels/fixed-reference-max-atomic-split-merge.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Trap: more exact residual or router inputs change expert load under a fixed expert-parallel slice](<../moe/routing-precision-changes-expert-load.md>)
- [Keeping precision-sensitive intermediates in FP32 in a BF16 engine](<./fp32-precision-sensitive-intermediates.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)

<!-- END GENERATED REFERENCES -->
