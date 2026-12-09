---
id: depth-and-down-proj-weighted-expert-bit-layout
name: Back-half and down_proj-weighted expert bit layout
category: quant-calibration
secondary_categories:
  - quant-weights
  - moe
summary: Give down projections more bits than gate/up and later layers more bits than early ones
  (the sensitivity gradient mined from Unsloth Dynamic GGUF headers and confirmed by Hessian proxy
  error), as a fixed per-layer-range plan with integer trellis K; it shipped in dsx T16, q4x, qfnx
  and (as edge-layer plus sensitive-projection protection) q38x, while the same layout in dsx's
  scalar formats was worse.
hardware:
  - 2x RTX 3090 (sm_86) + 128 GB DDR4 (target of every plan)
  - i7-12700K AVX-VNNI (dsx/qfnx CPU experts)
hardware_features:
  - EXL3/T16 trellis decode where integer K avoids fractional-mask branches
model_features:
  - SwiGLU down_proj writes straight into the residual stream
  - depth-dependent sensitivity
  - MoE gate/up/down experts
  - dense GDN/GQA projections (q38x)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
bottleneck: quality
related:
  - cross-layer-expert-tier-allocation-error-per-byte
  - rco-riemannian-bit-allocation-teacher-kl
  - sensitivity-tiered-mixed-precision-plan
  - integer-k-trellis-branchless-decode
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - hessian-damping-ldlq-calibration-transfer
  - per-expert-gptq-routing-weighted-down-hessian
  - teacher-mass-masked-kl-buckets
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "T16 v1 at ~1.9 bpw / 141 GB: KL 0.196 vs FP8 (Lucebox 1017). The same UD-style layout in
      dsx's scalar tiers (v6) was worse: KL 0.400 vs 0.3746; per-projection tiers in the scalar
      allocator gave no gain"
  - project: q4x
    status: default
    date: 2026-12-03
    result: "24.51 GB: prose+long KL 0.01941 / top-1 95.91% vs BF16 (uniform 5.0 bpw: 0.02017 at 23.69
      GB); smaller than Unsloth UD-Q4_K_XL (24.72 GB, KLD 0.0375) and lower KL than UD-Q6_K_XL
      (30.45 GB, 0.0247)"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "4.1667 bpw, 58.9 GiB routed experts: mean KL@top-64 0.007826, top-1 98.59% vs BF16 on 49
      held-out sequences / 21,115 tokens (q8 KV)"
  - project: q38x
    status: default
    date: 2026-12-07
    result: "~5.33 bpw, 19.47 GiB pack: Twin-Turbo-709 mean KL 0.00150 / top-1 98.02%, vanilla
      Qwen3.8-27B 0.00240 / 97.93% vs BF16"
lineage:
  origin: Unsloth's dynamic quants (DeepSeek-R1 1.58-bit kept down_proj higher; Dynamic 3.x GGUF
    headers for Qwen4-35B-A3B show the back-half and ffn_down_exps premium). Sizing dsx T16 v1 after
    Unsloth UD-IQ1_M and mapping UD's per-layer types onto integer-K trellis plans (q4x, qfnx), plus
    the Hessian proxy-error confirmation, are the project's projects' own.
  credit:
    - Unsloth (Daniel Han, Michael Han)
    - Lucebox (down-proj bits on V4.1)
    - turboderp (ExLlamaV3 trellis)
    - the project team / q4x quant-lab agents
  confidence: high
  source_urls:
    - https://github.com/turboderp-org/exllamav3
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
    - https://unsloth.ai/blog/deepseekr1-dynamic
    - https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md
    - https://unsloth.ai/docs/models/qwen4.md
---

## What it does

Not every weight matrix in a transformer tolerates the same rounding error. Two gradients show up in every model
these projects quantized:

- **Down projections are more sensitive than gate/up.** In a SwiGLU block the down projection takes the product of
  the gate and up outputs and writes straight into the residual stream, so its error is not damped by a following
  nonlinearity. At equal bits, q4x measured 3.8-4.5x more Hessian-weighted error on `down_proj` than on `gate_up`.
- **Later layers are more sensitive than earlier ones** in the models where Unsloth published per-layer types
  (DeepSeek V4.1, Qwen4-35B-A3B): their dynamic GGUFs step bits up in the back half.

The technique turns those gradients into a fixed bit plan: a few layer ranges, each with its own K for gate/up and for
down, chosen so the average lands on a target size. With trellis formats, plans stick to integer K (whole bits per
weight) where possible so the decode kernels never need fractional-rate masks.

## How it works

The plans that shipped, all with Hadamard-128 rotated EXL3-style trellis experts:

| Project | Model | Plan | gate/up | down | Average |
|---|---|---|---|---|---|
| dsx | DeepSeek-V4.1-Flash (40 layers, 384 experts) | T16 v1 | 1.5 bpw (L0-19), 2 (L20-39) | 2 (L0-19), 2.5 (L20-39) | ~1.9 bpw, 141 GB |
| q4x | Qwen4-35B-A3B (40 layers, 256 experts) | `trellis_backhalf_int5.2` | 5.0 all layers (k2=10) | 5.0 L0-15 (k2=10), 6.0 L16-39 (k2=12) | 5.20 bpw, 24.51 GB |
| qfnx | Qwen3.8-Flash-Next (48 layers, 512 experts) | `qfn-best` | 4.0 all layers (k2=8) | 4.0 L0-23 (k2=8), 5.0 L24-47 (k2=10) | 4.1667 bpw, 58.9 GiB experts |
| q38x | Qwen3.8-27B dense (64 layers: 48 GDN + 16 GQA) | `trellis_q38_5.3` | 5 (q, gate, up, in_proj_qkv/z) | 6 (down, o, out_proj, k, v) | ~5.33 bpw; layers 0-3 and 60-63 all 6 |

The average is computed with gate+up counted as two matrices and down as one, e.g. for q4x
`(2 x 5.0 + (16 x 5.0 + 24 x 6.0) / 40) / 3 = 5.20`. MTP experts (q4x, qfnx) use the base rate.

**Where the plan comes from.** q4x read the per-tensor types straight out of Unsloth's Dynamic 3.1 GGUF headers for
Qwen4-35B-A3B. UD-Q4_K_XL, for example, has `ffn_down_exps` at Q5_K in L0-15 and Q6_K in L16-39 (never 4-bit) and
gate/up at Q4_K in L0-23 and Q5_K in L24-39: a monotonic back-half gradient with a +1 to +2 bit premium on down.
q4x then mapped that onto integer trellis K and confirmed it with its own proxy error,
`trace((W - Wq) H (W - Wq)^T)` normalized, per tensor. At 5.0 bpw, `down_proj` proxy error was
0.00062-0.00072 against 0.00016-0.00019 for `gate_up`. Moving L16 down to 6.0 bpw cut its proxy 3.57x to 0.000182,
level with gate_up at 5.0 (0.000175), and bumping all of L16-39 down equalized proxy error across projections
(0.00017-0.00018) for +0.83 GB.

For dsx the layout was sized to land within 1.5% of Unsloth UD-IQ1_M's footprint, with T16's half-bit rates
(1.917 bpw average vs UD's 1.946; expert bytes ~130 GB vs ~132.5 GB), stored as the T16 GGUF expert types
1010/1011/1012. Its
per-expert test on DeepSeek showed the down premium directly: at layer 5 with damped LDLQ, T16 2/2/2 scored eval
error E_L 0.0825 at 2.0 bpw and 2/2/3 (one more bit on down only) 0.0456 at 2.33 bpw.

**Plans kept as Pareto points or dropped (q4x).** `trellis_5.0` (uniform), `trellis_backhalf_5.0` and `_5.1`
(fractional K), `trellis_backhalf_int4.7` (gate/up 4/5, down 5/6; 4.667 bpw by the code, listed as 4.80 in the Pareto
table) for a single-GPU fit, and the symmetric `trellis_mixed_5.0` / `_5.3` plans (6/6 on the first and last 3-4
layers, 4.5-5.0 gate/up and 5.5 down in the middle) that followed dsx's "protect early and late layers" principle.
A `trellis_mixed_5.0_exact` variant (~5.008 bpw) hit the 5.0 target exactly. The mixed plans were superseded once
the Unsloth headers and proxy data showed the sensitivity rises monotonically toward the back, and were never run in
the Pareto table.

**Build details per project.**

- qfnx (`qfn-best`, 2026-12-08). The quantizer is dsx's T16 (multiplier 0x3A2F, column-major, GPU-resident H) patched
  into a standalone exllamav3 copy built for sm_86, one expert and one Hessian at a time, with work-stealing processes
  spawned per GPU on cuda:0 and cuda:1 (isolated so `torch.manual_seed` calls do not contend). Each expert record is
  `trellis | suh | svh`: 16x16 tiles of `16 * k2` bytes, wrapped by block-128 Hadamard rotations with f16 sign/scale
  vectors on input and output, stored in dsx's CPU tile-stream layout so the same bytes serve CPU and GPU. MTP
  experts use k2=8. Dense weights are Q8_0; hyper-connections, routers, indexers, norms and vision stay BF16. Quant
  time was ~5.8 min per layer per GPU (down 244 ms/expert, gate_up 433 ms/expert), ~2 h 15 min in total. Packs:
  qfn-best 64.45 GiB + PLE Q8 50.66 GiB + MTP 1.29 GiB + vision 0.84 GiB = 117.24 GiB, which needs ~88-90 GiB of host
  RAM for the cold-expert CPU path. RCO and GSQ were deliberately not used, after q4x's postmortem found RCO lowered
  offline KL while hurting sampled coding.
- q38x (`trellis_q38_5.3`, 2026-12-07). Every tensor gets an integer K in {5, 6} so the sm_86 trellis MMA kernels run
  at peak; lm_head is Q8_0, and the native MTP layer is quantized too. Quantization took ~48.6 s per layer on the test machine
  (per-layer mean proxy ~0.0001-0.0002, final layers ~0.00002), with ~33 GB of tile caches kept on disk for repacking.
  The backbone is ~16.2 GB (~8.1 GB per GPU at TP=2); the packed `qwen3.8-27b-best.q38x` is 19.47 GiB (867 tensors)
  with a 40,960-row draft lm_head. A `trellis_q38_5.0` alternative exists in the same function.

## Why it fits the hardware and the model

The plan is a model-side fact (where error hurts), constrained by the hardware in two ways. First, the target box
(2x RTX 3090 + 128 GB) sets the size: q4x needed experts plus 1M+ context in 46 GB of VRAM, qfnx needed a 177B MoE in
VRAM + RAM without dropping below ~4 bits, dsx needed a 552B MoE in 141 GB. Second, the trellis decode kernels on
sm_86 run fastest at integer K: q4x and q38x chose only integer K "so decode kernels never handle fractional masks",
while dsx's half-bit T16 rates cost it in quantization time (the fractional Viterbi was ~70% of a full quant; see
fast-fractional-k-trellis-viterbi-kernel) and kernel complexity.

It does not transfer blindly across codecs. dsx's scalar tiers (ternary / Q2_0 / Q3_K) needed bits in the early
layers, and copying UD-IQ1_M's late-heavy layout into them made KL worse.

## Results

| Project / build | Conditions | Result |
|---|---|---|
| dsx T16 v1, 1.5/1.5/2 + 2/2/2.5 | Lucebox 1017 eval, 8 x 1024 tokens vs FP8 top-256 | KL 0.196 at ~1.9 bpw / 141 GB (UD-IQ1_M: 0.275 at ~140 GB) |
| dsx v6: UD-IQ1_M's layout in scalar tiers, v4b's size | same eval, rented RTX PRO 6000 | KL 0.400 / top-1 73.7% / ppl 11.08 vs v4b 0.3746 / 74.2% / 10.69: worse, rejected |
| dsx v2 `--per-proj` (separate down tier) | allocator estimate | no gain, rejected |
| q4x `trellis_backhalf_int5.2` | BF16 teacher fixture, 7,418 positions; prose+long = teacher mass > 0.995 | 24.51 GB, prose+long KL 0.01941 / 95.91%, all-6 KL 0.14785 / 91.56% |
| q4x `trellis_5.0` | same | 23.69 GB, 0.02017 / 96.03%, all-6 0.15704 |
| q4x `trellis_backhalf_int4.7` | same | 22.87 GB, 0.02327 / 95.16%, all-6 0.16623 |
| q4x `gptq_had_int4` (INT4 g128 + Had128) | same | 20.08 GB, 0.04324 / 92.96%, all-6 0.22385 |
| q4x `profile_a_q8` | same | 38.03 GB, 0.01637 / 96.66% |
| Unsloth UD-Q4_K_XL / Q5_K_XL / Q6_K_XL | Unsloth's KLD numbers, non-PLE size | 24.72 GB 0.0375 / 27.84 GB 0.0278 / 30.45 GB 0.0247 |
| q4x engine-measured int5.2 | q4x Rust engine | prose+long 0.02049 (95.88%), all-6 0.14987 (91.13%); 21.89 GB VRAM free for 1M+ context, prefill +16% vs profile_a_q8 |
| qfnx qfn-best, 4.1667 bpw | 49 held-out seqs, 21,115 tokens, q8 KV | KL@top-64 0.007826, top-1 98.59%, teacher top-1 in top-5 99.98%, PPL 1.419, MTP-1 acceptance 89.16% (with the v2 dp4a kernels; earlier engine build 0.00849 / 98.56% / PPL 1.4207) |
| qfnx qfn-best, nvfp4 KV | same | KL 0.01209, top-1 98.34% |
| qfnx vs Strata IQ3_S | 12 auto-scored prompts | matched 12/12 |
| q38x trellis_q38_5.3, Twin-Turbo-709 | exact BF16 teacher fixture, 1,109 positions | mean KL 0.00150, top-1 98.02% (TP=1 0.001472, TP=2 0.001477) |
| q38x trellis_q38_5.3, vanilla 27B | same | mean KL 0.00240, top-1 97.93% |
| q38x VRAM at 262,144 context, INT8 KV | 2x RTX 3090, TP=2 | 15.9 / 14.6 GiB per GPU vs HyperQwen AWQ 21.3 / 21.3 GiB |

The back-half down bump in q4x cut 38% of the remaining all-6 KL gap to Q8_0 for +0.83 GB. In a live A/B on the
same v0.2.1 engine, `qwen4-best.q4x` solved a 2-turn Braille 3D-cube coding task first try in 37.4 s, where the
front-heavy RCO plan at the same 5.20 bpw took 79.7 s and drew a broken cube.

Reported by others and not re-measured here: Lucebox giving DeepSeek V4.1's down projections 3 bits took KL
0.253 -> 0.195; a V4-0731 build reached KL 0.222 at 120 GB with IQ2 gate/up and Q8 down.

## Tradeoffs and pitfalls

- The best layout depends on the codec. Scalar grids on DeepSeek needed bits early (v6 worse); trellis and codebook
  quants follow UD's late-layer emphasis. Unsloth's edge on DeepSeek was in how its experts were rounded, not in the
  layout.
- Teacher-forced KL can rank plans the wrong way. q4x's RCO plan, which put 6.0 bpw on L0-14 down, beat the back-half
  plan on all-6 teacher KL (0.1236 vs 0.1298) yet regressed live sampled coding at T=0.7 across 7 runs. Late-layer
  down_proj precision appears to matter for multi-step code and geometry. Two causes were left unisolated: the RCO
  tiles came from exl3-fast-quant rather than stock exllamav3.
- Mask chat-template prompt positions before using KL for allocation: the first RCO sweep, run on unmasked
  `agentic_tools` positions (teacher top-256 mass as low as 0.047), reported a ~17x front-heavy gradient that was an
  artifact (see [teacher-mass-masked-kl-buckets](<../methodology/teacher-mass-masked-kl-buckets.md>)).
- Proxy error is necessary but not sufficient: an exllamav3 multi-GPU corruption bug produced proxy 0.00017 with KL
  0.9886. Always also check dequant relative RMSE and end-to-end KL.
- Non-integer averages need per-tensor integer K to keep the fast decode path; fractional plans
  (`trellis_backhalf_5.0`/`5.1`) were built but not shipped.
- New K values need new kernel coverage: qfnx's k2=8 and 10 were outside dsx's historical k2=3,4,5 kernels and needed
  fresh GPU parity tests. The T16 codebook also differs from q4x's mul1 codebook, so packs need explicit metadata
  (codebook t16, layout dsx_stored, tile_order col_major, had_k/had_n 128). qfnx's 56-60 GiB design estimate covered experts only; the main pack came to 64.45 GiB with
  dense weights, too big for 48 GB VRAM, forcing a GPU/RAM expert split.
- q38x considered dropping middle layers to ~4.5 bpw for an estimated +12-15% decode at ~2-3x the KL (~0.004) and kept
  5.33. Its comparison to "typical 4-bit AWQ / Q4_K_M at 0.015-0.040 KL" is a generic claim, not measured on this model.
- Fixed per-range plans are not per-expert allocation. dsx's docs flag brandonmusic's K2-Mix (per-expert widths by
  KL per byte) as a check that was not run.
- For qfnx, community reports on r/LocalLLaMA (not linked) of 2-bit Qwen3.8-Flash-Next quants looping in coding
  agents drove the choice of 4.17 bpw with CPU offload over a 2.5-2.7 bpw all-VRAM fit.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [unsloth/Qwen4-35B-A3B-GGUF](<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>)
- [Run DeepSeek-R1 Dynamic 1.58-bit](<https://unsloth.ai/blog/deepseekr1-dynamic>)
- [Unsloth Dynamic 3.0 GGUFs](<https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md>)
- [Qwen4 35B-A3B: How to Run Locally](<https://unsloth.ai/docs/models/qwen4.md>)

## Related techniques

- [Cross-layer per-expert tier allocation by held-out error per byte](<./cross-layer-expert-tier-allocation-error-per-byte.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<./rco-riemannian-bit-allocation-teacher-kl.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<./sensitivity-tiered-mixed-precision-plan.md>)
- [Integer-bit trellis rates for branchless GPU decode](<../quant-weights/integer-k-trellis-branchless-decode.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)

<!-- END GENERATED REFERENCES -->
