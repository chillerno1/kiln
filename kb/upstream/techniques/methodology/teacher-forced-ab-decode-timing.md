---
id: teacher-forced-ab-decode-timing
name: Teacher-forced, fixed-placement A/B for numerics-changing changes
category: methodology
secondary_categories:
  - numerics
  - moe
summary: Time and score any change that alters numerics on identical tokens (teacher-forced decode
  over a fixed eval set), in interleaved rounds, with expert placement fixed and the adaptive expert
  cache off for exactness checks, because free-running text drifts between arms and placement alone
  moves rounding, routing and KL.
hardware:
  - RTX 3090 (sm_86) x2 (GPU0 PCIe x16, GPU1 PCIe 3.0 x4)
  - i7-12700K AVX-VNNI
  - 128 GB DDR4-3200
  - RTX 5090 (sm_120)
hardware_features:
  - adaptive GPU expert cache over host RAM
  - GPU power limit (250 W / 230 W)
model_features:
  - MoE top-6 routed experts with near-tie router scores
  - CPU/GPU expert split
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - teacher-logit-kl-quality-gate
  - interleaved-paired-ab-order-swap
  - adaptive-gpu-expert-cache
  - gpu-power-cap-throttles-microbenchmarks
  - teacher-forced-reference-accuracy
  - memory-placement-timing-noise
  - multi-gpu-tiered-expert-placement
  - bitwise-exact-switch-sets
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: Integrated decode A/B 33.86 -> 37.03 tok/s (+9.4%), teacher-forced 1 seq x 1023 steps, defer
      3, adapt 8, two interleaved rounds, 2x3090; prevented a false +13% (37.5 vs ~33 tok/s) from
      text divergence
lineage:
  origin: "Original to dsx: DSX Dev 1 issued the 'method correction' on 2026-10-23 after a
    free-running arm looked 13% faster; the fixed-placement, DSX_ADAPT=0 exactness rule came from
    the same day's 9b merge. The eval tokens and teacher log-probs are Lucebox's published eval
    set."
  credit:
    - DSX Dev 1 and DSX Dev 4 (Claude sessions on the project's dsx)
    - the project team
    - Lucebox (eval set)
    - akmarinov (outside contributor who reported teacher-forced decode TPS for his dsx change)
  confidence: high
  source_urls:
    - https://github.com/akmarinov/dsx/commit/450d5cec525eb9ad8a60674741024fff515d3ffb
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
---

## What it does

When a change alters numerics (a new GEMV summation order, FP8 weights, deferred experts, a different expert
placement), the text a free-running `generate` produces changes too. In an engine with an adaptive expert cache and a
CPU/GPU expert split, the speed of decode depends on the text: which experts the tokens route to decides how many
picks hit GPU0's cache and how many fall to the CPU. So free-running tok/s compares two different workloads. This
technique removes that confound by feeding both arms the same tokens (teacher forcing over a fixed eval set) and
timing the decode path one token at a time, and it removes a second confound for quality checks by pinning expert
placement and turning cache adaptation off.

## How it works

**Teacher-forced decode timing.** `dsx eval --decode` runs the eval set's tokens through the decode path one token
per step (not the batched prefill path), so the decode kernels, deferral and the expert cache all run as in serving,
and prints a "teacher-forced decode N steps ... tok/s" line next to KL, top-1 and perplexity against the FP8
teacher. The standard dsx protocol from 2026-10-23 on:

- 1 sequence x 1023 steps, defer rank 3, adapt 8 (the serving settings), mean tok/s over 2 interleaved rounds
  (A, B, A, B), each arm in a cold process;
- KL against the Lucebox 1017 eval set (FP8 top-256 log-probs) reported beside the timing;
- bars: KL change <= 0.001 for a change claimed exact, +0.01 for a deliberate approximation such as deferral, and
  0.1 ms/token for small-kernel speed wins;
- 25 s cool-down pauses with package and GPU temperatures logged between runs (`cool()` in `bench/ef102.sh`), and the
  power cap read before the run, since the test machine's cap moved between 250 W and 230 W.

**Fixed placement and adaptation off for exactness.** Even with identical tokens, the adaptive cache's swap
trajectory differs run to run, so KL with adaptation on takes a few discrete values per run (0.1509, 0.1516,
0.1578, ...). And moving an expert between the CPU kernel (int8 activations per 256) and a GPU kernel, or between
GPUs, changes the order of f32 partial sums; near-tie router scores then flip downstream picks. Exactness checks
therefore run with `DSX_ADAPT=0` and an equal GPU0 expert count in both arms (for example 1568 experts), set through
`--main-gb` (ef102's `fp8-same` arm subtracts the 0.63 GB the FP8 engram freed so GPU0 keeps the f16 arm's count).

The same protocol holds for quality A/Bs of quants and adapters, not only kernels: the loop-adapter evaluation
(`docs/looped.md`, 2026-10-23) ran every arm with `--main-gb 13.0`, `DSX_ADAPT=0` and deferral off over
2 x 1,023 teacher-forced Lucebox tokens, because placement alone shifts NLL by about 0.02 on 256 tokens, which is
larger than many of the effects being measured.

**Measure the eval's own spread before setting kill lines.** With adaptation on, two DEFER=3 runs gave KL
0.2205 and 0.2151: the eval's spread is about 0.005, so a 0.001 bar is only meaningful at `DSX_ADAPT=0`.

## Why it fits the hardware and the model

DeepSeek-V4.1-Flash on the test machine keeps a fraction of its routed experts on GPU0 (PCIe x16, 24.6 GB/s), some on GPU1
(PCIe 3.0 x4, 3.3 GB/s) and the rest in host RAM computed on the i7-12700K (42.4 GB/s measured DDR4). GPU0 waits about
3.9 ms per token for CPU experts, so the CPU pick share dominates decode time, and that share depends on the text
through the cache's hit rate. Any engine with a content-dependent cache (expert caches, prefix caches, speculative
acceptance) has the same problem; a dense model on one GPU would see much less of it.

## Results

| Measurement (dsx, the test machine) | Free-running | Teacher-forced / fixed placement |
|---|---|---|
| ef102, DSX_ENGRAM_FP8 A/B (2026-10-23, 250 W) | f16 31.94 / 33.16 tok/s (CPU 23.7 / 21.0%); fp8-same 37.50 / 37.55 (CPU 11.7%, swaps 2479 vs ~3200); fp8 32.90 / 33.00 | Decode eval (2046 tokens): f16 KL 0.208203, top-1 82.55%, 74 s; fp8 KL 0.211334, 82.40%, 69 s. The +13% was text divergence |
| Integrated 9b merge ([revision omitted]) | 36.7 -> 41.0 tok/s (120 tokens after 300) | 33.86 -> 37.03 tok/s (+9.4%), 1x1023 steps, defer 3, adapt 8, 2 rounds |
| Window 35 exactness (adapt 0, 1568 GPU0 experts) | n/a | base KL 0.160876; integrate with Y-Z-W-T 0.170395 (+0.0095); FP8 engram adds nothing beyond that; fused q_b RoPE inexact on sm_86 (1 ulp in ~700 of 4096 values) though exact on sm_120 |
| GPU1 adaptive split (section 8c) | moved +-2 tok/s between rows as placement changed the text | 25.8 -> 28.8 tok/s decode on identical text |
| DEFER ranks (decode KL, 8 threads, DSX_ADAPT=0) | n/a | ~0.208 off, 0.237 at 3, 0.260 at 2, 0.306 at 1; ranks 2 and 1 fail the +0.01 bar and stay off |

Resolution of the protocol is about 0.1-0.4% of decode time; the 9b table credits individual kernels at +0.1% to
+0.6% (for example `gemv_q8r1` +0.4%, combine_post +0.6%).

## Tradeoffs and pitfalls

- The giveaway in ef102 was that the arm with fewer GPU0 experts ran fastest; a placement-starved arm getting faster
  means the workload changed.
- Teacher forcing removes text drift but not the adaptive cache's trajectory; exactness claims need `DSX_ADAPT=0`
  and equal resident counts, speed claims need the serving settings. Run both.
- FMA contraction of the same expression differs between kernels and between sm_86 and sm_120: check bit-equality on
  the 3090, not only the 5090.
- Power cap changes mid-session (250 W -> 230 W at 02:10 during ef102) shift timings; log the cap per run.
- An isolated GEMV bench hits the 250 W limit and overstated `gemv_q8r1` (bench -10 to -30%, decode +0.4%): bench in
  the real decode loop.
- Teacher forcing over the Lucebox set exercises only 1,024-token contexts; long-context decode needs its own run.
- Moving the adapt step before the logits sync (`DSX_ADAPT_EARLY=1`) raised CPU share 22.9 -> 26.2% at the same swap
  count with no cause found: some placement effects stay unexplained, so keep placement fixed when comparing kernels.
- Cooler 8-thread quality checks are not production-thread timing measurements.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [akmarinov/dsx](<https://github.com/akmarinov/dsx/commit/450d5cec525eb9ad8a60674741024fff515d3ffb>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)

<!-- END GENERATED REFERENCES -->
