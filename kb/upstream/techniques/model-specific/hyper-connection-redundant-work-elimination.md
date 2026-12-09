---
id: hyper-connection-redundant-work-elimination
name: "Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn
  fixed-point exit"
category: model-specific
secondary_categories:
  - launch-fusion
  - numerics
summary: "On dsx-amd's MI325X batched decode, a Codex session removed hyper-connection work that the
  kernels were doing twice without changing a bit of output: reuse an already finished premix (16.05
  -> 15.90 ms per B4 step, HC kernel 0.99 -> 0.80 ms) and reuse the reduced mix when the two input
  pointers alias (15.8 -> 15.7 ms, hc_mix_t 1.04 -> 0.95 ms); an exact Sinkhorn fixed-point early
  exit and 4-token weight reuse in prefill were measured and rejected."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - wave-uniform branching
  - per-block partial sums without atomics
  - HIP graph replay
model_features:
  - DeepSeek hyper-connections hc=4 with 4x4 Sinkhorn-normalized mixing (20 iterations)
  - 24 mixing coefficients from ~2 MB of mixing weights per call
  - 83 hc_step / hc_mix_t calls per model pass
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - hyper-connection-sinkhorn-mix-kernels
  - hyper-connection-fusion
  - bitwise-exact-switch-sets
  - decode-small-kernel-fusion-sweep
  - launch-bounds-register-cap-occupancy
projects:
  - project: dsx
    status: default
    date: 2026-10-24
    result: B4 decode median 16.05 -> 15.90 ms/step (~0.9%), HC kernel ~0.99 -> 0.80 ms/step; heldout KL
      0.075210 -> 0.075337; 72 synthetic cases bitwise equal
  - project: dsx
    status: default
    date: 2026-10-24
    result: B4 ctx ~4000 median 15.8 -> 15.7 ms/step (paired mean -0.17 ms), hc_mix_t 1.04 -> 0.95 ms;
      36 synthetic cases bitwise equal
  - project: dsx
    status: rejected
    date: 2026-10-24
    result: 6,144 synthetic samples bitwise equal, but mixed B4 latency 6.34 -> 7.19 us per call; rejected
  - project: dsx
    status: rejected
    date: 2026-10-24
    result: under the 3% prefill gate; small-B decode regresses because tokens serialize and the grid
      shrinks
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "killed at its 4 us gate: launch floor 1.5 us empty / 2.4 us with loads, so the ~0.35 ms
      fold only moved work"
lineage:
  origin: "Original to dsx-amd: found by source inspection in the project's Codex six-hour MI325X
    optimization session (2026-10-24) and the preceding DSX AMD lab work; no outside source."
  credit:
    - the project team
    - Codex (2026-10-24 AMD session)
    - DSX Dev 2 (earlier lab proposal)
  confidence: high
  source_urls: []
---

## What it does

dsx-amd's batched decode spends about 1 ms of a ~16 ms four-session step in hyper-connection kernels (`hc_step`
for the residual update and next-sublayer dots, `hc_mix_t` for finishing mixes). Some of that is work done twice:
a mix that has already been finished gets reduced and finished again, or the same partial sums get reduced once per
consumer. Removing it is safe by construction, as long as every output stays bitwise equal. This page collects the
four candidates the 2026-10-24 Codex session tried, two kept and two rejected, plus the earlier rejected
launch-only fusion.

## How it works

`hc_step` (one block per 64 dims, 256 threads = 4 streams x 64) optionally applies the previous sublayer's post mix
(`pmix`), adds Engram, forms the sublayer input with the pre mix (`premix`), and accumulates raw dots for the next
sublayer's mix. Mixes come from `reduce_mix` (one wave sums `NPART` per-block partials for 25 lanes, 80 ordered loads
and adds) and `hc_finish16` (sigmoids, softmax, 20 Sinkhorn iterations on 16 lanes).

E4, premix reuse (`[revision omitted]`). On the prompt and batched path `hc_mix_t` has already computed the finished per-token
mixes into `xo.mixd`. `hc_step` still redid the `w == 1` premix reduction and finish, and two waves also wrote
`pre[]`. The change: when `mixd` is supplied, skip the second reduction and finish on wave 1. The path without
`mixd` is unchanged.

E17, aliased reduce reuse (`[revision omitted]`). `hc_mix_t` called `reduce_mix` twice even when `pmix == premix`, which happens
for about 77 of the 83 HC transitions in the main model. When the pointers are equal, reduce once into shared `m0`
and finish both from it; keep separate `HcArgs` and recompute `pre`, so different parameters still work. The first
finish reads `m0` without modifying it.

E16, exact fixed-point exit (rejected). A floating-point Sinkhorn often reaches an exact fixed point before 20
iterations: one full row-and-column pass leaves every cell bitwise unchanged, and from then on every remaining pass
is a no-op. A wave-uniform vote after each pass could exit early with no tolerance. It was correct (6,144 varied
synthetic samples bitwise equal, including near-uniform and near-permutation matrices) but slower.

E12, weight reuse across prefill tokens (rejected). At one token per block (TPB1) `hc_step` loads ~2 MB of mixing
weights per token; TPB4 loads them once for four tokens. Synthetic equivalence passed in 72 cases, but it serializes
tokens inside a block and shrinks the grid. The default stayed one token per block, which an earlier commit
(`541f2e4`, 2026-10-22) had already measured as faster at large batch: 13.3 ms per B=256 step vs 16 ms at 8 tokens
per block.

Launch-only fold (rejected, `[revision omitted]`). Folding `hc_mix` into `hc_step` only to save launches was killed: measured
launch cost on the MI325X is 1.5 us for an empty kernel and 2.4 us with loads (eager, one stream), so the runner's
7-12 us HC kernels are their own work, and the ~0.35 ms fold failed its 4 us gate.

## Why it fits the hardware and the model

Each HC call is small and latency-bound, so the cost is in serial reductions and extra passes over partials, not in
FLOPs. Skipping a reduction or a finish shortens the dependent chain inside the kernel directly. The aliasing case
is common because, in the main model, the post mix of one sublayer and the pre mix of the next usually come from the
same dots. Bitwise equality is reachable because both kept changes remove work without reordering any arithmetic.
The early exit fails on hardware where the vote and branch cost more than the iterations they save: the 4x4 Sinkhorn
is short, and the extra compare and wave-uniform vote run every iteration on every matrix.

## Results

All on one DigitalOcean MI325X, placement 3,378 MXFP4 / 11,982 CB3 experts, four concurrent decoding sessions (B4):

| Experiment | Measurement | Result |
|---|---|---|
| E4 premix reuse | isolated hc_step, B4 mode 0 | 8.946 -> 7.179 us per launch |
| E4 premix reuse | four interleaved 256-step B4 runs each | 16.1/16.1/16.0/16.0 -> 16.0/15.9/15.8/15.9 ms; median 16.05 -> 15.90 (~0.9%); profiled hc_step ~0.99 -> 0.80 ms per step |
| E4 quality | heldout 8,184 positions | KL 0.075210 -> 0.075337, PPL 8.8586 -> 8.8246 (float atomics elsewhere are not bit-reproducible run to run) |
| E17 alias reuse | three interleaved 512-step B4 runs, ctx ~4000 | 15.9/15.8/15.8 -> 15.7/15.7/15.6 ms; median 15.8 -> 15.7, paired mean saving 0.17 ms; hc_mix_t 1.04 -> 0.95 ms |
| E17 quality | heldout 8,184 positions, B8 | PPL 8.8512, KL top-256 0.075588, top-1 agree 0.8833 |
| E16 fixed-point exit | mixed B4 isolated | 6.34 -> 7.19 us per call, throughput flat at N=6144; rejected |
| E12 TPB4 | plogit 8192 prefill | below the 3% gate; rejected |

The session's final four-session profile reached about 101-108 tok/s per session; the retained HC change was
recorded as "HC premix ~0.9% B4".

## Tradeoffs and pitfalls

- Gate every change on bitwise output equality across every call mode before any timing: alias, non-alias and null
  inputs, differing `HcArgs`, B1/4/8, eager and graph replay (72 and 36 cases here). Whole-model KL is only a
  diagnostic, because the engine's float atomics already make whole-model runs differ slightly.
- Predicted savings were optimistic. E4 was predicted at 0.1-0.5 ms and E17 at 0.15-0.30 ms; measured 0.15 and
  0.10-0.17 ms. One-decimal-ms step timing is near the resolution of these gains, so interleave base and candidate
  runs and report every run.
- An exact early exit is correct but not free. Vote and branch overhead every iteration can exceed the saved
  iterations, and matrices that never hit a float fixed point pay it with no benefit.
- More tokens per block saves weight traffic but serializes tokens and shrinks the grid; it only fits large prompt
  chunks (the plan was >= 128 tokens) and lost even there.
- Moving work between kernels only to save launches does not pay when the launch floor is 1.5-2.4 us and the kernels
  are 7-12 us of real work. Measure the launch floor first.
- The same results folder holds `history-tail.md`, which is an Engram verify change (copy only the last n-1 history
  tokens instead of the whole context), not an HC change: 30,753 cases equal, ~300 us per step saved at 256K context
  in a local CPU screen, no whole-model gain claimed.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<./hyper-connection-sinkhorn-mix-kernels.md>)
- [Hyper-connection (HC) mix and combine fusion](<./hyper-connection-fusion.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
