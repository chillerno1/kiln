---
id: pin-prepare-time-autotune-choices
name: Pin load-time timing-picked route choices
category: methodology
secondary_categories:
  - serving-system
summary: When a submission or engine picks kernels, routes or chain policies by timing candidates at
  load time (prepare()), record the picks from a clean run and hard-code them per shape, because
  event timing on the scoring box, under a profiler or on a different node flips some prepares to a
  slower fallback and makes scores unstable.
hardware:
  - H200 (sm_90a)
  - any CUDA GPU
hardware_features:
  - CUDA event timing
  - CUDA graphs
  - PDL overlap
model_features: []
models:
  - Muse Spark challenge model (decode_layer, BF16 projection board, MoE board)
bottleneck: other
related:
  - parameter-autotune-search-loop
  - aa-calibrated-keep-rule
  - judge-contract-model
  - cublaslt-offline-algorithm-search
  - memory-placement-timing-noise
  - local-judge-replica
  - contest-rules-gray-area-review
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Tuner flipped on 1 of 9 prepares (T=1), a flip costing 1.4-3.8 us per case; BF16 board:
      unpinned files scattered +-4-7% per shape between official and local runs, the first pinned
      file held A/A within +-0.6% and scored 1.581 as predicted"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "pinning every route: full 1.003331, fresh 1.004660, Quick 1.0087 (VkaZas called it the
      largest decode win of the day)"
lineage:
  origin: Timing candidates in prepare() and pinning per (T, matrix) came from vjeux's public okc-2026
    pipeline, which the team's files descended from; the warning that prepare-time tuning mispicks
    on the judge box and that pinning it pays came from competitors VkaZas and nikebp on the
    competition forum; the A/A stability gate that rejects timing-picked files is the team's
    own (hj keep rule).
  credit:
    - vjeux (Christopher Chedeau)
    - VkaZas
    - nikebp
    - alygg77
    - the project's Muse team and hj loop
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

A tempting way to handle many shapes is to let the program decide at load time: for each token count T and each
matrix, time two or three candidate kernels (cuBLAS, a custom kernel, a Triton split-K) with CUDA events and keep the
fastest. In the Muse Spark Open Kernel Challenge, entries did this inside `prepare()`, which runs untimed before
scoring. The problem is that the choice then depends on the timing environment: near-ties, a noisy neighbour, a
profiler or a different node can flip one prepare in several to the slower path, and the scored run inherits it. The
rule is to pick once from a clean run, write the picks into the source per shape, and time at load only what
genuinely varies by machine.

## How it works

1. **Find every timed choice.** In the team's alygg77-derived decode file these were: the chain policy
   (`compose_graft_enabled`, `compose_boundary_warps`) chosen by 32-rep event timing with a 0.4 us hysteresis for
   T = 16/32/128/256 (only T = 1 and 8 were pinned), the dense backend tuner (`mm_pick`, `graft_lt`), which timed
   its candidates whenever there were two or more, and the glue-path tuner that timed CUDA vs Triton glue per T.
2. **Dump the picks from a clean prepare()** (no profiler, idle GPU) and check them against the graphs you
   measured (every measured nsys graph used the graft path).
3. **Hard-code them.** In the outermost `prepare()`, set `st['compose_graft_enabled'][T] = True` and
   `compose_boundary_warps[T]` to the recorded `st['compose_selection']` value for all six T; do the same for
   `mm_pick` and `graft_lt`. In the BF16 board lane the dense route was pinned as `pr=bfpf` at T = 1/8/16.
4. **Gate on stability.** The hj loop's keep rule 5 runs the candidate three times against an identical copy of
   itself (A/A) and requires every run within +-1%. A file that picks routes by timing in `prepare()` fails it. A
   separate stability keep accepts a pinning or determinism change if A/A is within +-0.5%.

## Why it fits the hardware and the model

The candidates for a given shape are often within a microsecond or two of each other on H200, so a 32-rep event
timing has a real chance of picking wrong, and the cost of a wrong pick at small T (1.4-3.8 us on a ~75-120 us case)
is larger than most kernel edits gain. Timing in isolation also misjudges kernels that run overlapped in the real
graph: vjeux noted that pins were needed because the isolated tuner cannot see PDL overlap (reported in the harvest
record; not re-verified). Pinning costs nothing when the box matches the one the picks came from; when the hardware
really differs, re-record.

## Results

**Flip rate and cost (decode-wf lane, local H200).** Flips were observed on 1 of 9 prepares, at T = 1 only.
Controlled same-process A/B of the two dense-route forms (us):

| Case | Fused (pinned) | Separate (fallback) | Saving if the tuner had flipped |
|---|---:|---:|---:|
| decode 1 sliding | 75.6 | 77.4 | 1.8 |
| decode 1 full | 82.8 | 84.2 | 1.4 |
| verify 1 sliding | 117.5 | 121.3 | 3.8 |
| decode 16 sliding | 118.9 | 119.9 | 0.9 |
| verify 16 sliding (T = 128) | 236.0 | 244.5 | 8.4 (hypothetical, never observed) |

Head-to-head against a base whose prepare had already picked the fused form, the pinned file read +0.17% geomean,
inside bias: pinning only helps when the tuner would otherwise flip. Its value is variance protection.

**Profiler sensitivity.** A teardown on 2026-11-01 found that running under ncu flipped the T16/T32/T128 chain policy to
the fallback `_boundary1` / `_route*` / `_boundary2` nodes, so the choice depends on its environment and the judge
box could make the same flip.

**BF16 projection board.** Unpinned files scattered +-4-7% per shape between official and local runs. The first file
with pinned routes held A/A within +-0.6% (cold prepare 72 s) and scored 1.581, as predicted.

**Competitors (guild forum).** VkaZas (t/120 c3, t/125 c2) called pinning the prepare-time tuner for 33 <= T <= 128 "the
largest decode win of the day", ahead of every kernel edit (no percentage given). nikebp (t/120) measured the T = 1
MoE row at 29.7 us against VkaZas's 22.4 us on md5-identical alygg77 files, and VkaZas attributed the gap to the
tuner's pick.

**A related silent failure (MODEL.md invariant 14).** A variant can switch the candidate onto a fallback path without
failing. cand58's fold made the CUDA glue path time slower at T <= 8, so prepare's tuner chose Triton glue (+15 us,
still correct) and the fold never executed in the A/B. A result far outside its prediction should get a kernel trace
and a look at the tuner log.

**Muse decode layer (Nov 1, 2026).** Following VkaZas's report that pinning every route was "the largest decode win of the day", trunk pinned all 128 route choices and measured full 1.003331, fresh 1.004660, Quick 1.0087.

## Tradeoffs and pitfalls

- Pins are box-specific. A pick recorded on one H200 node may be wrong on different silicon, clocks or driver; keep
  the recording step scripted so picks can be refreshed.
- Record from a clean run. Picks taken under ncu or nsys, or with another process on the GPU, are the mispicks you are
  trying to avoid.
- Untuned shapes: vjeux's pipeline tuned with synthetic activations only, and an untuned T took the next bucket's
  choice. Pin every scored T explicitly.
- A tuner that skips a candidate when it throws hides broken kernels; log which candidate won and why.
- Whether per-node autotuning inside `prepare()` is within contest rules was treated as a gray area by the team's
  strategist and not proposed further.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Typed parameter autotuning loops over kernel knobs](<./parameter-autotune-search-loop.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)

<!-- END GENERATED REFERENCES -->
