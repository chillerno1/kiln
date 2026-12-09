---
id: price-moe-floor-from-timed-routing-bytes
name: Price MoE byte floors from the timed routing's actual streamed bytes
category: methodology
secondary_categories:
  - moe
summary: Compute the MoE floor from the bytes the timed routing actually streams (distinct local
  experts, and hot experts split into several jobs that each re-stream their weights), never from
  mean expert counts or one replay.
hardware:
  - H200 (sm_90a)
hardware_features:
  - HBM bandwidth
model_features:
  - MoE with skewed routing
  - expert-parallel local expert range
  - per-job weight streaming in a grouped W4A16 kernel
models:
  - Muse Spark challenge model (decode_layer and MoE boards)
bottleneck: memory bandwidth
related:
  - roofline-bytes-per-token-decode-model
  - retro-prediction-ledger-assumption-citations
  - hot-expert-grid-split
  - unique-expert-dedup-token-grouping
  - step-decomposition-vs-floors
  - speed-of-light-ceiling-audit
  - prefill-glue-byte-floor-audit
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: re-priced large-T floors to 74.7 / 113.7 / 152.6 us (d32 / v16 / v32); the bare weight
      stream sat only 4 / 5 / 10 us over them, closing a lever predicted at +4-5%
lineage:
  origin: Original to the project's Muse kernel team, learned from two mispricings (2026-10-26 and
    2026-10-29) and written as LESSONS 52 and 74 and MODEL.md invariant 12.
  credit:
    - the project team Muse kernel team
    - Muse Supervisor
  confidence: high
  source_urls: []
---

## What it does

A MoE layer's byte floor is the weight bytes it must stream divided by achievable bandwidth. It is tempting to
compute those bytes from the mean number of active experts per case. That is wrong in two ways. The timed inputs
route to a specific set of experts, which may be more or fewer than the mean, and a kernel that splits a hot expert's
tokens into several jobs streams that expert's weights once per job. The rule is to compute the floor from the
routing the benchmark actually times: count the distinct local experts, the routes, and the jobs per expert at the
build's job size, and charge the weights once per job.

## How it works

`work/decode-wf/okctl/bytes.py` loads the saved routing of each timed case and prints, per case: distinct local
experts, routes, the maximum routes per expert, and jobs. The job count is `sum(ceil(routes_e / job_tokens))` with
the build's job size (32 tokens at T <= 32, 64 above, 8 for skinny builds). Each job streams the expert's weights:
(512 phase-A units + 256 phase-B units) x 36,864 bytes per 16-row unit in the Muse W4A16 kernel. The floor is that
byte total over the measured HBM rate. For v32 (verify, batch 32) the timed routing had 22 experts in 23 jobs and
651 MB.

Two companion rules come from the same lessons:

- Any bandwidth or wave claim on a routed kernel states the active expert count and local route count of the same
  replay. Plans use the mean over the judge's seeds, never one replay.
- Every harness on decode or prefill runs each input through `reference.case_fields`, as the judge does. It sets
  `local_start` to the busiest 32-expert range; without it, `generate_input` defaults to experts 0-31 and the routing
  is not the judged one, and both sides do lighter MoE work. Dev C found this on 2026-10-26; it likely explained the
  local judge's decode +1.7% / prefill -5% offsets (fix 4a1297f).

## Why it fits the hardware and the model

At small T the MoE is weight-streaming bound on H200, so the floor is entirely bytes. Routing skew decides how many
distinct experts are touched, and the kernel's job split decides how many times a hot expert is re-read. Both depend
on the actual routing, not on its averages. The rule matters most for skewed routing and for kernels with a fixed job
size; for a kernel that streams each expert exactly once regardless of token count, only the distinct-expert count
matters.

## Results

- **2026-10-26 (LESSONS 52):** the d16 "42-point GEMM1 gap" came from an ncu replay that had 5 experts, while the
  timed seeds have about 7. The bs256 "82 tokens per expert" divided all routes instead of the local ones. Both
  claims were withdrawn.
- **2026-10-29 (LESSONS 74, MODEL.md invariant 12):** the Muse Supervisor priced the large-T MoE from the judge's
  mean expert counts (9 / 18.45 / 21.35) and called the kernel "38 us structure-bound", predicting a +4-5% lever. The
  timed routing had 11 / 17 / 22 experts, with a 100-token expert split into two jobs. Against those bytes the real
  floors are 74.7 / 113.7 / 152.6 us for d32 / v16 / v32, and the bare weight stream sat only 4 / 5 / 10 us over them.
  The remaining large-T excess (23 / 34 / 44 us) was dependency waits (~9-15 us), math (~10 us) and, at v32, per-stage
  x-slice copies (~12 us). A new streaming structure had little to gain; the candidates moved inside the existing
  kernel.

## Tradeoffs and pitfalls

- The rule was learned twice: lesson 52 existed when lesson 74's mispricing happened. Making `bytes.py` the required
  first step ("Check: run okctl/bytes.py on the routing first") is what turned it into a gate.
- A single ncu replay is one routing sample. Profile-derived byte counts must name the replay's expert count.
- Job splitting is a property of the build. Changing the job size changes the floor, so re-run the byte count per
  build.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Hot-expert grid.z split for skewed prefill](<../moe/hot-expert-grid-split.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Prefill glue kernel byte-floor audit and launch-shape tuning](<./prefill-glue-byte-floor-audit.md>)

<!-- END GENERATED REFERENCES -->
