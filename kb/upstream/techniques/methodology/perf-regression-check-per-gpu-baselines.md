---
id: perf-regression-check-per-gpu-baselines
name: Quick perf regression check against per-GPU baselines
category: methodology
secondary_categories: []
summary: A ~3-minute script reruns the engine's quantized-matmul, attention and linear-attention
  microbenchmarks and short serving load tests (best of two), compares each number with a stored
  baseline for the GPU model it runs on, and fails only when a metric is worse than its tolerance on
  a second measurement too.
hardware:
  - RTX 5090 (sm_120a)
  - any CUDA GPU
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B Q4_K_M
  - Qwen3.5-9B Q4_K_M and BF16
  - Qwen3.8-27B UD-Q4_K_XL
bottleneck: other
related:
  - interleaved-paired-ab-order-swap
  - exclusive-gpu-lock-idle-check
  - achievable-rate-reference-microbenchmarks
  - aa-calibrated-keep-rule
  - golden-reference-kernel-parity-gates
  - per-arch-native-build-targets
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "32-metric baseline on the RTX 5090; kernels fail at >8% slowdown, end-to-end load at >6%,
      confirmed by a re-run; closes GitHub issue #10"
lineage:
  origin: Original to pocket-engine (the project team filed GitHub issue
  credit:
    - the project team
    - pocket-engine Claude sessions
  confidence: high
  source_urls: []
---

## What it does

pocket-engine (the project's Rust + CUDA Qwen3.5 server) has per-format, per-row-count kernel paths and per-GPU tuning
tables, so a change that speeds up one shape can quietly slow another, or slow a GPU nobody tested. the project's GitHub
issue #10 asked for "a frozen, quick (~3 min) benchmark that runs after every change: quantized matmuls, attention
and linear-attention kernels, and a short load test, compared against a stored baseline with a tolerance. Changes
that regress past the tolerance do not land." `scripts/perf_check.py` is that check.

## How it works

**Metrics.** A table maps each metric group to (lower is better?, tolerance, required model file, function):

| Group | What it runs | Keys |
|---|---|---|
| `linear.q4_k`, `linear.q5_k`, `linear.iq4_xs`, `linear.q6_k` | `pocket-engine bench-linear` on one real tensor of Qwen3.8-27B UD-Q4_K_XL per format (e.g. `blk.3.ffn_gate.weight`), at rows 1, 16, 64, 512, 2048 | per-row-count microseconds; the int8 path from 16 rows when the format has one, else the tiled path, i.e. the path the engine itself takes |
| `attn` | `bench-attn --group 4/6 --tokens 4096` | prefill attention time (us) |
| `gdn` | `bench-gdn --chunk --tokens 4096` and `--seqs 64 --tokens 1` | chunked prefill and 64-sequence decode for Gated DeltaNet |
| `load.9b_q4km`, `load.0.8b_q4km`, `load.9b_bf16` | starts `pocket-engine serve` on port 8799 with `--max-seqs 64`, runs `scripts/load.py` with `LOAD_CASES=1:16,16:96,64:192` and `LOAD_BURST=0` | output tok/s at concurrency 1, 16, 64 (the BF16 run only at 16 and 64) |

Kernel tolerance is 8% (`KERNEL_TOL = 0.08`), end-to-end 6% (`E2E_TOL = 0.06`). Metrics whose model files are absent
are skipped, so the check runs on machines with a subset of models.

**Baseline per GPU.** The baseline file name comes from `nvidia-smi --query-gpu=name`, lowercased and slugified:
`scripts/perf/nvidia-geforce-rtx-5090.json`. `--save` merges the current numbers into it. Each GPU model gets its own
file, so a 4090 or an H100 is compared only with itself.

**Measurement.** Each group runs twice and keeps the best (min for times, max for throughput). Before anything,
the script refuses to run if another process holds more than 1 GB of GPU memory ("timings would be off").

**Two-strike failure.** A metric is "worse" if its relative change exceeds the group's tolerance. If any are,
the script re-measures only those groups (again best of two) and keeps a metric as a regression only if it is still
over tolerance. It prints baseline, now and percent change per metric, flags REGRESSION, and exits 1 if any remain.
`--only PREFIX` runs a subset.

`load.py` gained `LOAD_CASES` (comma-separated concurrency:max_tokens cases) and `LOAD_BURST` in the same commit so
the load test can be cut down to a short subset.

## Why it fits the hardware and the model

Kernel paths in pocket-engine switch by row count (tiled at small M, int8 tensor cores from 16 rows) and by quant
format, and serving throughput depends on batching across up to 64 sequences. Benchmarking each format at five row
counts plus three concurrencies covers the switch points where regressions hide. Per-GPU files matter because the
engine ships per-GPU tuning tables; a number that is a regression on a 5090 says nothing about another card.

## Results

The 5090 baseline (32 metrics) as committed, for scale: `linear.q4_k` 34.2 / 36.0 / 61.2 / 324.2 / 1,211.2 us at rows
1 / 16 / 64 / 512 / 2048; `linear.q6_k` 20.5 us at row 1; attention prefill 4,096 tokens 1,160 us (group 4) and 2,040 us
(group 6) (the bench prints ms; the script converts to us); GDN chunk 4,096 tokens 796.8 us, decode 64 seqs 108.1 us; serving Qwen3.5-9B
Q4_K_M 179.2 / 1,629.3 / 2,453.9 tok/s at concurrency 1 / 16 / 64; Qwen3.5-0.8B Q4_K_M 767.4 / 6,911.9 / 11,857.9
tok/s. The record lists it as the gate for changes; no specific caught regression is recorded in the sources read.

## Tradeoffs and pitfalls

- Tolerances are wide (6-8%) because best-of-two on a shared workstation still varies a few percent; the check
  catches real regressions, not 1-2% drifts. Use paired, interleaved A/B runs for small changes.
- A single noisy run should not block a change, hence the re-measure before failing; without it a check this loose
  still flakes.
- Other GPU tenants poison timings; the >1 GB memory guard catches the obvious case but not a light co-tenant.
- Baselines go stale when a change is an intended improvement; re-save with `--save` after landing it, or the next
  regression hides inside the old margin.
- Skipped metrics (missing model files) pass silently; check the printed list.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)

<!-- END GENERATED REFERENCES -->
