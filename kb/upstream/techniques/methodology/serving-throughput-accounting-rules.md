---
id: serving-throughput-accounting-rules
name: "Serving benchmark accounting: one timing boundary, separate counts, labeled evidence"
category: methodology
secondary_categories:
  - serving-system
summary: Before a serving measurement becomes a capacity number, fix one timing boundary (finite
  burst or steady-state window), count only completed output tokens inside it, record clients,
  engine sequences, containers and GPUs as separate counts, and label every profile field as
  measured, documented, boundary-adjusted or assumed, because window overcounting, fleet totals
  without a container count and per-stream rates passed off as aggregates each produced wrong
  capacity curves.
hardware:
  - RunPod L4
  - RTX 4090
  - L40S
  - H100; any serving fleet
hardware_features: []
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: other
related:
  - fleet-simulator-replay-calibration
  - head-to-head-baseline-engines
  - fair-cross-engine-benchmark-config
  - steady-state-median-step-reporting
  - ledger-audit-against-receipts
  - gpu-hour-vs-per-token-break-even
projects:
  - project: switchyard
    status: default
    date: 2026-10-12
    result: Older synthetic text runs overcounted responses finishing after the window cutoff; profiles
      keep a boundary-adjusted estimate (subtract C x O / T) instead of the raw rate. Receipt-photo
      fleet bursts of 2,722.6 and 3,591.4 output tok/s could not be assigned to one H100 because the
      container count was not captured.
  - project: switchyard
    status: default
    date: 2026-10-12
    result: Controller, agent and engine clocks are kept as separate boundaries and not subtracted
      without alignment; with 8 samples the nearest-rank p95 is reported as the maximum
lineage:
  origin: Original to Switchyard (Codex agents under the project's direction to calibrate the fleet
    simulator against cloud runs, 2026-10-12). The rules were written after the calibration work
    found counting errors in older Bullet Train / podtrain measurements.
  credit:
    - the project team
    - Codex agents (Switchyard thread)
  confidence: high
  source_urls: []
---

## What it does

A capacity curve for a serving profile (aggregate output tokens per second at each number of active requests) is
only as good as the measurements behind it. Switchyard's calibration notes collect the counting mistakes that had
crept into earlier fleet measurements and turn them into rules: pick one timing boundary, count the right tokens,
keep every count that describes the system separately, and label how each profile field was obtained. The point is
that a scheduler or simulator fed a wrong curve makes wrong buy and route decisions, and no amount of scheduler
tuning repairs that.

## How it works

**One timing boundary.** For a finite burst, divide successful output tokens by the complete burst wall time (first
client start to last client finish). For a steady-state window, count only events inside the window and document
warm-up, cutoff and drain. Never mix the two definitions. Switchyard's replay uses the burst definition: output tokens
from completed requests over the whole workload's elapsed time, and a run that does not finish uses the full
simulation horizon as its denominator, so a policy that only completes the easy part of a burst cannot look fast.

**Correct a known window overcount instead of hiding it.** The older synthetic text runs (about 500 input and exactly
200 output tokens, 32 engine sequences saturated by up to 64 clients) counted some responses that completed after the
cutoff. Without completion timestamps the raw result cannot be repaired, so the profile keeps a boundary-adjusted
estimate: for a window of `T` seconds, `C` clients and fixed `O` output tokens, subtract at most `C x O / T` from the
reported rate, which assumes one unfinished response per client was overcounted. The original observation is kept
next to the adjusted one.

**Separate counts.** Client concurrency, active engine sequences, containers and GPUs are different numbers. 64
clients can saturate an engine that admits 32 sequences, and a managed endpoint can spread those clients over an
unknown number of containers. The receipt-photo bursts recorded 2,722.6 and 3,591.4 output tokens per second for the
fleet, but with no container count those rates say nothing about one H100. A result from a fleet of three GPUs does
not give one GPU's rate unless per-GPU output totals were recorded.

**Labels per field.** Each profile carries `evidence` and `source`, and the text keeps four categories apart:
measured (raw observations of an identified configuration, used only for the fields the experiment observed),
documented (a reported aggregate without raw samples, a restricted calibration point), boundary-adjusted (an
arithmetic correction of a known counting limit) and assumed (unmeasured coefficients, prices, curves). A profile can
have measured startup and assumed throughput at once, and a quoted rental price does not establish inventory.

**Configuration identity.** A calibration point records model and checkpoint revision, precision and quantization,
engine and dependency versions, processor settings, accelerator count and type, active-sequence and context limits,
adapter mix, input shape, output limits and cache state; for images, dimensions or megapixels and the processor's
resize limits. Adding the observed image-token count to a text profile does not make it a vision profile.

**Do not manufacture rates.** A benchmark's aggregate `in_tok_s` whose denominator includes generation is not a
prompt-processing speed. A stream's median decode rate is not a fleet rate, and per-answer decode medians are not
multiplied by client count to invent an aggregate. Subtracting separately computed queue and TTFT medians does not
recover prefill time. Training token rates are not inference rates. Fit curves only within the sampled batch sizes;
one saturated point does not give the low-concurrency end.

**Clocks are boundaries too.** The native RunPod receipts keep three clocks: the controller's monotonic clock for
allocation and client first content, the agent's clock for hydration milestones, and the engine's own process clock
for `http_listening`. `agent_listener_allocation_s` is the first successful agent HTTP observation through the
provider proxy, not when the agent bound its socket. Values from different clocks are not subtracted without an
explicit timestamp alignment. Reports measure the whole client, runtime and provider path, not GPU kernels, and token
counts for unfinished streams are estimates from tokenizing streamed text, while final usage comes from the engine.

**Small samples.** With eight samples the nearest-rank p95 is the maximum, and the reports say so. Repeated seeds of
a deterministic replay with sequential startup samples show reproducibility, not confidence intervals.

## Why it fits the hardware and the model

These rules matter most for small models on rented GPUs, where throughput depends heavily on concurrency, prompt
length and proxy overhead, and where the same model is served by several engine builds and cache states. A single
headline number per GPU name hides all of that.

## Results

The rules changed what the simulator's example catalog may claim. The documented RTX 4090 points (3,373 output
tokens/s for 0.8B and 2,449 for 2B, single GPU, 32 clients, raw sample counts and duration unavailable) enter only as
one labeled aggregate point each, with the lower-concurrency curve left as estimated interpolation. The default A6000,
comparative H100/H200 and all vision capacities stay labeled as assumptions. The cloud-replay gate that checks the
calibrated simulator against held-out workloads (20% on throughput and p95 TTFT) failed 10 of 24 cases, and the
report keeps those residuals visible rather than replacing capacity curves with per-case measured rates (see
[fleet-simulator-replay-calibration](<../serving-system/fleet-simulator-replay-calibration.md>)).

The same split showed up in a cost estimate (Codex Switchyard thread, 2026-10-12): an older local BF16 burst on an
RTX 5090 (551-739 output tok/s at $1.19/h) gave $0.45-0.60 per million output tokens, while the measured RunPod RTX
4090 burst (164 tok/s at $0.894/h including disk) gave $1.52 and the accuracy-checked F32 benchmark (180 tok/s) $1.84.
The agent reported the first as optimistic, since those bursts had only approximate parity, and recommended budgeting
on $1.50-2.00 per million.

## Tradeoffs and pitfalls

- The boundary adjustment is a bound, not a proof that every client caused the error. Exact completion timestamps
  are the only real fix; capture them in every new harness.
- Adapter calibration: the historical mixed-adapter factor compares a four-adapter workload with a matching base
  workload after the same boundary correction. Using it for two, three or other adapter counts is unmeasured.
- Startup samples from priming runs that deliberately met new worker types overstate the build fraction of ordinary
  traffic. Keep normal-restore and forced-build scenarios separate.
- When a startup sample already includes image and weight download, adding those bytes again as hydration counts
  them twice.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Deterministic GPU-fleet simulator calibrated by cloud replay](<../serving-system/fleet-simulator-replay-calibration.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Break-even between a rented GPU and per-token hosted inference, and hybrid routing by coverage](<../serving-system/gpu-hour-vs-per-token-break-even.md>)

<!-- END GENERATED REFERENCES -->
