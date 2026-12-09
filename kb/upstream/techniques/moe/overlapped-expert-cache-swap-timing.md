---
id: overlapped-expert-cache-swap-timing
name: Overlapping expert-cache swaps with the decode step
category: moe
secondary_categories:
  - offload-memory
  - launch-fusion
summary: Plan and run adaptive expert-cache swaps off the critical path (plan while the GPU runs the
  step or drafts, take swaps only once they are a window or two old, let copies land during the next
  window, or move swaps to a helper thread) instead of planning and copying between tokens; the
  effect is hardware-specific, so measure each switch per box.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K AVX-VNNI
  - 128 GB DDR4-3200
  - "Strata reports: RTX A4000, Tesla P100, RTX 3060, RTX 5070 (Windows), RTX 5090 Laptop (WSL2),
    RTX 4060 Ti on a DDR3 Xeon"
hardware_features:
  - CUDA side streams and events
  - pinned host arena as copy source
model_features:
  - MoE with adaptive VRAM expert cache
  - MTP drafting window
models:
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - adaptive-gpu-expert-cache
  - miss-burst-adaptive-swap-budget
  - multi-gpu-tiered-expert-placement
  - online-learned-expert-tiering
  - mtp-head-expert-placement
  - memory-placement-timing-noise
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Part of a combined local optimization pass (RTX 5090, synthetic 16-layer model): decode T=1
      4.07 -> 3.42 ms, draft x4 2.30 -> 1.66 ms, verify T=5 8.08 -> 6.22 ms; swap overlap not
      measured alone"
  - project: other:strata
    status: default
    date: ""
    result: "ADAPT_OVERLAP: A4000 +5.5 to +8.3%, P100 +4.4%, RTX 5070 Windows -2.6%, RTX 5090 Laptop
      -21%; ADAPT_LAG=2: P100 +3.5%, 5070 +0.2%, 3060 -1.3%, DDR3 box +7.9%; sm_86 default NOWAIT=1,
      LAG=2"
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: Moving the adapt step before the logits sync raised the CPU share of picks 22.9 -> 26.2% at
      the same swap count; cause not found
lineage:
  origin: Basalt (jesdga95) the tested revision, 'the lone slot ranks the next adaptive round's swaps
    while it waits on the drafts', for the qfnx planning overlap; Strata (Niko1221 / @coldniko and
    contributors) for the lag, no-wait, overlap and async switches. dsx's DSX_ADAPT_EARLY experiment
    is original to dsx.
  credit:
    - jesdga95 (Basalt)
    - Niko1221 / @coldniko (Strata) and Strata contributors
    - qfnx agents
    - dsx agents
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/jesdga95/basalt
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
---

## What it does

An adaptive VRAM expert cache swaps a few experts per token or per window: it decays usage counts, picks victims and
candidates, then copies the candidates from a pinned RAM arena into freed slots on a side stream. If that work happens
between tokens on the critical path (the host plans while the GPU idles, or the next step waits for copies to land),
it adds latency to every token. The technique is a family of timing choices that move the planning and the copies
into time that is already being spent on something else.

## How it works

**Plan during the step (qfnx, from Basalt).** The host runs swap planning (usage decay, victim and candidate
selection) while the GPU executes the current step, or while it runs the MTP draft chain. Copies start on the side
stream when planning finishes, and each swap commits on a CUDA event: the victim leaves the owner table before its
slot is overwritten, and the new expert enters only after its copy completes, so planning late never makes a token
read a half-copied expert. Basalt's version ranks the next adaptive round's swaps on the lone scheduler slot while it
waits on the drafts.

**Lagged swaps (`STRATA_ADAPT_LAG=2`).** A window uses swaps only once they are two windows old, so the copy for a
swap planned at window n has all of window n+1 to finish and window n+2 never waits on it.

**No-wait swaps (`STRATA_ADAPT_NOWAIT=1`).** The window does not wait for in-flight copies; it uses whatever has
committed. Default with LAG=2 on sm_86 and sm_60 in Strata.

**Overlap (`STRATA_ADAPT_OVERLAP=1`).** The adaptive tier's copies land while the next window runs, with the same
tokens. Only for one GPU with the whole arena in RAM, and not combined with `--adapt-async`, `--pipeline-windows`,
LAG or NOWAIT (set `STRATA_ADAPT_LAG=1 STRATA_ADAPT_NOWAIT=0` with it); never on a layer split.

**Async helper thread (`--adapt-async 1`).** Swaps move between windows on a helper thread. Not bit-exact, because
which experts are resident for a given token depends on thread timing.

**Early adapt (dsx `DSX_ADAPT_EARLY=1`, rejected).** dsx tried moving its adapt scan and swap launches ahead of the
logits device-to-host sync, to hide them in the roughly 0.55 ms of between-token host time.

## Why it fits the hardware and the model

The overlap pays when the swap copy is short next to the step and the copy engine is otherwise idle. It fails when
the copy competes with something the step needs: PCIe bandwidth for activation exchange, DRAM bandwidth that CPU
experts are reading, or (on a laptop GPU behind WSL2) a slow, contended host path. That is why the same Strata switch
gains 8% on one card and loses 21% on another. MTP drafting gives a natural window: the draft chain is
latency-bound, so the host has idle time to plan.

## Results

| Project | Switch | Conditions | Result |
|---|---|---|---|
| qfnx | plan overlapped with step / drafts | local RTX 5090, synthetic 16-layer model, combined with other changes | decode T=1 4.07 -> 3.42 ms, draft x4 2.30 -> 1.66 ms, verify T=5 8.08 -> 6.22 ms (not isolated) |
| Strata | `ADAPT_OVERLAP=1` | RTX A4000, 6 interleaved pairs each | Q2_0 16 GB 62.5 -> 66.2 tok/s (+5.9%); Q2_0 as 12 GB 51.3 -> 54.2 (+5.7%); IQ3_XXS 16 GB 48.6 -> 52.6 (+8.3%); IQ3_XXS as 12 GB 39.3 -> 41.5 (+5.5%) |
| Strata | `ADAPT_OVERLAP=1` | Tesla P100 / RTX 5070 Windows / RTX 5090 Laptop (WSL2) | +4.4% / -2.6% / 106.6 -> 84.6 tok/s (-21%) |
| Strata | `ADAPT_LAG=2` | 6 pairs | P100 (PCIe 3.0 x16) +3.5%, RTX 5070 +0.2%, RTX 3060 -1.3%; Xeon E5-2673 v3 DDR3 + RTX 4060 Ti x8 with 160 swaps per window +7.9% |
| Strata | `--adapt-async 1` | community report, RTX 3090 + Ryzen 5 5600X, arena | x1.07-1.11 decode, 12 of 12 prompts faster |
| dsx | `DSX_ADAPT_EARLY=1` | the test machine, RTX 3090 + i7-12700K | CPU share of picks 22.9 -> 26.2% at the same swap count (worse); opt-in, cause not found |

## Tradeoffs and pitfalls

- **Signs flip across cards.** The same switch gained 8% on an A4000 and lost 21% on an RTX 5090 Laptop. Strata ships
  per-architecture default sets (sm_86: NOWAIT=1, LAG=2; sm_70: OVERLAP=1) and leaves mixed switches out. Measure on
  the target box with interleaved pairs.
- **Lag costs freshness.** A two-window lag means the cache follows the conversation two windows later; on rapidly
  shifting routing this can cost hit rate.
- **Async is not bit-exact.** Helper-thread swaps make residency timing-dependent, so outputs can differ run to run
  when CPU and GPU expert kernels round differently.
- **Earlier is not always better.** dsx's early-adapt variant planned swaps before the logits were back, from usage
  that did not yet include the current token's picks; the CPU share rose and the cause was never pinned down.
- **Compatibility matrix.** Strata's OVERLAP excludes LAG, NOWAIT, async, pipelined windows and layer splits; the
  startup log names the state and why it cannot run.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>) — [Citation 1](<https://github.com/jesdga95/basalt>), [Citation 2](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [MTP-layer expert placement](<./mtp-head-expert-placement.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<../methodology/memory-placement-timing-noise.md>)

<!-- END GENERATED REFERENCES -->
