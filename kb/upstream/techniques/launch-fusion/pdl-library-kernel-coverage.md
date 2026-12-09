---
id: pdl-library-kernel-coverage
name: PDL coverage for library and glue kernels (cuBLASLt, JIT norms)
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - methodology
summary: Every kernel in a PDL chain that is not itself PDL-launched (a torch-launched cuBLAS nvjet
  GEMM, a Triton or SGLang norm) restores a full launch gap of roughly 0.4-1.1 us; close those edges
  by replacing small glue kernels with PDL-launched CUDA kernels and by checking whether library
  GEMMs carry PDL instructions and are actually launched with the programmatic attribute.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PDL griddepcontrol (SASS ACQBULK / PREEXIT)
  - cudaLaunchAttributeProgrammaticStreamSerialization
  - cuBLASLt nvjet runtime-generated kernels
  - CUDA graphs
model_features:
  - decode layer with small norm / glue kernels between dense GEMMs
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model, decode_layer)
bottleneck: latency/launch
related:
  - pdl-edge-selection-co-residency
  - pdl-trigger-wait-placement
  - pdl-chain-vs-megakernel
  - cublaslt-offline-algorithm-search
  - cublaslt-hard-to-beat-dense-bf16-m128
  - fused-residual-add-rmsnorm
  - early-pre-expert-norm
  - trtllm-decode-schedule
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v67 vs v63: d1 sliding 79.97 -> 78.58 us, d1 full 86.83 -> 85.06 us, geomean x1.0042; with
      v69, scored 1.947x vs 1.915x"
  - project: muse-kernel
    status: planned
    date: 2026-10-26
    result: "audit: nvjet nodes are not PDL-launched; priced at ~0.4 us x ~3 edges = ~1.2 us per >=
      16-token shape, ~0.3-0.4% of decode_layer; low priority, not built"
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: five full-dependency edges in v32s, ceiling about 0.4 board % (inference in the gap map)
lineage:
  origin: Original to the Muse decode_layer lane (Dev 5 / Dev A for v67, Dev 6 for the cuBLASLt PDL
    audit, SASS inspection of libcublasLt). The cuBLAS capability itself is NVIDIA's, announced in
    the CUDA 13.0 Update 1 release notes.
  credit:
    - the project's Muse team (decode_layer devs)
    - NVIDIA cuBLAS
    - infraax (chain-break observation)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html
    - https://github.com/infraax/okc-kernel-challenge
---

## What it does

A PDL chain is only as good as its weakest edge. If one kernel in the graph is launched without the programmatic
stream serialization attribute, or never executes `griddepcontrol.launch_dependents`, the next kernel cannot start
early: it waits for full completion plus a normal launch. In a hand-tuned decode graph these holes are usually not in
the team's own kernels but in borrowed ones: a Triton norm, an SGLang fused norm, or a cuBLASLt GEMM launched by torch.

The technique is to find every non-PDL edge and close it: replace small glue kernels with PDL-launched CUDA versions,
and for library GEMMs, check both whether the library's kernels contain PDL instructions and whether they are actually
launched with the attribute in your graph.

## How it works

**Finding the holes.** Two signals, both used by the Muse team:

- **Timeline gaps.** In an nsys or `%globaltimer` timeline of one graph replay, a PDL-launched node shows a negative
  gap into its predecessor (it started before the predecessor ended). A non-PDL node starts after it. In Muse's
  audit, every gemv12 and moe_gemm PDL node showed a negative gap, while the 28 nvjet nodes that follow a main-stream
  kernel started -1.25..+0.93 us after it (mean +0.41 us); their negative gaps were side-stream overlap, not PDL.
- **SASS.** `griddepcontrol.wait` appears as `ACQBULK` and `griddepcontrol.launch_dependents` as `PREEXIT`. Muse's v65
  was dropped before building because cuta's SASS already showed `PREEXIT` twice. A kernel without `PREEXIT` never
  releases its successor early; SGLang's `fused_norm_residual` (sgl_kernel) never calls `launch_dependents`, so a PDL
  pooler behind it starts only at the norm's exit.

**Glue kernels: replace and PDL-launch (v67).** The pre-expert rmsnorm was a Triton kernel, so the edge into it and
out of it were plain launches. v67 replaced it with a small CUDA `rmsnorm_pdl` kernel launched with
`cudaLaunchAttributeProgrammaticStreamSerialization`, which triggers at entry; GEMM1 behind it is PDL-launched too. The
earlier attempts to remove that dependency point by folding the norm into a neighbour (v57c into the pooler epilogue,
v66 and v66b into GEMM1 consumers, v68 into the unpooler) all lost; PDL-launching it was the only change at that point
that paid.

**Library GEMMs: capability vs launch.** Inspection of `libcublasLt` 13.8 for sm_90 found PDL instructions
(`ACQBULK`/`PREEXIT`) in 2,918 of its 7,595 static kernels (for example its `splitKreduce`), and its strings include
`ProgrammaticGridSyncSupport` and the `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_*` launch attributes. NVIDIA's CUDA 13.0
Update 1 release notes say "PDL is now supported in some cuBLAS kernels for architectures sm_90 and above ... when
executed alongside other PDL kernels", with no API or flag documented. But the nvjet kernels that win the Muse shapes
are generated at runtime and are not in the static binary, so their capability cannot be read from SASS. The suggested
cheap check was `CUBLASLT_LOG_LEVEL=5` on one layer replay, looking for `programmaticStreamSerializationAllowed` on
the nvjet launches.

Closing a library edge needs one of: launching `cublasLtMatmul` yourself on a stream with
`cudaLaunchAttributeProgrammaticStreamSerialization` set (whether cuBLASLt honors a stream attribute was not known),
or replacing the library GEMM at those shapes with your own PDL-capable kernel (Muse moved o at T <= 8 to its CUTLASS
`cuta` kernel, which has GDC/PDL support, in v63).

## Why it fits the hardware and the model

On H200 an empty PDL boundary costs about 0.56 us, and a non-PDL edge leaves a launch gap of about 1.1 us at the d1
shape (the Muse ring probe, LESSONS 49). A batch-1 decode layer has 15-20 kernels, so three or four non-PDL edges are a few
microseconds against a ~80-130 us layer: small, but the same size as most remaining levers. The cost shows at one
token and fades at T = 8, where the predecessor's own tail covers the launch gap.

## Results

| Change | Conditions | Result |
|---|---|---|
| v67: PDL-launched CUDA rmsnorm replacing Triton | H200 decode_layer, vs v63, 74 checks | d1 sliding 79.97 -> 78.58 us (x1.0174), d1 full 86.83 -> 85.06 us (x1.0154); other 10 shapes x0.998-1.005; geomean x1.0042 |
| v67 okc check | judge-like | 1.950x (11.60 ms, CI 1.921-1.979, 13/13) |
| v69 (= v67 + unpooler m1 plan S=4) scored | judge | 1.947x (11.62 ms, CI 1.917-1.976), +1.7% over 1.915x |
| CUBLASLT_LOG_LEVEL=5 audit (sub_v41, decode 16 / verify 32) | H200 | inconclusive: 924 log lines with API and heuristic calls only, no launch attributes, nothing matching "programmatic" |
| Timeline audit of nvjet nodes | 28 nodes, replay 1 | start -1.25..+0.93 us after predecessor, mean +0.41 us: not PDL-launched (torch does not set the attribute) |
| Price of closing nvjet edges | attention -> o, norm -> pooler, finalize -> unpooler | ~0.4 us each, ~1.2 us per >= 16-token shape, ~0.3-0.4% of decode_layer |

External observations: infraax's T = 1 trace reached 13 of 16 PDL edges and noted that "library kernels (cuBLAS,
SGLang) still break the chain"; without PDL, 20 launches cost about 7 us of gaps in their breakdown. A guild post
(prateekm1007, cited in sweep-1101-web.md) reported that in the judge's per-shape profile, shapes served by cuBLAS
carry +2.0-2.5 us of non-kernel time against -0.7..+0.5 us for a team's own single kernels.

**Muse decode layer (Nov 2-3, 2026).** NCU on the cuBLASLt nvjet graph nodes showed no ACQBULK, PREEXIT or GRIDDEPCONTROL. The 1103 gap map counted five full-dependency edges in the v32s graph (QKV -> attention, attention -> O, boundary 1 -> pooler, MoE -> finalize, finalize -> unpooler); nodes behind them start with no prelaunch (-0.06 to +0.25 us) and several open 3-3.5 us low-DRAM windows.

## Tradeoffs and pitfalls

- **Capability is not launch.** A library kernel can contain `PREEXIT`/`ACQBULK` and still be launched without the
  programmatic attribute by the framework, in which case the edge is a full dependency. Check the timeline, not the
  library binary.
- **The log level may not tell you.** `CUBLASLT_LOG_LEVEL=5` printed API and heuristic calls but no launch
  attributes, so it could not answer the question.
- **Runtime-generated kernels hide from SASS inspection.** nvjet kernels are not in the static `libcublasLt` binary.
- **Library version matters.** PDL in cuBLAS kernels needs cuBLAS >= 13.0 Update 1; check which libcublas the
  framework wheel bundles (the Muse judge image used torch 2.14.1+cu130) before planning around it.
- **Writing your own small kernel can cost more than the gap.** Our own `boundary_cluster` kernel that could trigger
  was 4.2 us against SGLang's 2.0 us, so replacing the SGLang norm to gain a trigger was killed on paper. Replace a
  library kernel only when your PDL version is within the gap of its speed.
- **Fold attempts often lose to PDL.** Four separate folds of the rmsnorm dependency into neighbours lost (per-stage
  barriers, per-fragment loads, epilogue cost of 1.1-1.5 us of the ~1.7 us dependency point); PDL-launching the
  separate kernel won.
- The gain is visible at d1 and not at v1 (T = 8), where the pooler's tail already covers the gap.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [CUDA Toolkit 13.0 Update 1 - Release Notes — Release Notes 13.0 documentation](<https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)

## Related techniques

- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<../gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<./early-pre-expert-norm.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)

<!-- END GENERATED REFERENCES -->
