---
id: pdl-edge-selection-co-residency
name: "Which PDL edges pay: grid size, token count and co-residency"
category: launch-fusion
secondary_categories:
  - methodology
  - low-level-gpu
summary: A PDL edge only pays when the predecessor is latency-bound on few SMs and the successor's
  early CTAs can be resident on SMs the predecessor leaves idle; otherwise the successor's waiting
  CTAs slow the predecessor. Gate PDL to small grids and small token counts, keep library kernels
  and late-triggering predecessors in mind, raise the shared-memory carveout of predecessors so
  big-smem successors fit, and skip it at prefill.
hardware:
  - H200 SXM (sm_90a)
  - B200 (sm_100a, TRT-LLM published)
hardware_features:
  - PDL griddepcontrol.launch_dependents / wait
  - SM co-residency (smem and register limits)
  - unified L1/shared-memory carveout
  - prefetch.global.L2
  - prefetch.tensormap
  - CUDA graphs
model_features:
  - batch-1 to 8-token decode layer with many small kernels
  - MoE pooler / router / GEMM1 chain
models:
  - "{'Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model': 'decode_layer'}, prefill_layer,
    bf16_proj boards; serving verify graph)"
  - DeepSeek-R1 (TRT-LLM published)
bottleneck: latency/launch
related:
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - pdl-chain-vs-megakernel
  - pdl-library-kernel-coverage
  - pdl-in-decode-attention
  - trtllm-decode-schedule
  - side-stream-graph-branches
  - async-pdl-race-bug-classes
  - l2-prefetch-survival-microbenchmark
  - pin-prepare-time-autotune-choices
  - launch-bounds-register-cap-occupancy
  - cluster-occupancy-query
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "kept edges: qkv->attention gated to <= 36 CTAs (d1 sliding -1.6 us, v1 sliding -1.7 us);
      unpooler->boundary v59 -1.5..-2.7 us; attention->o on cuta v63 -1.6..-2.9 us; v69 scored
      1.947x vs 1.915x"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: v43a +0.6/+0.8 us; v64 +1.8 us d1 full; g1pre x0.986-0.991; v62 ~+0.4% under the kill line;
      prefill v38 turn-4 sliding +52 us; pre-warm +~1 us
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: unmeasured; guessed +0.15-0.3%; 0 hits in our files
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: verify-graph PDL estimated +0.033 score, dropped; AN made the sliding chain 1.00 us slower
      than plain, killed
lineage:
  origin: "The co-residency rule and edge map are original to the Muse decode_layer lane (Dev A, Dev
    5, Dev 1, Dev B). The stated precondition matches NVIDIA TensorRT-LLM PR #20625; the token-count
    gate matches vjeux's PDL_MAX_T = 32 and lee101's T <= 8; the shared-memory carveout comes from
    ZhimaoL's sglang fork."
  credit:
    - the project's Muse team (decode_layer devs)
    - NVIDIA TensorRT-LLM
    - vjeux (Christopher Chedeau)
    - infraax
    - lee101
    - ZhimaoL
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/ZhimaoL/sglang
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Programmatic dependent launch lets a successor kernel's CTAs start before the predecessor finishes, so their launch,
prologue and weight loads overlap the predecessor's tail. Turning it on for every edge in a decode graph does not
work: some edges get faster, others get slower. This page is the rule the project's Muse decode_layer team derived from an
edge-by-edge A/B on H200, plus the external sources that agree with it, so a new engine can pick its PDL edges without
repeating the sweep.

The rule: **an edge pays only when the predecessor is latency-bound on few SMs and the successor's early CTAs can sit
on SMs the predecessor leaves idle.** When the predecessor occupies most SMs, triggers late, or the successor cannot
fit beside it, the successor's resident waiting CTAs compete with the predecessor for SM slots, L2 and HBM, and the
edge loses.

## How it works

**Mechanics that make co-residency the deciding term.**

- A dependent grid launches only once every CTA of its predecessor has started (TRT-LLM PR [#20625](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)'s stated
  precondition), and then only onto SMs with free shared memory, registers and thread slots.
- Once resident, a successor CTA that has streamed its weights and hit `griddepcontrol.wait` holds its shared memory
  (often ~200 KB on a weight-staged GEMM) and its HBM and L2 traffic overlaps the predecessor's last wave.
- If the predecessor runs a CTA on every SM with big shared memory (cuBLAS split-K, a persistent MoE GEMM, a router
  grid), a weight-staged successor cannot become resident until the predecessor ends, and PDL hides only the
  ~0.4 us exit-to-launch gap.
- An SM's shared-memory configuration is fixed while any CTA is resident on it (the driver behavior the carveout idea
  rests on, inferred from ZhimaoL's fit arithmetic and not verified by us). A successor needing more than the current
  configuration waits for the SM to drain.

**The edge map** (Muse decode_layer at d1/v1, T <= 8, after v63; CTA counts from the launch plans):

| Edge (pred -> succ) | Pred CTAs / trigger | Succ pre-wait work | Outcome |
|---|---|---|---|
| qkv gemv12 -> attention (sliding: layer fa) | 72 / entry | fa prologue | kept (Dev 1, v32pdl) |
| qkv gemv12 -> attention (full: kind 9) | 72 / entry | prologue | v64 killed, +1.8 us |
| attention -> o (cuta) | 16 (d1 sliding) - 128 (full) / after cache reads | weight TMAs | v63 kept, -1.6..-2.9 us |
| o cuta -> norm (SGLang) | 128 / triggers (PREEXIT in SASS) | SGLang PDL prologue | already chained |
| norm -> pooler gemv12 | 8 x T (cluster) / mid-kernel, near its end | none | v53 / v62 killed, ~+0.4% |
| pooler -> rmsnorm -> GEMM1 | 132 / entry; rmsnorm T CTAs / entry | GEMM1 routes before waiting, weights after | g1pre (weights before wait) killed |
| GEMM2 -> finalize -> unpooler | finalize T CTAs / entry | unpooler weights | kept (Dev 2) |
| unpooler -> boundary | 64 / entry | s, alpha, beta, nw | v59 kept, -1.5..-2.7 us |

Reading it: attention at d1 sliding runs 16 CTAs, leaving 116 of 132 SMs idle for o's weight TMAs, so v63 paid. A
72-CTA qkv GEMV leaves only 60 SMs for 128 attention CTAs, so v64's early attention CTAs shared SMs with the
latency-bound GEMV and slowed it by more than the hidden prologue saved. The norm -> pooler exception has a small
8-CTA predecessor but still did not pay, because SGLang's norm triggers mid-kernel near its end, so the window was
short. At v16/v32 every predecessor runs 64-128+ CTAs except rmsnorm and finalize, and those successors were already
PDL-launched.

**Policy that falls out of it.**

1. **Gate by grid size.** Dev 1's qkv -> attention edge is enabled only for grids of <= 36 CTAs and compiled into two
   instantiations; ungated, it cost +1.8 us on d1 full.
2. **Gate by token count.** vjeux's file sets `PDL_MAX_T = 32` ("a launch-latency win at decode sizes, a ~1% loss at
   T = 256"); lee101's notes enable PDL at T <= 8 only. At prefill, the Muse prefill_layer lane killed v38 (PDL on the
   boundary kernel): early boundary CTAs held SMs in `griddepcontrol.wait` while the preceding large GEMM's tail
   still needed them.
3. **Look at the trigger point, not just the CTA count.** A predecessor that triggers at its end gives nothing to
   overlap. Check SASS for `PREEXIT` (launch_dependents) and `ACQBULK` (wait); Muse's v65 was dropped before building
   because cuta's SASS already showed `PREEXIT`.
4. **Pre-wait work must be truly independent and cheap to hold.** Constant weights, index math, norm gammas. Prefill
   v38 also held the stream state `s` in registers across the wait.
5. **Light prefetch only.** infraax measured at T = 1: L2-prefetching the first <= 64 KB of each CTA's slice before the
   wait saved 2.0 us, while prefetching the whole slice cost 3.9 us (3.5-6 us slower across shapes) by taking
   bandwidth from the finishing kernel; ~0 at T >= 16.
6. **Kernels with spinning merges or grid barriers** must wait at the top and never trigger early (lee101), and
   cluster launches need the PDL attribute too. vjeux also issues `prefetch.tensormap` before stage 0 so descriptor
   fetch overlaps the wait. infraax's breakdown put the cost of no PDL at about 7 us of gaps over 20 launches.
7. **Carveout on predecessors (planned).** Call `cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
   cudaSharedmemCarveoutMaxShared)` once per launcher (for Triton kernels,
   `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)` on the compiled handle), so the SM is
   already in the largest shared-memory configuration when the successor arrives. Example where it matters: at d16,
   O runs 256 CTAs x 91.7 KB (two per SM, 183 KB, rounding to the 196 KB configuration), boundary 1 lands beside it,
   and the pooler needs 215 KB per CTA and cannot join until the SM drains. Verify with `%globaltimer`/`%smid` stamps
   at the pooler's CTA entry: if the median CTA start does not move from "boundary CTA exit" to "boundary trigger",
   drop the idea.

## Why it fits the hardware and the model

H200 has 132 SMs and 228 KB of shared memory per SM. Batch-1 decode kernels range from 8-16 CTAs (norms, finalize,
sliding attention) to a CTA on every SM with ~200 KB of staged weights (GEMVs, MoE GEMMs). PDL's benefit is bounded by
how many successor CTAs can be resident early and how much weight they can stage: about 100-200 KB x 132 SMs, in
practice one stage fill, which is why Dev 5's first boundary A/B saw only 0.4 / 0.3 / 0.1 / -1.2 us at
T = 1 / 8 / 16 / 32. The model's chain alternates small and full-grid kernels, so the edges behind small kernels pay
and the edges behind full-grid kernels do not.

## Results

| Change | Conditions (H200, Muse boards) | Result |
|---|---|---|
| qkv -> attention PDL, gated <= 36 CTAs (v32pdl, Dev 1) | decode_layer | d1 sliding -1.6 us, v1 sliding -1.7 us, layer +0.2-0.3% (predicted -2.7 us; post-wait loads and norms stay on the path); 25/25 correct; decode_layer v34 1.912x judge-like |
| same, ungated | d1 full | +1.8 us |
| v59: unpooler -> boundary pre-wait | all 12 cases, 74 checks | -1.5..-2.7 us; re-measured x1.010-1.021; scored 1.915x |
| v63: o on cuta at T <= 8, PDL behind attention | 58 checks | d1 sliding 81.10 -> 79.49 us, d1 full 94.45 -> 91.57, v1 sliding 124.16 -> 122.51, v1 full 131.33 -> 129.39 |
| v43a: o via gemv12 with PDL at T <= 8 | decode 1 sliding / full | +0.6 / +0.8 us (full x0.9905): gemv12's waiting CTAs slow attention's merge; killed |
| v64: attention kind 9 PDL behind qkv | d1 full | 92.70 -> 94.51 us (+1.8 us); killed |
| g1pre: GEMM1 weight stages before the wait | v55 and v57b bases | x0.986-0.991; GEMM1 can't launch before routing ends, so no window; killed |
| v53 / v62: PDL pooler at T <= 8 | two runs | ~+0.4% mean, under the +0.5% kill line; killed |
| v67: PDL-launched CUDA rmsnorm (see [pdl-library-kernel-coverage](<./pdl-library-kernel-coverage.md>)) | d1 | d1 sliding 79.97 -> 78.58 us, d1 full 86.83 -> 85.06 |
| prefill v38: PDL boundary | prefill_layer | turn-1 sliding x0.982 (+11 us), full x0.989, turn-4 sliding x0.972 (+52 us); killed |
| PDL pre-warm kernel ahead of a graph with no predecessor | bf16_proj board | +~1 us; rejected |
| Late trigger (after GEMM1's last weight issue) | MoE, 90 rounds | 1-token shapes neutral; every M >= 16 shape lost 1.7-4.4 us; killed, entry triggers kept |
| Serving: verify-graph PDL chain | Muse serving, 8x H200 | estimated +0.033 score, dropped below the structural bar |
| Serving: earlier PDL release and prologue loads (AN) | sliding chain | 1.00 us slower than plain; killed |

Published by others: TRT-LLM blog01, enabling PDL on DeepSeek-R1 8x B200: 168 -> 173 TPS/user (+3.0%, about 3 us per
layer-token by the Muse team's inference). `TRTLLM_ENABLE_PDL` is on by default for SM >= 90.

## Tradeoffs and pitfalls

- **Waiting CTAs are not free.** They hold shared memory and registers, issue HBM/L2 traffic and occupy SM slots the
  predecessor's tail may need. This is the mechanism behind every loss above (v43a, v64, g1pre, prefill v38).
- **Library kernels break the chain.** cuBLAS (nvjet) and SGLang kernels that never call `launch_dependents` make
  the next PDL kernel start only at their exit; infraax's T = 1 trace went from 6 to 13 of 16 PDL edges, with cuBLAS
  and SGLang kernels still breaking it. See [pdl-library-kernel-coverage](<./pdl-library-kernel-coverage.md>).
- **A graph with no predecessor gives PDL nothing to overlap.** Adding a warm-up kernel to create one cost ~1 us on the
  bf16_proj board.
- **Side streams turn edges into full dependencies.** A cross-stream `wait_stream` join is captured as an ordinary
  edge, and in the decode layer side-stream branches started 21-33 us late (see [side-stream-graph-branches](<./side-stream-graph-branches.md>)).
- **Trigger placement interacts with co-residency.** Triggering late protects the predecessor but delays the
  successor's weight prologue; at M >= 16 in the MoE, the early entry trigger was worth 2-4.5 us per shape and the
  contention it causes cost less. See [pdl-trigger-wait-placement](<./pdl-trigger-wait-placement.md>).
- **Missed pre-wait windows.** TRT-LLM's `low_latency_layernorm` waits before loading constant gamma/bias; its
  `fusedQKNormRope` places the wait after index arithmetic so that work overlaps the GEMM tail. TRT-LLM's placement
  taxonomy, from the decode-fusion survey: weights before the wait (the Llama4 router loads its whole weight into
  registers, the Llama4 GEMV runs `prefetch.global.L2` over its weight share, the PR's split-K GEMM issues TMA), index
  math before the wait (QK-norm, router GEMM), trigger right after the wait (all-reduce fusion, fused_a, norm-gate),
  and trigger at exit (most kernels). A prefetch kernel that never triggers early blocks the GEMM behind it until
  every prefetch CTA exits.
- **Cluster release timing.** In the OKC repos, a cluster-scope release issued after a copy is already in flight
  waited ~0.7 us.
- **Carveout costs L1.** Max shared carveout shrinks L1 to about 28 KB in every kernel it is set on, and ZhimaoL's the tested revision moved the weight-staged path to start at m 25 instead of 17 because "the stock norm in front of KQ3 is
  faster there" (+0.38 us), so gate it per T. Its gain has never been measured in isolation by anyone in our sources. ZhimaoL sized KQ3 at 9
  stages to fit beside a norm CTA and noted it "misses the room ... by 360 B", showing how tight the fit is.
- **Isolated tuners cannot see PDL overlap.** vjeux pins routes because a kernel tuned alone does not see its PDL
  neighbours (see [pin-prepare-time-autotune-choices](<../methodology/pin-prepare-time-autotune-choices.md>)).
- **Equal correctness does not keep a change.** The serving AN change passed equality and was still killed for being
  1.00 us slower.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<./pdl-library-kernel-coverage.md>)
- [PDL in decode attention and the cost of splitting attention into more kernels](<../attention-kernels/pdl-in-decode-attention.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)
- [Side-stream graph branches for independent decode work](<./side-stream-graph-branches.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Two-kernel L2-survival microbenchmark before cross-kernel prefetch](<../methodology/l2-prefetch-survival-microbenchmark.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)

<!-- END GENERATED REFERENCES -->
