---
id: pdl-trigger-wait-placement
name: PDL trigger and wait placement rules
category: launch-fusion
secondary_categories:
  - methodology
  - low-level-gpu
summary: Under programmatic dependent launch, put griddepcontrol.wait at the first read of a
  predecessor's output (everything independent goes before it), fire
  griddepcontrol.launch_dependents early in short glue kernels and at the last weight issue in
  streaming kernels, and read predecessor outputs through coherent loads (__ldcg), never __ldg.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
  - B200 / GB200 / GB300 (published PDL numbers)
  - RTX 5090 (sm_120a, proposed only)
hardware_features:
  - programmatic dependent launch (griddepcontrol.wait / griddepcontrol.launch_dependents)
  - cudaLaunchAttributeProgrammaticStreamSerialization
  - CUDA graphs (programmatic edges on CUDA >= 12.3)
  - ld.global.nc / __ldg non-coherent path vs ld.global.cg / __ldcg
  - TMA
  - fence.proxy.async
model_features:
  - batch-1 decode layer as a serial chain of short kernels
  - router on a side stream independent of the pre-expert norm
models:
  - Muse Spark challenge model (decode_layer)
  - Muse Spark Open 816B-A42B NVFP4
  - Llama-3.2-1B (tie-pilot-qxw reconstruction)
bottleneck: latency/launch
related:
  - pdl-weight-preload-before-wait
  - pdl-edge-selection-co-residency
  - pdl-chain-vs-megakernel
  - pdl-library-kernel-coverage
  - pdl-in-decode-attention
  - async-pdl-race-bug-classes
  - early-pre-expert-norm
  - one-warp-routing-prep-overlapped-with-pdl
  - early-expert-weight-tma-before-routing
  - vllm-dsv4-hopper-specialized-decode
  - trtllm-decode-schedule
  - in-kernel-globaltimer-phase-stamps
  - lab-to-engine-transfer-pitfalls
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "cand88b vs cand87 on H200: d1 -0.5..-0.7, d16 -0.3..-1.2, d32 -0.5..-2.3, v1 -0.6..-1.5 us
      per layer; decode board 2.1792 -> 2.191. v38 (early route + norm early trigger) 1.8154 ->
      1.8465 scored. Early trigger at o_proj entry (competitor ZhimaoL) +0.77 us/layer, rejected."
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: T16 finalizer notify increment 1.011592/1.011575, full12 1.0036, fresh 1.0047; T16/T32
      notify +.3644%/+.4527%, Quick 1.0055 CI[1.0008,1.0128]; tiled QKV128 PDL full verify16
      1.0061/1.0043 (.65/.57 us), sliding .925 so full-only
lineage:
  origin: "NVIDIA's programmatic dependent launch feature; the placement rules were collected from
    TensorRT-LLM PRs #20625/#20844 and bf16_gemv_pdl.py, SGLang utils.cuh and Muse kernels, vLLM PRs
    #59737/#55020, FlashInfer PRs #5982/#6449/#6552, keell0renz's LESSONS.md, tie-pilot-qxw's PDL
    megakernel reconstruction, and alygg77's negative results. The __ldg rule is stated in a
    FlashMLA comment. The cand88b, v38 and v41 placements and the bubble microbenchmark are original
    Muse-team work."
  credit:
    - NVIDIA (CUDA PDL, TensorRT-LLM)
    - SGLang (sgl-project)
    - vLLM
    - FlashInfer
    - DeepSeek (FlashMLA)
    - keell0renz
    - tie-pilot-qxw
    - alygg77
    - ZhimaoL
    - jakozaur
    - Meta Triton TLX
    - Muse kernel team (Dev 5, Dev 6, Dev A)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20625
    - https://github.com/NVIDIA/TensorRT-LLM/pull/20844
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/facebookexperimental/triton/pull/4838
    - https://github.com/flashinfer-ai/flashinfer/pull/5982
    - https://github.com/flashinfer-ai/flashinfer/pull/6449
    - https://github.com/flashinfer-ai/flashinfer/pull/6552
    - https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md
    - https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction
    - https://github.com/vllm-project/vllm/pull/55020
    - https://github.com/vllm-project/vllm/pull/59737
    - https://tie-pilot-qxw.github.io/
---

## What it does

Programmatic dependent launch (PDL) lets the next kernel in a stream start before the current one finishes. The
current kernel (the producer) executes `griddepcontrol.launch_dependents` (CUDA C++:
`cudaTriggerProgrammaticLaunchCompletion()`), and the next kernel (the dependent), launched with
`cudaLaunchAttributeProgrammaticStreamSerialization`, can then get its CTAs onto SMs. The dependent calls
`griddepcontrol.wait` (`cudaGridDependencySynchronize()`), which returns only when the producer grid has completed
and its memory writes are visible. Everything the dependent does before the wait overlaps the producer's tail.

The feature does nothing on its own. What it buys depends on two placement choices, and both have measured wrong
answers. One is where the dependent waits and what it is allowed to do before waiting. The other is where the producer
triggers. This page collects the rules, mostly from the Muse Spark decode_layer work on H200, where a batch-1 decode
layer is a chain of 8-15 short kernels and each boundary costs about 1.0 us at 132 CTAs. A plain PDL edge with the
wait at entry recovers 0.31-0.37 us of that on H200 (0.4-0.5 us in published numbers). Streaming the consumer's
weights before the wait, the bigger lever, is on its own page ([pdl-weight-preload-before-wait](<./pdl-weight-preload-before-wait.md>)).

## How it works

**The wait goes at the first read of anything a predecessor wrote.** Before it, the dependent may do work that does
not depend on the predecessor: load constant weights, norm gammas and scalars, do index arithmetic and page-table
lookups, initialize barriers, prefetch tensor maps, and warm the instruction cache. It must never read activations,
routing ids or any buffer the predecessor writes. SGLang's Muse kernels and TRT-LLM's `fusedQKNormRopeKernel` put the
wait after the index math "to overlap the GEMM's tail"; vLLM PR [#55020](<https://github.com/vllm-project/vllm/pull/55020>) moved the norm gamma load ahead of `gdc_wait`
in `fused_q_kv_rmsnorm` (4.02 -> 3.55 us). A kernel whose work does not depend on the predecessor at all can do that
work before the wait too. Muse v38 computes MoE routing inside GEMM1's prologue before its wait, because routing
depends on the router (on a side stream, finished earlier), not on the RMSNorm that GEMM1 actually waits on.

**Where the trigger goes depends on the producer's length and on what the dependent will do once it is resident.**

| Producer | Trigger | Why |
|---|---|---|
| Short glue kernel (boundary norm, norm-gate, routing, attention prep) | at entry, or right after its own wait | The next GEMM's CTAs launch early and start their independent loads; the glue kernel uses few SMs and little bandwidth. |
| Long streaming GEMM/GEMV whose successor streams lots of bytes | after the producer's **last weight load is issued** (not at entry, not when the last TMA arrives) | Earlier, the dependent's CTAs and loads compete with the producer's mainloop for SM slots and DRAM. |
| Long streaming kernel whose successor is small (a norm, route_k) | right after its own wait (cand88b) | The small successor fits beside it and only issues its few independent loads early. |
| A kernel that never triggers | (exits) | Its dependent cannot start until it exits; a prefetch kernel placed in front of a GEMM without an early trigger blocks the GEMM entirely (TRT-LLM PR [#20625](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>) docstring). |

The trigger is counted once per CTA, from the first thread that executes it, and CTAs that exit without executing it
count as triggered. So in a persistent producer with a work queue, the right late point is where each CTA finds the
queue empty. Every producer CTA reaches that point exactly once, including CTAs with no item and the `moe_prep` path.
Dev 6 built this as v41 t1/t2 (GEMM1, or GEMM1 and GEMM2, triggering late): 590 KB each, no spills, all 98 layer checks
passing.

**Two scheduling facts bound what any trigger can do.** A dependent launches only once every CTA of its predecessor
has started, so a producer with more than one wave delays its dependent until the last wave is scheduled. And the
dependent's CTAs need free shared memory and registers beside the producer's. A producer with a CTA on every SM and a
large shared-memory footprint (cuBLAS split-K, the MoE GEMM) blocks the overlap entirely. The co-residency rules are on
[pdl-edge-selection-co-residency](<./pdl-edge-selection-co-residency.md>).

**CUDA graphs keep PDL edges only on one stream.** A launch with the programmatic stream-serialization attribute,
captured into a graph, becomes a programmatic edge on CUDA >= 12.3. A cross-stream `wait_stream` join is captured as an
ordinary full edge (TRT-LLM `bf16_gemv_pdl.py:340-345`), so a side-stream router turns router -> moe_prep into a full
dependency. NVIDIA's own Muse PR keeps the router fork as a plain launch for this reason and uses a programmatic edge
only for the routed kernel.

**Read predecessor outputs through coherent loads.** `__ldg` and `const __restrict__` pointers compile to
`ld.global.nc`, the non-coherent read-only path, which is only valid for data that is constant for the kernel's
lifetime. Under PDL that is false for anything the predecessor writes. ptxas may also hoist an `ld.global.nc` above
`griddepcontrol.wait`, because it has no dependence on the wait. Read such data with `__ldcg` (`ld.global.cg`, through
L2) or with plain loads, after the wait. FlashMLA's `combine.cu` says it plainly: "We don't use __ldg here since it is
incompatible with PDL." A related insurance rule from jakozaur's Gluon replay failures: issue `fence.proxy.async`
before marking a shared-memory ring slot free that a TMA will overwrite.

Pseudo-code for a dependent streaming GEMV:

```
// dependent kernel, launched with programmatic stream serialization
init_mbarriers(); prefetch_tensormap(); idx = compute_tile_indices();
gamma = load_const(norm_w);                 // constants are fine before the wait
issue_weight_tma(stage 0..P-1);             // see pdl-weight-preload-before-wait
griddepcontrol_wait();                      // first activation read comes after this
x = __ldcg(act_in + ...);                   // never __ldg for predecessor outputs
issue_weight_tma(remaining stages);         // last weight issue ...
griddepcontrol_launch_dependents();         // ... then trigger (streaming kernel with a heavy successor)
mainloop(); epilogue();
```

## Why it fits the hardware and the model

On H200 an empty PDL kernel boundary measured 0.56 us at 132 CTAs (0.60 us without PDL), cheaper than any in-kernel
dependency through global memory: a counter barrier 0.92 us, a last-arriver hand-off 1.35 us, a one-CTA flag broadcast
0.73 us (`[local path]` section 3b). So at batch 1 the best structure was a PDL
chain of component kernels, and the remaining win came from what each boundary overlaps. That makes placement the
whole game. The decode layer's serial glue (norms, route_k, boundary kernels) runs on few SMs and leaves DRAM idle,
so a dependent can start early without hurting it. The big projections saturate DRAM, so a dependent that launches
during them only adds contention.

The approach needs sm_90 or newer. The sass-gemm project proposed PDL for its RTX 5090 decode GEMMs, where the
remaining 4-8% gap to cuBLAS was fixed TMA ramp-up and tail (about 1 us on a 20 us transfer), but never built it
(`[local path]`).

## Results

Muse kernel team, H200, Muse Spark decode_layer board (d = decode, v = verify, number = tokens):

| Change | Measured | Kept |
|---|---|---|
| cand88b: bf16 sk2 kernels call `launch_dependents` right after their own wait instead of after the mainloop | vs cand87, two B V V B rounds: d1 -0.5..-0.7, d16 -0.3..-1.2, d32 -0.5..-2.3, v1 -0.6..-1.5 us (one +0.2); decode board 2.1792 -> 2.191 scored | yes |
| v38: route-before-wait in MoE GEMM1 + RMSNorm early trigger | GEMM1 starts 1.0-1.8 us after the RMSNorm starts (2.4-3.5 us in v37); finalize ends 1.1-4.5 us earlier; step ~-2.5 us mean; scored 1.8154 -> 1.8465; later ported onto Dev B's 8bdf MoE, worth ~+0.4% (v48r vs v48s) | yes |
| cand55 t1n2: norm 1 triggers at entry, pooler keeps 2 pre-wait stages | +0.0 / +0.0 / +0.3 / +0.3 us (d1 / v1 / d16 / d32): neutral, as predicted | no |
| v41 t1/t2: late trigger where each producer CTA finds the MoE work queue empty | built, 98/98 checks; timing left to the layer A/B | experimental |
| Dev 5 `ab_pdl.py`: boundary trigger at entry, coded GEMM ring before the wait | 0.4 / 0.3 / 0.1 / -1.2 us saved at T = 1 / 8 / 16 / 32 | baseline |

A synthetic S -> G chain (`hj/work/muse_decode_layer/batch1flow/1101-210151/bubble_prefetch.cu`, 41 interleaved
reps, after a 256 MB L2 flush) isolated the trigger's effect. S streams 24 MB on every CTA (a DRAM-saturating phase) and
then spins a serial bubble of D us; G is a TMA-fed BF16 GEMV over 28 MB with 8 pre-wait stages. With the trigger at
S's entry, the stages load during the busy phase and gain 0.07 us at D = 4 us. With the trigger at the end of S's busy
phase, they load during the bubble and gain 2.36 us. Without a busy phase the two placements tie (2.34 vs 2.43 us).

Competitors and published sources:

| Source | Change | Measured |
|---|---|---|
| tie-pilot-qxw, H100, Llama-3.2-1B, 81-kernel graph | PDL chain vs default edges vs persistent ThunderKittens VM; trigger right after the last weight TMA issue, `cudaGridDependencySynchronize()` only at the first activation read | 1169 -> 1010 us, persistent 983 us (82.8% of the gap recovered); triggering at "TMA issued" instead of "TMA arrived" alone saved 34 us; every edge class helps in isolation (QKV->attn 20.5, attn->O 32.7, O->up/gate 22.4, up/gate->down 40.6, down->next QKV 42.2 us). `%globaltimer`/`%smid` probes show a "rolling tail wave": successor CTAs fill SMs vacated by straggling predecessor CTAs and start their weight loads early, and two big CTAs never share an SM. The author attributes the leftover gap to CTA resources held until whole-CTA retirement |
| keell0renz, H200 decode layer | `launch_dependents` right after the producer's last weight issue | +0.9% on the layer |
| ZhimaoL (the tested revision), H200 | trigger at the very start of o_proj | +0.77 us per layer slower; loading the next norm's inputs before the wait helped instead |
| alygg77, H200 | early PDL triggers in real kernel pairs | at most 0.736 us gained; a synthetic stand-in had predicted 4.67-5.46 us per sliding shape, about 6.6x the real gain |
| vLLM [#59737](<https://github.com/vllm-project/vllm/pull/59737>) | PDL on router -> top-k gating, GB200, M=4 | 5.33 -> 4.84 us |
| FlashInfer [#5982](<https://github.com/flashinfer-ai/flashinfer/pull/5982>) | early trigger, quant -> GEMM | 8.559 -> 8.175 us |
| FlashInfer [#6449](<https://github.com/flashinfer-ai/flashinfer/pull/6449>) | routing trigger moved from the tail to just after the wait | MoE M=1 12.894 -> 12.674 us; with 8 weight banks 19.706 -> 19.091 |
| TRT-LLM blog01 | PDL on, DeepSeek-R1, 8xB200 | 168 -> 173 TPS/user (+3.0%) |
| Triton TLX (Meta), H100 | PDL on a split-K reducer | 41.1 -> 39.9 us |

**Notify placement pitfalls from the Muse decode layer (Nov 2-4, 2026).** The verify-1 sliding split-finalize attention port won +0.68% on the attention board and lost about 1.4% in the layer. A Nsight node trace explained it: the external finalizer node sent no dependent notification, so O started at 15.008 us instead of 9.536 us and lost about 5 us of overlap; restoring both notifications moved O to 11.008 us, still later than the base 9.600 us, and v1 stayed at .9973. A post-QKV-ready O notification at decode-1 sliding lost .988 because O's duration grew from 6.443 to 7.381 us when its traffic landed in QKV's saturated phase. Removing the GDC wait from the first graph node (its input is stream-ordered) lost .9993-.9996, and removing the 64-ns sleep between completion polls was mixed (d1 full .989, v1 1.004/1.003).

## Tradeoffs and pitfalls

- **An early trigger in a heavy kernel is a loss.** The dependent's CTAs take SM slots and its loads take DRAM from the
  running mainloop (ZhimaoL +0.77 us/layer; the Triton TLX example notes the next kernel's prologue can slow the
  current mainloop). TRT-LLM PR #10619 moved tinygemm2's `cudaTriggerProgrammaticLaunchCompletion()` from right after
  the wait to after the reduction barrier because the early trigger gave wrong results (the PR summary we read does
  not say why).
- **Synthetic stand-ins overpredict.** alygg77's matched stand-in (same bytes, fake math) predicted 6.6x the real
  early-trigger gain; the Muse ledger puts realized/predicted at about 0.17 for new mechanisms. A/B the real kernels.
- **Stale reads pass short tests.** A `__ldg` read of predecessor output can be hoisted above the wait or hit a stale
  non-coherent L1 line; MAD's public OKC notes (`decode_layer_map.md:384-392`) and KB's L1 stale-replay variant say it
  fails only on the first CUDA graph replay after capture, so short runs pass every check. The Muse MoE read `x` and
  `topk_ids` through `__ldg` right after a PDL wait on `route_k`'s output; STRATEGIES-20261029 lists the switch to
  `__ldcg` as an audit item. cand54 already read `x` via `__ldcg` in its hot loop.
- **`fence.proxy.async` before freeing a TMA ring slot is insurance only.** NVIDIA CUTLASS omits it too and our runs
  pass.
- **Do not shrink a kernel just to make it co-resident.** In tie-pilot-qxw's reconstruction, cutting a kernel from 88 to
  37 registers so it could share SMs with its predecessor was bit-exact but slower (78.6 vs 71.0 us); keep tiles large.
- **Side-stream joins silently kill PDL.** In a captured graph they become full edges.
- **A trigger is a no-op when the dependent cannot fit.** With the producer on all 132 SMs, a PDL unpooler measured
  worse than plain launch (7.2 vs 6.0 us), because the early-launched CTAs could not get SMs.
- **Check a stated mechanism against the timeline before logging it.** Dev 5 first blamed a G1PRE2 miss on the routing
  edge; the v40 timeline showed top-k ending 1.7-24.5 us before the RMSNorm at all 12 shapes, so GEMM1's real
  predecessor was the norm and the explanation was wrong.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: low-latency optimizations for GB300 and Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20625>)
- [\[None\]\[feat\] Muse Spark Open modeling_v2 TEP target: mid-high-concurrency optimizations for Vera Rubin](<https://github.com/NVIDIA/TensorRT-LLM/pull/20844>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [\[TLX\]\[sm90\] Launch the tlx.ops.mm split-K reducer with programmatic dependent launch](<https://github.com/facebookexperimental/triton/pull/4838>)
- [perf(quantization): launch MXFP8 consumers earlier with PDL](<https://github.com/flashinfer-ai/flashinfer/pull/5982>)
- [perf(moe): trigger PDL earlier in small-batch block routing](<https://github.com/flashinfer-ai/flashinfer/pull/6449>)
- [perf(cake_kimi_k3_fp8_projection): round 11 — static / grid-stride GEMM schedules, PDL-after-weights loader, 19 table adoptions (SM100a, SM103a)](<https://github.com/flashinfer-ai/flashinfer/pull/6552>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md>)
- [tie-pilot-qxw/pdl-megakernel-reconstruction](<https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction>)
- [\[Perf\] Prefetch the weight before the PDL wait in fused_q_kv_rmsnorm](<https://github.com/vllm-project/vllm/pull/55020>)
- [\[Perf\] Enable PDL for fused MoE top-k gating](<https://github.com/vllm-project/vllm/pull/59737>)
- [Xinwei Qiang](<https://tie-pilot-qxw.github.io/>)

## Related techniques

- [PDL: stream the consumer's weights before griddepcontrol.wait](<./pdl-weight-preload-before-wait.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<./pdl-library-kernel-coverage.md>)
- [PDL in decode attention and the cost of splitting attention into more kernels](<../attention-kernels/pdl-in-decode-attention.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Issue the pre-expert RMSNorm early, before the router join](<./early-pre-expert-norm.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<./one-warp-routing-prep-overlapped-with-pdl.md>)
- [Early expert-weight streaming before routing finishes](<../moe/early-expert-weight-tma-before-routing.md>)
- [vLLM DeepSeek-V4.1 specialized Hopper decode (PR](<./vllm-dsv4-hopper-specialized-decode.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
