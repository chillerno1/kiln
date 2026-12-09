---
id: side-stream-graph-branches
name: Side-stream graph branches for independent decode work
category: launch-fusion
secondary_categories:
  - moe
  - model-specific
  - methodology
summary: Put work that only a later kernel reads (shared-expert slice, hyper-connection mixes,
  indexer and compressor chain, a small-expert kernel) on a second stream captured as a parallel
  branch of the CUDA graph, so the main stream's critical path gets shorter; it won on V100 and in
  an H200 prefill layer, and lost in H200 decode where branches fight for SMs and each join breaks
  the PDL chain.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - H200 (sm_90a)
  - RTX 3090 (sm_86)
  - RTX 3060 / A4000 (sm_86)
  - sm_75
  - sm_120
hardware_features:
  - CUDA streams captured into a graph (fork/join with events)
  - parallel graph nodes
  - persistent CTAs with an atomic work queue
  - SM / shared-memory co-residency
model_features:
  - hyper-connections (4 residual copies, Sinkhorn-normalized mixing)
  - sparse-attention lightning indexer and KV compressor
  - MoE shared expert
  - MoE grouped GEMM with small experts
  - router and pooler weight streams
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 (challenge decode_layer and prefill_layer)
  - Qwen3.8-Flash-Next (Strata)
bottleneck: latency/launch
related:
  - graph-stream-priority-launch-order
  - rocm-side-stream-overlap-correctness
  - hyper-connection-sinkhorn-mix-kernels
  - pdl-edge-selection-co-residency
  - pdl-chain-vs-megakernel
  - moe-last-wave-tail-splitting
  - two-stream-prefill-microbatch-overlap
  - early-allgather-on-comm-stream
  - trtllm-decode-schedule
  - l2-weight-prefetch-into-idle-bubbles
projects:
  - project: volta
    status: default
    date: 2026-10-23
    result: "hc mixes off the critical path: 1 session head-parallel 12.74 -> 12.11 ms/step;
      indexer+compressor branch: 11.58 -> 11.26 ms; 64 sessions DP neutral (40.62 -> 40.49 ms); 8x
      V100"
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "prefill v19o: turn-1 sliding 744.0 -> 640.2 us, board +6.9%, okc check 1.559x, scored run
      1.556x (from v18's official 1.455); decode: every side-stream split 2.1-35 us slower per layer
      on H200"
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: 0.04 ms/token saved (+0.1%) against a predicted 0.4-0.6 ms; under the 0.1 ms bar, off; RTX
      3090 GPU0
  - project: other:strata
    status: default
    date: unknown
    result: bit-exact, on by default on sm_86; Strata's docs say it was A/B-measured on RTX 3060 and
      A4000 with larger gains on Turing, but no number reached our harvest
lineage:
  origin: Generic CUDA stream fork/join inside graph capture. The specific branches in Volta and dsx
    are original to those projects (commit messages and DESIGN.md by project contributors); the
    hc-mix branch was proposed by Volta Scout's hc report. SGLang's Muse baseline already ran the
    router on a side stream; alygg77 measured the H200 decode losses; Strata (Niko1221) ships its
    own side-mixer branches.
  credit:
    - project contributors (Volta Main, Volta Scout, dsx sessions)
    - Muse kernel team (Dev D, Dev 5 / Dev A, hj Codex loop)
    - alygg77 (okc-muse-spark-kernels)
    - SGLang (baseline router side stream)
    - Niko1221 / @coldniko (Strata)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alygg77/okc-muse-spark-kernels
---

## What it does

A decode step is a long chain of small kernels, and some links in the chain don't depend on their neighbour. The
hyper-connection mix for the next sub-layer reads only the residual copies that attention doesn't write. The KV
compressor and indexer keys read only the layer input `x`. The shared expert doesn't need the routed expert lists. If
all of these run in order on one stream, the step pays for each of them on the critical path even though the GPU
has idle SMs while most of them run.

The technique forks a second stream inside CUDA graph capture, launches the independent work there, and joins it back
with an event right before the first kernel that reads its output. The captured graph then contains two parallel
branches, and the driver can run both at once. Whether that pays depends almost entirely on whether the two branches
can actually share the GPU: on V100 with a serial chain of tiny kernels it did; in an H200 decode layer where every
kernel already wants the whole machine and kernels are chained with PDL, it never did.

## How it works

The recipe is the same in every project:

1. Find work whose inputs are ready early and whose output is read late. Draw the dependency, not the program order.
2. During capture, record an event on the main stream at the fork point, make the side stream wait on it, launch the
   branch on the side stream, record a second event at its end, and make the main stream wait on that event right
   before the consumer. Captured, this becomes a fork node and a join edge.
3. Give the branch its own scratch buffers. Volta's `Gpu::set_side(true)` redirects every launch and memset issued
   for the branch to the side stream, and the branch's matmuls prep their FP16 activations into a separate buffer
   (`xh2`) so they never race the main stream's prep buffer.
4. Keep the join as late as possible. In Volta the main stream waits only before the indexer's scores, not at the
   start of attention.

Branches that were tried:

| Project | Branch on the side stream | Runs beside | Join point |
|---|---|---|---|
| Volta | shared-expert slice, expert lists with more than 8 tokens | expert lists with 8 or fewer tokens | MoE combine |
| Volta | attention's and FFN's hc mixes (dots + 20-iteration Sinkhorn, one serial warp) | attention, or the MoE | the post step that reads the mix |
| Volta | KV compressor chain, indexer keys and weights, compressed-row store; indexer queries in layers that aren't KV sources | qkv / q_b | indexer scores |
| dsx | KV projection, KV compressor, indexer (reads `x` and `qr`) | q_b (58 us on the 3090) | sparse attention |
| Muse prefill (v19o) | bandwidth-bound small-expert kernel (dab2, persistent, atomic queue) | CUTLASS persistent grouped W13 / SwiGLU / W2 | MoE output |
| Muse decode | pooler + router weight stream; router/pooler split; Marlin expert halves | attention, or each other | inside the PDL chain |
| Strata | mixer's input-only work (STRATA_SIDE_MIXER) | main decode chain | mixer output |

The Muse prefill case shows the one structural condition that made a branch win on H200. Both the CUTLASS grouped
GEMMs and the small-expert kernel need about 210 KB of shared memory, so they never share an SM. W13 has 576 tiles,
which is 4.36 waves on 132 SMs, so the last wave leaves 64% of the SMs idle; W2 has 288 tiles, 2.18 waves. Because the
small-expert kernel is persistent and pulls work from an atomic queue, CTAs that only become resident in those idle
tail waves still find work. The side stream turns wave-quantization tails (about 20-26 us idle per GEMM at turn 1)
into useful time.

## Why it fits the hardware and the model

The branch pays when the main stream is latency-bound and leaves SMs idle. Volta's single-session step on V100 was a
chain of small kernels, and the Sinkhorn mix in particular is one serial warp (about 3-4 us after about 3 us of dot
products, about 13 us per call on the main stream), so running it beside attention or the MoE costs almost nothing.
Hyper-connections make this common in DeepSeek-V4.1: every sub-layer has a mix that reads `h` and is read only by the
post step.

It stops paying when the main stream already fills the GPU. In Volta's DP mode at 64 sessions the main-stream kernels
are big enough that the branch was neutral (40.6 -> 40.5 ms). On H200 decode, the attention, the `o` projection and
the pooler GEMM each want every SM, so a co-resident branch takes SM slots instead of filling holes. And on a
bandwidth-bound decode GEMV the branch's bytes still share DRAM with the main kernel, which is why dsx's
prediction missed by 10x.

## Results

| Project | Hardware, load | Change | Before -> after |
|---|---|---|---|
| Volta (bdeb5d4) | 8x V100, 64 sessions | shared slice + >8-token lists on side stream, plus batched hc, one prep launch per matmul, FP32 router GEMV, fused q_a+kv in the same commit | 58.7 -> 52.7 ms/step; 256 sessions 2,472 tok/s; KL 0.126 |
| Volta (6c8233d) | 8x V100, 1 session head-parallel | hc mixes on side stream | 12.74 -> 12.11 ms (82.6 tok/s); DP 18.62 -> 18.17 ms; 64 sessions 41.4 -> 40.5 ms; KL 0.129 HP / 0.126 DP |
| Volta (fd2e0bf) | 8x V100, 1 session | indexer + compressor on side stream | HP 11.58 -> 11.26 ms; DP 18.19 -> 17.87 ms; 64 sessions 40.62 -> 40.49 ms; KL 0.1297 HP / 0.1283 DP |
| dsx ([revision omitted]) | RTX 3090 GPU0, batch 1 decode | kv / compressor / indexer beside q_b | 0.04 ms/token (+0.1%), predicted 0.4-0.6 ms; off |
| Muse prefill v19o | H200, prefill_layer board | small-expert kernel beside CUTLASS grouped GEMMs | turn 1 sliding 744.0 -> 640.2 us, full 1163.1 -> 1083.9; turn 4 1975.1 -> 1810.4, 3562.8 -> 3428.5; board about +6.9%; okc check 248.50 ms, 1.559x (v18 check 269.38 ms, 1.438); scored run 248.91 ms, 1.556x (95% CI 1.533-1.580), from v18's official 1.455 |
| Muse decode (alygg77 #1) | H200, decode_layer | pooler/router stream before attention | d32s 2.1-7.7 us slower |
| Muse decode (alygg77 #2) | H200, earlier base | router/pooler split | 2.132 us (v16s), 3.223 us (v32s), 3.177 us (v32f) slower |
| Muse decode (alygg77 #2) | H200, earlier base | Marlin expert halves on two streams | up to 35.3 us slower (d16f); d32f 11.9 and 21.8 us slower; broke bit identity |
| Muse decode (hj loop) | H200, T1 | unpooler co-resident with the MoE (per-SMSP admission, full carveout) | unpooler started at 37.9 us against MoE end 60.9 us, yet S3/T4 ring splits scored .960/.950, dual sparse chains .948, original-MoE W .9755 and packed-input two-slot U1 .990 of baseline |

Volta's `bdeb5d4` bundles the side stream with four other fixed-cost cuts, so its 58.7 -> 52.7 ms is not the branch
alone. In Volta's DESIGN.md the side stream as a whole is called neutral in DP at 64 sessions.

The Muse team also ran the reverse direction: on an older kernel base the router on the main stream scored 1.598
against 1.625 with the side stream, so at that point the side stream helped. Later lanes moved weight streams around
the router and found contention instead (below). The v20a "wave-fit" follow-up, which would have dropped a GEMM wave
to free SMs, was killed because v19o's overlap already filled the partial last waves.

## Tradeoffs and pitfalls

- **Each join costs at least 2 us inside a PDL chain.** alygg77's rule: a join is a full graph edge, so it ends the
  programmatic dependent launch overlap on that edge. A side-stream design has to hide more than about 3 us of serial
  gap to win. TensorRT-LLM's Muse PRs issue the o_proj L2 prefetch from inside the attention prep kernel for the same
  reason (see [trtllm-decode-schedule](<./trtllm-decode-schedule.md>)).
- **The second root branch starts late.** In alygg77's decode measurements the second root branch of a graph-start
  fork started 21 to 33 us late, while only about 6 us of overlap existed before attention ended.
- **Co-residency slows the main kernel.** Verify attention (`attn_kernel<8,false,3>`, 128 CTAs of 94 KB) slowed by
  50-80% next to any co-resident GEMM: v32s 14.9 -> 22-27 us, v16s 11.6 -> 16-17 us.
- **Standalone wins vanish beside a side-stream router.** In the Muse decode layer, a coded pooler GEMV (256 CTAs of
  256 threads on every SM) cost +5.8 us in the layer although the profiler showed qkv + pooler faster (v26); the BF16
  board's m16 pooler, 13.8 vs 19.7 us standalone, scored x0.993-0.995 in the layer (v56a); `router_wg` at 128-192 KB
  smem scored x0.964 at v16 sliding (v76); putting the pooler before the router at 256+ tokens made the router take
  45-46 us instead of 11.3 (v39a). The team's rule: discount a standalone win x0.9 when the kernel is alone on the
  critical path and x0.17 when it shares the GPU with concurrent work.
- **Launch order inside the graph can make it serial.** In v19o, if the graph launches the side kernel first, the
  main GEMM waits for it and the result is the serial order with no gain. Check the timeline, not only the total.
- **Splitting a kernel across two streams can change results.** The two-stream Marlin halves changed the
  partitioning and broke bit identity.
- **DRAM is shared.** dsx predicted 0.4-0.6 ms from removing the branch's launch gaps, but its GEMV bytes still share
  DRAM with q_b on a bandwidth-bound 3090, so it saved 0.04 ms.
- **Scratch buffers must be private to the branch.** Volta gives side-stream projections their own FP16 prep buffer;
  sharing one would race.
- **Harness rules.** The OKC Muse harness forbade side streams in decode_layer, so the lever was closed there for
  rules as well as speed. Volta disables the hc-mix branch when its megakernel path is on.
- ROCm has its own correctness hazards for side-stream overlap; see [rocm-side-stream-overlap-correctness](<../hardware-os/rocm-side-stream-overlap-correctness.md>).

- **A fork has to hide something (Strata `STRATA_SH_STREAM`, HIP).** Strata forks the shared expert onto its own stream
  only after the per-layer doorbell to the CPU expert pool is published (`STRATA_SH_FORK_LATE`, `engine/src/core/verify.cpp`),
  so it runs while the GPU would otherwise wait for the CPU. On a 16 GB RX 6900 XT whose cache held part of the experts
  that wait was about half a verify window (GPU-reach wait 20.7 of 39.1 ms, 4,859 slots), which is where the fork's gain
  came from (#1272). With every routed expert on the GPU there is nothing to fill and the fork is just two cross-stream
  event dependencies per layer: on an R9700 with `--resident-experts` and a 48,067-token prompt, decode was 43.4 tok/s
  with the fork against 62.9 without (a 256-token prompt barely moved, 65.4 vs 62.7). Windows adds its own cost to
  every cross-stream dependency. Strata therefore leaves it off on HIP except the Strix Halo table, and `--calibrate`
  writes it only when it wins by more than 3%. With KV streaming on Windows the fork also stopped one RX 6900 XT on its
  first request ("unspecified launch failure", not isolated), so it is never picked there.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)

## Related techniques

- [Launch order and stream priority inside a captured CUDA graph (no effect)](<./graph-stream-priority-launch-order.md>)
- [Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs](<../hardware-os/rocm-side-stream-overlap-correctness.md>)
- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<../model-specific/hyper-connection-sinkhorn-mix-kernels.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<./pdl-edge-selection-co-residency.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<./pdl-chain-vs-megakernel.md>)
- [Last-wave tail splitting for MoE work items](<../moe/moe-last-wave-tail-splitting.md>)
- [Split prefill into micro-batches on two streams to overlap compute with memory or communication](<../prefill-batching/two-stream-prefill-microbatch-overlap.md>)
- [Early expert-input all-gather on a side communication stream](<../multi-gpu/early-allgather-on-comm-stream.md>)
- [TRT-LLM decode schedule: entry PDL triggers, weight TMA before the wait, and in-kernel L2 prefetch](<./trtllm-decode-schedule.md>)
- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<../low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md>)

<!-- END GENERATED REFERENCES -->
