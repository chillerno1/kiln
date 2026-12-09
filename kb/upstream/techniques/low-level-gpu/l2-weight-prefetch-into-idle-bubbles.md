---
id: l2-weight-prefetch-into-idle-bubbles
name: L2 prefetch of upcoming weights during idle-DRAM bubbles
category: low-level-gpu
secondary_categories:
  - offload-memory
  - launch-fusion
summary: Issue cp.async.bulk.prefetch.L2 / prefetch.global.L2 (usually evict_last) from otherwise
  idle CTAs to pull a later kernel's weights into L2 while DRAM sits idle; on H200 this was neutral
  or negative almost everywhere and paid only for lines read soon after, before eviction.
hardware:
  - H200 (sm_90a)
  - RTX 5080 (sm_120)
hardware_features:
  - cp.async.bulk.prefetch.L2
  - prefetch.global.L2
  - __ldcg real L2 loads
  - L2 evict_last cache policy
  - 50-60 MB L2
  - PDL griddepcontrol
model_features:
  - static pooler 8192->4096 + router weights 62-68 MB
  - streamed-once MoE expert weights
  - latency-bound attention between weight-bound GEMVs
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC decode_layer, MoE, attention, bf16 projection boards)
bottleneck: memory bandwidth
related:
  - l2-prefetch-from-preceding-kernel-or-comm-wait
  - pdl-weight-preload-before-wait
  - l2-prefetch-survival-microbenchmark
  - idle-dram-gap-map-knockout
  - load-cache-path-qualifiers
  - littles-law-bytes-in-flight-weight-streaming
  - dead-end-map-of-killed-levers
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "Synthetic 8-us bubble: full 28 MB bulk L2 prefetch saved 0.09 us of the 2.27 us a warm L2
      saves; every in-kernel attempt 0.5-24% slower; one exception, a 6 MiB evict_last unpooler
      prefetch in a low-DRAM tail, +0.557% at d1"
lineage:
  origin: Pattern widespread in public kernels (TRT-LLM llama4 FP8 ENABLE_PREFETCH, the Cohere
    megakernel's QKV/router prefetch during the previous O-proj tail); the H200 measurements and the
    falsification are original to the Muse kernel team
  credit:
    - NVIDIA TensorRT-LLM
    - emre570
    - AshishKumar4 (OKC team)
    - Muse hj Codex lanes
    - Muse Dev 4
  confidence: high
  source_urls:
    - https://cohere.com/blog/megakernels
    - https://emre570.bearblog.dev/megakernel-decode/
    - https://github.com/AshishKumar4/open-kernel-challenge
    - https://github.com/NVIDIA/TensorRT-LLM
---

## What it does

A batch-1 decode layer alternates between kernels that saturate HBM (weight GEMVs, MoE expert streams) and kernels
that leave it mostly idle (attention, norms, routing, the gaps between launches). The idea is to spend the idle
windows pulling the *next* weight-bound kernel's bytes into L2, so that when the consumer runs it reads from L2
instead of DRAM and finishes sooner. The prefetch is issued with `cp.async.bulk.prefetch.L2.global` (one
instruction per contiguous run of bytes, no destination, no registers) or `prefetch.global.L2` /
`prefetch.global.L2::evict_last`, from CTAs that have nothing else to do: extra CTAs appended to a light kernel's
grid, the idle warps of a kernel before its `griddepcontrol.wait`, or the producer warp of the consumer itself.

On H200 the Muse kernel team tried this in at least eight places, and it was neutral or a loss in all of them but
one. This page exists mainly to record why, and the narrow condition under which it can pay.

## How it works

1. **Find a window.** Measure DRAM utilization over a layer's timeline (the gap map in
   `hj/research/gapmap-1103b/MAP.md` did this with ncu and globaltimer stamps). At T <= 32 tokens, DRAM sat at
   4-18% for 5.25-11 us across QKV tail -> attention -> O -> boundary 1, right before the 62-68 MB static pooler
   + router stream.
2. **Pick the lines.** Prefetch the first stages of each consumer CTA's static weight slice, earliest-needed rows
   first, and cap the total well under L2 capacity. The S8 plan bounded it at ~30 MB of evict_last lines on a
   50 MB L2 (60% assumed usable).
3. **Issue from idle hardware.** Either (a) separate prefetch-only CTAs appended to the attention grid that never
   call `griddepcontrol.wait` (S8-A), or (b) idle warps of the preceding kernel before their own wait (S8-O). The
   batch1flow microbenchmark spread one 16 KB row per `cp.async.bulk.prefetch.L2` over 131 idle CTAs of the
   producer, or issued them from the consumer's producer warp.
4. **Alternative: real loads.** Instead of the prefetch instruction, idle CTAs issue `__ldcg` loads of the same
   lines and throw the data away. This forces the line into L2 with a real request.

Pseudo-code for the idle-CTA variant:

```
// grid = attention CTAs + P prefetch CTAs; prefetch CTAs skip griddepcontrol.wait
if (blockIdx.x >= n_attn_ctas) {
  int p = blockIdx.x - n_attn_ctas;
  for (int r = p; r < rows_to_warm; r += P)            // earliest-consumed rows first
    if (threadIdx.x == 0)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(w + r*ROW), "r"(ROW_BYTES));
  return;
}
```

## Why it fits the hardware and the model

The idea leans on two things: H200's large L2 (50 MB usable, 60 MB on some counts) and the fact that Muse's
static pooler and unpooler weights are known in advance (no routing dependency), so they can be fetched before
the layer knows anything. The bubbles are real: attention at batch 1 is latency-bound and leaves HBM idle.

What breaks it is that a weight-bound consumer at its DRAM byte floor is not helped by L2 residency of a fraction
of its bytes unless that residency survives until use and the consumer's own load pipeline actually gets shorter.
The S8 conclusion was stated as: "L2 residency alone does not shorten a kernel already at its byte floor from
DRAM." Prefetches issued from a kernel that is itself on the critical path also lengthen that kernel, and lines
fetched too early are evicted by the stream in between (the next layer's weights, or the MoE stream).

## Results

All numbers are on H200 (sm_90a) in the Muse Spark Open Kernel Challenge (OKC) harness, cold L2 after the
judge's flush.

| Attempt | Where | Measured | Verdict |
|---|---|---|---|
| Synthetic bubble, bulk L2 prefetch | batch1flow `bubble_prefetch.cu`, 28 MB BF16 weight, serial step -> GEMV | D = 4 us, 4 rows/CTA: -0.4 to -0.7 us. D = 8 us, all 28 MB prefetched: -0.09 us, against -2.27 us for a fully warm L2 | weak |
| Synthetic bubble, `__ldcg` from idle CTAs | same | -1.3 us for 4 rows at D = 8 us; more rows delay the producer's own completion | weak |
| Synthetic bubble, pooler-sized 58 MB weight | `bp_s58.txt` | at most -0.7 us at D = 4; with a busy producer phase the idle-CTA prefetch costs +0.8 to +1.4 us | loss |
| S8-O: O's correction warps prefetch 24 MiB of pooler | decode_layer, T <= 32 | attention +3.835 us, pooler increment -0.034 us | rejected 2026-11-03 |
| S8-A: separate prefetch CTAs, 24 MiB bulk | decode_layer | pooler increment -0.166 us; isolated: ncu DRAM reads 65.21 -> 41.92 MB but pool event time 17.62 -> 17.65 us | rejected 2026-11-03 |
| W2 into L2 during GEMM1 (bs1) | `work/moe_w4a16` v20 `_plan pf`, ~24 MB in G2 claim order while GEMM1 uses `L2::evict_first` | spread over stages: +2.7 us net loss; queue-dry 8 MB variant looked +0.6% with a write flush and lost with a read flush | rejected 2026-10-23 |
| W2 into L2 at bs1, perfect-prefetch ceiling (Dev B, bundle3) | probe fast-moe-74f7fe0a6e0e: bundle3's bs1 graph over 16 routings, gate + flush each time, with the routed experts' W2 (or W13 as control) already in L2 | cold 29.10 us; W2 resident 27.74 us (-1.44; 2 experts 28.13 -> 26.50, 3 38.06 -> 36.69, 4 42.30 -> 40.16); W13 resident 27.19 (-1.70). Serving either GEMM's weights from L2 saves under 2 us, so bs1 is not HBM-bound on either GEMM | killed on ceiling 2026-10-26 (2 us line), nothing built |
| CUTLASS unpooler, 2 KB/row before `griddepcontrol.wait` | bf16proj layerpatch cutb, commit [revision omitted] | +0.4 us (+1.4 us alone) | killed 2026-10-25 |
| gemv12 L2 bulk prefetch hints; older MoE base | bf16proj, MoE | no gain; MoE -10% | rejected |
| K/V rows of the next stage, decode attention | `work/attention_decode` technique 3 | d32 full 186.7 -> 233.8 us, d16 105.7 -> 113.3, v32 304.7 -> 323.7 | killed 2026-10-23 |
| From inside sliding attention; QKV-tail O 12 MiB; three K256 stages ahead in the T16 reader | hj traps | 2.6-5.1 us slower; +.04% / -.65% d1; x0.90 / x0.89 | rejected |
| **6 MiB evict_last unpooler prefetch in the FPR2 tail** | hj trunk | **+0.557% at d1** | the one keep |

The single positive case had three properties the losers lacked: it was issued in a measured low-DRAM window, it
was small (6 MiB), and the unpooler read those lines shortly after, before anything else could evict them. The
S8 plan extrapolated it to the pooler (ceiling 4.2% of the board, realistic 1.3-2.1%) and was falsified.

External data agreed. AshishKumar4's OKC notes (collected in `serve/research/live/hopper-corners-1117-code.md`)
report adding L2 prefetch to every GEMV at 0.949x, MoE phase-B weights at 0.89-0.92x, and a route-kernel expert
prefetch costing +52 us; what paid for them was issuing the next kernel's weight copies before
`griddepcontrol.wait` (see [pdl-weight-preload-before-wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)). The megabake megakernel measured L2 prefetch 8-24%
slower, and a FlashInfer MoE path (`cake_w8a8_megamoe`) showed a net cost. On a different GPU, emre570's RTX 5080
megakernel worklog found the same split: prefetching the same layer's post-attention weights during attention
gained +9.5%, prefetching the next layer's gained +1.7% because the lines were evicted first. (Read by a research
subagent; not reproduced by us.)

The same batch1flow experiment showed the alternative that works: staging the next kernel's weights in *shared
memory* before its dependency wait filled a bubble completely (eight pre-wait stages per CTA matched a warm L2,
18.46 vs 18.43 us at an 8-us bubble). The rule written into the report: never issue L2 prefetches; stage into
shared memory only inside a window where DRAM is idle, at most window x 4.4 MB/us across the GPU, earliest rows
first.

## Tradeoffs and pitfalls

- **The prefetch executes but the consumer gets nothing.** An earlier batch1flow build that issued all prefetches
  from 3 CTAs made the chain 14 us longer, so the instructions do run; yet the consumer saw only 0.09 of the 2.27 us
  a warm L2 gives. The cause was never found. Do not assume `cp.async.bulk.prefetch.L2` delivers what a real load
  would.
- **Never issue from a critical kernel.** S8-O added 3.835 us to attention to save 0.034 us in the pooler. Earlier
  failures all issued from kernels on the critical path or targeted the O projection.
- **Contention with the running stream.** Prefetches during a phase that already saturates DRAM compete for the same
  bandwidth (attention technique 3: "the extra 128-byte prefetches compete with the gathers for the same DRAM rows").
  An external fit (PhilippMarquardt, see [littles-law-bytes-in-flight-weight-streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)) found
  `cp.async.bulk.prefetch.L2` ahead of a running stream always slower, 4.04 down to 2.53 TB/s.
- **Eviction before use.** The unpooler prefetched during MoE was evicted by the expert stream; next-layer prefetch
  on the RTX 5080 was mostly evicted.
- **ncu lies about cross-kernel survival.** ncu's multi-pass replay saves and restores memory and can evict L2.
  Dev 1's first L2-prefetch kill rested on ncu counters while graph timing showed partial survival (O 6.6 -> 5.95
  us). Judge survival with graph timing or single-pass collection (supervisor LESSONS 32).
- **Prove survival first.** Attention-side evict_last prefetch of O's and the pooler's weights left their L2 hit
  rates unchanged (16.8% / 3.7%). Before pricing any prefetch from kernel A for kernel B, run a two-kernel
  microbenchmark showing A's lines are L2 hits in B on this GPU (LESSONS 29; [l2-prefetch-survival-microbenchmark](<../methodology/l2-prefetch-survival-microbenchmark.md>)).
- **Flush mode changes the verdict.** The MoE queue-dry variant looked +0.6% with a write flush and lost with a read
  flush. Benchmark with the judge's flush.
- **Budget the whole path.** A related dsx failure (next-layer expert prefetch on the 2x3090 box, 32.5 -> 22.2
  tok/s, 2026-10-23) came from an estimate that ignored DRAM, PCIe and SM costs (LESSONS 1, 7a). Prefetch only helps
  a latency-bound consumer with idle bandwidth.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cohere's North Mini Code Megakernel Serving Engine | Cohere](<https://cohere.com/blog/megakernels>)
- [Writing A Megakernel For LLM Decode - A Worklog](<https://emre570.bearblog.dev/megakernel-decode/>)
- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)

## Related techniques

- [Targeted L2 prefetch issued inside a light kernel or during all-reduce waits](<./l2-prefetch-from-preceding-kernel-or-comm-wait.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [Two-kernel L2-survival microbenchmark before cross-kernel prefetch](<../methodology/l2-prefetch-survival-microbenchmark.md>)
- [Idle-DRAM gap map and knock-out ceilings per shape](<../methodology/idle-dram-gap-map-knockout.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<./load-cache-path-qualifiers.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
