---
id: lab-to-engine-transfer-pitfalls
name: Lab-to-engine gain transfer pitfalls
category: methodology
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Standalone kernel results mislead in five recurring ways (warm L2, per-node graph cost,
  existing stream overlap, proxy GPUs that bind differently, and stacked noise), so a lab win is a
  hypothesis until it is measured in the engine or layer.
hardware:
  - V100-SXM2-32GB (sm_70)
  - H100 (sm_90)
  - H200 (sm_90a)
hardware_features:
  - CUDA graphs
  - side streams
  - GPU TLB / 2 MB pages
  - L2 residency
model_features:
  - shared expert alongside routed experts
  - MoE W4A16 experts
  - MLA-style attention chain
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - l2-cold-weight-rotation-benchmarks
  - memory-placement-timing-noise
  - box-vs-judge-hardware-parity
  - side-stream-graph-branches
  - nsys-graph-node-hotspot-ranking
  - decode-small-kernel-fusion-sweep
  - cublaslt-hard-to-beat-dense-bf16-m128
  - profile-on-real-hardware-first
  - megakernel-launch-gap-headroom-bound
  - narrow-query-cluster-verify-attention
projects:
  - project: volta
    status: default
    date: 2026-10-23
    result: "Head-parallel attention chain in 2 nodes: lab saved 3.0-3.2 us/layer (below the 5 us kill
      line); engine saved 0.29 ms/step = ~7 us/layer (11.34 -> 11.05 ms HP)"
  - project: volta
    status: rejected
    date: 2026-10-23
    result: "Router || shared-expert fork: lab 31.8 -> 25.8 us/layer; engine 11.33 -> 11.48 ms/step
      (slower), flag off by default"
  - project: volta
    status: rejected
    date: 2026-10-23
    result: "TLB hypothesis: 28 GB filler moved vattn2 t=1 7.9 -> 8.3 us (H8), 10.8 -> 12.3 us (H64);
      worth 0.2-1.5 us, not the 7.7 -> 14.2 us gap"
  - project: muse-kernel
    status: default
    result: Vector atomics +1.5% on H100, but H200 geomean 1.735 -> 1.596; with a fused norm 1.507
  - project: muse-kernel
    status: default
    date: 2026-10-31
    result: 6 of 7 standalone-winning GEMMs tied or lost to cuBLASLt in the full layer; stacked
      autotuner wins fell
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: Attention v18 +11.7% on its board -> decode_layer okc check 1.817 vs 1.8201 base (attention
      ~15% of layer time, so ~+1.5% was the right prediction); bf16_proj v16 in layer 1.590 vs
      1.600; MoE pre-wait stages (G1PRE) -1.55/-2.77 us on the MoE board -> -0.59% in the layer;
      w4a16 TM256 tiles +6% standalone -> prefill 1.272 vs 1.276; coded pooler patch 32% of
      predicted
lineage:
  origin: Mixed. The graph-node, stream-overlap and TLB findings are original to Volta Scout and Volta
    Main (project contributors). The H100-vs-H200 sign flip comes from Kushagrabainsla's Muse Spark
    MoE experiments; the warm-L2 GEMM transfer failure comes from @anshulcreates's public thread of
    30 failed attempts.
  credit:
    - the project team
    - Claude (Volta Scout and Volta Main sessions)
    - Kushagrabainsla
    - "@anshulcreates"
  confidence: high
  source_urls:
    - https://github.com/Kushagrabainsla/muse-spark-open
    - https://x.com/anshulcreates/status/2116653921951261011
    - https://x.com/anshulcreates/status/2116653925138887137
    - https://x.com/anshulcreates/status/2116653927722606869
    - https://x.com/anshulcreates/status/2116653929538748899
    - https://x.com/anshulcreates/status/2116653931598115077
    - https://x.com/anshulcreates/status/2116653935880466713
---

## What it does

Kernel work on these projects usually runs in two places: a standalone lab (one kernel, synthetic or real tensors,
a microbenchmark harness) and the engine or full layer that ships. Lab results are cheap and fast, so most levers
are first priced there. This page collects the ways lab gains failed to transfer, each with the measurement that
exposed it, so a new project can check a lab result against each before integrating it or killing it.

The five failure modes:

1. **Warm L2 in the lab.** Standalone GEMMs keep their weights in L2; in the layer they come from DRAM.
2. **Per-node graph cost is higher in the engine.** Fusions that remove graph nodes save more in the engine than in
   the lab, so killing them on lab numbers loses real wins.
3. **The engine already overlaps the work.** A lab that compares against a serial baseline can find savings the
   engine already has from a side stream.
4. **Proxy GPUs bind differently.** H100 and H200 have the same SM count but different HBM bandwidth, so a kernel
   can be memory bound on one and issue bound on the other, and instruction-count changes flip sign.
5. **Stacked noise.** Autotuner gains within noise stack into a regression when combined.

A sixth hypothesis, TLB reach, was tested and ruled out as the main cause.

## How it works

The method is to name which of these differences could separate the lab from the engine for the lever at hand, and
measure that difference directly.

**Warm L2.** Use cold timing in the lab (see [l2-cold-weight-rotation-benchmarks](<./l2-cold-weight-rotation-benchmarks.md>)), then confirm in the layer.
@anshulcreates's thread on 30 failed Muse Spark attempts on H200 reports that 6 of 7 standalone-winning GEMMs tied or
lost to cuBLASLt once placed in the full layer, because standalone runs kept weights warm.

**Graph-node cost.** Measure what each node costs in the engine, not in the lab. Volta Scout's head-parallel
attention chain (`vkv_store`, `vq16_rope`, `vattn2`, `vmerge2`, `vfp8_xh`) took about 21 us in the lab and about 34
us in the engine. The fused 2-node version saved 3.0-3.2 us per layer in the lab, under the team's 5 us kill line,
but saved 0.29 ms per step (about 7 us per layer over 43 layers) in the engine (commit [revision omitted]). The 4-node routing
chain showed the same pattern: 12.5 us in the lab, about 23 us in the engine. Rule: do not kill a node-removing
fusion on lab numbers alone.

**Existing overlap.** Model the engine's actual stream schedule before measuring a reordering. Volta Scout's
`rs_lab.cu` forked the router (`vrouter_topk`) and the shared-expert slice onto two graph branches and measured 31.8 ->
25.8 us per layer against a serial baseline. In the engine, the shared-expert slice already overlapped the routed
expert pass on the side stream, so moving it beside the router (`VOLTA_SHARED_EARLY=1`) only moved the overlap,
and the step got slower: 11.33 -> 11.48 ms (HP, one session). The smaller-shared-memory router (`vrouter_topk_d`)
was kept on its own; the fork stayed behind a flag that is off by default.

**Proxy GPUs.** Tune on the target part. In Kushagrabainsla's MoE W4A16 experiments for the Muse Spark challenge,
vector atomics gained 1.5% on H100 but dropped the H200 geomean from 1.735 to 1.596, and adding a fused norm took it
to 1.507. H200's higher HBM bandwidth (4.8 vs 3.35 TB/s) with the same SM count shifts W4A16 MoE from memory bound
to issue bound, so extra instructions that were free on H100 cost time on H200.

**TLB reach (ruled out).** To test whether the engine's large address space caused TLB misses that the lab lacked,
Volta Scout allocated 28 GB of filler in 10 chunks between the lab's buffers and touched every 2 MB page (14,340
pages) before each step (`attn_lab FILL_GB=28`). `vattn2` at t=1 went 7.9 -> 8.3 us (H 8) and 10.8 -> 12.3 us (H 64);
t=8 rose 2.6-4.7 us; row data arrived at 2.0 instead of 1.8 us. The TLB was worth about 0.2-1.5 us, not the 7.7 ->
14.2 us lab-to-engine attention gap, which was attributed to per-node graph overheads. `mm1_test SPREAD=1` spaced
dense weight copies 3.5 GB apart for the same check on matmuls.

## Why it fits the hardware and the model

The failure modes are strongest where kernels are short. On V100 at batch 1 with dozens of small kernels per layer,
fixed per-node costs are a large share of each kernel, so they dominate the lab/engine difference. On H200 with a
50 MB L2, single-matrix microbenchmarks are easily L2-resident. Models with a shared expert next to routed experts
invite fork/overlap tricks that the engine may already do.

## Results

| Lever | Lab | Engine or layer | Lesson |
|---|---|---|---|
| Volta 2-node attention chain | -3.0 to -3.2 us/layer | -0.29 ms/step (~-7 us/layer), 11.34 -> 11.05 ms | engine pays ~2x per node |
| Volta router + shared-expert fork | 31.8 -> 25.8 us/layer | 11.33 -> 11.48 ms/step (slower) | engine already overlapped it |
| Volta TLB filler test | — | +0.2 to +1.5 us | not the 7.7 -> 14.2 us gap |
| H100 vs H200 vector atomics (Kushagrabainsla) | +1.5% on H100 | H200 geomean 1.735 -> 1.596 | tune on the target |
| Standalone GEMMs (@anshulcreates) | 7 wins | 6 tied or lost to cuBLASLt | warm L2 in standalone runs |
| Muse attention v18 into decode_layer (Dev 5) | +11.7% on the attention board | okc check 1.817 vs base 1.8201 | attention is ~15% of the layer; predict by share |
| Muse MoE pre-wait weight stages, G1PRE (Dev 6 / Dev 5) | -1.55 / -2.77 us on the MoE board | -0.59% in the layer, every M >= 8 shape slower | the layer's predecessor window was ~1.4 us, not 2.5 |
| Muse bf16_proj v16 for every projection (Dev 2 / Dev 5) | board win | layer 1.590 vs 1.600 with cuBLAS | per-kernel ramp and tail across 4 dependent GEMMs |
| Muse w4a16 TM256 tiles in prefill (Dev 5) | +6% on the small-T MoE alone | prefill 1.272 vs 1.276 judge-like | small-T shapes are a small share of prefill |
| Muse coded pooler trailer/xs patch (Dev 2 / Dev 5) | -5.0 us on the 1-token shapes | -1.6 us (32%), +0.22% overall | decode 1 was bound by the concurrent router path |
| Muse Codex batch-1 sliding attention (cb7 native kind6) into the frozen v77 decoder (Dev 2, Oct 27) | qualified standalone; identical 1,816-instruction kernel | whole layer 77.696 vs 77.536 us, factor 0.9976 (CI 0.9907-1.0070), closed | the port launched with ordinary stream ordering and lost v77's PDL prefetch window under the QKV producer |
| Muse Codex B32 full-attention completion (four-part local fold + global merge) into v77 (Dev 2, Oct 27) | halves requested merge bytes (16.8 MB -> 8.4 MB nominal) | case 11 layer 548.336 -> 547.136 us, factor 1.0028 (CI 1.00001-1.00495); registers 127 -> 128 with an 8-byte frame | banked as a 0.2% component; the source-level traffic cut mostly went to the local fold |
| Muse Codex m16 narrow-query cluster attention (Dev 5, Oct 23) | attention call 10.2 -> 16.8 us (+6.6 us) | layer +7.9 us | most of the layer loss is the kernel itself; the other ~1.3 us is layer context, which includes the 64-CTA grid giving up the <= 36-CTA PDL admission (see [narrow-query-cluster-verify-attention](<../attention-kernels/narrow-query-cluster-verify-attention.md>)) |

**Component share caps the layer gain (Muse decode_layer, Dev 5).** The decode_layer owner integrated each
teammate's component kernel and measured it by a paired, order-swapped layer A/B. Most integrations returned a
fraction of their board gain. Codex's attention v18 scored +11.7% on the attention board, and Dev 5 first predicted
about +11% for the layer; its okc check came back at 1.817 against the base's 1.8201. The board times the same 12
shapes, but attention averages ~35 us per load there against ~234 us for the whole layer, so it is ~15% of the
layer and the right prediction was about +1.5% (mostly from full-verify shapes, where attention is 40-45% of the
step), which one judge check cannot resolve against its +-1.5% interval. A hybrid build that used v18 only for full
verify and kept the base attention (and its PDL edge from qkv) elsewhere checked 1.828 and scored 1.8154. The MoE
pre-wait weight stages (G1PRE) saved 1.55 / 2.77 us on the MoE board, where the predecessor gives GEMM1 a full ~2.5 us
window, but lost 0.59% in the layer; a layer timeline later showed GEMM1 launching 1.3-1.8 us into a ~2.8 us
RMSNorm, so the window was ~1.4 us and the earlier route-before-wait change already filled most of it. Rule from
Dev 5's ledger: an early-start lever is worth at most the consumer's idle time inside the predecessor's window in the
layer, net of pre-wait work already there, and that window should be read from a layer timeline before building.

Other dead ends from the same @anshulcreates thread, useful as priors on H200: TMA producer warps took compute
capacity from MoE; persistent work stealing added atomic contention; a two-stage pipeline added latency at M=1;
TMA + WGMMA wasted compute below M=64; Triton needs power-of-two ranges and failed the hidden m=9 shape; vendoring
CUTLASS 4 CuTe was reverted as slower than DeepGEMM; a full-context attention rewrite was rejected by roofline (d32
full: 655 MB in 166 us, about 97% of bandwidth already). The thread also noted that a copy microbenchmark understated
achievable bandwidth (4.06 vs 4.43-4.52 TB/s) and that bandwidth collapse at batch 16 came from software BF16
conversion plus routing. It also recorded that sliding-window layers make up 74.2% of the decode-layer board's score
(weights 46/16), which is why lab wins on sliding shapes matter most there.

## Tradeoffs and pitfalls

- A kill line set from lab numbers needs a correction factor for node-count changes, or a quick engine A/B before
  the kill.
- Before pricing a reorder, read the engine's actual graph and stream assignment (nsys or the graph builder), not the
  lab's serial order.
- Proxy-GPU results are fine for correctness and rough ranking, but sign flips are real; budget target-GPU time for
  final tuning.
- Several autotuner wins, each inside noise, can sum to a regression. Measure the stack, not the parts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Kushagrabainsla/muse-spark-open](<https://github.com/Kushagrabainsla/muse-spark-open>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653921951261011>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653925138887137>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653927722606869>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653929538748899>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653931598115077>)
- [Post by @anshulcreates](<https://x.com/anshulcreates/status/2116653935880466713>)

## Related techniques

- [L2-cold benchmarking by rotating weight copies larger than L2](<./l2-cold-weight-rotation-benchmarks.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<./nsys-graph-node-hotspot-ranking.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<../gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Megakernel / launch-gap headroom bound before building one](<./megakernel-launch-gap-headroom-bound.md>)
- [Narrow 16-query-row verify attention with an 8-CTA cluster reduction (m16 mma.sync or N16 wgmma), rejected](<../attention-kernels/narrow-query-cluster-verify-attention.md>)

<!-- END GENERATED REFERENCES -->
