---
id: fused-router-topk-publish
name: Fused router GEMV + top-k + shared-expert gate + activation publish
category: moe
secondary_categories:
  - launch-fusion
  - gemm-gemv
  - multi-gpu
summary: One kernel computes the router logits (plus extra columns such as the shared-expert gate or
  a pooler projection), lets the last CTA to finish pick the top-k in registers, and publishes
  routes and activations (to mapped host memory for another GPU, with a ready flag), so the separate
  top-k, publish and signal launches disappear.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - H200 (sm_90a)
  - H200 SXM 8x NVLink node
hardware_features:
  - last-block atomic counter pattern (atomicAdd / atom.acq_rel, red.release, st.release, ld.acquire)
  - __threadfence_system
  - PCIe write-combined mapped host buffers
  - warp shuffles
  - PDL (griddepcontrol)
  - mma.sync m16n8k16 BF16
model_features:
  - MoE top-8 of 256 routed experts
  - MoE top-10 of 512 routed experts
  - shared expert with sigmoid gate
  - FP32 sigmoid + bias router (Muse Spark)
  - latent pooler 8192 -> 4096 before the experts (Muse Spark)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - warp-top-k-expert-router
  - exact-fp32-router-ffma-tiny-m
  - exact-fp32-router-bf16-hi-lo-split
  - fused-router-latent-projection-gemm
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - write-combined-host-store-coalescing
  - release-atomic-instead-of-threadfence
  - last-arriver-split-merge-ticket
  - one-warp-routing-prep-overlapped-with-pdl
  - early-expert-weight-tma-before-routing
  - instruction-cache-hot-code-budget
  - fused-moe-routing-dispatch-chain
  - pdl-trigger-wait-placement
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: route_gap between GPU0 routing and GPU1 start 149 -> 3.8 us (2x RTX 3090, verify T<=8); with
      the 42/58 lm_head split 11.75 ms/step (326 tok/s)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: route + shared expert T=1 26.0 -> 20.5 us (RTX 5090 layer bench); route T=1 0.30-0.34 ->
      0.22-0.24 ms, T=5 0.43-0.45 -> 0.34 ms per step
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: Router+pooler in one launch kept; every serial top-8 fold into a neighbour lost 13-22 us;
      fused T=256 router+meet+top-k 17.0-17.4 vs 13.73 us control (rejected); last-arriver hand-off
      measured 1.35 us, predicted 2.5-3.5 us saving at d1, never landed
  - project: muse-serving
    status: superseded
    date: 2026-10-23
    result: Opt-in, not measured separately before the Oct 23 freeze; superseded by the Nov stack's
      router_gemm
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "parallel top8 route-node deletion: ordered Screen .9962, exact search .9484/.9615, guarded
      prefix .9803/.9673, native radix .5736/.5341; fused large-verify norm+top8 .541/.596"
lineage:
  origin: "Router+latent projection in one launch: NVIDIA TensorRT-LLM dsv3RouterGemm /
    router_latent_gemm_mma_kernel; exact FP32 router inside the pooler: alygg77
    (okc-muse-spark-kernels); last-arriver top-k with a ready flag: sgl-nvidia-mega; per-CTA
    redundant selector: vLLM PR #64893; router + shared-gate rows in one GEMV: Strata's LFUSE
    (credited in q4x's code comment). The cross-GPU inline flag publish (q4x) and the fused route +
    top-10 + x publish (qfnx) are original to those projects."
  credit:
    - NVIDIA TensorRT-LLM
    - alygg77
    - SGLang NVIDIA team (sgl-nvidia-mega)
    - vLLM contributors
    - Strata (Niko1221 / @coldniko; @superalesha's alesha-pro fork)
    - "KDA team (SGLang #45508)"
    - the project's q4x and qfnx agents
    - Muse kernel team (Dev 2, Dev 5, hj Codex lanes)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM/pull/21356
    - https://github.com/Niko1221/Strata
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/sgl-project/sgl-nvidia-mega
    - https://github.com/sgl-project/sglang/pull/45508
    - https://github.com/sgl-project/sglang/pull/47636
    - https://github.com/vllm-project/vllm/pull/64077
    - https://github.com/vllm-project/vllm/pull/64893
    - https://github.com/vllm-project/vllm/pull/64955
---

## What it does

In an MoE layer at decode or small verify widths, the router is a tiny GEMV (256 or 512 output rows) followed by a
top-k over those logits, followed by some step that makes the routes and the activations visible to the expert
kernel. Done as separate kernels, each step is a launch plus a dependency edge, and at batch 1 those edges cost more
than the arithmetic. When the experts live on another GPU, the publish step also has to cross PCIe and signal the
other device.

The fused route kernel does all of it in one launch. Every CTA computes some router rows (and any other rows that
read the same normalized input: the shared-expert gate, or Muse's pooler projection). The CTA that finishes last,
detected with an atomic counter, runs top-k on the complete logits. The kernel then writes the routes, routing
weights and activations where the consumer reads them and raises a flag. The separate top-k kernel, publish kernel
and host-side signal (for example a `cuStreamWriteValue32` node in a CUDA graph) are gone.

## How it works

**Shared-input GEMV with extra rows.** The router weight `[E, D]` and the extra weight rows are treated as one
concatenated row space. In q4x (`gemv_bf16_aux1_k2048`, the "Strata LFUSE trick") the 256 router rows of
`[256, 2048]` BF16 and the single shared-expert gate row `[1, 2048]` share one grid of `ceil(257/4) = 65` CTAs with
one warp per row; the warp whose row index equals `rows_a` reads the gate weight instead. Each warp keeps one FP32
accumulator per token (`MT` = 1, 8 or 16 templated) so the input `x` is read once for all rows. qfnx's
`dense_route_fused` does the same over 512 router rows plus the shared gate at `D = 2560`, accumulating in FP32 so
near-ties pick the same experts as the reference (a BF16 logit path mismatched on near-ties).

**Last-arriver top-k.** After writing its logits, every CTA does `__threadfence(); __syncthreads();` and thread 0
does `atomicAdd(counter, 1)`. The CTA that sees `gridDim.x - 1` is last; it fences again, reads all logits with
`__ldcg` (bypassing L1, which may hold stale lines) and runs the warp top-k: each lane holds `E/32` values, finds its
local best, and a 5-step `__shfl_xor_sync` butterfly picks the global best with ties broken to the lower expert id.
The winner's lane masks its value to `-inf`, and the loop repeats k times (8 for Qwen4, 10 for Qwen3.8-Flash-Next with
softmax renormalization). The last CTA resets the counter to 0 so the kernel is graph-replay safe without a memset.

**Publish and flag.** q4x's `router_topk8_publish_t8_inline` (2x RTX 3090, experts split across both GPUs, GPU1 on a
PCIe 3.0 x4 chipset link) launches one CTA per verify token (T <= 8). Warp 0 reduces the split-K router partials
(`k_splits` of 4) and runs top-8; warps 1-7 stream the token's activation (BF16, or Q8 with per-32 FP16 scales) into
a write-combined mapped host buffer that GPU1 reads. Each CTA then issues `__threadfence_system()` and increments
`done_cnt`; the CTA that observes the final count writes `*route_flag = flag_val` and fences again. GPU1 waits on that
flag with `cuStreamWaitValue32`. Tokens beyond the active count (adaptive verify cutoff `active_t_dev`) write `-1`
routes and still take part in the count, so the flag always fires. The same last-CTA pattern is used in the other
direction: GPU1's 32-CTA `moe_trellis_down_reduce` writes an inline completion flag for GPU0.

**Muse Spark variants (H200).** Muse Spark's router reads the pooled RMSNorm of the hidden state and must match
SGLang's reference exactly: FP32 activation and FP32 weight up to 8 tokens, BF16 hi+lo split GEMMs above. Three
fusions were explored:

1. Router columns in the pooler launch. TensorRT-LLM's `router_latent_gemm_mma_kernel` runs 896 FP32-out router
   columns and 3,584 BF16-out latent columns in one launch; a per-CTA column switch picks the weight pointer and
   output dtype; `mma.sync m16n8k16` BF16 with 14 warps splitting K and a deterministic shared-memory reduce. alygg77
   made the exact FP32 router nearly free by streaming the `256 x 8192` FP32 router weight between the pooler's own
   weight stages, using CUDA-core `fmaf` with a fixed-order quarter reduction for determinism. This removes SGLang's
   side-stream router, whose cross-stream join is a full graph edge that blocks PDL into the MoE.
2. Last-arriver top-k inside the pooler (designed 2026-11-01, `batch1-dataflow-1101.md` step 2). The router tile is
   computed first (8.4 MB). Each CTA writes its logits and `red.release`-es a counter; the last arriver
   (`atom.acq_rel`) computes top-8 and route weights in FP32 exactly as the route kernel, `st.release`-es the ids and a
   ready flag, and the pooler rows stream on. The MoE producer polls the flag with `ld.acquire` and issues its first
   expert weight stages before its own `griddepcontrol.wait`. Consumers recompute the pooled RMSNorm per CTA from L2
   (4,096 values) instead of waiting for it. sgl-nvidia-mega's variant has each warp compute its own token's top-10
   so the expert ring starts early.
3. A redundant per-CTA parallel selector (vLLM [#64893](<https://github.com/vllm-project/vllm/pull/64893>) style): every CTA of the neighbouring kernel builds the same
   top-8 table itself instead of one warp doing it serially.

## Why it fits the hardware and the model

The idea pays when the router GEMV and top-k are short compared with the fixed costs around them: a launch, a graph
edge, or a host-mediated signal. On the 2x3090 q4x box the fixed cost was a 149 us gap between GPU0's routing and
GPU1's first expert work, because a serialized publish kernel and a `cuStreamWriteValue32` graph node sat between
them. Folding the publish into the router and signalling from the last CTA removed almost all of it. Mapped
write-combined host memory is what makes this possible without P2P: GPU0's stores go straight across PCIe and the
flag becomes visible after `__threadfence_system`.

The shared-gate fusion works for any model whose shared-expert gate is a single row over the same normalized input
as the router (Qwen4-35B-A3B, Qwen3.8-Flash-Next). The pooler fusion is specific to Muse Spark, whose router and
8192 -> 4096 latent pooler read the same input.

It does not pay when the top-k becomes a serial tail on the critical path. On H200 at batch 1 an in-kernel
dependency through global memory costs more than a kernel boundary (measured at 132 CTAs: counter barrier 0.92 us,
last-arriver hand-off 1.35 us, one-CTA flag broadcast 0.73 us, empty PDL kernel boundary 0.56 us, cluster barrier
0.21-0.25 us). A fold only wins if the hand-off completes well before the consumer needs it, which is why the Muse
design published routes about 13 us before the MoE used them rather than making the MoE wait.

## Results

| Project | Variant | Conditions | Result |
|---|---|---|---|
| q4x | `router_topk8_publish_t8_inline`, last-CTA flag | 2x RTX 3090, Qwen4-35B-A3B, verify T <= 8 | route_gap 149 -> 3.8 us; with the 42/58 lm_head split, 11.75 ms/step (326 tok/s) |
| q4x | LFUSE router + shared gate GEMV | RTX 3090 | default, not measured in isolation |
| qfnx | `dense_route_fused` (logits + shared gate + top-10 + x copy) | RTX 5090 layer bench, Qwen3.8-Flash-Next | route + shared expert T=1 26.0 -> 20.5 us |
| qfnx | `route_auto` in the engine | per decode step | route T=1 0.30-0.34 -> 0.22-0.24 ms; T=5 0.43-0.45 -> 0.34 ms |
| muse-kernel | Router folded into the coded pooler GEMV (priced) | H200, decode 1 / verify 1 | priced 2 us (d1) and 6 us (v1) worse: 58 MB serial stream ~18.1 us before top-k can start; not built (Oct 23) |
| muse-kernel | cand53 / cand54, route_k folded into the MoE | H200 | +13.6 / +16.5 / +22.3 us and +13 / +21 us; the stub alone +4.2 / +6.5 us |
| muse-kernel | fold v2 | H200 | 14.4 us cold, 4.6 us warm vs <= 3.5 us it could save: rejected |
| muse-kernel | r256f: T=256 router wgmma + grid meet + top-k in one kernel | H200 | f1 17.41, f2 16.97 us vs 13.73 us control (Triton router + routing kernel): rejected |
| muse-kernel | Exact FP32 router inside the pooler (alygg77) | H200 | parity with a BF16 router (d1 -1.0 us, v1 +1.9 us); a separate FP32 GEMV costs +5.5 / +6.5 us (-2.27% board) |
| muse-kernel | Lane S3, per-CTA parallel top-8 (Nov 3) | H200, hj Codex lanes | rejected: bound re-priced to ~1.6% (route node 1.6-2.2 us at every shape, MoE ramp <= 0.86 us); native integer selector scored .759 / .762, guarded exact uint32 selector .9966 / .9967; nine native CUDA top-8 builds by four lanes lost 0.5-8% (trap 12); Triton route kernels kept |
| muse-kernel | v26 coded pooler + hi+lo router rows, top-8 in epilogue | H200, T=16/32 | planned; predicted -8 to -12 us per layer (confidence 0.4); earlier v26 coded pooler +5.8 us because of router contention |
| muse-serving | `SGLANG_MUSE_FUSED_ROUTER_POOLER` (CodedLinear) | 8x H200, SGLang patch | opt-in, not measured separately; superseded |

External numbers recorded as lineage: TensorRT-LLM routerGemmMma on B200 (graph, L2 warm) 2.79 vs 7.36 us cuBLAS at
M=1, 3.77 vs 7.62 at M=8, 4.70 vs 6.64 at M=16. Helion's SGLang #44798 router + pooler + top-8 + quant megakernel
13.4 -> 12.7 us on GB300. SGLang [#45508](<https://github.com/sgl-project/sglang/pull/45508>) CuTe-DSL FP32 router GEMV (512 threads, one expert row per CTA, 128-bit FP32
loads, fixed-order warp then smem reduce, no split-K) GB300 cold 6.24 -> 4.19 us, warm 4.35 -> 2.14 us. vLLM [#64955](<https://github.com/vllm-project/vllm/pull/64955>)
moved the padding mask inside the fused top-k: 5 launches -> 1, 43-70% shorter span. TensorRT-LLM [#21356](<https://github.com/NVIDIA/TensorRT-LLM/pull/21356>) does all routing in one kernel up to 128 tokens (sorted picks, lowest id wins ties) and runs the FP32 router on 3xTF32 tensor cores from 16 tokens, with the pooler and pre-norm on a side stream parallel with the router. vLLM [#64077](<https://github.com/vllm-project/vllm/pull/64077>) (NVIDIA, GB300) has routing write the expert metadata directly as part of a fused decode path that reached 1.53x single-stream at TP8.

**Muse decode layer (Nov 1-3, 2026).** Seven builds that deleted the route node lost 13-22 us, because each chose the top-8 serially in one warp (6.9 us of a 13.4-us fold). smallt's lead D tried parallel selectors: ordered Screen .9962, exact search .9484/.9615, guarded prefix .9803/.9673 and a native radix selector .5736/.5341. A fused large-verify pooled norm + warp top-8 with one CTA per token ran .541/.596; timing the halves showed the selector alone took 9.8-10.3 us against 5.6-6.4 us for the norm. Publishing router partial readiness before the remaining pooler stages moved route entry from 31.66 to 18.45 us, but the pooler itself grew from 15.87 to 16.59 us and the layer was flat (.9999/.9993). Separately, passing kernel Params as `__grid_constant__` cut the route stub cost from 4.2 to 0.6 us on one base and produced identical SASS on the M1/M8 MoE kernels.

## Tradeoffs and pitfalls

- **Serial top-k kills folds.** Seven Muse builds that folded top-8 or the pooled norm into a neighbour lost 13-22 us
  or 5.5-7.5% at d1 because one warp chose top-8 serially (6.9 us of a 13.4 us fold). Either publish early enough that
  the hand-off is hidden, or make every CTA select in parallel.
- **Instruction-cache cost in the consumer.** Adding a route stub to the MoE hot loop cost +4.2 us by itself
  (instruction fetch). Passing kernel parameters as `__grid_constant__` Params cut the stub cost from 4.2 to 0.6 us.
  Keep extra code out of the expert kernel.
- **System fences are expensive on Ampere.** qfnx found a per-CTA `__threadfence_system` cost about 10 us on the RTX
  3090, so `dense_route_tail` copies `x` without a system fence and signals the consumer with a stream write after
  the kernel. q4x pays the system fence per CTA but launches only T CTAs. Decide per kernel which side of that trade
  you are on.
- **Reset the counter in the kernel.** Both q4x and qfnx have the last CTA zero the counter, so CUDA graph replays
  start clean. Inactive tokens must still increment the counter or the flag never fires.
- **Router precision is part of correctness.** SGLang runs the Muse router in FP32 up to 8 tokens and as BF16 hi/lo
  GEMMs above; a BF16 router activation at T <= 8 does not follow the reference (cand88b had that bug, priced about
  3.8% on v1s/v1f). The FP32 router copy must stay unrounded: 5e-8 error against 2e-3 for a BF16 copy; the compliant
  router matched top-8 in 882 of 882 checks. alygg77's FP32 router input cost 3.8% on the judge against 1.8% locally,
  so the judge charged about twice the local price. harikanthl's notes read the rules as allowing hi+lo at any batch;
  the readings conflict.
- **Folding can serialize the stream.** Putting 8 MB of FP32 router weight behind 50 MB of coded pooler weight means
  top-k cannot start until ~18 us of streaming finishes; the +1.9 us of side-stream contention paid without the fold
  was cheaper.
- **Residency limits for in-kernel meets.** In r256f, cluster size 4 allowed only 30 four-CTA clusters at 192 KB
  shared memory, so a 128-CTA grid meet could not be co-resident (deadlock risk), and top-k after the meet took 4-5 us
  because only 2 warps per CTA did it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[TRTLLM-17146\]\[feat\] Add the Muse Spark Open decoder fast paths](<https://github.com/NVIDIA/TensorRT-LLM/pull/21356>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [sgl-project/sgl-nvidia-mega](<https://github.com/sgl-project/sgl-nvidia-mega>)
- [\[Perf\] \[KDA\] muse_spark: Run the one-token router GEMV on CuTe DSL](<https://github.com/sgl-project/sglang/pull/45508>)
- [\[Perf\] \[NVIDIA\] muse-spark: TF32 cluster split-K GEMM for the decode router logits](<https://github.com/sgl-project/sglang/pull/47636>)
- [\[Perf\] Muse Spark Open Specialized Decode: Optimized GB300 Decode (1.5x)](<https://github.com/vllm-project/vllm/pull/64077>)
- [\[Perf\]\[DSv4.1\] DeepSeek-V4.1-Flash specialized decode on Hopper (H200 TP4)](<https://github.com/vllm-project/vllm/pull/64893>)
- [\[Perf\]\[MoE\] Fuse padding skipping in grouped and Muse prepared routing](<https://github.com/vllm-project/vllm/pull/64955>)

## Related techniques

- [Single-warp top-k expert router](<./warp-top-k-expert-router.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<../gemm-gemv/exact-fp32-router-ffma-tiny-m.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Router logits and latent/pooler projection in one GEMM launch](<../gemm-gemv/fused-router-latent-projection-gemm.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [Early expert-weight streaming before routing finishes](<./early-expert-weight-tma-before-routing.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)

<!-- END GENERATED REFERENCES -->
