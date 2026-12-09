---
id: last-arriver-fused-moe-finalize
name: Last-arriver fused MoE finalize
category: moe
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Fold the MoE combine (per-route norm plus router-weighted top-k sum) into the producing
  GEMM by giving each route or output stripe an arrival counter, so whichever CTA completes it does
  the finalize, with parity-flipped counters so CUDA-graph replay needs no memset; every version
  tried on the Muse Spark W4A16 MoE (H200) was slower than a separate PDL finalize kernel.
hardware:
  - H200 (sm_90a)
hardware_features:
  - red.release.gpu / ld.acquire counters
  - red.add FP32 global atomics
  - CUDA graphs
  - PDL
model_features:
  - post-expert per-route RMSNorm before the router-weighted sum
  - MoE top-8 of 256
  - EP8 (32 local experts)
models:
  - Muse Spark challenge model (moe_w4a16 and decode_layer tasks)
bottleneck: latency/launch
related:
  - fused-moe-combine-finalize
  - bulk-reduce-topk-combine
  - in-gemm-last-cta-split-k-reduce
  - software-grid-barrier-parity-counters
  - gemm1-gemm2-readiness-signaling
  - persistent-two-phase-single-launch-moe
  - monomoe-weight-major-persistent-moe
  - in-gemm-routing-no-prep-kernel
  - split-i-fused-moe
  - cooperative-finalize-grid-barrier
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "bs1 / bs32 pod spans: v17 36.4 / 147.6 us; fused 48.5 / 181.2; counting only 34.1 / 152.3;
      no finalize at all 29.2 / 130.6"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: "one last CTA owns the output: -6.163%; four last arrivals keep four output CTAs: -4.509%;
      plus route weights cached at routing: -4.712%"
  - project: muse-kernel
    status: rejected
    date: 2026-10-29
    result: "Simulated before building: saves ~2 us at v16 / v32 (~0.2%), closed on paper"
lineage:
  origin: "Published by FlashInfer's MonoMoE (stripe-owner counters with launch parity, PRs #3424 and
    #4027), FlashMoE / FlashDMoE (processor.cuh notifyNext, the tile that completes tileSync[idx]
    publishes follow-on work) and DeepGEMM (reset-free grid_sync and parity-flipped readiness
    bitmasks). The per-route counter convention used in v18 was Muse Dev 1's from his batch-1
    kernel."
  credit:
    - FlashInfer MonoMoE authors
    - FlashMoE (FlashDMoE paper) authors
    - DeepSeek DeepGEMM
    - FlashInfer SM90 fused MoE (use_fused_finalize)
    - Muse Spark Dev 1 and Dev 4
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2506.04667
    - https://arxiv.org/abs/2609.04244
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/flashinfer-ai/flashinfer
---

## What it does

After the down projection (GEMM2), an MoE layer must turn per-(token, expert) rows into one output row per token:
for Muse Spark that is an RMSNorm of each expert's output, a multiply by the router weight, a sum over the token's
top-k slots, and a BF16 store. The usual way is a separate finalize kernel after GEMM2. In the moe_w4a16 kernel (v11)
that finalize cost 3.5-8.5 us, plus a kernel boundary and a memset of any flags.

The last-arriver idea removes that kernel. Every contributor to a route (or to a token, or to an output column stripe)
increments a counter with release semantics when it finishes. The CTA whose increment reaches the expected total
knows that all inputs are in place, so it performs the finalize for that route right away, while other CTAs are
still streaming weights. Counters are compared against a per-launch parity or generation instead of being reset, so
no memset launch is needed and CUDA-graph replay stays valid.

## How it works

There are three published variants of the same protocol:

- **MonoMoE stripe owners** (FlashInfer `csrc/fused_moe/monomoe/src/moe.cuh` L200-240). Each down-projection block
  bumps `down_ready[parity][col_stripe]`. Only the 8 stripe-owner blocks spin until the counter reaches 16, then cast
  FP32 -> BF16; no grid barrier. The parity comes from a per-block `launch_flip[blockIdx]` counter, and the prologue
  zeroes the other parity's flags, so a zeroed scratchpad is needed only once (L79-107). Writers release; only the
  waiting owner acquires.
- **FlashMoE `notifyNext`** (`csrc/include/flashmoe/processor.cuh` L168-212): the tile that brings `tileSync[idx]`
  to its total resets it and publishes the follow-on work. This is the plain "last arriver acts" form.
- **DeepGEMM reset-free barriers** (`comm/barrier.cuh` `grid_sync` L33-55): SM0 adds `0x80000000 - (N-1)`, every other
  SM adds 1, and waiters watch the top bit flip, so the counter never needs a reset. The mega MoE readiness masks use
  `red_xor_rel(mask, 1 << n)` with the expected parity flipping each ring generation.

The Muse v18 version, built by Dev 4 inside GEMM2 of the moe_w4a16 kernel:

1. Each route has an arrival counter (the owner resets it, per Dev 1's convention from his bs1 kernel). Every GEMM2
   work item that contributes to a route does a CTA-wide barrier, a fence and an atomic increment.
2. The CTA that completes a route runs a warp-per-route finalize: sum of squares over (1 + w) y for the RMSNorm, then
   `red.add` of the normalized, router-weighted row into FP32 token sums.
3. The CTA that completes a token's last local route converts the FP32 sum to BF16.

The proposed large-T version (decode-wf, 2026-10-29) used fixed per-stripe counters set up at load, MonoMoE's
parity flip and writer-only acquire, and FP32 accumulation only.

## Why it fits the hardware and the model

The appeal is the batch-1 and small-batch regime: the finalize is a short, dependent chain (read partials, reduce,
write), and a separate kernel adds launch latency and a GEMM2 tail during which nothing else runs. With PDL the
finalize kernel already starts as GEMM2 drains, which shrinks the prize.

Muse Spark's model makes it harder than in MonoMoE or DeepGEMM. Those kernels apply the router weight in the GEMM1
epilogue, so the combine becomes an unweighted sum that atomics can do directly. Muse applies an RMSNorm to each
expert's output before the router weight, and the norm cancels any scale applied before it, so the weight cannot
move upstream. The finalize therefore needs the complete row of each route (for the sum of squares) before it can do
anything, which forces a real dependency per route instead of a fire-and-forget atomic add.

## Results

| attempt | shape | result | why |
|---|---|---|---|
| v18 fused finalize in GEMM2 (Dev 4, 2026-10-23) | bs1 / bs32, pod H200 timeline spans | v17 36.4 / 147.6 us; fused 48.5 / 181.2; counting only (finalize work skipped) 34.1 / 152.3; no finalize at all 29.2 / 130.6 | counting alone costs +5 / +22 us; the warp-per-route work +14 / +29 us of dependent L2 round trips at the tail |
| hj loop, M1 last-arrival output ownership | decode_layer M=1 | one last CTA -6.163%; four last arrivals -4.509%; with route weights cached at routing -4.712% | retiring CTAs early and moving flag cleanup did not help the epilogue |
| Last-arriver finalize in GEMM2 at bs8-32 (Dev B, bundle3, devb 69104ea, 2026-10-26) | fast path vs bundle3, fast-moe-e5125fbaccb2, 22/22 correct | bs8 x0.800 (+18 us), bs16 x0.789 (+27), bs32 x0.811 (+31); bs1/128/256 unchanged (path off); priced -1.1 to -2.1 us | to be exact every consumer thread must fence its split-K y atomics before each item's per-token count; that fence waits for the atomics and stalls the ring 3-4 times per CTA, and the finalize then runs inside CTAs that still have items |
| Grid-exit last-arriver finalize at bs1, priced from stamps (Dev B) | bundle3 d1 | about -1.3 us (range -0.6 to -2.3) against a 2 us line; not built | GEMM2's last exit to finalize exit is 3.8 us: 1.3 us finalize launch and PDL wait plus 2.5 us of latency-bound work (2 x 16 KB y rows from L2, norm, 8 KB write) that does not shrink in GEMM2's last CTA; the release + atomic + acquire costs ~0.6-0.7 us |
| barrier-shadow finalize for the large-T WGS kernel | v16 / v32 | simulated ~2 us saving (~0.2%), closed on paper | one token's finalize is 3.6-4.7 us, and the last-ready tokens set the tail |

The v18 analysis gives the bound: even an ideal fold keeps a ~2-3 us dependent read/reduce/write chain, while the
separate PDL finalize already takes ~3.5 us, so the most it could save was ~1-2 us. the project's Mechanism Lab review
(proposal moe-w4a16/007) closed it with the same numbers: "per-item completion and warp-per-route work overwhelm the
saved finalizer interval." The kernel stayed on v17 with a separate PDL finalize.

The same Mechanism Lab review (2026-10-23, HANDOFF.md and proposals/INDEX.md) closed several other moe_w4a16 kernel
structures alongside the fused finalizer, recorded in one lab entry: a half-K GEMM1 tail split gained only +0.421% on
two shapes against a 1% gate (quarter-row splits were also rejected; see moe-last-wave-tail-splitting); a no-math
I-slice skeleton ran ~26 us against a 19 us gate; Dev 1's dynamic within-request scheduler measured d16 104.0 vs
103.8 us and d32 186.6 vs 184.3 us; `mbarrier.try_wait` hints of 1 us / 100 us and removing the per-stage
`__syncwarp` stayed within +/-0.8%; and a WGMMA shared-memory residency path was killed because register admission
needs <= 96 registers.

## Tradeoffs and pitfalls

- **Every thread that wrote atomics must fence, not thread 0.** Dev B's bs8-32 build first fenced from thread 0 only,
  which is wrong for split-K atomics issued by all consumer threads; tokens with no local route also need zeroed
  rows before the finalize reads them.
- **The counting is the cost.** In a persistent pipelined GEMM, a CTA-wide barrier plus a fence per work item stalls
  the stage pipeline. Counting alone added 5 us at bs1 and 22 us at bs32 before any finalize work.
- **Stale counters.** FlashInfer PR #4027 documents MonoMoE giving cosine similarity 0 at M = 1 because counters
  were not reset between launches; launch parity is the fix. Any counter that is not reset by its owner needs a
  parity or generation scheme under graph replay.
- **Router weight placement.** A per-expert post-norm cancels any scale applied before it, so the weight cannot be
  folded into GEMM1 the way DeepGEMM and MonoMoE do.
- **Precision.** FlashInfer's SM90 fused finalize uses a BF16 bulk reduce, which changes accumulation precision
  versus an FP32 sum. The Muse design required FP32 only.
- **Async-proxy fences.** If a TMA read consumes data written by generic stores in another CTA, the acquire must be
  followed by `fence.proxy.async.global` (Mirage does this; FlashInfer has an open PR #6225 for a missing one in
  MonoMoE).
- In the Muse serving track, an unrelated "fused expert finalize" in SGLang (speed2) made 4 of 13 low-load requests
  collapse to 1.2-1.3 tokens per verify and was withdrawn; a repaired version (FAR2) shipped in next5l with
  +0.28% / -0.71% at 16 / 32 users. That was a fused epilogue in the serving path, not a last-arriver counter.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashMoE: Fast Distributed MoE in a Single Kernel](<https://arxiv.org/abs/2506.04667>)
- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)

## Related techniques

- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [TMA bulk-reduce top-k combine](<./bulk-reduce-topk-combine.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Fine-grained GEMM1 -> GEMM2 readiness signaling inside one MoE launch](<./gemm1-gemm2-readiness-signaling.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Routing inside the MoE GEMM CTAs (no prep kernel)](<./in-gemm-routing-no-prep-kernel.md>)
- [Split-I fused MoE: CTA owns an intermediate slice end to end](<./split-i-fused-moe.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)

<!-- END GENERATED REFERENCES -->
