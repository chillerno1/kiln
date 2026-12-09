---
id: activation-before-weight-flood
name: Issue the activation load before the weight ring flood
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: In a small-M weight-streaming GEMV, issue only the first weight chunk, wait for the
  activation x, then issue the rest of the ring, so x's small DRAM request does not queue behind
  every SM's ring of weight requests; the team's variants that issued the whole ring early or
  reordered x ahead of the CTA barrier did not help.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async.bulk global->shared with mbarrier completion
  - HBM request queueing
  - 132 SMs
model_features:
  - BF16 projections stored as a 12-bit coded format (gemv12)
  - batch m = 1..32 decode
models:
  - "{'Muse Spark challenge model (bf16_proj board': 'qkv'}, pooler, unpooler, router, o)"
bottleneck: latency/launch
related:
  - fixed-cost-decomposition-streaming-kernel
  - gemv-activation-smem-staging
  - littles-law-bytes-in-flight-weight-streaming
  - pdl-weight-preload-before-wait
  - mbarrier-ring-protocol
  - in-kernel-globaltimer-phase-stamps
  - cta-contiguous-weight-ranges
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "Default ordering kept. EARLY (whole ring before the x wait): -2% on qkv/pooler m1 in a
      short run, dropped. XFIRST (x copy before the CTA barrier): neutral alone (x1.2059 ->
      x1.2039), worse on top of TRAILER+PUSH (x1.2313 -> x1.2161), killed"
lineage:
  origin: The ordering rule and its arrival model are original to the project's Muse team (sass-gemm
    m1/m8 branch, 2026-10-23). The diagnosis came from a research pass over production small-M
    kernels (TensorRT-LLM tinygemm2, FlashInfer dense_bf16_gemm_warp_splitk, SGLang
    hopper_bf16_gemv), in which the activation never gates the weight stream.
  credit:
    - the project's Muse kernel team (sass-gemm m1/m8 worker, Dev 2 owner of bf16_proj)
    - NVIDIA TensorRT-LLM (tinygemm2 precedent)
    - FlashInfer (warp split-K GEMV precedent)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/sgl-project/sglang
---

## What it does

A decode GEMV at m = 1..32 tokens streams a large weight matrix from HBM and multiplies it by a tiny activation x
(a few KB). Each CTA fills a ring of shared-memory stages with weight chunks via TMA bulk copies, and the first MMA
needs x too. If every CTA on 132 SMs issues its whole ring before x, the HBM queues fill with weight requests and x's
request waits behind them. On the Muse bf16_proj board, x arrived 1.6-2.8 us after the first warp entered the kernel.

The technique is to issue only the first weight chunk, wait for x, then issue the rest of the ring. The first chunk
still overlaps the x round trip, while the bulk of the flood starts after x has landed.

## How it works

In the gemv12 prologue, lane 0 of the issuing warp:

1. initializes the S stage mbarriers and fences the init (`fence.mbarrier_init.release.cluster`);
2. issues weight chunk 0 (`mbar_expect` with the chunk bytes, then a `cp.async.bulk` global->shared on that barrier);
3. `__syncwarp()`, then all threads wait on `xbar`, the mbarrier for the x copy;
4. after x lands, lane 0 issues chunks 1..S-1.

```cpp
if (lane == 0) {
  for (int i = 0; i < S; ++i) mbar_init(smem_u32(&bars[i]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (n_chunks > 0) issue(0);              // the rest after x lands, so x doesn't queue behind them
}
__syncwarp();
mbar_wait(smem_u32(&xbar), 0);
if (lane == 0)
  for (int c = 1; c < S && c < n_chunks; ++c) issue(c);
```

The team fit x's arrival time on all 8 m1/m8 shapes to within -9..+11%:

`t_x = 1.0 us + 0.85 x Q / 4.6 TB/s`, where Q is the first-wave megabytes (chunk 0 of every warp plus every CTA's x).

The model says x's arrival grows with the bytes requested before it, which is the reason to keep the pre-x issue to
one chunk.

**Variants tried.** `BF12_EARLY` issued the whole ring before the x wait. `BF12_XFIRST` issued the x copy before the
CTA barrier and the unit arithmetic, using `mbarrier.expect_tx` without an arrive so the barrier could be armed early.

## Why it fits the hardware and the model

The H200 has 132 SMs. With roughly 100 KB of ring per SM, a full first wave is about 13 MB of requests, which takes
about 3.4 us to drain at 3.9 TB/s. A request for x issued after that wave waits for most of it. Production small-M
kernels avoid the problem structurally: TensorRT-LLM's tinygemm2 and FlashInfer's warp split-K GEMV load weights from
warps that never wait on x, and a separate warp loads x one ring stage at a time into the same slot, so the first MMA
needs only stage 0's x tile. FlashInfer also issues weight tile 0 before mbarrier init. In a single-issuer design like
gemv12, ordering the prologue is the cheap substitute.

The effect only matters at small m, where the whole kernel takes 10-25 us and the fixed costs (x wait, cold start,
combine, epilogue) are a large share. At large m the weight stream dominates.

## Results

| switch | what | result (H200, scripts/bf16_ab.py, SGLang and candidate arms alternating, 30-40 reps) |
|---|---|---|
| default | chunk 0, wait x, rest | x lands 1.6-2.8 us after entry on the 8 m1/m8 shapes (cold replay after a 256 MB flush) |
| EARLY | whole ring before the x wait | -2% on qkv/pooler m1 (short run): dropped |
| XFIRST | x copy before CTA barrier and unit math | neutral alone (x1.2059 -> x1.2039); on top of TRAILER + PUSH x1.2313 -> x1.2161: killed |

The "x" figures are geomean speedups over SGLang's stock kernel for the m1/m8 qkv/pooler/unpooler shapes.

The worker's conclusion: the remaining m1/m8 fixed time is x's DRAM round trip under the weight flood, the cold start
after the judge's L2 flush (constant-bank and instruction misses) and the stream's own ramp. Source-level levers on
combine, fold and prologue order moved single shapes by 0.2-0.6 us but the board score by about 0.2%.

## Tradeoffs and pitfalls

- Moving x earlier is not free. XFIRST armed the barrier before the CTA barrier and the unit arithmetic, which moved
  other work later; it lost when combined with the trailer exception format.
- Issuing the whole ring early trades one x latency for deeper bytes in flight, and at m1 the x latency is worth more.
- Prefetching weights before `griddepcontrol.wait` (PDL) does not help when the judge times the kernel as its own
  graph: there is no predecessor kernel to overlap. The research note flagged this before anyone built it.
- Measure x arrival with in-kernel timestamps on cold replays before changing the prologue. Warm runs hide the queueing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [Stage GEMV activations in shared memory vs reading them from global](<../gemm-gemv/gemv-activation-smem-staging.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Per-CTA distant contiguous weight ranges beat all CTAs sweeping one window](<./cta-contiguous-weight-ranges.md>)

<!-- END GENERATED REFERENCES -->
