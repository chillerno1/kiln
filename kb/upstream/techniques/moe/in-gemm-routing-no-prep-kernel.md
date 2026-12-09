---
id: in-gemm-routing-no-prep-kernel
name: Routing inside the MoE GEMM CTAs (no prep kernel)
category: moe
secondary_categories:
  - launch-fusion
summary: Every grouped-GEMM CTA rebuilds the token-to-expert route table for itself in shared memory
  from topk_ids, with a deterministic token-bitmask ranking, so the serial one-CTA route-prep kernel
  disappears; on the Muse Spark W4A16 MoE (H200) bs1 went 40.2 -> 36.3 us and the board score 1.995x
  -> 2.038x.
hardware:
  - H200 (sm_90a)
hardware_features:
  - shared-memory atomics
  - __popc on token bitmasks
  - __shfl_xor_sync reductions
  - PDL (programmatic dependent launch)
model_features:
  - MoE top-8 of 256 routed experts
  - EP8 shard with 32 local experts
models:
  - Muse Spark challenge model (moe_w4a16 task, NVFP4 W4A16 experts)
bottleneck: latency/launch
related:
  - one-warp-routing-prep-overlapped-with-pdl
  - device-side-counting-sort-route-grouping
  - persistent-two-phase-single-launch-moe
  - monomoe-weight-major-persistent-moe
  - deepgemm-masked-grouped-gemm-topk-slots
  - early-expert-weight-tma-before-routing
  - pdl-weight-preload-before-wait
  - last-arriver-fused-moe-finalize
  - fused-moe-routing-dispatch-chain
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "v17 vs v16 on the pod H200 (4 seeds x 40 reps): bs1 40.2 -> 36.3 us, bs8 92.4 -> 87.7, bs32
      151.6 -> 147.5, bs256 272.5 -> 270.7; +3.8% local geomean; judge 2.038x (job 3f3bdc07) vs v16
      1.995x"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: "Routing in every CTA of one fused launch: bs1 41.6 vs 41.5 us (no saving), bs256 411.5 vs
      346.8 us; per-CTA routing cost 17.5 us at bs256 before zero-row writes were spread across CTAs
      (5.6 us after)"
lineage:
  origin: "Original to the Muse Spark MoE team: the v17 form came out of Dev 6's static-waste audit
    and was built on the moe_w4a16 kernel (RESEARCH.md v17 entry). Replicating route preparation in
    every CTA is also done by FlashInfer's MonoMoE; DeepGEMM's SM100 mega MoE and bigboateng's
    operatorstack entry avoid a prep pass by other means (packed 64-bit counting atomics, and top-k
    slots as work items)."
  credit:
    - Muse Spark Dev 6 and Dev 4 (the project's Claude worker sessions)
    - FlashInfer MonoMoE authors
    - DeepSeek DeepGEMM
    - bigboateng (operatorstack)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.04244
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/operatorstack/open-kernel-challenge-solutions
---

## What it does

A grouped MoE GEMM needs to know, for each local expert, which tokens route to it and at which row of the packed
activation matrix each (token, expert) pair sits. The usual design runs a separate "prep" kernel that counts,
sorts and writes these tables, and then the GEMMs read them. In the Muse Spark moe_w4a16 kernel (Open Kernel
Challenge, H200) that prep kernel was a single CTA taking 5.4-6.5 us, all of it on the critical path. At batch 1 the
whole MoE call was about 36-40 us, so prep alone was over 10% of it.

The fix is to let every GEMM CTA compute the same tables itself, in shared memory, from the raw `topk_ids`. At most
512 tokens x 8 slots = 4,096 ids (in practice at most ~2,056 local entries) fit easily, and the work is a few hundred
shared-memory operations per CTA. Because every CTA must reach the same answer without talking to the others, the
row order must be deterministic. A token bitmask per expert gives that.

## How it works

`route_cta()` in `submission.py` runs at the start of both persistent GEMMs (GEMM1 = gate/up + SwiGLU, GEMM2 = down)
whenever M <= 512 (`MAX_INKERNEL`). Above 512 tokens (prefill) the old `moe_prep` kernel still runs.

1. **Clear.** Zero `tbits[NLOC][MW]` (one bit per token per local expert, MW = ceil(M/32) words) and `scnt[NLOC]`
   (per-expert counts). NLOC = 32 local experts for an EP8 shard of 256.
2. **Scatter.** Each thread walks a stride of the R = M x TOPK ids: `e = ids[i] - local_start`; if `e` is local,
   `atomicAdd(&scnt[e], 1)` and `atomicOr(&tbits[e*MW + t/32], 1 << (t%32))` with t = i / TOPK. The atomics only
   build counts and a set, so their order doesn't matter.
3. **Group table.** Warp 0, one lane per local expert, orders experts by descending count (ties by expert index).
   Each lane sums the counts and the group counts `ceil(count/GT)` of the experts ordered before it to get its row
   offset `soff[e]` and group offset. It then writes its groups into `s_meta` (expert, first row, rows in the group;
   GT = token tile = NT x 8 rows). A `__shfl_xor_sync` reduction gives the total group count.
4. **Row of each route.** For each local (token t, expert e) pair, its row is
   `soff[e] + popc(bits of tbits[e] below t)`: tokens appear within an expert in token order, so every CTA and
   both GEMMs agree on row positions. GEMM1 also fills `s_rt` (row -> token, for gathering activations), and
   GEMM1's CTA 0 writes `pos_out` (route -> row, -1 if not local) to global memory for the finalize kernel.

GEMM2 can route before its PDL wait: its routing depends only on `topk_ids`, and only its activations (GEMM1's
output rows) depend on GEMM1. So GEMM2's routing and its first weight-stage TMA loads run during GEMM1's tail. GEMM1
does `pdl_wait()` first because the routing ids themselves come from the previous kernel.

The measured cost of this prologue at bs1 (DEBUG_PH stamps, pod H200, one cold-L2 graph replay) is 1.9 us from
GEMM1 entry to "routed", mostly the cold HBM read of the ids plus the bitmask ranking, before the first weight TMA
is issued. That replaced a 5.4 us serial prep kernel plus a kernel boundary.

## Why it fits the hardware and the model

The tables are tiny: 32 local experts and at most a few thousand ids, so they fit in a few KB of shared memory and
one warp can own the expert dimension (one lane per expert). An H200 has 132 SMs, so the redundant work is repeated
132-396 times, but each copy is short and runs in parallel; what it removes is a serial launch, a dependent global
round trip and three block barriers in a one-CTA kernel. The determinism requirement comes from the persistent design:
GEMM1 and GEMM2 run as separate kernels with no shared table in memory, so both must derive identical row positions.

Above ~512 tokens the per-CTA cost grows with M (every CTA scans all ids), which is why prefill keeps the prep
kernel. The v8 attempt showed how fast this grows when done carelessly.

## Results

| version | what | bs1 | bs8 | bs32 | bs128 | bs256 | notes |
|---|---|---:|---:|---:|---:|---:|---|
| v16 | separate 1-CTA prep | 40.2 | 92.4 | 151.6 | 208.0 | 272.5 | pod, us |
| v17 | routing in both GEMM prologues | 36.3 | 87.7 | 147.5 | 204.4 | 270.7 | +3.8% geomean, +10.9% at bs1 |
| v8 (rejected) | routing per CTA inside one fused persistent launch | 41.6 (vs v6 41.5) | - | 192.3 (vs 209.2) | 325.5 (vs 276.7) | 411.5 (vs 346.8) | per-CTA routing 17.5 us at bs256 before the zero-row-write fix |

All v17 timings: pod H200, same process, 4 seeds x 40 reps, against v16. bs16 went 127.1 -> 124.7 us. The kernel was
correct on all shapes, on the `local_start = 32` shard, and in serving at M = 8/32/256/753 in both eager and
CUDA-graph modes. On the challenge judge, v17 (job 3f3bdc07) scored 2.038x against SGLang, up from v16's 1.995x
(mechlab HANDOFF.md records this as +2.18% over the separate v16 job); judge bs1 time was 34.6 us vs SGLang's 79.3 us.
the project's Mechanism Lab (Codex analysts plus a judge reviewing Claude workers' measurements) recorded the same win as
proposal moe-w4a16/002 (owner the tested revision, "local rounded GM +3.818%"; the lab's index notes it removes the
separate prep kernel and its empty tiles, and that it subsumes the separate T=1 direct-routes proposal), and the later decode-layer kernel (v19)
carries a byte-identical `route_cta`.

The v8 single-launch design (route prep, GEMM1, GEMM2 and finalize in one persistent kernel) is the rejected
ancestor. Its routing-in-every-CTA cost 17.5 us at bs256 because each CTA also wrote the zero rows of the output; once
those writes were spread across CTAs it dropped to 5.6 us. Shrinking the routing smem let NT=4 fit two CTAs per SM
(+8% at bs32). But at bs1 it saved nothing against a kill criterion of 10 us, so the single launch was dropped and
only in-GEMM routing survived, a day later, in v17.

## Tradeoffs and pitfalls

- Every CTA re-reads `topk_ids` from HBM cold (~1 us of the 1.9 us prologue). Nothing overlaps it in GEMM1, since
  GEMM1 must also wait for the producer of the ids.
- Any work that scales with M per CTA (zeroing output rows, writing per-route maps) must be split across CTAs or done
  by one designated CTA (GEMM1's CTA 0 writes `pos_out`), or it multiplies by the grid size. That was the 17.5 us v8
  bug.
- The shared-memory tables cost occupancy. v8 needed to shrink them to fit two CTAs per SM.
- Ranking must not depend on atomic order. Use counts and a bitmask (or ballot prefix ranks), never "the order in
  which atomics returned".
- Keep a prep path for large M. The crossover here was set at 512 tokens.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](<https://arxiv.org/abs/2609.04244>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [operatorstack/open-kernel-challenge-solutions](<https://github.com/operatorstack/open-kernel-challenge-solutions>)

## Related techniques

- [One-warp/one-block routing prep overlapped with the PDL wait](<../launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Persistent two-phase single-launch MoE (gate/up then down)](<./persistent-two-phase-single-launch-moe.md>)
- [MonoMoE weight-major persistent MoE monokernel](<./monomoe-weight-major-persistent-moe.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)
- [Early expert-weight streaming before routing finishes](<./early-expert-weight-tma-before-routing.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [Fused MoE routing and dispatch chain for prefill](<./fused-moe-routing-dispatch-chain.md>)

<!-- END GENERATED REFERENCES -->
