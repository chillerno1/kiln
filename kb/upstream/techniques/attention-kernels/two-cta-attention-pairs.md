---
id: two-cta-attention-pairs
name: 2-CTA attention pairs (cta_group::2) sharing K/V across two query heads
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: On Blackwell, run the CTAs of two query heads that share a KV head as one cta_group::2
  tcgen05 MMA with M = 256 across two SMs, each CTA staging only half of every K and V tile, which
  halves the K/V bytes each SM takes in per FLOP at head dim 256.
hardware:
  - B200 (sm_100a)
hardware_features:
  - tcgen05.mma cta_group::2 (2-SM MMA)
  - TMEM (512 columns x 128 lanes)
  - cluster mbarriers (mapa, mbarrier.arrive.release.cluster, acquire.cluster)
  - tcgen05.commit multicast to a CTA pair mask
  - TMA multicast within a GQA cluster
model_features:
  - GQA (pairs of query heads per KV head)
  - head dim 256
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - fa4-tcgen05-attention-tmem
  - query-in-tmem-ts-mma
  - gqa-cluster-tma-multicast
  - mbarrier-ring-protocol
  - separate-k-v-stage-barriers
  - timing-only-skeleton-bound-experiments
  - async-pdl-race-bug-classes
  - device-dependent-attention-tile-shapes
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200 prompt attention at 64K: 1,014-1,023 -> 1,039 (GQA 4) and 1,050 (GQA 6) TFLOPS;
      Qwen3.5-9B 64K-token first token 1.44-1.45 s"
lineage:
  origin: "FlashAttention-4's head-dim-256 forward kernel (flash-attention PRs #2412 / #2922 / #2925)
    and cuDNN frontend's open-source sdpa/fwd/kernels/sm100/prefill_d256_f16.py, which both use
    2-CTA pairs with M = 256 and 128-key tiles"
  credit:
    - Tri Dao and the FlashAttention-4 authors (Dao-AILab)
    - NVIDIA cuDNN frontend team
    - project contributors (pocket-engine port)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2603.05451
    - https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_fwd_d256.html
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/Dao-AILab/flash-attention/pull/2412
    - https://github.com/Dao-AILab/flash-attention/pull/2922
    - https://github.com/Dao-AILab/flash-attention/pull/2925
    - https://github.com/Dao-AILab/flash-attention/pull/2951
    - https://github.com/NVIDIA/cudnn-frontend
    - https://github.com/NVIDIA/cudnn-frontend/pull/1323
    - https://github.com/flashinfer-ai/flashinfer/issues/5252
    - https://tridao.me/blog/2026/flash4/
---

## What it does

pocket-engine's B200 prompt (prefill) attention follows FlashAttention-4's design: tcgen05 MMAs with the score and
output accumulators in tensor memory (TMEM), one 128-query tile per CTA. At head dim 256 that CTA is limited by
how fast it can feed keys and values to the tensor cores, not by math. For 128 query rows, every 64 keys bring
64 x 256 x 2 bytes of K plus the same of V, 64 KB. The research pass worked out why: shared memory feeds the tensor
cores at 128 B/clk/SM, and SS-form MMAs re-read both operands from shared memory on every instruction. Per 64-key
tile, QK^T (16 MMAs of 128x64x16, 4 KB of Q + 2 KB of K each) cost 768 shared-memory cycles against 512 math
cycles, and PV 256 against 512: 1,024 shared-memory cycles against 1,024 math, no slack. Removing the loads (992
TFLOPS) or the exponentials (941 TFLOPS) did nothing, while 128-key tiles without loads reached 1,500 TFLOPS. Pairing fixes the ratio. The CTAs of two query heads that read the same KV head, on
two SMs, run as one `cta_group::2` MMA with M = 256 (both heads' 128 queries), and each CTA stages only half of every
K tile and half of every V tile. Each SM then takes in half the bytes per FLOP.

## How it works

**Tiles.** Each CTA keeps its own 128 queries in shared memory. For a 128-key step, the even CTA stages keys 0-63 of
the K tile and the odd CTA keys 64-127; for V each stages 128 of the 256 columns. The 2-SM MMA reads operands from
both CTAs' shared memory, so one issue computes `S = Q K^T` for 256 query rows (two heads) against all 128 keys,
and `O += P V` likewise.

**TMEM.** 512 columns of 128 lanes per CTA, lane = query row: two score tiles S0 and S1 of 128 columns each (so the
softmax works on one while the MMA fills the other) and the 256-column output O. P is written back to TMEM and read
by the PV MMA from there (the TS form). The softmax uses eight warps, two per row.

**Who issues.** Only the even CTA's MMA thread issues the pair MMAs. The odd CTA's MMA warp relays its CTA's
progress to the even CTA's barriers: queries staged, K/V halves landed, probabilities written. It does this with
`mapa` to get the peer barrier's cluster address and `mbarrier.arrive.release.cluster`, and the even CTA waits with
acquire semantics at cluster scope. Commits (`tcgen05.commit` with a pair mask) multicast completion to both CTAs,
so both know when a stage's buffers are free and when S or O is ready.

**Cluster.** The GQA cluster holds G CTAs, G / 2 pairs. CTAs of the same parity need the same K/V halves, so each
loads a share and multicasts it to the others ([gqa-cluster-tma-multicast](<./gqa-cluster-tma-multicast.md>)). A stage is free once every pair's MMAs
are done with it: each pair's commit arrives on the empty barriers of all.

**Epilogue.** The epilogue waits on a one-shot `o_done` barrier committed after the last PV, not on the per-tile O
barrier (see pitfalls).

## Why it fits the hardware and the model

Blackwell's `cta_group::2` lets two SMs' tensor cores act as one 256-row MMA whose B operand is split across the two
SMs' shared memory. That only helps if the two CTAs' A operands (queries) want the same B operand (keys and values).
GQA guarantees it: two query heads of the same KV head attend to identical K and V. Head dim 256 makes operand traffic
the bottleneck to begin with, because bytes per key double, and the 128-key tiles the pair allows balance the
operand reads against the math. At head dim
128 or with MQA-style sharing already done another way, the gain would be smaller. The bound experiments after this
change show the next limit is pipeline latency, not bytes: removing the loads only reached 1,301 TFLOPS.

## Results

| Condition (B200) | Before | After |
|---|---|---|
| prompt attention at 64K, GQA group 4 | 1,014-1,023 TFLOPS | 1,039 TFLOPS |
| prompt attention at 64K, GQA group 6 | 1,014-1,023 TFLOPS | 1,050 TFLOPS |
| Qwen3.5-9B, first token of a 64K-token prompt | n/a | 1.44-1.45 s |
| bound: no loads | n/a | 1,301 TFLOPS |
| bound: no loads and no softmax | n/a | 1,518 TFLOPS |

All bench-attn checks and the GPU tests on 9B and 27B passed. For reference, the research pass recorded FA4's
head-dim-256 forward at 1.59 PFLOPS causal at 32K and 1.71 non-causal. cuDNN's head-dim-512 "2x2" design, which
combines pairs with GQA multicast across pairs, gained +21%.

## Tradeoffs and pitfalls

- **A larger rewrite than the single-CTA kernel.** It needs pair TMEM allocation, half tiles, peer barriers and
  cross-CTA progress relays.
- **Page size.** FA4's 2-CTA path needs 128-token KV pages. cuDNN's `prefill_d256` accepts any multiple of 8, which
  is why its design suited pocket-engine's 16-token pages.
- **Parity waits can pass a phase early.** The epilogue first waited on the per-tile O barrier by parity. That wait
  could pass while the PV two tiles back was still running, because the parity of that phase and of the last phase
  match. A one-shot barrier committed after the last PV fixed it. The earlier single-CTA kernels had the same latent
  race ([mbarrier-ring-protocol](<../low-level-gpu/mbarrier-ring-protocol.md>), [async-pdl-race-bug-classes](<../low-level-gpu/async-pdl-race-bug-classes.md>)).
- **Stage release spans the cluster.** With multicast K/V shares, a stage can be reused only after every pair has
  committed, so each pair's commit must arrive on every CTA's empty barrier.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [SDPA Forward (SM100, D=256) — NVIDIA cuDNN](<https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_fwd_d256.html>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [Feat(\[FA4\]\[CUTE DSL\]) Add head_dim=256 support (forward + backward)](<https://github.com/Dao-AILab/flash-attention/pull/2412>)
- [\[CuTe, SM100\] Extend the S ping-pong to hd256 (1CTA and 2CTA) in the general forward](<https://github.com/Dao-AILab/flash-attention/pull/2922>)
- [\[CuTe, SM100\] Run hd256 forward on FlashAttentionForwardSm100; delete the dedicated kernel](<https://github.com/Dao-AILab/flash-attention/pull/2925>)
- [\[Cute,Fwd,Sm100\] hd256: S ping-pong on SM103, 2CTA for varlen Q and decode](<https://github.com/Dao-AILab/flash-attention/pull/2951>)
- [NVIDIA/cudnn-frontend](<https://github.com/NVIDIA/cudnn-frontend>)
- [frost(sdpa): the 2x2 datapath -- d256 backward engine, d512 forward / backward twins (SM100 + cc 10.7), the cc 10.7 d512 backward row, and a faster Blackwell d512 backward](<https://github.com/NVIDIA/cudnn-frontend/pull/1323>)
- [Silent wrong output from trtllm-gen sm103a bf16 context FMHA kernel under instruction-level timing perturbation (B300)](<https://github.com/flashinfer-ai/flashinfer/issues/5252>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [Query in tensor memory so QK^T is a TS-form tcgen05 MMA](<./query-in-tmem-ts-mma.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<./gqa-cluster-tma-multicast.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Separate K and V readiness barriers per stage](<./separate-k-v-stage-barriers.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<../methodology/timing-only-skeleton-bound-experiments.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)

<!-- END GENERATED REFERENCES -->
