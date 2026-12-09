---
id: fa4-tcgen05-attention-tmem
name: FlashAttention-4-style tcgen05 attention with S and O in tensor memory
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: On B200, run prompt attention on tcgen05 tensor cores with both score tiles and the output
  accumulator in tensor memory (TMEM), split warp roles (one MMA-issue warp, one TMA warp, softmax
  warps with lazy rescaling, correction warps), GQA heads as one multicasting cluster, and later Q
  in TMEM, 2-CTA pairs and a shared five-slot K/V ring in FA4's interleaved order; pocket-engine
  went from 251 to 1,085 TFLOPS at 64k and matched vLLM's 64k first-token time.
hardware:
  - B200 (sm_100a)
hardware_features:
  - tcgen05.mma
  - tensor memory (TMEM) with tcgen05.ld/st
  - cta_group::2 paired CTAs
  - TMA
  - thread-block clusters with TMA multicast
  - mbarrier rings
  - cluster remote arrive
  - elect.sync
model_features:
  - head dim 256
  - GQA groups of 4 and 6
  - causal long-prompt prefill
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: compute
related:
  - query-in-tmem-ts-mma
  - two-cta-attention-pairs
  - gqa-cluster-tma-multicast
  - lazy-online-softmax-rescaling
  - conditional-o-rescale-skip
  - separate-k-v-stage-barriers
  - warp-specialized-attention-producer
  - elect-sync-single-thread-issue
  - fa3-intra-warpgroup-pipelining-pingpong
  - device-dependent-attention-tile-shapes
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200 bench-attn at 64k: 251 TFLOPS (portable kernel) -> 1,000 (first tcgen05 kernel) ->
      1,077 (g4) / 1,085 (g6) final; Qwen3.5-9B 64k-token TTFT 2.50 -> 1.36-1.37 s vs vLLM 1.32-1.38
      s on a same-kind pod"
lineage:
  origin: "FlashAttention-4 (Tri Dao and co-authors, arXiv 2603.05451; flash_attn/cute sources in
    Dao-AILab/flash-attention): TMEM-resident S and O, warp-role split, lazy (conditional)
    rescaling, 2-CTA hd256 forward, up to 5 K/V stages of 32 KB half-tiles in K0 K1 V0 K2 V1 order.
    cuDNN's open prefill_d256 kernel and FlashMLA SM100 informed the Q-in-TMEM and 2-CTA steps."
  credit:
    - Tri Dao and FlashAttention-4 authors
    - NVIDIA cuDNN frontend team
    - DeepSeek FlashMLA
    - project contributors (pocket-engine implementation)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2603.05451
    - https://arxiv.org/html/2603.05451v1
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd_sm100.py
    - https://github.com/Dao-AILab/flash-attention/issues/2456
    - https://github.com/NVIDIA/cudnn-frontend
    - https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha
    - https://github.com/flashinfer-ai/flashinfer/issues/3511
    - https://iaroslavelistratov.github.io/b200-attention/
    - https://modal.com/blog/flash-attention-4-faster
    - https://tridao.me/blog/2026/flash4/
---

## What it does

On B200 the tensor core instruction is `tcgen05.mma`. Its accumulator lives in tensor memory (TMEM), a 512-column
per-SM scratch separate from registers, and one thread issues the MMA for the whole CTA. That changes how flash
attention is laid out: the scores S and the output O no longer need to sit in the softmax warps' registers, and
the MMA issue no longer occupies a warpgroup. FlashAttention-4 is the reference design. pocket-engine built its own
version for Qwen3.5/3.8 prompt attention at head dim 256 because its portable kernel reached only 251 TFLOPS and
left 64k-token prompts about 2.5x slower than vLLM.

## How it works

**First kernel (1d2b686).** A CTA takes 128 queries of one head. TMEM holds two score tiles S0 and S1 (double
buffered so QK^T of the next tile overlaps the softmax of this one) and O (256 columns). Warp roles:

| warps | role |
|---|---|
| 1 | issues every tcgen05.mma (QK^T into S, PV into O) |
| 1 | loads K and V tiles by TMA |
| 4 | softmax: read S from TMEM, compute P with lazy rescaling (only rescale O when the row max grows enough), write P |
| 4 | correction: rescale O in TMEM when needed, then at the end normalize and write the output with the output gate |

The heads of one GQA group run as one thread-block cluster, so each K/V tile is loaded once and TMA-multicast to
all of them. Two stages of 64 keys let loads run ahead of the MMAs.

**Q in TMEM (67b8a33).** An SS MMA reads both operands from shared memory: 6 KB per 128 x 64 x 16 step against
32 cycles of math, more than shared memory's 128 bytes per cycle per SM. The research pass counted a 64-key tile as
1,024 shared-memory cycles against 1,024 math cycles, no slack. Putting Q in TMEM (128 columns beside S0, S1 and
O, filling exactly 512 columns) makes QK^T a TS MMA that reads only K from shared memory, and the 64 KB freed
holds a third K/V stage. All eight softmax warps share rows two to a row, swap row maxima at a named barrier, and
rescale O themselves; the MMA warp issues through `elect.sync`.

**2-CTA pairs (ce1a3ff).** The two heads of a pair (same KV head, same query tile) run as one M = 256 MMA across
two SMs with `cta_group::2`. Each CTA keeps its own 128 queries but stages only half of each 128-key tile (64
keys) and half of each value tile (128 of 256 columns), so each SM takes in half the bytes per FLOP. The even CTA
issues; the odd CTA's MMA warp relays its progress (queries staged, halves landed, P written) to the even CTA's
barriers; commits multicast to both. Same-parity CTAs across the GQA cluster still share loads by multicast.

**Five-slot ring in FA4 order ([revision omitted]).** Keys and values share one ring of five 32 KB slots, loaded about two
and a half tiles ahead of the MMAs in FA4's order K0 K1 V0 K2 V1 ...:

```
seq_k(i)    = (i == 0) ? 0 : 2*i - 1
seq_v(i, T) = (i + 1 < T) ? 2*i + 2 : 2*T - 1
```

The odd CTA's softmax warps now tell the even CTA's MMA warp directly (remote mbarrier arrive) that Q is staged
and P written, instead of through the odd MMA warp's relay; only ring-slot "full" is still relayed. Row sums reuse
the row maxima's spare buffer so the ring fits: `TC_SMEM = 128*HEAD_DIM*2 + TC_NSLOT*TC_HALF + 256 + 4*128*4 + 16`.

## Why it fits the hardware and the model

Head dim 256 makes O 256 TMEM columns and each K/V row 512 bytes. The bottleneck on B200 is not math but feeding
it: 8,192 BF16 FLOP per clock per SM against 128 bytes per clock of shared memory into the tensor cores. Each step
above cut bytes per FLOP or hid load latency: Q in TMEM removed Q's re-reads, 2-CTA pairs halved K/V staged per
SM, and the deeper shared ring kept loads off the critical path. GQA multicast cuts L2 traffic by the group size.
The research pass also listed what does not help on B200: packed ex2 (two MUFU ops each; packed only on B300),
`tcgen05.ld.red` (B300/Thor only), `collector::b` (sm_107f), and FA4's exp2 polynomial emulation (exp is 50% of MMA
time at head dim 256, so emulating it on FMA units buys little).

## Results

B200 pods, bench-attn at 64k tokens unless noted:

| commit | change | g4 / g6 TFLOPS | 9B 64k TTFT | limit probe |
|---|---|---|---|---|
| (before) | portable mma.sync kernel | 251 | 2.50 s | |
| 1d2b686 | tcgen05, S and O in TMEM, warp roles, GQA cluster multicast, 2 stages | 1,000 | 1.50 s | |
| 67b8a33 | Q in TMEM (TS MMA), third stage | 1,014-1,023 (was 999-1,009) | 333 ms in attention instead of 420 | without loads 1,289 |
| ce1a3ff | 2-CTA pairs, M = 256 | 1,039 / 1,050 | 1.44-1.45 s | without loads 1,301; without loads and softmax 1,518 |
| [revision omitted] | five-slot shared K/V ring, direct softmax-to-MMA arrivals | 1,077 / 1,085 | 1.36-1.37 s (30-CPU pod) | without loads 1,319; without softmax 1,290 (was 1,100) |

vLLM on the same kind of pod took 1.32-1.38 s for the 64k-token 9B first token (on a 20-CPU pod, which slows
vLLM's scheduler). The final kernel is still about 1.5x behind FA4's head-dim-256 forward (1.59 PFLOPS causal at
32k, 1.71 non-causal, per the FA4 PRs the research pass read).

## Tradeoffs and pitfalls

- `build.rs` only watched `qwen35.cu`, not included headers, so an experiment in `attn_sm100.cuh` silently did not
  rebuild. 1d2b686 added the header to `rerun-if-changed`; list every included kernel header.
- Latent parity race (fixed in ce1a3ff): the epilogue's parity wait on the per-tile barrier could pass while PV
  from two tiles back was still running, because that phase's parity matched the last one. The epilogue now waits
  on a one-shot barrier committed after the last PV. The earlier kernels had the same bug.
- A 5 ms cuBLAS 12352x4096 "hotspot" in a profile was a profiler artifact; confirm with a direct timer before
  chasing it.
- ptxas wraps `if (lane == 0)` tcgen05 issues in ELECT loops; issue under `elect.sync` instead.
- FA4's 2-CTA path needs 128-token pages; pocket-engine's 16-token pages fit cuDNN's design (pages of any multiple
  of 8) better, which mattered for which reference to follow.
- The kernel is sm_100a-specific. POCKET_NO_WS=1 falls back to the portable kernel for A/B runs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>) — [Citation 1](<https://arxiv.org/abs/2603.05451>), [Citation 2](<https://arxiv.org/html/2603.05451v1>)
- [Dao-AILab/flash-attention](<https://github.com/dao-ailab/flash-attention>) — [Citation 1](<https://github.com/Dao-AILab/flash-attention>), [Citation 2](<https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd_sm100.py>)
- [\[RFC\] FA4 — head_dim=256 & head_dim=512](<https://github.com/Dao-AILab/flash-attention/issues/2456>)
- [NVIDIA/cudnn-frontend](<https://github.com/NVIDIA/cudnn-frontend>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha>)
- [Trtllm-gen kernels not found: `headDim=512`, `tileSizeQ=128`](<https://github.com/flashinfer-ai/flashinfer/issues/3511>)
- [FlashAttention-4 from Scratch to Near-SOTA in 60 Diagrams (CUDA/PTX)](<https://iaroslavelistratov.github.io/b200-attention/>)
- [Making FlashAttention-4 faster for inference](<https://modal.com/blog/flash-attention-4-faster>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [Query in tensor memory so QK^T is a TS-form tcgen05 MMA](<./query-in-tmem-ts-mma.md>)
- [2-CTA attention pairs (cta_group::2) sharing K/V across two query heads](<./two-cta-attention-pairs.md>)
- [Share K/V tiles across a GQA group's CTAs with cluster TMA multicast](<./gqa-cluster-tma-multicast.md>)
- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [Skip the O rescale when no row max grew](<./conditional-o-rescale-skip.md>)
- [Separate K and V readiness barriers per stage](<./separate-k-v-stage-barriers.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<../low-level-gpu/elect-sync-single-thread-issue.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)

<!-- END GENERATED REFERENCES -->
