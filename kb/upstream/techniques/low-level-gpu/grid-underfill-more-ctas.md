---
id: grid-underfill-more-ctas
name: Fix grid underfill so small kernels cover every SM
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - model-specific
summary: A weight-streaming decode kernel that launches too few CTAs, or CTAs that occupancy limits
  to a fraction of the SM, leaves SMs idle and DRAM far from peak; q4x's hyper-connection Q8 MMA
  kernels on RTX 3090 profiled at 64 CTAs for 82 SMs (hc_up_mix) and 0.41 waves at 22% DRAM
  (hc_down_inject), and the planned fix was smaller tiles or split-K so the grid covers every SM.
hardware:
  - RTX 3090 (sm_86, 82 SMs)
hardware_features:
  - 82 SMs
  - shared-memory and register occupancy limits
  - mma.sync INT8/FP16 tensor cores
model_features:
  - "hyper-connections (HC x4 residual streams: hc_down_inject / hc_up_mix per layer)"
models:
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - decode-gemv-split-k-sizing
  - split-kv-split-count-policy
  - launch-bounds-register-cap-occupancy
  - hyper-connection-fusion
  - low-rank-hyper-connection-tensor-core-kernels
  - stream-k-and-tile-stealing
projects:
  - project: q4x
    status: planned
    date: 2026-12-05
    result: "diagnosis only: hc_down_inject_q8w_mma_t8 136 CTAs x 128 threads, 0.41 waves, 13.1%
      achieved occupancy, 22.36% DRAM, 12.32 us; hc_up_mix_q8w_mma_t8 64 CTAs x 256 threads on 82
      SMs, 35.76% DRAM, 7.90 us; hc_down_inject + hc_up_mix 1.18 ms per step combined; Step 6B
      halved hc_up s_x smem, bundled with other changes (rust 11.36 / py 11.05 / prose 10.86
      ms/step); no isolated number"
lineage:
  origin: Standard occupancy / wave-count reasoning from ncu's Launch Statistics and Occupancy
    sections; no external source is cited in the q4x repo or transcript. The diagnosis on these
    kernels is original to q4x.
  credit:
    - q4x agents for the project team (Antigravity session)
  confidence: medium
  source_urls: []
---

## What it does

A decode GEMV or small GEMM reads each weight byte once, so its speed is the DRAM bandwidth it can pull. To pull full
bandwidth, every SM needs enough loads in flight. If the grid has fewer CTAs than SMs, some SMs do nothing. If
occupancy limits (shared memory, registers) allow several CTAs per SM but the grid supplies far fewer than that,
each SM has too few warps in flight to cover DRAM latency. ncu reports this as a "Waves Per SM" value well under 1 and
low DRAM throughput.

The fix is to cut the work into more, smaller pieces: smaller output tiles, smaller shared-memory footprints so more
CTAs fit per SM, or split-K so the K dimension is shared across CTAs, until the grid covers every SM with enough
resident warps.

## How it works

1. Read ncu's Launch Statistics and Occupancy sections: grid size, block size, shared memory per block, registers
   per thread, block limits per SM (registers, shared memory, warps), theoretical and achieved occupancy, waves per SM.
2. Waves per SM = grid CTAs / (SMs x CTAs per SM allowed by occupancy). On the RTX 3090's 82 SMs with 4 CTAs per SM
   allowed, a 136-CTA grid is 136 / 328 = 0.41 waves.
3. Raise it. The options, roughly in order of effort:
   - shrink the per-CTA output tile (more CTAs over N);
   - split-K (more CTAs over K, with a reduction at the end; see [decode-gemv-split-k-sizing](<../gemm-gemv/decode-gemv-split-k-sizing.md>));
   - cut shared memory or registers per CTA so more CTAs or warps fit per SM.
4. Re-profile and check DRAM throughput rose, not only occupancy.

## Why it fits the hardware and the model

Qwen4-35B-A3B in q4x has hyper-connections: each layer mixes 4 residual streams in and out with small dense
projections (hc_down_inject, hc_up_mix). Their output dimension is small, so a tile-per-CTA mapping produces few
CTAs. The RTX 3090 has 82 SMs, so a 64-CTA launch leaves 18 SMs idle, and even a 136-CTA launch is far below what
occupancy allows. These kernels run every layer of every decode step, which is how two small kernels reached about
1.18 ms per step combined.

## Results

ncu on the test machine box (RTX 3090, CC 8.6), q4x Wave 4, Dec 5 2026:

| Kernel | Grid x block | Occupancy | DRAM throughput | Duration |
|---|---|---|---|---|
| hc_down_inject_q8w_mma_t8 (ncu_down.txt) | (17, 8, 1) = 136 x 128 | 19.58 KB static smem, 78 regs; 4 CTAs/SM by smem; theoretical 33.3%, achieved 13.1%; 0.41 waves | 22.36% | 12.32 us |
| hc_down_inject_q8w_mma_t8, no inject (ncu_down_noinj.txt) | (16, 8, 1) x 128 | | 33.55% | 7.97 us |
| hc_down_inject_q8w_mma_t8 (ncu_w4c.txt) | (17, 8, 1) x 128 | theoretical 33.3%, achieved 13.4% | 34.51% | 8.16 us |
| hc_up_mix_q8w_mma_t8 (ncu_w4c.txt) | (64, 1, 1) x 256 | 2 CTAs/SM by smem; theoretical 33.3%, achieved 16.6% | 35.76% | 7.90 us |

The agent's own reading of the profile, in the Antigravity transcript, was that `hc_up` launched "only 64 CTAs with
42.5 KB SMEM (1 CTA/SM, leaving 18 SMs idle)" and called it "a big target for Step 6B". Step 6B then shipped a halved
`hc_up` `s_x` shared-memory buffer, bundled with three unrelated changes (`Q4X_VL1_TAU=0.12` default, a fused 40K
draft head `gemv_q8r_mma_topk16_t8`, and `k2==8` 4-bit Trellis MMA support). The bundle benchmarked on the test machine at rust
11.36 ms/step (340.5 tok/s), py 11.05 ms/step (346.5 tok/s) and prose 10.86 ms/step, against 10.87-11.57 ms/step for
the Step 6A settings just before. Because the changes landed together, no isolated number exists for the `hc_up`
shared-memory cut, and split-K or re-tiling of these kernels was not recorded. The following Wave 5 commit (87423ef,
Dec 5) does not mention these kernels' grids.

**Muse MoE gather + norm.** In the Muse Spark open kernel challenge, ZhimaoL's sglang fork (the tested revision, kernel
pg_gather_norm) split each token's gather-and-RMSNorm row over two CTAs instead of one, which took the kernel from
11-14 us to 7-10 us at T = 96-256 tokens on H200, per the Muse team's technique-gap sweep of 2026-11-01. The sweep
found the same split already in the Muse build (the route kernels launched with a (T, 2) grid), so nothing was
ported. A per-token grid of 96-256 CTAs on 132 SMs is the same underfill pattern: at T = 96 a third of the SMs sit
idle, and two CTAs per token (192-512) put work on every SM and halve each CTA's serial row work.

## Tradeoffs and pitfalls

- The harvest record described hc_up/hc_down as "64 CTAs with 42.5 KB shared memory, 1 CTA/SM". The ncu logs on the
  box do not match that exactly: hc_up_mix launches 64 CTAs but ncu reports a shared-memory limit of 2 CTAs/SM, and
  hc_down_inject launches 136 CTAs with 19.58 KB. Treat the 42.5 KB / 1 CTA/SM figure as unverified.
- More CTAs is not always faster. Split-K adds a reduction pass and atomics or a second kernel; smaller tiles re-read
  the activation vector more often. For tiny K, the launch and reduction cost can exceed the gain.
- Achieved occupancy well below theoretical (13% vs 33%) points at too few CTAs or load imbalance, not at a
  register or shared-memory limit. Raising the limit alone will not help.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Split count and rows-per-block sizing for split-KV attention](<../attention-kernels/split-kv-split-count-policy.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<../model-specific/low-rank-hyper-connection-tensor-core-kernels.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)

<!-- END GENERATED REFERENCES -->
