---
id: hyper-connection-fusion
name: Hyper-connection (HC) mix and combine fusion
category: model-specific
secondary_categories:
  - launch-fusion
  - gemm-gemv
summary: Fold hyper-connection glue (stream pre-mix, post-mix, combine, the next RMSNorm and
  activation quantization) into neighbouring kernels or one tensor-core kernel; the wins came where
  fusion removed memory round trips (q4x's Qwen4 HC MMA with fused combine+norm 4.58 -> 2.20 ms per
  verify step, qfnx's prefill HC site 7 -> 3 launches and ~40% faster, dsx's hc_pre+rmsnorm 6.25 ->
  4.6 us), while fusions that only saved launches gave ~0 (dsx DSX_FUSE4) or ran slower on sm_86
  (qfnx's T=1 fused site).
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - "2x RTX 3090 (the test machine: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4)"
hardware_features:
  - mma.sync m16n8k16 BF16 tensor cores
  - cp.async.cg
  - ldmatrix.x4
  - padded shared-memory rows
  - cooperative grid barrier (planned)
  - CUDA graphs
model_features:
  - DeepSeek V4.1 hyper-connections (hc=4, 5,120-wide streams, Sinkhorn mixing)
  - Qwen-family low-rank hyper-connections (hc_count=4, hc_lowrank=256, down/inject/up projections,
    grouped norms, final mixer)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - hyper-connection-sinkhorn-mix-kernels
  - hyper-connection-redundant-work-elimination
  - low-rank-hyper-connection-tensor-core-kernels
  - hyper-connection-q8-weight-only
  - decode-small-kernel-fusion-sweep
  - producer-epilogue-activation-quant
  - side-stream-graph-branches
  - in-house-persistent-megakernel-attempts
  - software-grid-barrier-parity-counters
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: hc_pre+rmsnorm 6.25 -> 4.6 us per call (81 per token), bit-identical; step K (with rope
      split, third-stream mixes, fused router) 33.9 -> 35.05 tok/s; step C combine_post +0.6%
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "FINDINGS 9b step W: ~0 decode gain, bit-identical; left opt-in (48e9dc5)"
  - project: q4x
    status: default
    date: 2026-12-03
    result: HC for M=2..8 speculative verify 4.58 -> 2.20 ms per step aggregate (2.24 ms in the M=8 nsys
      breakdown of a ~15.9 ms step)
  - project: q4x
    status: planned
    date: 2026-12-06
    result: not built; projected -150 to -250 us per step from 162 HC launches per step (1.21 ms)
  - project: qfnx
    status: default
    date: 2026-12-09
    result: 7 -> 4 launches about 40% faster per site at T=1024-4096; norm-into-down fusion (4 -> 3) on
      RTX 5090 T=512 62 -> 58 us, T=2048 318-339 -> 275-318 us; HcScratch 102 -> 28 KB per prefill
      token
  - project: qfnx
    status: rejected
    date: 2026-12-08
    result: RTX 3090 hc+gdn T=1 graph 138.0 -> 145.6 us, hc down+inject 11.84 -> 15.88 us; dropped as
      slower on sm_86
lineage:
  origin: "Mostly original to the project's engines (dsx's profile-driven fusion sweep, then q4x and
    qfnx). q4x's hc.cuh started from Strata/Xolotl's Qwen4 kernels, the planned persistent HC chain
    follows Alssndr0's SGLang hc_chain.py, and q4x's fused epilogues are noted as echoing seppia PR
    #22."
  credit:
    - project contributors (dsx, qfnx)
    - the project team + Antigravity agents (q4x)
    - Niko1221 / Xolotl authors (Strata hc.cuh)
    - Alssndr0 (qwen4-35b-a3b-spark hc_chain.py)
    - sfumato-ai (seppia)
  confidence: medium
  source_urls:
    - https://github.com/Alssndr0/qwen4-35b-a3b-spark/blob/main/files/sglang/kernels/ops/gemm/hc_chain.py
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/Niko1221/Strata
    - https://github.com/sfumato-ai/seppia
    - https://x.com/jmacftw/status/2129285403345567864
---

## What it does

Hyper-connections replace the single residual stream with four, and every sublayer is wrapped in small "glue"
operations: read the streams and combine them into the sublayer input, normalize, often quantize for the next GEMV,
then mix the sublayer output back into the four streams. Two model families use them differently:

- DeepSeek V4.1: 24 mixing coefficients per sublayer from dot products over the 20,480-wide stream concat, a
  Sinkhorn-normalized 4x4 stream mix, `hc_pre` (weighted sum into the sublayer input) and `hc_post` (write back).
  See [hyper-connection-sinkhorn-mix-kernels](<./hyper-connection-sinkhorn-mix-kernels.md>) for the mix math.
- Qwen4 / Qwen3.8-Flash-Next: grouped RMSNorm over the streams, a low-rank (256) down projection plus 4 injection
  gates, then an up projection and mix back into the streams (`hc_count = 4`; 8,192-wide state for Qwen4-35B-A3B,
  10,240 for Qwen3.8-Flash-Next), and a final mixer before the LM head.

Each glue op is microseconds of work but reads or writes the full multi-stream state, and there are dozens per
token. Fusion folds them into the adjacent GEMV or into one tensor-core kernel. Across four engines the lesson was
consistent: fusion paid when it removed a memory round trip or a separate pass over the streams, and did not pay
when it only removed a launch.

## How it works

dsx (DeepSeek, decode). Found by walking an nsys trace of production decode (26.9 ms per token):

- `hc_pre_norm`: `hc_pre` and the following RMSNorm in one launch with 5 blocks, keeping the RMSNorm's summation
  order so the result is bit-identical (`bench/hc_fuse.cu` checks every element with `memcmp`).
- `combine_post`: expert combine, the previous layer's deferred expert injection (`hc_add_post`) and the 16-byte
  post-weight copy in one launch (step C).
- `gemv_q8r1_post` (step W, `DSX_FUSE4`): close each sublayer's `hc_post` inside o_b's Q8 GEMV epilogue and inside
  `combine_post`, sharing `hc_post`'s element formula (`hc_post_elem`). The trace showed `hc_post_mb` at 2.0 us x 80
  per token plus a 0.8-1.4 us gap each, so the expected win was real launch time.

q4x (Qwen4-35B-A3B, verify M=2..8). `hc_down_inject_mma_t8` and `hc_up_mix_mma_t8` run the low-rank projections on
sm_86 BF16 tensor cores (`mma.sync.m16n8k16`): weights stream through double-buffered 128-bit `cp.async.cg` (L1
bypass) into shared tiles `s_w[4][2][16][40]` (10 KB), loaded into fragments with `ldmatrix.x4`; the 40-element row
stride (80 bytes) puts all 8 rows of an `ldmatrix` phase in distinct banks. `hc_combine_and_norm` fuses the stream
combine with the next sublayer's grouped norm ("kills 40 hc_combine launches + 40 streams HBM reads per step"), and
`moe_combine_hc_and_norm` does the same after MoE; `quantize_bf16_to_q8r` writes the Q8 copy for the next GEMV.
M=1 decode uses separate 2-row CUDA-core kernels (`hc_down_inject_t1`, `hc_up_mix_t1`).

q4x planned. A persistent kernel fusing hc_down-inject (currently split-K with `atomicAdd` and a pre-zero) and
hc_up-mix behind a cooperative grid barrier, following Alssndr0's `hc_chain.py`: half the launches and
deterministic results with zero atomics. A Claude wave-4 profile found both HC kernels latency-bound at ~35% of DRAM
throughput, which is the case where a persistent kernel helps.

qfnx (Qwen3.8-Flash-Next, prefill). The large-T HC site went from 7 launches to 4: the 40 KB per token up-logit
tensor and the f32 normalized copy are no longer written to memory, and the injection is computed from f32 values
(error 1e-6). A second step fused the norm into the down projection: one kernel does the residual write, the sums
of squares, the inject dots and the down projection straight from the raw streams; a small kernel combines; the
existing up+mix kernel finishes. The cuBLAS down GEMM and the normalized-activation buffers are gone, and a test
(`hc_prefill_site_chunking`) checks results are bit-identical across chunkings (100+137+63 vs 300) and repeats.

## Why it fits the hardware and the model

The HC weights per call are small (6.6 MB for Qwen3.8's down+inject at T=1), so at decode the kernels run near the
launch and latency floor and a fused kernel has fewer blocks to hide latency with. At prefill or verify the state
traffic (40 KB per token per tensor) dominates, and fusion removes whole passes over it. Tensor cores pay once M is
2 or more: the low-rank projections become proper small GEMMs. On sm_86, fusing more work into one T=1 kernel raised
per-kernel time more than it saved in launches, inside a CUDA graph where launches are already cheap.

## Results

| Project | Change | Conditions | Result |
|---|---|---|---|
| dsx | `hc_pre_norm` (and rope split) | RTX 3090 microbench, bit-identical | hc_pre+rmsnorm 6.25 -> 4.6 us (81 per token); rope 3.95 -> 1.97 us |
| dsx | step K (hc_pre_norm, rope split, hc mixes on a third stream, fused router top-k) | 2x 3090 decode, windows 30-31 | 33.9 -> 35.05 tok/s (+3.4%), KL equal |
| dsx | step C `combine_post` | window 33 | +0.6% |
| dsx | step W `DSX_FUSE4` | bench, bit-identical | ~0; left off |
| q4x | BF16 MMA HC + fused combine+norm | RTX 3090, M=2..8 verify, 40 layers | 4.58 -> 2.20 ms per step |
| qfnx | prefill site 7 -> 4 launches | RTX 5090, T=1024-4096 | ~40% faster per site |
| qfnx | norm fused into down (4 -> 3 launches) | RTX 5090 | T=512 62 -> 58 us, T=2048 318-339 -> 275-318 us per site (7-13%); HcScratch 102 -> 28 KB per token, ~150 MB freed at chunk 2048; error ~3.5e-4 vs CPU reference |
| qfnx | fused HC site at T=1 | RTX 3090 layer bench, graph-timed | hc+gdn 138.0 -> 145.6 us, hc+qsa 158.3 -> 162.9 us; down+inject 11.84 -> 15.88 us, up+mix(+q8) 12.23 -> 14.67 us; dropped |
| q4x | persistent hc chain | planned | projected -150 to -250 us per step (162 HC launches, 1.21 ms) |

## Tradeoffs and pitfalls

- Launch-only fusion is the weak case. dsx's `DSX_FUSE4` was bit-identical and removed 80 launches per token, yet
  gave ~0; the same rule killed a launch-only fold on the MI325X ([hyper-connection-redundant-work-elimination](<./hyper-connection-redundant-work-elimination.md>)).
- A fusion that wins on one architecture can lose on another. qfnx's fused T=1 site was a small gain on the 5090
  layer bench and slower on the 3090, so qfnx keeps separate kernels at T=1 on sm_86. Benchmark on the target box.
- dsx's results did not transfer to qfnx's layout. The qfnx records cite "dsx bench/hc_fuse.cu: 40 layers 6.1 -> 1.1
  ms" as the motivating lesson, but that conflates two dsx results: 6.1 -> 1.1 ms is dsx's split dots + warp
  Sinkhorn mixing, while `hc_fuse.cu` benchmarks the hc_pre+rmsnorm fusion. The DeepSeek and Qwen HC forms also
  differ (Sinkhorn mix vs low-rank projections).
- Keep reduction order. dsx's fused norm used the RMSNorm's own sum order so outputs stayed bit-identical; qfnx added
  a chunking-invariance test for the prefill site.
- `atomicAdd` split-K in HC kernels makes parity tests nondeterministic; that was one reason for the planned
  atomic-free persistent chain.
- Fusion also changes VRAM: qfnx's prefill site fusion freed ~19 MB at the default 256-token chunk and ~150 MB at
  2,048 by removing intermediates, which mattered for fitting the vision tower on GPU0.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Alssndr0/qwen4-35b-a3b-spark-sglang](<https://github.com/Alssndr0/qwen4-35b-a3b-spark/blob/main/files/sglang/kernels/ops/gemm/hc_chain.py>)
- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [Post by @jmacftw](<https://x.com/jmacftw/status/2129285403345567864>)

## Related techniques

- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<./hyper-connection-sinkhorn-mix-kernels.md>)
- [Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn fixed-point exit](<./hyper-connection-redundant-work-elimination.md>)
- [Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M)](<./low-rank-hyper-connection-tensor-core-kernels.md>)
- [Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA](<../quant-weights/hyper-connection-q8-weight-only.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)

<!-- END GENERATED REFERENCES -->
