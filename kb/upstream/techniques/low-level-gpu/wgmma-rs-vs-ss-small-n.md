---
id: wgmma-rs-vs-ss-small-n
name: wgmma register-A (RS) vs shared-A (SS) rate at small N
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: Per-instruction measurements on Hopper show RS wgmma (A operand in registers) runs at the
  tensor rate at N <= 32 on a single warpgroup, while SS (A in shared memory) pays a fixed ~56 clk
  per wgmma that only a second warpgroup hides, so small-N decode tiles should source A from
  registers; the speedup per instruction does not by itself make a faster kernel.
hardware:
  - H200 (sm_90a)
  - H100 PCIe (sm_90a)
  - H800-PCIe (sm_90)
hardware_features:
  - wgmma.mma_async RS (A from registers)
  - wgmma.mma_async SS (A and B from shared memory)
  - warpgroup issue
  - wgmma.wait_group
model_features:
  - skinny decode / verify projections where the token count is the N dimension (N = 8-32)
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - mixed-input-rs-wgmma-mainloop
  - decode-once-rs-wgmma-expert-weights
  - dequant-to-smem-ss-wgmma
  - small-n-bf16-mma-gemv
  - swap-ab-mma-sync-tiny-token-tiles
  - lossless-12bit-coded-bf16-gemv
  - ptxas-wgmma-serialization-avoidance
  - warp-specialized-attention-producer
projects:
  - project: muse-kernel
    status: experimental
    date: 2026-10-24
    result: "H200 at 1.83 GHz, clk per wgmma per SM: RS 1 WG N16/32/64/128 = 13.3/17.4/34.7/70.7; SS 1
      WG N32/64/128 = 73.0/90.8/122.7; SS 2 WG 35.7/47.2/75.1; RS at N32 4.2x faster per instruction
      than single-WG SS"
  - project: muse-kernel
    status: rejected
    date: 2026-10-24
    result: full kernel correct on 12 shapes but pooler m32 35.70 us vs 14.5 predicted and 20.35 for the
      v21 control; qkv m32 36.13 vs 14.34; killed
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: "external references: H800-PCIe FP16 N=32 SS 477.3 vs RS 710.3 TFLOPS, equal at N=64 (719.6
      / 719.7)"
lineage:
  origin: The RS/SS distinction is NVIDIA's wgmma ISA. The public N sweep is Luo et al.'s Hopper
    microbenchmark papers (arXiv 2402.13499, IPDPS 2024, and the extended 2501.12084). The H200
    per-warpgroup clk table, the SS fixed-cost model (~56 + 0.52N clk) and the finding that a second
    warpgroup hides it are original Muse team measurements.
  credit:
    - Weile Luo et al. (HKUST-GZ)
    - Zhihu author of 'NVIDIA Hopper架构TensorCore分析(4)'
    - Muse Dev 1, Dev 2, Dev 6, Dev A, Dev B
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2402.13499
    - https://arxiv.org/abs/2501.12084
    - https://github.com/HPMLL/NVIDIA-Hopper-Benchmark
    - https://zhuanlan.zhihu.com/p/654067822
---

## What it does

Hopper's `wgmma.mma_async` takes its B operand from shared memory and its A operand from either shared memory (SS
form) or registers (RS form). At large N (N >= 64) the two forms run at the same tensor-core rate. At small N, which
is exactly the decode and speculative-verify case when tokens are put on the N dimension (N = 8, 16 or 32), they do
not. This page records the measured rates, the cost model that explains them, and what happened when the Muse team
built a kernel on the RS advantage.

## How it works

**The H200 measurement (Muse BF16 team, BUDGET.md §26).** The probe `xring/gwg3.py` (kernels `gwg3rs` for RS and
`gwg3n` for SS, driver `run_gwg3rs.py`) runs 128 CTAs with operands resident in shared memory and issues batches of
16 `m64nNk16` wgmmas per warpgroup with `wgmma.wait_group 1` between batches. The cost per wgmma is the slope of
time over 32 to 288 batches, which removes launch and fill costs. Clock cycles per wgmma per SM at 1.83 GHz:

| N | RS 1 WG | RS 2 WG | SS 1 WG | SS 2 WG | tensor rate N/2 |
|---|---|---|---|---|---|
| 16 | 13.3 | 13.5 | - | - | 8 |
| 32 | 17.4 | 17.5 | 73.0 | 35.7 | 16 |
| 64 | 34.7 | 35.3 | 90.8 | 47.2 | 32 |
| 128 | 70.7 | 73.6 | 122.7 | 75.1 | 64 |

Three facts come out of the table. RS on one warpgroup already runs at about the tensor rate (N32 17.4 clk vs the
ideal 16), with a floor of about 13 clk at N16. SS on one warpgroup fits `~56 + 0.52 N` clk per wgmma (N32: 56 + 17
= 73; N128: 56 + 67 = 123), so at N32 RS is 4.2x faster per instruction. The ~56 clk is a per-warpgroup cost, not a
shared-memory bandwidth limit: a second warpgroup on the same SM hides it (SS N32 73.0 -> 35.7 clk), and adding a
warpgroup changes nothing for RS. Dev 6 first recorded the fixed cost; Dev 1's §26 corrected the earlier reading
that it was an SMEM fetch limit.

**The public numbers.** Luo et al. measured an N sweep on an H800-PCIe (FP16 inputs, FP32 accumulate, dense,
TFLOPS SS / RS): N=64 719.6 / 719.7 (latency 32 clk), N=32 477.3 / 710.3 (latency 24 / 16 clk), N=16 287.0 /
434.2 (20 / 13 clk), N=8 158.2 / 216.7 (18 / 13 clk). Their conclusion
is that RS is up to 1.5x faster at N <= 32 and equal at N >= 64, and they recommend N >= 64. At m64n256 both forms
reach about 128 clk latency for every dtype (FP16 728.5 / 731.9 TFLOPS, FP8 1447.5 / 1455.0, TF32 364.4, with zero
inputs). Sparse wgmma favours RS by about 12% even at large N (latency SS 144 / RS 128 clk; FP16 1308 vs 1472
TFLOPS; at N=64 sparse, SS 977 vs RS 1463), because the 2:4 metadata doubles shared-memory reads in SS. Legacy
`mma.sync` reaches only about 63% of peak on Hopper (FP16 m16n8k16 494 TFLOPS), sparse `mma.sync` is only 1.42x
dense, INT4 `mma` compiles to IMAD on CUDA cores, and there is no FP8 `mma.sync`. The papers do not vary wgmma
sync vs async or `wait_group` depth. A Zhihu post measured
m64n256k16 on an H100 PCIe throttled to 1.605 GHz: SS 80 shared-memory wavefronts and 272 cycles, RS 64 wavefronts
and 256 cycles, against 128 ideal.

**Using it.** For a skinny projection `y = W x` with tokens as N, put the weight tile in registers as the A operand
(each warp of the warpgroup holds 16 of the 64 A rows) and the activations as the SMEM B operand. If the weights are
stored compressed, decode them straight into the A-fragment registers; the Muse 12-bit codec already packed each
16x16 sub-tile in `mma.sync` A-fragment order, which is the same per-warp layout as the RS A fragment, so no extra
re-pack was needed. If A must come from shared memory, use at least two consumer warpgroups per SM so the SS fixed
cost overlaps.

## Why it fits the hardware and the model

The SS path has to fetch A from shared memory for every wgmma; at m64nNk16 the A tile is a fixed 2 KB of BF16
regardless of N, while useful tensor work scales with N. At small N that fixed fetch and issue cost dominates. RS
moves the A bytes once into registers, which suits decode GEMVs where each weight is used for only N tokens anyway.
The rule matters for any engine on sm_90 that uses wgmma for decode (N = batch or draft length). At N >= 64 the
choice is free, and on pre-Hopper parts `mma.sync` always takes A from registers so the question does not arise.

## Results

The per-instruction advantage did not carry over to a full kernel. Dev 1's design R1 for the Muse BF16 pooler and
QKV projections (§26-28) predicted 14.5 us for pooler m32 and 14.0 us for m16 (control v21: 20.35 and 20.03 us;
SGLang 22.9 and 22.3). The building blocks checked out: decoding 12-bit weights into double-buffered A registers was
bit-exact (0 mismatches over 1,024 words; 4-stage output rel L2 4.9e-7), and the resident consumer ran 308 ns per
stage with decoding warps spread one per SM sub-partition (378 ns with them packed on sub-partitions 0-1). The full
kernel with the producer warp and ring from the earlier `gwg2` design was correct on all 12 shapes but ran pooler
m8/m16/m32 at 23.55 / 26.22 / 35.70 us and qkv m8/m16/m32 at 23.23 / 26.11 / 36.13 us, so it was killed. Ablations
put about 12 us in the per-lane activation copy inside this pipeline, about 4.6 us in the RS MMAs, about 4 us in the
exception finish, about 1.7 us in decode, and a protocol floor of about 18 us with all of them removed. A separate
two-warpgroup m256 kernel also ran 39-70 us against 31.2.

The team's summary in `hj/knowledge/muse_bf16_proj.md`: single-consumer-warpgroup SS wgmma is uneconomical at small
N, and RS alone does not rescue a kernel whose ring protocol and copies are the real cost.

## Tradeoffs and pitfalls

- **An RS wgmma holds its warpgroup until the register A operands are read.** In R1 the weight decode and the same
  warpgroup's async RS batch did not overlap (time = decode + RS) even though the SASS was pipelined (8 HGMMA,
  `DEPBAR.LE 1`, then the next stage's LDS/PRMT into the other register set). To overlap decode with MMA, ping-pong
  two warpgroups so one decodes while the other's batch runs.
- **Half the tensor work can be padding.** With 32 weight rows per CTA, rows 0-31 sit on warps 0-1 of the m64 A
  fragment and warps 2-3 hold zeros. That is affordable at 17 clk per wgmma but wastes half the MMA.
- **Register pressure.** Double-buffered A (2 x 32 registers) plus 16 accumulators plus decode temporaries per
  decoding thread; decode work also lands only on the sub-partitions of the warps that own A rows.
- **Do not price a full kernel from a skeleton.** R1's prediction assumed the activation stream of an earlier
  no-math skeleton (13.1 us) would transfer; the same per-lane copy cost about 12 us inside the real pipeline.
- **The public tables disagree internally.** Luo et al.'s Table X gives N=128 latency as 64 clk while the text says
  128. The Zhihu snippet reports about 97% tensor utilization for both modes alongside 256-272 measured vs 128 ideal
  cycles, which does not reconcile without the full post; treat its cycle counts as indicative only (medium
  confidence, snippet seen, not the full article).
- **Measurement conditions differ.** Luo et al. ran on a 350 W-capped H800-PCIe (random inputs drop FP16 to 665
  TFLOPS from power, not the instruction); the Zhihu test throttled to 1.605 GHz; the Muse table is H200 at 1.83
  GHz with resident operands. Re-measure on the target part before choosing a design.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Benchmarking and Dissecting the Nvidia Hopper GPU Architecture](<https://arxiv.org/abs/2402.13499>)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [HPMLL/NVIDIA-Hopper-Benchmark](<https://github.com/HPMLL/NVIDIA-Hopper-Benchmark>)
- [zhuanlan.zhihu.com/p/654067822](<https://zhuanlan.zhihu.com/p/654067822>)

## Related techniques

- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<../gemm-gemv/small-n-bf16-mma-gemv.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<./warp-specialized-attention-producer.md>)

<!-- END GENERATED REFERENCES -->
