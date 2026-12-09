---
id: mixed-input-rs-wgmma-mainloop
name: "Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the
  in-flight wgmma"
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
  - moe
summary: For W4A16 (or other packed-weight) GEMMs on Hopper, load packed weight fragments ahead,
  decode block k+1 into its own register A slot while wgmma k runs, wait with wait_group<K-1>
  instead of draining, keep descriptors in uniform registers and give the producer warpgroup few
  registers; built this way (CUTLASS, Machete, QuACK, TurboMind) the RS loop is ~24.5 instructions
  per 16x16 tile flat in N, and built naively it is slower than mma.sync.
hardware:
  - H200 SXM (sm_90a)
  - H100 (sm_90a)
hardware_features:
  - wgmma RS (register A operand)
  - warpgroup_arrive / commit_group / wait_group
  - setmaxnreg
  - TMA cp.async.bulk.tensor
  - uniform registers (UIADD3 descriptor arithmetic)
  - stmatrix.trans
  - cp.reduce.async.bulk.tensor.add
model_features:
  - 4-bit weights (NVFP4 E2M1 + E4M3 per 16, int4 g128) x BF16 activations
  - MoE experts with 64+ tokens at large batch
models:
  - Muse Spark Open 816B-A42B NVFP4 (decode_layer and MoE boards, serving track)
  - Qwen3.5 0.8B-9B and Qwen3.8-27B GGUF (pocket-engine, planned)
bottleneck: compute
related:
  - wgmma-rs-vs-ss-small-n
  - dequant-to-smem-ss-wgmma
  - setmaxnreg-producer-consumer-register-split
  - ptxas-wgmma-serialization-avoidance
  - decode-once-rs-wgmma-expert-weights
  - swap-ab-mma-sync-tiny-token-tiles
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - nvfp4-e2m1-bf16-shift-mask-decode
  - k-permuted-nvfp4-scale-layout-wgmma
  - lossless-bf16-in-gemm-large-m
  - bulk-async-reduce-split-k
  - tiled-gguf-mma-layout
  - mmq-int8-tensor-core-gguf-gemm
  - per-weight-instruction-budget
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: two A sets by parity + wait_group 1 present in the submitted decode-layer file (lee101
      reports 27.9 -> 23.5 instructions per word); Dev 4's naive RS MoE build 1.8x slower than
      mma.sync; moe_rs bs256 287 vs v17 265 us (rejected)
  - project: muse-serving
    status: planned
    date: 2026-11-16
    result: "3-4 A-fragment buffers with wg_wait<2|3> instead of wg_wait<1>: estimated 0-2% of the
      kernel, ~+0.1-0.2% geomean"
  - project: pocket-engine
    status: planned
    date: 2026-10-13
    result: "motivation: 9B on H100 at 64 in flight Q4_K_M 2,315 vs BF16 3,133 vs FP8 3,523 tok/s; a
      Machete-style wgmma + TMA 4-bit kernel was expected to approach FP8, not beat it"
lineage:
  origin: "NVIDIA CUTLASS sm90 collective sm90_mma_tma_gmma_rs_warpspecialized_mixed_input (example
    55) and vLLM's Machete (Neural Magic / Red Hat); the same pipeline appears in Dao-AILab QuACK's
    W4 GEMM, LMDeploy TurboMind's SM90 NVFP4 path (PR #4943), FlashInfer's open SM90 W4A16 NVFP4 PR,
    LiquidGEMM (arXiv 2509.01229) and vLLM Humming; contest variants from lee101 (openkernels) and
    chenwainuo (okc)."
  credit:
    - NVIDIA CUTLASS
    - Neural Magic / Red Hat (Machete)
    - Tri Dao / Dao-AILab (QuACK)
    - InternLM LMDeploy (TurboMind)
    - FlashInfer contributors
    - LiquidGEMM authors
    - vLLM Humming
    - Meta FBGEMM
    - lee101
    - chenwainuo
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2509.01229
    - https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel
    - https://github.com/Dao-AILab/quack
    - https://github.com/InternLM/lmdeploy/pull/4943
    - https://github.com/NVIDIA/cutlass
    - https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/lee101/openkernels
    - https://github.com/vllm-project/humming/pull/137
    - https://github.com/vllm-project/vllm
    - https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp
    - https://vllm-project.github.io/2026/10/19/humming.html
---

## What it does

A mixed-input GEMM multiplies packed low-bit weights (int4, NVFP4) by BF16 activations. On Hopper the fast tensor
instruction is wgmma, and wgmma's A operand may come from registers ("RS") while B comes from shared memory. Every
public Hopper W4A16 kernel uses that: the weights are A (M = output features), the tokens are N, and each thread
decodes its own A fragment in registers just before the wgmma that consumes it. The decode is integer and FP16x2
work, the wgmma is asynchronous, so a well-pipelined loop decodes block k+1 while wgmma k is still running and the
tensor pipe never drains inside a tile.

The Muse Spark team (H200, October-November 2026) learned that the details decide everything. Dev 4's first RS
MoE kernel was 1.8x slower than the mma.sync kernel it replaced; the same structure built the CUTLASS way costs
about 24.5 instructions per 16x16 weight tile per warp regardless of N.

## How it works

**The CUTLASS loop** (`sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp`, `mma()`; example 55):

- The packed codes and the decoded BF16 A are register tensors with a separate slot per k-block of the tile, so
  decoding k+1 never touches registers that wgmma k is reading.
- Prologue: wait for the stage, load k-blocks 0 and 1 from shared memory, decode block 0.
- Steady state for each k: `warpgroup_arrive`, wgmma k, `commit`, `warpgroup_wait<min(K_BLOCK_MAX-1, 7)>`, release
  the previous shared-memory stage at the last k, LDS block k+2, decode block k+1.
- Drain (`wait<0>`) happens only in `mma_tail`, never inside the mainloop.
- Descriptors live in uniform registers and advance with UIADD3; there is no R2UR in the loop.
- One producer warpgroup issues TMA; `setmaxnreg` drops it to 40 registers while the consumers rise to 232.
- Scales are applied as bf16x2 multiplies on the decoded A in registers (ptxas splits `mul.bf16x2` between
  `HMUL2.BF16_V2` and `HFMA2.MMA.BF16_V2 ..., -RZ` to balance two pipes).

**Variants of the same pipeline.**

- *Machete (vLLM):* loads the whole K tile of prepacked A per thread at the top of the tile instead of two k-blocks
  ahead.
- *LMDeploy TurboMind SM90 NVFP4 x BF16 (PR [#4943](<https://github.com/InternLM/lmdeploy/pull/4943>)):* weights stored `[K/16][OUT/64][RS fragment]` so TMA lands each
  thread's A fragment with no ldmatrix or shuffle; 1 producer warpgroup + 2 math warpgroups, 4 stages, 80/80
  registers; SiLU fused into GEMM1.
- *FlashInfer SM90 W4A16 NVFP4 PR #6011 (open):* one 144-byte TMA box per row pair carries codes and scales; a two-slot
  register fragment with `wait_group(1)`; the shared stage is released as soon as that wait retires. Host
  preprocessing zeroes codes under zero scales and moves negative-scale signs into the codes; the power-of-two bias
  goes in the epilogue. Its decoder costs ~15 ops per 8 weights against the Muse team's 9, so the advice was to
  borrow the pipeline, not the decoder.
- *QuACK W4 GEMM (Dao-AILab):* `quack/gemm_w4.py`, `TransformAW4`, `gemm_sm90.py mma_rs_interleaved`: decode of
  block k+1 between WGMMA(k) and WGMMA(k+1) with `wait_group(mma_k - 2)`; the scale strip rides the weights' mbarrier;
  for small N, 2 CTAs per SM with register budgets 40/152 or 32/104; `tile_m = 128` beats 64 by 10-25%; serial
  split-K (1.2-1.5x) fills 112-128 CTAs (`pick_w4_cfg`).
- *LiquidGEMM (paper, W4A8, H100/H800):* one load warpgroup plus two compute warpgroups that each dequant and MMA, so
  one's dequant overlaps the other's MMA; its cost model keeps dequant hidden in the memory-bound case only at <= 5.07
  instructions per element on H100. It rejects the "dequant warpgroup writes shared memory" design for its
  register-to-shared round trip. Its IMAD trick (u4 * scale + offset, then XOR 0x80) relies on INT8 output and does
  not carry to E2M1 -> BF16. Below batch 32, TRT-LLM's W4A16/FP8 GEMV beat it.
- *Two A sets by parity, wait_group 1 (WXG2):* lee101's openkernels notes report 27.9 -> 23.5 instructions per word.
  The submitted Muse decode-layer file has `uint32_t af[2][GS][4]` and `wg_wait<1>`, and builds the slot-0
  descriptor once per segment and adds each slot's offset (lee101's uniform-datapath descriptor idea, UDESC,
  which lee101 measured within noise; the technique-gap sweep marked ours partial with no gain expected).
- *chenwainuo's swap-AB RS split-K (okc repo, m = 16-128 dense projections):* each CTA owns 128 W rows x NT tokens,
  `m64nNTk16` with W decoded in registers as A, x via 2D TMA SW128, W via a 5-slot `cp.async.bulk` ring; producers
  `setmaxnreg 40`, math warps 232; epilogue `stmatrix.m8n8.x4.trans` then `cp.reduce.async.bulk.tensor.add` into an
  output the kernel zeroes itself.

## Why it fits the hardware and the model

wgmma RS removes the B-fragment loads and replaces N/8 HMMA per k16 with one HGMMA, and its asynchronous issue lets
decode run under it. That only pays when N is large. A CUTLASS-quality RS loop costs about 24.5 instructions per
16x16 tile per warp at any N (example 55: 15 decode, 1 HGMMA, 2 WARPGROUP, about 7 uniform-datapath ops), while
mma.sync costs about 1.5 more per tile for each extra 8 tokens. They break even near N = 48-64. RS wgmma also has a
floor of max(N/2, 13) SM clocks per `m64nNk16` (20 clocks for SS at m64n16k16 on H200), so N = 8-16 is
tensor-inefficient. Humming, which vLLM prefers over Machete on SM90 for 4-bit weights, picks mma.sync for dense
M <= 16 and for MoE expert tiles of 32 rows or fewer, and Machete's own blog says it is best only at batch 128+.

For MoE this means RS wgmma fits the hot experts at large batch only: on Muse Spark at bs128 the busiest expert had
60 tokens, at bs256 115 (means 8.5 and 15.6). Decode each expert row block once for all its tokens and the 16%
duplicate decode at bs256 also goes away.

## Results

| Who | What | Conditions | Result |
|---|---|---|---|
| CUTLASS ex55 (our SASS count) | RS mixed-input loop | N = 128 | 24.5 instructions per 16x16 tile per warp (392 per stage, 98 per 64-k tile) |
| Muse Dev 4 | naive RS MoE (NT = 4, KC 256, 3 stages, 2 consumer warpgroups) | H200, bs256 | 1.8x slower than mma.sync v11; 36.3 instructions per tile vs 26.6 |
| Muse Dev 4/1/6 | moe_rs: 1 CTA/SM, 3 consumer warpgroups, setmaxnreg, whole-K 3-block items (`MOE_RS=1`) | H200 | bs256 287 vs v17 265 us; bs128 227 vs 202 us; wave tails ~15 us (GEMM1) and ~27 us (GEMM2); x gather by 4-byte cp.async 301 us; static stream-K 375 us |
| Muse rsmicro | weights/clk/SM, weights resident in shared memory | H200 | mma.sync N8 32.3, N16 28.6, N32 21.9; RS 3 warpgroups N8 34.3, N16 31.5, N32 28.5, N64 20.5; 4 warpgroups N8 35.3, N32 30.7 |
| Muse rsmicro | streamed through a 1-CTA/SM ring (TMA weights + cp.async x into SW128) | H200 | 4.41-4.49 TB/s delivered; CTA pairs streaming identical weights in step 8.95 TB/s (the partner's copy is free via TPC load combining) |
| chenwainuo | swap-AB RS split-K (rq/RS128) | H200 judge | pooler m128 25.31 -> 22.62 us, qkv m128 19.49 -> 16.70, qkv m32 14.27 -> 10.14 (the board's biggest step); o and unpooler lose; m = 256 cuBLAS wins by 0-3 us; epilogue +0.9-1.6 us (~1,500 clocks waiting for the TMA reduce) |
| chenwainuo | operand reverse (X in register A, W in shared memory, in-register transposes) | H200, baseline rq 24.2 us | every variant regressed 7-33 us (V1 47.6, V2 -33.2, V3 -30.4, V4 -28.4, packed-X -15.8, dual-producer and dual-stmatrix -10.6, native-X -7.95, X4+stmatrix -7.1, group8 -11.3 us): X requests +57% (64-channel reuse lost), 32 SHFL + 32 SEL per thread per stage for the transpose, W refill waiting behind decode -> STS -> proxy fence -> barrier, and twice the stages |
| FBGEMM bf16i4bf16 (CUTLASS) | prior art | H100, 128x256x64 cooperative | 704/763 TFLOP/s |
| Machete / Humming / Marlin | prior art, as summarized by the serving teammate | H100 / H200 | Machete (ex55-derived, pre-shuffled weights, upconvert in registers) competitive with FP16 at M >= 128; Humming ~2x Marlin on H200 (RS wgmma decode into registers, `wgmma_wait<0>` double buffering, MoE A16 token tile cap 64); Marlin-style mma.sync caps near 63% of Hopper peak per the Machete blog |
| Muse serving | deeper wgmma queue (3-4 A buffers, wait<2|3>) | H200, 256-wide MoE tiles | estimated 0-2% of the kernel, ~+0.1-0.2% geomean, not built |

## Tradeoffs and pitfalls

The reconstruction of Dev 4's failed RS kernel is the most useful checklist:

- **Occupancy halved.** It added 32 KB of rearranged activation buffers (103.5 KB -> 135.5 KB of shared memory per
  CTA), so 2 CTAs per SM became 1 and issue fell from ~64% to 43%. With 2 consumer warps per scheduler instead of
  4, the decode's dependent chains (LOP3 -> HMUL2, 4-8 clocks each) were exposed. Four warps per scheduler beat
  fewer instructions by about 6% in the later decode-layer kernels.
- **Descriptors in vector registers.** 32 R2UR plus ~30 IMAD/VIADD per stage rebuilt shared-memory descriptors; keep
  them in uniform registers and fold per-k16 offsets into immediates.
- **Exposed LDS latency.** Codes for group G+1 were loaded with `LDS.128` right after the `WARPGROUP.DEPBAR` of
  group G-1 and used at once (top stall: short scoreboard). The `"memory"` clobbers on `wgmma.fence`, `commit`,
  `wait` and the register fence stop the compiler from hoisting loads above them, so pipeline the A load by hand
  (CUTLASS loads two k-blocks ahead; Machete the whole tile).
- **A drain and a barrier every stage.** `DEPBAR.LE gsb0, 0x0` plus `BAR.SYNC 1, 256` per stage exposed ~51 clocks
  of wgmma latency plus the queue and tied both warpgroups to the slowest warp. CUTLASS never syncs its two
  consumer warpgroups.
- **No saving at N = 32.** wgmma removed HMMA and B loads (6 per tile) but descriptor math added ~4 back; the loop
  was only 3% shorter before the in-loop activation rearrangement and 36% longer with it.
- **ptxas serialization.** `__float2bfloat16` on accumulators made ptxas serialize the wgmma pipeline (C7514; 50
  vs 29 us in chenwainuo's kernel); use `cvt.rn.bf16x2.f32`. If any pipeline in a function does not fit the
  register budget, ptxas serializes every wgmma (C7512), and zeroing accumulators instead of a scale-d = 0 first
  wgmma triggers C7513. See [ptxas-wgmma-serialization-avoidance](../low-level-gpu/ptxas-wgmma-serialization-avoidance.md).
- **Divergent work inside the wgmma window.** An exception walk inside the wgmma loop cost +2.16 us because
  `wgmma.fence` waits on the slowest warp; a staged cursor plus a warp-vote skip recovered about 1 us.
- **TMA reduce from 32 lanes.** Issuing CUTLASS's TMA reduce from all 32 lanes gives a 32x result; issue from one.
- **Wave tails dominate at 1 CTA/SM.** moe_rs was correct and still slower than mma.sync because of ~15-27 us tails.
- **Deeper queues cost registers.** 3-4 A buffers cost 8-12 more registers against the 232 cap; check spills and
  C7512 before trusting the gain.
- **Decode-to-shared-memory then SS loses.** chenwainuo's earlier pw19 transform warpgroup ran W+x 30.4 vs W-only
  19.9 us; see [dequant-to-smem-ss-wgmma](dequant-to-smem-ss-wgmma.md).

For pocket-engine the analysis was different in kind: its GGUF kernels used mma.sync with ~1 TB/s of 3.35 on H100,
were register-limited to 16 warps per SM, had no multi-stage async pipeline and re-read activations per warp, and
batched decode becomes tensor-bound from 8-16 rows, while cuBLAS BF16/FP8 run wgmma near peak and the dequant
prefill path pays an extra BF16 write. A Machete-style kernel, or expanding 4-bit weights to FP8 for
prompt chunks, was the planned fix; neither was built.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving](<https://arxiv.org/abs/2509.01229>)
- [Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs](<https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel>)
- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack>)
- [Expand SM90 quantized GEMMs and unify TurboMind linear execution](<https://github.com/InternLM/lmdeploy/pull/4943>)
- [NVIDIA/cutlass](<https://github.com/nvidia/cutlass>) — [Citation 1](<https://github.com/NVIDIA/cutlass>), [Citation 2](<https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [perf(cuda): release MMA stages earlier and flatten native weight tiles](<https://github.com/vllm-project/humming/pull/137>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm-project.github.io/2026/10/19/humming.html>)

## Related techniques

- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<./dequant-to-smem-ss-wgmma.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [Decode-once register-sourced wgmma for expert weights](<../moe/decode-once-rs-wgmma-expert-weights.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<../quant-weights/k-permuted-nvfp4-scale-layout-wgmma.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<./lossless-bf16-in-gemm-large-m.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<../quant-weights/tiled-gguf-mma-layout.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)

<!-- END GENERATED REFERENCES -->
