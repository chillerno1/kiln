---
id: amd-wvsplitk-gemv-decode-lessons
name: AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: On MI325X, a vLLM-wvSplitK-style decode GEMV in which each 64-lane wave owns whole weight
  rows over all of K, keeps four non-temporal 16-byte loads per row and lane in flight and reduces
  only within the wave reaches 4.8-5.4 TB/s (80-90% of HBM peak); a persistent per-layer megakernel
  lost to per-product kernels replayed from HIP graphs with padded batch buckets.
hardware:
  - MI325X (gfx942)
  - 8x V100 (sm_70) for the Volta megakernel data point
hardware_features:
  - wave64
  - __builtin_nontemporal_load 16-byte loads
  - HIP graphs
  - gfx942 __threadfence = whole-L2 writeback + invalidate
  - LDS
model_features:
  - dense bf16 projections at batch 1-4 rows
  - Gated DeltaNet hybrid layers (Qwen3.5)
  - compressed FP4 KV (DeepSeek V4.1)
models:
  - Qwen3.5 9B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - amd-native-lora-decode-kernels
  - amd-xcd-l2-coherence-and-fence-cost
  - amd-dpp-wave-reductions
  - hipblaslt-tuning-override-table
  - in-house-persistent-megakernel-attempts
  - pdl-chain-vs-megakernel
  - cuda-graph-per-decode-step-shape
  - gdn-decode-amd-gfx942-layouts
  - littles-law-bytes-in-flight-weight-streaming
  - fp8-weight-only-pow2-row-scales-amd
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: 9B MLP products 4.5 TB/s (76% of 6 TB/s), LM head 549 -> 464 us, 9B batch-1 decode 179 ->
      214 tok/s (vLLM 207); later receipt 42.0 vs vLLM 40.1 us a call at 4.8-5.4 TB/s; per-layer
      persistent kernel 189 us vs 175 us for kernel-per-product (rejected)
  - project: volta
    status: rejected
    date: 2026-10-23
    result: megakernel 16.3 vs 14.4 ms per step with a grid barrier per op, 15.5 vs 14.2 ms with
      dependency counters, 8x V100
  - project: dsx
    status: planned
    date: 2026-10-23
    result: dsx-amd decode products measured ~1.5-2 TB/s vs pocket-engine's 4.8-5.4 TB/s; adopted as
      design rules, unmeasured in dsx
lineage:
  origin: vLLM's ROCm skinny-GEMM kernel wvSplitK (whole rows per wave, split K inside the wave),
    which pocket-engine's commit names as its model; the megakernel and fence measurements are
    pocket-engine's own; the gfx942 fence cost comes from LLVM AMDGPU docs and AMD's CDNA3 ISA as
    summarized in pocket-engine-bench research.
  credit:
    - vLLM ROCm contributors (wvSplitK)
    - project contributors (pocket-engine ROCm port)
    - Volta sessions
    - dsx-amd session (review)
  confidence: high
  source_urls:
    - https://github.com/vllm-project/vllm
    - https://github.com/vllm-project/vllm/pull/60731
---

## What it does

Decode-time products on a dense model are matrix-vector (or matrix times 1-4 rows) multiplies that must stream
every weight byte once. On an MI325X, hipBLASLt runs these at about 60% of HBM bandwidth. pocket-engine replaced
them with its own kernel modelled on vLLM's ROCm `wvSplitK` and reached 4.8-5.4 TB/s on the large shapes, matching
vLLM. The same port produced a set of rules for AMD decode that the dsx-amd session later adopted: per-product
kernels in HIP graphs instead of a persistent megakernel, padded batch buckets, no device-scope fences between
blocks, and loads issued before branches.

## How it works

**The GEMV (`skinny_bf16<R>` in `src/kernels/amd/skinny.cuh`).** y[r][n] = x[r] . W[n] for R = 1 to 4 rows, bf16 W
stored [N][K]:

- Each 64-lane wave owns YT = 2 whole rows of W across all of K. There is no K split across waves or blocks, so no
  shared memory, no block barrier and no cross-block reduction; the result is deterministic.
- Lane l starts at k = 8 l and steps by STEP = 64 x 8 = 512 elements. Each iteration issues UN = 4 16-byte loads per
  row per lane (YT x UN = 8 loads in flight per lane) before any math.
- Weight loads use `__builtin_nontemporal_load` on a 4 x u32 vector, since every weight is read once and should not
  displace cache lines.
- The x row is read with ordinary 16-byte loads (it is reused across rows and stays in cache).
- bf16 products are done in fp32 by shifting each 32-bit word: low half `w << 16`, high half `w & 0xffff0000`.
- The wave reduces its partial sums within itself only.

The first version (the tested revision) streamed four rows per block with a quarter of K per wave and a fixed-order
reduction: 9B decode 158 -> 179 tok/s, against vLLM's 207. Giving each wave whole rows ([revision omitted]) took the 9B MLP
matrices to 4.5 TB/s and one stream to 214 tok/s.

**Execution model.** pocket-engine is neither a megakernel nor persistent. Each product is its own kernel. A
decode-only step replays a HIP graph captured at startup for padded batch sizes
`BUCKETS = [1,2,4,8,12,16,24,32,48,64,96,128,160,192,224,256]` (`src/engine.rs:164`), with separate graph sets for
draft verification and LoRA. Sampling runs on the GPU and only token ids return to the host.

**Rules collected for AMD decode (dsx-amd review, 2026-10-23):**

- HIP graph replay with padded batch buckets up to 256 keyed by (batch, context) bucket; budget ~1.5 us per kernel
  inside a graph (the brief that cites vLLM PR 60731 says 1.5-2.5 us).
- No fences between blocks. On gfx942 in SPX mode `__threadfence()` compiles to `buffer_wbl2 sc1` (write back
  every dirty line of the XCD's L2) plus `buffer_inv sc1`; use relaxed device-scope atomics, which bypass L2.
- Issue all loads before any branch; at small batch the cost is dependent load chains and launch gaps, not bandwidth.
- For indirect sparse-attention rows, issue the batch's index loads first, then the row loads.
- Keep FP4 decode tables in LDS.
- Size grids so no CU runs a second block (304 CUs on MI325X).
- Tune hipBLASLt per shape for what stays on the vendor library.
- Expect a lab kernel's speedup to roughly halve inside the engine (Volta Scout: vattn2 7.7 us in the lab, 14.2 in
  the engine); validate in sequence with a cold instruction cache.

## Why it fits the hardware and the model

A batch-1 product has no reuse of W, so the only goal is HBM bandwidth. Little's law sets how many bytes each CU
must keep in flight; a wave that issues eight 16-byte loads per lane before consuming any of them provides that
without shared memory staging. Giving the wave whole rows over all of K removes every cross-wave dependency, which
on AMD is doubly valuable because the cheapest correct cross-block synchronization (device-scope fences) flushes
L2. The model side: Qwen3.5 and Qwen3.8-27B are dense hybrids whose decode is 80% GEMV time (27B batch 1: 11.1 ms of
13.9 ms per token is GEMM), so the GEMV kernel decides single-stream speed.

## Results

| measurement | conditions | result |
|---|---|---|
| Own skinny kernel v1 (189b38b) | MI325X, 9B bf16, 1 stream | 158 -> 179 tok/s (vLLM 207) |
| Whole rows per wave ([revision omitted]) | same | MLP matrices 4.5 TB/s (76% of 6 TB/s); LM head 549 -> 464 us; 214 tok/s (9B), 69 tok/s (27B) |
| Receipt, 27B batch 1 | ROCm 7.14, vs vLLM 0.31.0 ROCm + AITER | products 42.0 vs 40.1 us a call, 4.8-5.4 TB/s on large shapes; 74 vs 76 tok/s at 1 request |
| Receipt, 9B / 27B throughput | requests in flight 1 / 64 / 128 / 256 | 9B 225 / 4,103 / 5,484 / 6,170 vs vLLM 207 / 3,273 / 4,580 / 5,445; 27B 74 / 1,269 / 1,529 / 1,688 vs 76 / 1,166 / 1,485 / 1,669 tok/s |
| Persistent kernel per layer (round 7, rejected) | MI325X, grid barrier on relaxed device-scope atomics | 189 us a layer vs 175 us for a kernel per product; 247 us with fences |
| Volta megakernel (VOLTA_MEGA=1) | 8x V100, attention segment only | 16.3 vs 14.4 ms (grid barrier per op), 15.5 vs 14.2 ms (dependency counters) |
| External: vLLM DeepSeek-V4.1 layer fusion (vLLM PR 60731) | MI325X TP4 | 32 kernels at 320 us -> 2 kernels at 115 us |
| Volta batch throughput (graph replay, no megakernel; Volta README.md:48) | 8x V100, DeepSeek-V4.1 | 1,536 / 1,850 / 2,440 / 3,070 tok/s at 64 / 128 / 256 / 512 sessions (step 41.7 / 69 / 105 / 167 ms) |
| Volta native FP4 KV | 8x V100, DeepSeek-V4.1 compressed KV | ~0.9 KB per token per session (0.23 GB at 256K) vs 3.2 KB in bf16; KL 0.1287 vs 0.1273 (noise; exact because the reference already rounds KV to FP4) |

The Volta rows are the context for the megakernel loss: Volta's production path is per-op kernels replayed from
graphs, and that path, not the megakernel, produced its batch numbers. The vLLM fusion result is a reminder that fusion still pays when it removes many tiny kernels; what lost was a
persistent grid with inter-block barriers, not fusion as such.

## Tradeoffs and pitfalls

- The megakernel loss was not only fences: even with relaxed atomics for the grid barrier it was 189 vs 175 us.
  Adding fences made it 247 us. An earlier summary that blamed `__threadfence` alone overstates it.
- The batch-1 gap to vLLM after the GEMV fix was elsewhere: the delta-rule recurrence (18.7 us a call vs vLLM's 6.7,
  which splits each head's 128 value columns four ways; pocket-engine ran one 256-thread block per head, 48 blocks
  on 304 CUs) and RMSNorm (6.6 vs 4.0 us).
- `v_dot2c_f32_bf16` does not exist on gfx942; the bf16 dot must be done by shifts and FMAs.
- hipBLASLt tuning for 4,096-row prompt chunks did not help (27B 32k-token first token 4.83 -> 4.81 s).
- Kernels that win at batch 1 can lose at larger batch (Volta Scout: vmerge2, down projection); keep per-batch dispatch.
- Padded graph buckets waste work on the padding rows; the bucket list trades capture count against that waste.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [\[ROCm\]\[Perf\]\[DSv4.1\] Mono decode on MI300X and MI325X (gfx942)](<https://github.com/vllm-project/vllm/pull/60731>)

## Related techniques

- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<./amd-native-lora-decode-kernels.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)
- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<../linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [FP8 weight-only with power-of-two per-row scales on AMD](<../quant-weights/fp8-weight-only-pow2-row-scales-amd.md>)

<!-- END GENERATED REFERENCES -->
