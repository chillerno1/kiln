---
id: volta-m8n8k4-register-dequant-gemm
name: Register-dequant grouped expert GEMM on Volta mma.m8n8k4
category: gemm-gemv
secondary_categories:
  - moe
  - low-level-gpu
summary: For 1-32 tokens per expert on V100, each thread dequantizes its own weight row's K values
  into fp16 registers and feeds them as the A operand of raw mma.sync.m8n8k4, with activations
  staged in shared memory in the unpack's K order, so dequant is paid once per weight and the tensor
  cores do the multiplies; WMMA through shared memory and wider token tiles both lost.
hardware:
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (HMMA.884)
  - register dequant
  - magic-number fp16 unpack (0x6400 OR, hsub2, hmul2)
  - f32 atomicAdd accumulation
model_features:
  - MoE routed experts with few tokens per expert at decode
  - 384 routed experts per layer, top-6
  - expert tensor parallelism (every expert split 8 ways)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - warp-interleaved-weight-layout
  - magic-number-byte-perm-dequant
  - lloyd-fitted-scalar-codebook-experts
  - smem-lut-fp4-decode
  - fused-dequant-tiled-prefill-gemm
  - volta-mqa-sparse-attention-hmma
  - sm70-volta-port-without-cp-async
  - expert-tensor-parallelism
  - hot-expert-grid-split
  - mixed-input-rs-wgmma-mainloop
  - exl3-trellis-mma-decode-gemv
  - launch-bounds-register-cap-occupancy
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: 4-bit 750 / 712 / 662 / 440 / 200 GB/s at 1 / 4 / 8 / 16 / 32 tokens per expert (2-bit 585 /
      547 / 496 / 323 / 122) on one V100 with 868 GB/s measured HBM read; WMMA via shared memory
      capped at 160-330 GB/s; 64-token dense prefill tile 636 vs 702 tok/s (rejected)
lineage:
  origin: "Original to the Volta engine (the project's [local path], imported from the dsx volta
    branch). The building blocks are public: Volta's mma.m8n8k4 PTX instruction and its fragment
    layout (NVIDIA PTX ISA), and the magic-number fp16 unpack used widely in low-bit GEMM kernels;
    the combination, the per-warp weight layout and the measurements come from the Volta Main Claude
    session, documented in DESIGN.md and the engine source."
  credit:
    - the project team
    - Claude (Volta Main session)
    - NVIDIA (mma.m8n8k4 / PTX ISA)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2206.02874
---

## What it does

Volta (sm_70) has FP16 tensor cores but no INT8, FP8 or FP4 matrix instructions. A low-bit MoE on eight V100s has
to stream 2-4 bit expert weights at close to the 868 GB/s the HBM delivers, yet at decode each expert sees only a
handful of tokens. Doing that math on CUDA cores runs out of arithmetic: the Volta session's low-bit CUDA-core GEMV
reached 4-bit 746 / 638 / 465 / 305 GB/s at batch 1 / 2 / 4 / 8 and 2-bit only 627 / 383 / 212 / 124 GB/s
(bench/v100-gemv-lowbit.cu), because every weight is decoded and then multiplied once per token.

This kernel decodes each weight once into fp16 registers and hands it straight to the tensor cores as the A operand of
the raw `mma.sync.m8n8k4` instruction, so the per-token multiplies cost tensor-core issue slots instead of HFMA2s.
Activations sit in shared memory. Outputs go out by f32 atomics scaled by the routing weight, which lets K splits and
the several experts a token picked accumulate into the same row with no reduction pass. It is the routed-expert
kernel and the dense 4-bit matmul kernel of the Volta engine for DeepSeek-V4.1-Flash-1017.

## How it works

**The instruction.** On Volta, `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` runs as four independent 8x8x4
products, one per quad-pair (lanes 0-3 with 16-19, 4-7 with 20-23, and so on). Each lane supplies one row of A
(4 k values = two `half2` registers) and one column of B (4 k values = two `half2`). A warp therefore computes a
32-row x 8-token x 4-k block per instruction, with 8 f32 accumulators per lane. The Volta session mapped the output
layout empirically (bench/v100-m884-layout.cu): with `q = (L>>2)&3` and `h = L>>4`, lane L's A row is
`8q + (L&3) + 4h`, its B token is `(L&3) + 4h`, and its accumulator e holds row `8q + (L&1) + 2((e>>1)&1) + 4h` and
token `2((L>>1)&1) + (e&1) + 4(e>>2)`.

**A operand = weights, decoded in registers.** Weights are stored per warp in the A-owner order (see
[warp-interleaved-weight-layout](warp-interleaved-weight-layout.md)), so each lane loads one 16-byte unit that holds
128/BITS weights of its own row (32 at 4-bit, 64 at 2-bit) and needs no shuffles. The unpack (`v_deq<BITS>`) takes a
32-bit word, masks two codes at once with `((1<<BITS)-1) * 0x00010001` after a shift, ORs in `0x64006400` (fp16 1024.0
in both halves) so each half becomes `1024 + code`, subtracts `1024 + 2^(BITS-1)` exactly with `__hsub2`, and multiplies
by the `half2` scale. One call yields fields i and i + F/2 (F = 32/BITS codes per word) as one `half2`; two calls make
the a0/a1 pair for one mma. Scales are fp16, two per 16-byte unit (one per 16 weights at 4-bit, per 32 at 2-bit), laid
out `[group][K/GS][lane]`.

**B operand = activations from shared memory, pre-permuted.** Because the unpack produces K in the order
(f0, f_{F/2}, f1, f_{F/2+1}, ...), the block writes the x tile into shared memory with K permuted the same way
(`v_perm<BITS>`), so each lane's B fragment is a single 8-byte `uint2` load at `xs[(n*8 + tok) * LDX + kpos]`. The tile
is NT*8 token rows by KC columns with `LDX = KC + 8` halves of padding.

**Block structure.** 256 threads = 8 warps. Each warp owns R row groups of 32 rows; templates NT in {1, 2, 4} (token
tiles of 8) x R in {4, 2, 1} keep NT*R = 4, so register use stays flat as tokens grow. The weight for unit u+1 is loaded
(`__ldg`) while unit u is decoded and multiplied. For each 16-byte unit the inner loop is: for each of 4 words, for
each of F/4 k-steps, load NT B fragments, decode R pairs of A, issue R*NT mmas. At 4-bit that is 8 mmas per unit per
row group per token tile.

**Work list.** Each block takes one work entry (`VWork`: expert matrix offset, scale offset, first token index,
token count; `VWork2` adds a per-matrix codebook multiplier for the lookup formats), one 32*R*8-row slice of N and one
KC slice of K (`blockIdx.z`). Routing is built on the device (count, scan, fill), and a launch takes only lists whose
token count falls in (lo, hi], so 1-8, 9-16 and hot buckets get different NT instantiations inside one CUDA graph;
lists with more than 16 tokens are compacted (`vcompact`) and blocks loop over `*nwork`. Outputs are
`atomicAdd(Y[out_row][row], acc * tw[token])` in f32. A `zst` variant gives each K chunk its own copy of Y for a
fixed-order sum afterwards (`vsum_z`) when bit-reproducibility matters.

**Variants built on the same skeleton.**

| Kernel | Weight format | What changes |
|---|---|---|
| `vmoe_b4_n*` / `vmoe_b2_n*` | 4-bit / 2-bit offset-binary, fp16 scale per 16 / 32 | the base kernel above |
| `vmoe_b4_n*_r1` | 4-bit | one row group per warp, for dense matrices whose rows are not a multiple of 32x4x8 |
| `vmoe_b4_pf` | 4-bit | megakernel form: all (<= 16) units of a K chunk loaded before waiting on the producer's counter, so weight loads overlap the previous op |
| `vlut_fp4` / `vlut_cb3` / `vlut_cb2` | MXFP4 exact (4.25 bpw), 3-bit and 2-bit fitted codebooks (3.25 / 2.25 bpw) | a pair code indexes a 256 / 64 / 16-entry `half2` table in shared memory, so one lookup decodes two weights into an A register; natural K order, so x is not permuted |

## Why it fits the hardware and the model

`mma.m8n8k4` is Volta's only fp16 MMA, and it takes A straight from registers. That is the property that matters:
WMMA's `load_matrix_sync` wants its fragments in shared or global memory, so the first kernel had to write each
decoded tile to shared memory and read it back. The V100's shared memory bandwidth then became the limit, about 6
bytes of shared traffic per weight. With raw m8n8k4 and the A-owner layout, the decoded weight never leaves the
register file.

The model side is the token count per expert. DeepSeek-V4.1-Flash routes each token to 6 of 384 experts per layer, and
with every expert split 8 ways across the GPUs, a 256-token step leaves most experts with 8 or fewer tokens. At that
count the arithmetic intensity is low enough that a 4-k-per-instruction MMA fed from registers keeps up with the HBM
stream; above 16 tokens it no longer does (see below).

The same skeleton carries over to sm_80+ as `mma.m16n8k16` with `ldmatrix` / `cp.async`, and the packed formats are
not Volta-specific (DESIGN.md portability table). On hardware with integer or FP4 tensor cores this exact design is
not the best choice.

## Results

All numbers are from one V100-SXM2-32GB (measured HBM read 868 GB/s, bench/v100-probe.cu) unless stated.

| Experiment | Condition | Result |
|---|---|---|
| WMMA 16x16x16, weights unpacked to shared memory (`moe_mma.cu`, `moe_mma2.cu`): each warp owns 16 output rows, loads one uint4 per lane per k-step, unpacks with the magic-number trick, writes the tile to shared memory and runs WMMA against a shared x tile, with the next step's weights prefetched | 4-32 tokens per expert | 160-330 GB/s whatever the token count (~6 bytes of shared traffic per weight); rejected |
| Row-major weights with the m8n8k4 kernel | 4-bit | 70-115 GB/s (32 cache lines per warp load) |
| m8n8k4 register dequant, warp-interleaved layout (`bench/v100-moe-m884.cu`) | 4-bit, 1 / 4 / 8 / 16 / 32 tokens per expert | 750 / 712 / 662 / 440 / 200 GB/s, relative error 2e-4 vs CPU |
| same | 2-bit | 585 / 547 / 496 / 323 / 122 GB/s |
| `vlut_*` lookup kernel, register pressure (`tests/split_test.cu`) | one row group per warp (64 regs) vs four (170 regs) | ~680 vs ~550 GB/s; a plain read of the same layout ~850 GB/s |
| Dense 4-bit matmuls at 8 tokens (`tests/dense_test.cu`) | one row group per warp, longest K chunk that still gives >= 3 blocks per SM | 145 us per layer, from 250 us, against a 91 us floor |
| 64-session decode step, GPU0 | experts in cb3, 27.5 GB per GPU | routed experts 25.0 ms (floor ~17 ms), dense 4-bit matmuls 9.2 ms (floor ~3.7 ms) |
| 64-token tile for the dense kernel at prefill (the tested revision, `tests/pf_test.cu`) | DP shapes | 636 vs 702 tok/s prefill: slower, dropped |
| Volta Scout's `vlut2` (4-warp blocks, decode reordered) | gate/up at one token, lab | 31.2 -> 18.6 us, bit-identical; lost in the engine while the shared-expert slice ran beside it on the side stream |

At 8 tokens or fewer per expert the kernel reads at 76-86% of HBM. 2-bit reads at about 78% of 4-bit's bandwidth with
half the bytes, so a 2-bit expert step takes about 64% as long as a 4-bit one.

The prefill sweep explains why wider token tiles do not help. Per layer the dense matmuls take 175 / 233 / 371 / 689 us
at 8 / 16 / 32 / 64 tokens against 134 us of weight reads. Going from 32 to 64 tokens nearly doubles the time, so the
cost is per 8-token tile and not the weights: each tile runs one m8n8k4 per 32 rows x 4 k with its own shared-memory
load of x, and the decode is shared only across the 4 tiles of a block. Tensor-core work at 64 tokens is about 150 us
per layer, so the kernel runs at about 4.5x its arithmetic floor for a reason the instruction counts do not show. The
box had no performance counters; the plan recorded in DESIGN.md is clock64 probes and ablations in pf_test (no
dequant, no mma, no x loads), then a kernel built for 64-token tiles that holds x fragments across k and gives each
warp more rows so each x load feeds several mmas. It was estimated at up to ~22 ms of a 94 ms 64-token prefill step
and was not built before the project paused.

## Tradeoffs and pitfalls

- **Token-count ceiling.** At 16-32 tokens per expert the kernel is limited by how the tensor cores are fed: one
  k-step of 4 per mma and little operand reuse. Experts that hot need a shared-memory-staged GEMM like the prefill one,
  and wider token tiles on this kernel made things slower (636 vs 702 tok/s).
- **Do not fold the bias into one hfma2.** The first lab kernel (`moe_m884b.cu`) computed `code*scale - (1024+off)*scale`
  as a single `hfma2`. Rounding `(1024+off)*scale` in fp16 costs up to half a quant step, so the engine keeps the exact
  `hsub2` followed by `hmul2`.
- **Permute x, not w.** The unpack's natural output order interleaves fields i and i + F/2; permuting x once into
  shared memory is cheap, while reordering the weights per mma would cost shuffles. The lookup formats store pair codes
  in natural order, so their x tile is not permuted; mixing the two conventions gives silently wrong sums.
- **Occupancy beats more work per warp.** The lookup kernel is load-latency bound at its occupancy: one row group per
  warp (64 registers) beat four (170 registers), 680 vs 550 GB/s. Capping registers to raise occupancy spilled and
  ran slower, and prefetching two units ahead was also slower. Bank conflicts on the 64-entry cb3 table cost nothing
  measurable, and a per-bank copy of the table did not help.
- **Grid sizing for dense shapes.** For the dense matmuls the best split was one row group per warp with the longest K
  chunk that still gives at least 3 blocks per SM.
- **Atomics make sums order-dependent.** f32 atomics across K chunks and experts are not bit-reproducible run to run;
  the `zst` path (per-chunk Y copies plus `vsum_z`) exists for the fixed-order case, and the head-parallel mode sums
  partials in a fixed order so all eight GPUs hold the same bits.
- **Q3_K experts need finer scales.** 2,263 of 15,360 experts in the v5 weights were Q3_K and convert exactly only with
  a scale per 16 weights, which is why the vmoe format carries two scales per 16-byte unit.
- **Hadamard-rotated experts.** v5 stored experts rotated (`expert_rot`), so the routed experts take FWHT(x) and the
  SwiGLU output gets an FWHT before the down projection; the expert kernel itself is unchanged, but both transforms must be in the graph.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors](<https://arxiv.org/abs/2206.02874>)

## Related techniques

- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<./warp-interleaved-weight-layout.md>)
- [Magic-number / byte-permute low-bit dequant to float](<../quant-weights/magic-number-byte-perm-dequant.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<../quant-weights/lloyd-fitted-scalar-codebook-experts.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<../quant-weights/smem-lut-fp4-decode.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<../attention-kernels/volta-mqa-sparse-attention-hmma.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)
- [Expert tensor parallelism instead of expert parallelism](<../multi-gpu/expert-tensor-parallelism.md>)
- [Hot-expert grid.z split for skewed prefill](<../moe/hot-expert-grid-split.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<./exl3-trellis-mma-decode-gemv.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)

<!-- END GENERATED REFERENCES -->
