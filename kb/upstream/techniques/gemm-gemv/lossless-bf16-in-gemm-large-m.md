---
id: lossless-bf16-in-gemm-large-m
name: Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper
category: gemm-gemv
secondary_categories:
  - quant-weights
  - numerics
  - low-level-gpu
summary: Decoding a fixed-length lossless BF16 code in registers into the wgmma RS A operand, under
  the previous K step's MMA, is the only design with a theoretical win at m >= 128 on an HBM GPU
  (ceiling 1.33x for 12 bits at m = 128, 1.17x at m = 256); no public kernel achieves it and every
  one of our attempts lost to cuBLAS, because the integer decode does not overlap in-flight HGMMA.
hardware:
  - H200 SXM (sm_90a)
  - H100 (prior-art numbers)
hardware_features:
  - wgmma RS m64n128k16 (register A)
  - TMA producer warpgroup
  - named barriers (ordered issue)
  - thread block clusters / DSMEM
  - HBM bandwidth vs tensor rate
model_features:
  - BF16 dense projections with narrow exponent ranges (entropy 10.46 bits per weight)
models:
  - Muse Spark Open 816B-A42B (bf16_proj and decode_layer boards, m = 128 / 256)
bottleneck: compute
related:
  - lossless-12bit-coded-bf16-gemv
  - lossless-12bit-bf16-weight-codec
  - mixed-input-rs-wgmma-mainloop
  - cublaslt-hard-to-beat-dense-bf16-m128
  - split-k-cost-model-large-m
  - cluster-dsmem-split-k-combine
  - entropy-coded-lossless-weights
  - hardware-generic-memory-compression
  - per-weight-instruction-budget
  - wgmma-rs-vs-ss-small-n
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: rs12 + CL2 pooler m128 22.11 vs cuBLASLt 23.20 us (x1.052, ~+0.2% board, not merged);
      o/unpooler m128 2.4-4.1 us slower and pooler ~12 us slower on the board; hj QKV128 .671
      (producer expansion) and .647 (register-A decode)
lineage:
  origin: "Prior art surveyed: Cloudflare Unweight (reconstructive matmul, Apr 2026), ZipServ (HPMLL,
    ASPLOS'26), DFloat11 (LeanModels), NeuZip (BorealisAI), ZipNN; the mainloop shape that could
    work is NVIDIA CUTLASS's sm90 mixed-input RS collective. The measured negative result (integer
    decode does not overlap HGMMA at m >= 128) is our own."
  credit:
    - Cloudflare Research (Unweight)
    - HPMLL (ZipServ)
    - LeanModels (DFloat11)
    - BorealisAI (NeuZip)
    - NVIDIA CUTLASS
    - bra1nDump (guild forum peer measurement)
    - Muse Spark Dev 1
    - Dev 5
    - Muse hj loop (Codex workers)
  confidence: high
  source_urls:
    - https://blog.cloudflare.com/unweight-tensor-compression
    - https://github.com/HPMLL/ZipServ_ASPLOS26
    - https://github.com/LeanModels/DFloat11
    - https://github.com/NVIDIA/cutlass
    - https://github.com/cloudflareresearch/unweight-kernels
    - https://research.cloudflare.com/papers/unweight-2026.pdf
---

## What it does

The 12-bit lossless BF16 code pays at m <= 32, where a projection is weight-byte bound (see
[lossless-12bit-coded-bf16-gemv](lossless-12bit-coded-bf16-gemv.md)). The open question on the Muse Spark
`bf16_proj` board (H200, late October 2026) was whether it could also speed the m = 128 and m = 256 shapes, which
ran about even with SGLang. This page records the answer: on paper a little (at most 1.33x at m = 128), in practice
no. The public designs lose to cuBLAS on HBM GPUs, and our own fused kernels lost too, because the integer decode
work does not run concurrently with in-flight HGMMA.

## How it works

**The ceiling.** Judge-like cold HBM on the H200 is about 3.25 TB/s, about 13.7 bytes per clock per SM at the
1.8 GHz tensor clock. The decode budget below uses 64 LOP3/PRMT/SHF ops per SM per clock and 4096 BF16 FLOP per
clock per SM of wgmma:

| m | tensor limit (weights/clk/SM) | BF16 HBM limit | 12-bit HBM limit | 11-bit HBM limit | ceiling 12 / 11-bit |
|---|---|---|---|---|---|
| 128 | 16 | 6.9 | 9.1 | 10.0 | 1.33x / 1.45x |
| 256 | 8 | 6.9 | 8 (tensor-bound) | 8 | 1.17x / 1.17x |

At 9-10 weights per clock the ALU pipe allows at most 6.4-7 ops per weight at 100% pipe use, and practically
under about 3. So the decoder must be fixed-length (no popcount, no gather).

**The design that could work** (from the survey, following CUTLASS's sm90 mixed-input collective): a fixed 12-bit
code decoded in registers straight into the wgmma RS A fragments, decoding K step k+1 while wgmma k runs, weights
as A and tokens as N. Keep 12 bits over an 11-bit or 3-bit window: at 98.6% coverage 1.4% of weights are
exceptions, so only about 40% of 64-weight groups would be exception-free and the mainloop would need a
per-element escape path. With 4 bytes per exception that puts an 11-bit code at about 11.45 bits, only about 5%
smaller than 12.

**What we built (rs12, Dev 5, 2026-10-25).** 128 weight rows per CTA (2 consumer warpgroups x 64 rows) x 128
tokens x K/4, a TMA producer warpgroup, 7 stages x 28 KB (200,880 B of shared memory), 384 threads, 128 CTAs
(`blockIdx = split * 32 + w_block`), `wgmma m64n128k16` RS with the A fragments decoded from the 12-bit code. Two
add-ons: rs12pp orders issue between the two consumer warpgroups with named barriers 4/5 (CUTLASS's
OrderedSequenceBarrier pattern), and CL2 is a pair-cluster split-K epilogue that combines partials through DSMEM
with one global hop (see [cluster-dsmem-split-k-combine](cluster-dsmem-split-k-combine.md)).

## Why it fits the hardware and the model

It barely fits, which is the lesson. At m = 128 BF16 is still memory-bound on paper (6.9 against 16
weights/clk/SM), so cutting bytes should help; at m = 256 the tensor cores alone limit to 8 weights/clk and the
ceiling shrinks to 1.17x. But the decode is integer ALU work issued by the same warps that issue wgmma. Measured on
the hj loop: 286 clocks of decode and 256 clocks of MMA, run alone, became 489 clocks together. They partially
serialize, so the decode cost adds to a mainloop that is already near the tensor-pipe rate.

## Results

**Prior art (all from the 2026-10-23 survey).**

| Design | How it decodes | Result |
|---|---|---|
| Cloudflare Unweight (palette: 4-bit exponent index + raw sign/mantissa byte, exception rows separate) | rebuilds BF16 into shared memory as wgmma B, then barrier, wgmma, wait: decode and MMA never overlap; redecodes B tiles in several CTAs at batch >= 256; pads M to 128 | H100 14336x4096 gate_proj: batch 64 cuBLAS 87.7 vs 108.2 (exp) vs 128.7 us (palette); batch 256 93.8 / 149.6 / 209.9 us; end to end 30-41% slower |
| ZipServ TCA-TBE (3-bit exponent window + escape, ~11.3 bits) | fused into the mma.sync loop: three bit-planes + popcount prefix, ~21 ALU ops per weight + 1 POPC + ~3 LDS per weight (our SASS count) | 1.31x on RTX 4090, 1.36x on L40S on average; caps at ~3 weights/clk/SM against ~12 needed on H200; authors say it "may not always match" cuBLAS on A100/H800 |
| DFloat11, NeuZip, ZipNN, DietGPU/nvCOMP | decompress to a buffer, then cuBLAS | add traffic; help only when the model would not otherwise fit |
| Peer bra1nDump (guild forum) | lossless BF16 block packing | 41 us vs 19-20 us uncompressed for pooler M1/8/16 |

**Ours.**

| Attempt | Shape | Result |
|---|---|---|
| rs12 mainloop only (NORED) | pooler m128 | 17.25 us; tensor efficiency ~0.56 against a 0.69 kill line |
| rs12pp (ordered issue) | pooler m128 mainloop | 17.25 -> 16.93 us (cuBLASLt 23.42-23.58, SGLang 27.4); relerr 2.12e-6 |
| rs12 + CL2 epilogue | pooler m128 | 22.11 vs cuBLASLt 23.20 us, judge scale (x1.0516); ~+0.2% on the board, not merged |
| ncu of rs12 | pooler m128 | SM active 74% (26% ramp and tail of a single wave), DRAM ~4.2 TB/s in the active window, tensor ~72% of active; top stall full-barrier wait 32%. The mainloop is near byte-bound; the m128 lever is ramp/tail and epilogue |
| third A register set + `wait<2>` | m128 mainloop | 17.06 vs 17.22 us (predicted 12.5); verified `DEPBAR.LE gsb0,0x2` in SASS; ring depth 7 vs 5 stages 17.41 vs 17.54. CUTLASS's mixed-input RS reaches 69% with the same structure |
| 12-bit RS split-K | m128 | 27.0 vs cuBLASLt 19.7 us (11 us of atomics) |
| C12 wgmma RS + split-K (Dev A) | qkv M = 128 | 27.04 vs 19.74 us; compute-only equals stream (about 30% of wgmma peak), split-K reduction ~19 MB of FP32 atomics |
| in-register 12-bit decode on the board | o / unpooler / pooler m128 | 2.4-4.1 us slower (o, unpooler), ~12 us slower (pooler) |
| hj loop: exact 12-bit QKV128 | decode_layer | producer expansion .671, register-A fragment decode .647; reads -10 MB, executed instructions 1.7M -> 3.9M |

The hj traps audit of 2026-11-02 also bounded the codec family: the weights' entropy is 10.46 bits per weight, but
decode cost and 1.3% escapes eat the saving below 12 bits, and even a free decode would cap the gain at +2.4% of
the board, and the team's 11-bit window had 1.75% escapes, about
222 per warp against a cap of 32 (predicted 0.8-0.9x).

## Tradeoffs and pitfalls

- **Do not assume decode hides under MMA.** The 286 + 256 -> 489 clock measurement is the rule: integer decode and
  HGMMA issued from the same warpgroup partially serialize. A design needs either a separate decode warpgroup that
  feeds the MMA warpgroups through registers-to-shared memory (which LiquidGEMM and others reject for its round
  trip) or a decode cheap enough to vanish.
- **Latency hypotheses can be wrong.** Keeping two wgmma batches in flight (`wait<2>`) did not move a mainloop stuck
  at ~53% of tensor peak; check SASS (`DEPBAR.LE gsb0,0x2`) and measure before building deeper queues.
- **Split-K at m >= 128 costs more than it fills.** FP32 atomics or a global reduce pass at m128 cost 11 us; the
  m128 time is dominated by the single-wave ramp and tail, not the mainloop.
- **cuBLASLt is a strong baseline here.** See [cublaslt-hard-to-beat-dense-bf16-m128](cublaslt-hard-to-beat-dense-bf16-m128.md).
- **Hardware compression is not a shortcut.** Hopper generic memory compression (`CU_MEM_ALLOCATION_COMP_GENERIC`)
  was measured on the real board weights by Dev 2: granted and bit-exact, 0.994-1.010x read speed, killed.
- **Compile and count before building.** The survey's first step was to compile the RS-A decoder for one
  m64n128k16 k-block and count ALU ops per weight, killing the idea above about 4.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Unweight: how we compressed an LLM 22% without sacrificing quality](<https://blog.cloudflare.com/unweight-tensor-compression>)
- [HPMLL/ZipServ_ASPLOS26](<https://github.com/HPMLL/ZipServ_ASPLOS26>)
- [LeanModels/DFloat11](<https://github.com/LeanModels/DFloat11>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass>)
- [cloudflareresearch/unweight-kernels](<https://github.com/cloudflareresearch/unweight-kernels>)
- [Unweight: Lossless MLP Weight Compression for LLM Inference](<https://research.cloudflare.com/papers/unweight-2026.pdf>)

## Related techniques

- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Lossless fixed-length 12-bit BF16 weight codec](<../quant-weights/lossless-12bit-bf16-weight-codec.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Dense BF16 at m>=128 stays on cuBLASLt: hand-written and CUTLASS/DeepGEMM kernels lose](<./cublaslt-hard-to-beat-dense-bf16-m128.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<../quant-weights/entropy-coded-lossless-weights.md>)
- [Hopper generic compressible memory for weights](<../hardware-os/hardware-generic-memory-compression.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)

<!-- END GENERATED REFERENCES -->
