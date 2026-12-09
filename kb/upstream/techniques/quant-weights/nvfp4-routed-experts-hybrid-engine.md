---
id: nvfp4-routed-experts-hybrid-engine
name: NVFP4 routed experts in a hybrid CPU/GPU GGUF engine (W4A8 prompt default, AVX-512 rows, scale
  tail)
category: quant-weights
secondary_categories:
  - moe
  - cpu-kernels
  - gemm-gemv
  - numerics
summary: Strata serves ModelOpt NVFP4 routed experts beside native GGUF layers by repacking each
  expert blob losslessly with a 16-byte tail of per-projection FP32 global scales, applying each
  scale to its own projection's FP32 output (folding them puts the SwiGLU hidden into FP16
  subnormals), running prompt experts on int8 MMQ (W4A8, 4.5x closer to FP16 than FP4xFP4 at 86% of
  its speed), computing CPU misses with a vpdpbusd kernel that decodes each 64-value block once per
  verify window, and lowering the PCIe miss share to 0.25 because NVFP4 blobs are twice IQ2_XS's
  size.
hardware:
  - RTX 5070 12 GB
  - RTX 3060 12 GB
  - RTX 5090 32 GB
  - RTX PRO 5000 72 GB (Blackwell)
  - Tesla P100
  - Ryzen 7 255 (Zen 4 AVX-512)
  - Ryzen 5 5600X (AVX2)
  - Core Ultra 7 265
hardware_features:
  - int8 tensor-core MMQ (sm_75+)
  - Blackwell FP4 MMA (sm_120a)
  - AVX-512 VNNI vpdpbusd
  - AVX2
model_features:
  - MoE 512 routed experts top-10
  - NVFP4 E2M1 with UE4M3 per-16 scales and FP32 weight_scale_2 per expert and projection
  - n-gram (PLE) table
  - MTP head
models:
  - Qwen3.8-Flash-Next NVFP4 (Maximilian228 GPTQ pack, nvidia/Qwen3.8-Flash-Next-NVFP4,
    nvidia/Qwen3.8-Flash-Next-FP4-Local)
  - OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4
bottleneck: PCIe
related:
  - nvfp4-expert-scale-handling
  - nvfp4-dp4a-integer-gemv
  - mmq-int8-tensor-core-gguf-gemm
  - native-fp4-block-scaled-mma
  - cpu-gpu-split-of-ram-resident-experts
  - multi-token-gemv-weight-reuse
  - route-tail-skip-missed-experts
  - ggml-kquant-iquant-cpu-expert-kernels
projects:
  - project: other:strata
    status: opt-in
    date: 2026-10-13
    result: "Quality vs Unsloth Q8_0 (RTX 3060, 4,995 forced positions): NVFP4 GPTQ top-1 92.09%, KL
      0.070 (UD-Q4_K_XL 93.09% / 0.056, IQ3_S 87.69% / 0.144); CPU gate+up of one expert 1.76x /
      3.29x / 3.66x ggml-cpu at 1 / 4 / 7 tokens; decode experts at 89% of DRAM bandwidth on RTX
      5070 and 3060; PCIe share 0.55 -> 0.25 on an RTX 5090 at 262K: 103 -> 117 tok/s"
lineage:
  origin: The checkpoints are NVIDIA ModelOpt's NVFP4 (and NVIDIA's QAD-retrained FP4-Local); the W4A8
    and W4A4 prompt kernels are llama.cpp's mmq.cuh NVFP4 instances; the NVFP4 pack format in
    Strata, its scale placement rule, the CPU kernels and the FP4-Local converter are Strata's,
    after a community fork whose author measured the PCIe share sweep.
  credit:
    - NVIDIA (ModelOpt, NVFP4 checkpoints)
    - ggml-org / llama.cpp (mmq.cuh NVFP4, ggml_vec_dot_nvfp4_q8_0)
    - Niko1221 and Strata contributors
    - Maximilian228 (ready-made GPTQ packs)
    - jpezzulli (OrcaRouter NVFP4 test checkpoint)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Strata is a hybrid engine for Qwen3.8-Flash-Next: dense layers and a cache of hot routed experts on the GPU, every
expert in RAM, misses computed by the CPU or copied over PCIe. Its native formats are GGUF i-quants and GSQ-RCO
grids. This technique lets the same engine serve checkpoints whose routed experts are NVFP4 as NVIDIA ModelOpt stores
them (64-value blocks of E2M1 codes with four UE4M3 sub-block scales, plus one FP32 `weight_scale_2` per expert and
projection), while everything else stays in the formats the native path already reads. It needs an NVIDIA card.

## How it works

- **Conversion and pack.** `nvfp4_convert.py` runs llama.cpp's converter with a type policy: experts repacked without
  loss (checked bit for bit against the checkpoint by `nvfp4_verify.py`), the small projections the BF16 kernels read
  as BF16, attention, `ssm_out`, shared experts, head and embedding as Q8_0, the 51.2e9-value PLE table left out (taken
  from an IQ GGUF's shard). `iq_pack.py` writes `experts.bin` blobs of `[gate | up | down]` plus a 16-byte tail
  `{s_gate, s_up, s_down, 0}`, because the GGUF has no room for the global scales.
- **Where the global scales go.** Each scale multiplies its own projection's FP32 output, as llama.cpp applies
  `.scale`: `h = silu(s_gate * (G x)) * (s_up * (U x))`, `y = s_down * (D h)`. The scales are about 1e-4. Folding
  `s_down` into up is the same algebra but leaves the hidden near 1e-5; rounding that to Q8_0 or q8_1 blocks with an
  FP16 scale puts `amax / 127` deep in FP16 subnormals, and one expert's output came out 2-12% off instead of 1.1%.
  The FP16 prompt path hit the same problem in its dequantized up weights (about 1e-8).
- **Prompt precision (`STRATA_PREFILL_NVFP4`).** `w4a8` (default) compiles llama.cpp's int8 NVFP4 MMQ path with
  Blackwell's FP4 MMA hidden from device code and tile config, so it is the same on every architecture from sm_75 and
  matches the precision every decoded token already uses. `w4a4` is the FP4 x FP4 MMA, built only for `12xa` targets
  (other cards fall back to `w4a8` with a note). `w4a4x2` and `fp16` (dequantize + cuBLAS) are the other modes.
- **Decode.** Strata's own q8_1 kernels decode UE4M3/E2M1 in software and decode each weight once for all tokens of a
  verify window.
- **CPU rows.** `nvfp4_avx512.cpp` decodes each 64-value block once for every token of a verify window: `vpdpbusd` on
  the |E2M1| codes with the sign moved onto the activation, ggml-cpu's `ggml_vec_dot_nvfp4_q8_0` arithmetic with the
  float additions in another order (worst 4.5e-7 relative). Without AVX-512, `nvfp4_avx2.cpp` follows ggml's AVX2
  steps exactly, bit-equal to ggml-cpu.
- **PCIe share.** An NVFP4 blob is 2.76 MB against 1.51 MB for IQ2_XS: the cache holds half as many experts and a miss
  costs twice the bytes, so the share of misses copied over PCIe is 0.25 instead of 0.55.
- **NVIDIA's FP4-Local checkpoint.** Its expert scales are stored in a compressed "CSF" form
  (`.nvfp4_csf_fixed` U8 + `.nvfp4_csf_exceptions` U32); `nvfp4_local_pack.py` decodes them byte-exactly to the plain
  E4M3 matrix (the form vLLM's loader documents) and repacks like any other NVFP4 pack; its MXFP8 attention and GDN
  projections are dequantized exactly to Q8_0 (+0.6% RMS on top of MXFP8's ~3%); its NVFP4 n-gram table becomes a
  one-tensor GGUF of 90-byte rows, the same row size as IQ4_NL.

## Why it fits the hardware and the model

The engine is bound by how many experts the GPU holds and by the bytes of each miss, so a 4-bit expert format halves
the cache and doubles the PCIe cost relative to the 2-3-bit i-quants; it pays only in quality. For prompts on pre-
Blackwell cards, NVFP4's 16-value scales are applied in FP32 after every int8 step, so NVFP4 prompt products run 1.35
to 1.6x slower than IQ3_S / IQ4_NL ones at 32K on RTX 20 to 40 cards. Only Blackwell's FP4 tensor cores avoid that.
On the CPU, the pool is bound by DRAM, so the vector width matters less than the memory: AVX2 rows read about 10%
slower per core than AVX-512 but the whole pool reads at the same rate up to two tokens a window.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| Prompt precision, first-token KL vs `fp16` | 8 prompts, 1K-8K tokens | noise floor 0.00023; `w4a8` 0.0018 (8/8 top-1, 2,503 tok/s); `w4a4` 0.0080 (7/8, 2,904 tok/s); `fp16` 1,905 tok/s |
| One product vs FP64 on a real prompt's rows (layer 20, 12 busiest experts) | `mmq_nvfp4_parity --real` | gate/up error `w4a8` 0.46%, `w4a4` 7.2%, `fp16` 0.017%; down 0.90% / 8.4% / 0.021% |
| Prompt experts, one launch of 16 experts | RTX 5070, `mmq_expert_bench` | `w4a8` 1.52 ms (KL 0.0068); `w4a4x2` 1.13 ms (0.0056); with down too 0.995 ms (0.0044); UD-IQ4_XS 1.20 ms. On a 64 GB PC the prompt waits on SSD reads, so the modes tie |
| CPU gate+up, one expert | AVX-512, cache-resident | ggml-cpu 0.102 / 0.410 / 0.719 ms vs 0.058 / 0.125 / 0.196 ms at 1 / 4 / 7 tokens (1.76x / 3.29x / 3.66x) |
| CPU pool from DRAM, GB/s of weights at 1 / 2 / 4 tokens | Ryzen 7 255 all cores | AVX-512 58.6 / 57.6 / 47.7; AVX2 rows 58.9 / 58.1 / 42.1; ggml-cpu 58.7 / 44.8 / 22.4 |
| Decode experts (64 distinct per call) | `nvfp4_decode_bench` | RTX 5070 0.294 / 0.298 / 0.335 ms at 1 / 2 / 4 tokens per expert (89% / 88% / 79% of DRAM bandwidth); RTX 3060 0.554 -> 0.766 ms (2.26 ms at 4 tokens before the kernel work) |
| Quality vs Unsloth Q8_0 | RTX 3060, 4,995 forced positions | NVFP4 GPTQ top-1 92.09%, KL 0.070 (CPU experts) / 91.79%, 0.069 (1,500 on GPU); with route tail skip 88.59%, 0.118; UD-Q5_K_XL 94.55%, 0.038; UD-IQ4_XS 88.91%, 0.101; IQ3_S 87.69%, 0.144 |
| PCIe share sweep, decode tok/s | fork author, RTX 5090, 9950X3D, 128 GB, 262K, short / 32K prompt | 0.55: 103 / 105; 0.40: 110 / 117; 0.25: 117 / 124; 0.10: 112 / 118 |
| NVFP4 vs IQ2_XS, same engine | fork author, RTX 5090 | experts in RAM 63.3 vs 33.0 GiB; cache ~8,350 vs ~17,300 slots; decode 114-116 vs 132-139 tok/s; 32K prompt 3,900 vs 5,600 tok/s |
| FP4-Local (NVIDIA QAD) | RTX PRO 5000 72 GB, every expert in VRAM, 128K | decode median 159 tok/s; prompt 4K / 16K / 32K 3,981 / 4,813 / 4,916 tok/s; vs Q8_0 top-1 90.5%, KL 0.085 (a retrained model, so real weight changes are included); its Q2_0 draft layer accepted 88.7% |

At a 0.55 share the copy kernel was 40% of all GPU kernel time (nsys, 300-token decode), which is what set 0.25.

## Tradeoffs and pitfalls

- **Do not fold the global scales** into neighbouring weights unless the folded values are checked against FP16's
  range: activations and weights that land in FP16 subnormals lose 2-12% per expert.
- `STRATA_ROUTE_TAIL_SKIP` is off for NVFP4 experts because it moves the answers by more than the quantization itself
  (KL 0.069 -> 0.118), although it gave +7 to 25% decode on an RTX 3060 and +47 to 55% on an RTX 5070.
- The W4A4 mode exists only in the arch-specific `12xa` image, so a sm_121 card against a 120a build, or any older
  card, falls back to W4A8.
- Mapped experts (`--mmap-experts`) filled the RAM of a 64 GB Windows PC, so setup uses the RAM-budget mode when RAM is
  below the 68 GB of experts plus room.
- Conversion needs free disk for the GGUF twice (~76 GB each); `nvfp4_local_pack.py` needs about 110 GB beside the
  102 GB download (about 12 minutes on a Threadripper PRO with NVMe).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Native NVFP4/MXFP4 block-scaled tensor-core execution](<./native-fp4-block-scaled-mma.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<../gemm-gemv/multi-token-gemv-weight-reuse.md>)
- [Route tail skip for missed low-rank experts](<../moe/route-tail-skip-missed-experts.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
