---
id: gyro-hadamard-trellis-gguf-experts
name: Gyro rotor quants - trellis-coded GGUF experts in a Hadamard-rotated basis (TQ2_T, TQK6, TQK7)
category: quant-weights
secondary_categories:
  - moe
  - cpu-kernels
  - gemm-gemv
summary: agentionai's Gyro files store Qwen3.8-Flash-Next's routed experts as trellis-coded GGUF
  blocks in a Hadamard-rotated basis; Strata reads them unchanged by folding the Hadamard into a 1.5
  GB dense pack, decodes them on GPU with a 4 KB int8 codebook staged in shared memory and on CPU
  with its own AVX2/AVX-512 kernels, and gets IQ3_XXS-level KL in about 20% less memory at 7-21%
  lower decode speed.
hardware:
  - RTX 3060 12 GB (sm_86)
  - RTX 5090 (sm_120)
  - RTX 3090
  - Radeon AI PRO R9700 (gfx1201)
  - Strix Halo (gfx1151)
  - Tesla P100 (sm_60)
  - Intel Arc A750 (SYCL)
  - Apple Silicon (Metal)
hardware_features:
  - shared-memory codebook staging
  - int8 codebook with one global scale against q8_1 activations
  - AVX2 / AVX-512 CPU trellis decode
  - llama.cpp MMQ trellis instances
model_features:
  - MoE 512 routed experts top-10 per layer
  - 48 layers
  - routed experts about 70% of the file
  - n-gram (PLE) embedding table about half of each file
models:
  - Qwen3.8-Flash-Next (agentionai Gyro-S TQ1_0, Gyro-M TQ2_0, Gyro-L pair trellis)
bottleneck: VRAM capacity
related:
  - exl3-qtip-trellis-quant
  - ik-llama-kt-trellis-types
  - t16-trellis-codebook
  - hadamard-128-expert-rotation
  - gsq-rco-scalar-grid-quants
  - ggml-iq-codebook-expert-kernels
  - readahead-tuning-for-mapped-weights
  - dp4a-int8-expert-kernels
projects:
  - project: other:strata
    status: opt-in
    date: 2026-10-16
    result: "RTX 3060 12 GB, engine 0.2.2: Gyro-S 62.5 tok/s and Gyro-M 54.8 against Q2_0 65.5 / 64.5
      (7% and 16% slower); KL at the same GPU bytes: Gyro-M 0.159 vs Q2_0 0.312, Gyro-M 0.157 vs
      IQ3_XXS level, Gyro-S 0.268 vs IQ2_XS 0.236 with 24% fewer bytes; reasoning set Gyro-M 49/60
      vs Q2_0 57/60"
  - project: other:strata
    status: superseded
    date: 2026-10-04
    result: "Authors' RTX 5090: Gyro-S 131.7 / 200.1 / 195.2 tok/s prose / JSON / code, prefill 4K 3,456
      tok/s, against llama.cpp with MTP draft 116.8 / 213.0 / 179.0 and prefill 2,520; R9700 port vs
      rc2: Gyro-M decode 72.7 -> 82.7 tok/s (5/5 pairs), identity gate identical"
lineage:
  origin: Laurent Zuijdwijk (agentionai) designed the Gyro trellis types, the Hadamard rotation, the
    CPU and GPU kernels and the pack step in agentionai/Strata rc2 (MIT) and published the quantized
    weights; Strata ported them commit by commit with his authorship kept. The trellis idea itself
    descends from QTIP (Tseng et al.).
  credit:
    - Laurent Zuijdwijk (agentionai)
    - Niko1221 and Strata contributors (port, decode kernels)
    - ggml authors (MMQ instances via agentionai/llama.cpp)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF
    - https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/blob/main/LICENSE
---

## What it does

Gyro is a family of quantizations of Qwen3.8-Flash-Next by agentionai. Its routed experts are trellis-coded blocks
stored as new ggml types (TQ2_T for Gyro-M; TQK6 gate/up and TQK7 down for Gyro-S; a pair-trellis family TQP5 to TQP7,
types 147-149, for the 50 GiB Gyro-L) in a Hadamard-rotated basis. The point is memory: Gyro-M needs about 35 GB of VRAM
plus RAM together for IQ3_XXS-level quality, about 20% less than IQ3_XXS, and Gyro-S needs 27.6 GB, the smallest option
for the model. About half of each file is the n-gram (PLE) table, which stays on the SSD and is read row by row.

Strata, the hybrid CPU/GPU engine for this model, reads the published files unchanged. It treats them as one more
expert format on its existing paths: a VRAM expert cache, CPU computation of misses in RAM, and MTP speculation.

## How it works

- **Pack step.** `iq_pack.py --compat-bf16` writes the Hadamard table and the dense weights (1.5 GB) into the pack;
  the routed expert blobs stay as the GGUF stores them. The draft head is Strata's own MTP head made from the original
  model, as for every Flash-Next file.
- **GPU decode.** Strata's trellis decode kernels read the weights through an int8 copy of the codebook with one global
  scale (`tq_lut_i8`; relative RMS error 0.85% of the codebook's standard deviation, well under the quantization error)
  against q8_1 activations. The 4 KB codebook is staged in shared memory and each warp takes four rows; the sums are
  added in the same order as the unstaged kernel, so answers are bit for bit the same (`STRATA_IQ_STAGE_GRID=0` reads
  the global table again). A Tesla P100 runs its own variant (`STRATA_TQ_STAGE`).
- **Prompt path.** The FP16 path dequantizes through the fp16 codebook (`tq_lut_f16`, what GGML's own dequantizer
  reads); the MMQ path uses the agentionai llama.cpp fork's trellis kernels. Decode and prompt therefore agree within
  tolerance, not bit for bit.
- **CPU experts.** Strata's own trellis kernels (`src/kernels/cpu/tq_*.cpp`, AVX2 and AVX-512 picked at run time) take
  about 45% of ggml-cpu's time per expert on AVX2 and decode a block once for all tokens of a verify window
  (`tq_cpu_parity --bench`).

## Why it fits the hardware and the model

The engine's speed on a 12-32 GB card depends on how many of the 24,576 routed experts fit in VRAM and how much of the
rest the CPU must compute. A format with better quality per byte buys either more cached experts or better answers at
the same cache size, which is what Gyro trades on. The cost is decode arithmetic: trellis decoding is more
instructions per weight than a scalar grid like GSQ-RCO's Q2_0, and Gyro-M's dense weights are Q8_0, whose
matrix-vector kernels take 26% of GPU time in a decode profile. Where every expert fits in VRAM (an RTX 5090 holds
23,463 of 24,576 for Gyro-S), the format runs close to the others.

## Results

Strata's evaluation, Gyro files against ISTA-DASLab GSQ-RCO files at the same GPU bytes, KL on 128 chunks:

| Comparison | Result |
|---|---|
| Gyro-M vs Q2_0 | KL 0.159 vs 0.312 |
| Gyro-M vs IQ3_XXS | KL 0.157, level |
| Gyro-S vs IQ2_XS | KL 0.268 vs 0.236 (13% worse) with 24% fewer bytes |
| Reasoning set, Gyro-M vs Q2_0 | 49/60 vs 57/60 |

Decode on an RTX 3060 12 GB (Core Ultra 7, Ubuntu, CUDA 13.4, engine 0.2.2, MTP draft 4, medians over 5 interleaved
pairs of whole engine starts): Gyro-S 62.5 tok/s and Gyro-M 54.8, against Q2_0's 65.5 and 64.5. The 0.2.2 decode
kernels (shared-memory codebook, four rows per warp) were worth +15.2% on Gyro-S (54.3 -> 62.5) and +9.1% on Gyro-M
(50.2 -> 54.8), with Q2_0 unchanged (noise); the P100 variant gave Gyro-S +30%. On an R9700 Gyro-M decodes about 21%
slower than Q2_0, and Gyro prompts are 7-9% slower than Q2_0's. On an Arc A750 8 GB the SYCL XMX prompt path took the
Gyro-S prompt from 40.2 to 82.0 tok/s at 1,406 tokens.

The port was checked against agentionai's rc2 on an R9700 (22K context, interleaved pairs): decode Gyro-S 85.4 -> 89.7
and Gyro-M 72.7 -> 82.7 tok/s (5/5 pairs faster), the identity gate identical, and the pack step byte-identical to
rc2's tools for Gyro-S. Without the llama.cpp MMQ overlay, prompts were 28% (4K) to 51% (20K) slower than rc2's.

The authors' own RTX 5090 numbers (rc2, 128K context, temperature 0.7, 512 tokens): Gyro-S 131.7 / 200.1 / 195.2 /
201.8 tok/s on prose / JSON / code / copy and 3,456 / 4,883 tok/s prefill at 4K / 16K, against llama.cpp with an MTP
draft at 116.8 / 213.0 / 179.0 / 220.7 and 2,520 / 2,471; on an RTX 3090 with a Zen 2 EPYC, Gyro-S 31.8-45.2 tok/s.

## Tradeoffs and pitfalls

- Strata does not make Gyro a default: setup suggests it only where nothing bigger fits (Gyro-S) or where the 20%
  memory saving over IQ3_XXS matters (Gyro-M).
- Decode and prompt use different codebook precisions (int8 vs fp16), so they agree within tolerance only;
  `native_expert_parity` bounds one expert's relative L1 error at 3e-2 against GGML's float dequantizer.
- The prompt helper on a second GPU does not run for a Hadamard-folded pack; token parity against llama.cpp was not
  measured; Gyro-M's 29.9 GiB of experts do not all fit a 32 GB card beside the KV cache.
- On a RAM-starved Linux box reading the Gyro-M `experts.bin` in place, the kernel stopped reading ahead on the mapping
  and turns took 15-29 s; `STRATA_EXPERTS_SEQ_READAHEAD=1` fixed it (see [readahead-tuning-for-mapped-weights](<../hardware-os/readahead-tuning-for-mapped-weights.md>)).
- RTX 50 cards need CUDA 13; CUDA 12.8 crashed the prompt path on sm_120.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [agentionai/Qwen3.8-Flash-Next-Gyro-GGUF](<https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF>) — [Citation 1](<https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF>), [Citation 2](<https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/blob/main/LICENSE>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [GSQ-RCO scalar-grid IQ1_M quants](<./gsq-rco-scalar-grid-quants.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)

<!-- END GENERATED REFERENCES -->
