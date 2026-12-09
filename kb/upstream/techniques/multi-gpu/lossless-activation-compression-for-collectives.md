---
id: lossless-activation-compression-for-collectives
name: Lossless BF16 activation compression for NVLink collectives (rejected)
category: multi-gpu
secondary_categories:
  - quant-weights
  - methodology
summary: Entropy-code the exponent bytes of BF16 activations before NVLink all-gathers and
  reduce-scatters to cut bytes losslessly; the Muse serving team priced it with a pipelined
  break-even model and rejected it because the published 1.32-1.47x ratios would need about 30% of
  the H200's SMs to keep up with NVLink, and UCCL-Zip measured a net loss over NVLink.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch
  - B200 (nvCOMP ANS numbers)
hardware_features:
  - NVLink ~320-350 GB/s per direction
  - SM-driven entropy encode/decode
model_features:
  - BF16 activations with low exponent entropy (2.9-3.6 bits)
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - entropy-coded-lossless-weights
  - lossless-12bit-bf16-weight-codec
  - compressed-activation-exchange-over-pcie
  - nvls-multimem-collectives
  - ep-all-to-all-vs-allgather
  - moe-expert-output-transport-on-copy-engines
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "Not built: break-even model says the all-gather needs ~26 decode + ~13 encode SMs (~30% of
      the GPU) to save ~24% of the transfer, the reduce-scatter ~92 encode SMs; a net win only on
      fully exposed all-gathers"
lineage:
  origin: "SplitZip (arXiv 2605.01708: H200 BF16 KV tensors 1.32x, 613 GB/s encode, 2,182 GB/s
    decode), UCCL-Zip (arXiv 2604.17172: BF16 activations to 0.679 of size, net loss over NVLink),
    LEXI (arXiv 2603.15589, ~1.39x on activations), nvCOMP ANS, DFloat11 and ZipNN (weight-only
    exponent coding). The break-even model is the Muse serving research teammate's."
  credit:
    - SplitZip authors
    - UCCL-Zip authors (UCCL project)
    - LEXI authors
    - NVIDIA nvCOMP
    - DFloat11 (LeanModels)
    - ZipNN
    - Muse serving research teammate
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.17172
    - https://arxiv.org/abs/2605.01708
    - https://arxiv.org/html/2603.15589
    - https://github.com/LeanModels/DFloat11
    - https://github.com/zipnn/zipnn
---

## What it does

BF16 activations carry 8 exponent bits, but the exponents of real activations cluster tightly (2.9-3.6 bits of entropy
per SplitZip). Coding the exponent byte with an entropy coder and sending the sign/mantissa raw shrinks a tensor by
about 1.3-1.5x with no loss. If a collective is bandwidth bound, sending fewer bytes should make it faster. The Muse
serving team asked whether this pays for its NVLink all-gathers and reduce-scatters on 8x H200, and concluded it does
not.

## How it works

The teammate's break-even model assumes the codec is pipelined with the transfer, so the collective takes as long
as its slowest stage:

```
T = max( V / (rho * L),            # transfer of the compressed bytes
         V_enc / (k_e * 4.6 GB/s), # encode on k_e SMs
         V_dec / (k_d * 16.5 GB/s) ) # decode on k_d SMs
```

V is the bytes on the busy direction, L the link rate (about 320-350 GB/s on H200 NVLink), rho the compression ratio
(about 1.32-1.45), and k_e, k_d the SMs given to encode and decode. The per-SM rates are SplitZip's 613 GB/s encode
and 2,182 GB/s decode divided by 132 SMs (an assumption: the paper does not state its SM count). Compression pays
only if `(1 - 1/rho) * V / L` exceeds the GEMM time lost on those SMs.

- **All-gather:** reaching an effective rho * L of about 422 GB/s takes about 26 decode SMs plus about 13 encode SMs,
  roughly 30% of the GPU, to save about 24% of the transfer.
- **Reduce-scatter:** each GPU encodes 7/8 of D, about 92 encode SMs, and the partial sums must be decoded before they
  are added at every step, so the codec sits inside the reduction.

## Why it fits the hardware and the model

It does not fit NVLink. Compression trades SM time for link time, and at 320-350 GB/s per direction the link is fast
enough that the coder needs a large share of the GPU to keep pace. SplitZip's own appendix says NVLink-class links
reach the 463 GB/s point where the codec stops hiding. The Muse stack also moved its gathers on copy engines, which
use no SMs; compression would turn each of those free bytes into SM work. The idea makes more sense on slow links
(PCIe, network), which is where UCCL-Zip and the project's PCIe engines (with lossy Q8 exchanges) use compression.

## Results

No implementation of our own; the inputs are published numbers:

| Source | Ratio | Speed | Note |
|---|---|---|---|
| SplitZip (H200, BF16 KV tensors) | 1.32x | 613 GB/s encode, 2,182 GB/s decode | exponent entropy 2.9-3.6 bits |
| UCCL-Zip (GLM4-9B training activations) | 0.679 of original, ~1.47x | | Section 6: "Uzip-NCCL over NVLink gives negative gains" |
| LEXI | ~1.39x on activations | | |
| nvCOMP ANS | | ~181-190 GB/s on B200 | |
| DFloat11 | weights only | no absolute decode speed found | |

Verdict (medium confidence in the report): at best a net win only on fully exposed all-gathers, and a loss whenever the
transfer overlaps GEMMs.

## Tradeoffs and pitfalls

- Price SMs, not just bytes: a codec that saves 24% of link time but takes 30% of SMs loses whenever the collective
  overlaps compute.
- Reduce-scatter is worse than all-gather because every hop must decode, add and re-encode.
- The per-SM throughput numbers are derived (paper rates divided by an assumed SM count), so the SM counts above are
  estimates.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [UCCL-Zip: Lossless Compression Supercharged GPU Communication](<https://arxiv.org/abs/2604.17172>)
- [SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving](<https://arxiv.org/abs/2605.01708>)
- [LEXI: Lossless Exponent Coding for Efficient Inter-Chiplet Communication in Hybrid LLMs](<https://arxiv.org/html/2603.15589>)
- [LeanModels/DFloat11](<https://github.com/LeanModels/DFloat11>)
- [zipnn/zipnn](<https://github.com/zipnn/zipnn>)

## Related techniques

- [Entropy-coded lossless weight compression (DFloat11, Huffman, ANS, ZipServ, Unweight)](<../quant-weights/entropy-coded-lossless-weights.md>)
- [Lossless fixed-length 12-bit BF16 weight codec](<../quant-weights/lossless-12bit-bf16-weight-codec.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)

<!-- END GENERATED REFERENCES -->
