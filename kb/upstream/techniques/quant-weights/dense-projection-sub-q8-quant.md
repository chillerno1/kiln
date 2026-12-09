---
id: dense-projection-sub-q8-quant
name: Dense attention projections below Q8 (6-bit planes, Q6, planned 3-4.5 bpw)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - offload-memory
summary: Store the dense half (attention projections q_b/o_b, shared expert) below Q8_0 to cut
  bandwidth or free VRAM for experts; 6-bit planes requantized at load lost on the GPU because the
  decode GEMV became ALU-bound, and the lever only pays with a format whose decode stays inside the
  per-byte instruction budget.
hardware:
  - RTX 5090 (sm_120)
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200 (the test machine)
  - V100-SXM2-32GB (sm_70) x8
hardware_features:
  - sm_86 / sm_120 integer issue rate
  - dp4a
model_features:
  - dense attention low-rank projections q_b / o_b
  - shared expert
  - dense half ~8B params replicated or GPU0-resident
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - dense-4bit-fp16-scale-per-16
  - q6k-q5k-plane-reorder-gemv
  - q6k-single-dp4a-offset-fold
  - per-weight-instruction-budget
  - predict-confirm-kill-lever-budget
  - t16-trellis-codebook
  - vram-budget-planning-and-fit-checks
projects:
  - project: dsx
    status: rejected
    date: 2026-10-17
    result: Q6 GEMV 30 us vs Q8 21 us per call on the RTX 5090; on 2x RTX 3090 decode 29 -> 24.9 tok/s
      despite 227 more GPU0 experts; a 4.5 bpw LUT or 3 bpw trellis is predicted at +16% / +23%
      (planned, not built)
  - project: volta
    status: superseded
    date: 2026-10-21
    result: ~1.7-2 GB headroom per GPU with replicated dense weights; phase-1 64 sessions 181 ms/step
      with 6-bit dense; later replaced by 4-bit dense for shapes the vmoe kernel takes, Q6 kept as
      fallback
lineage:
  origin: The 6-bit format is ggml's Q6_K algorithm (llama.cpp), requantized from Q8_0 at load. The
    Q6-dense idea came from Strata, the project's earlier engine, whose +11-35% from it did not
    transfer. The budget lever (lever 11) is original to dsx's budget-102 analysis.
  credit:
    - ggml / llama.cpp authors (Q6_K)
    - Strata (the project's prior engine)
    - dsx sessions (project contributors)
    - Volta Main session
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
---

## What it does

DeepSeek-V4.1-Flash-1017's dense half (attention projections, shared expert; about 8B parameters) ships as Q8_0 in
dsx's GGUFs. In dsx it sits on GPU0 and its reads were about 14 ms per token (later 8.0 ms of the critical path for
q_b / o_b alone); in volta every GPU holds a copy. Storing it below 8 bits promises two things: fewer bytes per
token on a bandwidth-bound decode, and VRAM freed for experts (dsx) or sessions (volta). Both projects tried 6-bit;
dsx then worked out which lower-bit formats could actually win.

## How it works

**6-bit planes (`q6.rs`, both projects).** At load, each Q8_0 row is dequantized and requantized with ggml's Q6_K
algorithm (`make_qx_quants` with rmse_type 1), then stored in planes the GPU reads with aligned vector loads: per
row, low nibbles [k/2], high 2-bit codes [k/4], int8 sub-scales per 16 [k/16], fp16 super-scale per 256 [k/256].
That is 6.56 bits per weight, like Q6_K. dsx (commit [revision omitted]) added a GPU GEMV and a prefill dequant for it behind
`DS41_DENSE_Q6`. Volta used the same planes by default for its replicated dense weights (`VOLTA_DENSE_Q8` keeps Q8).

**Why it lost on the GPU.** At 6.56 bpw the bytes drop about 20% from Q8_0's 8.5, but rebuilding a 6-bit value from
two planes plus a sub-scale costs several integer ops per weight, while Q8_0 needs one dp4a per four weights. On
the 5090 the Q6 GEMV became bound by instruction issue, not memory.

**The budget view (budget-102.md).** dsx later defined b_min, the lowest bits per weight with no slowdown:
b_min = (thread-instructions per weight x 8) / (thread-instructions per byte the GPU can issue at full bandwidth).
Below b_min the decode sets the time. For dense q_b / o_b on the 3090 the existing Q8 GEMV used only 46% of the
issue budget at full bandwidth, so this was the one tier with real headroom:

| Format for dense q_b / o_b | Decode cost | Stays bandwidth-bound down to |
|---|---|---|
| trellis (T16 family) | ~4.4 thread-inst per weight | ~1.7 bpw |
| scalar LUT (IQ4_NL / NF4-like) | ~6-8 thread-inst per weight | ~2.3-3 bpw |
| Q8 GEMV's own density (gemv_q8r) | 10.1 | ~3.9 bpw |

Predicted decode on the test machine from the dense tier (production 26.8 ms/token, 37.3 tok/s, the q / o bytes scaling the
8.0 ms with the kernel staying at ~84% of bandwidth): 6.5 bpw Q6 planes -1.8 ms (+7%); 4.5 bpw IQ4_NL-like -3.8 ms,
23.0 ms = 43.5 tok/s (+16%); 3 bpw trellis -5.1 ms, 21.7 ms = 46 tok/s (+23%). Lever 11's confirming measurement was
an ncu run on the test machine showing the new GEMV at <= 0.5 warp-instructions per byte and >= 750 GB/s on the 32768 x 1280
and 5120 x 8192 shapes; the kill criterion was decode-eval KL up more than 0.005 (or beyond twice the run-to-run
spread), or the GEMV under 700 GB/s.

## Why it fits the hardware and the model

The lever depends on the decode GEMV staying bandwidth-bound after the format change. Consumer Ampere and Blackwell
GPUs have plenty of bandwidth per integer op for 8-bit (one dp4a per 4 weights), not for formats that rebuild values
from several planes. A cheaper decode, or a format with fewer bytes and a decode inside b_min, is what makes it pay.
The VRAM argument is weaker than it looks in dsx: freeing dense VRAM moves more experts onto the GPU, but each
expert pick saved is worth less than the dense slowdown costs, because the dense half runs every token.

## Results

| Project | Conditions | Result |
|---|---|---|
| dsx, [revision omitted] | RTX 5090, decode GEMV per call | Q6 30 us vs Q8 21 us; shipped off by default |
| dsx, 2026-10-20 | the test machine, 2x RTX 3090, Q6 dense to fit more experts | 227 more GPU0 experts, CPU share of expert picks 26% -> 23%, decode 29 -> 24.9 tok/s; the 3K-prompt and eval runs errored (not chased) |
| dsx, budget-102 lever 11 | predicted, the test machine | +16% at 4.5 bpw, +23% at 3 bpw; not built |
| volta, [revision omitted] | 8x V100, replicated dense half | ~1.7-2 GB headroom per GPU (Q8 left 0.1 GB free with 2 slots); 64 sessions 181 ms/step, 354 tok/s; load ~200 s at Q8 vs ~330 s with the 6-bit requant; quality cost not measured |

## Tradeoffs and pitfalls

- **Fewer bytes is not faster when the decode is ALU-bound.** Measure the GEMV's instructions per byte against the
  GPU's issue budget at full bandwidth before choosing a lower-bit format.
- **Results from another engine don't transfer.** Strata's +11-35% from Q6 dense came with its own kernels and a
  launch-bound CPU path; dsx's GPU-bound path saw the opposite.
- **A fast 6-bit GEMV needs a layout made for it.** dsx's later Q6_K dense GEMV for Unsloth UD files reorders the
  planes so four codes build in three ops (see [q6k-q5k-plane-reorder-gemv](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)).
- **Load-time requant is slow** (volta: ~330 s vs ~200 s load) and its quality cost went unmeasured in volta.
- **In budget-102's build audit, `gemv_q6g8` spills registers** (it was unused by then).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [4-bit dense weights with an fp16 scale per 16 (vmoe layout)](<./dense-4bit-fp16-scale-per-16.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<../gemm-gemv/q6k-single-dp4a-offset-fold.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)

<!-- END GENERATED REFERENCES -->
