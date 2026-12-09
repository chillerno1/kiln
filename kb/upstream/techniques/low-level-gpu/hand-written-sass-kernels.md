---
id: hand-written-sass-kernels
name: Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)
category: low-level-gpu
secondary_categories: []
summary: Write or edit kernels directly in SASS, choosing register numbers to avoid register-bank
  conflicts, setting operand-reuse flags and writing control codes (stall, yield, scoreboards) by
  hand, as maxas (Maxwell SGEMM, ~98% of peak, up to 4.8% over cuBLAS), KeplerAs (K20m SGEMM 3.1
  TFLOPS, 15% over cuBLAS 7.0) and turingas (Winograd conv up to 2.13x cuDNN on V100) did. On RTX
  5090 sass-lab measured only +2.6-2.9% from SASS edits over the best PTX-level build on its top
  decode kernel and 0-0.4% end to end, below its 10% gate.
hardware:
  - Maxwell (sm_50/52, GTX 980)
  - Kepler (K20m)
  - V100 (sm_70)
  - RTX 2070 (sm_75)
  - RTX 5090 (sm_120a)
hardware_features:
  - register banks
  - operand reuse cache
  - SASS control codes (stall counts, yield, read/write scoreboards)
  - dual issue (Maxwell)
model_features: []
models:
  - Qwen3.5-9B Q4_K_M (sass-lab Phase 0 corpus)
bottleneck: compute
related:
  - hand-sass-headroom-gate
  - sass-assembler-construction
  - sass-schedule-mutation-search
  - sm120-sass-control-code-hazard-model
  - sass-listing-and-cubin-patching
  - deepgemm-ffma-yield-reuse-interleave
  - hand-written-ptx-engine
  - typed-rust-kernels-cuda-oxide
  - sass-scheduler-mined-from-vendor-schedules
  - nvcc-qmma-fp8-gemv-kloop-schedule
projects:
  - project: sass
    status: rejected
    date: 2026-10-13
    result: "RTX 5090, pocket-engine kernels on Qwen3.5-9B Q4_K_M: SASS edits over the best CUDA/PTX
      build +2.6-2.9% on qtile_q4_k_32, +0.6-1.2% (noise) on qtile_q6_k_32, 0 on qmma_q5_k_32;
      decode at 32 streams +0-0.4% end to end; >= 10% gate not met"
lineage:
  origin: maxas by Scott Gray (Nervana Systems), the first public hand-scheduled SASS SGEMM; KeplerAs
    by Xiuxia Zhang et al. (PPoPP'17); turingas by Da Yan (daadaada), Wei Wang and Xiaowen Chu
    (HKUST, PPoPP'20). CuAssembler (cloudcores) continues the line for sm_60-86.
  credit:
    - Scott Gray (Nervana Systems, maxas)
    - Xiuxia Zhang et al. (KeplerAs)
    - Da Yan, Wei Wang, Xiaowen Chu (turingas)
    - cloudcores (CuAssembler)
  confidence: high
  source_urls:
    - https://arxiv.org/pdf/2501.08071
    - https://cse.hkust.edu.hk/~weiwa/papers/yan-ppopp20.pdf
    - https://github.com/NervanaSystems/maxas/wiki/SGEMM
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/daadaada/turingas
    - https://github.com/deepseek-ai/DeepGEMM
---

## What it does

ptxas turns PTX into SASS, the GPU's real machine code. It picks physical registers, orders instructions and writes
each instruction's control bits: how many cycles to stall before the next issue, whether the warp may yield, which
scoreboard a variable-latency result sets and which scoreboards to wait on, and which source operands to keep in the
operand reuse cache. Hand-written SASS takes all of those decisions away from ptxas. On FFMA-bound kernels of the
Kepler, Maxwell and Turing era, doing that by hand beat the vendor libraries by a few percent to 15%, and those
assemblers became the template for later SASS tools.

## How it works

The maxas SGEMM (Maxwell) is the reference design:

1. **Register-bank-aware allocation.** The register file is split into banks. An FFMA reading two or three operands
   from the same bank in one cycle stalls. maxas assigns physical register numbers so that the A-fragment, B-fragment
   and accumulator registers of each FFMA fall in different banks, across the whole 8x8 per-thread outer product.
2. **Operand reuse flags.** When consecutive FFMAs read the same operand in the same slot, the reuse flag keeps it in
   the operand cache, which removes bank reads and further cuts conflicts.
3. **Hand-written control codes.** Stall counts, yield and dependency barriers are set per instruction, so shared
   memory loads for the next k-step interleave with the FFMAs of the current one and Maxwell's dual issue is used.
4. **An assembler** that knows the encodings for that generation. maxas, KeplerAs and turingas each learned or
   hand-wrote their generation's encodings; CuAssembler later solved for them from nvdisasm output.

KeplerAs did the same on Kepler. turingas (sm_70-sm_80, MIT) was used for Winograd convolution kernels, but its repo
ships no kernels.

## Why it fits the hardware and the model

The technique paid when the kernel was bound by FFMA issue and register-file bandwidth, and when the compiler of the
time made poor bank and scheduling choices. Both conditions have weakened. Tensor-core kernels are bound by the
tensor pipe, TMA or DRAM before they are bound by instruction order. ptxas absorbed known tricks: DeepGEMM's FFMA
yield/reuse interleave gave "10%+ in some cases" on H800 and was dropped once nvcc 12.9 did it automatically. On
decode kernels that stream quantized weights, the limit is usually how much load latency is overlapped, which depends
on register budget, and that is a joint register-allocation and scheduling problem rather than a control-bit edit.

## Results

Historical results, from the sass-lab prior-art survey (not reproduced):

| Project | Hardware | Result |
|---|---|---|
| maxas SGEMM | Maxwell, GTX 980 | ~98% of theoretical peak, up to 4.8% faster than cuBLAS (~5% on GTX 980) |
| KeplerAs SGEMM | K20m | 3.1 TFLOPS, 88% efficiency, 15% faster than cuBLAS 7.0 (PPoPP'17) |
| turingas Winograd conv | V100 / RTX 2070 | up to 2.13x cuDNN 7.6.1 on V100, 2.65x on RTX 2070, up to 93% of peak; much of it algorithmic, not scheduling |
| CuAsmRL (CGO'25) | A100, ptxas 12.2 | 1.09x geometric mean on LLM kernels, up to 26% |

sass-lab Phase 0 (RTX 5090 sm_120a, CUDA 13.4, pocket-engine kernels, Qwen3.5-9B Q4_K_M) measured what SASS-level
edits on top of the best CUDA/PTX build were worth on the three kernels that dominate decode:

| Kernel | SASS over best PTX |
|---|---|
| qtile_q4_k_32 | +2.6-2.9% |
| qtile_q6_k_32 | +0.6-1.2% (within the ±1% noise between modules) |
| qmma_q5_k_32 | 0; every SASS variant slower |
| decode, 32 streams, end to end | +0-0.4% (noise) |

CUDA-level tuning of the same kernels gained 1.2-29% per kernel and about 5% end to end. The Phase 0 diagnosis:
qtile_q4_k_32 takes 27.5 us against 17.1 us for weights alone and 17.9 us for math alone, so the gap is overlap, not
schedule; cutting ALU instructions by 30% bought 1.3%. In qmma_q5_k_32 ptxas sank next-step prefetch loads to the end
of each step, but hoisting them needs about 24 more registers at a kernel already at 127 registers and 4 blocks per SM.
The decision was to build no Rust -> SASS compiler and use cuda-oxide (Rust -> PTX) instead (see
[hand-sass-headroom-gate](<../methodology/hand-sass-headroom-gate.md>)).

## Tradeoffs and pitfalls

- Control bits on sm_120 are not a free knob. Single edits on ptxas's own qtile_q4_k_32 broke it: `ISETP` stall
  2 -> 1 before an independent `IADD` gave silently wrong results; `IADD` stall 10 -> 8 faulted; `HMMA` stall 8 -> 7
  gave wrong results; setting the yield bit everywhere faulted and produced an image nvdisasm could not decode. For
  some opclasses the yield bit is part of an opex field shared with the stall.
- No public, measured hazard model exists for sm_120. The basalt checker missed all three single-edit failures above.
  Validate every variant by bit-exact outputs on several inputs, each in its own process (faults kill the context),
  plus full-image nvdisasm decoding.
- Each GPU generation needs its own assembler and encodings. maxas, KeplerAs and turingas do not carry forward.
- Reuse flags alone moved qtile results by about ±3%; register reallocation and bank-conflict rewrites were not
  attempted in Phase 0.
- The prior-art survey found no verified hand-SASS GEMM beating cuBLAS on Hopper or Blackwell, and no public SASS-level
  flash attention.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning](<https://arxiv.org/pdf/2501.08071>)
- [Optimizing Batched Winograd Convolution on GPUs](<https://cse.hkust.edu.hk/~weiwa/papers/yan-ppopp20.pdf>)
- [NervanaSystems/maxas](<https://github.com/NervanaSystems/maxas/wiki/SGEMM>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [daadaada/turingas](<https://github.com/daadaada/turingas>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)

## Related techniques

- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [DeepGEMM-style post-compile FFMA yield/reuse bit interleave](<./deepgemm-ffma-yield-reuse-interleave.md>)
- [Hand-written PTX inference engine with no CUDA runtime libraries](<./hand-written-ptx-engine.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [SASS control-bit scheduler with per-pairing requirements mined from ptxas output](<./sass-scheduler-mined-from-vendor-schedules.md>)
- [How nvcc schedules an FP8 QMMA GEMV K-loop on sm_120 (reference for hand SASS)](<./nvcc-qmma-fp8-gemv-kloop-schedule.md>)

<!-- END GENERATED REFERENCES -->
