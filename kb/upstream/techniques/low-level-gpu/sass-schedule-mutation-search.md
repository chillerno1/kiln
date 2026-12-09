---
id: sass-schedule-mutation-search
name: Verified search over SASS schedules and control bits
category: low-level-gpu
secondary_categories:
  - methodology
summary: Hill-climb over small edits to a ptxas-compiled kernel's SASS (adjacent independent swaps,
  stall changes, yield and reuse flags, scoreboard splits) on its hot blocks, keeping only
  candidates that are hazard-clean, bit-exact against the PTX build and faster at fixed clocks; on
  RTX 5090 it found 0.9% on a near-peak MXFP8 GEMM and 2.6-2.9% on a Q4_K tile kernel.
hardware:
  - RTX 5090 (sm_120a)
  - A100 (sm_80) (CuAsmRL / SIP)
hardware_features:
  - SASS instruction order
  - stall field (bits 105-108)
  - yield bit (bit 109)
  - 6 dependency scoreboards SB0-SB5 and wait mask
  - operand reuse cache (.reuse flags)
  - Nsight Compute fixed-clock replay
model_features: []
models:
  - Qwen3.5-9B (pocket-engine Q4_K_M / Q6_K / Q5_K kernels)
  - Qwen3.5-9B gate/up GEMM shape (sass-gemm 9b.gateup)
bottleneck: compute
related:
  - sass-listing-and-cubin-patching
  - sm120-sass-control-code-hazard-model
  - fixed-clock-ncu-replay-timing
  - deepgemm-ffma-yield-reuse-interleave
  - hand-sass-headroom-gate
  - sass-assembler-construction
  - verifier-gated-agent-hill-climb-harness
projects:
  - project: sass
    status: experimental
    date: 2026-10-13
    result: "qtile_q4_k_32: PTX-best 27.15-27.21 -> SASS-best 26.47-26.51 us (+2.6-2.9%, yield search);
      MXFP8 GEMM 2632.9/2632.0/2635.8 -> 2609.6/2612.9/2607.1 us (-0.9% at ncu base clock); end to
      end 0-0.4%; below the 10% gate, so not adopted"
lineage:
  origin: "Mutation search over SASS: sasskit (0z5a, built on cubit, claims 1.22x on one RTX 5090
    kernel by removing an over-stall on ISETP); RL and stochastic schedule search: CuAsmRL (CGO'25)
    and SIP (EuroMLSys'24) by Guoliang He and Eiko Yoneki (Cambridge); yield/reuse editing
    precedent: DeepGEMM's FFMA interleave pass. Our harnesses (verified gates, fixed-clock timing,
    segment yield search, probes) are original."
  credit:
    - 0z5a (sasskit)
    - Guoliang He, Eiko Yoneki (Cambridge)
    - DeepSeek (DeepGEMM)
    - Huerta et al. (scoreboard and reuse-cache semantics)
    - sunnypatell (basalt hazard checker)
    - SASS Lab / sass-gemm agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2403.16863
    - https://arxiv.org/abs/2501.08071
    - https://arxiv.org/abs/2503.20481
    - https://github.com/0z5a/sasskit
    - https://github.com/deepseek-ai/DeepGEMM
    - https://github.com/sunnypatell/basalt
    - https://zartbot.github.io/micro_arch/nvidia/sm_120/paper.html
---

## What it does

ptxas picks an instruction order and sets every instruction's control bits: stall cycles, yield hint, which
scoreboard a variable-latency result sets, which scoreboards to wait on, and operand reuse flags. A mutation search
takes the compiled kernel as the starting point, applies a few small edits at a time, and keeps a candidate only if
it passes three gates in order: no new hazards, output bit-identical to the original, and faster by more than the
noise floor at fixed clocks. Because the instruction count never changes, every candidate can be produced by
patching the cubin in place (see [sass-listing-and-cubin-patching](<./sass-listing-and-cubin-patching.md>)).

SASS Lab and sass-gemm (the test RTX 5090 projects, 2026-10-13) used this to measure how much headroom ptxas leaves on
real kernels, as the deciding input for whether to build a SASS compiler. The answer was small: 0.9 to 2.9% per
kernel and 0 to 0.4% end to end.

## How it works

**Hot-block hill-climb (sass-gemm `tools/sass_search.py`).** Mutations on raw `.text` words of the hot basic
blocks:

- swap two adjacent instructions when they share no register or predicate (vector operands expanded
  conservatively to all registers they cover), neither is control flow, a barrier or a memory write, and neither
  waits on a scoreboard the other sets;
- stall +-1 or +-2 on a non-MMA instruction, minimum 1;
- toggle the yield bit.

Each candidate draws up to `--muts` mutations (default 6; in the MXFP8 run the accepted-or-tested candidates carried
2 to 4). Gate 1: basalt reports no hazard errors beyond the
baseline's. Gate 2: `my_bench --exact` matches the PTX build bit for bit over 5 launches on a small problem. Gate 3:
timing at Nsight Compute's fixed base clock with L2 flushed (`tools/ncutime.sh`, about +-0.1%); keep if faster than
the incumbent by more than `--min-gain` (default 0.002). `apply_muts.py` replays an accepted mutation list onto a
fresh cubin.

**Segment yield search (sass-lab `phase0/sass/search.py`).** Split the kernel's instruction list evenly into 16 to
24 segments. For each segment, clear (or set back) the yield bit on its non-control-flow instructions; keep the
change if bit-exact and faster. Every evaluation runs in its own process, so a faulting image cannot kill the
search, and base and candidate are timed interleaved with `qbench.py` on real Qwen3.5-9B tensors with cold L2.
`make_sassbest.py` rebuilds the final image byte for byte from the search log. Edits go through cubit's frozen
round trip with the local `CUBIT_KEEP_CTRL=1` fix.

**Whole-kernel probes (sass-lab `transforms.py`)** to decide whether a search is worth running:

- `yield_none` clears every yield bit; `yield_all` sets it everywhere.
- `reuse_none` clears bits 122-125 on every instruction; `reuse_add` sets `.reuse` on a source operand when the
  next instruction reads the same register in the same operand slot and this instruction does not overwrite it
  (FFMA, FMUL, FADD, IMAD, LOP3, PRMT, SHF, IADD3, HMMA, F2FP...), which is the rule ptxas follows where it chooses to.
- `chunk_split(K, regs, sb, into)` gives the LDGs that fill one chunk's registers their own write scoreboard and
  makes only that chunk's readers wait on it, so chunk 0's math could start before chunk 1 lands. No instruction
  moves.

## Why it fits the hardware and the model

The search only finds what ptxas left on the table in issue order and warp switching. On sm_120 that is little:
MMA accumulator dependencies are interlocked, so QMMA stalls 11 -> 1 and HMMA stalls 11 -> 1 changed nothing
(ptxas's stall there is issue pacing), and the BF16 GEMM already ran at 99.9% of HMMA peak. The MXFP8 kernel's
compute-only loop ran at 97.1% of peak and the full kernel at 92.4%; the rest is TMA/compute overlap at the
bandwidth limit, of which only about 3% is addressable from SASS. The quantized decode kernels are load- and
overlap-bound, where yield hints matter a bit more. The real headroom SASS Lab found was in register allocation
and overlap, which these mutations do not touch.

## Results

| Experiment | Kernel, conditions | Result |
|---|---|---|
| hot-block hill-climb, 30 of 40 iterations | sass-gemm MXFP8 256x128 MODE 1, 9b.gateup M=8192, RTX 5090 | best = yield toggle on the LDSM at 0x4410 + swap of 0x5250/0x5260: 2632.9/2632.0/2635.8 -> 2609.6/2612.9/2607.1 us (-0.9%) at ncu base clock, reproducible; at default clocks baseline 2648.1 us vs best 2672.0 us (60 batched samples), no gain visible inside the +-7% power/L2 noise |
| segment yield search, 16 segments | qtile_q4_k_32 (ffn_up 12288x4096, M=32) | PTX-best 27.15-27.21 -> SASS-best 26.47-26.51 us, +2.6-2.9% (segments [404,538) and [1076,1210)); locked 2400 MHz: 29.91 -> 29.42 us |
| segment yield search | qtile_q6_k_32 (ffn_down 4096x12288, M=32) | +0.6-1.2%, inside the +-1% noise |
| segment yield search | qmma_q5_k_32 (attn_qkv 8192x4096, M=32) | nothing accepted |
| `yield_none` | q4_k_32 / qmma_q5_k_32 / q4_k_8 | +1.4-2.4% / -7% / -0.5% |
| `yield_all` | q4_k_32 | illegal memory access |
| `reuse_none` | q4_k_32 / qmma_q5_k_32 | -0.3% / -3% |
| `reuse_add` (59 added on q4_k where ptxas set 515; 21 on qmma where ptxas set 530) | q4_k_32 / qmma_q5_k_32 | -0.3% / -2.2% |
| `chunk_split` | q4_k_32 | -0.3% |
| End to end | pocket-engine serve, Qwen3.5-9B Q4_K_M, 32-stream decode | SASS images add 0-0.4% over PTX-best (PTX-best itself +5%); greedy outputs identical in all 32 completions |

Timings in the sass-lab table are medians of 3 interleaved runs at unlocked clocks (~2.9 GHz). Two modules holding
identical `.text` differ by up to +-1% from order and placement, so changes of 1% or less there are noise.

Published comparisons: sasskit reports 1.22x on one RTX 5090 kernel (one over-stalled ISETP). CuAsmRL and SIP
report up to 26%, geomean 1.09x on LLM kernels on A100 with ptxas 12.2, from millions of timed runs; our survey
found no public code for them.

## Tradeoffs and pitfalls

- The ceiling is small on kernels already near peak (~0.9% at 92 to 97% of peak), and you need a fixed-clock timer
  to see it at all: at default clocks the MXFP8 win sat inside +-7% noise.
- A hazard checker is not enough. Several sass-gemm search candidates passed basalt and failed bit-exactness,
  from a cross-block uniform-register hazard basalt does not model. sass-gemm's basalt check recorded a hand-made
  example of the same class: moving `MOV R184, UR19` one slot earlier read the stage index before the previous
  iteration's uniform update landed, giving an illegal address with basalt reporting 0 errors. Always gate on
  bit-exact GPU output.
- Setting the yield bit on every instruction faults, and the image cannot even be disassembled (`undefined value
  0x1d for table opex`). For some opclasses the "yield" bit is part of an opex field shared with the stall count,
  not an independent flag, which contradicts basalt's statement that yield is only a hint. Toggle yield per
  instruction class, never blindly.
- `.reuse` matters on sm_120: removing it cost 3% on the QMMA kernel, contradicting an unreviewed zartbot report
  that reuse does nothing on sm_120. In ptxas output all 212 instructions basalt saw with a reuse flag also had the
  yield bit set, the opposite of DeepGEMM's "clear reuse where yield is set" rule.
- Results ship only with a cubin-patch launch path (`POCKET_KERNELS=<cubin>` in pocket-engine); every rebuild of
  the source kernel needs the search replayed (`apply_muts.py`, `make_sassbest.py`).
- Below SASS Lab's >=10% gate, so not adopted.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SIP: Autotuning GPU Native Schedules via Stochastic Instruction Perturbation](<https://arxiv.org/abs/2403.16863>)
- [CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning](<https://arxiv.org/abs/2501.08071>)
- [Analyzing Modern NVIDIA GPU cores](<https://arxiv.org/abs/2503.20481>)
- [github.com/0z5a/sasskit](<https://github.com/0z5a/sasskit>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)
- [Dissecting the SM_120 Microarchitecture · Cycle-Level Characterization of Blackwell Consumer GPUs](<https://zartbot.github.io/micro_arch/nvidia/sm_120/paper.html>)

## Related techniques

- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [DeepGEMM-style post-compile FFMA yield/reuse bit interleave](<./deepgemm-ffma-yield-reuse-interleave.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Verifier-gated autonomous agent hill-climb harness](<../methodology/verifier-gated-agent-hill-climb-harness.md>)

<!-- END GENERATED REFERENCES -->
