---
id: interleaved-small-batch-mmvq-per-arch-tables
name: Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables
category: gemm-gemv
secondary_categories:
  - speculative
  - methodology
summary: Strata's decode and verify windows run 2-8-token dense projections through a matvec that
  reads an interleaved copy of the q8_1 activations (one load fetches the same int of every token)
  and takes 1, 2 or 4 weight rows per warp, or falls back to the plain kernel, according to a table
  measured per GPU class, quant type, token count and matrix-row class; every choice is bitwise
  identical, so a table only changes speed.
hardware:
  - RTX 3060 (sm_86)
  - RTX A4000 (sm_86)
  - RTX 5070 (sm_120)
  - RTX PRO 5000 Blackwell (sm_120, 110 SMs)
  - RTX 4070 / 4080 (sm_89)
  - CMP 170HX (sm_80)
  - V100-SXM2 (sm_70)
  - RTX 2080 Ti (sm_75)
  - Tesla P100 / P40 (sm_60 / sm_61)
hardware_features:
  - dp4a
  - warp xor-shuffle reductions
  - per-compute-capability dispatch
model_features:
  - GGUF k-quant and IQ4_XS dense projections
  - 2-8 token decode / speculative verify windows
models:
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - int8-mma-small-batch-verify-gemm
  - multi-token-gemv-weight-reuse
  - q6k-single-dp4a-offset-fold
  - decode-gemv-split-k-sizing
  - per-format-kernel-specialization
  - parameter-autotune-search-loop
  - batch-invariance-score-test
  - perf-regression-check-per-gpu-baselines
projects:
  - project: other:strata
    status: default
    date: 2026-10-06
    result: sm_120 RTX PRO 5000, Q5_K head at 5 tokens 899 -> 491 us; a table cell is non-zero only if
      it takes at least 3% off the plain kernel (on the worse of two cards for the shared table)
lineage:
  origin: Strata (Niko1221), extending llama.cpp's ggml MMVQ kernels; the interleaved-activation
    kernel is credited in the source to fork F4 by Eddoursul and landed in Strata the tested
    revision (2026-10-06). Not adopted in the project's engines; used as a baseline and reference.
  credit:
    - Niko1221 (@coldniko) and Strata contributors
    - Eddoursul (fork F4)
    - ggml-org llama.cpp (MMVQ)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp
---

## What it does

In Strata's decode and speculative-verify windows, each dense projection sees 2 to 8 tokens. A single-token matvec
(llama.cpp-style MMVQ over q8_1-quantized activations) can be extended to several tokens by having each warp keep
one accumulator per token, but how many weight rows a warp should take for best speed depends on the card, the
quantization type, the token count and the matrix size, and no single choice wins everywhere.

Strata's answer has two parts. First, the activation quantizer also writes an interleaved copy of the q8_1
activations, so one load reads the same 32-bit int (four int8 codes) of every token, which feeds dp4a for all
tokens with one memory access. Second, the rows-per-warp choice (1, 2 or 4, or 0 = use the plain kernel) comes
from a table measured on real cards and indexed by quant type, token count and matrix row class. Every choice
produces exactly the same bits as the plain kernels, so the table is purely a speed knob and can be changed
without any accuracy review.

## How it works

**Interleaved activations.** `native_quantize_q8_1_il` (or a separate interleave kernel for blocks quantized by
someone else) writes the q8_1 blocks of all columns interleaved: the ints and scales of the 2-8 tokens for one
block position sit together. K-quants read a block-major copy; IQ4_XS, whose lanes read the same int of
consecutive blocks, reads a position-major copy.

**Bitwise identity.** A warp takes R rows and walks their blocks in the same chunk order as the single-column
kernel (lane l's chunk m is what thread 32 (m % 4) + l does in iteration m / 4), keeps one sum per virtual warp,
adds them in warp order before the xor-shuffle tree, decodes each weight block once, and evaluates every column
with the single-column dot's own expression (the same `*_q8_dot_impl` calls). So whatever R is, each output equals
the multi-column kernel's bit for bit; `mmvq_il_parity` checks every shape and every R.

**Tables.** `kIlRowsShared` has, per type (IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K), a 3 x 5 grid: token counts 2, 3, 4 by
five row classes (below 2048, 4096, 8192, 12288 rows, and above). Windows of 5-8 tokens use a second table
(`kIlRows58_<cc>`, 1 or 2 rows per warp); only sm_120 and sm_80 have one. The card picks its table at runtime:

| Card | Table |
|---|---|
| sm_86 and sm_120 with fewer than 80 SMs (RTX 5070 and smaller) | `kIlRowsShared`, measured on an RTX 3060 and an RTX 5070 together; a cell is non-zero only if the worse of the two still gains 3% |
| sm_120 with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) | `kIlRows_120`, measured on an RTX PRO 5000 (110 SMs) |
| sm_89 | `kIlRows_89`: cells where community runs on an RTX 4070 and an RTX 4080 agreed, else 0; Q3_K only |
| sm_80 | `kIlRows_80`, `kIlRows58_80`, from one CMP 170HX (not an A100) |
| sm_70 | `kIlRows_70`, measured on a V100-SXM2 32 GB (Strata PR 1401) and re-verified on a 16 GB card, same 3% rule |
| sm_60 / sm_61 / sm_75 | `kIlRows_60` (Tesla P100), `kIlRows_61` (Tesla P40), `kIlRows_75` (RTX 2080 Ti) in the source's `kIlArch` |
| sm_86 (source) | `kIlRows_86`, measured on an RTX A4000 with the real shapes ("143-dense") |
| other sm_80+ | `kIlRowsShared` |

`docs/MMVQ_IL_TABLE.md` still says "sm_75 and older: the path is off", but the source at [revision omitted] has grown per-card
tables in `kIlArch` for sm_60, 61, 70, 75 and 86 as well; trust the source. The source also has a 1-column table
(`kIl1Arch`, plain q8_1 blocks with no interleaved copy, off with `STRATA_MMVQ_IL_T1=0`), and a 12.0 card is keyed
1201 (its own table) only when it has 80 or more SMs.

**Measuring a new card.** Build `mmvq_il_parity`, run `--bench --emit-table` on an otherwise idle GPU (a few
minutes). It checks parity of every shape and R (must end with `OK`), prints a `BENCH` line per shape and token
count, and emits a paste-ready table. The emit rule: per cell, the fastest R if it takes at least 3% off the plain
kernel, else 0; shapes of one class that disagree give 0; an empty class copies its neighbour below. To try a table
without rebuilding, `STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..."`, then A/B the decode with 10 interleaved
pairs and medians.

A further sm_80-only table (`STRATA_MMVQ_IL_PF=1`) picks hoisted-load variants that issue every weight load of a
group before its dots; only Q6_K has cells, the others tie within noise.

## Why it fits the hardware and the model

At 2-8 tokens the matvec is still weight-bandwidth bound, so the goal is to read each weight once and keep enough
loads in flight. More rows per warp raises bytes in flight but costs registers (one accumulator per token per row)
and can leave SMs idle on small matrices; the balance shifts with SM count, cache sizes and the quant format's
decode cost, which is why the table is per architecture and per row class. Bitwise identity is what makes
per-card tuning safe to ship: different users' cards produce the same tokens.

## Results

| Card | Case | Plain -> interleaved |
|---|---|---|
| RTX PRO 5000 Blackwell (sm_120) | Q5_K head, 5 tokens | 899 -> 491 us |

The shared table's cells require a 3% gain on the worse of two cards. On sm_89 the Strata issue tracker (issue 3453)
saw no end-to-end decode change on a 4090 or a 4080, so the Ada gain may be microbenchmark-only.

## Tradeoffs and pitfalls

- Tables measured on one card are not portable even within a class: the 4080's 5-8-column cells changed in 10-14
  of 20 entries between runs of the same card, so no sm_89 5-8 table was shipped.
- The sm_80 table came from a CMP 170HX, not an A100; it needs re-measuring on an A100.
- Measure with nothing else on the GPU; the emit rule's 3% threshold is meant to keep noise out.
- A microbenchmark gain may not show in end-to-end decode (sm_89 case); confirm with an interleaved decode A/B.
- Strata's switches: `STRATA_MMVQ_IL=0` turns the path off, `STRATA_MMVQ_IL_WIDE=0` the 5-8-token path,
  `STRATA_MMVQ_IL_120=0` / `_89=0` / `_SM80=0` give a card the shared table, `STRATA_DEFAULTS=026` restores 0.2.6
  behaviour.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<./q6k-single-dp4a-offset-fold.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Compile the expert GEMV body separately per weight format](<./per-format-kernel-specialization.md>)
- [Typed parameter autotuning loops over kernel knobs](<../methodology/parameter-autotune-search-loop.md>)
- [Batching tests compare log-probs alone vs in a batch](<../methodology/batch-invariance-score-test.md>)
- [Quick perf regression check against per-GPU baselines](<../methodology/perf-regression-check-per-gpu-baselines.md>)

<!-- END GENERATED REFERENCES -->
