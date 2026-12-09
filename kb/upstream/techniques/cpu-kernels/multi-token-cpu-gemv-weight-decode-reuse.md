---
id: multi-token-cpu-gemv-weight-decode-reuse
name: Multi-token CPU expert GEMV reusing each weight decode across tokens
category: cpu-kernels
secondary_categories:
  - prefill-batching
  - speculative
summary: "When a CPU expert has several tokens (prefill CPU share, speculative verify windows),
  decode each trellis tile once and dot it with every token's activations: dsx keeps the decoded
  products in registers for up to 8 tokens with 2N accumulator chains, and qfnx switches at 3+ rows
  to decoding a 128-input group into a 4 KB L1 buffer and running rows in 3x4 register blocks, so an
  8-token call costs about 2.7x one token instead of 8x."
hardware:
  - i7-12700K AVX2 + AVX-VNNI + 128 GB DDR4 (the test machine, dsx RAM-call cost ratios)
  - i7-13700 (DDR5; dsx per-tile clocks and qfnx many-row numbers)
hardware_features:
  - AVX-VNNI vpdpbusd (5-clock latency, 2 per clock on ports 0/1)
  - vpmullw
  - vpblendw
  - 16 ymm registers
  - L1/L2-resident decode buffers
model_features:
  - T16 trellis experts (16x16 tiles, state x 0x3A2F)
  - "MoE: DeepSeek-V4.1 384 experts top-6 (gate/up 2304 x 5120, down 5120 x 2304);
    Qwen3.8-Flash-Next 512 experts top-10"
  - speculative verify windows of 2-16 tokens
  - prefill chunks where host-resident experts see only a few tokens
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - t16-trellis-avx-vnni-fused-decode-gemv
  - prefill-cpu-share-few-token-experts
  - barrier-free-small-cpu-expert-schedule
  - phased-fork-join-cpu-moe-atomics-free-merge
  - cpu-trellis-decode-port-limit-analysis
  - unique-expert-dedup-token-grouping
  - avx2-exact-vpdpbusd-emulation-t16
  - taller-tiles-amortize-activation-reads
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: "6-expert calls from RAM, 14 threads, ms new vs per-token: 2 tokens 1.24 vs 2.08, 4: 1.75 vs
      4.15, 8: 2.79 vs 8.25, 16: 5.55 vs 16.5; 1 token unchanged (1.052 vs 1.048 ms). i7-13700 one
      P-core: 12.9 clocks per tile per token at 8 tokens vs 43.8 at 1"
  - project: qfnx
    status: default
    date: 2026-12-09
    result: "1.7-1.9x per expert at 8.5-64 rows (8 threads: 32 rows 474 -> 241 us), bit-identical; ~7 us
      per row vs ~4.1 us floor; activation prep 760 -> 89 ns per group; 78% of the measured 9.85
      dots/ns peak"
lineage:
  origin: Original to the project's projects. dsx's gemv_multi was built by the DSX Dev 4 agent
    session on a task from DSX Dev 1 (2026-10-22/23); qfnx's L1-buffer many-row kernel was built by
    the qfnx CPU-kernel agent in December 2026, on top of qfnx's port of dsx's T16 CPU kernel.
    Reusing a decoded weight across a batch is the general reason batched GEMM beats repeated GEMV;
    no outside source is cited for these kernels.
  credit:
    - the project team / dsx (DSX Dev 4 agent)
    - the project team / qfnx agent swarm (CPU kernel agent)
  confidence: high
  source_urls: []
---

## What it does

A hybrid MoE engine calls its CPU experts with more than one token in two situations: during prefill, when the
CPU takes host-resident experts that only a few tokens of a chunk route to, and during speculative verify, when a
window of 2-16 draft tokens goes through the target model at once. Looping a single-token kernel over those tokens
decodes every weight again for each token. For trellis-coded weights (T16), decode is most of the work: shifting out
16-bit windows, multiplying by the codebook constant, and arranging the product bytes. Only the final `vpdpbusd`
against the activations is token-specific.

A multi-token kernel decodes each tile once and applies it to all tokens. Results stay bit-identical to the
per-token kernel, so speculative verify and prefill give the same numbers as one-token decode.

## How it works

**dsx `t16k::gemv_multi` (commit [revision omitted]).** A 16x16 T16 tile is decoded as in the single-token kernel (column views
from byte-aligned loads, shifts, `vpblendw` to pack two windows per 32-bit lane, `vpmullw` by 0x3A2F). Each token
then adds one `vpdpbusd` per product against its broadcast pair words `[q q q' q']`. Two layouts, chosen by token
count and K:

| Chunk | K 1.5 / 2 | K 2.5 | Structure |
|---|---|---|---|
| small | up to 4 tokens | up to 2 tokens | both halves of a tile at once: 2N accumulator chains (fewer chains would be bound by vpdpbusd's 5-clock latency) |
| large | 5-8 tokens | 3-8 tokens | a 256-input group's 16 tiles run one half at a time: N accumulators, two views and the shift temporaries fit in 16 ymm registers without spills |

Calls with more than 8 tokens are split into chunks of up to 8. One token stays on the single-token `gemv`.
`forward_t16` passes all of an expert's tokens to gate/up (4 tile columns per unit) and down (128 outputs per unit),
and adds each token's outputs in the same expert order as before, so the MoE output does not change bit for bit.
`gemv_multi_groups` takes a group range and adds to partial sums, which the barrier-free schedule uses.

The prefill planner's cost model reads the measured ratios directly: relative to one token, a call costs 1.18x at
2 tokens, 1.67x at 4, 2.66x at 8 and 5.29x at 16 (cpubench t16, 14 threads, the test machine). That table decides how many
few-token experts the CPU should take in a prefill chunk.

**qfnx many-row kernel.** qfnx's T16 CPU kernel (a port of dsx's design for Qwen3.8-Flash-Next) has two column
paths:

- `Batched`, below `QFNX_CPU_MANY_MIN` rows (default 3): decode in registers once per pass of at most 8 rows, like
  dsx.
- `Many`, at 3 rows or more: for each 128-input group of a tile column, decode the 8 tiles once into a 4 KB buffer
  (16 decoded registers per tile, which stays in L1), then dot every row against it, 64 rows per pass, in register
  blocks of 3 rows x 4 column pairs = 12 independent accumulator chains, with the activations as memory operands.
  Running f32 sums live in the caller's output buffer in lane-interleaved order until the column is done, so any
  number of rows works.

The same change vectorized the activation prep (f16 scale load, Hadamard, int8 quantize in `vecops.rs`),
bit-identical to the scalar version.

## Why it fits the hardware and the model

On an Alder Lake/Raptor Lake P-core, `vpmullw` and `vpdpbusd` share ports 0 and 1. For one token, decode uops and
the dot compete for the same ports and the kernel needs ~44 clocks per tile. Adding tokens adds only `vpdpbusd`s
(16 per tile per token at 2 per clock = 8 clocks), so the per-token cost approaches that floor: 12.9 clocks per tile
per token at 8 tokens, within ~5% of the port 0/1 bound. Memory traffic does not grow with tokens at all, since the
weights are read once.

The win depends on decode being expensive. For a plain int8 or Q8_0 expert the weight bytes, not the decode,
dominate, and the token loop matters less. The accumulator-chain count matters because `vpdpbusd` has a 5-clock
latency: with too few independent chains the kernel stalls even with spare ports, and with too many it spills.

## Results

dsx, i7-13700, one P-core, L2-resident 5120 x 256 slice, clocks per 16x16 tile per token at K 1.5 / 2 / 2.5:

| Tokens | Clocks per tile per token |
|---:|---|
| 1 | 43.8 / 46.7 / 53.1 (unchanged) |
| 2 | 23.7 / 24.8 / 28.7 |
| 4 | 17.7 / 18.5 / 19.7 |
| 8 and 16 | 12.9 / 13.2 / 14.0 |

perf: IPC 4.1-4.7, ports 0/1 80-90% busy, at most 0.14 stores per clock (no spills).

dsx, 6-expert calls from RAM with all tokens routed to each expert, ms per call, new vs per-token (T16 1.5/2):

| Tokens | 1 thread | 14 threads |
|---:|---:|---:|
| 2 | 8.8 vs 15.8 | 1.24 vs 2.08 |
| 4 | 13.3 vs 31.5 | 1.75 vs 4.15 |
| 8 | | 2.79 vs 8.25 |
| 16 | 39.9 vs 126 | 5.55 vs 16.5 |

Single-token decode, 4 interleaved rounds at 14 threads: 1.052 vs 1.048 ms (T16 1.5/2) and 1.142 vs 1.146 ms
(T16 2/2.5), within noise. In the prefill CPU share this made each CPU expert 1.8x (2 tokens) to 2.4x (4 tokens)
cheaper.

qfnx, i7-13700, 58 experts, us per expert, before -> after (bit-identical output hash at every row count):

| Rows per expert | 8 threads | SMT 14 threads |
|---:|---:|---:|
| 1 | 44 -> 40 | |
| 2 | 58 -> 42 | |
| 8.5 | 147 -> 86 | 138 -> 83 |
| 16 | 240 -> 134 | 235 -> 123 |
| 32 | 474 -> 241 | 451 -> 224 |
| 64 | 932 -> 497 | 891 -> 459 |

That is about 7 us per row on 8 threads against a ~4.1 us floor: T16 weights are 9-bit byte sums (up to 510), so an
exact integer dot needs 2 int8 multiply-adds per weight and one `vpdpbusd` covers 16 weights. The kernel ran at 7.8
dots per ns per core, 78% of the measured peak of 9.85; it missed the agent's ~2 us-per-row target. Activation prep
went from 760 to 89 ns per group (phases 1, 3 and 5 from ~6 us to ~1 us per row at 32 rows); the remaining prep cost
is the SwiGLU exp, kept for bit-identity. rel_l2 against the f32 reference stayed at 0.01302.

## Tradeoffs and pitfalls

- One layout for all token counts lost up to 50% at some counts in dsx; the layout has to be chosen per (K, token
  count) so the accumulators fit the 16 ymm registers.
- In qfnx, a hand-written asm inner loop, software prefetch and other task sizes did not help the many-row kernel.
- Bit-exactness against the one-token kernel must be tested over every K, full and partial column ranges and odd
  token counts (dsx: 1-17 tokens; MoE windows of 16, 7 and 5 tokens). Otherwise speculative decoding output depends
  on how drafts were batched.
- The int8 activations make the CPU tier numerically slightly different from GPU tiers in qfnx, so speculative
  output equals plain greedy only with static placement (`adapt_swaps=0`); with adaptive swaps an expert can change
  tier between runs.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<./t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [Phased fork/join CPU MoE executor with atomics-free weighted merge](<./phased-fork-join-cpu-moe-atomics-free-merge.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<./cpu-trellis-decode-port-limit-analysis.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [AVX2 (no VNNI) T16 GEMV: exact byte-pair sums and compact tile views](<./avx2-exact-vpdpbusd-emulation-t16.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<../gemm-gemv/taller-tiles-amortize-activation-reads.md>)

<!-- END GENERATED REFERENCES -->
