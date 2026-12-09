---
id: l1-prefetch-ahead-packed-weight-rows
name: prefetch.global.L1 of packed weight rows several iterations ahead
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: In a latency-bound batch-1 GEMV whose loop reads one packed weight row per iteration, issue
  `prefetch.global.L1` for the row PREFETCH iterations ahead, one lane per 32-byte sector, so the
  loads are in flight without holding registers or creating a dependency; in dsx's Nanbeige EXL3 2.5
  bpw M=1 kernel on RTX 5090, four rows ahead (pf4) took full-model decode from 62.05 to 65.91
  tok/s, and eight rows ahead (pf8) was no better.
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - prefetch.global.L1 PTX
  - L1 data cache
  - 32-byte sectors
  - shared-memory / L1 carveout
model_features:
  - dense decoder projections at batch 1
  - EXL3 trellis-coded weights (2.5 bpw)
models:
  - Nanbeige4.3-33B (EXL3 2.5 bpw)
bottleneck: memory bandwidth
related:
  - exl3-int8-gemv-pf4-prefetch
  - software-prefetch-next-k-step
  - littles-law-bytes-in-flight-weight-streaming
  - cp-async-weight-staging-bytes-in-flight
  - exl3-trellis-mma-decode-gemv
  - gdn-decode-persistent-prefetch
projects:
  - project: other:nanbeige
    status: opt-in
    date: 2026-10-25
    result: "RTX 5090, one 30-token coding prompt, 256 output tokens, 262,144-token context: serial
      decode 62.05 -> 65.91 tok/s; with prompt lookup width 3, 64.51 -> 68.61 tok/s; perplexity
      12.70363 -> 12.70233, mean KL 0.0018954, top-1 agreement 96.875%"
lineage:
  origin: "Original to dsx's Nanbeige branch: a Codex agent working for the project team added it
    after an ncu profile of the vendored ExLlamaV3 int8 GEMV showed 67.7% of cycles with no eligible
    warp at 38.7% DRAM throughput. The GEMV kernel itself is turboderp's ExLlamaV3."
  credit:
    - Codex agent for the project team (dsx nanbeige branch)
    - turboderp (ExLlamaV3 int8 GEMV kernel being modified)
  confidence: high
  source_urls: []
---

## What it does

A batch-1 GEMV streams weights once, so it should run at DRAM bandwidth. It runs slower when each warp has too few
loads in flight: the warp issues a row's load, waits for it, decodes and multiplies, then issues the next row's load.
ncu shows this as a high share of cycles with no eligible warp while DRAM throughput is far from peak. On the 2.5 bpw
EXL3 M=1 kernel in dsx's Nanbeige branch it was 67.70% no-eligible cycles, 0.53 eligible warps per scheduler out of
4.70 active, and 38.68% DRAM throughput (681.72 GB/s) on an RTX 5090.

The fix here is a software prefetch into L1. Each iteration, before working on row `kb`, the warp issues
`prefetch.global.L1` for row `kb + PREFETCH`. A prefetch has no destination register, so it adds no register pressure
and creates no dependency the scheduler must wait on; when the loop reaches that row, its normal loads hit in L1.

## How it works

The kernel (`gemv_int8_unit_narrow` in the vendored ExLlamaV3 `exl3_gemv_int8_kernel.cuh`) has each warp walk a pair
of adjacent packed trellis tiles down K, one row (`kb`) per iteration. The row pointer is
`bp + kb * row_stride`, where a tile row is `TWORDS` 32-bit words and the pair spans `2 * TWORDS` words.

```
auto prefetch_row = [&](int row) {
    if (row < nrows && lane < (2 * TWORDS + 7) / 8) {          // one lane per 32-byte sector of the tile pair
        const uint32_t* address = bp + (size_t)row * row_stride + lane * 8;   // 8 words = 32 bytes per lane
        asm volatile("prefetch.global.L1 [%0];" :: "l"(address));
    }
};
if constexpr (PREFETCH > 0) {
    #pragma unroll
    for (int row = 0; row < PREFETCH; row++) prefetch_row(row);   // prime the first PREFETCH rows
}
for (int kb = 0; kb < nrows; ++kb) {
    if constexpr (PREFETCH > 0) prefetch_row(kb + PREFETCH);    // stay PREFETCH rows ahead
    ... decode and dot-product row kb ...
}
```

The details that matter:

- **One lane per 32-byte sector.** L1 and L2 move data in 32-byte sectors. Only as many lanes as there are sectors in
  the tile pair issue a prefetch (`(2*TWORDS + 7) / 8` lanes), each at a 32-byte stride, so there are no redundant
  requests.
- **Bounds check.** Rows past `nrows` are not prefetched, so the tail does not touch memory past the slice.
- **Distance as a template parameter.** `PREFETCH` is a compile-time constant (4 for pf4, 8 for pf8), so the priming
  loop unrolls and the per-iteration check folds away when it is 0.
- **Selected by environment.** `DSX_NB_EXL3_EXPERIMENT=pf4` (or `pf8`) picks the instantiation at load time; it is
  wired only into the 2.5 bpw (bits2 = 5) M=1 kernel.

## Why it fits the hardware and the model

The kernel's problem was latency, not bandwidth: warps were resident but stalled. Raising occupancy was tried
separately and did not help as much (see the rejected variants below). A prefetch increases bytes in flight per warp
without spending registers, which is exactly what a register-heavy trellis decode loop cannot otherwise afford. The
model's decoder projections at batch 1 are a pure weight stream with a predictable address sequence (row by row down
K), so the prefetch distance can be fixed in advance. On a kernel that already saturates DRAM, or one that stages rows
through shared memory with `cp.async`, an L1 prefetch adds requests and buys nothing.

## Results

dsx Nanbeige branch, RTX 5090, 2026-10-25 (commits [revision omitted] and f089895).

End to end, the clean A/B: serial decode 62.05 -> 65.91 tok/s and 64.51 -> 68.61 tok/s with prompt lookup width 3
(16 of 36 proposed tokens accepted in 12 attempts), on one 30-token coding prompt with 256 output tokens and a
262,144-token allocated context. The README says this is one prompt and does not establish general throughput.
Quality on a 3,968-token WikiText prefill with 128 scored targets: perplexity 12.70363 -> 12.70233, mean KL from
baseline 0.0018954, 96.875% top-1 agreement. Kernel geometry changes the activation quantization slices, so logits
change slightly even with identical weights.

Projection-only benchmark (random EXL3 trellises, 256 MiB L2 flush before each timed call; sum of the M=1 medians over
the 2.0 / 2.5 / 3.0 bpw cases of q_o, k_v, gate_up and down):

| Variant | Sum of M=1 medians | 2.5 bpw q_o |
|---|---|---|
| baseline, carveout 0 | 0.8022 ms | 0.0471 ms |
| pf4, carveout 0 | 0.6469 ms | |
| pf8, carveout 0 | 0.6553 ms | |
| pf4, default carveout | 0.4502 ms | 0.0225 ms |
| pf8, default carveout | 0.4546 ms | 0.0266 ms |
| full-wave launch (wave) | 0.4667 ms | 0.0266 ms |
| warp-shuffle coalesced loads (shuffle) | 0.4786 ms | 0.0348 ms |

The harvest record quotes "0.8022 -> 0.4502 ms". Both numbers are in the receipts, but the 0.8022 ms baseline was run
with a shared-memory carveout of 0, which by itself costs a lot (pf4 at carveout 0 is 0.6469 ms vs 0.4502 ms at the
default). At equal carveout the prefetch gain in this benchmark is 0.8022 -> 0.6469 ms. There is no default-carveout
no-prefetch run among these receipts, so the end-to-end tok/s numbers are the better measure of the prefetch alone.
The paired ncu profile of the pf4 kernel (nb_exl3_sq5_m1_pf4) showed 54.75% no-eligible cycles and 43.08% DRAM
throughput, at a different occupancy-derived grid (680 vs 850 CTAs).

## Tradeoffs and pitfalls

- Further ahead is not better. pf8 was no faster than pf4 (0.4546 vs 0.4502 ms; 12.46 vs 11.50 ms summed over the
  2.5 bpw decoder projections). Rows fetched too early can be evicted from L1 before use; that explanation was not
  measured.
- The carveout setting dominates. A preferred shared-memory carveout of 0 or 25 made pf4 far slower; 50 and 100 were
  equal. Benchmark the prefetch at the carveout the server actually runs.
- It is wired into one kernel. The later 4 bpw deployment still sets `DSX_NB_EXL3_EXPERIMENT=pf4`, where it selects
  nothing.
- Other latency fixes tried on the same kernel lost: full-wave launch, warp-shuffle coalesced loads (passed decoder
  checks, slower, removed), fixed blocks per SM, and shared-memory carveout tuning.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)](<../gemm-gemv/exl3-int8-gemv-pf4-prefetch.md>)
- [Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV](<../gemm-gemv/software-prefetch-next-k-step.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [Persistent prefetching GDN decode kernel](<../linear-attention-ssm/gdn-decode-persistent-prefetch.md>)

<!-- END GENERATED REFERENCES -->
