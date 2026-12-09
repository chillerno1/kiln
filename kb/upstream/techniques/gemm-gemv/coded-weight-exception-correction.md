---
id: coded-weight-exception-correction
name: "Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue"
category: gemm-gemv
secondary_categories:
  - quant-weights
  - numerics
  - low-level-gpu
summary: A lossless 12-bit BF16 weight code leaves a few weights (0.007-0.05%) that do not fit its
  exponent window; patching their true BF16 values into the decoded mma A-operand registers inside
  the mainloop (TRAILER) costs ~1-5% ALU and leaves no epilogue pass, while serial epilogue loops,
  fixer warps gathering x, and folding corrections into accumulators all cost 4-11 us more at m128.
hardware:
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16 / wgmma RS A-fragment register layout
  - __shfl_sync
  - warp-uniform branches
  - shared-memory float atomics (ATOMS.CAST.SPIN CAS loop)
  - cp.async
  - L2 evict-first hint
model_features:
  - BF16 weights whose exponents cluster in an 8-value window per matrix
  - with a heavy near-zero tail
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_bf16_proj board)
bottleneck: latency/launch
related:
  - lossless-12bit-coded-bf16-gemv
  - lossless-bf16-in-gemm-large-m
  - lossless-codec-exactness-gates
  - cluster-dsmem-split-k-combine
  - bulk-async-reduce-split-k
  - in-gemm-last-cta-split-k-reduce
  - setmaxnreg-producer-consumer-register-split
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "decode-1 dense -1.0 us, verify-1 -0.6 us standalone, exact (gate 720/720); rs12 pooler m128
      exception paths: serial post-pass 35.97 / batched 30.46 / producer-warp tile 25.38 / trailer
      23.36 us (no exceptions 22.0)"
  - project: sass
    status: experimental
    date: 2026-10-23
    result: FOLD v1 +0.5 to +1.6 us on m1 (killed); fixer warps 27.07 us and epilogue gathers 33.70 us
      vs trailer ~22.9 us on pooler m128 (rejected)
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: "11-bit packets with row-indexed exact corrections: 786,432 CPU bits exact, FP32 L2 max
      2.29e-7; Q1 rotated sign codes + vector reduction standalone 1.025/1.022/1.024, kept
      full-decode only"
lineage:
  origin: "The lossless 12-bit BF16 code and its FP32 exception correction are vjeux's (okc-2026, Open
    Kernel Challenge). The in-fragment patch (TRAILER) is original to the project's Muse team:
    designed in research pass 2 (pass2-bf16-splitk.md section 3), given a shared 16-byte trailer
    format by Dev 5, built by the SASS GEMM session. vjeux's SK2 sparse-correction warps are the
    main external alternative."
  credit:
    - vjeux (Christopher Chedeau, okc-2026)
    - Akshaysanthosh (h200-kernel-lab audit)
    - Nathen Fernandes (v18 codec adaptation)
    - the project's Muse team (Dev 2, Dev 5, research agent, decode-wf agents)
    - SASS GEMM session
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

vjeux's lossless 12-bit BF16 code stores each weight as its raw low byte plus a 4-bit code into an 8-value exponent
window chosen per matrix. Weights whose exponent falls outside the window ("exceptions" or "escapes") decode to a
placeholder. To stay exact, the kernel must add x[:, k] * (w_true - w_placeholder) for each of them, or put the
true weight in before the multiply. On the board's real weights the exception rate is 0.007-0.050% for the BF16
projections (1-7x the generated weights' rate; up to ~25x for the router's lo half), for example ~4,559-4,600
exceptions in the pooler's 33.5 M weights.

Where those corrections are applied decides the kernel's fixed cost. Six placements were tried. Only one is cheap:
patching the true BF16 value into the decoded A-fragment register right before the MMA that uses it.

## How it works

**TRAILER: patch the A fragment in the mainloop.** The 12-bit format stores each 16x16 sub-tile in mma m16n8k16
A-fragment order, which is also the per-warp wgmma RS A layout. Weight (row r, col c) of a warp's 16x64 k-block sits
at a fixed register position:

```
i    = (c % 64) / 16          // which 16-col slice of the k-block
cc   = c % 16
lane = 4 * (r % 8) + (cc % 8) / 2
reg  j = (r % 16) / 8 + 2 * (cc / 8)
half = cc % 2                 // low or high bf16 of the 32-bit register
```

In research pass 2's design, prepare() builds per (w_block, split, warp) a list sorted by local k-block; each entry
is {kb, lane, i*4 + j, half, true bf16} (32 + 16 bits). Lane L holds entries L and L+32 (four registers), with an
overflow flag for the rare warp above 64. In the mainloop, after `decode_kblock(kb)` and before the MMA, a
warp-uniform `while (next.kb == kb)` patches one half of one register with a 16-way unrolled select (~48
instructions per exception), then `shfl`s the next entry in. The check costs 2 instructions per k-block, ~340
instructions per warp per CTA in total, 1-5% of the decode ALU work.

The version actually built uses Dev 5's shared format: up to 3 exceptions per step patched into the decoded A
fragments from a 16-byte trailer appended to each step's weight block (step 1,552 B); overflow goes to the old slot
list and its epilogue fold, which runs only if there is overflow.

**Alternatives that were measured and lost:**

- *v10 one thread per exception entry, looping over tokens* (epilogue, shared-memory atomics): adjacent threads hit
  the same address, and same-address smem atomics serialize. Router m32 went 13.7 -> 64.9 us.
- *v10b (entry, token) pairs*: exception lists per (K range, rowtile) built in prepare(); adjacent tokens of one
  entry go to adjacent threads, so atomics hit different addresses. Fixed the regression (pod 1.140x); superseded
  by TRAILER.
- *Serial epilogue loop in rs12* (Dev 5, split 4, m128): SASS showed each iteration waiting on two dependent loads
  (the record, then x[tok, col]) and a shared-memory float atomic compiled to an `ATOMS.CAST.SPIN` CAS retry loop,
  not unrolled; 4,559 exceptions over 128 groups means ~26 serial iterations worst case (real weights up to 3.6x
  more). 8-14 us of an 18 us epilogue. Research pass 2's fix list for the same epilogue, besides the register patch:
  unroll the 4-slice reduce so its loads are in flight together; keep each CTA's own 32-row slice in shared memory
  (-25% partial traffic); use a lighter CUTLASS-style release for the counter; fall back to a separate reduce kernel
  chained by PDL (~2.7-3.1 us); give o (K = 1024) no split-K, with 64-row CTAs and K split across two warpgroups; use
  a 2-CTA DSMEM reduce (~1.3 us) only for split-2 shapes. Predicted epilogue ~2-2.5 us and pooler m128 ~19.6 us vs
  cuBLASLt 23.46 us (a plan, not a measurement).
- *FOLD v1*: each warp scans its rowtile's exception slots serially and adds x * dw into its accumulators before its
  stream. *FOLD v2*: lane i loads slot i, a ballot picks this warp's entries, and lanes that hold the row pull (col,
  w_true, w_placeholder) by shuffle and add their tokens' terms. *FUSE* (tried alongside): the writer / cluster push
  sums the KW partials so there is no reduce pass; measured ~neutral.
- *Fixer warps (XFIX)*: two idle producer-warpgroup warps gather x[tok][col] for the CTA's exceptions during the
  mainloop (4 loads in flight, 40 registers; or cp.async 16 per round).
- *Owner-warpgroup epilogue gather (EPIX)* with 64 loads in flight, and the same with weights marked L2
  evict-first (WEF) to rule out x being evicted.
- *Escape-free repack (PACKSIM)*: carry a per-64-K-chunk exponent base in the stream so nothing escapes. Simulated on
  the judge weights before building, with a kill line of more than 10% of the escape counts (qkv 2,621, pooler
  4,551) remaining.
- *SK2 sparse-correction warps (vjeux, external)*: producer, tensor-core consumer and dedicated sparse
  FP32-correction warps over a TMA ring, with QKV rows reordered in groups of four to balance exceptions per warp;
  no cross-CTA reduction. Akshaysanthosh's adaptation of Nathen Fernandes' v18 stores the low bytes as 2 x 16 B per
  32 weights plus a 4-bit code, read with three LDG.128, and keeps per-warp escape lists (r, c, lane, value, xor7) of
  at most 6 per stream group; ncu on pooler m1 showed DRAM at 73.8%, 58 registers and 77.6% of stalls on the L1TEX
  scoreboard. Predicated exception repair and an arithmetic decoder were within noise.

## Why it fits the hardware and the model

Exceptions are rare and scattered, so any pass that visits them after the mainloop turns into a chain of dependent,
uncoalesced loads: one record, then one x element per token, each a separate 32 B sector. At m128 that is ~36
exceptions per 32-row group and ~590 K scattered sectors over the grid. Inside the mainloop, the weight is already
in a register in a known position and x is never touched, so the patch is a few ALU instructions on data already
present. Its cost is on the MMA's critical path, though: in rs12 the taken patch costs ~1.3 us (zero-count trailer
17.79 vs 17.50 us).

The model property behind PACKSIM's failure: escapes are not chunk-level exponent shifts but individual near-zero
weights in a heavy left tail of the exponent distribution, so no per-chunk base removes them.

## Results

| placement | conditions | result |
|---|---|---|
| v10 one thread per entry | H200 pod, router m32 | 13.7 -> 64.9 us (regression) |
| v10b (entry, token) pairs | H200 pod | regression fixed; pod 1.140x |
| rs12 exception paths, pooler m128 full kernel | H200, ledger row | serial post-pass 35.97, batched post-pass 30.46, producer-warp correction tile 25.38, 16 B trailer 23.36 us; no exceptions 22.0 us |
| rs12c (CL2 variant) exception paths, pooler m128 | H200 ([revision omitted]) | serial epilogue 32.64; fixer warps 27.07 (LDG) / 27.23 (cp.async); fixers idle 21.54 (no-exception floor); epilogue gather 33.70; + evict-first 32.86; trailer ~22.9 us |
| FOLD v1 | H200, gemv12 m1-m32 | +0.5 to +1.6 us on m1, router m32 +3.4 us: killed |
| FOLD v2 | same | mixed (pooler m1 -0.9, router m32 +2.8 us): kept only for overflow tests |
| TRAILER + PUSH in gemv12 | H200, m1/m8/m16/m32 | coded-shape deltas qkv m8 -0.64, unpooler m8 -0.42, qkv m16 -0.5, pooler m1 -0.39, qkv m1 -0.25, router m32 -1.15 us; judge-like five-layer gate +0.21%, under the 1% bar |
| TRAILER ported to decode-layer gemv12 ([revision omitted]) | H200 decode_layer | m1 qkv 12.77 -> 12.49, pooler 17.58 -> 17.17, unpooler 6.78 -> 6.48 us; decode-1 dense -1.0 us, verify-1 -0.6 us; exact, gate 720/720, nearby 0 failures |
| PACKSIM escape-free repack | offline simulation, judge weights (seed 1234) | best scheme still leaves 44.6% (qkv) / 45.2% (pooler) of escapes vs a 10% kill line: rejected |
| SK2 correction warps (vjeux / Akshaysanthosh, external) | H200, batch 32 | QKV 11.70 -> 10.79 us, pooler 16.15 -> 14.77; O32 worse 5.76 -> 6.08; check 1.5349 vs 1.5207 |

**Decode-layer correction layouts (Muse hj, Nov 2-4, 2026).** alygg's cg_vec form (lossless Q1 vector reduction with rotated sign codes) cut 648 to 624 instructions and ran 1.025/1.022/1.024 cold standalone; it was kept for full decode only, because the sliding extension lost (d1 .9985, Screen .9786). Storing escape deltas directly in the correction table was flat (full12 1.0001). Giving each output row its own escape lane group saved .048-.280 us on U1 but lost .064-.200 us on QKV (broad full12 .999137). Issuing two escape loads ahead was mixed (-.120..+.312 us). Cutting correction helpers serializes the corrections: 2 or 1 instead of 4 helpers at T16/T32 lost 1.6%/6.8%.

## Tradeoffs and pitfalls

- The trailer's per-step broadcast LDS and branch sit on the S=2 ring's step latency: "stream done" moved 0.6-1.2 us
  later on long shapes (pooler m16 15.10 -> 16.29 us, qkv m16 9.73 -> 10.40), cancelling much of the epilogue fold it
  removed on the gemv12 board. It wins where the epilogue fold was large (real weights, m128).
- Real checkpoints have 1-7x the exceptions of generated weights; an epilogue fold that looks fine on generated
  weights grows on real ones, while the trailer absorbs them at ~zero extra cost. Test exactness with injected
  densities (0.05% and 0.2% per rowtile).
- Off-mainloop gathers lost by 4-11 us and the exact cause was never resolved; evict-first on weights ruled out L2
  eviction of x.
- Same-address shared-memory atomics serialize badly; never map one exception to one thread looping over tokens.
- Don't copy CUTLASS stream-K or 2.x serial split-K for the combine at these shapes: every tile goes stream-K, the
  fixup is a serial chain and each launch needs a memset node. DeepGEMM never splits K, so it re-reads x per tile
  (23.9 us on pooler m128). Partials at m128 are ~8.4 MB, an L2 round trip of 1.1-1.8 us at 7.9 TB/s. Dev 2's TMA
  reduce-add last-arriver loop did 16 serial L2 round trips with the 4 splits contending for one 64 KB tile.
- Escape protocol width is load-bearing: cutting NESC from 4 to 2 cost +0.5%, to 1 cost +2.4%.
- External codec negatives (Akshaysanthosh's audit of vjeux-family variants): an 8-aligned window cut PRMTs 24 -> 16
  but raised exceptions 4.6 k -> 74 k (0.70x); a compacted 11.35-bit three-plane format ran 0.27-0.33x; a Triton
  8+4-bit codec 0.07-0.64x; 13-bit was slower. bra1nDump's lossless packing ran ~41 us vs 19-20 us uncompressed:
  "Reduced weight bytes alone are not a speedup."
- Correctness checks used for the trailer: round trip exact (bf16_trailer_test.py); router error with trailer
  2.58e-6 equal to base, trailer zeroed 4.5e-5 (proves the patch is live).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<./lossless-12bit-coded-bf16-gemv.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<./lossless-bf16-in-gemm-large-m.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [Split-K combine on chip across a thread-block cluster via DSMEM](<./cluster-dsmem-split-k-combine.md>)
- [Split-K combine via cp.reduce.async.bulk add.f32 into an L2 workspace](<./bulk-async-reduce-split-k.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<./in-gemm-last-cta-split-k-reduce.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)

<!-- END GENERATED REFERENCES -->
