---
id: softmax-denominator-accumulation
name: "Softmax denominator accumulation: FP32 sums vs tensor-core row sums"
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: "Decide how the softmax row sum l is computed in FP8-P attention: FP32 FADDs over unrounded
  P (what FA3 does, with a shortened lane-ownership reduction tree), or tensor-core row sums from
  the E4M3-rounded P via a ones tile (m64n8k32) or 8 ones rows appended to V^T (m64n72k32); the
  tensor-core sums are cheaper but bias the denominator on adversarial inputs, and denominator-free
  schemes priced out."
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma RS mode (A from registers)
  - wgmma N = 72 (any multiple of 8)
  - FP8 E4M3 wgmma
  - warp shuffle reduction trees
model_features:
  - head dim 64
  - FP8 E4M3 P for the PV wgmma
  - QK-norm bounded logits
  - ~80K-key full-attention verify
models:
  - Muse Spark challenge model
bottleneck: compute
related:
  - fp8-softmax-probabilities-for-pv-mma
  - lazy-online-softmax-rescaling
  - packed-f16x2-softmax-exponentials
  - match-reference-rounding-points
  - split-kv-multi-query-verify-attention
  - verify-attention-negative-results
  - fp8-v-transpose-for-pv-wgmma
  - fp8-wgmma-attention-sm90
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "H200: B1 verify denominator tree +1.96% local; FA_TCSUM v32 full 252.5 -> 246.5 us (-2.7%)
      but v16 full only -0.8%, parked; n72 rounded denominator failed rel L2 0.05175 > 0.03 on an
      adversarial fixture; removing the ones rows for FP32 sums in the vjeux base lost 0.981 /
      0.974"
lineage:
  origin: FP32 sums of unrounded P are FlashAttention-3's practice (sgl-attn hopper/softmax.h). Ones
    rows appended to V^T in the PV wgmma came independently from vjeux (okc-2026) and lee101
    (openkernels). FA_TCSUM (a separate ones-tile wgmma), the denominator ownership tree, the
    adversarial rounded-mass fixture and the denominator-free bounds are original to the project's
    Muse team (Dev 3, Dev 4, Codex agents).
  credit:
    - Dao-AILab (FA3 softmax)
    - vjeux / Christopher Chedeau (ones rows, okc-2026)
    - lee101 (openkernels)
    - Muse team Dev 3 (FA_TCSUM)
    - Muse team Dev 4 (FA_F32EXP)
    - Muse Codex agents (ownership tree, fixtures, bound accounting)
    - Muse swarm agents (native64 PV attempt)
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention.git
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Attention needs O / l, where l is the row sum of the softmax probabilities. In FP8 attention P is computed in FP32
by the exponentials, rounded to E4M3 and fed to the PV wgmma, so there are two choices of what to sum and how:

1. **FP32 sum of unrounded P** (FA3): FADDs over the FP32 probabilities a lane owns, then a reduction across the
   lanes of a row. Accurate, matches the reference, but costs ~32 FADDs plus shuffles per warp-stage in an
   issue-bound loop.
2. **Tensor-core sum of rounded P**: let an MMA sum the E4M3 P against ones. Nearly free in issue slots, but the sum
   is of the rounded P, which the numerator also used, so it is self-consistent yet biased relative to the FP32
   reference.

A third family tries to avoid the denominator in the main loop altogether. All three were tried on the Muse H200
verify attention.

## How it works

**FP32 sums with a shorter tree (Codex, b1-verify-denominator-tree).** A SASS def-use audit of the verify kernel
found each row's denominator built from 17 leaves (16 probabilities plus the alpha term) with FADD depth 9. The
batch-1 variant reassigns which lanes own and reduce the FP32 denominators so the chain on the critical path is
shorter. The audit itself cautions that a balanced 16-leaf tree has depth 4 but the last produced leaf already has
only 2 FADD edges to the recurrence, so shorter graph depth alone does not prove a shorter exposed tail.

**FA_TCSUM (Dev 3).** One extra RS wgmma m64n8k32 per k32 slice: A = the same E4M3 P registers that PV uses,
B = a constant all-ones tile in shared memory. The m64n8 accumulator gives each thread its two rows' complete sums,
with no quad shuffles. It removes the 32 row-sum FADDs and 4 post-loop SHFL/FADDs and adds 2 wgmma + 4 FMUL (the
sums are rescaled with O): about -29 instructions per warp-stage of ~331.

**Ones rows in V^T (vjeux, lee101).** Append 8 rows of E4M3 1.0 to the 64-row V^T tile and run PV as
`wgmma m64n72k32.f32.e4m3.e4m3`. N = 72 is a legal wgmma N, and accumulator columns 64-71 hold sum(P_e4m3) per row.
No separate MMA, no FADDs. In v298 these sums live in the PV accumulator (`lacc`) and are rescaled with O on an
offset move.

**Denominator-free schemes (Codex, rejected before build).** (a) Guarded traversal: skip denominator accumulation
when a bound holds (272 * N) and re-traverse fully otherwise. (b) Producer final-reference normalization: normalize
partials to a ceil(m) reference when the producer finishes. (c) RMS denominator folding with guarded direct algebra
or power-of-two scaling.

## Why it fits the hardware and the model

The verify loop is issue-bound with the SFU co-binding, so removing FADDs looks like a direct win. FA_TCSUM showed
why it is not: its removed FADDs most likely issued in slots the softmax would have left idle while waiting on the
SFU (MUFU.EX2 takes 8 SFU cycles per warp instruction, 34 per stage), so they had an effective slope of only
0.1-0.3 against 0.5-0.7 for instructions on the exponential's dependency chain. Instructions in the shadow of an
SFU-throughput chain are nearly free.

The rounding bias matters because of E4M3's coarse grid. Many small probabilities that round the same direction
shift the sum while the numerator, weighted by V, may not shift with it.

## Results

| Variant | Conditions | Result |
|---|---|---|
| B1 verify denominator ownership tree (Codex) | H200 batch-1 verify, paired same-entry timing | +1.96% local; the combined B1 package scored 2.3669, below the best 2.4806 |
| FA_TCSUM (091a9e2 on top of [revision omitted]) | H200 judge_like, two rounds | SASS -29 as predicted; v32 full 252.5 / 254.1 -> 246.5 / 246.4 us (-2.7%), v16 full 125.6 / 126.1 -> 124.6 / 125.2 (-0.8%), v1 full -1.1%; score +0.7%; under the 2% kill line, parked off by default; route-margin gate unchanged (0.0156 / 0.0132) |
| ones rows in V^T (vjeux / lee101) | H200 v32f | 302 -> 294 us (their measurement); lee101 FP8 PV v32f 240 -> 227 us; present in our vjeux-derived decode_layer submission |
| n72 rounded denominator (Codex, de67c1e) | ctx504 rounded_mass fixture | rel L2 0.05175 > bound 0.03: killed. 66 historical TCSUM checks had not covered this case |
| B32 tensor row sum (Codex, rapid-restart-20261026-dev2/b32-tensor-row-sum) | H200 batch-32 verify, 48 balanced paired timings | factor 0.9875: 1.26% slower; rejected |
| FP32 denominator / native64 PV (swarm attempt004452) | vjeux base, remove the 8 ones columns | B32 / B16 0.981 / 0.974; compact 4,096-byte V^T 0.978 / 0.980 |
| RMS denominator folding (0414, 1104) | whole call | failed timing despite fewer reciprocals |
| guarded traversal / producer reference | CPU pricing | rejected before build |

## Tradeoffs and pitfalls

- **Build an adversarial fixture for rounded sums.** The `ctx504 rounded_mass` fixture has 496 low-weight keys
  with zero V whose nominal P of 135 encodes to E4M3 128: the denominator shrinks while the numerator does not move.
  66 earlier correctness checks passed FA_TCSUM because none had many small probabilities rounding the same way.
- **Self-consistent is not reference-consistent.** Summing the same rounded P as the numerator keeps O / l well
  behaved, and vjeux's kernel passed the scored judge tolerance with it, but it differs from FA3's FP32 sum of
  unrounded P. Under a stock-matching rule (serving) the FP32 sum is required. The FA_TCSUM prediction kept it out of
  stock mode unless the route-margin gate held.
- **Once a base uses ones rows, removing them costs.** In the vjeux base the FP32 scalar reductions outweighed the
  smaller PV (0.981 / 0.974).
- **The guarded-traversal bound is impractical at long context.** It needs numerator RMS of about 27.52 * N at
  delta 1/2048, about 2.2 million at N = 80,000, and one cancellation-heavy row sends all eight CTAs through a
  second full traversal.
- **Dead flags give false negatives.** The "FA_F32SUM has no effect on routing" result was a no-op build (its
  `#ifdef`s were removed in 0509d6f); FP32 sums were properly tested only with FA_F32EXP.
- A def-use depth count does not give cycles: instruction order is not readiness, and the audit drew no timing
  conclusion from depth alone.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention.git>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [Lazy online-softmax rescaling with a stale max](<./lazy-online-softmax-rescaling.md>)
- [Packed ex2.approx.f16x2 softmax exponentials](<./packed-f16x2-softmax-exponentials.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<../attention-kernels/verify-attention-negative-results.md>)
- [FP8 V transpose for the PV wgmma](<../attention-kernels/fp8-v-transpose-for-pv-wgmma.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)

<!-- END GENERATED REFERENCES -->
