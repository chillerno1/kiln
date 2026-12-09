---
id: gdn-two-pass-prep-scan-prefill
name: "Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns"
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
summary: Compute every chunk's state-independent WY terms in a fully parallel prep kernel, then run
  a sequential scan kernel that only applies the state, with a head's value columns split across as
  many blocks as still get one SM each.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
hardware_features:
  - mma.sync bf16 tensor cores (ldmatrix fragments)
  - cp.async
  - SM count (split sizing)
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - 16 key heads, 32 (9B) or 48 (27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gdn-chunked-wy-tensor-core-prefill
  - gdn-scan-input-prefetch-smem-cut
  - gdn-token-walk-recurrent-prefill
  - gdn-tcgen05-tmem-scan-roadmap
  - gdn-mixed-step-row-split
  - varlen-block-sequence-lookup-prefix-sum
  - launch-bounds-register-cap-occupancy
  - gdn-gated-rmsnorm-half-warp
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: RTX 5090, a 4,096-token chunk of Qwen3.5-9B's recurrence 1.41 -> 0.65 ms; 64k first token
      7.6 -> 7.4 s; long-prompt accuracy 287/288 picks agree with Transformers
lineage:
  origin: flash-linear-attention (FLA) computes the chunked gated delta rule in two kernels (w/u
    first, then chunk_delta_h over chunks, with the value dimension split BV 32/64); the chunked WY
    form is from Yang et al., 'Parallelizing Linear Transformers with the Delta Rule over Sequence
    Length'
  credit:
    - fla-org / FLA authors (Songlin Yang, Yu Zhang and contributors)
    - Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim (WY delta-rule paper)
    - project contributors (pocket-engine split rule)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.06484
    - https://github.com/fla-org/flash-linear-attention
---

## What it does

Chunked prefill of a Gated DeltaNet layer has two kinds of work. Most of it is local to a chunk (normalizing q and
k, the decay, the triangular solve that produces the WY form, the intra-chunk attention matrix) and does not depend
on the recurrent state. A small part (applying the incoming state, emitting outputs and producing the next state) is
sequential across chunks. pocket-engine's first chunked kernel did both in one block per (sequence, head) that
walked every chunk, so a single long prompt occupied only 32 (9B) or 48 (27B) blocks on a 170-SM RTX 5090 or a
148-SM B200.

The two-pass form moves the chunk-local work into `gdn_prep`, which runs one block per (chunk, head) for all chunks
at once, fully parallel. `gdn_scan` then walks the chunks with only the state-dependent products, and because every
one of those products is separable by value column, up to four blocks can share a head without repeating work.

## How it works

Within a chunk of C tokens (pocket-engine uses `GC = 32`), with `A` the strictly lower-triangular `beta K K^T`
decay-weighted matrix and `T = (I + A)^-1`, the chunk's state delta is

```
D = T beta (V - exp(G) K S0)
  = U - W S0,   where U = T (beta V),  W = T (beta exp(G) K)
```

`U` and `W` depend only on the chunk's own tokens. So:

- **gdn_prep**, one block per (chunk, head), all chunks at once: cumulative log decay `G` (one value per lane for
  GC = 32), `U`, `W`, `P = tril(qscale Q K^T * Gamma)`, and q's and k's inverse norms, via one forward substitution.
  Inputs are loaded a warp per token (warp w takes tokens w, w+8, w+16, w+24), four dimensions per lane, all loads
  issued before the reductions. Results go to per-token scratch rows `[token][Hv][...]`.
- **gdn_scan<NS>**, one block per (sequence, head, value-column share), walking the chunks:
  `D = U - W S0`; `O = exp(G) qscale Q S0 + P D`; `S = exp(G_last) S0 + Kw^T D` with `Kw = K exp(G_last - G)`. It
  reads q and k from the conv output and applies the inverse norms. Warp w keeps state rows 16w..16w+15 of its
  columns in registers as mma accumulators, with a BF16 copy in shared memory for the products that read the state
  as an operand. Outputs go out unnormalized; `gdn_norm` applies the gated RMSNorm afterwards.
- **Split.** `gdn_scan1`, `gdn_scan2`, `gdn_scan4` take 128, 64 or 32 value columns each. Since `D`, `O` and the
  state update are all column-separable, NS blocks split a head with no extra math, only extra input loads (each
  share reloads the chunk's U/W/P/Q/K).

**Choosing NS (`gdn_split`, cfcc143).** Two blocks on one SM take about as long as one block doing both shares, and
each extra share reloads the chunk inputs, so splitting beyond one block per SM only adds traffic. The rule takes
the largest NS in {4, 2} with `sequences x heads x NS <= SMs`; if none fits, the largest whose blocks are all
resident at once given shared memory; else 1 (2 on ROCm, where a whole state's columns need more than gfx942's 64 KB
of LDS). A per-GPU tuning table (`pocket-engine tune`, 8ec173d) can override it per head count and sequence count.
The earlier rule took the most shares whose blocks were all resident, which for 27B's 48 heads picked 192 blocks of
`gdn_scan4`, two per SM.

## Why it fits the hardware and the model

The scan is inherently sequential across chunks, so its wall time is (number of chunks) x (time per chunk). Moving
the triangular solve and the Q K^T work out of that loop shortens each step, and splitting columns multiplies the
number of SMs working on the serial path. Qwen3.5-9B has 32 value heads and Qwen3.8-27B 48, so one long prompt
offers 32-48 independent heads: with NS = 4 that is 128-192 blocks, enough to cover a 5090 or B200, but only if each
gets its own SM. On H100 and B200 (`__CUDA_ARCH__ < 1200`) two blocks of scan2/scan4 fit an SM's shared memory and,
at 128 registers per thread, its register file (`GDN_SCAN_BLOCKS 2`); on sm_120 only one does.

## Results

| Change | Conditions | Before -> after |
|---|---|---|
| Two-pass prep + scan ([revision omitted]) | RTX 5090, Qwen3.5-9B, one 4,096-token chunk | 1.41 -> 0.65 ms |
| same | RTX 5090, 9B, 64k-token prompt, time to first token | 7.6 -> 7.4 s; 287/288 picks agree with Transformers |
| One-SM-per-block split rule (cfcc143) | B200, one 48-head layer, 65,536 tokens | 5.76 ms (scan4) -> 3.83 ms (scan2) |
| same | B200, 27B, 64k first token | 4.07 -> 3.97 s; 9B unchanged at 1.33-1.36 s |
| Split 2 vs split 4, mid-session during the prefetch work (2026-10-13) | RTX 5090, 48 heads, 4,096 tokens | ~950 -> 616 us with split 2 (FlashInfer: ~600 us); split 4 slower because 192 blocks exceed 170 SMs |

Bench of the scan alone (bench-gdn --chunk, min of 5, 2026-10-15). "New" here combines cfcc143's split rule with
1389bf2 (one barrier per chunk and a 128-register cap, two blocks per SM on sm_90/sm_100), measured against HEAD
1aeeda3:

| GPU | heads x tokens | old scan4 | new scan4 | new scan2 |
|---|---|---:|---:|---:|
| H100 | 32 x 4,096 | 217 us | 202 | 259 |
| H100 | 48 x 4,096 | 429 | 321 | 265 |
| H100 | 48 x 16,384 | 1,668 | 1,234 | 1,016 |
| B200 | 32 x 65,536 | 2,930 | 2,806 | 3,841 |
| B200 | 48 x 65,536 | 5,760 | 4,660 | 3,826 |

32-head 9B still prefers scan4 (128 blocks fit one per SM); 48-head 27B prefers scan2.

Remaining gap: on B200 at 64k tokens the 9B GDN prep + scan took 138 ms, about 1.6x behind FLA's Triton kernel,
~2.5x behind FlashInfer and ~4x behind FlashQLA (GB200 numbers scaled), which motivated the Blackwell roadmap.

**Rejected: tensor-core triangular solve in gdn_prep** (2026-10-15). Solving T in 16x16 blocks and computing
`[U|W] = T diag(beta) [V|K]` on mma.sync with a BF16 hi/lo split cut FFMA count 77% on sm_90, but prep got no faster
(H100 32 x 4,096: 146 -> 132 us; H100 48 x 16,384: 804 -> 841 us; B200 32 x 65,536: 1,775 -> 1,836 us; B200 48 x
65,536: 2,651 -> 2,851 us). Prep was not bound by the solve's FMAs, and the extra 15 KB of shared memory cost more
occupancy than it saved.

## Tradeoffs and pitfalls

- **Scratch traffic.** Prep writes ~1.1 KB per token-head of U, W, P and norms: 143 MB for 4,096 tokens x 32 heads,
  more than the 5090's 96 MB L2. The literature advisor's suggestion was to fuse prep into the scan eventually
  (done by FlashInfer and FlashQLA on Blackwell).
- **A split rule fitted on one model was wrong for another.** The residency rule fitted 9B and picked 4-way for
  27B where 2-way took 34% less time on B200 (5.76 -> 3.83 ms per layer at 64k). This is what motivated per-GPU tuning tables.
- **Split beyond one block per SM is pure overhead** because each share reloads the chunk inputs.
- **Sequences with one token, or verifying drafts, do not go through the scan**; they take the per-token
  recurrence (see the mixed-step row split).
- **AMD.** gfx942's 64 KB LDS per block rules out scan1 and double buffering (`GDN_NB = 1`), so ROCm defaults to
  split 2; the triangle solve in prep goes through shared memory there (38c9b04).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](<https://arxiv.org/abs/2406.06484>)
- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)

## Related techniques

- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [GDN scan cp.async chunk prefetch and shared-memory cut](<./gdn-scan-input-prefetch-smem-cut.md>)
- [Token-walk recurrent GDN prefill kernels (non-chunked)](<./gdn-token-walk-recurrent-prefill.md>)
- [Planned fused tcgen05 GDN scan with state in TMEM](<./gdn-tcgen05-tmem-scan-roadmap.md>)
- [Split mixed-step rows between GDN recurrence and chunked scan](<./gdn-mixed-step-row-split.md>)
- [Block-wide prefix sum to map blocks to sequences in varlen prefill](<./varlen-block-sequence-lookup-prefix-sum.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)

<!-- END GENERATED REFERENCES -->
