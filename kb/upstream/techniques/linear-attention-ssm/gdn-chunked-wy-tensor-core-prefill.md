---
id: gdn-chunked-wy-tensor-core-prefill
name: Chunked WY-form gated delta rule prefill on tensor cores
category: linear-attention-ssm
secondary_categories:
  - prefill-batching
  - numerics
  - gemm-gemv
summary: Run a prompt's Gated DeltaNet recurrence in 16-64 token chunks using the WY / UT-transform
  form, so the work inside a chunk becomes a few small tensor-core matmuls plus one triangular solve
  instead of a serial per-token update; FP32-grade accuracy comes from bf16/f32 accumulation or a
  hi/lo FP16 split, and the payoff depends on SM count and shared-memory budget.
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2 (sm_70, Strata negative result)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - RTX 3060 / RTX 5070 (Strata)
  - Radeon 8060S gfx1151 (Strata, HIP WMMA)
hardware_features:
  - mma.sync m16n8k16 (bf16 or fp16 operands, f32 accumulate)
  - mma.sync f16.f16.f16.f16 (fp16 accumulate, 2x rate on GeForce)
  - register-resident MMA accumulators for the state
  - ldmatrix with padded or XOR-swizzled shared memory
  - cp.async / register prefetch of the next chunk
  - HIP WMMA
model_features:
  - Gated DeltaNet linear attention, 128x128 state per value head
  - 16 key heads with 32 (Qwen3.5-9B, Qwen4-35B-A3B) or 48 (Qwen3.8-27B, Qwen3.8-Flash-Next) value
    heads
  - scalar per-token decay g and write strength beta per value head
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
bottleneck: compute
related:
  - gdn-two-pass-prep-scan-prefill
  - gdn-scan-input-prefetch-smem-cut
  - gdn-keyhead-grouped-recurrent-prefill
  - gdn-token-walk-recurrent-prefill
  - gdn-mixed-step-row-split
  - gdn-tcgen05-tmem-scan-roadmap
  - gdn-in-kernel-prefix-snapshot
  - gdn-state-half-precision-storage-fp32-math
  - exact-fp32-router-bf16-hi-lo-split
  - varlen-block-sequence-lookup-prefix-sum
  - undo-gguf-gdn-conventions-at-load
projects:
  - project: pocket-engine
    status: superseded
    date: 2026-10-13
    result: "RTX 5090, 27B's 48 heads: one 128-token prompt 180 -> 53 us; 16 prompts x 512 tokens 4.6 ->
      1.07 ms. Tensor-core solve rejected: B200 48x65,536 prep 2,651 -> 2,851 us"
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B 4K prefill: GDN recurrence 112.5 ms (gdn_keyhead_f16) -> ~42 ms;
      < 1e-7 vs FP64 reference"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: RTX 5090 scan at T=1024 271 -> ~140 us; prep+scan 0.30 -> 0.20 us/token at T=4096; 3090-like
      two-wave layout 421 -> 240 us
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
  - project: other:strata
    status: opt-in
    date: unknown
    result: "RTX 5090 1.8x on the recurrence; RTX 3060 0.73x and RTX 5070 0.87x (slower); Radeon 8060S
      1.6x recurrence. Earlier 64-token FlashQLA-style chunk kernel (STRATA_GDN_CHUNK=1 wmma / 2
      FMA, 2026-10-02) on a V100-SXM2-16GB: wmma 4.57 ms and FMA 6.67 ms vs 1.04 ms for the
      recurrence per layer at T=1024, 17.7 vs 3.60 ms at T=4096 (left opt-in only)"
lineage:
  origin: "The chunked (WY / UT-transform) form of the delta rule is from Songlin Yang, Bailin Wang,
    Yu Zhang, Yikang Shen and Yoon Kim (DeltaNet parallelization, arXiv 2406.06484), extended to the
    gated rule in Gated Delta Networks (Yang, Kautz, Hatamizadeh, arXiv 2412.06464) and implemented
    in flash-linear-attention (fla-org), FlashInfer and Qwen's FlashQLA. The split-FP16 3-MMA
    product with power-of-two scaling came into q4x from sfumato-ai/seppia PR #17. The
    fp16-accumulated cross terms in qfnx are original to that session."
  credit:
    - Songlin Yang
    - Bailin Wang
    - Yu Zhang
    - Yikang Shen
    - Yoon Kim
    - Jan Kautz
    - Ali Hatamizadeh
    - fla-org (flash-linear-attention)
    - flashinfer-ai
    - QwenLM (FlashQLA)
    - sfumato-ai (seppia)
    - Niko1221 / @coldniko (Strata)
    - project contributors (pocket-engine, q4x, q38x, qfnx sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.06484
    - https://arxiv.org/abs/2412.06464
    - https://github.com/Niko1221/Strata
    - https://github.com/QwenLM/FlashQLA
    - https://github.com/fla-org/flash-linear-attention
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/sfumato-ai/seppia/pull/17
---

## What it does

The gated delta rule updates a 128x128 state per value head for every token:

```
S_t = g_t * S_{t-1} + beta_t * k_t (v_t - g_t * S_{t-1}^T k_t)^T     (S is [dk x dv])
o_t = S_t^T q_t
```

Done token by token, a prompt is a serial chain: two reductions and fresh loads per token, one block per
(sequence, head), so one long prompt keeps only 32-48 blocks busy (pocket-engine measured about 1.4 us per token
that way). The chunked form groups C tokens (16, 32 or 64) and rewrites the chunk's effect as dense products that
run on tensor cores, with one small lower-triangular solve. It is exact in exact arithmetic; the differences are
rounding.

## How it works

**The algebra (pocket-engine `[revision omitted]`, the same form FLA and FlashInfer use).** Inside a chunk, let `G_i` be the
cumulative log decay up to token i, `Gamma_ij = exp(G_i - G_j)`, `S0` the incoming state, and K, Q, V the chunk's
`[C x 128]` rows. Then

```
A_ij = beta_i * Gamma_ij * (k_i . k_j)     for j < i      (strictly lower triangular)
(I + A) D = beta * (V - exp(G) * K S0)                     (triangular solve for D, [C x dv])
O = exp(G) * Q S0 + tril(Q K^T * Gamma) D                  (diagonal included)
S = exp(G_last) * S0 + (K * exp(G_last - G))^T D
```

Splitting `T = (I + A)^-1` out of the state term gives the two-pass (FLA) structure: `U = T beta V` and
`W = T beta exp(G) K` do not depend on S0, so a "prep" pass computes them for every chunk in parallel, and a
"scan" pass walks the chunks in order doing only `D = U - W S0`, the outputs and the state update. All later
implementations use this split (pocket-engine `b89459b`, q4x/q38x/qfnx `prep` + `scan`).

**pocket-engine** (Qwen3.5 / Qwen3.8-27B, RTX 5090, H100, B200, MI325X). `gdn_chunk` used 32-token chunks.
Products run on `mma.sync` with bf16 operands and f32 accumulation (as vLLM's FLA path does). The triangular solve
runs in f32, one thread per value column (forward substitution). Each warp keeps 16 state rows in registers as mma
accumulators, with a bf16 copy in shared memory for the products that read the state. Single-token sequences in the
same step take the per-token kernel. One block per (sequence, head) walking every chunk was then replaced by the
two-pass prep/scan with the scan split by value column (see [gdn-two-pass-prep-scan-prefill](<./gdn-two-pass-prep-scan-prefill.md>)), and AMD got a
matrix-core port (`cc54ebd`).

**q4x** (Qwen4-35B-A3B, 2x RTX 3090, `[revision omitted]`). Chunk 32, two kernels:

- `gdn_prefill_wy_prep`, grid (16 key heads x num_chunks): builds T and `P = tril(Q K^T * decay)` per chunk and
  stores an 8,592-byte record per (head, chunk) (`t_hi/t_lo`, `p_hi/p_lo` as 32x32 fp16, beta, cumulative and
  per-token decay, scale exponents, chunk decay). 32 heads x 64 chunks at T=2048 is 17.6 MB, which reuses the
  existing 40 MB `w_dequant_f16` scratch, so it costs no extra VRAM.
- `gdn_prefill_wy_scan`, grid (32 value heads x 4 dv tiles of 32) = 128 CTAs: scans chunks on tensor cores with
  the state in FP32 registers for the whole call, stored as FP16 `S[hv][dv][dk]` to match the decode kernel.

Precision comes from the split-FP16 product taken from seppia PR [#17](<https://github.com/sfumato-ai/seppia/pull/17>): each f32 operand is split into
`hi = fp16(x)` and `lo = fp16(x - hi)`, and `a*b ~= ah*bh + ah*bl + al*bh` is three `mma.sync.m16n8k16`
(fp16 in, f32 accumulate), about 22 bits of mantissa. Before splitting, each chunk's K and Q are scaled by a power
of two chosen from the chunk's max (`gdn_fp16_scale_exp`: exponent `14 - e` clamped to +-110; constants
`GDN_WY_KEXP = 14`, `GDN_WY_QEXP = 17`) so values sit inside fp16 range; the inverse scales are folded back after
the product. Shared-memory rows are padded to 136 halves (`HD + 8`) and 40 (`CHUNK + 8`) for conflict-free
`ldmatrix`. The result matches an FP64 reference to under 1e-7.

**q38x** (Qwen3.8-27B, `[revision omitted]`) parameterizes the same kernels over `(nk, nv)` for TP=1 (16/48) and TP=2 (8/24),
with `kh = hv / 3`.

**qfnx** (Qwen3.8-Flash-Next, `[revision omitted]`) ports q38x/q4x and then changes the scan for GeForce cards:

- The two small cross terms `al*bh + ah*bl` (lo parts pre-scaled by 2^-10) accumulate in one FP16 accumulator
  (`mma.sync ... f16.f16.f16.f16`), folded into FP32 after every k16 step; `hi*hi` stays on f32 accumulate. GeForce
  Ampere and Blackwell run fp16-accumulate MMA at twice the f32-accumulate rate, so a product costs 2 instead of 3
  f32-MMA slots at the same accuracy (the FP16 partial is about 2^-10 of the result and rounds at 2^-11 of itself).
  f32 state error stayed 7e-7 at 1,000 tokens.
- Software pipelining: chunk c+1's WY record, V tile and raw K/Q rows load into registers while chunk c computes.
  The prefetch loads are `asm volatile` (`ld.global.nc.v4.f32`) so the compiler cannot hoist them across barriers
  into the MMA phases, where the extra live registers would spill.
- K/Q tiles use a 16-byte XOR swizzle instead of padding; the Q tile doubles as the reduction area.
- Grid (48 value heads, 4 dv tiles) = 192 CTAs at 2 per SM (47,632 B shared memory, 255 registers).

**Strata** (Niko1221) has `STRATA_GDN_CHUNKED`: 32-token chunks on CUDA, 16-token WMMA chunks on HIP gfx11, enabled
automatically only on GPUs with 128 or more SMs. Its GDN contract is checked by a harness against an FP64 oracle.

## Why it fits the hardware and the model

The per-token form is latency-bound: a serial chain with block reductions per token and little parallelism per
sequence. The chunked form moves most FLOPs into 16x8x16 MMAs and leaves a short serial part (the solve and one
state update per chunk). Whether that wins depends on the card:

- **Many SMs, one long prompt:** big win; the token walk cannot fill the GPU.
- **Few SMs or small shared memory:** the chunk kernel's shared-memory staging limits occupancy, and a well-tuned
  recurrent kernel with all heads in flight already fills the card. Strata measured its 64-token FlashQLA-style kernel
  at 4.57 ms vs 1.04 ms per layer for its recurrent kernel at T=1024 on a V100 (about 84 KB of tile staging, so a
  128-thread CTA fed only about 4 warps to the tensor cores; staging plus the Gram and U GEMMs alone took 2.4 ms of the
  4.6 ms), and its 32-token
  chunked mode loses on an RTX 3060 (28 SMs) and RTX 5070 (48 SMs). q4x's 32-token kernel still beat its key-head
  recurrent kernel on a 3090 (82 SMs), so chunk size and shared-memory footprint decide it, not the idea.
- **Blackwell datacenter:** everyone else uses chunk 64 with the 128x128 FP32 state in TMEM fused into the scan
  (FlashInfer: one kernel, 7 GEMMs per chunk; FlashQLA: kkt + solve, then one fused forward kernel). pocket-engine's
  B200 notes put its own prep+scan 1.6x behind FLA, about 2.5x behind FlashInfer and about 4x behind FlashQLA
  (GB200 numbers scaled); see [gdn-tcgen05-tmem-scan-roadmap](<./gdn-tcgen05-tmem-scan-roadmap.md>).

## Results

| Project | Hardware | Measurement | Before -> after |
|---|---|---|---|
| pocket-engine `[revision omitted]` | RTX 5090, 27B (48 heads) | one 128-token prompt | 180 us (token by token) -> 53 us |
| pocket-engine `[revision omitted]` | RTX 5090, 27B | 16 prompts x 512 tokens | 4.6 -> 1.07 ms |
| pocket-engine accuracy | Qwen3.5-9B | vs gdn_recurrent; vs Transformers | outputs/state differ by bf16 rounding (median 0, max 1.1% of largest value); 286/288 picks agree over 3,300-token prompts, 1,291/1,293 over long generations, every miss a near tie |
| pocket-engine `b89459b` (two-pass) | RTX 5090, 9B | one 4,096-token chunk | 1.41 -> 0.65 ms; 64k-prompt first token 7.6 -> 7.4 s |
| q4x `[revision omitted]` | 2x RTX 3090, Qwen4-35B-A3B | 4K prompt, GDN recurrence | 112.5 ms (gdn_keyhead_f16) -> ~42 ms |
| q4x v0.1.1 pass (`[revision omitted]`, WY prefill plus conv, attention and GEMV changes together) | 2x RTX 3090, Qwen4-35B-A3B | pp4096 prefill throughput | 3,244 -> 3,502 tok/s (not attributable to the WY kernel alone); the replaced gdn_keyhead_f16 had itself cut gdn_recurrent_f16 349.2 -> 112.5 ms |
| qfnx `[revision omitted]` | RTX 5090 | scan, T=1024 | 271 -> ~140 us |
| qfnx `[revision omitted]` | RTX 5090 | prep+scan, T=4096 | 0.30 -> 0.20 us per token |
| qfnx `[revision omitted]` | RTX 5090 at 2x heads (mimics the 3090's 2.34 blocks/SM) | scan | 421 -> 240 us (agent's 3090 estimate: about 1.75x) |
| qfnx (before the fp16-accumulate change) | RTX 3090 (the test machine) | 8,192-token prompt, 512-token sub-chunks, 36 GDN layers | "gdn core (WY)" 280.5 ms of a 5.26 s prefill, about 34 us per token |
| Strata `STRATA_GDN_CHUNKED` | RTX 5090 / RTX 3060 / RTX 5070 / Radeon 8060S | recurrence vs default | 1.8x / 0.73x / 0.87x / 1.6x (8060S prompt +1.4-2.1%) |

**Rejected: tensor-core triangular solve in pocket-engine's prep (2026-10-15).** An advisor suggested replacing
gdn_prep's scalar forward substitution (about 500 dependent FMA + LDS per thread) with a blockwise inverse, as in
FLA's `solve_tril` and FlashInfer's `CollectiveInverse` (16x16 diagonal blocks, `T21 = -T22 A21 T11`, combined
8 -> 16 -> 32 -> 64), then `[U|W] = T diag(beta) [V|K]` on `mma.sync` with a bf16 hi/lo split. FFMA count fell 77%
on sm_90, but prep time (us, min of 5, one layer):

| GPU | heads x tokens | scalar solve | tensor-core solve |
|---|---|---:|---:|
| H100 | 32 x 4,096 | 146 | 132 |
| H100 | 48 x 16,384 | 804 | 841 |
| B200 | 32 x 65,536 | 1,775 | 1,836 |
| B200 | 48 x 65,536 | 2,651 | 2,851 |

Prep is not bound by the solve's FMAs, and the extra 15 KB of shared memory cost more occupancy than it saved.

## Tradeoffs and pitfalls

- **Precision.** Plain FP16 operands lose too much in the triangular solve and the state products; use bf16
  operands with f32 accumulation (pocket-engine) or the hi/lo split (q4x/qfnx). The hi/lo split needs per-chunk
  power-of-two scaling or the lo parts underflow.
- **fp16 accumulation is only safe for the small cross terms**, and only with the 2^-10 pre-scale; never for
  `hi*hi`.
- **Chunked results differ from the token walk by rounding.** pocket-engine's prefix-cache test, which compares
  two chunkings of the same prompt, needed a looser bar; Strata's docs say the chunked mode "changes rounding".
- **Occupancy decides the win.** qfnx's scan cannot reach one wave on 82 SMs (needs 3 blocks/SM, i.e. at most
  32 KB shared and 168 registers, against 47 KB and 255); the fix was to make both waves cheaper (fewer MMA slots,
  prefetch) rather than to force one wave.
- **Compiler hoisting.** Ordinary `__ldg` prefetches got hoisted into MMA phases and spilled; pin them with
  volatile asm.
- **Head mapping.** Strata's contract uses `kh = vh % 16` (GGUF tiled order) while HF/FLA group the other way
  (`kh = vh / 3` for 48 value heads); comparing against FLA needs an adapter. q38x's header calls out `hv / 3`, not
  `hv / 2` (the 32-head Qwen4 mapping). See [undo-gguf-gdn-conventions-at-load](<../model-specific/undo-gguf-gdn-conventions-at-load.md>).
- **Mixed steps.** Single-token rows should still take the recurrent kernel; see [gdn-mixed-step-row-split](<./gdn-mixed-step-row-split.md>).
- **Prep scratch.** q4x sized its WY records to fit an existing scratch buffer; at larger chunk counts this needs
  its own allocation.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](<https://arxiv.org/abs/2406.06484>)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](<https://arxiv.org/abs/2412.06464>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [QwenLM/FlashQLA](<https://github.com/QwenLM/FlashQLA>)
- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)
- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [Tensor-Core GDN WY, INT8 IQ4_XS/Q4_K MoE WGEMM, and FP8 dense GGUF prefill](<https://github.com/sfumato-ai/seppia/pull/17>)

## Related techniques

- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [GDN scan cp.async chunk prefetch and shared-memory cut](<./gdn-scan-input-prefetch-smem-cut.md>)
- [Key-head grouped token-serial GDN prefill](<./gdn-keyhead-grouped-recurrent-prefill.md>)
- [Token-walk recurrent GDN prefill kernels (non-chunked)](<./gdn-token-walk-recurrent-prefill.md>)
- [Split mixed-step rows between GDN recurrence and chunked scan](<./gdn-mixed-step-row-split.md>)
- [Planned fused tcgen05 GDN scan with state in TMEM](<./gdn-tcgen05-tmem-scan-roadmap.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<./gdn-in-kernel-prefix-snapshot.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Block-wide prefix sum to map blocks to sequences in varlen prefill](<./varlen-block-sequence-lookup-prefix-sum.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)

<!-- END GENERATED REFERENCES -->
