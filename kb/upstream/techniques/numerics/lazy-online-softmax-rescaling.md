---
id: lazy-online-softmax-rescaling
name: Lazy online-softmax rescaling with a stale max
category: numerics
secondary_categories:
  - attention-kernels
  - low-level-gpu
summary: Keep accumulating P V and the row sum against a stale running max (an offset) and rescale O
  only when a score grows past offset + 8 in log2 units, so steady-state tiles skip the O rescale
  and, in the FP8-P version, the per-tile row-max shuffle reduction too, with a packed-byte overflow
  test on the E4M3 probabilities.
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
  - any CUDA GPU
hardware_features:
  - SWAR byte arithmetic on packed E4M3 P
  - warp vote (__any_sync)
  - TMEM loads/stores for the O rescale on B200
  - FP8 E4M3 wgmma
model_features:
  - QK-norm bounded logits
  - head dim 64 FP8 attention (Muse)
  - head dim 256 (Qwen3.5/3.8)
models:
  - Muse Spark challenge model
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: other
related:
  - conditional-o-rescale-skip
  - fp8-softmax-probabilities-for-pv-mma
  - fa4-tcgen05-attention-tmem
  - mufu-exp-offload-polynomial-lut
  - softmax-denominator-accumulation
  - verify-attention-negative-results
  - fold-softmax-scale-log2e-into-scores
  - mufu-ex2-bound-hd64-attention
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "H200 verify 16 full 99.90 -> 109.47 us and verify 32 full 184.78 -> 204.29 us when LAZYMAX
      is turned off (0.911 / 0.904); PCHK off 0.932 / 0.936. Our 10-23 stale-max design lost: v32
      full 289 -> 351 us, v16 full 150 -> 193 us"
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: unmeasured in isolation on B200; a separate RTX 5090 experiment that skipped rescales showed
      no change, so rescaling was not the limiter there
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: .998 reject
lineage:
  origin: Online softmax itself is Milakov and Gimelshein (2018). Lazy rescaling with a log2 threshold
    of 8 and a separate correction warpgroup is from FlashAttention-4 (Tri Dao et al.). The FP8-P
    version with a fixed per-row offset, no per-tile row-max reduction and the packed-byte P > 256
    test (PCHK) is vjeux's (Christopher Chedeau), in his public Open Kernel Challenge kernels.
  credit:
    - Maxim Milakov and Natalia Gimelshein (online softmax)
    - Tri Dao et al. (FlashAttention-4)
    - vjeux / Christopher Chedeau (okc-2026 LAZYMAX + PCHK)
    - project contributors (pocket-engine port)
    - Muse kernel team (stale-max attempt and re-measurement)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1805.02867
    - https://arxiv.org/abs/2603.05451
    - https://github.com/vjeux/okc-2026
    - https://tridao.me/blog/2026/flash4/
---

## What it does

Online softmax (flash attention) keeps a running row max m, a running sum l and an output accumulator O. Each new
key tile computes the tile's row max, raises m if needed, and rescales O and l by exp2(m_old - m_new) before adding
the new tile's P V. That costs a row-max reduction across the lanes that share a row (shuffles plus FMNMX) and a
multiply over every O element on each tile where the max moved.

The lazy version keeps a reference value (an offset) per row and only moves it when a score exceeds it by more than
a threshold. The final O / l is exact regardless of which reference was used, because O and l carry the same factor
2^(m_true - offset). The only requirement is that P = exp2(s - offset) stays inside the range the P operand and the
accumulators can hold. With a threshold of 8 (log2 units) P stays in [0, 256], which fits FP16, BF16 and E4M3
(max 448).

There are two strengths of the idea in our projects:

- **Skip the rescale only** (FA4, pocket-engine B200): the row max is still computed every tile, but O is rescaled
  only when it grew by more than 2^8.
- **Skip the row max as well** (vjeux v298, Muse H200 verify): after a segment's first tile no row max is computed
  at all. Overflow is detected after the fact by testing the packed E4M3 probabilities, and the rare hit moves the
  offset, rescales O and repacks.

## How it works

**Threshold rule.** On the first tile of a segment, offset = row max (so P <= 1). On later tiles, compute
P = exp2(fma(s, scale_log2, -offset)) directly. If some score s * scale_log2 > offset + 8, P would exceed 256: move
the offset to the new row max, multiply O and l by alpha = exp2(offset_old - offset_new), and recompute that tile's P.

**pocket-engine, B200 (`attn_sm100.cuh`).** The softmax warps compute their half of the row max, exchange it through
shared memory with the paired warp, and then:

```
sc = 1
if (m == -inf || mx > m + 8) { sc = (m == -inf) ? 1 : exp2(m - mx); m = mx; }
if (__any_sync(full, sc != 1) && i > 0) { wait for the previous P V; tcgen05.ld O, scale, tcgen05.st }
```

The point on Blackwell is that O lives in TMEM (256 columns), so each rescale is a TMEM load, multiply and store
round trip; with the threshold it almost never happens, and the split softmax warps rarely need to agree on a new
max.

**vjeux v298, H200 FP8 verify (`muse_attention_decode.py:1899-1990`).** Three switches stack:

- `OKC_LAZYMAX`: no per-tile row-max shuffles for q_len 8. Even without the packed test, the threshold check needs
  no row reduction: any element past offset + 8 shows up in its own thread's partial max, so the warp only votes
  (`__any_sync`) and reduces over the quad on the rare hit.
- `OKC_PCHK`: after the first tile, skip even the per-thread FMNMX scan. Pack P to E4M3 first, then test the packed
  words. An E4M3 byte above 0x78 (= 256) has bit 7 set after adding 0x07 to it, and P >= 0 so no carry crosses byte
  boundaries. One 32-bit add per 4 probabilities, an OR across words, a mask with 0x80808080 and a warp vote replace
  32 row-max steps:

  ```
  ov = ((pa0 + 0x07070707) | (pa1 + 0x07070707) | ... ) & 0x80808080
  if (__any_sync(full, ov)) { quad row max, alpha = ex2(old - new), O *= alpha, l *= alpha, repack }
  ```
- `OKC_PK2`: both PV halves' exponentials run as one straight-line block of 32 independent FMA -> MUFU -> pack
  chains with one offset test per tile, instead of two 16-chain passes separated by a vote and a PV issue.

A saturated E4M3 byte (0x7E, 448) still trips the test, so saturation cannot hide an overflow.

## Why it fits the hardware and the model

The Muse verify-full loop on H200 is issue-bound with the MUFU pipe co-binding (ncu on verify 32 full: XU 55.6% of
peak, issue 54.9%). Every instruction removed from the softmax window counts, and the row-max chain (FMNMX plus
quad shuffles) sits on the critical path before the exponentials can start. The model has QK-norm, so logits are
bounded and the max rarely grows by 8 binades after the first tile: the attn-prof sweep counted 18-45 offset moves
per CTA, and slow blocks did not correlate with them (r = 0.07-0.21).

On B200 the gain is fewer TMEM round trips rather than fewer issue slots. On an RTX 5090 run where rescaling was
not the bottleneck, skipping rescales changed nothing. Without bounded logits (no QK-norm, long sequences with
growing maxima) hits are more frequent and the fallback path costs more.

## Results

| Project | Setup | Measurement |
|---|---|---|
| muse-kernel (vjeux v298, re-measured by the team) | H200, verify 16 / 32 full, 30 reps, A/B against v298 | LAZYMAX off: 99.90 -> 109.47 us and 184.78 -> 204.29 us (0.911 / 0.904); PCHK off: 99.22 -> 106.77 us and 185.30 -> 198.30 us (0.932 / 0.936); outputs identical |
| muse-kernel, OKC_RAWTHR | compare raw scores against (offset + 8) / ssc instead of scaled scores | slower (+10 static FP32 instructions) |
| muse-kernel, LAZY1 | the same for q_len 1 decode | neutral |
| muse-kernel, our stale-max design (Dev 3, 2026-10-23) | H200 verify, before v298 | correct 66/66 but v32 full 289 -> 351 us, v16 full 150 -> 193 us; killed |
| muse-kernel, packed single-bit P >= 2 trigger (attempt020009) | H200, cheaper steady check | B32 / B16 0.907 / 0.876; killed |
| muse-kernel, first-tile peeling / PCHK variants (0640, 1104) | private gains | failed worker quick timing |
| pocket-engine | B200 tcgen05 prompt attention | in the shipped kernel; not measured alone |

**Muse decode layer (Nov 2, 2026).** Skipping the unit rescale and lazy reference updates in the multi-tile L1 softmax lost .998.

## Tradeoffs and pitfalls

- **Headroom decides everything.** Our stale-max design kept FA3's FP8 scaling (P x 256 at the running max, so P
  uses the full E4M3 range) and checked P x 256 <= 448. That left only log2(448 / 256) = 0.8 binades of headroom.
  With 64 rows per warpgroup some row usually exceeded it, so the warpgroup paid the check, a `bar.red.or` barrier
  and a full re-issue of the QK wgmma on most stages. vjeux's version sets P <= 1 at the offset and allows 8
  binades, and its fallback moves only the offending rows' offsets and repacks in registers; there is no QK
  recompute and no warpgroup barrier. FA4 decides lazily per warp with a threshold for the same reason.
- **The cost of the headroom is resolution for small P.** With P <= 1 instead of P <= 256 at the reference, small
  probabilities fall into E4M3 subnormals or flush sooner. This is a numerics change relative to FA3's x256 scaling;
  check it against the reference engine's tolerance (see match-reference-rounding-points).
- **Do not OR packed words before the add.** OR-ing P words and then testing gives false overflows
  (0x39 | 0x40 = 0x79). Add 0x07070707 to each word first, then OR the results.
- The PCHK test relies on P >= 0. It does not work on signed data.
- The fallback must rescale l along with O. In v298 the row sums live in the PV accumulator's ones columns
  (`lacc`), so they are rescaled with it; a kernel that keeps l in separate registers must scale those too.
- A test hook that triggers at P > 1 instead of P > 256 exercises the offset-move path on almost every tile; v298
  carries one. Without it the rare path is close to untested.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Online normalizer calculation for softmax](<https://arxiv.org/abs/1805.02867>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | Tri Dao](<https://tridao.me/blog/2026/flash4/>)

## Related techniques

- [Skip the O rescale when no row max grew](<../attention-kernels/conditional-o-rescale-skip.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<../attention-kernels/fa4-tcgen05-attention-tmem.md>)
- [Relieving MUFU exponential pressure: FA4 polynomial exp2, LUTs, shared rescale](<./mufu-exp-offload-polynomial-lut.md>)
- [Softmax denominator accumulation: FP32 sums vs tensor-core row sums](<./softmax-denominator-accumulation.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<../attention-kernels/verify-attention-negative-results.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<./fold-softmax-scale-log2e-into-scores.md>)
- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<../attention-kernels/mufu-ex2-bound-hd64-attention.md>)

<!-- END GENERATED REFERENCES -->
