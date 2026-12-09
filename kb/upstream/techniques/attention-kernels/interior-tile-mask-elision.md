---
id: interior-tile-mask-elision
name: Interior-tile classification and bounds-form masking
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Represent each query row's valid key range as two integers [lo, hi] instead of a
  materialized mask, classify the tiles that need no mask (and no new-row patch) once per segment so
  the hot loop does one compare per tile, run unmasked blocks first and the masked causal diagonal
  last, and skip blocks outside the sliding window entirely; the payoff is fewer registers and fewer
  instructions in the masked path.
hardware:
  - H200 (sm_90a)
hardware_features:
  - register file pressure (128-register cap for 2 CTAs/SM)
  - ptxas hoisting and code layout
  - __noinline__ calls
model_features:
  - sliding window 2048
  - causal verify block of 8 draft tokens per request
  - GQA
  - attention sinks
models:
  - Muse Spark challenge model
bottleneck: latency/launch
related:
  - verify-attention-negative-results
  - decode-attention-instruction-diet
  - launch-bounds-register-cap-occupancy
  - split-kv-split-count-policy
  - batch1-sliding-verify-one-tile-per-cta
  - kv-head-pair-full-cache-line
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: bounds-form mask 128 -> 118 registers, sliding verify v32/v16/v1 -0.6/-0.35/-0.25 us, with
      the split rule +1.2% (board 1.695 -> 1.7249, job f6487c6b); mask/exp as lambdas 116 regs,
      verify x1.439 -> x1.444; vjeux PATCHNI -1.5%; our RARE=0 sweep 0.996-1.0045 (noise); peeled
      interior loop lost (0.999/0.993, 0.987)
lineage:
  origin: Mixed. The bounds-form [lo, hi] mask is original to the Muse team (Dev 3 register-budget
    analysis). The interior-tile classification and noinline patch are vjeux's (okc-2026 v298 flag
    comments record his own measurements). The two-phase causal loop (unmasked blocks first, masked
    diagonal last) and block-granular window skipping are standard Triton FlashAttention idioms,
    here credited to colinlikescode's public PR.
  credit:
    - team Dev 3 (Muse kernel team)
    - vjeux (Christopher Chedeau)
    - colinlikescode
    - AnayGarodia (nitro test daemon)
  confidence: high
  source_urls:
    - https://github.com/newturing/GStar-Assignment-1/pull/1
    - https://github.com/vjeux/okc-2026
---

## What it does

In sliding-window verify attention, most key tiles need no masking at all: they are fully inside every row's
window and fully before every row's causal limit. Only the tiles at the window start and at the causal diagonal
(where the 8 draft tokens of a verify block see different numbers of keys) need per-element tests. A kernel that
evaluates the mask on every tile wastes instructions, and one that keeps a mask representation live wastes
registers. The technique has four parts:

1. Store each row's valid key range as two integers [lo, hi] and test `pos < lo || pos > hi` only in edge tiles.
2. Find once per segment which tile range is interior (no window edge, no causal edge, no new rows), so each tile
   does one compare to pick the fast path.
3. Keep the rare new-row patch (draft tokens' K/V written this step) out of line as a `__noinline__` call so ptxas
   cannot hoist its bounds math into every tile.
4. Order the loop so unmasked blocks run first and the masked diagonal last, and skip blocks fully outside the
   window at block granularity.

## How it works

**Bounds form (Dev 3, `FA_MASK_BOUNDS`).** Each row's window start and causal end become per-row `vlo`, `vhi`.
Edge stages (window start, causal block end) test `pos < vlo || pos > vhi` per score element and write -inf;
interior tiles skip the test. This replaced a precomputed mask in the masked stage path and dropped the verify
kernel from 128 to 118 registers. Writing the mask and the exponential as lambdas then reached 116.

**Common-tile classification (vjeux, `OKC_RARE=1`).** In the q8 (verify) flat loop, the range of "common" tiles
(no mask, no new rows) is computed once; inside the loop a tile does one compare against that range.
`OKC_PATCHNI=1` makes the new-row patch a `__noinline__` function, which kept ptxas from hoisting its bounds math
into every tile (-1.5% per vjeux's flag comment). Two finer variants did not help: `OKC_IRANGE` (interior test as
one unsigned compare on the tile index) was neutral, and `OKC_INEW` (patch test as one compare) was slower.

**Loop order and window skipping.** The Triton idioms from colinlikescode's public FlashAttention PR: a base-2
online softmax, a two-phase causal loop that runs all fully unmasked key blocks first with no mask code and then
the masked diagonal blocks, and a loop start computed from the window so blocks entirely outside the sliding window
are never visited. With attention sinks the PR runs two KV loops, one over `[0, SINK_SIZE)` and one from
`window_start` rounded down to `BLOCK_N`, so fully out-of-window blocks are never loaded; GQA maps each query head
to its KV head inside the one kernel. The PR covers forward, causal, GQA, sliding-window, sliding-window plus sinks
and the GQA backward pass (an 8-stage "Flash Attention from scratch" bootcamp, Sep 2025).

## Why it fits the hardware and the model

H200 verify kernels in this design run two CTAs per SM, which caps them at 128 registers; at the cap, ptxas
recomputes loop-invariant values instead of keeping them, so every freed register shortens the hot loop. The
verify full shapes were measured as issue-bound (+11.5% instructions gave +8-9% time), so removing per-tile tests
pays directly. A sliding window of 2,048 keys with 8 draft rows has exactly two edge regions per row block, which
makes the interior range easy to compute once.

## Results

| Change (H200, Muse Spark attention board) | Measured |
|---|---|
| Bounds-form edge mask, 128 -> 118 registers | sliding verify v32 / v16 / v1: -0.6 / -0.35 / -0.25 us; full shapes flat |
| Bounds-form mask + 128-CTA split rule | +1.2%, board 1.695 -> 1.7249 (job f6487c6b) |
| Mask and exp as lambdas, 116 registers | verify loads x1.439 -> x1.444 |
| vjeux `OKC_PATCHNI` (noinline new-row patch) | -1.5% time per vjeux's flag comment |
| vjeux `OKC_RARE` (common-tile range once) | our sweep with RARE=0: 0.996-1.0045 (noise) |
| `OKC_IRANGE` | neutral |
| `OKC_INEW` | slower |
| Our "carved cached-interior full-verify loop" (peeled interior loop, no patch/mask tests) | B32 0.99932 / 0.99319, B16 0.98687 / 0.98653: lost |

## Tradeoffs and pitfalls

- Peeling the interior loop into its own body lost. Removing patch and mask tests from the interior added a cold
  tail body and changed scheduling with no whole-call gain; the traps file says not to retune the peeled interior
  loop.
- Shorter compares are not automatically faster: `OKC_INEW` folded the patch test into one compare and got slower,
  `OKC_IRANGE` was neutral. The gain comes from registers and from keeping rare code out of the hot loop, not from
  fewer compare instructions.
- ptxas hoists bounds math from rare paths into every iteration; `__noinline__` is the tool that stops it.
- Measured gains are a few tenths of a microsecond per shape; at that size, use paired A/Bs (judge-like, 40 reps,
  two rounds) and the board, not single runs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Added Flash Attention implementation solutions (colin snyder)](<https://github.com/newturing/GStar-Assignment-1/pull/1>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)

<!-- END GENERATED REFERENCES -->
