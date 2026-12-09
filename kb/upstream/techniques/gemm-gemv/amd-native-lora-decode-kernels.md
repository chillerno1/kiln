---
id: amd-native-lora-decode-kernels
name: AMD-native LoRA decode kernels with FMA instead of emulated mma.sync
category: gemm-gemv
secondary_categories:
  - serving-system
summary: On AMD, replace the mma.sync-based LoRA shrink and expand kernels (which the HIP build
  emulates with shuffles) with plain FMA kernels that issue their loads ahead of use, plus a
  decode-shaped shrink that splits each 256-input chunk across half-waves, so adapter overhead on
  MI325X decode drops from 16.4 to 7.2 us a layer.
hardware:
  - MI325X (gfx942)
hardware_features:
  - wave64 cross-lane shuffles (__shfl_xor width 64)
  - 16-byte global loads
  - fp32 global atomics
model_features:
  - LoRA adapters rank 16 on all projections
  - multi-adapter batches (per-tile adapter slot)
models:
  - Qwen3.5 9B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - batched-unmerged-multi-lora
  - amd-wvsplitk-gemv-decode-lessons
  - amd-dpp-wave-reductions
  - swap-ab-mma-sync-tiny-token-tiles
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "shrink + expand 16.4 -> 7.2 us a layer; 9B rank-16 adapter on MI325X 149 -> 178 tok/s at 1
      request, 2,455 -> 3,065 tok/s at 64 (no adapter: 225 and 4,068)"
lineage:
  origin: "Original to pocket-engine (the project team with Claude, Oct 15 2026): the commits and
    transcripts cite no outside source. The shrink/expand split itself is the standard batched
    multi-LoRA structure (Punica-style SGMV shrink then expand), which pocket-engine's CUDA kernels
    already used."
  credit:
    - the project team
    - Claude (pocket-engine ROCm sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine serves LoRA adapters unmerged: every projection runs the base GEMM, then a LoRA "shrink"
(S = X A^T, rank r, here 16) and "expand" (Y += S B^T) over tiles of up to 16 tokens that share one adapter. The
CUDA versions of `lora_shrink` and `lora_expand` use `mma.sync` tensor-core fragments. When the same source is
built for AMD through HIP, those fragments are emulated with cross-lane shuffles, which is slow for work this
small. On an MI325X the adapter cost a 9B model about a third of its decode speed (225 tok/s without an adapter,
149 with one at 1 request).

The fix is a separate AMD kernel set with the same grids, arguments and rounding that does the products with
ordinary FMAs, and for decode a shrink kernel shaped for one-token tiles.

## How it works

**`lora_expand_amd` and `lora_shrink_amd` (the tested revision).** Same launch grids as the CUDA kernels.
Shrink: grid (tiles, ceil(rank/32), ceil(K/256)), 128 threads; thread t computes column n0 + (t % 32) of S for
tokens t/32, +4, +8, +12 of the tile over this block's 256 inputs, reading A and X with 16-byte (`uint4`, 8 bf16)
loads, FMA into four accumulators, and `atomicAdd` into the fp32 S. Expand: grid (tiles, ceil(rows/128), parts),
one output column per thread for all tokens of the tile; S for the tile is staged in shared memory (16 x 65 floats)
after rounding to bf16, because the original mma path feeds S to B as bf16 fragments and the outputs must match.
The expand block also zeroes the next layer's S, as the original does.

These were faster for decode tiles (one token: 12.6 vs 16.4 us per layer) but slower for 16-token prompt tiles
(23.2 vs 21.8 us), so the decode CUDA graphs take the AMD kernels and prompt steps keep the originals.

**`lora_shrink_dec` (commit [revision omitted]).** Profiling showed `lora_shrink_amd` was 10.7 us a call and 69% of the
adapter's cost on 9B: for a one-token tile only 32 of its 128 threads had work, and each waited on a load per
step. The decode kernel keeps the same grid and arguments but reorganizes the block:

- Each 64-lane wave w takes 16 rank columns, two at a time, one per half-wave (lanes 0-31 and 32-63).
- The 32 lanes of a half-wave split the block's 256 inputs 8 each, so each lane does one 16-byte load per column.
- All 8 of a lane's A loads issue first (8 `uint4` loads in flight), then the token's X load, then the dot products.
- Each half-wave reduces with `__shfl_xor` over offsets 16, 8, 4, 2, 1 (width 64), and lane 0 of the half-wave does
  one `atomicAdd` into S.

The kernel requires K to be a multiple of 256 (whole half-waves). Shrink + expand together went 16.4 to 7.2 us
against the original mma-based kernels.

## Why it fits the hardware and the model

At decode a LoRA shrink is a rank-16 by K matrix times one token: a few hundred KB of A per layer and almost no
math. Tensor cores give nothing here, and on AMD the CUDA `mma.sync` fragment layout has no native equivalent, so
emulation adds shuffle traffic on top of a latency-bound kernel. What matters is keeping enough independent loads
in flight per wave and not leaving three quarters of the threads idle. The wave64 width of CDNA3 fits a 32-lane
half-wave per column pair, giving two columns per wave instruction stream.

For prompt tiles of 16 tokens, the original kernel's arithmetic density is higher and it stays faster, which is
why the dispatch is split by step type rather than replacing the kernels outright.

## Results

| change | conditions | result |
|---|---|---|
| FMA shrink/expand (62d9849) | MI325X, 9B with an adapter, decode (1-token tiles) | 16.4 -> 12.6 us per layer; prompt tiles 21.8 -> 23.2 us (slower, so not used there); end to end +6 to +8% |
| Decode-shaped shrink ([revision omitted]) | MI325X, 9B, rank-16 adapter | shrink + expand 16.4 -> 7.2 us vs the originals; 149 -> 178 tok/s at 1 request, 2,455 -> 3,065 tok/s at 64 requests |
| Reference without adapter | same | 225 tok/s at 1, 4,068 at 64 |

The adapter still costs 21% of single-stream speed and 25% at 64 requests after both changes.

## Tradeoffs and pitfalls

- Matching rounding matters: S is rounded to bf16 before the expand, as the mma path's fragments are, so adapter
  outputs stay identical between the AMD and original paths.
- The FMA kernels lost on 16-token prompt tiles; select per step type, not globally.
- `lora_shrink_dec` relies on K being a multiple of 256; a shape outside that would need a tail path.
- fp32 `atomicAdd` into S makes the summation order across K blocks nondeterministic.
- `POCKET_LORA_AMD=0` turns the AMD kernels off for A/B comparisons.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<../serving-system/batched-unmerged-multi-lora.md>)
- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)

<!-- END GENERATED REFERENCES -->
