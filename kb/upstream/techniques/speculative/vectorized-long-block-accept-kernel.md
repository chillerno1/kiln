---
id: vectorized-long-block-accept-kernel
name: Vectorized prefix-reduction accept/bonus kernel for wide verify blocks
category: speculative
secondary_categories:
  - sampling
  - launch-fusion
summary: In the DFlash greedy accept/bonus Triton kernel, replace the serial first-mismatch loop
  with one vector compare of drafts against target argmax plus an integer min-reduction over
  mismatch positions, only for blocks wider than 8, keeping the original unrolled loop for <=8
  tokens; on H200 the 16-token one-request kernel went from 2.323 to 1.257 us with short blocks
  unchanged within 0.56%.
hardware:
  - 8x H200 SXM (sm_90a), NVLink node
hardware_features:
  - Triton tl.min reduction across a block row
  - CUDA graphs
model_features:
  - DFlash2 greedy chain verify
  - block width 16 at one running request and 8 otherwise
models:
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter
bottleneck: latency/launch
related:
  - verify-window-by-batch-size
  - greedy-accept-sync-elimination
  - token-tree-verification
  - dflash-block-diffusion-drafter
  - cuda-graphs-per-verify-width
  - unrolled-strided-vocab-loops-batched-loads
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: 16-token one-request kernel 2.323 -> 1.257 us (-45.91%); changed widths 16/32/64 improve
      43.8-78.2%; <=8-token control within 0.56%; 432 exact cases + 2,592 graph replays pass; the
      all-shape version (8-token 1.280 -> 1.227 us, -4.09%) missed its 10% bar and was held
lineage:
  origin: Original to the Muse serving team (Dev A); the kernel being changed is stock SGLang's DFlash
    accept/bonus kernel. No outside source is cited in the notes.
  credit:
    - Dev A (Muse serving team)
    - SGLang (stock DFlash accept kernel)
  confidence: medium
  source_urls: []
---

## What it does

After a greedy verify pass, the engine has, for each request, a row of drafted tokens and a row of the target's
argmax tokens. The accept/bonus kernel finds the accepted length (the index of the first position where the draft
differs from the target), takes the target's token at that position as the bonus token, and writes the committed
length, new sequence length and the output token row. It runs once per verify cycle, on the critical path between
the target's verify pass and the next draft.

Stock SGLang does the first-mismatch search with a serial loop over block positions. For an 8-token block that is
cheap. When the Muse team moved the lone-request case to a 16-token verify block (see [verify-window-by-batch-size](<./verify-window-by-batch-size.md>)),
the loop's cost almost doubled. This change computes the accepted length in one vector step for wide blocks and
leaves the narrow-block code alone.

## How it works

One Triton program handles one request row. `cols = tl.arange(0, BLOCK_SIZE)`; `draft_mask = cols < block_size - 1`;
`candidate_tail` holds draft tokens 1..block_size-1 (the drafts proper, position 0 being the already committed
anchor). The stock kernel then walks positions:

The original serial scan maintains an accepted-token count and a boolean indicating whether the prefix is still valid. At each draft position it compares the candidate token with its target counterpart, increments only while the position is in range and the prefix remains matched, and clears the prefix flag on a mismatch.


The long-block variant keeps that loop under `if BLOCK_SIZE <= 8` and adds:

For longer blocks, load all in-range target IDs together and compare them against the candidate tail in parallel. Assign each in-range mismatch its column index; assign every other lane the sentinel `block_size - 1`. A minimum reduction over these values yields the first mismatch index, or the full draft length if none mismatches.


Every mismatch position contributes its index; positions that match, and padding beyond the block, contribute
`block_size - 1` (all drafts accepted). The min over the row is the first mismatch. The rest of the kernel (bonus id
at `target[accept_len]`, commit length `accept_len + 1`, new sequence length, output row with the bonus written at
`accept_len`) is unchanged, so the wrapper, token layout and all five output tensors stay the same. `BLOCK_SIZE` is a
compile-time constant, so the branch costs nothing at run time and the <=8 path compiles to the original
instructions (checked offline: SM90 instruction bytes match the original at 8).

## Why it fits the hardware and the model

The serial loop has a data dependency through `prefix_live` and does one pair of scalar loads per position, so its
time grows with block width. A vector compare loads the whole row once and reduces in a few warp shuffles, which is
nearly flat in width. For blocks of 8 the loop is already short and fully unrolled; the vector form saved only 4%
there. The kernel time is a few microseconds against a decode cycle of milliseconds, so this is worth doing only
because it sits on the serial critical path of every verify at one user, where the challenge scored per-cycle
latency.

## Results

All on H200 (Muse serving, Dev A), with exactness checked against CPU expectations and the original kernel:

| Variant | 8-token kernel | 16-token kernel | Verdict |
|---|---:|---:|---|
| Vector prefix for all widths (the tested revision) | 1.280 -> 1.227 us (-4.09%) | 2.322 -> 1.256 us (-45.92%) | held: missed its declared 10% bar at 8 tokens |
| Vector prefix only for widths > 8 (380fed3) | within 0.56% of original | 2.323 -> 1.257 us (-45.91%) | kept, integrated into next5l |

Widths 16, 32 and 64 improved 43.8-78.2%. The test matrix covered 12 block sizes (including 1 and non-powers of
two), 6 batch sizes, 2 integer/prefix dtype pairs, 3 changed-input states, strided prefix inputs and 3 replays per
state: 432 exact five-output cases and 2,592 CUDA graph replays, plus 21 AB/BA paired timings per cell. A CPU check
covered all 32,768 match patterns of a 16-token block. The next5l stack that shipped it scored 2.679x officially;
the kernel's own share of that is not separable.

Earlier attempts in the drafter lane on Nov 13 (stock base, lane score is the lane's composite) were rejected:
"parallel accept/bonus (first-mismatch min)" scored -5.2%, "stop accept scan at first mismatch" -1.9%, and an
accept kernel specialized on width +6.2% at acceptance 4.86 but was still rejected. The difference in the version
that survived is that it changes only the wide path and leaves the 8-token kernel's code byte-identical.

## Tradeoffs and pitfalls

- **Do not touch the shape that already works.** The all-width version made the 8-token path 4% faster, too little
  for its bar, and held the whole change back. Splitting by a compile-time width kept the measured gain and made the
  narrow path provably unchanged.
- **Prove exactness over every match pattern.** A 16-token block has 2^15 = 32,768 draft/target match patterns;
  checking all of them on CPU, then on GPU across graph replays with changed inputs, is cheap and catches off-by-one
  errors in the reduction default (`block_size - 1`) and in masking.
- **Microsecond wins need paired timing.** Gains of 1 us are below run-to-run noise of a serving benchmark; Dev A used
  21 interleaved AB/BA samples per cell and required no >5% regression in any timed cell.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels](<../low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md>)

<!-- END GENERATED REFERENCES -->
