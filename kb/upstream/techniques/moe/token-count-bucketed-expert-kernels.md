---
id: token-count-bucketed-expert-kernels
name: Token-count-bucketed expert kernel specializations
category: moe
secondary_categories:
  - gemm-gemv
  - launch-fusion
  - low-level-gpu
summary: Sort each layer's expert work by tokens per expert into a few buckets (for example <= 8,
  9-16, > 16, or 1..4 token tiles) and run a kernel compiled for that bucket's exact width over a
  compacted list, so empty blocks never launch and empty token tiles never issue MMA instructions.
hardware:
  - V100-SXM2-32GB (sm_70)
  - H200 SXM (sm_90a)
hardware_features:
  - compile-time template specialization
  - predication vs branching of HMMA/LDS
  - one block per SM at 66 KB shared tiles
  - device-side work counts
model_features:
  - MoE with skewed tokens per expert
  - many experts with few tokens and a few hot ones
  - top-8 of 256 routing
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark challenge model (Open Kernel Challenge moe_w4a16 / decode_layer)
bottleneck: latency/launch
related:
  - size-dispatched-moe-paths
  - per-expert-token-tile-selection
  - compile-time-shape-specialization
  - per-format-kernel-specialization
  - dense-per-expert-host-dispatch-tables
  - device-side-counting-sort-route-grouping
  - hot-expert-grid-split
  - unique-expert-dedup-token-grouping
  - verify-emitted-code-before-inferring
  - stream-k-weight-streaming-moe
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "vcompact: vlut_cb3_n4 9.5 -> 2.8 ms per 64-session step; vbuckets (ae53f6d, with attention
      row spreading): one session 29.4 -> 23.0 ms per step, 64 sessions unchanged at 50.7 ms; 8x
      V100-SXM2-32GB"
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: v16 T1..T256 40.0/92.3/134.4/199.3/265.2/343.8 -> 39.9/92.2/127.2/152.0/208.3/272.5 us on
      H200, board 1.9946x; nt4 fastest at T128 (146.7 vs nt1 183.3 us); v49 plans +2.84%
lineage:
  origin: Original in each project. Volta's bucketing was designed in the Volta Main Claude session
    (commit messages bd68b06, ae53f6d). The NTR compile-time K-loop was found by a Muse Spark Dev
    worker from ncu per-opcode counts in the project's mechanism lab. The MAIN / TINY / TINY2 / MID
    build split comes from vjeux's okc-2026 base.
  credit:
    - project contributors (Volta Main session)
    - the project team Muse Spark Dev workers (Dev 4 owner, Dev B, Dev 5)
    - vjeux (Christopher Chedeau)
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

In a MoE layer the number of tokens per expert varies from 0 to hundreds within one step. A single kernel sized for
the worst case wastes work in two ways: it launches blocks for experts that have no tokens (or too few to fill the
tile), and inside a block it issues MMA and shared-memory loads for token tiles that are empty, because the compiler
predicates guarded instructions instead of branching around them. Bucketing fixes both. Once per layer, expert work
entries are sorted into a few buckets by token count; each bucket gets its own kernel (or template instance) with the
exact token width compiled in, and each kernel walks only its bucket's compacted list, whose length lives on the
device.

## How it works

Volta (8x V100, DeepSeek-V4.1-Flash, many concurrent sessions). Each layer has per-GPU expert work lists of 32-byte
entries `(..., expert)` with a per-expert token count `cnt[e]`. `vbuckets` (one block per list, 256 threads) reads
every entry once and appends it with a shared-memory `atomicAdd` to one of three compacted lists: `c <= 8`, `9..16`,
or `> 16`, dropping entries with `c == 0`; the bucket lengths go to `nout[3b + j]`. The n1 / n2 / n4 kernels (1, 2 or
4 token sub-tiles) then run over their own bucket only, looping `blockIdx.y` over the device-side count. `vcompact`
does the same for one threshold: it gathers entries with `cnt > lo` into a dense list and writes `*n_out`, used before
the big-tile n4 launch, whose 66 KB tile allows only one block per SM, so every empty block it scheduled cost real
time (~120 us per launch). `VOLTA_LUT_BLOCKS` (default 8) sets how many blocks per SM the `<= 16` token buckets aim for.

Muse v16 (H200, NVFP4 W4A16 MoE). The old K loop unrolled `nt = 0..NT-1` token tiles with `nt < ntiles` guards on every
fragment load and MMA. ncu per-opcode counts showed four HMMA token tiles issued per weight fragment at T256 against
an average of about 2.1 useful ones: the guards were predicated, so false-predicate HMMA and LDS still occupied issue
slots. v16 instantiates the K loop for compile-time `NTR = 1, 2, 3, 4` and dispatches once per work item, so the
selected loop body contains only the token tiles that exist.

Muse per-T plans (decode_layer). Each work item covers `nt` 32-row token groups (nt1 / nt2 / nt4) with an optional K
split (ks1 / ks2), and the plan is chosen per decode or verify M. Plans in v49: KC1 / KC2 = 256, S = 4, with M = 1 on its
own bitroute kernel pinned to 512 / 3.

Muse build split (vjeux base). Four compile-time builds, MAIN / TINY / TINY2 / MID, are chosen by token count, and the
large batch switches to the RS-wgmma WGS path for the main band. Each specialized build has data preconditions: TINY and
TINY2 trap if any job is fat (`cnt > 8`), and the PRMT-based scale decode (PRMTSC) needs every E4M3 scale byte in
`0x08..0x7E` or MAIN falls back.

## Why it fits the hardware and the model

Skewed routing means most experts get few tokens and a few get many. On V100, where the large tile limits occupancy
to one block per SM, an idle block is as expensive as a working one, and thousands of them were scheduled per launch:
one session's step was dominated by ~5,700 mostly idle expert blocks. On H200 the issue is instruction issue, not
scheduling: the W4A16 MoE consumer is issue-sensitive (decode of 4-bit weights costs ~20 instructions per word), so
false-predicate HMMA slots directly cost time. Compile-time widths also let the compiler allocate registers for the
real tile count. When nearly all experts land in one bucket (large batches with balanced routing), bucketing adds a
pass and buys little.

## Results

| Project | Change | Conditions | Result |
|---|---|---|---|
| volta | vcompact before the n4 launch ([revision omitted]) | 8x V100-SXM2-32GB, 64-session step | vlut_cb3_n4 9.5 -> 2.8 ms per step |
| volta | vbuckets plus attention rows per block 32-160 (ae53f6d) | one session | 29.4 -> 23.0 ms per step; 64 sessions unchanged (50.7 ms); KL 0.127 |
| muse-kernel | NTR = 1..4 compile-time K loop (v16, [revision omitted]) | H200, T = 1/8/16/32/128/256, four seeds, 40 reps | 40.0/92.3/134.4/199.3/265.2/343.8 -> 39.9/92.2/127.2/152.0/208.3/272.5 us; local geomean 1.143x |
| muse-kernel | same, board | saved v16 job 0fb19a14 | 1.9946x, +14.7% over the separate v15 receipt (not a paired A/B), closing 43% of the gap to the 2.33x leader |
| muse-kernel | nt1 / nt2 / nt4 / nt4 ks2 at T128, published router | H200, judge timing | 183.3 / 155.7 / 146.7 / 146.4 us |
| muse-kernel | same at T256 | | 324.8 / 259.4 / 231.5 / 232.2 us |
| muse-kernel | same under router seed 4242, T128 / T256 | | nt4 still fastest: 162.8 / 245.8 us (nt1 225.0 / 385.7) |
| muse-kernel | nt8 | | dies of register spills |
| muse-kernel | v49 plan set vs v41 | decode_layer | +2.84%, scored 1.893x (CI 1.864-1.921) |
| muse-kernel | nt2 rider at m <= 32 (v76m vs v76) | d32 sliding | x0.990 (155.26 vs 154.04 us): killed |

## Tradeoffs and pitfalls

- Count compiled instruction positions and issued instructions, not useful predicated-on operations (mechlab LESSONS
  6c). A useful-work HMMA model said the old loop was fine; per-opcode issue counts showed the waste.
- Specialized builds have data preconditions. TINY / TINY2 must never see a fat job, and the PRMT scale decode needs
  scale bytes in range; keep a general fallback path and check preconditions on device.
- A bucket kernel with a large tile must not launch over the uncompacted list: at one block per SM, empty blocks cost
  the same as full ones (~120 us per launch on V100).
- More token groups per item stops paying where registers run out (nt8 spilled).
- Time plans over many routings, never one draw. build_moe4242.py first timed only `runs[0]`, one routing per router;
  its "+11% / +6% slower under seed 4242" was one draw against one draw and was withdrawn after timing 8 routings.
- Token-group plans do not address route-proportional cost (per-route gathers, `inter` and `y` rows). Under seed 4242
  local routes rose 27 to 36% while the 32-row item count stayed flat, and no plan change helped; the first reading
  that the MoE got slower because cost follows routes was withdrawn once 8 routings showed v72's MoE flat under 4242
  (T128 166.5 -> 161.7 us, T256 247.8 -> 248.6 us).
- vbuckets appends with shared-memory atomics, so entry order inside a bucket is not deterministic; results are
  unaffected only because each expert's work is independent.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Compile-time specialization of launch shapes and kernel variants](<../low-level-gpu/compile-time-shape-specialization.md>)
- [Compile the expert GEMV body separately per weight format](<../gemm-gemv/per-format-kernel-specialization.md>)
- [Dense per-expert host dispatch arrays instead of ordered maps](<./dense-per-expert-host-dispatch-tables.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)

<!-- END GENERATED REFERENCES -->
