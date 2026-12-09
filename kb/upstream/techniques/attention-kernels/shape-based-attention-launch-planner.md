---
id: shape-based-attention-launch-planner
name: Host launch planner that picks attention mode and splits from shape
category: attention-kernels
secondary_categories:
  - prefill-batching
summary: One fused decode/verify attention kernel serves batch 1 to 32, decode and verify, sliding
  and full layers by letting a pure host function of the shape and SM count choose the launch mode
  (flat equal-share, plain split-KV, per-request DSMEM clusters, cooperative finalize) and the split
  and workspace-copy counts, with a 21/22 CTA headroom so the finalize tail fits; a search found
  vjeux's plan within ~0.05% of optimal, and the serving team later rewrote it without batch-size
  literals.
hardware:
  - H200 (sm_90a)
  - any SM count (tests at 78 / 132 / 148 SMs)
hardware_features:
  - occupancy query (cudaOccupancyMaxActiveBlocksPerMultiprocessor)
  - thread-block clusters and DSMEM
  - cooperative launch residency
  - PDL
model_features:
  - sliding window 2048 plus full layers
  - q_len 1 decode and q_len 8 verify
  - 16 Q heads / 2 KV heads per GPU (one KV pair per GPU)
  - page size 1 paged KV
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention board; serving with DFlash2 drafter)
bottleneck: latency/launch
related:
  - split-kv-split-count-policy
  - split-kv-flash-decoding
  - cluster-dsmem-split-merge
  - cooperative-finalize-grid-barrier
  - fa3-split-count-override
  - batch1-sliding-verify-one-tile-per-cta
  - stream-k-flat-key-partition
  - pdl-in-decode-attention
  - device-dependent-attention-tile-shapes
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: Dev C's Jev search found v298's plan within ~0.05% of optimal over the plan fields; random
      search kept no further gains
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: 1-user cycle time -1.59% (speed3plan); 1-user wall rose 45.28% with more verifies
      (acceptance luck), so kept as cleanup with no isolated wall gain
lineage:
  origin: The planner structure (_plan with flat / split / cluster / coop modes, 2 CTAs per SM target,
    21/22 headroom, _TUNED overrides) is vjeux's (Christopher Chedeau) in okc-2026 v298, which the
    Muse team adopted as its attention kernel. Split heuristics in FlashInfer and FA3
    (num_splits_heuristic) are the background. The serving rewrite without load-level literals is
    original to the Muse serving team (Dev A, 2026-11-14), prompted by the serving rules and the
    project's patch review.
  credit:
    - vjeux / Christopher Chedeau (okc-2026)
    - Muse kernel Dev C (Jev plan search)
    - Muse serving Dev A (work-size plan rewrite)
    - Tri Dao et al. (FA3 split heuristic, background)
    - FlashInfer (split heuristics, background)
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

Decode and verify attention on the Muse boards spans very different shapes: one request with 80K keys, 32 requests
with short sliding windows, q_len 1 decode and q_len 8 verify. No single grid decomposition is best for all of them.
A short sliding request wants one tile per CTA and a single merge; one long full-layer request wants hundreds of
splits over two CTAs per SM; many full-layer requests want equal shares of all keys. Instead of separate kernels,
v298 has one kernel with several launch modes and a host function that picks the mode and its parameters from the
shape alone.

## How it works

`target = 2 * SMs` CTAs (the kernel's `__launch_bounds__` allows two per SM). `pairs` is the number of KV-head pairs
handled (1 per GPU here), `reqs = B * pairs`, `tiles = ceil(keys_max / 64)` where `keys_max` is `window + L - 1`
capped by the page table for sliding layers and `max_pages * P` for full layers. Helpers:
`_splits(tiles, quota) = max(1, min(tiles, quota))`, `_copies(n, cap) = max(1, min(n, cap))`,
`_headroom(t) = t * 21 // 22`.

| shape | mode | parameters |
|---|---|---|
| full layer, 1 < B <= MAX_BATCH | flat: equal shares of all requests' keys, one CTA pass per SM pair | `n_splits = target // pairs`, `nc = 1` |
| full layer, one request, q_len 8 | plain split-KV | `n = _splits(tiles, _headroom(target) // reqs)`, `nc = _copies(n, 8)` |
| full layer, one request, q_len 1 | plain split-KV (clusters slower here) | `n = _splits(tiles, target // reqs)`, `nc = _copies(n, 4)` |
| sliding, q_len 1, reqs < 24 | plain split-KV, one tile per CTA | `n = _splits(tiles, target // reqs)`, `nc = 1` |
| sliding, q_len 8, reqs < 16 | one tile per CTA + cooperative finalize (beats clusters) | `coop = 1` |
| sliding, q_len 8, reqs >= 16 | about one CTA per SM + cooperative finalize | quota `target` if reqs >= 24 else `SMs` |
| sliding, reqs >= 24 | plain split-KV spread evenly (clusters no longer fit) | `n = _splits(tiles, target // reqs)` |
| otherwise (mid-size sliding) | one DSMEM cluster per (request, KV pair) | `cs = 16`, halved while `reqs * cs > limit` (limit `2*SMs` for q_len 1, `SMs` for q_len 8, `SMs*15//16` when one CTA per SM since clusters of 8 fit 15 per 132 SMs), halved again while `cs > tiles`; fall back to split-KV if `cs < 4` |

`nc` is the number of workspace copies that partial results are spread over, so many CTAs reducing into one row do
not serialize on same-address `red` operations. After `_plan`, a per-shape `_TUNED` table can override fields (two
entries: `(32, 8, sliding, 1)` -> 4 splits, coop; `(1, 1, full, 1)` -> 252 splits, `nc = 8`, coop). The cooperative
finalize is enabled only when the whole grid is resident (`n_splits * B * pairs <= 2 * SMs`), and the kernel
re-checks residency. The launch-mode bitfield packs cooperative finalize and PDL bits.

**The headroom.** Per-request grids wait in-kernel for all their CTAs (a spin or cooperative finalize), so the grid
must be one wave. Running at 21/22 of the CTA target leaves room for the finalize tail and for co-resident work.

**Serving rewrite (Muse serving Dev A, 2026-11-14).** The serving rules forbid special-casing the four judged load
levels, and the old `plan()` keyed on literals (`use_pdl = batch <= 4 or batch == 16`, a `16 <= batch < 24` budget,
a split cap at `batch == 32`, the 21/22 factor "tuned on 132-SM parts"). The new rule with `CTAS_PER_SM = 2`:

- full attention over several requests: flat over every resident slot (unchanged);
- if `tiles x requests` fit the resident slots: one tile per CTA;
- else sliding: at most one CTA per SM per request (a CTA streaming several tiles gains nothing from sharing an SM);
  a lone request's full attention fills the wave;
- PDL on for every per-request grid (it fits one wave); 8 partial copies when a full-attention request has >= 8
  splits.

Against the old plan at 132 SMs it is identical at 1 / 4 / 8 / 16 sliding requests except PDL, gains PDL at 32,
halves splits at batch 9-15 and 24-31, and raises batch-1 full attention from 126 to 132 splits per half. A new
test checks at 78 / 132 / 148 SMs that every per-request grid fits one wave with PDL on and that sliding splits never
rise with requests (new plan 0 violations, old 84).

## Why it fits the hardware and the model

The plan depends only on SM count, residency and shape, which is what decides whether a spin-wait or cooperative
finalize can deadlock and whether clusters fit. Muse's per-GPU attention is one KV pair (2 KV heads), so parallelism
must come from splitting keys or batching requests, and the right split count swings from 1 to 252 across shapes.
Clusters only fit at one CTA per SM in limited numbers (8-CTA clusters: 15 per 132 SMs), which is why the planner
caps cluster count by residency.

## Results

- Muse kernel: Dev C's Jev search over plan fields found v298's plan within about 0.05% of optimal; it kept 3 small
  gains, and random search kept none.
- Muse serving: speed3plan cut 1-user cycle time 1.59%; the 1-user wall clock rose 45.28% in that run because
  acceptance changed and more verifies ran, so it was kept as a cleanup for mergeability, not as a speed gain. The
  diff is python only (SASS of every kernel identical to speed3), 6,272 bytes.

## Tradeoffs and pitfalls

- Spin-merge and cooperative modes deadlock if the grid is not co-resident. Gate them on an occupancy query and
  re-check in the kernel; lee101's merger fan-in rule carries the same warning ("Many spinning mergers deadlock when
  the grid is not co-resident").
- Batch-size literals that bracket a benchmark's load levels are a review and disqualification risk, and they
  silently mis-plan other batch sizes (batch 9-15 and 24-31 got twice the splits they should have). Derive from work
  size and SM count.
- Constants tuned on one SM count (21/22 on 132 SMs) need a test on other parts; the serving tests run 78 / 132 /
  148 SMs.
- `_TUNED` overrides are shape-specific; keep them few and re-validate when the kernel changes.
- Read the branch order, not only the comments: in the v298 source every q_len 1 and q_len 8 sliding shape returns
  from an earlier branch (`L == 1 and reqs < 24`, both `L == 8` branches, `reqs >= 24`), so the DSMEM cluster
  branch at the end is only reached for other q_len values. On the judged shapes the planner never picks clusters
  (checked against `muse_attention_decode.py` lines 3029-3060 for this page).
- A cleanup that changes splits can move end-to-end wall time through unrelated effects (draft acceptance), so
  judge it on cycle time and correctness.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<./stream-k-flat-key-partition.md>)
- [PDL in decode attention and the cost of splitting attention into more kernels](<./pdl-in-decode-attention.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)

<!-- END GENERATED REFERENCES -->
