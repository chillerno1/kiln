---
id: stream-k-flat-key-partition
name: Stream-K / LeanAttention flat equal-work key partition across the batch
category: attention-kernels
secondary_categories:
  - prefill-batching
summary: For batched decode or verify on full-attention layers, lay all requests' keys end to end
  and give each CTA of one persistent wave an equal share of the total, inserting virtual keys at
  request boundaries to charge the per-request overhead, then merge partials per request, so the
  batch no longer waits for its longest request.
hardware:
  - H200 (sm_90a)
hardware_features:
  - persistent single-wave grid (CTAs resident at once)
  - warp shuffle prefix scan (shfl_up)
  - global-memory counters and spin merge
  - "%smid"
model_features:
  - variable per-request context lengths (agentic length spread)
  - full-attention layers in a batched decode / verify step
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - split-partial-layout
  - dynamic-chunk-claiming-attention
  - flashmla-seesaw-schedule
  - last-arriver-split-merge-ticket
  - one-round-parallel-split-merge
  - stream-k-and-tile-stealing
  - instruction-cache-hot-code-budget
  - attention-cta-decomposition-variants
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "H200, SEGK virtual boundary keys (vjeux's comments): q_len 8 b16 107.4 -> 103 us, b32 187.4
      -> 184 us; q_len 1 b16 90.4 -> 88.7 us"
  - project: muse-kernel
    status: experimental
    date: 2026-10-23
    result: predicted ~5% on v16/v32 full verify (~+2% board); vjeux's flat partition shipped the same
      idea first; a later Codex fixed cross-request schedule was killed on register spills
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: v32 full 287 -> 298 us (-3.6%)
  - project: muse-kernel
    status: rejected
    date: unknown
    result: BALPART verify16/32 full 0.734 / 0.721 speedup; W0 uneven per-SM shares 0.92-0.98
  - project: muse-kernel
    status: experimental
    date: 2026-10-27
    result: "lee101: closed-form counts give the same largest chunk as an exact search over 2,000
      simulated agentic batches (B 16 / 32)"
lineage:
  origin: Stream-K (Osama et al., GEMM) applied to attention by LeanAttention (Sanovar et al.,
    Microsoft, arXiv 2405.10480), which treats online softmax as an associative reduction and lets
    splits cross request boundaries; DeepSeek's FlashMLA tile scheduler concatenates all requests'
    KV blocks the same way. vjeux (Christopher Chedeau) implemented the flat partition with virtual
    boundary keys in his public okc-2026 kernels. The Muse team designed the same static
    cross-request split independently on 2026-10-23.
  credit:
    - LeanAttention authors (Microsoft)
    - Stream-K authors (Osama, Merrill, Cecka, Garland, Owens)
    - DeepSeek (FlashMLA)
    - vjeux / @Vjeux (okc-2026)
    - lee101 (openkernels BAL/CFM)
    - alygg77 (pair-split experiment)
    - Muse team Dev 1 and Dev 3
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2301.03598
    - https://arxiv.org/abs/2405.10480
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

Ordinary split-KV attention gives every request the same number of splits. When requests in a batch have different
context lengths, the CTAs of the longest request run longest, and the whole kernel waits for them. On the Muse
attention board (H200, the Open Kernel Challenge), Dev 3 measured the cost on batch-32 full-layer verify: with the
scored "agentic" spread of lengths (74.4K to 85.7K) the kernel took 292.6-293.4 us, with every request at 80K
278.6 us, and with every request at 85.7K 296.4 us. The kernel time follows the longest request, about 5% worse
than equal lengths.

The fix treats the whole batch as one long key sequence. Concatenate every request's keys, cut the total into
equal shares, one per CTA of a single persistent wave, and let a share cross from one request into the next. A CTA
that crosses a boundary computes one partial per request it touched. After all CTAs finish, each request's partials
are merged as usual. No CTA waits for a long request, because no CTA holds more than its equal share.

## How it works

**Partition.** Let request b have `n_b` keys (context plus the new q_len tokens). With prefix sums `P_b`, the total
is `T = sum n_b`. CTA c of G resident CTAs owns keys `[floor(c*T/G), floor((c+1)*T/G))` of the concatenated space.
In the team's design (SCHEDULER.md) the unit is a 64-key stage instead of a key, so boundaries are stage-aligned
and a request's partial last stage is an ordinary short stage. G is the number of CTAs resident at once (verify:
2 per SM, 264 / heads-per-CTA; decode: 256), which keeps the spin merge deadlock-free.

**Virtual boundary keys (vjeux's SEGK).** Crossing a request boundary is not free. The CTA must stage the new
request's q (at q_len 8: RMSNorm, RoPE, ~6 us per Dev 3's trace), refill the pipeline, and write and later merge an
extra partial: ~7 us per boundary at q_len 8. vjeux charges that cost in the partition itself. The shares are cut
in a virtual key space with SEGK keys inserted before every request after the first: 600 at q_len 8, 400 at
q_len 1. They are then mapped back to real keys, so a CTA that crosses a boundary gets SEGK fewer real keys:

```
Tv = cum[B] + (B - 1) * SEGK              // total virtual keys
v0 = c * Tv / G, v1 = (c + 1) * Tv / G     // this CTA's virtual range (64-bit products)
// virtual -> real: last request b whose virtual start cum[b] + b*SEGK <= v
real(v) = min(v - b * SEGK, cum[b + 1])
```

Warp 0 computes the prefix sums of per-request key counts with one request per lane and a `shfl_up` scan, then
finds the request for each endpoint with a ballot and `__clz` (or a binary search for B > 32). Each CTA builds a
segment list (up to 64 segments) and, per segment, runs that request's prologue, KV loop and partial store.

**Partial slots without atomics (team design).** A CTA's first segment writes slot c; any later segment starts
exactly at a request start, so it writes slot `G + b`. Request b's contributors are the contiguous range of CTAs
from the one holding its first stage to the one holding its last, found by inverting `S_c`. Every CTA can compute
that range, so each request's merge knows its counter target. After each partial store the CTA issues a
`__threadfence` and increments `cnt[b]`. The merge spins until `cnt[b]` equals the contributor count. Because
counts change from call to call, the counters are reset after merging instead of being monotonic modulo counts:
the last contributor to bump `done[b]` zeroes both. A CTA merges only after all its segments' loops and stores are
done, so it never spins on a request while holding work another CTA waits for.

**Closed-form split counts (lee101's BAL/CFM).** A lighter variant keeps per-request splits but sizes them from the
total. Request b gets `nl = min(nsplit, 1 + floor(keys_b * (G - B) / K))` lanes of a `grid x NL` budget, then the
largest requests get one extra split each, ranked by exact 64-bit cross products. Every warp derives the same map.
lee101 simulated it on 2,000 agentic batches (B 16 / 32) and found it reaches the same largest chunk as an exact
search, without the search's ~9 halvings.

## Why it fits the hardware and the model

The H200 runs a batched full-layer verify as roughly one wave of 264 CTAs (two per SM). With equal splits per
request, the work per CTA is proportional to its request's length, so the spread of lengths becomes idle SM time at
the end. A flat partition makes the work per CTA equal by construction, and a single persistent wave means there
is no tail wave to quantize. The cost is per-boundary overhead, which is why it pays only when each CTA's share is
long compared with the overhead. Dev 3's estimate was a ~9.8K-key chunk per CTA, shorter than any request, so a CTA
crosses at most one boundary. Agentic serving, where batch members have very different contexts, is exactly the
case it targets. At batch 1 there is nothing to balance.

## Results

| Who | Change | Shapes (H200) | Before | After |
|---|---|---|---|---|
| Dev 3 (measurement) | length spread vs equal lengths | v32 full verify | 278.6 us (all 80K) | 292.6-293.4 us (agentic spread) |
| Dev 1 (killed) | within-request dynamic stage claiming | d16 / d32 full | 103.8 / 184.3 us | 104.0 / 186.6 us |
| Dev 3 (killed) | balanced splits: one chunk size for the batch | v32 full | 287 us | 298 us (-3.6%) |
| vjeux (shipped) | SEGK virtual boundary keys, q_len 8 | b16 / b32 full | 107.4 / 187.4 us | 103 / 184 us |
| vjeux (shipped) | SEGK, q_len 1 | b16 full | 90.4 us | 88.7 us |
| team re-measure | SEGK8 = 400 / 800 instead of 600 | verify 16 / 32 full | 99.20 / 184.56 us | 0.9901 / 0.9951 and 0.9955 / 1.0015 speedup |
| vjeux flag (rejected) | BALPART: balanced integer shares, one 32-bit division | verify 16 / 32 full | 99.62 / 183.87 us | 136.13 / 254.80 us (0.734 / 0.721) |
| vjeux flag (rejected) | W0ENABLE uneven per-SM shares 1,100-1,450 per mille | verify 16 / 32 full | 99.4-99.6 / 184.5 us | 0.92-0.998 speedup |
| team (lost) | per-request minimax warp-specialized allocation | B32 / B16 | 1.0 | 0.978 / 0.989 |

Dev 1's within-request claiming result is the diagnosis: the per-CTA finish spread at d16 (p10 71 us, max 91 us)
came from cross-request length spread, not SM-to-SM variance, so atomics and dynamic claiming were unnecessary and a
static cross-request split was enough.

## Tradeoffs and pitfalls

- **Balancing inside requests does not help.** One chunk size across the batch, rounded to whole 64-key stages with
  ~8 chunks per request, rounded the chunk back up to the old maximum, so CTAs scanned more keys (-3.6%). The fix
  has to cross request boundaries.
- **Boundaries cost a whole extra segment.** Without SEGK, CTAs that straddle two requests finish late. Tune SEGK
  per q_len; the team's re-measure found vjeux's 600 at q_len 8 at or near the optimum.
- **Partition arithmetic is on the critical path.** vjeux's balanced-integer-share variant (one 32-bit division per
  CTA, BALPART) was 27-28% slower, and a division-free 64-bit float estimate was also slower (q_len 1 b16 full +3 us,
  likely code layout). Keep the proportional `c*T/G` cut in 64-bit integers.
- **Pair imbalance on an SM is not the limit.** The two CTAs on an SM finish ~12-19 us apart because the lower
  blockIdx gets warp-scheduler priority. SM pairs are CTAs c and c+84 (from SM-ID stamps), not c and c+132. Giving
  the first-dispatched CTA a larger share through generation-tagged `%smid` registration (W0) lost 0.2-8%. alygg77's
  dynamic pair split equalized the pair (172.4 / 173.5 us), but SM finish time did not move. Per-SM throughput is
  the limit, and the registration costs more than it saves. The q_len 1 version (W0L1) cost 3 to 5 us, and uneven
  shares at whole-tile granularity (UNEV) gained nothing.
- **Generation-tagged state across launches.** Per-SM registration needs state that survives between launches. vjeux
  uses a monotonic launch counter to pick one of two state copies; the last registrant clears the previous launch's
  copy.
- **Keep the mode in its own instantiation.** The team's design builds the flat mode as a separate template
  instantiation, because code compiled into a kernel but never taken had already cost 1.5% and 6% on other shapes
  ([instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>)).
- **Registers.** A later Codex fixed cross-request schedule was killed because it spilled.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](<https://arxiv.org/abs/2301.03598>)
- [Lean Attention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers](<https://arxiv.org/abs/2405.10480>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Dynamic key-chunk claiming from an atomic counter in attention](<./dynamic-chunk-claiming-attention.md>)
- [FlashMLA seesaw schedule: two warpgroups alternate KV blocks, each owning half of O](<./flashmla-seesaw-schedule.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<../gemm-gemv/stream-k-and-tile-stealing.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)

<!-- END GENERATED REFERENCES -->
