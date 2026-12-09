---
id: warp-specialized-attention-producer
name: Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)
category: low-level-gpu
secondary_categories:
  - attention-kernels
summary: Dedicated producer warps or a producer warpgroup issue every K/V and page-index copy
  (cp.async or TMA) into mbarrier full/empty stages while consumer warpgroups only run QK, softmax
  and PV, so wgmma consumers never stall in copy issue or address math.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
hardware_features:
  - warp specialization
  - mbarrier full/empty stages (expect_tx / complete_tx)
  - cp.async
  - TMA cp.async.bulk.tensor.3d
  - setmaxnreg
  - wgmma
  - fence.proxy.async
model_features:
  - FP8 E4M3 paged KV cache, page size 1 (Muse)
  - paged KV with 16-token pages, head dim 256 (Qwen3.5/3.8)
  - q_len 1 decode and q_len 8 speculative verify
models:
  - Muse Spark challenge model
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - setmaxnreg-producer-consumer-register-split
  - producer-warp-load-ownership
  - mbarrier-ring-protocol
  - fa3-intra-warpgroup-pipelining-pingpong
  - fp8-v-transpose-for-pv-wgmma
  - fp8-wgmma-attention-sm90
  - tma-descriptor-and-alignment-pitfalls
  - elect-sync-single-thread-issue
  - wgmma-rs-vs-ss-small-n
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: Hopper prompt attention 288 -> 330 TFLOPS on H100 for GQA groups of 4 and 6; 64k-token first
      token 2.70 s (Qwen3.5-9B) and 8.31 s (Qwen3.8-27B) vs vLLM 0.31.0 2.17 s and 6.83 s
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "part of vjeux v298, which won all 12 attention cases (+11.4% weighted locally); NP 128 vs
      256 producers: -0.7% (f16) / -0.4% (f32) time"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: v16 full 272 us best vs 163 us for the non-specialized variant 5; v32 full not in the top
      four (variant 5 307 us); kill line v32 > 260 us met
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: 284.4 vs 213.4 us at case 11 (x0.747); producer2 variants ~224 vs 213 us
  - project: muse-kernel
    status: rejected
    date: 2026-10-27
    result: "external design, lost everywhere: verify b16 236-276 vs 155 us, b32 454-532 vs 290 us, b1
      full 37-50 vs 26 us"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: "ZhimaoL's FP16-QK original: -18% time at bs16; our FP32 port: factor 0.643 (B32) / 0.633
      (B16), spills"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: 32 B chunks factor 0.959/0.981; full sector mapping 0.976/0.999 (219.74 vs 206.43 us);
      register prefetch 0.714/0.658; RS QK 0.987 (reload) / 0.943 (retained)
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "one 256-thread producer with an 8-stage ring per physical CTA, 8 instead of 16 splits:
      factor 0.754 (+32.7% whole-call time)"
lineage:
  origin: FlashAttention-3 (Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao) introduced the
    producer-warpgroup / consumer-warpgroup split with setmaxnreg for Hopper attention. The Muse
    flat-kernel variant that won (128 producer threads, producer running ahead across segments) is
    vjeux's okc-2026 work. The rejected attnx design is lee101's; the WST kernel is ZhimaoL's. The
    pocket-engine TMA-over-paged-cache version and the Muse team's own rejected variants are
    original to those projects.
  credit:
    - Tri Dao et al. (FlashAttention-3)
    - vjeux
    - lee101
    - ZhimaoL
    - alygg77 (measurements on the vjeux base)
    - pocket-engine sessions (project contributors)
    - Muse Dev 2, Dev 3 and Codex dev agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/Dao-AILab/flash-attention/tree/main/hopper
    - https://github.com/ZhimaoL/sglang
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/keell0renz/muse-open-kernel-challenge
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
---

## What it does

A Hopper attention kernel has two jobs per KV tile: move K, V (and, for a paged cache, the page indices) from HBM
into shared memory, and run QK, softmax and PV on tensor cores. In a plain kernel the same warps do both, so every
`cp.async` issue, page-table load and address computation sits in the instruction stream of the warps that should be
feeding `wgmma`. Warp specialization splits the CTA into roles. Producer warps (or a whole producer warpgroup) only
issue copies into a ring of shared-memory stages; consumer warpgroups only compute. Each stage has a "full" mbarrier
that the producer completes when the data lands and an "empty" mbarrier that consumers arrive on when they are done
with it. There is no `__syncthreads` in the main loop.

The idea is FlashAttention-3's. Across our projects it won twice and lost many times. It won in pocket-engine's
prompt (prefill) attention, where TMA makes the producer nearly free, and in vjeux's flat full-layer verify kernel for
the Muse Spark challenge, where 128 producer threads plus a `setmaxnreg` split still fit two CTAs per SM. It lost in
every Muse variant where the producer cost occupancy without giving registers back, where one producer warp had to
feed two consumer warpgroups, or where producers took over work that the consumers had been hiding for free.

## How it works

**Roles and barriers.** Launch `NT` consumer threads plus `NP` producer threads per CTA. Each stage `s` of an
`S`-deep ring has `full[s]` and `empty[s]` mbarriers. The producer loop for tile `i` waits on `empty[i % S]` (parity
from the ring phase), issues the copies for tile `i`, and arranges for `full[i % S]` to complete when they land. The
consumer loop waits on `full[i % S]`, runs QK, the online softmax and PV, then arrives on `empty[i % S]`. The
details of arrival counts, parity and early release are on [mbarrier-ring-protocol](mbarrier-ring-protocol.md).

**TMA producer over a paged cache (pocket-engine, `attn_ws_body` in `src/kernels/qwen35.cu`).** One producer
warpgroup drops to 40 registers (`setmaxnreg.dec.sync.aligned.u32 40`) and two consumer warpgroups rise to 232
(`setmaxnreg.inc.sync.aligned.u32 232`), launched as `__launch_bounds__(384, 1)`. The KV cache is described by a 3-D
tensor map `[slot][kv head][256]` that the engine state builds once per attention layer and passes by value as a
kernel argument (`Arg::Map`). Each 64-key tile is one of two mbarrier stages. For each 16-token page and each
64-column swizzle atom the producer issues one TMA box of 16 slots by 64 columns, one page per producer warp, and
the full barrier uses `expect_tx` with the byte count so TMA's `complete_tx` flips it. Pages past the end of the
context point past the map's slot range, and TMA fills out-of-bounds boxes with zeros, so the kernel needs no bounds
code for the ragged last tile. `fence.proxy.async` orders the generic-proxy writes and the async-proxy (TMA) reads
of shared memory.

**cp.async producer in a flat decode/verify kernel (vjeux v298, `Cfg<L,true>` in `muse_attention_decode.py`).**
The flat kernel processes all requests of a batch as one stream of segments. `NT` is 128 consumer threads for
`q_len 1` and 256 for `q_len 8`; `NP = 128` producer threads are added (`NTX = NT + NP`). The register split is
computed from a two-CTAs-per-SM target: `BASEREGS = 65536 / (2 * NTX)` rounded down to 8, producers get `PREGS` =
56 (`q_len 1`) or 32 (`q_len 8`), and consumers get what is left, `(BASEREGS * NTX - PREGS * NP) / NT` rounded to 8.
For `q_len 8` that is 80 base registers, 32 for producers and 104 for consumers; for `q_len 1`, 128 base, 56 and
200. Stages are 64-key tiles of 128 bytes per row (2 KV heads x 64 FP8 bytes), 8 KB per stage for K and the same
for V, three or four stages deep. The producer issues every `cp.async` K/V copy and page-index load and runs ahead
across segment boundaries into the next segment instead of draining at the end of each one. Consumers do QK,
softmax, the V transpose and PV. A `static_assert` requires `NP/8` rows per producer pass to tile the 64-row tile
exactly; otherwise rows go missing and consumers wait on the stage barrier forever.

**Producer size.** 128 producer threads is the only size that worked for vjeux's flat kernels: it covers a 64-row
tile in whole passes and fits the register file. vjeux's flag comments record 128 vs 256 producers at -0.7% (f16)
and -0.4% (f32) time. For the `q_len 8` kernel, the team's own attn-muse sweep on v298 (2026-10-27) found `NP8` of 96 or 160
fails the static_assert, 64 hangs (no output before the 1,450 s deadline), and 256 fails register allocation in
ptxas. The same sweep bounded the producer register count: `setmaxnreg` values must be multiples of 8 in [24, 256],
so `PREGS` 16, 20 and 28 fail in ptxas; `PREGS = 40` builds but runs at factor 0.68 / 0.65 (cases 9 / 11) from
consumer register starvation; 24 is neutral; and `WSMINB = 3` (three CTAs per SM) fails in ptxas.

**The rejected variants in detail.**

- *Dev 3, FA3-style `q_len 8` kernel (`fused.cu` variants 6/7, 2026-10-23).* Aimed at full verify, which ran at
  32-40% of HBM bandwidth. One producer warpgroup issues page-table loads and row gathers with `cp.async` and
  mbarrier arrivals and does the V transpose; two consumer warpgroups (one per KV head) wait on full barriers and
  release through empty barriers with no `__syncthreads`, and issue QK of stage i+1 before the softmax of stage i
  (two S accumulators). Built without `setmaxnreg`: 384 threads at about 128 registers, so 1 CTA per SM.
- *lee101's attnx.* A single producer warp runs a page-table ring and whole-row gathers of 128-byte rows, with an
  optional V convert; consumers raise their registers with `setmaxnreg.inc 112` after the role barrier and overlap
  QK of step i+1 with PV of step i. The design that survived in lee101's own repo is `attnp`, with `128 * (2 NL + 1)` threads.
- *ZhimaoL's WST.* A balanced warp-specialized verify-full kernel, balanced from batch size 5, with FP16 QK
  accumulation.
- *Producer-delivery variants on the vjeux base (swarm attempts 041713, 222355, 201028; flags PREG32/48).* Two keys
  per 32-byte chunk with 128 producers (the complete sector mapping cut DRAM sectors 41.44M -> 20.96M); a quarter of
  the DMA routed through producer registers before stage-empty (register prefetch, which donates producer
  registers); and FP8 Q kept in registers for an RS-form QK.
- *Dev 2, single eight-stage producer (S8, 2026-10-25).* Each paired CTA folds into one 256-thread producer with an
  8-stage ring and 8 instead of 16 logical splits, halving partial traffic and counter arrivals. Raw and index
  arenas are 131,072 and 4,096 bytes; active warps halve and softmax histories double.

## Why it fits the hardware and the model

Hopper `wgmma` is asynchronous and issued by a whole warpgroup, so a consumer that also issues 64-key copies and
computes paged addresses inserts serial work between MMA batches. TMA and `cp.async` do not need the issuing threads
to wait, so a small producer group can keep several stages in flight. `setmaxnreg` makes the split cheap: producers
need few registers, and consumers can take the rest for accumulators and softmax state.

It pays off when the consumer loop is issue-bound and the producer's cost (threads, registers, occupancy) is small
relative to the issue work removed. Prompt attention over head dim 256 is compute-heavy, so freeing consumers to
run back-to-back `wgmma` is worth a full warpgroup of producers. In Muse full verify (`q_len 8`, FP8 paged KV with
page size 1, so every key row is a separate gather), alygg77's measurements on the vjeux base show the kernel is
bound by per-SM consumer throughput: one CTA per SM was only 16-18% slower than two (117.0 vs 98.5 us at v16f), the
consumer loop spends 40.5% on exponentials, 17.5% on QK plus the V transpose, 12.7% on the PV warpgroup barrier and
only 12.5% on data waits. Warp specialization helps there only as much as it removes copy issue from that loop, and
it hurts as soon as it removes the second CTA per SM.

## Results

| Project | Variant | Hardware, workload | Result |
|---|---|---|---|
| pocket-engine | TMA producer WG (40 regs) + 2 consumer WGs (232 regs) | H100, prompt attention, GQA groups 4 and 6 | 288 -> 330 TFLOPS; 64k first token 2.70 s (9B), 8.31 s (27B) vs vLLM 0.31.0 2.17 / 6.83 s |
| muse-kernel (vjeux v298) | 128 cp.async producers, setmaxnreg, 2 CTAs/SM | H200, Muse attention decode board | v298 won all 12 cases; NP 128 vs 256 -0.7% / -0.4% time |
| muse-kernel (Dev 3) | producer WG + 2 consumer WGs, no setmaxnreg, 384 threads | H200, q_len 8 verify | v16 full 272 us vs 163; v32 full worse than 307 us; killed |
| muse-kernel (Dev 3) | single producer warp on v18 kind 0 | H200, case 11 | 284.4 vs 213.4 us (x0.747); producer2 ~224 vs 213 |
| muse-kernel (lee101 attnx) | one producer warp, consumers setmaxnreg.inc 112, QK(i+1) with PV(i) | H200, verify | b16 236-276 vs 155 us, b32 454-532 vs 290, b1 full 37-50 vs 26 |
| muse-kernel (ZhimaoL WST port) | balanced WS verify-full, FP32 QK | H200, B32/B16 | factor 0.643 / 0.633 (original FP16 QK: -18% at bs16) |
| muse-kernel (swarm) | 32 B producer chunks / register-prefetched KV / RS QK | H200, verify full | 0.959-0.999 / 0.714-0.658 / 0.943-0.987 |
| muse-kernel (Dev 2) | one 256-thread producer, 8-stage ring, 8 splits | H200, B16 full verify | factor 0.754 (+32.7% time) |

Factors are baseline time divided by new time, so below 1.0 is slower.

## Tradeoffs and pitfalls

- **Without `setmaxnreg` the producer costs a CTA per SM.** Dev 3's 384-thread kernel ran about 128 registers per
  thread, so only one CTA fit per SM, and the lost occupancy outweighed the overlap. Dev 3's diagnosis: the rebalance has to
  drop the producer to about 40 registers and let consumers rise (to at most about 160), and two CTAs per SM must
  still fit. vjeux's winning split gives producers 32 or 56.
- **A producer that waits serially on its own page-table load is the stall.** In Dev 3's v18 producer build the top
  stall was the mbarrier wait spin, because the producer waited on its page-table `__ldg` before issuing each group
  stage's copies. Prefetch page-table entries one stage ahead. That build was also capped at 96 registers
  (`launch_bounds` 544 rounded to 640 threads) with a 24 B spill.
- **One producer warp cannot feed two consumer warpgroups** with per-row paged gathers (lee101's own conclusion in
  his attnx notes). vjeux's winning design used a 128-thread producer group.
- **Do not move work to the producer that the consumer was hiding.** Moving the V transpose to the producer warps
  lost 0.55-0.87 us at v16f (CI below zero in 4 of 4 captures) and was neutral at v32f, because the consumer
  transpose was hidden behind QK `wgmma` latency (alygg77, on the vjeux base). lee101 found the same: "producer-
  converts-V is worse".
- **Fewer metadata words, zero spills or equal sector counts do not prove better paged-row service.** The 32-byte
  chunk variant halved DRAM sectors (41.44M -> 20.96M) and still lost (219.74 vs 206.43 us).
- **Halving active warps to cut merge traffic loses.** Dev 2's single eight-stage producer halved partial traffic
  and counter arrivals but halved active warps and doubled softmax histories, for +32.7% time.
- **Precision changes the register budget.** ZhimaoL's WST kernel is fast with FP16 QK accumulation; our FP32 port
  spilled and lost by a third. A design tuned for FP16 accumulators may not survive an FP32 accuracy requirement.
- **Producer thread counts must tile the KV tile exactly**, or consumers hang on a stage barrier that never fills
  (vjeux's static_assert; `NP8 = 64` hung).
- **TMA zero fill replaces bounds code only if the tensor map's extent ends at the real slot count.** pocket-engine
  relies on reads past the map returning zeros for pages past the context.
- **Clock-stamp profiling distorts these kernels.** Stamps spilled 128-240 B in the 104-register consumer (stamped
  runs 186 us against 100 us); use NCU PC sampling instead.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention/tree/main/hopper>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [setmaxnreg register rebalancing between producer and consumer warpgroups](<./setmaxnreg-producer-consumer-register-split.md>)
- [Which warps own operand loads: dedicated loader warps vs consumer-owned loads](<./producer-warp-load-ownership.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<../attention-kernels/fa3-intra-warpgroup-pipelining-pingpong.md>)
- [FP8 V transpose for the PV wgmma](<../attention-kernels/fp8-v-transpose-for-pv-wgmma.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [TMA usage pitfalls: alignment, swizzle boxes, descriptors, graph memory](<./tma-descriptor-and-alignment-pitfalls.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<./wgmma-rs-vs-ss-small-n.md>)

<!-- END GENERATED REFERENCES -->
