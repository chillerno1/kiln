---
id: early-smem-stage-release
name: Release a pipeline smem stage after its last shared read; separate scale ring
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - moe
summary: In a multi-stage shared-memory weight ring, signal a slot free as soon as the last
  ldmatrix/LDS from it has retired instead of after the MMA and epilogue that use the data, and move
  small block scales into their own ring so the freed shared memory buys another weight stage; both
  shorten the refill wait in weight-streaming GEMMs, with published gains of 1-6%.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - H20 (sm_90)
  - RTX 50-series / DGX Spark class (sm_120 / sm_121)
  - 4x H200
hardware_features:
  - TMA cp.async.bulk into a shared-memory ring
  - mbarrier arrive/wait for slot empty/full
  - ldmatrix / LDS.128
  - wgmma RS with wait_group
model_features:
  - NVFP4 / MXFP4 / INT4 expert weights with per-16 or per-32 block scales
  - MoE decode with few tokens per expert
models:
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - mbarrier-ring-protocol
  - ring-stage-index-and-parity-bookkeeping
  - mixed-input-rs-wgmma-mainloop
  - small-m-w4a16-cta-stage-schedules
  - cp-async-weight-staging-bytes-in-flight
  - littles-law-bytes-in-flight-weight-streaming
  - k-permuted-nvfp4-scale-layout-wgmma
  - attention-kv-pipeline-stage-tuning
  - separate-k-v-stage-barriers
  - dequant-to-smem-ss-wgmma
  - persistent-tma-mbarrier-ring-gemm-sm120
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: already frees the weight slot after the last code load; an earlier per-warp copy-out +
      last-warp-refills variant (moe3 v5) lost to the barrier-refill v4 (75.6 vs 71.9 us at v1);
      releasing WGS raw slots after the final prefetch + warp join failed correctness, and its
      repaired form lost 0.88% / 0.77% at M128 / M256; the separate scale ring is planned, not built
lineage:
  origin: "Humming (vllm-project/humming) PR #137 (merged, 2026-10-12): release each MMA stage right
    after its last shared-memory read, plus flat 64-row x 16 B weight tiles; Humming PR #172
    (closed): overlap next-fragment dequant with the current wgmma and reuse one scale conversion;
    FlashInfer PR #7542 (merged), on #6999: give K16 block scales their own two-slot ring to fit a
    fourth weight stage. FlashInfer PR #6011 releases the stage as soon as the wait inside the next
    block retires the previous tile. CUTLASS releases the previous stage after wait<K_BLOCK_MAX-1>
    in its mainloops."
  credit:
    - Humming authors (vllm-project)
    - FlashInfer contributors
    - NVIDIA CUTLASS
    - the project's Muse kernel team (PR research subagent 2026-10-29, moe-stall research
      2026-11-01, moe-2cta lane)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer/pull/6011
    - https://github.com/flashinfer-ai/flashinfer/pull/6999
    - https://github.com/flashinfer-ai/flashinfer/pull/7542
    - https://github.com/vllm-project/humming/pull/137
    - https://github.com/vllm-project/humming/pull/172
    - https://vllm.ai/blog/2026-10-21-humming
---

## What it does

A weight-streaming GEMM keeps a ring of S shared-memory stages. A producer (a TMA-issuing thread or warp) fills a
stage when it is empty; consumers wait until it is full, read their fragments out of it, decode and multiply, and
then mark it empty. The producer cannot refill a stage until it is marked empty, so whatever the consumers do between
their last read of the stage and the empty signal is time the ring loses: with S stages, only S minus the stages held
in that window are actually loading.

Early stage release moves the empty signal to the earliest correct point, right after the last `ldmatrix` or
`LDS` from the stage has completed, so the producer refills while the consumers are still decoding and running the
MMAs on data they already hold in registers. The companion trick attacks S directly: block scales are small but each
stage carries them, and giving them their own small ring frees enough shared memory in the weight ring for one more
stage.

## How it works

**Release point.** In an mbarrier ring each stage has a full barrier (producer's TMA completes the transaction count)
and an empty barrier (consumers arrive). The conventional loop arrives on `empty[s]` at the end of the iteration,
after the MMA and sometimes after an epilogue or a CTA barrier. The early-release loop arrives as soon as every load
from stage s into registers has retired:

```
wait(full[s], phase)
frag = lds/ldmatrix(stage s)        // all shared reads for this stage
wait for those loads to land         // register dependency, not an MMA wait
arrive(empty[s])                     // producer may refill now
decode(frag) ; mma(frag, acc)        // math runs on registers while stage s refills
```

The data must actually be in registers before the arrive. For RS wgmma, that means the decoded A fragment is already
built; FlashInfer's PR [#6011](<https://github.com/flashinfer-ai/flashinfer/pull/6011>) keeps a two-slot register fragment with `wgmma.wait_group(1)`, decodes k16 block b+1 while
wgmma b is in flight, and releases the shared stage as soon as the wait inside block 1 retires the previous tile.
CUTLASS's mainloops release the previous stage after `wait<K_BLOCK_MAX-1>` and never drain the wgmma pipeline inside
the loop.

**Flat tiles.** Humming [#137](<https://github.com/vllm-project/humming/pull/137>) also stores weights as flat, contiguous 64-row x 16 B tiles, so a stage's reads are a short
run of `LDS.128` that retire early and together.

**Separate scale ring.** FlashInfer's SM90 NVFP4 MegaMoE at N64 / K256 could only fit three AB stages. PR [#7542](<https://github.com/flashinfer-ai/flashinfer/pull/7542>) moved
the K16 block scales into their own two-slot ring, which freed enough shared memory for a fourth weight stage, with
byte-identical output. PR [#6999](<https://github.com/flashinfer-ai/flashinfer/pull/6999>) (underneath it) K-permutes weights in 64-wide blocks so several fragment words share
one scale / LUT row load.

**Dequant overlap and scale reuse (Humming [#172](<https://github.com/vllm-project/humming/pull/172>), closed).** Keep the live wgmma operands through the wait so the next
fragment's dequant overlaps the current wgmma, and reuse one scale conversion across adjacent K16 fragments.

## Why it fits the hardware and the model

The trick pays when the ring, not the math, limits streaming: when a stage is held for a whole unit of work (decode +
MMA + barrier) before refill, and when the stage count is capped by shared memory. Decode-time MoE with 4-bit weights
fits on both counts on Hopper: each expert has few tokens, so each stage is consumed by a lot of integer decode work
relative to its bytes, and large stages (36 KB in the moe3 v4 kernel's 2 x 36 KB ring) leave room for only a few.

It does not pay when the compute per stage is itself as long as streaming the stage. The moe3 notes measured exactly
that: with no loads at all, decode + MMA for gate/up took 39.5 us at v1 against 38.5 us to stream the weights, at about
1,700 cycles per unit against an issue bound of about 1,000 (498 instructions per warp per unit, the integer pipe ~75%
busy). Then no ring shape, early release included, can hide the math.

## Results

Published, from the PR authors (as read by the 2026-10-29 PR research subagent and re-checked on 2026-11-01 where marked):

| Change | Hardware, shapes | Result |
|---|---|---|
| Humming [#137](<https://github.com/vllm-project/humming/pull/137>) early release (checked) | SM120 / SM121 only | 1.01-1.04x |
| Humming [#137](<https://github.com/vllm-project/humming/pull/137>) flat 64-row x 16 B tiles (checked) | H200, W8A8 test shapes | 1.06x at M=1, 1.05x at M=16, 1.00x at M=256 |
| Humming [#172](<https://github.com/vllm-project/humming/pull/172>) dequant overlap + scale reuse (closed) | H20, M=32 | 3.3-4.9% faster; its own ablation credits most of it to the scale reuse |
| FlashInfer [#7542](<https://github.com/flashinfer-ai/flashinfer/pull/7542>) separate scale ring, 4th weight stage | 4x H200, T512 / T1024 | -2.75% to -3.68% time, byte-identical |

The Muse kernel team's own measurements:

| Variant | Measured | Verdict |
|---|---|---|
| moe3 v4: per-CTA TMA ring 2 x 36 KB, refilled after each unit's barrier | MoE-only 26.5 / 71.9 / 72.5 us at d1 / v1 / d16; no-math gate/up 51 us at v1 vs 38.5 for plain streaming | baseline; this is the "slot waits a whole unit" stall |
| moe3 v5: v4 + each warp copies its share of the slot to registers, the last warp to finish refills the slot (atomic) | 28.1 / 75.6 / 77.3 us (2x2), 30.3 / 76.0 / 77.0 (1x4); 16 B spill at 2x2, 178 registers at 1x4 | slower than v4 |
| moe3 v6: 1 CTA/SM, 8 math warps on mbarriers, producer warp, epilogue warp, 4-deep reduction ring | 30.6 / 81.6 / 82.5 us; warps drift and each slot advances at the slowest warp's pace | slower |
| WGS: release raw weight slots after the final prefetch and a warp join (moe-2cta lane, 2026-11-02) | fails M128 one-hot correctness (relL2 0.00553); block-fence repair passes 20 gates but M128 -0.878%, M256 -0.767%, board -0.275% | rejected, trapped |
| WGS current design | frees the weight slot after the last code load | already in place, so Humming [#137](<https://github.com/vllm-project/humming/pull/137>)'s release has nothing left to give |

The separate-scale-ring idea was ranked for the moe3 kernel ("if the TMA ring is smem-limited, split scales out and add
weight stages") but not built.

## Tradeoffs and pitfalls

- **Release only after the reads have landed.** The Muse WGS attempt that released raw slots after the final prefetch
  and a warp join failed correctness (relL2 0.00553 on M128 one-hot): the producer overwrote data a warp had not
  finished reading. Fixing it with a block fence made it correct and slower. The empty arrive must follow a real
  register dependency on every shared load from the stage, from every consumer warp counted by the barrier.
- **Per-warp release adds its own cost.** moe3 v5 had each warp copy its share to registers and the last warp refill
  the slot through an atomic. The extra registers (spills at 2x2, 178 registers at 1x4) and the atomic made it slower
  than the plain barrier-refill v4.
- **Without lockstep, the slowest warp sets the pace.** moe3 v6 removed the CTA barrier and moved to mbarriers per
  slot; the warps drifted, each TMA slot and reduction slot advanced at the slowest warp's pace, and a 4-deep reduction
  ring stalled the fast warps (an 8-deep ring took the no-math time from 49.5 to 42.6 us, still slower than v4).
- **Check whether the math alone already fills the stage time.** When decode + MMA with no loads take as long as the
  stream (39.5 vs 38.5 us in moe3), earlier release cannot help; cut instructions per weight first.
- **Measure on the target architecture.** Humming [#137](<https://github.com/vllm-project/humming/pull/137>)'s early-release gain was measured on SM120/121 only; on H200 the
  gain it reported came from the flat tile layout, and only at small M.
- **Scale ring costs barriers.** A second ring means a second set of full/empty barriers and phase bookkeeping per
  stage (see [ring-stage-index-and-parity-bookkeeping](<../low-level-gpu/ring-stage-index-and-parity-bookkeeping.md>)); it pays only when the weight ring is shared-memory-limited.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Feat/sm90 nvfp4 megamoe](<https://github.com/flashinfer-ai/flashinfer/pull/6011>)
- [feat(moe_ep): add SM90 NVFP4 x FP8 CuTe DSL MegaMoE backend](<https://github.com/flashinfer-ai/flashinfer/pull/6999>)
- [perf(moe_ep): add a separate scale ring to the SM90 NVFP4 CuTe DSL backend](<https://github.com/flashinfer-ai/flashinfer/pull/7542>)
- [perf(cuda): release MMA stages earlier and flatten native weight tiles](<https://github.com/vllm-project/humming/pull/137>)
- [perf(wgmma): reduce BF16 scale conversion and data movement](<https://github.com/vllm-project/humming/pull/172>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm.ai/blog/2026-10-21-humming>)

## Related techniques

- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping](<../low-level-gpu/ring-stage-index-and-parity-bookkeeping.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<./small-m-w4a16-cta-stage-schedules.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<../quant-weights/k-permuted-nvfp4-scale-layout-wgmma.md>)
- [KV copy pipeline depth and issue order in attention kernels](<../attention-kernels/attention-kv-pipeline-stage-tuning.md>)
- [Separate K and V readiness barriers per stage](<../attention-kernels/separate-k-v-stage-barriers.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<./dequant-to-smem-ss-wgmma.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<./persistent-tma-mbarrier-ring-gemm-sm120.md>)

<!-- END GENERATED REFERENCES -->
