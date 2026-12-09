---
id: xqa-stage-split-attention
name: "XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup,
  IO warps"
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Split a verify-attention CTA's warpgroups by pipeline stage (one does QK, mask, softmax and
  the P store; one does V transpose, O rescale and PV; four warps load) instead of by KV head, as
  TensorRT-LLM's XQA mha_sm90 spec-dec kernel does, so no thread holds both S and O and two CTAs fit
  per SM; the Muse team priced it from static SASS counts and did not build it.
hardware:
  - H200 (sm_90a)
hardware_features:
  - FP8 E4M3 wgmma (QGMMA.64x64x32)
  - warp specialization
  - LDSM.16.MT88.4 + STSM.16.M88.4 transpose
  - register-limited occupancy
model_features:
  - GQA with 8 query heads per KV head
  - FP8 E4M3 KV
  - 8-token speculative verify (M = 64 = 8 tokens x 8 heads)
  - head dim 64
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention board)
bottleneck: compute
related:
  - two-warpgroups-per-kv-head-alternate-stages
  - fp8-v-transpose-for-pv-wgmma
  - fp8-wgmma-attention-sm90
  - fa3-intra-warpgroup-pipelining-pingpong
  - decode-attention-instruction-diet
  - mufu-ex2-bound-hd64-attention
  - split-kv-multi-query-verify-attention
  - last-arriver-split-merge-ticket
  - verify-attention-negative-results
  - kv-head-pair-full-cache-line
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "Not built. Static SASS: XQA's QK+softmax warpgroup alone is 53 instructions per key-head
      and its PV warpgroup about 114, against 34.8 for the whole of our v7 kernel, so the split was
      predicted to add instructions to an issue-bound kernel"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: XQA not usable with the layer's page_size 1 cache
lineage:
  origin: NVIDIA TensorRT-LLM XQA kernel, cpp/kernels/xqa/mha_sm90.cu with SPEC_DEC (Apache-2.0), read
    at the tested revision
  credit:
    - NVIDIA TensorRT-LLM team
    - the project's Muse Research agent (build and SASS counts)
    - Muse Dev 3 (pricing and kill)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
---

## What it does

Speculative verify attention scores a short block of draft tokens against the whole KV cache. On the Muse attention
board the verify tile is 64 rows: 8 draft tokens times the 8 query heads that share one KV head. After the switch
to FP8 `wgmma` and the `vt-ldsm` V transpose, batch-32 full-context verify ran at about 32% of HBM bandwidth and was
issue-bound on one serial chain per warpgroup (gather issue, QK, transpose, softmax, PV, wait).

TensorRT-LLM's XQA kernel for Hopper has a spec-dec mode built for exactly this 64-row tile. Instead of giving each
warpgroup a KV head and the whole chain, it gives each warpgroup one pipeline stage. While one warpgroup runs the
softmax for key tile i+1, the other runs the V transpose and PV for tile i, so the MUFU/FMA-heavy work and the
LDSM/PRMT/wgmma-heavy work interleave on the same schedulers.

## How it works

XQA `mha_sm90.cu` compiled with `SPEC_DEC` sets `Q_HEADS_PER_CTA 64`, which is the M = 64 tile. TensorRT-LLM's
JIT path picks it for every FP8-KV spec-dec call on sm_90 (`getKernelMTileSize` returns 64 when QGMMA is
supported). The grid is `{ceil(q_len/8), nbSubSeq, Hkv x B}` with 384 threads per CTA in three roles:

- warpgroup 0: QK `wgmma`, the causal mask, the online softmax and the store of P as E4M3 into shared memory;
- warpgroup 1: the V tile transpose, the O rescale and the PV `wgmma`;
- 4 IO warps: load Q, K and V.

Each warpgroup holds a single 64 x 64 fp32 accumulator (S in WG0, O in WG1), never both. The Research build
(`-DSPEC_DEC=1 -DHEAD_ELEMS=64 -DHEAD_GRP_SIZE=8 -DCACHE_ELEM_ENUM=2 -DTOKENS_PER_PAGE=16
-DPAGED_KV_CACHE_LAYOUT=1 -DINPUT_FP16=0`) compiled to 59 registers with no spills, so 2 CTAs (24 warps) fit per
SM, with 4 `QGMMA.64x64x32.F32.E4M3.E4M3` per tile (2 QK, 2 PV). The WG0 loop holds 32 MUFU.EX2, about 36 FMNMX
and 16 F2FP per 64 keys per warp (static, including mask branches). Splits are merged by the last CTA after a single
`atom.acq_rel.gpu.global.inc.u32` ticket whose bound `nbSubSeq-1` makes it wrap to 0, so the semaphore resets
itself for the next launch with no memset; partials are stored as bf16/fp16, not fp32.

The spec-dec split count (`computeMultiBlockCountSpecDec`) takes the largest power of two at most SMs/(B x Hkv),
capped at 64, and returns 1 when B > 32 or the history is under 2048. On 132 SMs with Hkv = 2 that is 64 splits at
B1, 4 at B16 and 2 at B32, always 128 CTAs in one wave. Key tiles of 64 are interleaved across splits (split s
takes tiles s, s+n, s+2n). Each CTA keeps only 16 KB of K and V in flight (2 x 64 x 64 B each), far below the
Muse kernel's 128 KB per SM.

The plan the Research agent wrote for a port (verify only, recorded as planned before Dev 3's kill): WG0 runs QK, softmax and the P store; WG1 runs
transpose, rescale and PV; 1-4 gather warps run the team's existing `cp.async` gather path. Kill tests before any
timing: ptxas must report at most 64 registers at 384 threads (2 CTAs per SM); then batch-32 verify full must drop
below 260 us, the same line as the team's earlier warp-specialized attempt.

## Why it fits the hardware and the model

The appeal was occupancy and pipe mix. The team's own warp-specialized attempt (FA_VARIANT v6) split by KV head,
so each consumer held S, O and Q, needed about 128+ registers and ran 1 CTA per SM; it measured 749.0 us at v32
full against 252.05 us for the shipping v5, and 265.73 us at v16 against 126.36 us for v7 (the shipping v16 variant
then; Dev 4's FA_VARIANT sweep, not paired or repeated). Splitting by stage instead
caps each thread at one accumulator, which is what lets XQA reach 59 registers.

What killed it is that the Muse kernel was issue-bound and XQA spends more instructions per unit of work. XQA owns
one head per CTA; the Muse kernel owns a KV-head pair (full 128-byte FP8 rows, page size 1) with one warpgroup per
head. Static counts from Research's cubins put XQA's QK+softmax warpgroup at 53 instructions per key-head and its
PV warpgroup at about 114, while all of v7 was 34.8. Moving the Muse kernel to XQA's structure would buy overlap by
adding issue slots, on a kernel whose limit was issue slots. XQA also does not support page size 1
(`TOKENS_PER_PAGE` in {0, 16, 32, 64, 128}), so it is a scheduling reference here, not a bandwidth reference.

The stage split would make more sense where the per-warpgroup chain is long and the kernel is latency-bound with
spare issue slots, or where register pressure is what limits occupancy.

## Results

| project | status | conditions | result |
|---|---|---|---|
| muse-kernel | rejected, not built | H200, verify full, static SASS from the Research build of XQA at d7ec5162 | XQA QK+softmax WG 53 instr per key-head, PV WG ~114, vs our v7 total 34.8; ledger row "KILL (not built): XQA stage split ... adds instructions; verify full is issue-bound" |
| muse-kernel | related kill | H200, B32 verify full, v18 kind 0, Oct 24 | a producer-warpgroup variant (producer4: 640 threads, consumers 112 registers, producer 24) measured 254.9 vs control 242.0 us; producer3 hung because `setmaxnreg` draws from the CTA's own register pool |

A different XQA mechanism did match something that shipped: XQA's `transposeVTile` (LDSM.16.MT88.4 + 2 PRMT +
STSM) writes P in the permuted key order the transpose leaves instead of un-permuting O. Dev 1's `vt-ldsm`
transpose, built around the same time, uses the same mechanism (RESEARCH.md says so after the fact) and took v32
full 300.8 -> 287.1 us (board 1.659x -> 1.695x); see [fp8-v-transpose-for-pv-wgmma](<./fp8-v-transpose-for-pv-wgmma.md>).

**Muse decode layer (Nov 2, 2026).** A probe of the installed Hopper XQA rejected page_size 1; it accepts only 16, 32, 64 and 128, so it could not serve the layer's paged cache as laid out.

## Tradeoffs and pitfalls

- Compare instruction counts per unit of work (per key-head), not per loop, and use ncu
  `sass__inst_executed` per opcode for the real comparison; static counts include cold branches. The Research note
  says this explicitly.
- Register budgets for warp-specialized layouts are per CTA. At 384 threads, 64 registers is the ceiling for 2 CTAs
  per SM; at 640 threads, `setmaxnreg` cannot hand out more than the CTA was launched with.
- Overlap between warpgroups only pays if the kernel has idle issue slots. Dev 4's ablation had shown the binding
  term was overlap of loads and compute, but Dev 3's pricing showed this particular route paid for overlap with
  more instructions than it saved.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)

## Related techniques

- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [FP8 V transpose for the PV wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<./mufu-ex2-bound-hd64-attention.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)

<!-- END GENERATED REFERENCES -->
