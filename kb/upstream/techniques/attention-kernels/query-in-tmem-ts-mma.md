---
id: query-in-tmem-ts-mma
name: Query in tensor memory so QK^T is a TS-form tcgen05 MMA
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: "On B200 at head dim 256 an SS-form tcgen05 MMA re-reads both operands from shared memory
  every instruction, which at 64-key tiles costs as many shared-memory cycles as math cycles;
  storing the scaled 128 x 256 query tile in TMEM (128 columns beside S0, S1 and O, exactly 512)
  makes QK^T a TS MMA that reads only K, and the 64 KB of shared memory it frees holds a third K/V
  stage (Qwen3.5 9B 64K prompt: 420 -> 333 ms in attention)."
hardware:
  - B200 (sm_100a)
hardware_features:
  - tcgen05.mma TS form (A from TMEM)
  - TMEM 512 columns x 128 lanes
  - tcgen05.st
  - elect.sync
  - named barriers (bar.sync id, 64)
  - shared memory feeds tensor cores at 128 B/clk/SM
model_features:
  - head dim 256
  - long prompts (64K tokens)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - fa4-tcgen05-attention-tmem
  - two-cta-attention-pairs
  - query-in-registers-mma-fragments
  - lazy-online-softmax-rescaling
  - conditional-o-rescale-skip
  - mbarrier-ring-protocol
  - warp-specialized-attention-producer
  - gdn-tcgen05-tmem-scan-roadmap
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "B200: isolated kernel 999-1,009 -> 1,014-1,023 TFLOPS at 64K; a 64K-token Qwen3.5 9B prompt
      spends 333 ms in attention instead of 420 ms"
lineage:
  origin: Q (or most of it) in TMEM with QK^T as a TS MMA is used by DeepSeek's FlashMLA SM100 kernels
    and FlashAttention-4's flash_fwd_mla_1cta_kb64_sm100.py; the shared-memory operand-bandwidth
    argument comes from the FA4 paper and SemiAnalysis's 'Dissecting Blackwell' measurements (SS
    falls short below N = 128, TS at N = 64 ~90% of peak). Applying it to a 1-CTA head-dim-256
    kernel with 64-key tiles, the 8-warp row-sharing softmax and the third K/V stage is project
    contributors's work in pocket-engine.
  credit:
    - DeepSeek (FlashMLA SM100)
    - Tri Dao / Dao-AILab (FlashAttention-4)
    - SemiAnalysis (Dissecting Blackwell tensor cores)
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2603.05451
    - https://github.com/Dao-AILab/flash-attention
    - https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor
---

## What it does

On Blackwell data-center parts, tcgen05 MMAs take the A operand either from shared memory (SS form) or from tensor
memory (TS form); B always comes from shared memory. An SS MMA re-reads both operands from shared memory on every
instruction. Shared memory feeds the tensor cores at 128 B per clock per SM, and at head dim 256 with 64-key tiles
that feed, not the math, is the limit.

Putting the query tile in TMEM turns QK^T into a TS MMA that reads only K from shared memory. TMEM has 512 columns
per CTA, and at head dim 256 a 128-row query tile in bf16 pairs takes 128 columns, the two score tiles S0 and S1
take 64 each, and O takes 256: exactly 512. The 64 KB of shared memory Q used to occupy becomes a third stage of
keys and values.

## How it works

**The budget (per 64-key tile, 128 query rows, before the change).** QK^T is 16 MMAs of 128 x 64 x 16, each reading
4 KB of Q and 2 KB of K: 768 shared-memory cycles against 512 math cycles. PV reads 8 KB of V per step: 256 cycles
against 512 math. Total 1,024 shared-memory cycles for 1,024 math cycles, no slack. Experiments agreed: removing the
global loads (992 TF) or the exponentials (941 TF) did nothing, while 128-key tiles without loads, whose operands
are balanced, reached 1,500 TF. With Q in TMEM, QK^T drops to ~512 shared-memory cycles per 1,024 math.

**TMEM layout.** 128 lanes = 128 query rows. Columns 0-127 hold Q as bf16 pairs, S0 and S1 start at column 128,
O at column 256.

**Warp roles.**

- Warps 0-7, softmax: warps w and w + 4 share rows 32 (w % 4) .. +31, each taking half of a tile's 64 columns.
  They first stage their half of each row's scaled queries into TMEM with `tcgen05.st.sync.aligned.32x32b.x16`
  (the softmax warps already hold the scaled Q row). Per tile they compute the row max as a tree, swap it with the
  partner half at a named barrier (`pair_sync`: `bar.sync id, 64`), write probabilities as bf16 over the upper half
  of the same S tile (P), and rescale their own half of O only when a row's max rises past 2^8 (FA4's lazy
  threshold). They write the output last.
- One MMA warp issues QK^T (TS: Q from TMEM, K from shared) and PV through `elect.sync`.
- Producer warps fill three stages of 64 keys and 64 values (192 KB of shared memory), laid out as 4 chunks of 64
  columns with 128-byte swizzle. A stage is free once the MMA commit arrives on its empty barrier.

The `pair_sync` doubles as a hazard guard: both halves must have read S before either writes P over it. The parity
wait on PV is exact because PV two tiles back was issued before this tile's scores.

## Why it fits the hardware and the model

The trick needs three things: an operand that is reused across the whole key loop (Q is), an MMA form that can read
it from somewhere other than shared memory (tcgen05 TS), and enough TMEM columns to hold it next to the
accumulators. Head dim 256 is the case where SS shared-memory traffic per MMA is largest, and the same 256 makes the
column budget come out to exactly 512 at 64-key tiles. At 128-key tiles S0/S1 would need 256 columns and Q no longer
fits; that design point uses 2-CTA pairs (`cta_group::2`, M = 256 across the pair) instead, as FA4 and cuDNN do.

Hopper has no TMEM; its closest equivalent is the wgmma RS form with A in registers, which costs register pressure
(see the register-resident query page).

## Results

B200, pocket-engine, Qwen3.5 9B shapes at head dim 256:

| measurement | before | after |
|---|---|---|
| isolated kernel at 64K | 999-1,009 TFLOPS | 1,014-1,023 TFLOPS |
| attention time in a 64K-token 9B prompt | 420 ms | 333 ms |
| kernel with loads removed | | 1,289 TFLOPS |

The isolated number barely moved while the end-to-end attention time fell 21%. The no-load experiment placed the
next limit in K/V loading: each SM takes in 64 KB per 64-key tile for 128 query rows, which is what pairing CTAs
(cta_group::2, 256 rows per K/V byte) halves.

## Tradeoffs and pitfalls

- The column budget is exact at head dim 256 with 64-key tiles. Larger key tiles, a third score buffer or a wider
  head do not fit; plan TMEM columns before shared memory.
- The softmax now becomes the limit, so the work was split: each row's 64 columns across two warps that exchange
  maxima at a named barrier, with lazy rescaling so the halves rarely need to agree on a new max.
- ptxas wraps tcgen05 instructions issued under a plain `if (lane == 0)` in `ELECT ... BRA.U.ANY` loops over active
  lanes; issue them from `elect.sync` instead.
- Writing P over the upper half of the S tile it came from saves TMEM columns but needs the barrier that guarantees
  both halves finished reading S.
- An isolated-kernel TFLOPS number can hide the gain; measure the attention time inside the real prompt.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [Dissecting Nvidia Blackwell - Tensor Cores, PTX Instructions, SASS, Floorsweep, Yield](<https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor>)

## Related techniques

- [FlashAttention-4-style tcgen05 attention with S and O in tensor memory](<./fa4-tcgen05-attention-tmem.md>)
- [2-CTA attention pairs (cta_group::2) sharing K/V across two query heads](<./two-cta-attention-pairs.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [Lazy online-softmax rescaling with a stale max](<../numerics/lazy-online-softmax-rescaling.md>)
- [Skip the O rescale when no row max grew](<./conditional-o-rescale-skip.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [Planned fused tcgen05 GDN scan with state in TMEM](<../linear-attention-ssm/gdn-tcgen05-tmem-scan-roadmap.md>)

<!-- END GENERATED REFERENCES -->
