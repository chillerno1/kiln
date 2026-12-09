---
id: attention-prologue-load-hoisting
name: "One-pass attention prologue: issue every sequence-independent load at kernel entry"
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: At batch 1 a decode/verify attention call is a chain of dependent HBM trips (seq_lens ->
  page table -> K/V rows), so issue seq_lens first and every load that does not depend on it (q/k/v
  rows, positions, inv_freq, scales, cache_loc) at kernel entry, do the QK-norm from registers with
  4 lanes per row, speculate the sequence length from the page-table width to overlap the page-index
  loads with seq_lens, and do the partition math in one warp, so only the unavoidable chain stays
  serial.
hardware:
  - H200 (sm_90a)
hardware_features:
  - HBM dependent-load latency ~350-470 ns per trip
  - __ldg uint4 vector loads
  - warp shuffle reductions and prefix sums
  - prefetch.global.L2
  - atom.add.release.gpu
  - 64B shared-memory swizzle
model_features:
  - QK-norm before RoPE
  - sliding window + full layers
  - FP8 E4M3 paged KV with page size 1
  - new K/V rows written by the same call
  - gated attention output
  - verify q_len 8
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
bottleneck: latency/launch
related:
  - in-kernel-globaltimer-phase-stamps
  - release-atomic-instead-of-threadfence
  - paged-kv-page-table-ring-lookahead
  - batch1-sliding-verify-one-tile-per-cta
  - two-warpgroups-per-kv-head-alternate-stages
  - pdl-in-decode-attention
  - attention-kv-pipeline-stage-tuning
  - instruction-cache-hot-code-budget
  - lab-to-engine-transfer-pitfalls
  - xqa-stage-split-attention
  - match-reference-rounding-points
  - cooperative-finalize-grid-barrier
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "judge_like 12 shapes: v1 sliding 12.65/12.23 -> 11.06/10.80 us, d1 sliding 8.35/8.02 ->
      7.33/7.32 us; score x1.944/1.958 -> x2.036/2.043 (+4.6%)"
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "named the main attention gap between vjeux and the team: vjeux 2.581 vs ours 2.481 (+4.0%)
      together with per-shape tuning"
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "q_len 1: removed a 1.18 us gap between prefix sums and segment list (vjeux); port to q_len
      8 (FPART8) rejected 0.983/0.994"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: parallel prep helpers 0.955/0.939; fused TMA staging 0.9995; query 2D TMA 1.005 standalone
      but 0.9965 in worker; early gate prep 1.04 standalone but 0.94-1.005 in worker; BF16 tensor
      RMS 0.953/0.925; QDIR4 0.995/0.991
lineage:
  origin: The one-pass prologue (attempt B) is original to the project's Muse kernel team (Dev 3, on a
    Research pass-2 recommendation that cited TensorRT-LLM XQA's IO warps loading Q/KV up front and
    the SGLang Helion megakernel recomputing only its own rows). The speculative sequence length and
    the warp-0 partition (FPART/PTPF/EARLYBAR) are vjeux's (okc-2026).
  credit:
    - the project's Muse kernel team (Dev 3, Research)
    - vjeux (Christopher Chedeau, okc-2026)
    - NVIDIA TensorRT-LLM XQA (precedent)
    - the project's swarm agents (rejected variants)
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/vjeux/okc-2026
---

## What it does

A batch-1 decode or verify attention call over a paged KV cache moves little data (about 0.5 MB on a sliding layer)
and is bound by latency: the kernel cannot read K/V rows until it has the page indices, and it cannot compute which
page indices it needs until it has the sequence length. Each dependent HBM trip costs about 350-470 ns on H200
(about 690 cycles idle, 930 under load). The first versions of the team's fused kernel had more dependent trips than
necessary: positions, inv_freq and the k/v scales were loaded after the page-table barrier, and Q/K/V rows were
staged through shared memory for normalization.

The technique is to make the prologue one pass: issue seq_lens first and every load that does not depend on it at
kernel entry, issue the K/V row gathers before the QK-norm math, and do the norms from registers. vjeux went one
step further and speculated the sequence length so the page-index loads go out in the same trip as seq_lens, and he
moved the partition computation to one warp so it stops costing a block barrier.

## How it works

**Entry loads (team, ee5b22252).** At entry thread groups issue, without waiting: `seq_lens[b]`, the new q/k/v rows of
the call, positions and `inv_freq` for RoPE, k_scale and v_scale, and `cache_loc` (where the new K/V rows go). Only
the page-table reads wait for seq_lens, and only the K/V gathers wait for the page table. Row gathers for the window
are issued before the QK-norm math starts so they overlap it. CTAs that hold no new keys skip the new k/v rows
entirely (`need_new = chi > seq`).

**Norms from registers, 4 lanes per row (bf25d3ac4).** Rows [0, 16L) of the input are q, then k, then v. Four lanes own
one row, each holding 16 dims as two `uint4` `__ldg` loads, so the norms take 3 passes instead of 5 and need no
shared-memory staging. RMS uses two `__shfl_xor_sync` reductions inside the 4-lane group. All passes compute before
any store so their latencies overlap. Queries are written as E4M3 into a 64B-swizzled shared tile per KV head. A
stock-compatibility mode rounds normalized rows to BF16 before RoPE and again before the E4M3 cast, matching SGLang's
FusedQKNorm. The same commit made the split arrival counter release-ordered (`atom.add.release.gpu`) instead of a
fence plus atomic, which cut the pre-spin fence from 0.7 to 0.1 us (see [release-atomic-instead-of-threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)).

**Speculative sequence length (vjeux, MODE|8 builds).** SGLang's FA3 backend builds
`page_table = req_to_token[req_pool_indices, :max_seq_len_k]` (flashattention_backend.py, init_forward_metadata), so
with one request its row is exactly seq_len + q_len wide. The width is a tensor shape, known on the host. The kernel
sets `seq = max_pages - L` speculatively and issues the window's page-index loads in the same trip as
`seq_ld = __ldg(seq_lens + b)`. Before any K/V address or softmax work, `segment()` compares the real length; on a
mismatch it returns false (nothing global has been written yet) and the loop re-runs with the real length. The host
picks these builds only for one request with page size 1 (`B == 1 && P == 1 && max_pages >= L`). It removes one
dependent trip, about 0.5 us, from the batch-1 chain.

**Warp-0 partition and early barriers (vjeux FPART, PTPF, EARLYBAR, q_len 1 flat kernel).** In flat grids (up to 32
requests), warp 0 computes the CTA's key range and segment list right after its shuffle prefix sums, instead of an
all-thread binary search or a serial scan by thread 0, which saves a block barrier; v288 had spent 1.18 us between
the prefix sums and the segment list. PTPF has warp 0 prefetch the first segment's first STAGES tiles of page indices
into L2 (`prefetch.global.L2` on 128 B lines) as soon as the segment list is known, so producer index loads hit L2.
EARLYBAR initializes the first segment's stage mbarriers at kernel start, in the shadow of the seq_lens load.

**Two dependency chains (attempt C, KH).** On top of attempt B, Dev 3 split the softmax/accumulate chain of v1 full
into two independent chains for ILP (see [two-warpgroups-per-kv-head-alternate-stages](<./two-warpgroups-per-kv-head-alternate-stages.md>)).

## Why it fits the hardware and the model

The Muse model normalizes q and k (QK-norm) before RoPE and writes the new K/V rows of the call into the cache, so the
prologue has real work (norm, RoPE, FP8 quantize, cache store) that can hide the page-table trip if it is issued
early. Page size 1 means one page index per key, so the window's page indices are one contiguous range of
the page table whose position depends only on seq_len, which is what makes speculation from the table width
possible. At batch 16-32 these trips overlap across CTAs and requests, so the gain shrinks; at batch 1 every trip is
on the critical path.

## Results

| change | conditions | result |
|---|---|---|
| attempt B (ee5b22252 + bf25d3ac4) | H200 judge_like, 12 shapes, two rounds | verify 1 sliding 12.65/12.23 -> 11.06/10.80 us; decode 1 sliding 8.35/8.02 -> 7.33/7.32; verify 16 sliding 17.55 -> 15.83; verify 32 sliding 23.32 -> 20.61; decode 16 sliding 10.66 -> 9.03; decode 32 sliding 12.96 -> 11.38; verify 16 full 136.0 -> 130.5; verify 1 full 19.79 -> 20.45 (slower: later counter observation in the 128-CTA spin) |
| attempt B, board | same | score x1.944/1.958 -> x2.036/2.043 (+4.6%) |
| attempt B, FA_TRACE phases | v1 sliding | "staged" stamp 2.40 -> 1.70 us; 4 lanes per row: norms-end 4.03 -> 2.66 us |
| attempt C (KH two chains) | v1 full, on top of B | -2.4 us; loop 11.27 -> 9.15 us (the model predicted ~6) |
| speculative length (vjeux) | batch-1 sliding, page size 1 | ~0.5 us per call; with per-shape tuning the attention gap vjeux 2.581 vs team 2.481 (+4.0%) |
| FPART (vjeux) | q_len 1 flat, v288 vf16 | removed the 1.18 us partition gap |
| FPART8 port to q_len 8 | attn-prof, 2026-10-28 | 0.983 / 0.994: rejected; FPART+PTPF 0.988/0.991; EARLYBAR 0.986/0.989 |
| FA_DIRECT_IDX (page-table entries straight to registers) | decode 1 | kernel end 6.5 -> 7.1 us: killed |
| parallel prep helpers (512-thread prep, then 256-thread attention) | B1 verify | 0.955; without the redundant first-tile join 0.939 |
| fused 4,608-byte TMA staging of Q/K/V/gate | B1 | 0.9995 / 0.9997 |
| query-only 2D TMA | B1 full verify | 1.005 standalone; 0.9965 single-image worker, 0.9944 split-image, Quick 0.9965 |
| early FP32 gate prep with new-token CTA priority | d1 sliding | 1.04 standalone; worker 0.94-1.005; Quick 0.988 |
| BF16 tensor-core query RMS (Q*Q^T on m64n64k16) | B32/B16 | 0.953 / 0.925 (spills 2 LDL / 8 STL) |
| QDIR4 four-chain RMS reduction | sliding B1/B32 | 0.995 / 0.991 |

Speed factors are paired baseline time over candidate time; below 1 is slower.

## Tradeoffs and pitfalls

- Speculation must be verified before any global write or softmax, and a miss must be able to restart cleanly. In
  serving (not the board) the page table is a static-width buffer, so width - q_len is not the length; the serving
  port of this kernel had to drop the guess (see custom-paged-verify-attention-dflash). On the board it is a rules gray
  area: it reads a length from a tensor shape.
- ptxas will hoist q and new-row math above the speculative copies unless prevented; v298 uses a late copy of `tid`
  (OKC_LATETID) to keep the order.
- Page-table entries loaded straight into registers for the prologue stages lost 0.6 us; keep them in shared memory.
- Eight lanes per row made the norms longer than four. Removing the post-norm proxy fence changed nothing (the norm
  phase is compute time, not a fence wait).
- A prologue win can move cost elsewhere: verify 1 full got slower because the spin merge observed the counter later.
- Standalone and private gains on batch-1 shapes repeatedly failed to transfer to the single-image worker. Require
  worker agreement before keeping a prologue change (see [lab-to-engine-transfer-pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)).
- Wider prep (more threads, helper warps) does not repay one fewer query pass; the join and drain cost more.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [In-kernel %globaltimer / clock64 phase stamps per CTA](<../methodology/in-kernel-globaltimer-phase-stamps.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [PDL in decode attention and the cost of splitting attention into more kernels](<./pdl-in-decode-attention.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)
- [XQA-style stage split for FP8 spec-dec verify attention: QK+softmax warpgroup, PV warpgroup, IO warps](<./xqa-stage-split-attention.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)

<!-- END GENERATED REFERENCES -->
