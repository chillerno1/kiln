---
id: shared-memory-bank-conflict-avoidance
name: Shared-memory bank-conflict removal by padding or per-bank replication
category: low-level-gpu
secondary_categories:
  - gemm-gemv
summary: Pad a shared-memory row pitch or replicate a lookup table per bank to remove bank
  conflicts; in the Muse bf16 epilogue and the Volta LUT the conflicts were real in the profiler but
  the wall-clock gain was negligible, because the extra wavefronts overlapped other work; repacking
  a verify-attention K tile into SW128 rows (2x -> 1x ideal copy wavefronts) gave about 0.5% on a
  local screen.
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - shared memory banks (32 x 4 bytes)
  - shared-load wavefronts
model_features:
  - MoE BF16 pooler/unpooler projections
  - codebook (LUT) weight decode
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - route-table-bank-conflict-padding
  - byte-permute-register-lut-decode
  - ncu-executed-instruction-census
  - volta-m8n8k4-register-dequant-gemm
  - cluster-split-k-skinny-bf16-gemm
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: pitch 32 -> 36 floats removed 163,528 excess shared-load wavefronts; pooler m32 27.0 ->
      26.45 us, unpooler m32 27.35 -> 26.7 us, pooler m16 21.6 -> 21.8 us; below the 1 us bar,
      killed
  - project: volta
    status: rejected
    date: 2026-10-21
    result: "per-bank copies of the codebook table: no measurable gain on V100; replacing table loads
      with register math saved only ~12%"
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "verify-attention K tiles: two 64-byte heads in one 128-byte SW128 row took K-copy
      wavefronts from 2x to 1x ideal; B32 full local screen 1.0465 -> 1.051 vs the same control; B16
      cooperative 128-byte copies + SW128 1.0241 -> 1.0634"
lineage:
  origin: Classic CUDA technique (pitch padding and per-bank replication); both applications and the
    negative results are original to these projects.
  credit:
    - Muse Spark Dev 2 (Claude worker) via the project's Mechanism Lab (Codex analysts and judge)
    - project contributors (Volta Main session) and the volta-scout agent
  confidence: high
  source_urls: []
---

## What it does

Shared memory has 32 banks of 4 bytes. When lanes of a warp access different addresses in the same bank, the access
splits into several wavefronts. Two fixes are standard: pad a 2-D buffer's row pitch so a column walk spreads over
banks (for a pitch of 32 floats every row starts at bank 0; 36 floats shifts each row by 4 banks), or, for a small
lookup table read with data-dependent indices, keep one copy of the table per bank so a lane always reads its own
copy.

Both were tried in the project's projects, and both are recorded here mainly as negative results: the profiler showed the
conflicts, removing them worked, and the kernels barely got faster.

## How it works

**Muse BF16 projection epilogue (A3-BF16-001).** The pooler and unpooler projection kernels reduce split-K
partials through a shared buffer of KW/KC partial rows with a 32-float pitch. In the final output loop of the 32
last-arriving CTAs each lane reads down a column, so all 32 lanes hit the same bank: a 32-way conflict. The fix
changes the pitch from 32 to 36 floats; nothing else changes.

**Volta codebook decode (`vlut_mm`).** The V100 engine for DeepSeek-V4.1-Flash decodes weights through a
64-entry `cb3` half2 table in shared memory. Lookup indices come from the weight codes, so lanes can collide on a
bank. The tested fix replicated the table per bank (and the volta-scout agent separately tested bank-private,
conflict-free tables and register-math decode).

## Why it fits the hardware and the model

The Muse projection is a skinny decode GEMV whose time is dominated by streaming weights; the conflicted loop is a
short tail that runs while other CTAs still finish their weight reads, so its extra wavefronts mostly overlap other
work. On V100, the LUT kernel was limited by load latency at its occupancy (about 680 GB/s at one row group per
warp, against about 850 GB/s for a plain read of the same layout), not by shared-memory throughput.

## Results

| Project | Conditions | Measured |
|---|---|---|
| Muse bf16proj | H200 SXM pod, pooler m32 KC4/R8/KW1/grid128, cold L2, graph replay, empty graph subtracted, 2 repeats, one variant per process | ncu: 163,528 excess shared-load wavefronts of 1,664,871, ~127K in the final output loop. A/B pitch 32 vs 36: pooler m32 27.0 -> 26.45 us (-0.55), unpooler m32 27.35 -> 26.7 (-0.65), pooler m16 21.6 -> 21.8 (+0.25). Below the lab's 1 us bar, killed; kept as submission_v14.py for a possible bundle of small gains. |
| Muse attention-bespoke (Codex) | H200, paired two-head verify kernel, K tile written by `cp.async` from 128-byte KV rows (two 64-byte heads); single-case local screens against one historical control | ncu showed both steady K `LDGSTS` sites at 2x ideal shared wavefronts. v22 padded the second head's tile by 64 bytes and failed the organizer check (relative L2 0.272: the wgmma descriptor's swizzle row phase was wrong); v22b encoded the phase at row k+1 and passed (1.0465) but the copies stayed at 2x because the halves still landed in different 128-byte segments; v23 packed both heads into one 128-byte SW128 row with a 1024-byte 8-row descriptor stride and reached 1.051 (B32 full, case 11). On B16 the cooperative 128-byte copy + SW128 K tile (v26) went 1.0241 -> 1.0634 (case 9), though that step also replaced per-warpgroup 64-byte copies with whole-CTA ones. |
| Volta | V100-SXM2-32GB, DeepSeek-V4.1-Flash LUT expert matmul | Bank conflicts in the 64-entry cb3 table cost nothing measurable; per-bank copies did not help. Replacing the table loads with register math saved only ~12%. |

## Tradeoffs and pitfalls

- Excess wavefronts on a critical tail convert to wall time at roughly 0.4 to 0.5x, not 1x, because they overlap
  other tail work. The Mechanism Lab's rule: discount predictions from wavefront counts accordingly.
- A pitch change that helps one shape can hurt another (pooler m16 got 0.25 us slower).
- Per-bank replication multiplies the table's shared footprint by up to 32 and can cost occupancy; measure whether
  the kernel is shared-throughput bound at all before trying it.
- Moving a tile in shared memory under wgmma changes the descriptor's swizzle phase: a 64-byte offset added after
  swizzling is not the same address as the swizzle of the offset row, and the attention-bespoke v22 build failed
  correctness that way before v22b encoded the phase explicitly.
- A wavefront excess alone does not name a remedy: in the Muse attention instruction audit, shared wavefronts of
  12,133,968 against an ideal 9,395,032 did not move with a lane permutation, and timing was flat.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Bank-conflict padding and warp-parallel scans in MoE route-table builds](<../moe/route-table-bank-conflict-padding.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<../quant-weights/byte-permute-register-lut-decode.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Single-launch cluster split-K skinny BF16 GEMM (dense-cluster / FlashInfer tinygemm_bf16 style)](<../gemm-gemv/cluster-split-k-skinny-bf16-gemm.md>)

<!-- END GENERATED REFERENCES -->
