---
id: gemv-activation-smem-staging
name: Stage GEMV activations in shared memory vs reading them from global
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: In the MI325X decode path of dsx, each GEMV block stages (and quantizes) its activation
  slice into LDS once, with the first weight loads issued before the staging so the two overlap; a
  second design that read producer-written activation fragments straight from global memory inside
  the weight loop, with last-block epilogues finishing each producer, was slower (84-93 vs ~107
  tok/s) and stayed opt-in.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - LDS
  - nontemporal global loads
  - device-scope atomics and loads
  - HIP graphs
model_features:
  - many small decode GEMVs per token (~540 kernels per step)
  - FP8 / MXFP4 / codebook weight formats
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - amd-wvsplitk-gemv-decode-lessons
  - amd-xcd-l2-coherence-and-fence-cost
  - cp-async-weight-staging-bytes-in-flight
  - last-arriver-split-merge-ticket
  - pdl-chain-vs-megakernel
  - warp-per-row-full-k-skinny-gemv
projects:
  - project: dsx (dsx-amd MI325X runner)
    status: default
    date: 2026-10-18
    result: Staged v1 ~107-110 tok/s decode vs global-activation v2 83.8-93.0 tok/s at 131,072 context
      on one MI325X; v2 rejected, kept opt-in
lineage:
  origin: Original to the dsx-amd session (project contributors) on a rented MI325X; no outside source
    cited.
  credit:
    - dsx-amd session (project contributors)
  confidence: high
  source_urls: []
---

## What it does

A decode GEMV reads a large weight matrix once and a small activation vector many times: every wave in every block
needs the K slice of the activation that matches its weights. The default design in dsx-amd stages that slice into
LDS once per block (and fuses the activation's RMSNorm, quantization or SwiGLU into the staging, the "X_" modes of
`gemv_jobs`), then every wave reads it from LDS while streaming weights from HBM.

The alternative that was tried and rejected (v2, `DSXA_V2=1`) removes the staging: producer kernels write the
activation once in its final quantized form (FP8 codes plus per-32 scales, or bf16 hi/lo), and each wave loads its
activation fragments from global memory inside the same pipelined loop as the weights, with no LDS and no block
barrier. To produce those activations without extra launches, the last block of each producer GEMV group (elected
by an atomic counter) finishes the group: router top-6, RMSNorm, BF16 rounding or SwiGLU, then writes the quantized
activation for the next GEMV.

## How it works

**Default (v1).** `ActLds<TT>` sizes an LDS buffer of `TT` token rows of `S * 64` bytes plus an 8-byte pad per row
(so 16 tokens' rows land on distinct banks), plus scales. Every `wave_*` decoder takes a `pre` callback that runs
once per wave after the wave has issued its first `U` weight loads (`__builtin_nontemporal_load`); the block's
activation staging and its barrier go in `pre`, so their latency overlaps the first weight fetch. The loop then
double-buffers weight registers (`cur[U]`, `nxt[U]`) and reads activation codes from LDS. For expert jobs, wave 0
does route selection first.

**Rejected (v2).** `gemv2` runs one block = 4 waves = 4 row tiles over one K slice; each wave streams its weights with
activation fragments loaded from global (`job.x` FP8 codes and `job.x2` scales, or bf16 hi/lo). A `Post` descriptor
per job group says what the last block does once all blocks have stored their results (atomic counter, device-scope
loads of the results, no fences): `P_ROUTER`, `P_RMSNORM`, `P_BF16` or `P_SWIGLU`.

## Why it fits the hardware and the model

The staging looked expensive in isolation (3-11 us per GEMV against 0.7-15 us of actual weight streaming), but it
overlaps with the first weight loads once it sits in `pre`. Moving activation loads into the weight loop did not
speed up the streaming, so v2 saved little on the GEMV side. Its last-block epilogues are single-block serial
tails: one block reads the whole group's results back from L2 and does a reduction or top-k with few waves, so each
cost 10-25 us, and the decode step has dozens of them. On MI300-class GPUs the cross-block handoff is also costly
and fragile, because the XCDs have separate L2s (see [amd-xcd-l2-coherence-and-fence-cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)).

A design that reads activations from global can still win where activation reuse per block is low and a separate
staging pass is not overlapped, but on this decode path the staging was already hidden.

## Results

Decode on one MI325X, DeepSeek-V4.1-Flash-1017, 131,072-token context, HIP graph per step:

| Design | Decode step | tok/s |
|---|---:|---:|
| v1, LDS-staged activations (default) | - | ~107 (110 in later status) |
| v2, global activations + last-block epilogues, wave target 2048 / 2 | 11,935 us | 83.8 |
| v2, wave target 4096 / 2 | 10,758 us | 93.0 |
| v2, wave target 16384 / 4 | 11,322 us | 88.3 |

The session's conclusion: "moving the activation fragments into the loop didn't speed up the streaming, and the
single-block epilogues add 10-25 us each." The default was reverted to v1, v2 stayed behind `DSXA_V2=1`, and v1's
verified routing was restored (a router-side routing variant had been a wash and was never correctness-checked).

## Tradeoffs and pitfalls

Getting v2 correct took two bug hunts, both typical of producer-epilogue designs:

- **Split-K atomics into a buffer that is not re-zeroed.** In v2 the q_b GEMV picked up the shared K split (4 at the
  default wave target), so it accumulated into `q` with atomics, but `q` was outside the per-step zeroed region.
  Position 0 started from zero and was correct; every later position added onto the previous one. The fix pinned
  q_b and the indexer q to split 1.
- **Stale per-step state across XCDs.** The position lives in a small state struct written by a one-thread kernel at
  the end of each step; a stale cached copy on another XCD would give RoPE angle 0. All `st->pos` / `st->token`
  reads were switched to device-scope loads.
- Position 0 is the one place RoPE is the identity, so a bug that appears only from position 1 points at
  position-dependent state.
- Separately from v2: the GEMV's fixed cost was ~4-5 us per launch (small matrices never beat 5 us), and 16-token
  batches hit LDS bank conflicts until the 8-byte row pad was added. Large matrices reached 3.2-3.4 TB/s.
- Overall decode stayed far below the session's estimate (220-280 tok/s): each of ~540 kernels per token cost
  10-25 us instead of ~5, because dependent memory and cross-lane steps ran with too few waves to hide latency.
- A related MI325X result from pocket-engine: a persistent shared-memory GEMV that folded norm and SiLU into the
  GEMV was 5-27% slower and was dropped (from the project's pocket-engine ROCm notes, not part of this cluster's records).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [AMD MI325X decode GEMV lessons (wvSplitK whole-row waves, no megakernel, padded graph buckets)](<./amd-wvsplitk-gemv-decode-lessons.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<./warp-per-row-full-k-skinny-gemv.md>)

<!-- END GENERATED REFERENCES -->
