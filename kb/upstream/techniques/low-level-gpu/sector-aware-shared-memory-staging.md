---
id: sector-aware-shared-memory-staging
name: Sector-aware shared-memory staging in storage order
category: low-level-gpu
secondary_categories:
  - moe
summary: Copy expert weights into shared memory in the order they are stored, so each 32-byte L2
  sector is fetched exactly once instead of twice; TensorFold measured 13% faster prompts on GB10,
  and for our NVFP4 experts it became a planned ncu check of sectors per requested byte.
hardware:
  - GB10 (DGX Spark)
  - H200 (sm_90a) (planned check)
hardware_features:
  - 32-byte L1/L2 sectors
  - global-to-shared staging copies
model_features:
  - block-FP8 routed experts
  - "NVFP4 16-element blocks: 8 bytes of codes + 1-byte E4M3 scale"
models:
  - Kolibri-1 (TensorFold)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - gemv-activation-smem-staging
  - dequant-to-smem-ss-wgmma
  - shared-memory-bank-conflict-avoidance
  - ncu-executed-instruction-census
  - tma-copy-granularity-cost
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: not measured by us; TensorFold 1.1.9 reports Kolibri-1 prompts 13% faster at 2k tokens and
      3-4% faster at 8k-64k on GB10, outputs byte-identical
lineage:
  origin: "TensorFold 1.1.9 release (PR #1460) by Ash Hart (@ashxhart)"
  credit:
    - Ash Hart (@ashxhart)
    - TensorFold
  confidence: high
  source_urls:
    - https://github.com/ashhart/TensorFold/releases
    - https://x.com/ashxhart/status/2115814974366884081
---

## What it does

Global memory is fetched from L2 in 32-byte sectors. A kernel that stages weights into shared memory in a
compute-friendly order (for example, by output row, or with each thread taking a strided slice) can touch the same
sector from two different load instructions, and each touch pays for the full sector. If the copy loop instead walks
the weights in the order they are stored, each sector is requested once and the shared-memory layout is fixed up on
the shared side (via the store address, a swizzle, or the later shared loads).

TensorFold's block-FP8 routed-expert prompt kernels made this change in release 1.1.9 and got byte-identical
outputs with prompts 13% faster at 2k tokens and 3 to 4% faster from 8k to 64k tokens, on a GB10 with the Kolibri-1
model.

## How it works

1. Write down, for the staging copy, which bytes each thread loads in each instruction. If one 32-byte aligned
   sector is split across two load instructions (or two warps), it is fetched twice.
2. Reorder the copy so consecutive lanes load consecutive 16-byte chunks in storage order (a warp-wide 16-byte
   load then covers 16 whole sectors), and compute the destination shared-memory address from the logical position
   of each chunk.
3. If the compute side needs a different arrangement, absorb it in the shared-memory address (swizzle) rather than
   in the global access pattern.
4. Verify with Nsight Compute: sectors fetched per requested byte (`l1tex__t_sectors` or `lts__t_sectors` against
   the bytes the kernel needs) should be 1.0 for the weight and scale loads.

TensorFold's release notes describe the result (storage-order copies, each sector read once instead of twice); the
code-level details above are the general recipe, not taken from their source.

## Why it fits the hardware and the model

The waste is largest when the weight blocks are small and not sector-aligned relative to the copy pattern. Our
write-up for the Muse boards pointed at NVFP4: with 16-element blocks, each block is 8 bytes of FP4 codes plus a
1-byte E4M3 scale, so a warp whose code or scale loads land in sectors another load also touches pays for those
sectors twice. Scales are a candidate to check first, since they are tiny and often read with a different stride from the
codes (our guess, not measured). Prompt (prefill) kernels see it most because they stream every expert's full weights; One plausible reading
of TensorFold's gain falling from 13% at 2k to 3 to 4% at 8k-64k is that expert-weight traffic becomes a smaller
share of prompt time as attention grows; the release notes do not say.

## Results

We have no measurement of our own. TensorFold 1.1.9 (GB10, Kolibri-1, block-FP8 routed experts, prompt
processing): 13% faster at 2k tokens, 3 to 4% faster at 8k to 64k, outputs byte-identical. For the Muse NVFP4
MoE kernels this was recorded as a check to run, and the harvest records no follow-up.

## Tradeoffs and pitfalls

- It only pays when the current pattern really double-fetches; measure sectors per requested byte first.
- Reordering global loads can create shared-memory bank conflicts on the store side; pair it with a swizzle and check
  shared wavefronts too.
- For TMA-based staging the hardware already copies whole boxes in storage order, so the issue is mainly for
  per-thread `cp.async` or LDG/STS copies.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ashhart/TensorFold](<https://github.com/ashhart/TensorFold/releases>)
- [Post by @ashxhart](<https://x.com/ashxhart/status/2115814974366884081>)

## Related techniques

- [Stage GEMV activations in shared memory vs reading them from global](<../gemm-gemv/gemv-activation-smem-staging.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<./shared-memory-bank-conflict-avoidance.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<../methodology/ncu-executed-instruction-census.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<./tma-copy-granularity-cost.md>)

<!-- END GENERATED REFERENCES -->
