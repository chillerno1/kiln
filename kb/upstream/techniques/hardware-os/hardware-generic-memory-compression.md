---
id: hardware-generic-memory-compression
name: Hopper generic compressible memory for weights
category: hardware-os
secondary_categories:
  - offload-memory
  - quant-weights
  - gemm-gemv
summary: Allocate weight buffers with cuMemCreate and CU_MEM_ALLOCATION_COMP_GENERIC so the H200's
  memory system compresses them transparently; the allocation is granted and bit-exact, but dense
  BF16 and random-looking NVFP4 weights do not compress, so read speed stayed within 0.994-1.010x
  and the idea was rejected.
hardware:
  - H200 SXM (sm_90a)
hardware_features:
  - CUDA VMM generic compressible memory (cuMemCreate, CU_MEM_ALLOCATION_COMP_GENERIC)
  - CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED
  - ncu L2 compression counters (lts__average_gcomp_input_sector_compression_rate)
model_features:
  - BF16 dense projection weights (pooler, unpooler)
  - NVFP4 MoE expert weight packets
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge boards muse_bf16_proj and muse_moe_w4a16)
bottleneck: memory bandwidth
related:
  - lossless-12bit-coded-bf16-gemv
  - lossless-bf16-in-gemm-large-m
  - lossless-codec-exactness-gates
  - l2-cold-weight-rotation-benchmarks
  - predict-confirm-kill-lever-budget
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "BF16 pooler/unpooler 64 MiB each: granted, bit-exact; generic vs ordinary 0.994-1.010x on
      read and cuBLAS m1/m8 (kill threshold <10%)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: NVFP4 MoE stream SC6 normal/compressed median 1.002383 (unqualified); full-byte compressed
      0.974416 (loses); ncu bytes 587.2 MB normal-6, 604.03 MB normal-8 vs 604.02 MB compressed-8;
      compressed-zero control 146.8 MB proves the codec is active
lineage:
  origin: NVIDIA's CUDA driver feature (generic compressible memory through the VMM API). The probe
    was suggested in the Muse team's lossless-BF16 research note on 2026-10-23; chenwainuo's public
    OKC repo ran a similar probe and counter preflight.
  credit:
    - NVIDIA
    - Muse Spark mechlab (Dev 2, Supervisor)
    - Muse Codex hill-climb sessions
    - chenwainuo (OKC team)
  confidence: high
  source_urls:
    - https://github.com/chenwainuo/okc
---

## What it does

Hopper GPUs can compress memory transparently: an allocation made through the CUDA virtual memory API with
`CU_MEM_ALLOCATION_COMP_GENERIC` is stored compressed by the memory system and decompressed on the way in, with no
change to kernel code. NVIDIA documents it for unstructured sparsity and other compressible patterns. For a
memory-bound decode kernel, the hope is free bandwidth: if the weights compress, fewer HBM bytes move per read.

The Muse kernel team (the project's sessions working on the Muse Spark Open Kernel Challenge on H200) tried it twice, on
dense BF16 projection weights and on NVFP4 MoE expert weights. Both times the allocation was granted and exact, and
neither time did the read get faster, because the weights carry close to full entropy.

## How it works

1. Check `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` (1 on the RunPod H200) and VMM support.
2. Create the physical allocation with `cuMemCreate`, setting `allocFlags.compressionType =
   CU_MEM_ALLOCATION_COMP_GENERIC` in `CUmemAllocationProp`; map it with `cuMemAddressReserve` / `cuMemMap` /
   `cuMemSetAccess`. Confirm the grant with `cuMemGetAllocationPropertiesFromHandle`, which reports
   `compressionType=GENERIC`. The driver may silently grant an uncompressed allocation, so always read it back.
3. Copy the weights in and verify bit-exactness.
4. Measure the read against an ordinary allocation and a VMM allocation with compression NONE, so the VMM mapping
   itself is controlled for.
5. Use ncu's L2 compression counters (`lts__average_gcomp_input_sector_compression_rate` and the DRAM byte counters)
   to see whether anything compressed at all, and include a known-compressible control (all zeros) to prove the codec
   is active.

## Why it fits the hardware and the model

The feature only pays when the data has low entropy at the granularity the hardware compresses. BF16 weights drawn
from a normal distribution have an exponent with about 2.5 bits of entropy but an essentially random mantissa
(chenwainuo's handover notes); the Muse team's own estimate of the lossless bound was about 1.53x (16 / 10.46 bits), and that needs an entropy coder, not a
generic block compressor. NVFP4 packets are denser still. Zero-padded buffers, sparse activations, or masks would be
better candidates than trained or random weights.

## Results

**BF16 dense (A3-DENSE-005, Dev 2, 2026-10-23).** H200 on RunPod; real board weights from `generate_weights(5151)`:
pooler [4096, 8192] and unpooler [8192, 4096], 64 MiB each. Graph replay, a 256 MB read-only flush before each,
40 interleaved rounds with rotated order, medians in microseconds:

| Weight | Allocation | read (torch.sum) | cuBLAS m1 | cuBLAS m8 |
|---|---|---|---|---|
| pooler | ordinary / VMM none / VMM generic | 20.06 / 20.10 / 20.19 | 22.98 / 22.66 / 22.91 | 22.78 / 22.69 / 22.88 |
| unpooler | ordinary / VMM none / VMM generic | 20.06 / 20.06 / 20.00 | 20.00 / 19.87 / 20.10 | 20.06 / 20.00 / 19.87 |

Generic against ordinary: 0.994-1.010x. The kill rule was under 10%, so the proposal was killed. This run had no
counter evidence for the physical compression ratio.

**NVFP4 MoE (bytes1103-092532, 2026-11-03).** On the W4A16 MoE stream, SC6 normal against compressed gave a median
ratio of 1.002383, below the qualification floor. Packing NVFP4 with full-byte high bits to make it more
compressible lost (0.974416). After explicit SM stores, ncu measured 587,248,128 bytes for normal-6, 604,026,368 for
normal-8 and 604,020,480 for compressed-8; a compressed all-zero control moved 146,839,296 bytes, which proves the
codec was active and the weights simply did not compress.

**chenwainuo's OKC repo** ran a similar experiment; a research subagent's read of it recorded -0.19 us on F1 in a run
that was invalid because of a cleanup failure, and an independent counter preflight (`proj_rsi/audits/
hw-compression-counters-preflight.md`) that found near-equal traffic. Its 2026-10-27 copy calibrations on a 64 MiB
weight buffer tried reshaping the payload to be more compressible and measured DRAM read bytes with ncu: the original
weights read 67,112,960 B GENERIC vs 67,114,496 B NONE (ratio 0.99998), byte-plane and exact sign-low XOR16 layouts
were equally flat, and only a known-zero 64 MiB buffer dropped to 16,782,848 B (about 75% fewer bytes), so the
hardware codec works but trained-weight layouts give it nothing (`hw-compression-byteplanes-result.md`,
`hw-compression-signlow-zero-result.md`).

## Tradeoffs and pitfalls

- A granted compressible allocation is not a compressed one. Prove compression with counters and a zero control
  before timing anything.
- Do not retry allocator flags or full-byte high-bit packing on the same payload (the traps file's rule). A different,
  genuinely compressible representation needs its own byte proof first.
- VMM allocations change alignment and mapping; compare against a VMM-NONE arm, not only `cudaMalloc`.
- For high-entropy weights, software codecs that decode into MMA fragments (the 12-bit lossless BF16 code) are the
  route that worked; hardware generic compression is not.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc>)

## Related techniques

- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<../gemm-gemv/lossless-bf16-in-gemm-large-m.md>)
- [Exactness gates for lossless weight codecs](<../methodology/lossless-codec-exactness-gates.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)

<!-- END GENERATED REFERENCES -->
