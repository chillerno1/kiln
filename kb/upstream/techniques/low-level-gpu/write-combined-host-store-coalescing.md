---
id: write-combined-host-store-coalescing
name: Coalesced full-burst stores into write-combined host memory
category: low-level-gpu
secondary_categories:
  - multi-gpu
summary: When a GPU writes activations or partial sums into pinned, device-mapped, write-combined
  host memory for another GPU to read over PCIe, make every warp store a contiguous 128-byte (or
  larger) span with 8- or 16-byte vector stores, staging through shared memory when the natural
  per-thread output is smaller, so the link carries full bursts instead of many small writes.
hardware:
  - RTX 3090 (sm_86) x2
  - PCIe 3.0 x4 link to the second GPU (chipset slot)
hardware_features:
  - cuMemHostAlloc PORTABLE | DEVICEMAP | WRITECOMBINED mapped host memory
  - 128-bit (uint4) and 64-bit (uint2) vector stores
  - shared-memory staging
  - __threadfence_system
  - cuStreamWriteValue32 / cuStreamWaitValue32
model_features:
  - MoE experts split across two GPUs (Qwen4-35B-A3B, D = 2048)
  - dense tensor-parallel TP=2 allreduce (Qwen3.8-27B, H = 5120)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
bottleneck: PCIe
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - nccl-free-allreduce-via-mapped-host-memory
  - compressed-activation-exchange-over-pcie
  - tensor-parallel-tp2-over-pcie
  - fused-allreduce-residual-rmsnorm
  - moe-expert-split-across-gpus
  - cross-gpu-pingpong-topology-probe
  - slow-pcie-slot-second-gpu-options
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: unmeasured in isolation; the Q8 PCIe exchange built on these stores cut GPU1 PCIe 3.0 x4
      traffic 8.0 -> 4.25 MB and the exchange 410 -> 236 ms on a 4K prefill (docs/ARCHITECTURE.md)
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
lineage:
  origin: "Original to the project's q-family engines as a store pattern: the q4x cuda-kernels agent
    found scalar stores to the write-combined exchange buffer were the bottleneck on 2026-12-03 and
    rewrote them as vector stores; q38x carried the pattern to a dense TP=2 model on 2026-12-07. The
    mapped write-combined exchange buffer itself came from dsx's handoff.rs. Write-combined pinned
    memory is a CUDA feature (cudaHostAllocWriteCombined / CU_MEMHOSTALLOC_WRITECOMBINED, described
    in NVIDIA's CUDA C++ Programming Guide)."
  credit:
    - q4x agent swarm (cuda-kernels agent)
    - q38x agent sessions (project contributors/Codex)
    - dsx (exchange-buffer design)
    - NVIDIA (write-combined pinned memory)
  confidence: medium
  source_urls: []
---

## What it does

the project's q-family engines (q4x for Qwen4-35B-A3B, q38x for Qwen3.8-27B) run on two RTX 3090s in the test machine box, where the
second GPU sits on a PCIe 3.0 x4 chipset link. They exchange data without NCCL: each GPU writes into pinned host
memory allocated with `CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED`, mapped into both GPUs' address spaces,
then raises a sequence flag that the other GPU waits on with `cuStreamWaitValue32`. The kernels that produce the
exchanged data (router output, expert partial sums, allreduce partials) store straight into that mapped buffer.

How those stores are shaped decides the cost of the hop. If each thread writes one 4-byte float or a 2-byte BF16 to
a scattered address, the GPU emits many small PCIe writes. If each warp writes one contiguous 128-byte span (or
more) with 8- or 16-byte vector stores, the link carries full bursts. The technique is the second shape, plus
shared-memory staging for kernels whose natural per-thread output is only a few bytes.

## How it works

**Vector stores from registers when the layout already allows it.** When each lane naturally owns 4 or 8 adjacent
outputs, convert them and write them as one vector:

- q4x router publish (`moe.cuh`, around line 156): warp 0 of each token's CTA runs the top-8 router while warps 1-7
  (224 threads) read `x_f32` with `float4` loads, convert to BF16 and write `uint2` (4 BF16 = 8 bytes) to
  `xch_x_bf16`. Consecutive lanes write consecutive 8-byte words, so each warp store is 256 contiguous bytes.
- q4x Q8 prefill publish (around line 276): each warp takes a 128-element chunk (four Q8_0 blocks of 32, 8 lanes per
  block, 4 elements per lane), reduces the block absmax with three `__shfl_xor_sync` steps, quantizes, and writes
  one packed `uint32` per lane, so 32 lanes x 4 bytes = one 128-byte store per warp. Lane 0 of each 8-lane group
  writes that block's FP16 scale.
- q4x `moe_down_q8_dp4a` (around lines 708-760, the first fix, the tested revision on 2026-12-03): each of 4 warps
  computes one output row of the Q8 down projection with `__dp4a`, hoists `warp_sum` out of the loop over the 8
  picked experts, and puts its sum in `__shared__ float sh_y[4]`; thread 0 then writes the four rows as one 16-byte
  `float4` (the code comment: "4x fewer PCIe write TLPs when GPU1 writes directly to WC mapped host memory"). This
  version sits next to the single-pass gate+up `dp4a` fusion the same agent made.
- q4x `moe_trellis_down_reduce` (around line 1565): on GPU1, `y_out` points directly at the mapped `xch_y_gpu1`
  buffer, and the kernel writes `uint2` BF16 (or packed Q8 for prefill) instead of FP32, halving the bytes as well.
- q38x `tp2_publish_bf16_vec8`: each thread reads 8 FP32 values with two `float4` loads, packs 8 BF16 and writes one
  `uint4`, so a warp writes 512 contiguous bytes. The caller follows with `cuStreamWriteValue32_v2(flag_out, seq)`.

**Shared-memory staging when each warp produces less than a line.** q38x's prefill allreduce quantizes partials to
Q8_0 before the exchange, and one warp produces one 32-element block: 32 bytes of int8 plus one FP16 scale. Four
warps per CTA (block 128, grid `ceil(T * (H/32) / 4)`) each quantize one block into a 128-byte shared buffer
(`__shared__ __align__(16) int8_t s_q[128]`), then after `__syncthreads` the first 8 threads copy it out as 8 `uint4`
stores, one full 128-byte line:

```
if (threadIdx.x < 8) {
    int valid_blks = min(4, total_blks - cta_blk0);
    if (threadIdx.x < valid_blks * 2)          // 2 x 16 B per 32 B block
        ((uint4*)(dst_wc + cta_blk0 * 32))[threadIdx.x] = ((const uint4*)s_q)[threadIdx.x];
}
// scales: thread 8 writes the CTA's 4 FP16 scales as one uint2 into the scale region at dst_wc + T*H
```

The consumer side (`residual + (1 + w) RMSNorm` fused with the Q8_0 peer partial, same file) reads the peer buffer
with `uint4` loads, 16 int8 values per read, and first loads all 160 FP16 scales for H = 5120 into shared memory with
20 `uint4` loads. It requires `H % 32 == 0` and `H <= 8192` (H = 5120 gives 160 scales and 320 `uint4` chunks).

**Order the data before the flag.** The exchange buffer is weakly ordered. q4x's inline completion flag does
`__threadfence_system()`, then a last-CTA `atomicAdd` on a device counter, then the flag store and another
`__threadfence_system()`. q38x publishes with a separate `cuStreamWriteValue32_v2` after the kernel.

## Why it fits the hardware and the model

The exchange crosses a PCIe 3.0 x4 link, the slowest path in the box. A GPU store to mapped host memory leaves as
a PCIe posted write, and each write carries its own packet header and framing. Our reading (not measured in
isolation in these projects): when a warp's stores cover a whole 128-byte span, the GPU's memory system can send it
as one large write; scattered 4-byte stores become many small writes whose fixed per-packet overhead is several
times their payload, so achieved bandwidth falls far below the link rate. The code comments call this filling
"PCIe write-combining bursts". Strictly, the write-combined attribute is a host-side memory type that makes the
buffer uncached for the CPU and unsnooped on PCIe transfers; NVIDIA's CUDA Programming Guide recommends it for
buffers the CPU only writes or never reads. That holds here, since only the GPUs read the buffer, and q4x's PCIe
probe found write-combined mapping slightly ahead of cacheable write-back mapping.

The model shapes make the payloads small and latency-bound at decode (Qwen4-35B-A3B: `[M, 2048]` BF16, 4 KB at
M = 1 and 32 KB at M = 8) and bandwidth-bound at prefill (megabytes per layer), so both the per-write overhead and
the total bytes matter. This is why the pattern goes together with sending BF16 or Q8_0 instead of FP32.

## Results

No project measured the store shape on its own. What is measured:

| Project | What | Conditions | Result |
|---|---|---|---|
| q4x | GPU1 return hop with scalar stores | 2x RTX 3090, GPU1 on PCIe 3.0 x4, 2026-12-03 | identified as the bottleneck by the cuda-kernels agent; fixed with vector stores, no before/after number recorded |
| q4x | ping-pong probe with `uint4` copy kernels over the WC mapped buffer | `probes/pcie_pingpong.cu`, sm_86, CUDA 13.5, GPU0 x16 <-> GPU1 x4 | 0 B flag floor 12.4 us/hop; 4 KB (M=1) 24.2 us/hop vs 38.6 us for cuMemcpyAsync; 32 KB (M=8) 37.5 vs 60.1 us |
| q4x | Q8_0 prefill exchange on top of coalesced stores | 4K-token prefill, same box | GPU1 traffic 8.0 -> 4.25 MB, 410 -> 236 ms |
| q38x | Q8_0 staged publish, BF16 vec8 publish | TP=2 Qwen3.8-27B, 2x RTX 3090 | unmeasured |

The 410 -> 236 ms prefill gain mostly comes from halving the bytes (see
[compressed-activation-exchange-over-pcie](../multi-gpu/compressed-activation-exchange-over-pcie.md)); the store
pattern is what lets the smaller payload go out as full bursts.

## Tradeoffs and pitfalls

- **Scalar stores to a WC mapped buffer are the trap.** q4x's first expert-partial writer issued separate scalar
  writes into the mapped buffer, and the cuda-kernels agent found that alone bottlenecked the GPU1 return hop.
- **A 16-byte store per CTA is still not a full line.** `moe_down_q8_dp4a`'s `float4` cuts the write count 4x but
  each CTA still emits 16 bytes; the later `moe_trellis_down_reduce` and q38x publish kernels write 128 bytes or
  more per warp.
- **Small side arrays still go out as partial lines.** Q8_0 scales are 2 bytes per 32 values. q38x writes a CTA's
  four scales as one 8-byte `uint2` into a separate region, and the ragged last CTA writes them one `__half` at a
  time; q4x writes one `__half` per 8-lane group. These are small next to the payload but are not full bursts.
  Interleaving scales with their blocks, or staging a larger run of scales per CTA, would fix it.
- **Alignment.** The 16-byte stores need 16-byte aligned destinations: `cta_blk0 * 32` is a multiple of 128, and
  `__align__(16)` on the shared buffer is required for the `uint4` reads from it.
- **Fence before the flag.** Without `__threadfence_system()` (or a stream-ordered `cuStreamWriteValue32` after the
  kernel), the peer can see the flag before the data.
- **Never read the WC buffer from the CPU.** CPU reads of write-combined memory are uncached and very slow; keep the
  buffer GPU-to-GPU only.
- **Q8_0 exchange adds quantization noise** relative to the BF16 path; q38x uses it for prefill only and keeps BF16
  for decode.
- **Read side matters too.** PCIe reads are round trips, so the consumer should also use wide loads (q38x reads 16
  int8 per `uint4`, 16x fewer reads than byte loads).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<../multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<../multi-gpu/compressed-activation-exchange-over-pcie.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<../multi-gpu/tensor-parallel-tp2-over-pcie.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Cross-GPU ping-pong probe as a topology gate](<../methodology/cross-gpu-pingpong-topology-probe.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<../multi-gpu/slow-pcie-slot-second-gpu-options.md>)

<!-- END GENERATED REFERENCES -->
