---
id: shared-memory-reduction-trailing-barrier
name: Trailing barrier audit for reused shared-memory reduction buffers
category: low-level-gpu
secondary_categories:
  - methodology
summary: A block reduction that returns a value read from shared memory must copy it to a register
  and __syncthreads() again before the buffer can be rewritten; q4x had this race in five kernels,
  giving intermittent wrong results, and fixed it with a whole-codebase audit.
hardware:
  - RTX 3090 (sm_86)
  - any CUDA GPU
hardware_features:
  - __syncthreads
  - shared memory
model_features:
  - INT8 KV quantization scales
  - split-KV attention
  - MoE router top-k
  - DFlash2 drafter attention
models:
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - async-pdl-race-bug-classes
  - gdn-gated-rmsnorm-half-warp
  - single-outer-shared-buffer
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: removed a source of intermittent parity failures; later q4x parity runs read layer39_out cos
      0.994641 (not attributable to this fix alone)
lineage:
  origin: original to this project (q4x agent swarm; no outside source cited in the transcript). The
    underlying rule is standard CUDA practice.
  credit:
    - the project's q4x agent swarm (cuda-kernels agent)
  confidence: high
  source_urls: []
---

## What it does

The usual block-sum helper reduces within each warp with shuffles, has lane 0 of each warp write its partial to a
small shared array, synchronizes, reduces the partials in warp 0, writes the total to `sh[0]`, synchronizes again
and returns `sh[0]`. That last read happens after the last barrier. If the kernel then calls the helper again with
the same buffer (common: sum then sum-of-squares, or the K scale then the V scale), a fast warp's lane 0 writes its
new partial into `sh[warp]` while slow warps have not yet read the old `sh[0]`. Warp 0 overwrites `sh[0]` first, so
the slow warps read the wrong total. The result depends on warp timing: wrong only sometimes, and differently per
run.

The rule: every reusable block reduction ends with a barrier after the last shared read, before anyone can write the
buffer again.

## How it works

The q4x fix in `common.cuh`:

```cuda
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float out = sh[0];   // was: return sh[0];
    __syncthreads();           // trailing barrier: nobody rewrites sh until all have read it
    return out;
}
```

The same class of bug appeared in four more kernels and got the matching fix:

- `qsa_append_kv` INT8 KV quantization: the K and V absmax reductions shared one buffer; the fix gives V its own
  `sh_v[8]`, adds a barrier before the first partial write, and reduces both in one pass.
- `qsa_attn_splitkv`: the per-key dot product reduced through `sh` inside a loop over keys; the next iteration's
  write raced the previous read, fixed with a barrier after `score = sh[0]`.
- `router_topk8_publish` (MoE router): the softmax max was read from `sh_w[0]` and the sum's partials then written
  into `sh_w`; a barrier after reading the max fixes it.
- `df2_block_attn` (DFlash2 drafter): per-key scores summed from `sh[0..3]` in a loop, fixed with a barrier after
  the read.

## Why it fits the hardware and the model

The bug is architecture-independent, but it shows up more on GPUs and block sizes where warps drift apart (256-thread
blocks, other work between calls). Qwen4-35B-A3B's q4x engine calls reductions back to back in normalization,
quantization and attention, so one unsafe helper touched many layers.

## Results

The fix removed a source of intermittent parity failures. The agent's later status note lists the races as the
cause of a "KL blowup" (KL 0.311 before the fix) and marks them resolved. The harvest record ties it to restored parity
(layer39_out cos 0.994641, top-5 5/5); the transcript shows that figure in parity runs much later in the session,
after other fixes, so it is not a measurement of this fix alone. There is no speed cost worth measuring: one
extra barrier per reduction.

## Tradeoffs and pitfalls

- The bug does not reproduce reliably. Treat any nondeterministic numerical drift as a possible shared-memory race
  before chasing precision.
- Audit every reduction, not only the one that failed: the q4x agent found the same pattern in four more kernels.
- A separate buffer per reduction (as in `sh_v`) also works and can save a barrier, at the cost of shared memory.
- `compute-sanitizer --tool racecheck` is the standard tool for this class; the transcript does not record it being
  used.
- A correct barrier is not always enough. q4x's vision-tower LayerNorm (`vis_layernorm_f32_to_bf16`, added with the
  native BF16 vision tower on 2026-12-09) writes and reads its per-warp partial sums through `volatile float*`
  aliases of the `__shared__` arrays; the code comment says this avoids "NVCC 13.5 PTXAS LDS-before-STS hoisting",
  i.e. the assembler moving the shared-memory load ahead of the store it should follow. No measurement or bug report
  is recorded beyond the comment, so treat it as a toolchain-specific workaround to re-check when the CUDA version
  changes, not a general rule.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Async/PDL race bug classes that pass weak judges](<./async-pdl-race-bug-classes.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<../linear-attention-ssm/gdn-gated-rmsnorm-half-warp.md>)
- [One outer shared-memory buffer passed by pointer to templated helpers](<./single-outer-shared-buffer.md>)

<!-- END GENERATED REFERENCES -->
