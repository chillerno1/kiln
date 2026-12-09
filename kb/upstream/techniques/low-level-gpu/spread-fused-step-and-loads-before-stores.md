---
id: spread-fused-step-and-loads-before-stores
name: Spread an issue-bound fused step across blocks and issue all loads before stores
category: low-level-gpu
secondary_categories:
  - model-specific
  - launch-fusion
summary: A fused per-token kernel that runs as one block per token is issue-bound on one SM at small
  token counts; split it into d/256 blocks per token (two launches, with the norm's partial sums
  added in a fixed order) and, in every kernel that writes through pointers that may alias its
  inputs, load every value into registers before the first store so the compiler does not reload or
  serialize.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
hardware_features:
  - __restrict__ / load-store ordering
  - float4 vector loads
  - SASS inspection
  - in-kernel timing probes
model_features:
  - hyper-connections (4 residual streams, post-mix / pre-mix + RMSNorm per layer)
  - MoE exchange rows (x fp16 + picks + weights)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - hyper-connection-fusion
  - hyper-connection-sinkhorn-mix-kernels
  - hyper-connection-redundant-work-elimination
  - grid-underfill-more-ctas
  - vector-width-global-accesses
  - volta-m8n8k4-register-dequant-gemm
projects:
  - project: volta
    status: default
    date: 2026-10-22
    result: "Steady state, one session, 8x V100: head-parallel 16.57 -> 15.95 ms per step (62.7 tok/s),
      data-parallel 20.10 -> 19.53 ms; KL 0.132 (head-parallel)"
lineage:
  origin: "original to the Volta engine (project contributors, Volta Main session): diagnosed with
    in-kernel probes and SASS inspection, recorded in [local path] DESIGN.md and the commit message"
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

DeepSeek-V4.1-Flash carries four hyper-connection residual streams. At each layer boundary the Volta engine runs
a post-mix (fold the sublayer output `a` back into the four streams `h` with per-token mix weights), a pre-mix
(combine the four streams into one input) and an RMSNorm. An earlier commit fused all three into one kernel,
`vhc_post_pre_rms`, with one 1024-thread block per token. At decode token counts that gives a grid of a few
blocks: the whole step for a token ran on one SM, issue-bound, about 11 us for 5120 elements. In addition, because
the kernel wrote the updated `h` through a pointer the compiler could not prove distinct from the `mixes`
pointer, it reloaded the mix weights after every store.

The fix has two parts that generalize: spread a per-token step over many blocks so the GPU's SMs share it, and in
any kernel whose stores may alias its loads, issue every load before the first store.

## How it works

**Split the fused kernel across d/256 blocks per token.** The new kernel pair uses grid `(d / 256, T)` with 256
threads, which is 20 blocks per token at this model's hidden size:

1. `vhc_pp1`: each block copies the token's 24 mix weights into shared memory with `__ldg`, loads its 256-element
   slice of all four streams and of `a` into registers, then `__syncthreads()`. It computes the post-mix, writes
   the new `h`, computes the pre-mix value `v = bf16(sum m[k] * h[k])`, writes it to `y`, and writes its slice's
   sum of squares to `ss[t][blockIdx.x]`.
2. `vhc_pp2`: each block sums the token's `ss` entries in index order, computes `rsqrt(s / d + eps)`, and scales
   `y` by the norm weight.

Summing the slice partials in a fixed order keeps the result bit-identical on every GPU, which the engine needs
because all eight GPUs compute the same step. The cost is one extra launch, paid inside a CUDA graph.

**Load everything, then store.** All pointer parameters gained `__restrict__`, and the code was reordered so
all loads happen before any store. `vpack_xf` (which packs a token's exchange row: x converted to fp16, then the
expert picks and routing weights) had looped `out[i] = half(x[i])` and then copied `sel` and `wts`. With possible
aliasing between `dst` and the inputs, the compiler serialized about 20 load-store rounds. The new version loads
up to five `float4` values per thread plus the thread's `sel`/`wts` entry into registers first, then writes
`half2` pairs and the trailing fields:

```
float4 v[5];  for j: if (i_j < d/4) v[j] = x4[i_j];       // all loads
sv = sel[...]; wv = wts[...];
for j: out[2*i_j] = half2(v[j].x, v[j].y); out[2*i_j+1] = half2(v[j].z, v[j].w);   // then all stores
```

## Why it fits the hardware and the model

A block that walks all 5120 elements of four streams, the mixes and the norm for one token cannot finish faster
than its one SM can issue those instructions, however idle the other 79 V100 SMs are. At decode
token counts the grid is tiny, so per-token blocks waste the GPU. The hyper-connection step is pure elementwise
work plus one reduction, so it splits cleanly by slice once the reduction is done as partial sums. The aliasing
fix is general: CUDA's default assumption is that any two pointers of compatible type may alias, so a store
through one forces reloads through the other unless `__restrict__` or explicit ordering says otherwise.

## Results

Volta engine, 8x V100-SXM2-32GB, steady state over one session (commit [revision omitted]):

| Mode | Before | After |
|---|---|---|
| head-parallel | 16.57 ms per step | 15.95 ms (62.7 tok/s) |
| data-parallel | 20.10 ms | 19.53 ms |

KL against the reference was 0.132 in head-parallel mode. DESIGN.md lists this as the 16.6 -> 16.0 ms step in a
sequence of launch and occupancy fixes that took a layer from 29.4 ms to 14.4 ms per step.

## Tradeoffs and pitfalls

- **Aliasing silently costs memory round trips.** Without `__restrict__` or load-first ordering, every store to
  `h` that may alias `mixes` forces a reload of `mixes`. Read the SASS to see it.
- **One block per token is a trap at decode.** The same mistake showed up elsewhere in the engine (16 attention
  blocks, ~5,700 mostly idle expert blocks); check grid size against SM count at the real token counts.
- **Deterministic reductions.** When splitting a norm across blocks, add partials in a fixed order if multiple
  GPUs must agree bit for bit; atomics would not.
- **Prologue duplication.** A related attempt to fold the vprep conversion into the dense matmuls made every row
  tile repeat the conversion in its prologue, on each block's critical path: +0.3 ms head-parallel, +0.9 ms DP.
  Spreading work only pays when the per-block fixed cost stays small.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [DeepSeek hyper-connection mix kernels: parallel Sinkhorn and split partial/reduce dots](<../model-specific/hyper-connection-sinkhorn-mix-kernels.md>)
- [Hyper-connection redundant-work elimination: premix reuse, aliased reduce reuse, Sinkhorn fixed-point exit](<../model-specific/hyper-connection-redundant-work-elimination.md>)
- [Fix grid underfill so small kernels cover every SM](<./grid-underfill-more-ctas.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)

<!-- END GENERATED REFERENCES -->
