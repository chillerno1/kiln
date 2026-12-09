---
id: query-in-registers-mma-fragments
name: Keep the attention query resident in registers as MMA fragments
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: Load each warp's query tile once into mma A-operand fragments and keep it in registers for
  the whole key loop, so Q is not re-read from shared memory every tile and its shared memory can be
  handed to K/V; on RTX 5090 at head dim 256 this let 32-key double-buffered K/V tiles fit in 99 KB
  (128 -> 141 TFLOPS), while on H200 the wgmma register-operand forms lost 1-19% from register
  pressure, spills and ptxas aliasing.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
hardware_features:
  - mma.sync A fragments in registers (ldmatrix once)
  - 99 KB shared memory per block on GeForce Blackwell
  - wgmma RS form (A from registers)
  - register file pressure / spills
model_features:
  - head dim 256 (Qwen3.5 / Qwen3.8 full attention)
  - GQA groups of 4 and 6 query heads per KV head
  - head dim 64 FP8 verify attention (Muse)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention board)
bottleneck: other
related:
  - query-in-tmem-ts-mma
  - gqa-shared-flash-prefill-mma-sync
  - separate-k-v-stage-barriers
  - fp8-k-direct-to-mma-fragments
  - launch-bounds-register-cap-occupancy
  - force-unroll-keep-arrays-in-registers
  - sparse-attention-tensor-core-prefill
  - indexer-block-scorer-queries-in-registers
  - device-dependent-attention-tile-shapes
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090, 4,096 tokens after 28,672: groups of 4 128 -> 141 TFLOPS, groups of 6 107 -> 115
      TFLOPS; Qwen3.5 9B first token at 64K 7.05 -> 6.87 s"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: B32 full verify 208.720 -> 249.024 us (factor 0.839339, -19.14%), 192 registers vs 128
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: B16 register-Q reuse diagnostic 0.9424x (134.10 vs 126.21 us); named-PTX Q statically killed
      (ptxas aliased Q with P tuples R88-R95); RS QK FP8 Q fragments 0.98665 (reload) / 0.94293
      (retained) with spills
lineage:
  origin: Holding Q in registers is part of FlashAttention-2's design and of gau-nernst's (Thien
    Tran's) 'Writing Speed-of-Light Flash Attention for 5090' write-up (197.7 TFLOPS, 94% of peak),
    which a pocket-engine literature advisor read on 2026-10-13 and summarized as its own item A4
    ('hold Q in registers, 128B swizzle, separate K/V cp.async groups'). The pocket-engine kernel
    (shared memory reuse for K/V, 32-key tiles in 99 KB) is project contributors's. The Muse
    register-Q variants were the Codex Muse agents' own attempts.
  credit:
    - gau-nernst / Thien Tran (FA on RTX 5090 write-up)
    - Tri Dao (FlashAttention-2)
    - project contributors (pocket-engine sessions)
    - Codex Muse agents (attention-clean-native lineage)
    - vjeux-base swarm agents (attempt201028)
  confidence: high
  source_urls:
    - https://gau-nernst.github.io/fa-5090/
---

## What it does

In a flash-attention kernel the query tile is the same for every key tile a CTA visits. The usual code keeps Q in
shared memory and reloads it with `ldmatrix` into mma A fragments before each QK^T. Holding Q in registers instead
removes those reloads and, more importantly on parts with little shared memory, frees Q's shared memory so K and V
tiles can be longer or double-buffered.

On RTX 5090 at head dim 256 this was a clear win. On H200's wgmma-based FP8 verify kernel at head dim 64, every
register-resident Q variant lost, which marks out when the idea applies.

## How it works

**pocket-engine (`attn_groupr_*`, RTX 5090).** One CTA serves a GQA group (G = 4 or 6 query heads sharing a KV head)
for NT query tiles of 16 rows. Each warp owns 16 query rows:

1. Load Q into shared memory as before.
2. `__syncthreads()`, then each warp reads its rows into A fragments once:
   `uint32_t qa[HEAD_DIM/16][4]` (16 x 4 = 64 32-bit registers per thread at head dim 256), one `frag_a` per 16-dim
   slice.
3. `__syncthreads()` again; the queries' shared memory now holds keys and values (`sK = QR ? sQ : ...`).
4. In the key loop, QK^T copies `a[i] = qa[kd/16][i]` instead of calling `frag_a` on shared memory.

With Q out of shared memory, two buffers of 32 keys x 256 dims for each of K and V fit in the 99 KB a GeForce
Blackwell block can use (64-key tiles fit in the 227 KB of data-center parts). Before this, 16-key tiles meant two
`__syncthreads` and a shared reduction per 64 mma. The host picks whichever variant the device's shared memory
allows; E4M3 caches keep the shared-memory variants.

A single-buffered variant (`S1`, FlashAttention-2's arrangement for head size 256 on 99 KB: next tile's keys load
during PV, this tile's values during QK^T) was tried alongside. It spilled at 64-key tiles, ran slower (105
TFLOPS), and was dropped in 7e8b826.

**Muse (H200, wgmma).** Three forms were tried on the FP8 verify kernel:

- *N128 register-Q (b32-wide128):* QK^T as one N = 128 wgmma serving both heads of a KV pair with Q persistent in
  registers R136:R143 (RS form), aiming at 25% fewer matrix instructions and no shared Q delivery.
- *Q register reuse (B16):* keep the FP8 Q words across stages instead of reloading them each stage.
- *Named PTX Q (b32-ptx-named-query):* eight function-scope PTX `.reg` values initialized once and referenced
  directly by both QK RS asms across the loop back-edge, to stop the compiler rematerializing Q.

## Why it fits the hardware and the model

The idea trades registers for shared memory. It pays when shared memory is the binding resource and registers are
not: RTX 5090 blocks get 99 KB, head dim 256 makes each K/V row 512 bytes, and mma.sync A fragments for 16 rows cost
64 registers per thread, which the kernel could afford.

On H200 the trade runs the other way. The Muse FP8 kernel at head dim 64 already sat at ~128 registers with 2 CTAs
per SM, Q is small (64 dims), and shared Q delivery to wgmma is cheap. Adding persistent Q registers pushed the
kernel to 192 registers (N128) or forced reloads and spills, and the wgmma SS form reads Q from shared memory without
register cost anyway. Fewer instructions did not predict the full-call time.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| pocket-engine | `attn_groupr` G4 | RTX 5090, 4,096 tokens after 28,672 | 128 -> 141 TFLOPS |
| pocket-engine | `attn_groupr` G6 | same | 107 -> 115 TFLOPS |
| pocket-engine | end to end | Qwen3.5 9B, 64K prompt, first token | 7.05 -> 6.87 s |
| pocket-engine | single-buffered S1 | 64-key tiles | 105 TFLOPS, spills; dropped |
| muse-kernel | N128 register-Q | H200, B32 full verify, 48 balanced pairs | 208.720 -> 249.024 us (0.839339, CI 0.838403-0.841276); 192 vs 128 registers, same 179,232 B shared memory |
| muse-kernel | Q register reuse diagnostic | H200, B16 full verify (case 9), 16 reps | 126.21 -> 134.10 us (0.9424x) |
| muse-kernel | named PTX Q | CPU-native static check | killed before any GPU run: Q tuples R88-R91 / R92-R95 were the same registers as P |
| muse-kernel | RS QK with exact FP8 Q fragments (attempt201028) | H200, B32 uniform 80K | tile-reload 0.98665 (3 LDL / 2 STL), segment-retained 0.94293 (8 LDL / 8 STL); B16 retained 16 LDL / 8 STL |

## Tradeoffs and pitfalls

- Register cost scales with head dim: 64 registers per thread at d = 256 for mma.sync m16 fragments. Check spills
  in SASS (`LDL`/`STL`) before timing; every Muse loss carried spills or a register jump.
- Reusing Q's shared memory for K/V needs a barrier after the fragment load and before the first K/V copy lands,
  or the copies overwrite Q while other warps still read it.
- ptxas may silently defeat "persistent" registers: the named-PTX attempt compiled to Q and P sharing R88-R95, so Q
  was not actually resident. The team built a CPU validator that rejects such builds before any GPU lease.
- The first N128 build failed correctness (relative L2 0.468) because Q's A bytes used the P/V^T permutation
  instead of the natural Q dimension layout; register operand layouts must be derived per byte from the PTX
  fragment map, not reused from another operand.
- Earlier C++ persistent-Q attempts in Muse failed correctness outright (~0.845 / 0.865 relative L2) by reusing the
  same physical tuple as P.
- Fewer matrix instructions and no shared Q traffic (nominally 25% fewer MMAs for N128) did not predict speed; time
  the complete call.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Writing Speed-of-Light Flash Attention for 5090 in CUDA C++](<https://gau-nernst.github.io/fa-5090/>)

## Related techniques

- [Query in tensor memory so QK^T is a TS-form tcgen05 MMA](<./query-in-tmem-ts-mma.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Separate K and V readiness barriers per stage](<./separate-k-v-stage-barriers.md>)
- [Load K/V operands straight into MMA fragments (Q-permuted FP8 K, direct global delivery)](<./fp8-k-direct-to-mma-fragments.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<../low-level-gpu/force-unroll-keep-arrays-in-registers.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Indexer block scorer with verify-window queries held in registers](<./indexer-block-scorer-queries-in-registers.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)

<!-- END GENERATED REFERENCES -->
