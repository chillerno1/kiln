---
id: warp-interleaved-weight-layout
name: Warp-interleaved quantized weight layout so one warp load is one contiguous read
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: "Re-pack each quantized matrix at load as [32-row group][16-byte unit][lane] (or [row
  group][unit][word][lane] for 32-bit words), with lane L holding the row it owns as an mma.m8n8k4 A
  operand, so the 32 lanes of a warp read 32 consecutive slots: one 512-byte (or 128-byte) coalesced
  transaction per warp load instead of 32 cache lines."
hardware:
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - coalesced 512 B warp loads
  - mma.m8n8k4 A-fragment ownership
  - __ldg read-only loads
model_features:
  - quantized MoE experts and dense matrices re-packed at load
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - volta-m8n8k4-register-dequant-gemm
  - fast-load-time-weight-repack
  - load-cache-path-qualifiers
  - interleaved-small-batch-mmvq-per-arch-tables
  - q8-0-planar-dp4a-gemv
  - lloyd-fitted-scalar-codebook-experts
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "4-bit expert kernel on one V100: row-major 70-115 GB/s -> interleaved 750 / 712 / 662 GB/s
      at 1 / 4 / 8 tokens per expert (868 GB/s HBM read)"
lineage:
  origin: Original to the Volta engine (Volta Main Claude session, documented in [local path]
    DESIGN.md 2026-10-21 and the volta.cuh header). Pre-swizzling weights at load into the order a
    kernel's lanes consume is a general GPU idea also used by Marlin, ExLlama and llama.cpp repacks;
    the specific lane map is derived from Volta's m8n8k4 fragment layout.
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

A dequant-in-register kernel where each lane decodes one weight row (as in
[volta-m8n8k4-register-dequant-gemm](volta-m8n8k4-register-dequant-gemm.md)) reads 32 different rows per warp at each
step. With row-major storage those 32 rows sit K/2 bytes (4-bit) apart, so every warp-wide 16-byte load touches 32
separate cache lines and the HBM stream collapses. The Volta engine measured 70-115 GB/s that way on a V100 whose HBM
reads at 868 GB/s.

The fix is to store the weights in the order the warp consumes them. Rows are grouped by 32, K is cut into 16-byte
units, and each unit is stored for all 32 lanes back to back: `[row group][unit][lane]`. Lane L's slot holds the 16
bytes of the row that lane owns, so a warp load is 32 consecutive `uint4`s, one contiguous 512-byte read.

## How it works

**Which row a lane owns.** The lane map is fixed by the MMA fragment, not chosen freely. In Volta's
`mma.m8n8k4`, with `q = (L>>2)&3` and `h = L>>4`, lane L supplies A row `8q + (L&3) + 4h` of the 32-row group. The
inverse, used by the packer, is

```
v_lane_of(rs) = 4*(rs >> 3) + (rs & 3) + 16*((rs >> 2) & 1)   // row slot rs in 0..31 -> lane
```

**vmoe layout (4-bit and 2-bit offset-binary, dense and early experts).**

- Weights: `[group][unit][lane]` as `uint4`. A unit holds 128/BITS weights of one row (32 at 4-bit, 64 at 2-bit);
  field f of 32-bit word w is weight `w*(32/BITS) + f`, value `(code - 2^(BITS-1)) * scale`.
- Scales: fp16, two per unit (words 0-1 and 2-3), so one per GS = 64/BITS weights (16 at 4-bit, 32 at 2-bit), stored
  `[group][K/GS][lane]` so the scale loads are coalesced the same way.
- Address of lane L's unit u in row group rg: `W + w_off + (rg*units_all + u)*32 + L`.

**LUT layout (MXFP4 exact, cb3, cb2 expert formats).**

- Words: `[row group][unit][word][lane]` as `u32`, with UW = 4 / 3 / 2 words per 32-weight unit for MXFP4 / cb3 / cb2.
  Each warp-wide word load is 128 contiguous bytes.
- cb3 packs 16 six-bit pair codes into 3 words: pairs 0-14 as five per word in bits 0-29, and pair 15 split two bits
  into the top of each word. cb2 packs 16 four-bit pair codes into 2 words. MXFP4 keeps its nibbles as they are.
- Scales: `[row group][unit][lane]` as one byte (E8M0 for MXFP4; for the codebooks an index into a 256-entry E4M3
  table in shared memory, times a per-matrix factor `VWork2::mul`).
- Weight order inside a unit stays natural, so the activation tile needs no K permutation.

**Packing.** `vlut_pack` runs on the GPU at load with one thread per (row, unit): it reads the row-major nibbles or
codes, builds the UW words and writes each to `outw[((rg*units + u)*UW + w)*32 + v_lane_of(r % 32)]`. Experts come
either from the official checkpoint's MXFP4 (re-packed per expert into the tier chosen by routing counts) or from the
project's portable GGUF, which stores row-major codes and scale bytes and is turned back into the kernel layout
matrix by matrix at load (engine/src/volta.rs around line 575). The quantized values do not change; only their
order does.

## Why it fits the hardware and the model

A V100 serves a warp load fastest when the 32 lanes hit consecutive addresses that fill whole 128-byte lines. The
interleave gives exactly that while keeping each lane's data in the register it needs for its MMA fragment, so the
kernel needs neither shuffles nor a shared-memory transpose of the weights. That matters on Volta because the
alternative, staging weights through shared memory for WMMA, was itself the bottleneck (160-330 GB/s).

Nothing in the layout depends on the model beyond the matrices being re-packable at load. It does tie the file in
memory to one kernel family: the row-group size (32), the unit size (16 bytes or one 32-weight unit) and the lane map
all follow the m8n8k4 fragment. A kernel built on `mma.m16n8k16` (sm_80+) would need a different lane map for the
same idea.

## Results

| Layout | Kernel | Condition | Bandwidth |
|---|---|---|---|
| Row-major | m8n8k4 register-dequant expert kernel | 4-bit, one V100 | 70-115 GB/s |
| `[group][unit][lane]` uint4 | same | 4-bit, 1 / 4 / 8 tokens per expert | 750 / 712 / 662 GB/s |
| `[group][unit][lane]` uint4 | same | 2-bit, 1 / 4 / 8 tokens per expert | 585 / 547 / 496 GB/s |
| `[row group][unit][word][lane]` u32 | plain read of the layout, full occupancy | lookup kernel lab (`tests/split_test.cu`) | ~850 GB/s |
| same | `vlut_*` lookup kernel, one row group per warp | lab | ~680 GB/s |

The plain-read row shows the u32 word layout itself streams at about 98% of the 868 GB/s HBM read figure; the gap to
the lookup kernel is load latency at the kernel's occupancy, not the layout.

## Tradeoffs and pitfalls

- The layout is private to the engine. The portable GGUF therefore stores row-major codes and the loader rebuilds the
  interleave, which costs load time but keeps the file independent of the kernel.
- N must be a multiple of 32 rows per group, and K a multiple of the unit size; the dense kernels added a
  one-row-group-per-warp variant (`vmoe_b4_n*_r1`) for matrices whose rows are not a multiple of 32 x 4 x 8.
- Scales must be interleaved the same way as the weights, or the scale loads become the uncoalesced stream.
- The vmoe format first carried one scale per unit; converting Q3_K experts exactly needed a scale per 16 weights, so
  the format moved to two scales per 16-byte unit. Any change of scale granularity changes both the packer and the
  kernel's scale index, since scales share the lane interleave.
- MXFP4 scale bytes are E8M0 and are turned into fp16 in the kernel as `2^(b-127)` clamped to fp16's normal exponent
  range (`min(max(b - 112, 1), 30) << 10`); scales outside that range saturate rather than overflow.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<./volta-m8n8k4-register-dequant-gemm.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<../serving-system/fast-load-time-weight-repack.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<../low-level-gpu/load-cache-path-qualifiers.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<./interleaved-small-batch-mmvq-per-arch-tables.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<../quant-weights/lloyd-fitted-scalar-codebook-experts.md>)

<!-- END GENERATED REFERENCES -->
