---
id: tma-descriptor-and-alignment-pitfalls
name: "TMA usage pitfalls: alignment, swizzle boxes, descriptors, graph memory"
category: low-level-gpu
secondary_categories:
  - launch-fusion
  - moe
summary: Tensor-TMA shared destinations must be 128 B aligned (1024 B for 128B swizzle) and the
  innermost box must be at most 128 B under 128B swizzle; use .shared::cta destinations in
  non-cluster kernels and rely on dynamic smem already being 1024-aligned; TMA kernels inside CUDA
  graphs reserved about 14 MB per graph node; and moving grouped-GEMM tensor-map updates into weight
  preparation compiled cleanly but gave no measurable gain.
hardware:
  - RTX 5090 (sm_120a)
  - H200 (sm_90a)
  - H100 (sm_90a)
  - B200 (sm_100a)
hardware_features:
  - cp.async.bulk.tensor (tensor TMA)
  - cp.async.bulk (1-D TMA)
  - CUtensorMap descriptors in global memory / __grid_constant__
  - 128B / 64B / 32B shared-memory swizzle
  - .shared::cta vs .shared::cluster addressing
  - mbarrier arrive.expect_tx
  - CUDA graphs
  - driver-reserved 1 KB shared memory
model_features:
  - grouped MoE GEMMs with per-expert weight tensor maps
  - Gated DeltaNet decode state (32 KB per head)
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC moe_w4a16 and prefill_layer)
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - pocket-engine MXFP8/bf16 GEMMs (9b.gateup shape)
bottleneck: other
related:
  - prebuilt-per-expert-tma-descriptors
  - tma-copy-granularity-cost
  - opaque-pins-and-warp-uniform-indices
  - persistent-tma-mbarrier-ring-gemm-sm120
  - mbarrier-ring-protocol
  - grid-constant-kernel-params
  - gdn-decode-persistent-prefetch
  - cuda-graph-per-decode-step-shape
  - elect-sync-single-thread-issue
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: "Together with opaque() pins (225 -> 174 regs, loop 40% shorter): MXFP8 472 -> 526 TFLOP/s
      against cuBLAS 542; bf16 matches cuBLAS at 152 TFLOP/s; RTX 5090 at 2.0 GHz, 9b.gateup M=8192"
  - project: pocket-engine
    status: rejected
    date: 2026-10-14
    result: A kernel using TMA bulk copies cost ~14 MB of device memory per CUDA graph node, 3.4 GB
      across 9B's decode graphs; TMA staging rejected for graph-captured decode kernels
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: Error 716 on heads not at row % 8 == 0 (tensor-TMA destinations need 128 B alignment);
      restricted to valid heads it passed but M32 median 0.99669 (slower), only 4.2% fewer
      activation copies
  - project: muse-kernel
    status: rejected
    date: 2026-10-25
    result: "T753 sliding 760.320 -> 759.488 us (1.0011), 16K sliding 9058.320 -> 9056.460 us (1.0002),
      below 0.16% control movement: inconclusive, closed"
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "reference rules (no numbers): innermost box <= 128 B under 128B swizzle; one cute.copy may
      issue several TMA ops; allocate smem with the swizzle"
lineage:
  origin: The 128B-swizzle box limit and CuteDSL rules are from gau-nernst's blog 'Using TMA in
    CuteDSL' (surfaced by @Simon_Vt); the .shared::cta / alignment finding (sass-gemm), the
    graph-memory cost (pocket-engine), the 528 B pitch fault and the static descriptor screen (Muse)
    are original to the project's projects; the alignment and box limits themselves are documented
    constraints of the CUDA TMA API
  credit:
    - gau-nernst (Thien Tran)
    - "@Simon_Vt"
    - project contributors (pocket-engine)
    - sass-gemm agent
    - Muse Codex lanes
  confidence: high
  source_urls:
    - https://gau-nernst.github.io/cutedsl-tma/
    - https://x.com/Simon_Vt/status/2115730476459512195
---

## What it does

TMA moves tiles between global and shared memory from one thread, driven by a `CUtensorMap` descriptor, and is the
standard data path for Hopper and Blackwell GEMMs and attention. It has rules that fail loudly (illegal address,
error 716) and costs that fail quietly (extra instructions around each issue, device memory reserved by CUDA
graphs). This page collects the ones the project's projects hit, with what each cost and the fix.

## How it works

**1. Shared-memory destination alignment.** Tensor-TMA destinations must be 128 B aligned, and 1024 B aligned
when the tile uses 128B swizzle. In the Muse MoE kernel's G1 stage, paired 2D TMA activation copies used the
existing 528 B activation row pitch. Pair heads whose row offset was not a multiple of 8 rows landed at addresses
that were not 128 B aligned and faulted with error 716; an isolated probe with a 32 B offset confirmed the cause.
Only heads at `row % 8 == 0` were legal.

**2. Get 1024 B alignment for free.** Dynamic shared memory starts right after the driver's reserved 1 KB, so if a
kernel has no static shared memory, `extern __shared__ __align__(1024) uint8_t smem[]` is already 1024-aligned.
sass-gemm uses it as-is. Aligning the base at run time (round up the address) costs registers that ptxas then
rematerializes inside the main loop.

**3. Use `.shared::cta` destinations outside clusters.** With `.shared::cluster` addressing, ptxas emitted a
cluster-address check and a `CALL` slow path around every TMA issue. For a non-cluster kernel, `.shared::cta`
destination addresses remove both. In the same commit, the producer's state moved to shared memory so it does not
occupy a register in every thread, and the MX scale words are shifted per stage so the block-scale selectors are
compile-time constants.

**4. Box size under swizzle (gau-nernst).** With 128B swizzle the innermost TMA box dimension must be at most
128 bytes, 64 BF16 values. A [128, 128] BF16 tile with 128B swizzle gave an illegal memory access in CuteDSL;
BN = 64 fixed it. CuteDSL does not stop you from building an invalid TMA atom. The swizzle maps are 32B
`(1,4,3)`, 64B `(2,4,3)`, 128B `(3,4,3)`. Allocate the shared tensor with the swizzle
(`allocate_tensor(..., swizzle=...)`) or `tma_partition()` fails to compile. One `cute.copy()` may lower to several
`cp.async.bulk.tensor` instructions when Cute cannot infer the intent from the layouts, so check the PTX. The
multi-stage pattern is a stage mode on the smem layout `(BM, BK, stages)`, one full mbarrier per stage armed with
`arrive_and_expect_tx(bytes)`, and `stage = (stage + 1) % stages`.

**5. CUDA graph memory.** In pocket-engine, staging a Gated DeltaNet head's 32 KB state with one `cp.async.bulk`
would have been the natural design, but every graph node of a kernel using TMA bulk copies reserved about 14 MB
of device memory. With one decode graph per batch bucket and many nodes per graph, that was 3.4 GB on Qwen3.5-9B,
memory taken from the KV and state pools. The decode kernel stages state with `cp.async` instead; prompt attention,
which is not graph-captured, still uses TMA tensor maps.

**6. Static per-expert descriptors (no measurable gain).** A grouped TMA GEMM rewrites the weight and scale tensor
maps at each group transition. The Muse prefill lane moved those updates into weight preparation: an immutable
device-side bank of per-expert A (weight) and S (scale) tensor maps with an L1 coordinate basis, and per-CTA
selection of the right map. Activation and output descriptors stayed dynamic. It removed 280 static SASS sites per
GEMM while keeping 168 registers, zero local memory, the same roles, shared memory, stages and HGMMA order.

## Why it fits the hardware and the model

Rules 1 and 4 come from the TMA hardware's swizzle and address units, which work on 128 B lines and 1024 B swizzle
atoms. Rules 2 and 3 are ptxas codegen behavior around TMA issue in a producer warp, where every extra register
or branch is paid per stage. Rule 5 is a driver behavior that matters for decode engines that capture many graphs
(one per batch bucket or verify width). Rule 6 matters for MoE with many experts, where descriptor management is
the per-group overhead people reach for first.

## Results

| Change | Project, hardware | Result |
|---|---|---|
| `.shared::cta` destinations + dynamic smem used as-is + `opaque()` register pins | sass-gemm, RTX 5090 at 2.0 GHz, 9b.gateup M=8192 | MXFP8 472 -> 526 TFLOP/s (cuBLAS 542); bf16 at cuBLAS's 152 TFLOP/s; registers 225 -> 174, main loop 40% shorter (mostly from the pins) |
| TMA bulk copies in graph-captured GDN decode | pocket-engine, B200 / H100 | ~14 MB per graph node, 3.4 GB across 9B's decode graphs; rejected, cp.async used. The cp.async gdn_decode took 64 sequences of 27B's 48 heads from 115 to 78 us on B200 |
| G1 paired 2D TMA activation copies, 528 B pitch | Muse MoE, H200 | fault 716 off `row % 8 == 0`; valid-heads-only version M32 median 0.99669 (slower), 68 valid pairs across 1,620 rows, so only 4.2% fewer activation copies |
| Immutable per-expert A/S tensor-map bank | Muse prefill_layer, H200 | T753 760.320 -> 759.488 us (1.0011), 16K 9058.320 -> 9056.460 us (1.0002); control moved up to 0.16%; inconclusive, closed |

The static descriptor result did not distinguish "the original descriptor work was free" from "its cost was
cancelled by the added selection, uniform-datapath or descriptor-cache costs". An assumed 5 us saving in all eight
scored cases would have raised the board factor by only 0.27%.

## Tradeoffs and pitfalls

- **Check alignment of every TMA destination, not just the base.** A row pitch that is not a multiple of 128 B makes
  some rows illegal. No padding or box-height trick was found that made the 528 B pitch pay.
- **Do not align shared memory at run time** if the driver already gives you 1024 B alignment; it costs registers.
- **Measure graph memory when adding TMA to captured kernels.** Compare `cuMemGetInfo` before and after capture.
- **Validate TMA atoms yourself in CuteDSL**; it will build invalid ones.
- **Descriptor work may not be where the time goes.** Removing 280 static sites per GEMM moved nothing; price it
  before building a descriptor bank (see [prebuilt-per-expert-tma-descriptors](<./prebuilt-per-expert-tma-descriptors.md>) for the related design).
- **`.shared::cluster` costs even without clusters**: a check and a slow-path call per issue.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Using TMA in CuteDSL](<https://gau-nernst.github.io/cutedsl-tma/>)
- [Post by @Simon_Vt](<https://x.com/Simon_Vt/status/2115730476459512195>)

## Related techniques

- [Prebuilt per-expert TMA descriptors](<./prebuilt-per-expert-tma-descriptors.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<./tma-copy-granularity-cost.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<../gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<./mbarrier-ring-protocol.md>)
- [const __grid_constant__ kernel parameter structs](<./grid-constant-kernel-params.md>)
- [Persistent prefetching GDN decode kernel](<../linear-attention-ssm/gdn-decode-persistent-prefetch.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)

<!-- END GENERATED REFERENCES -->
