---
id: lossless-codec-exactness-gates
name: Exactness gates for lossless weight codecs
category: methodology
secondary_categories:
  - quant-weights
  - gemm-gemv
summary: Prove a packed lossless weight format bit-exact before using it (one-hot identity inputs so
  every output column must equal its weight column, plus an FP64 random check at a fraction of the
  tolerance), test worst-case exception densities measured on the real checkpoint and every nearby
  shape, and fall back to an uncompressed twin when a pack does not fit.
hardware:
  - H200 (sm_90a)
hardware_features:
  - prmt.b32 byte-permute table lookups
  - per-warp escape lists
model_features:
  - BF16 projection weights with narrow exponent range
  - F32 router split into BF16 hi/lo halves
models:
  - Muse Spark challenge model (BF16 projections board)
  - Muse-Spark-Open-816B-A42B-NVFP4 real checkpoint
bottleneck: quality
related:
  - lossless-12bit-coded-bf16-gemv
  - lossless-bf16-in-gemm-large-m
  - exact-fp32-router-bf16-hi-lo-split
  - golden-reference-kernel-parity-gates
  - bitwise-exact-switch-sets
  - correctness-soak-failure-rate
  - contest-rules-gray-area-review
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: v21 passes 720 gate calls with 0 failures; real-checkpoint escapes 0.007-0.050% (BF16
      projections) and 0.086-0.181% (router lo)
  - project: muse-kernel
    status: default
    result: m=1 pooler 13.29 vs SGLang 21.25 us (below the 14.0 us BF16 floor), qkv_gate 9.34 vs 14.10,
      o 5.10 vs 7.04
lineage:
  origin: "Two sources. The one-hot identity proof plus FP64 random check and the bf16-twin fallback
    are from Nathen Fernandes's public muse-bf16-proj submission. The exception-density gate,
    nearby-shape sweep and real-checkpoint sampling are original to the project's Muse kernel team
    (LESSONS 16b: gains must hold on real data)."
  credit:
    - Nathen Fernandes (NathenFernandes)
    - the project's Muse kernel team
  confidence: high
  source_urls:
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4
---

## What it does

A lossless weight codec (here, packing BF16 weights into 12 bits by coding the exponent relative to a per-matrix
window and patching out-of-window values from escape lists) cuts the bytes a memory-bound GEMV streams, while
promising outputs identical to the uncompressed kernel. The promise is only as good as its proof. A random-input
tolerance test can pass while a rare exponent, an escape-list edge, or a shape the tests never hit is decoded wrong.
These gates prove exactness directly and stress the parts that real data exercises more than synthetic data.

## How it works

**One-hot identity proof (NathenFernandes).** For a weight matrix W of shape n x k, feed the kernel the k x k
identity, one row per input vector, in batches of `rows_per_launch` rows (default 8; callers pass the plan's M, such as 8 x the instance's M tiles). Row i of the output is then column i of W,
exactly, with no accumulation. Compare the whole result with `torch.equal` against the BF16 weights (or, for the F32
router stored as BF16 hi + lo halves, against hi + lo in FP32). Any decode error in any weight shows up as a mismatch;
there is no tolerance to hide in.

**FP64 random check (NathenFernandes).** Random inputs for each M the kernel will see, with one spike row (all zero
except one 16.0) to expose single-weight errors through the accumulation path. The reference is `x.double() @
W.double().T`, cast to the output dtype. Pass criteria: all outputs finite, overall relative error at most a quarter
of the judge's tolerance (tol/4, with tol = 1e-2 for BF16 and 1e-4 for the router), every row's relative error under
tol, and the spike row under 2.5e-4.

**Fallback twin.** Packing builds per-warp escape lists for one launch geometry; if any list overflows its fixed
capacity, the packer returns None. `prepare()` then builds the same launch shape on uncompressed BF16 weights (the
"bf16 twin") and uses that. Every packed plan is verified with both checks inside `prepare()` before it is used.

The format being proven: per 1024 values, 1536 bytes. Each weight keeps its sign and raw low byte; the 7 high
exponent bits are coded as a 3-bit delta into an 8-wide window chosen per matrix as the histogram argmax; values
outside the window are XOR-patched from the escape lists. Decode uses two `prmt.b32` lookups into an 8-byte table plus
sign-placing shifts.

**Exception-density gate (Muse team, `gate_exc.py`).** Real checkpoints carry more out-of-window values than the
judge's generated weights, so the escape path runs more often and its edge cases matter more. `realw.py` measured the
real rates by HTTP range reads (the first 64 MB of each tensor) of the Muse-Spark-Open-816B-A42B-NVFP4 checkpoint at
layers 1/20/40/60 for q/k/v/gate/o, pooler, unpooler and router. `gate_exc.py` then injects exceptions per row tile at
0, 0.05% and 0.2%, runs the judge's own checks including its exact power-of-two probe rows, covers every coded M
bucket, and makes two consecutive calls to prove ring and barrier state is clean between calls. `nearby.py` runs M from
2 to 64 on all layers, since M 2-7 reuse the M8 plan, 9-15 the M16 plan, 17-31 the M32 plan, and 33-64 go to cuBLAS.

## Why it fits the hardware and the model

BF16 projection weights have a narrow exponent distribution: on the real checkpoint, exponent entropy is 2.55-2.86
bits, so an 8-entry window covers all but 0.007-0.050% of values and 12 bits per weight suffice. At small M the GEMV
is bound by weight bytes, so 12/16 of the bytes is a direct speedup; NathenFernandes's m=1 pooler ran below the
uncompressed 14.0 us BF16 floor. The F32 router, split into BF16 hi and lo halves, has a much wider lo-half
distribution (0.086-0.181% escapes), which is exactly where the exception path gets stressed.

## Results

| Check | Result |
|---|---|
| Real-checkpoint escapes, BF16 projections | 0.007-0.050% (generated weights 0.007%), window base 53-54, entropy 10.48-10.80 bits/weight |
| Real-checkpoint escapes, router hi / lo | 0.011-0.024% / 0.086-0.181% (lo up to ~25x generated) |
| gate_exc on v21 | 720 calls, 0 failures |
| Later gemv12 with SASS GEMM's trailer | gate_exc 720/720, nearby 0 failures, PDL output identical; m1 qkv 12.77 -> 12.49 us, pooler 17.58 -> 17.17 us |
| NathenFernandes m=1 timings | pooler 13.29 vs SGLang 21.25 us, qkv_gate 9.34 vs 14.10 us, o 5.10 vs 7.04 us |

The team's conclusion from the real-checkpoint sample: real weights fit the 12-bit code like generated ones and it
stays exact on any weights, but the exception-correction epilogue costs more on real data (1-7x the generated
exception count), so timing must also be checked at real densities.

## Tradeoffs and pitfalls

- Generated test weights understate exception density. A kernel that is only tested on them can pass the judge's
  tests and still be slow, or wrong at an escape-list edge, on the real model (LESSONS 16b).
- Fixed-capacity escape lists need a fallback path, and the fallback must also be verified; NathenFernandes checks
  every plan, packed or twin, inside `prepare()`.
- A second consecutive call catches state that leaks between calls (rings, barriers, counters). One call is not enough.
- Nearby shapes reuse plans built for other shapes; test every M the dispatcher maps to a plan, not only the scored Ms.
- The identity proof costs k / rows_per_launch launches per matrix in `prepare()`, which counts against the judge's 300 s limit on
  large matrices.
- The challenge's TASK.md explicitly allowed lossless compression; check the rules before relying on a codec.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [meta-models/Muse-Spark-Open-816B-A42B-NVFP4](<https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4>)

## Related techniques

- [Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs](<../gemm-gemv/lossless-12bit-coded-bf16-gemv.md>)
- [Lossless BF16 decode inside the GEMM mainloop at m >= 128 on Hopper](<../gemm-gemv/lossless-bf16-in-gemm-large-m.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)
- [Correctness soak tests to estimate official failure rate](<./correctness-soak-failure-rate.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)

<!-- END GENERATED REFERENCES -->
