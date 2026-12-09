---
id: binary-image-parity-harness
name: Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)
category: methodology
secondary_categories:
  - low-level-gpu
summary: Load a reference and a candidate cubin into one CUDA context and run hundreds of real
  launches with deterministic inputs and the engine's own launch math, comparing every output buffer
  exact or by ULP/code distance; prove the harness catches bugs with a deliberately perturbed image,
  and use it (not a static hazard checker) as the gate for SASS edits and front-end ports.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - CUDA driver API cuModuleLoadData
  - sm_120 scoreboard/stall semantics
  - nvlink relocatable device code
model_features: []
models:
  - Qwen3.5-9B
  - Qwen3.5-27B (shapes)
  - pocket-engine kernel set
bottleneck: quality
related:
  - sass-schedule-mutation-search
  - sm120-sass-control-code-hazard-model
  - sass-listing-and-cubin-patching
  - runtime-kernel-image-swap
  - typed-rust-kernels-cuda-oxide
  - golden-reference-kernel-parity-gates
  - teacher-forced-reference-accuracy
  - avoid-unlicensed-nvidia-re-dumps
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: 608 cases over 348 of 350 pocket-engine kernels; reference vs itself 604/604 bit-exact;
      perturbed image 66 FAIL; final all-Rust (cuda-oxide) image 604/604 bit-exact under --strict
      and +5% end-to-end decode (3,468-3,527 -> 3,668-3,696 tok/s, 9B Q4_K_M, 32 streams)
  - project: sass
    status: default
    date: 2026-10-13
    result: basalt missed every single-edit failure produced in sass-lab and a real uniform-register
      hazard in sass-gemm (illegal address, 0 errors reported); the bit-exact GPU gate caught all of
      them
lineage:
  origin: Original to the project's sass-lab / sass-gemm work (agent-built, 2026-10-13). The static
    checker it was compared against is basalt by sunnypatell (Apache-2.0, clean-room sm_120 hazard
    checker), which the project's sass-gemm brief listed with 'verify their claims before relying on
    them'.
  credit:
    - the project team
    - Claude (sass-lab and sass-gemm sessions)
    - sunnypatell (basalt)
  confidence: high
  source_urls:
    - https://github.com/sunnypatell/basalt
---

## What it does

When the kernels of an engine are rewritten in another front end (here, pocket-engine's 350 CUDA C++ kernels ported to
typed Rust via cuda-oxide) or edited at the SASS level (stall counts, yield bits, instruction order), the question is
whether the new binary computes exactly what the old one did. Static tools cannot answer it: a hazard checker models
only part of the hardware, and end-to-end model checks are too coarse to localize a bug. The harness answers it per
kernel. It loads the reference image and the candidate image into the same CUDA context, runs the same launches on
both from the same input snapshot, and compares every output buffer under a rule chosen by data type. A deliberately
broken image proves that the harness notices.

The companion finding is negative and just as important: basalt, the best public sm_120 hazard checker, missed every
single-edit failure the team produced, so the GPU bit-exact comparison is the gate and the checker is only a cheap
pre-filter.

## How it works

**Harness** (`[local path]`, Rust, the same cudarc 0.19.10 raw `driver::sys` bindings
pocket-engine uses):

1. Both images load with `cuModuleLoadData` (cubin, fatbin or PTX, which the driver JIT-compiles). Kernels the
   candidate lacks are reported `MISSING`, not failed, so partial ports can be tested.
2. A case is a set of named device buffers, optional setup launches and the launches under test. Inputs are
   deterministic: splitmix64 seeded by case name and buffer name. Quantized weights are random blocks with sane f16
   scales in the exact device layout the kernels read.
3. Setup launches run on the **reference** image to produce realistic intermediates (gdn_prep scratch for gdn_scan,
   tiled weights for qtile, FP4 tiles and MXFP8 activations for qfp4, split partials for attn_merge/qmma_finish). All
   buffers are then snapshotted, and each image starts from the snapshot.
4. Launches use the engine's own launch math (split-K from the SM count and the 64 MB workspace, `split_ranges` for
   decode attention, `fa_shape`, `gdn_split`), identical grids, blocks and dynamic shared memory (opt-in above 48 KB
   set on both).
5. Every output buffer is compared, checked for having been written at all, and checked for non-finite reference
   values (a warning, so an input that does not exercise a kernel is visible). The largest error is always reported.

Comparison rules:

| Rule | Used for | Passes when |
|---|---|---|
| exact | dequant, embed, repack/tile, FP8/FP4 weight conversions, sampled ids, MTP metadata, bf16 copies | every byte equal |
| codes <= 1 | E4M3 values and E8M0 scales produced from float activations | sign-magnitude codes within one step |
| bf16 <= 2 ulp or 2e-3 rel | every bf16 float output | per element |
| f32 <= 64 ulp or 1e-4 rel | f32 outputs (logits, GDN state in f32) | per element |

`--strict` turns every tolerance off. Timing interleaves the two images in alternating order, writes a 256 MB buffer
before each sample to flush the 5090's 96 MB L2, and reports median, p10-p90 and the candidate/reference ratio.

Coverage: 608 cases over 348 of the 350 kernels at Qwen3.5 9B and 27B shapes, covering norms, GDN conv/recurrent and
chunked prefill, paged and flash attention (bf16 and E4M3 caches), all 19 quantized formats (dequant, qgemv rows 1-8,
qmma rows 5-160 with split-K), FP8/FP4 conversions, sampling, MTP and vision kernels.

**Proving sensitivity.** `kernels/perturb/build.sh` builds a copy with three one-constant edits: P1 `1.f/sqrtf` ->
`rsqrtf` in rmsnorm; P2 the Q4_K/Q5_K 6-bit scale mask `& 63` -> `& 62`; P3 the MXFP8 scale divisor 448 -> 440. A
harness that passes this image is broken.

**Engine-level check.** pocket-engine's `Gpu::new` loads `POCKET_KERNELS=<cubin|fatbin>` in place of its embedded
image, so `kernels/engine/check.sh CANDIDATE.cubin` runs the release binary's teacher-forced `score` on the repo's
fixture (5 prompts, 220 positions) with each image and compares position by position. The engine is deterministic, so
the default verdict requires IDENTICAL output; `TOLERANT=1` requires top-1 >= 0.98, top-5 set >= 0.9 and max
|dlogprob| <= 0.15, calibrated on the perturbations.

**Partial ports.** `kernels/merge/merge.sh hybrid.cubin ported.ptx ...` renames the ported entry points out of the CUDA
build with `-D<name>=<name>__cuda` (the kernels are `extern "C"`, so no source edits), compiles the CUDA side with
`-rdc`, assembles the PTX with `ptxas -c` and links both with `nvlink`. This produces a complete image, which the
engine requires because it looks up every kernel at load.

**SASS-edit gate** (sass-lab `phase0/sass/`, sass-gemm `tools/sass_search.py`): run basalt differentially
(`basalt_diff.sh BASE VARIANT...` prints only the findings that are new relative to the baseline cubin) as a cheap
filter; then require bit-exact outputs on 5-8 inputs, with every variant in its own process because a fault kills the
context; then require nvdisasm to decode the whole image; then identical greedy completions end to end. In sass-gemm's
mutation search a candidate must add no basalt errors over baseline, then match the PTX build bit for bit
(`my_bench --exact`, 5 launches), and only then is it timed at fixed base clock with ncu.

## Why it fits the hardware and the model

On sm_120 fixed-latency instructions are not interlocked: a stall count that is too short silently reads a stale
register, and the result is wrong data rather than a fault. That makes SASS edits uniquely dangerous and makes a
bitwise comparison on real hardware the only reliable check. The per-dtype rules exist because a front-end port can
legitimately change float rounding in a few places (for example `rsqrtf` vs `1/sqrtf`), and the harness should report
those as tolerable differences while `--strict` still shows them.

## Results

On the RTX 5090 (sm_120a, 170 SMs):

| Comparison | Result |
|---|---|
| Reference vs itself | 604 run, 604 PASS, all bit-exact; 4 SKIP (Hopper 227 KB shared-memory shapes). Timing noise of identical code: median ratio 1.00, p5-p95 0.988-1.019; all 525 cases >= 10 us within 0.95-1.09 |
| Reference vs perturbed image | 66 FAIL, 2 PASS within tolerance, 536 bit-exact. P1 moved single bf16 outputs by 1 ulp (within tolerance; `--strict` fails them). P2 failed every q4_k/q5_k dequant, embed, qgemv, qmma case and `tile_q4_k`, while `qtile_q4_k_*` stayed bit-exact because they read tiles the reference made. P3 failed every MXFP8 producer |
| Reference vs hybrid image (3 kernels reassembled from PTX) | 604/604 bit-exact; `-rdc` changed no other kernel |
| Final all-Rust cuda-oxide image (eae1b3e) | 604/604 bit-exact under `--strict`; engine `score` IDENTICAL on 9B bf16, 9B Q4_K_M and 9B `--fp4` (220/220 positions); 32 served greedy completions identical to stock |
| End-to-end decode, 9B Q4_K_M, 32 streams x 192 tokens, interleaved | stock 3,468 / 3,509 / 3,527 tok/s vs Rust 3,696 / 3,677 / 3,668 / 3,689 tok/s, about +5% (from bit-exact CUDA-level improvements applied during the port, not from Rust itself) |

Engine-level check on the perturbed images: bf16 with P1 gave 0 identical runs but top-1 217/220 and max dlp 0.056
(FAIL, tolerant PASS); Q4_K_M GGUF with P1+P2 gave top-1 216/220 (tolerant FAIL); `--fp4` with P1+P3 top-1 212/220.
Top-1 agreement alone is a weak gate: the Q4_K decoding bug kept 216 of 220 picks.

basalt ([sunnypatell/basalt](<https://github.com/sunnypatell/basalt>) @ddf3ba0) against real failures:

- sass-gemm: it caught an injected short stall (IADD -> F2I, 4 -> 1 cycles) and flagged 3 likely false-positive WAR
  warnings, but did not model UTMALDG/UTMACCTL/NANOSLEEP/FENCE and missed a real hazard: moving `MOV R184, UR19` one
  slot earlier at the loop top read the stage index before the previous iteration's uniform-datapath update landed.
  The kernel hit an illegal address with basalt reporting 0 errors. Several mutation-search candidates passed basalt
  and failed bit-exactness.
- sass-lab: on stock ptxas output it reported 32 "errors" (all `gdn_prep` IMAD.WIDE -> SHF at 4 cycles) and 494
  warnings, so it can only be used differentially. It missed all three single-edit failures (ISETP, IADD, HMMA
  edits), caught the bulk stall trim (27 new RAW errors, e.g. FFMA -> F2FP at 3 of 4 cycles), and does not model yield
  bits.

## Tradeoffs and pitfalls

- **Pageable `cuMemcpyHtoD` races a non-blocking stream.** The first harness version saw run-to-run differences
  between identical kernels: a synchronous copy from pageable memory can return before its DMA lands, and
  non-blocking streams do not order against it. Use stream-ordered async copies (pocket-engine stages through pinned
  memory on its stream).
- **The L2-flush fill value biases timings.** Flushing with zeros before one image and ones before the other made
  identical code look up to 18% apart on some quantized GEMMs (qmma_iq1_m_16). Write the same value for both.
- Synthetic inputs do not cover everything. Paths behind arguments the cases leave at their common value (speculative
  `spec > 1`, prefix-cache snapshots, GGUF's tiled value-head order, Block128 FP8 outputs) and the LM-head shape
  (N = 248,320) were not covered; real weights are covered only end to end.
- Hopper-only kernels (`attn_ws_g4/g6`) are empty on sm_120 and need `CUtensorMap` arguments the harness did not
  support yet.
- Run each SASS variant in a fresh process: a fault poisons the context and every later result in it.
- A static checker's silence is not evidence. Its false positives on compiler output mean it must be diffed against a
  baseline, and its false negatives mean it can never be the last gate.
- Timing below about 10 us is dominated by event resolution; use `--reps 10` there.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)

## Related techniques

- [Verified search over SASS schedules and control bits](<../low-level-gpu/sass-schedule-mutation-search.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<../low-level-gpu/sm120-sass-control-code-hazard-model.md>)
- [SASS control-field listing and in-place cubin patching](<../low-level-gpu/sass-listing-and-cubin-patching.md>)
- [Runtime kernel image swap via env var for in-engine A/B](<./runtime-kernel-image-swap.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<../low-level-gpu/typed-rust-kernels-cuda-oxide.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Don't build on unlicensed NVIDIA machine-description dumps](<./avoid-unlicensed-nvidia-re-dumps.md>)

<!-- END GENERATED REFERENCES -->
