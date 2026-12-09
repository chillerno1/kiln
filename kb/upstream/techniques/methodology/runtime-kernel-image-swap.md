---
id: runtime-kernel-image-swap
name: Runtime kernel image swap via env var for in-engine A/B
category: methodology
secondary_categories:
  - serving-system
summary: Let the engine load an alternate cubin or fatbin named by an env var (POCKET_KERNELS)
  instead of its embedded kernel image, so rewritten kernels run in real serving, microbenchmarks
  and teacher-forced scoring without rebuilding the host binary, and gate them by
  position-by-position comparison with the reference image.
hardware:
  - RTX 5090 (sm_120a)
  - any CUDA GPU
  - MI325X (gfx942)
hardware_features:
  - cuModuleLoadData of a cubin/fatbin at startup
  - CUDA graphs
model_features: []
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.5-9B Q4_K_M GGUF (unsloth)
  - Qwen3.5-9B bf16
  - Qwen3.6-27B Q4_K_M
  - Qwen3.8-27B
bottleneck: other
related:
  - binary-image-parity-harness
  - fast-remote-kernel-iteration-loop
  - teacher-forced-ab-decode-timing
  - golden-reference-kernel-parity-gates
  - sass-resource-build-gate
  - ab-harness-build-isolation
  - lab-to-engine-transfer-pitfalls
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: kernel variants timed on rented pods without rebuilding the Rust binary (workflow speedup;
      no timing number)
  - project: sass
    status: default
    date: 2026-10-13
    result: engine check caught an FMA-contraction rounding difference in cuda-oxide kernels (172/220
      positions identical -> IDENTICAL after the fix) that random harness data hid; top-1 alone
      missed a Q4_K decode bug (216/220)
lineage:
  origin: "Original to the project's projects: the Pocket Engine session added POCKET_KERNELS at the
    project's request for the SASS Lab work (BRIEF.md step 5); no external source is cited in the
    commit or transcript."
  credit:
    - the project team
    - Pocket Engine session (Claude)
    - SASS Lab session (Claude)
  confidence: high
  source_urls: []
---

## What it does

An engine that embeds its compiled kernels in the host binary forces a full rebuild for every kernel variant, and
kernel-level test harnesses miss bugs that only show up with real checkpoints, real tensor layouts and real call
sequences. This technique adds one environment variable: when `POCKET_KERNELS` names a cubin or fatbin, the engine
loads that file instead of its embedded image. Any rewritten kernel set (hand-edited SASS, kernels generated from
Rust, a new tile shape) can then run inside the production binary: serving, the built-in microbenchmarks, and
teacher-forced scoring. A check script scores fixed prompts once with the reference image and once with the
candidate and compares the outputs position by position.

## How it works

**Loader (`pocket-engine/src/gpu.rs`, `Gpu::new`).** Read the file named by `POCKET_KERNELS` if set, otherwise use the
embedded `KERNEL_IMAGE`; copy it into a `u64`-aligned buffer (the driver wants an aligned image) and call
`cuModuleLoadData`. A read error becomes a config error naming `POCKET_KERNELS`. The candidate image must export every
kernel symbol the engine looks up, with the same signatures; in practice it is the full corpus image with some
kernels replaced (SASS Lab's `kernels/merge/merge.sh` produces such hybrids).

**Engine check (`sass-lab/kernels/engine/check.sh`).** Runs the release binary's `score` subcommand, which prefills
each prompt and then feeds each forced token as a decode step under CUDA graphs, on 5 fixture prompts (220 positions)
for Qwen3.5-9B, once with the reference image and once with the candidate:

```sh
POCKET_KERNELS=REF.cubin  pocket-engine score --model [local path] --max-seqs 8 \
    --prefix-cache 0 --no-vision tests/fixtures/qwen3.5-9b.pairs.json ref.json
POCKET_KERNELS=CAND.cubin ...same... cand.json
python3 kernels/engine/compare_scores.py ref.json cand.json
```

Because the engine is deterministic (one image scores identically run after run), the default verdict requires
IDENTICAL output and exits 1 otherwise. `--tolerant` (or `TOLERANT=1`) instead requires top-1 agreement >= 0.98,
top-5 set agreement >= 0.9 and max |delta logprob| <= 0.15. The thresholds were calibrated by scoring deliberately
perturbed images. A run takes ~20 s, 5 s of it loading weights from the page cache per image.
`phase0/engine/engine_check.sh` also saves 32 greedy completions and times 32-stream decode.

**Other entry points honor the variable too,** each checking a candidate against itself: `bench-attn --group 4
--tokens 1024 --check` (flash prefill vs paged decode), `bench-gdn --heads 32 --tokens 512 --chunk --check` (chunked
vs recurrent Gated DeltaNet), `bench-linear --model X.gguf --tensor ...` and `dequant` (quantized formats vs
cuBLAS/bf16). Path switches such as `POCKET_NO_WS` (route to portable kernels instead of warp-specialized ones) and
row/size thresholds (`POCKET_INT8_MAX_ROWS`, `POCKET_GEMV_ROWS`, `POCKET_SPLIT_MIN_KEYS` and others) let one session
A/B many variants without a rebuild.

## Why it fits the hardware and the model

Paid GPU time on a rented pod should go to timing, not to Rust rebuilds. Real checkpoints exercise shapes, quant
formats (Q4_K, bf16, FP4) and long decode sequences under CUDA graphs that random-data harnesses do not. Determinism
makes exact comparison possible, which is a much stronger gate than tolerance thresholds.

## Results

Verified on an RTX 5090, Qwen3.5-9B, 220 positions (`sass-lab/kernels/README.md` section 3):

| Candidate | Model / flags | Against the reference image | Verdict |
|---|---|---|---|
| corpus cubin | bf16 | IDENTICAL | PASS |
| `builtin` (embedded image) | bf16 | IDENTICAL | PASS |
| hybrid (3 kernels from PTX) | bf16 | IDENTICAL | PASS |
| perturbed (P1) | bf16 | 0 identical; top-1 217/220, top-5 210/220, max dlp 0.056 | FAIL; tolerant PASS |
| perturbed (P1, P2) | Q4_K_M GGUF | top-1 216/220, top-5 180/220, max dlp 0.33 | FAIL; tolerant FAIL |
| perturbed (P1, P3) | `--fp4` | top-1 212/220, top-5 171/220, max dlp 0.32 | FAIL |

Both images against Transformers on bf16: top-1 218/220 (the 2 misses are near-ties), median |dlogprob| 0.0003.

The check's most useful catch was in SASS Lab's cuda-oxide (Rust) kernels: the full hybrid image matched only 172/220
positions. LLVM folds `0 + a0*b0` to a product and then fuses the second product into the add instead of the first,
so the first two terms of a sum of products round differently from nvcc. Random harness rows (RMSNorm) hid it; the 9B
engine check caught it. The fix was explicit `fma_rn` chains, after which the image scored IDENTICAL.

## Tradeoffs and pitfalls

- **Top-1 agreement alone is a weak gate.** A Q4_K decoding bug kept 216/220 top-1 matches; top-5 agreement and max
  |delta logprob| exposed it.
- **Exact comparison needs a deterministic engine.** Run with `--prefix-cache 0` and fixed `--max-seqs` so the
  reference and candidate take the same paths.
- **Timing through merged images is biased.** `merge.sh` rebuilds the remaining CUDA kernels with `-rdc`, which by
  itself slows some of them (CUDA RMSNorm prefill x1.17-1.25, bit-exact). For speed claims compare against an `-rdc`
  build of the unmodified CUDA (`REF=rdc`), or time one kernel standalone.
- **Symbol compatibility is on you.** The loader does not check that the candidate exports the expected kernels; a
  missing symbol fails at first lookup.
- **Serialize GPU use.** Every SASS Lab GPU step takes `[local path]` so concurrent checks do not perturb
  each other.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)
- [One-command remote kernel experiment loop](<./fast-remote-kernel-iteration-loop.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
