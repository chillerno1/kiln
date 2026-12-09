---
id: golden-reference-kernel-parity-gates
name: Golden-fixture and CPU-reference parity gates for every kernel
category: methodology
secondary_categories:
  - numerics
summary: Gate every kernel change on independent references at the model's real dimensions (CPU
  f32/f64 implementations, a CPU reference forward, per-layer golden tensors from the reference
  model) plus bit-hash and bit-identity tests, and add localizing reports (per-layer residual error,
  per-stage dumps, per-head breakdowns) so a failure points at its cause.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - MI325X (gfx942)
  - B200 (sm_100a)
  - any CUDA GPU
hardware_features: []
model_features:
  - MoE routers with near-tie top-k
  - Gated DeltaNet
  - hyper-connections
  - PLE tables
  - EXL3 trellis weights
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Nanbeige4.3-33B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - gdn-output-gate-type-from-checkpoint
  - bitwise-exact-switch-sets
  - batch-invariance-score-test
  - adapter-overlay-reference-parity
  - binary-image-parity-harness
  - lossless-codec-exactness-gates
  - teacher-forced-reference-accuracy
  - tiny-synthetic-model-test-rigs
projects:
  - project: dsx
    status: default
    date: 2026-10-25
    result: 84 exact CUDA audit cases; 387,840 full-model logits and all 129,280 final logits match
      under buffer reuse and fused post-processing; MI325X GPU decode matches the CPU reference to
      bf16 rounding, with differences only at router near-ties
  - project: q4x
    status: default
    date: 2026-12-03
    result: 16/16 golden layer parity, mean KL 0.023508 on the teacher set held through the optimization
      waves; first golden check layer0_out cos 0.999581, layer39 0.994641
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Sublayer errors HC <= 7.7e-7, GDN <= 4.2e-4, QSA fp16 KV <= 1.4e-3, GPU MoE <= 2.9e-6, CPU
      MoE <= 1.1e-2; first real-pack eval passed first try at KL 0.00968, 98.69% top-1 (5 sequences)
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: Caught the unaligned KV prefill bug (fixed in f920faf); 262,016-token needle passed (prefill
      1,579 s = 165.9 tok/s, decode 5.32 tok/s at that context, RTX 5090)
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "Debugging aid for the 2-CTA B200 attention kernel: a racing warp shows as a 32-token block
      in one head, a wrong tile or swizzle as a column pattern"
lineage:
  origin: Original practice across the project's engine projects; no outside source cited. q4x and
    qfnx inherited it from dsx's core/ CPU reference, and the Nanbeige runtime was built from the
    dsx tree
  credit:
    - the project team
    - dsx Claude sessions
    - q4x agent swarm
    - qfnx Claude agent
    - Codex agent (Nanbeige)
    - pocket-engine Claude sessions
  confidence: medium
  source_urls:
    - https://github.com/turboderp-org/exllamav3
---

## What it does

Fast kernel work breaks numerics in ways that still produce fluent text: a wrong gate activation, a racing warp, a
misaligned KV write, a fused epilogue that rounds differently. Every one of the project's engines therefore gates kernel
changes on references that do not share code with the kernel under test, at the model's real dimensions. The checks
come in layers, from one kernel up to the whole model, and each layer has a report that says where a mismatch is.
A final teacher-logit KL check on real weights sits on top (see [teacher-logit-kl-quality-gate](<./teacher-logit-kl-quality-gate.md>)).

## How it works

The layers, as the projects built them:

| Layer | What is compared | Examples |
|---|---|---|
| Kernel vs CPU reference | each GPU kernel against a scalar CPU implementation at real widths | qfnx `cpu_ref.rs` per kernel family; Nanbeige packed EXL3 decode vs a CPU decoder, GEMV vs BF16 dequant, attention vs f64 causal softmax over independently decoded KV |
| Exact audits and bit hashes | bit-identical outputs across layouts, aliasing and fusion variants | dsx `t16-prefill-audit`: 84 exact cases covering every T16 bit width and layout in both projection dimensions, Hadamard in place, three attention implementations with aliased query/output, fused gate/up post-processing; per-kernel hashes in tests (for example `1148e32a0aaa9120` for `t16d_gemv`); q4x `trellis-test` against exllamav3's decode |
| Sublayer on identical inputs | each sublayer of a CPU f32 reference forward vs the GPU sublayer | qfnx: 4 real-width layers (GDN, PLE layer 1, QSA at layer 3) with all three expert tiers active |
| Golden per-layer tensors | intermediate tensors dumped by the reference model for a fixed prompt | q4x `golden_layers.safetensors`: 15 tensors for a 16-token prompt (embed_out, layer0_attn_in, layer0_gdn_out, layer1_ple_ids, layer1_ple_lookup, layer3_qsa_*, layer39_out, final_mixed, logits), compared by cosine and top-5 |
| Full model vs reference | logits per position: top logits, max abs dlogit, KL | dsx `check` runs a prompt through the GPU and the CPU reference of DeepSeek's `model.py`; qfnx free-running rms_rel |
| Revision vs revision, full vocabulary | every F32 logit of a held-out sequence, old build vs new build, compared bit pattern by bit pattern and by SHA-256 | dsx `DSX_EVAL_DUMP=PREFIX` (CLI-only hook writing `PREFIX.seqN.f32` after execution and timing), applied identically to both source revisions; the instrumented binaries embed each revision's original deployed CUDA fatbin byte for byte so a compiler change cannot confound the comparison |
| Identity tests | two paths that must agree bit for bit | qfnx graphs vs eager, device vs host MoE exchange, snapshot vs replay rollback, speculative greedy vs plain greedy over 64 tokens |

Localizing tools make a failure actionable:

- **Per-layer residual relative error** (dsx) shows the first layer that diverges.
- **Per-stage dumps** (dsx-amd): dump each intermediate (`qraw`, `kv`, `q`, `oq`, ...) for one token through the
  decode path and through the prefill path (`pf_*.bin`) and diff them. For the MI325X prefill bug this showed
  everything matched through attention, so the bug was after attention.
- **Per-head error report** (pocket-engine, `POCKET_CHECK_HEADS=1 pocket-engine bench-attn ... --check`): the
  largest difference per head, and for heads off by more than 5e-3, which tokens and columns. A race in one warp's
  rows appears as a contiguous block of 32 tokens in one head; a wrong tile or swizzle appears as a column pattern.
- **Attention audits at awkward positions** (Nanbeige): aligned and unaligned KV positions, 1/4/8/9/65/512 rows,
  padded splits (`DSX_NB_ATTN_AUDIT_ROWS`, `DSX_NB_ATTN_AUDIT_UNALIGNED`), then needle retrieval from 4K to 262K.

qfnx also runs the GPU tests per architecture (`QFNX_GPU_TESTS=1`, `CUDA_ARCHS=86,120`) and checks that no kernel
spills registers on sm_86.

## Why it fits the hardware and the model

MoE models make exact comparison hard at one point: the router's top-k. When two expert scores are within rounding
of each other, a GPU path and a reference can pick different experts, and the outputs then differ by far more than
rounding. dsx-amd's decode check logs these as "route differs at layer N" lines and treats differences at router
near-ties (around 1e-4) as expected. Exactness checks that must be bit-identical need the routing held fixed (dsx
runs them at `DSX_ADAPT=0` with equal GPU0 expert counts, because the adaptive expert cache changes which path
computes an expert).

Hybrid models add more state to compare: GDN recurrent state, conv history, PLE lookups, hyper-connection streams.
The golden tensor list in q4x picks one dump point per novel component for that reason.

## Results

| Project | Hardware | What the gates showed |
|---|---|---|
| dsx | 2x RTX 3090 + i7-12700K | 84-case exact audit passes; at fixed expert placement buffer reuse matches 387,840 full-model logits for a 3K prompt plus 8- and 1-token additions; fused post-processing matches all 129,280 final logits and the 64-token forced-continuation fingerprints |
| dsx | 2x RTX 3090 + i7-12700K, T16 v1 (correctness window, 2026-10-24) | deployed af2c154 vs reference f1f53e4 on the first 1,024-token held-out sequence, adaptation off, 8 CPU workers, equal placement (1,568 GPU0 / 2,794 GPU1 experts), rank-3 deferral: 0 of 132,253,440 F32 bit patterns changed, max abs logit difference 0, KL 0.160876 both, both 529,013,760-byte dumps with the same SHA-256; turning on only `DSX_QB_ROPE=1` reproduced the old failing arm exactly (KL 0.170395, top-1 0.822092), so the fused q_b RoPE stayed rejected |
| dsx-amd | MI325X | GPU decode matches the CPU reference to bf16 rounding; first check KL 7.14e-4 at position 0 with route differences at near-ties; per-stage dumps placed the prefill bug after attention |
| q4x | RTX 3090 x2 (the test machine) | First golden check: layer0_out cos 0.999581, layer39 0.994641, top-5 5/5, mean KL 0.0331; later 16/16 parity at mean KL 0.026056, then 0.023508, held through the optimization waves; 59 workspace tests including a 40,000-trial sampling exactness test |
| qfnx | RTX 5090 (tests), RTX 3090 x2 | Sublayer errors HC <= 7.7e-7, GDN <= 4.2e-4, QSA fp16 KV <= 1.4e-3, GPU MoE <= 2.9e-6, CPU MoE (int8 activations, 73% of picks) <= 1.1e-2; free-running rms_rel 1.45e-2 to 2.02e-2 with greedy tokens agreeing wherever the reference's top-2 gap exceeds 0.08; first real-pack eval passed first try at KL 0.00968, 98.69% top-1 on 5 sequences |
| Nanbeige runtime | RTX 5090 | Caught the unaligned KV prefill bug (f920faf); 262,016-token needle passed, prefill 1,579 s (165.9 tok/s), decode 5.32 tok/s at that context |
| pocket-engine | B200 | Per-head report used to separate warp races from layout bugs while building the 2-CTA attention kernel |

## Tradeoffs and pitfalls

- **Bit-exactness on one architecture does not carry to another.** FMA contraction of the same expression differs
  between kernels and between sm_86 and sm_120. dsx's rule: write the form out with intrinsics and check bit
  equality on the 3090, not only on the 5090.
- **Hold the compiler fixed when comparing revisions.** dsx's revision-vs-revision dump rebuilt only the Rust side
  and embedded each revision's original fatbin, because rebuilding the kernels with a newer NVCC would change
  rounding and hide or fake a regression. The same report notes the check clears the default configuration on one
  sample, not experimental flags or all inputs.
- **The CPU reference must come from the reference code, not from a spec.** qfnx's GDN gate bug would have passed a
  reference written from the spec (see [gdn-output-gate-type-from-checkpoint](<./gdn-output-gate-type-from-checkpoint.md>)).
- **Adaptive state breaks exact comparisons.** With the dsx adaptive expert cache on, KL takes a few discrete values
  per run (0.1509, 0.1516, 0.1578, ...) depending on the cache's trajectory. In qfnx an adaptive swap can move an
  expert between the GPU path and the CPU int8 path, which changes numerics slightly, so speculation is exact only
  with static placement within a request.
- **Small quality samples prove correctness, not improvement.** The Nanbeige 128-target PPL sample cannot show that
  a change improves quality; it can show that it did not break it.
- **Isolated kernel timings are not end-to-end.** The Nanbeige validation flushed L2 (256 MiB) before projection
  timings and still treated them as kernel numbers only.
- **A reference can be wrong at the edges too.** The qfnx GDN report found a doc comment in `cpu_ref` claiming
  "one-centered" gamma while the code (correctly) did not center it. Read the reference code, not its comments.
- **Generic max-error checks do not localize.** They say a warp-specialized kernel is wrong but not where; the
  per-head and per-stage reports exist for that.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)](<./gdn-output-gate-type-from-checkpoint.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<./adapter-overlay-reference-parity.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)
- [Exactness gates for lossless weight codecs](<./lossless-codec-exactness-gates.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Tiny / synthetic model rigs for cheap engine validation](<./tiny-synthetic-model-test-rigs.md>)

<!-- END GENERATED REFERENCES -->
