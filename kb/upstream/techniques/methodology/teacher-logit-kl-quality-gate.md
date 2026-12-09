---
id: teacher-logit-kl-quality-gate
name: Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs
category: methodology
secondary_categories:
  - quant-calibration
  - numerics
summary: Store the full-precision teacher's top-k log-probs on a fixed eval set once (a small binary
  fixture), teacher-force every candidate build through the real engine, and score it by KL(teacher
  || model) over the teacher's top-k, top-1 agreement and perplexity, so every quant and kernel
  change gets one comparable number with explicit pass bars.
hardware:
  - any; used on 2x RTX 3090 (the test machine)
  - 8x V100-SXM2-32GB
  - MI325X
  - RTX PRO 6000
  - RTX 5090
hardware_features: []
model_features:
  - MTP head (qfnx also scores draft acceptance)
  - MoE routing near-ties
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - teacher-mass-masked-kl-buckets
  - teacher-forced-ab-decode-timing
  - teacher-forced-reference-accuracy
  - position-bucketed-long-context-kl
  - cross-publisher-eval-scale-normalization
  - reasoning-length-overthinking-metric
  - task-eval-vs-hosted-paired-significance
  - golden-reference-kernel-parity-gates
  - noise-injection-error-probes
  - server-side-eval-endpoints
  - rco-riemannian-bit-allocation-teacher-kl
  - int8-per-token-head-kv-cache
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "Basis of every dsx quality number: v1 0.462 / 71.5% -> v4b 0.373 / 74.4% at 148 GB; T16
      0.196; MXFP4+3-bit on MI325X 0.049; reproduced Unsloth UD-IQ1_M 0.275 / 78.8% through
      llama.cpp on the same set"
  - project: volta
    status: default
    date: 2026-10-24
    result: "Final 8xV100 GGUF: DP KL 0.126695 / top-1 84.32% / ppl 8.9423, HP 0.129511 / 84.08% /
      8.9417 over 8,184 positions; gate ppl <= 9.0423, KL <= 0.131695, top-1 >= 83.8231%"
  - project: q4x
    status: default
    date: 2026-12-03
    result: 11 configs on 7,418 positions; picked trellis_backhalf_int5.2 (24.51 GB, Prose+Long KL
      0.01941 ref / 0.02049 live) as the Pareto knee; caught NVFP4 KV (All-6 0.19481 vs 0.14987
      int8)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "49 held-out sequences, 21,115 rows, top-64: q8 KV KL 0.00849 vs nvfp4 KV 0.01209 (q8 stays
      default); int8 GPU experts 0.00849 -> 0.00783; f16 GPU1 prefill transport bit-identical
      (0.0078258)"
lineage:
  origin: "KL against a stored full-precision reference is established quant practice (llama.cpp's
    llama-perplexity --kl-divergence-base / --kl-divergence, PR #5076 by ikawrakow, Jan 2024). The
    DeepSeek eval set and its FP8 top-256 teacher log-probs are Lucebox's; dsx built its own scorer
    around them; q4x designed the Q4XTEVAL fixture and layer-streamed BF16 teacher; qfnx inherited
    Q4XTEVAL and added remaining-mass reporting."
  credit:
    - Lucebox (1017 eval set, FP8 top-256 teacher log-probs)
    - ikawrakow / Iwan Kawrakow (llama.cpp KL-divergence tooling)
    - the project team and the dsx, volta, q4x and qfnx agent sessions
  confidence: high
  source_urls:
    - https://github.com/ggerganov/llama.cpp/pull/5076
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
---

## What it does

Every quant, kernel and dtype change in these engines can move quality a little. Perplexity on some text is a weak
signal for that: it mixes the model's own uncertainty with the change's error and depends on which text you use.
KL divergence from the original model's next-token distribution measures only the change's error. The gate stores
the teacher's top-k log-probabilities once for a fixed set of sequences, then teacher-forces every candidate build
through the real engine and computes, per position, KL(teacher || model) over the teacher's top-k, whether the
model's argmax equals the teacher's, and the model's NLL of the true next token. Means over all positions give three
numbers that are comparable across builds, engines and even publishers, provided they use the same eval set and
the same KL estimator.

## How it works

**The fixture.** Two layouts are in use.

- *Lucebox 1017 set (dsx, volta).* 8 sequences x 1,024 tokens of held-out text with the FP8 model's top-256
  log-probs at every position: `heldout.i32 [S][L]`, `teacher_idx.i32` and `teacher_lp.f32` `[S*(L-1)][K]`. 8 x 1,023
  = 8,184 scored positions.
- *Q4XTEVAL v1 (q4x, qfnx).* One binary file, written by `write_teacher_eval_bin` in `probes/run_bf16_teacher.py`:
  a 32-byte little-endian header (`magic "Q4XTEVAL"`, `version 1`, `num_seqs`, `topk`, `vocab_size` 248,320, `flags`,
  reserved), a 40-byte record per sequence (16-byte zero-padded name, `seq_len`, reserved, `tok_offset u64`,
  `data_offset u64`), then 8-byte-aligned payloads: `L` u32 token ids, then `(L-1)*topk` u32 top-k ids in descending
  log-prob followed by `(L-1)*topk` f32 log-probs. Row t predicts token t+1. q4x stores top-256 over 6 domains
  (`code_rust`, `agentic_tools`, `math_proof`, `factual_recall`, `code_python`, `long_qsa_2304`; 7,418 positions, the
  last sequence 2,304 tokens so the QSA sparse indexer's 2,048 budget is exceeded). qfnx stores top-64 for 49
  held-out sequences (21,115 tokens) from a corpus disjoint from calibration.

The teacher log-probs are normalized over the full vocabulary before truncation, so the stored values are true
teacher log-probs, not a renormalized top-k.

**Producing the teacher without fitting it.** q4x's teacher is the BF16 Qwen4-35B-A3B (70.78 GB) on a pair of 24 GB
3090s, run layer by layer in Transformers: 40 layers in 16.3 s with minimal VRAM, PLE shards read by direct mmap
byte offsets instead of safetensors slicing to avoid disk thrash. The same pass writes golden per-layer hidden states
(`golden_layers.safetensors`: embed_out, layer-0 attention input and GDN output, layer-1 PLE lookup/output, post-QSA,
final logits, MTP logits) and 35 tokenizer cases, which the per-kernel parity gates use.

**Scoring.** All four engines compute the same estimator per row:

```rust
let lse = log_sum_exp(logits);                 // model log-softmax over the full vocab
let nll = -(logits[target] - lse);
let kl  = sum over (tid, tlp) in teacher_topk: exp(tlp) * (tlp - (logits[tid] - lse));
let top1_agree = argmax(logits) == teacher_topk_ids[0];
```

Means give KL@topk, top-1 agreement and PPL = exp(mean NLL). The estimator ignores teacher mass outside the top-k, so
it is a truncated KL. qfnx prints the teacher's mean top-k mass next to it (0.9926 on its fixture), a `kl_bucketed`
variant that adds one tail bucket (a lower bound on full KL), top-1/top-5 agreement in both directions, and MTP
draft acceptance measured during the same teacher-forced pass. A unit test in each engine scores the teacher against
itself and requires KL < 1e-5.

**Which path runs.** dsx `eval` scores through the prefill path; `eval --decode` runs one token at a time through
the decode kernels, deferral and the adaptive cache (see the teacher-forced A/B page). volta's `--chunk k` sets the
step size. q4x added `Q4X_EVAL_CHUNK=8` so eval runs through the T=8 verify kernels.

**Gates.** The bars the projects used:

| Project | Bar |
|---|---|
| dsx | KL change <= 0.001 for a kernel claimed exact; <= +0.01 for a deliberate approximation (deferral) |
| volta | Proposed KL <= 0.12 (about Unsloth UD-Q2_K_XL's 0.114); after the 2026-10-24 run, fixed alarm bounds relative to frozen DP: ppl <= DP + 0.1 (9.0423), KL <= DP + 0.005 (0.131695), top-1 >= DP - 0.5 pt (83.8231%) |
| q4x | `bf16_sanity` must read KL ~0 first; parity gate 16/16 top-1 and mean KL under a threshold on 16 positions plus per-layer rel_l2; full eval per domain |
| qfnx | KL <= 0.01 (0.008-0.01) after every numerics change |

## Why it fits the hardware and the model

The teacher is the one thing that does not fit the target box (FP8 DeepSeek V4.1 Flash, BF16 Qwen4 at 70 GB), so
its outputs are computed once (on a pod, or layer-streamed) and the fixture is tiny: tens of MB for top-256 over a
few thousand positions. Each candidate run then costs minutes: volta's 8,184 positions took 47.8 s on 8x V100;
qfnx's 21,115 rows run at 150-192 rows/s. MoE models with near-tie routers make small numeric changes flip expert
choices downstream, which perplexity barely registers and KL does.

## Results

dsx, Lucebox 1017 eval, 148 GB allocations (FINDINGS 7):

| Build | KL | Top-1 | PPL |
|---|---|---|---|
| v1, 2.0 bpw per layer | 0.462 | 71.5% | 11.66 |
| v2, one budget for layers 2-36 | 0.395 | 74.1% | 10.93 |
| v4, + 128-block Hadamard rotation | 0.382 | 74.9% | 10.69 |
| v4b, + least-squares scale refit | 0.373 | 74.4% | 10.68 |
| Lucebox ROCMFP 2.5 bpw (reference) | 0.253 | 78.7% | 9.78 |
| Unsloth UD-IQ1_S via llama.cpp (~122 GB) | 0.361 | 75.1% | 10.76 |
| Unsloth UD-IQ1_M via llama.cpp (~140 GB) | 0.275 | 78.8% | 10.11 |

Later dsx numbers on the same scale: T16 0.196 (published, prefill path, deferral off), MXFP4 + 3-bit on MI325X
0.049-0.051 / 90.6-90.8%, icecubetr's 2.6-bit GPTQ (188 GB) 0.197 / 82.6%. Because the set is public, outside
releases quote it too: peasantsmith's Maya GGUF (GPTQ-style IQ2_XXS/IQ3_XXS with sequential calibration, 178 GB)
published KL 0.195 on the Lucebox eval (`docs/published-quants.md`). The gate also killed attempts: v5
(per-layer KL-sensitivity weighting) 0.3759 vs v4b's 0.3746, no gain; v6 (Unsloth's layout in dsx formats) 0.400,
worse.

volta (8x V100, final GGUF, 8,184 positions): DP 0.126695 / 84.3231% / 8.9423; HP 0.129511 / 84.0787% / 8.9417
(HP minus DP +0.002816 KL, inside the gate). Three v3 runs passed the fixed bounds at KL 0.129370-0.131653.

q4x (Qwen4-35B-A3B, 7,418 positions): `profile_a_q8` Prose+Long KL 0.01637 / 96.66%, `qwen4-best`
(trellis_backhalf_int5.2, 24.51 GB) 0.01941 ref and 0.02049 live; `gptq_had_int4` 0.04324. The offline PyTorch
reference and the live CUDA engine read the same fixture, so ref-vs-live gaps are visible (0.01941 vs 0.02049). Q8
hyper-connections cost +0.0012-0.0016 teacher KL and were kept BF16.

qfnx (Qwen3.8-Flash-Next, 21,115 rows, top-64): q8 KV 0.00849 / 98.56% / MTP-1 acceptance 89.10%; nvfp4 KV 0.01209 /
98.34% / 88.50%; int8 T16Fast GPU experts 0.00783 / 98.59% / 89.16% at 192.0 rows/s (v1 150.5); f16 GPU1 prefill
transport bit-identical at 0.0078258.

## Tradeoffs and pitfalls

- The estimator must match to compare numbers: top-256 truncated KL is not full KL, and a top-64 number is not a
  top-256 number. Report the teacher's remaining mass (qfnx) and never compare to EXL3 perplexities on different text.
- 8 x 1,024-token web text never exercises the sparse attention indexer past ~2K context, long agentic contexts,
  or reasoning length; add long-window KL, a reasoning-length check and task evals.
- Tuning on the gate makes it non-independent: T16's output gains (gate/up x1.13 at K1.5, x1.04 at K2) were chosen
  on the Lucebox set, so 0.196 is not an independent estimate. Keep a held-out set (qfnx's fixture is disjoint from
  calibration).
- Placement and residency change rounding. Fix expert placement and set `DSX_ADAPT=0` for A/Bs; adaptive-cache KL
  takes discrete per-run values with ~0.005 spread.
- Small parity sets are noisy: q4x's 16-position parity KL was dominated by 1-2 positions (position 11 swung
  0.08-0.51), and atomicAdd split-K ordering made it nondeterministic. The many-position teacher eval is the stronger
  judge.
- Eval chunks of at most 16 tokens miss prefill paths and the CUDA-graph forward (`enqueue_graph_body`): Q8
  hyper-connections passed eval but broke graph-mode MTP acceptance (2.59 vs 5.37 tokens/step). Run acceptance tests
  in graph mode too.
- Chat-templated sequences contain loss-masked system/user positions whose teacher is high-entropy; they dominate
  the mean (see [teacher-mass-masked-kl-buckets](<./teacher-mass-masked-kl-buckets.md>)).
- volta found CPU-reference logit spot checks too noisy to gate on (FP8 fake quant of KV and attention outputs and
  near-tie router scores amplify FP16 differences); the project team changed the process to spot checks in development and a full
  teacher eval at each phase end.
- Producing the teacher needs the full-precision model once (q4x: 113 GB of BF16 files).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [KL-divergence](<https://github.com/ggerganov/llama.cpp/pull/5076>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)

## Related techniques

- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<./teacher-mass-masked-kl-buckets.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Cross-score published quants on one eval scale](<./cross-publisher-eval-scale-normalization.md>)
- [Reasoning length (overthinking) as a quant quality metric](<./reasoning-length-overthinking-metric.md>)
- [Tiered task evals against the hosted model with paired significance](<./task-eval-vs-hosted-paired-significance.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Noise/error injection probes for KL resolution and error character](<./noise-injection-error-probes.md>)
- [Server-side KL eval, metrics and short-read endpoints](<./server-side-eval-endpoints.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
