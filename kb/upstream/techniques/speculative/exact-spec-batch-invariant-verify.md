---
id: exact-spec-batch-invariant-verify
name: "Exact-speculation mode: verify rows bit-identical to T=1 decode"
category: speculative
secondary_categories:
  - numerics
summary: An opt-in mode in which every kernel of a verify step computes each row with the same
  operation order as a single-token decode, so speculative greedy output is bit-identical to plain
  greedy; it costs the INT8-MMA speedup at T=2..16 and is therefore off for serving.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
hardware_features:
  - dp4a INT8 GEMV
  - INT8 mma.sync (the fast path given up)
  - deterministic split-K
  - fixed split counts
model_features:
  - MTP-1 draft chain
  - Gated DeltaNet + QSA sparse attention layers
  - hyper-connection sites
  - MoE with GPU/CPU expert tiers
  - shared expert
models:
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - batch-invariant-gemm-numerics
  - deterministic-fixed-order-reductions
  - deterministic-multiblock-argmax-lowest-index
  - drafter-only-changes-under-greedy-verify
  - replay-ssm-verify-rollback
  - int8-mma-small-batch-verify-gemm
  - native-mtp-chained-self-speculation
projects:
  - project: qfnx
    status: opt-in
    date: 2026-12-08
    result: "RTX 5090 synthetic: batch-invariant verify T=4 6.4 -> 7.2 ms, T=16 21.1 -> 26.5 ms; with it
      off, verify T=5 8.08 -> 7.23 ms (shared expert 1.56 -> 0.68 ms); default switched to off"
lineage:
  origin: original to qfnx (built by the project's agent swarm; research pass NEO_ENGINES_RESEARCH_V2
    item 2.6 proposed making the strict mode optional). The general batch-invariance idea was
    popularized by Thinking Machines Lab's 'Defeating Nondeterminism in LLM Inference' (general
    knowledge; not in our sources).
  credit:
    - the project team agent swarm (qfnx)
    - Thinking Machines Lab (batch-invariance concept, general knowledge)
  confidence: medium
  source_urls: []
---

## What it does

Greedy speculative decoding is supposed to be lossless: the output should equal plain greedy decoding. In practice
the verify step runs T rows through kernels that pick different tilings, split counts or tensor-core paths than a
T=1 decode, so floating-point results differ in the last bits, and at a near-tie the argmax can flip. The
speculative output then differs from plain greedy in rare places. qfnx's `--exact-spec` mode removes that
difference: every kernel in a T <= 16 step computes each row exactly as it would at T=1. With it on, speculative
greedy output is token-identical to plain greedy, which makes speculation testable by exact comparison. It costs
verify speed, so serving runs with it off.

## How it works

`QfnEngineConfig::batch_invariant` sets `Ctx::inv` for decode and verify steps. Each layer function checks it and
chooses a kernel whose per-row arithmetic does not depend on T:

- **Single dense matrices** (`linear`, single-matrix `q8_multi`): the fast path at T >= 2 is INT8 `mma.sync` or a
  deterministic split-K kernel, neither bit-identical to T=1. In invariant mode, quantize the activations to Q8 and
  use the dp4a GEMV (`gemv_q8_dp4a`) for every T, the same kernel T=1 uses.
- **Dual and triple GEMVs** (fused Q/K/V and similar): the "rows" Q8 GEMV family is already bit-identical to T=1 for
  every T, so it is used unchanged.
- **Sparse attention (QSA)**: the split-KV count must not depend on T. Graph steps normally use 16 splits for T < 8;
  invariant mode pins `n_splits = QSA_MAX_SPLITS`.
- **Shared expert**: use the fused "rows" kernel at every n instead of the batched path.
- **Routed experts**: the int8 T16 kernels (dp4a at T=1, INT8 MMA at T=2..16) keep group sums exact in integers, so
  any warp split gives the same bits; invariant mode nevertheless uses the fp32 T16 kernels kept for prefill, plus
  a fixed CPU/GPU-stream row share.
- **Hyper-connection sites**: the row path is bit-identical for T = 1..16 as is.

Rollback is orthogonal: verify runs GDN in ReplaySSM mode and replays only the accepted prefix, which is exact by
construction ([replay-ssm-verify-rollback](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)).

Tests: speculative greedy is token-identical to plain greedy over 64 tokens, and graphed vs eager runs are
identical.

## Why it fits the hardware and the model

The cost is the INT8 tensor-core speedup at T=2..16, which is exactly the regime of a K=4-5 verify. On qfnx the
biggest single loss was the shared expert, which runs once per token in invariant mode. The mode matters most on
a model with several numerically distinct paths (MoE GPU and CPU tiers, sparse attention splits, fused HC sites),
where near-tie flips are more likely to appear. For a dense model with one GEMM path, a batch-invariant GEMM
alone ([batch-invariant-gemm-numerics](<../numerics/batch-invariant-gemm-numerics.md>)) may be enough.

## Results

qfnx, RTX 5090, synthetic layers (the real 177B model was not measured in this mode):

| Measurement | Invariant off | Invariant on |
|---|---|---|
| verify T=4 | 6.4 ms | 7.2 ms |
| verify T=16 | 21.1 ms | 26.5 ms |
| verify T=5, 16-layer model | 7.23 ms | 8.08 ms |
| shared expert within that T=5 step | 0.68 ms | 1.56 ms |

The config comment records about 0.9 ms per 16-layer verify T=5 step, mostly the per-token shared expert. The
default switched to off for serving.

## Tradeoffs and pitfalls

- Exact only with static expert placement. qfnx's adaptive expert swaps can move an expert between the GPU tier
  (exact) and the CPU int8 tier mid-request, and the CPU tier's int8 activations differ slightly from the GPU's, so
  the two runs being compared take different numeric paths. Use `--adapt-swaps 0` for identity tests, or
  `--sync-swaps` for run-to-run determinism of one mode.
- With the mode off, greedy speculative output can differ from plain greedy at rare near-ties. That is acceptable
  for serving but makes "spec on vs off" comparisons noisy; quality gates should use KL against a teacher, not
  token identity.
- Every kernel family needs an audit: one kernel whose split count depends on T (QSA) or which switches to split-K
  for wide inputs (single-matrix `gemv_q8`) breaks identity for the whole step.
- Documentation drift: `docs/ENGINE_STATUS.md` L99 still says batch-invariant verify is "on by default", while
  `config.rs` defaults it to false. The code is authoritative.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Drafter-only changes are lossless under greedy verification](<../methodology/drafter-only-changes-under-greedy-verify.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)

<!-- END GENERATED REFERENCES -->
