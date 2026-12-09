---
id: gdn-decode-decay-hoist-barrier-cut
name: Hoist FP64 decay math to one thread and cut barriers in GDN decode
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - numerics
  - speculative
summary: In a shared-memory GDN decode/verify kernel, compute the per-token decay g and beta once
  per head in thread 0 (instead of in every thread, in FP64 on a GPU with 1/64-rate FP64), broadcast
  them through shared memory, give the two block reductions separate shared buffers so per-token
  barriers drop from 5 to 3, and skip the last token's rollback snapshot because the final state is
  kept anyway.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
hardware_features:
  - SM86 FP64 at 1/64 rate
  - __syncthreads cost
  - shared-memory broadcast
model_features:
  - Gated DeltaNet, 32 value heads x 128x128 FP16 state, 30 of 40 layers
  - per-token snapshots for MTP / DFlash2 verify rollback
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - gdn-decode-transposed-zero-barrier
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - gdn-decode-register-resident-state
projects:
  - project: q4x
    status: superseded
    date: 2026-12-03
    result: "2x RTX 3090, Q4X_PROFILE verify step: GDN 5.39 -> 4.60 ms at T=8, 8.77 -> 6.63 ms at T=16"
lineage:
  origin: Original to q4x (Stage-B profiling pass with Q4X_PROFILE); no external source cited
  credit:
    - the project team + q4x agents (Antigravity session deeb3335)
  confidence: high
  source_urls: []
---

## What it does

q4x's first FP16-state decode/verify kernel (`gdn_recurrent_f16`, 128 threads per value head, each thread holding
32 state rows of one value column, partial sums reduced through shared memory) recomputed the per-token decay in
every thread, in double precision:

```
g    = exp(-exp(A_log[hv]) * softplus(a[t, hv] + dt_bias[hv]))     (exp, log1p, exp in FP64)
beta = sigmoid(b[t, hv])
```

g and beta are scalars per (token, value head), so 127 of 128 threads did redundant work, and on an RTX 3090 FP64
runs at 1/64 of the FP32 rate. The Stage-B pass on 2026-12-03 fixed that and two other per-token costs. At the
time GDN was about 5.4 ms of a 25 ms verify step with 8 tokens (M=8) on Qwen4-35B-A3B.

## How it works

Three changes in `[revision omitted]`:

1. **Hoist the decay.** Only `tid == 0` computes `-exp(A_log)` once and, per token, softplus, g and beta. It writes
   `gb_sh[2]` in shared memory before the barrier that already publishes q, k and v, so no new barrier is added.
   That is 128x fewer FP64 transcendentals.
2. **Separate reduction buffers.** The `k^T S` partials and the `q^T S` partials shared one `red_sh[4][32]` buffer,
   which needed a barrier before reuse and one after. With `red_sh_k` and `red_sh_o` the barrier between the
   update and the output reduction goes away, and the loop's trailing barrier is skipped on the last token
   (`if (t + 1 < T)`). The session's summary says barriers per token went from 5 to 3; counting the diff gives 5 to 4
   on every token but the last, which has 3 (after the q/k/v load, after the `k^T S` partials, after the `q^T S`
   partials, plus the trailing one when another token follows).
3. **Skip the last snapshot.** Verify writes a state snapshot after each token so a rejected draft can roll back.
   When all T tokens are accepted the final state is kept anyway, so the snapshot for `t = T - 1` is never read.
   Writing only `t < T - 1` saves about 30 MB of HBM traffic per step.

## Why it fits the hardware and the model

GeForce Ampere has almost no FP64 throughput, so any FP64 in a per-token loop is expensive even if the FLOP count
looks small. The model makes the hoist free: GDN's gate and write strength are per head, not per element. The
barrier cut matters because a verify step runs T tokens serially inside the kernel, and every barrier is paid T
times.

## Results

From the Q4X_PROFILE M=8 forward on 2x RTX 3090, Qwen4-35B-A3B:

| Tokens per verify (T) | GDN before | GDN after |
|---|---:|---:|
| 8 | 5.39 ms | 4.60 ms |
| 16 | 8.77 ms | 6.63 ms |

The whole Stage-B pass (which also pre-warmed the PLE table and changed other kernels) took the M=8 step from
25.3 ms to 20.8-20.9 ms.

## Tradeoffs and pitfalls

- The hoist keeps FP64 for the decay, it just runs it once. q4x later dropped FP64 entirely (FP32 `log1pf` / `__expf`
  per thread) when it rewrote the kernel without shared memory; see [avoid-slow-libm-and-fp64-in-hot-kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>) and
  [gdn-decode-transposed-zero-barrier](<./gdn-decode-transposed-zero-barrier.md>). In that rewrite every thread computes g in FP32 again, which is cheaper than a
  shared-memory broadcast once there are no barriers at all. The ReplaySSM verify kernel instead computes g and
  beta for all T tokens in T threads once per CTA.
- Skipping the last snapshot is only valid when the rollback logic treats "all accepted" as "keep the live state";
  a rollback path that always copies `snap_S[n_keep - 1]` would read an unwritten slot when `n_keep = T`.
- softplus switches to the identity above 20 to avoid overflow; keep that guard when moving the math.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Zero-smem, zero-barrier GDN decode with transposed state and streaming stores](<./gdn-decode-transposed-zero-barrier.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)

<!-- END GENERATED REFERENCES -->
