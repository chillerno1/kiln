---
id: gdn-decode-transposed-zero-barrier
name: Zero-smem, zero-barrier GDN decode with transposed state and streaming stores
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - speculative
summary: Store the GDN state transposed as S[hv][dv][dk] so each warp owns whole dv rows and each
  lane holds 4 contiguous dk values loaded as one 64-bit half4; every reduction is then a warp
  shuffle, the kernel uses no shared memory and no __syncthreads, and per-token rollback snapshots
  go out with st.global.cs streaming stores so they do not evict useful L2 lines.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
hardware_features:
  - warp shuffles
  - 64-bit uint2 (__half4) vector loads/stores
  - st.global.cs.v2.u32 cache-streaming stores
  - __launch_bounds__(128, 6)
model_features:
  - Gated DeltaNet, 32 value heads x 128x128 FP16 state, 30 of 40 layers
  - per-token state snapshots for MTP / DFlash2 verify rollback
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - gdn-decode-register-resident-state
  - gdn-decode-decay-hoist-barrier-cut
  - gdn-state-half-precision-storage-fp32-math
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - gdn-chunked-wy-tensor-core-prefill
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, M=8 verify: GDN 0.88 -> 0.39 ms per step; agent reported 147.1 -> 13.1 us per
      layer; M=8 step 15.17 ms (398.5 tok/s, pp512 gen128), 16/16 parity"
lineage:
  origin: Implemented in q4x's v0.1.1 pass right after the agent read sfumato-ai/seppia's
    src/kernels/gdn/recurrent.cu (seppia is a bare-metal C++/CUDA sm_86 Qwen4 engine); our sources
    do not show whether seppia uses the same transposed layout, so the exact design may be q4x's own
  credit:
    - sfumato-ai (seppia)
    - "@FraZuppichini (pointed the project team to seppia)"
    - "@superalesha (alesha-pro/Strata, read in the same research pass)"
    - simplexai-labs (PolyStrata, searched in the same pass)
    - the project team + q4x agents
  confidence: medium
  source_urls:
    - https://github.com/alesha-pro/Strata
    - https://github.com/sfumato-ai/seppia
    - https://x.com/FraZuppichini/status/2128867971699261661
---

## What it does

q4x's earlier decode/verify kernel stored the state as `[dk][dv]`, gave each thread one value column, and reduced
`k^T S` and `q^T S` partials through shared memory with block barriers on every token (see
[gdn-decode-decay-hoist-barrier-cut](<./gdn-decode-decay-hoist-barrier-cut.md>)). Transposing the stored state turns every reduction into a reduction along a
row that one warp owns, so the shared memory and all barriers go away. The kernel also writes per-token snapshots
for speculative rollback with a streaming cache hint.

## How it works

`gdn_recurrent_f16`, grid `(32 value heads, 16)`, block 128 (4 warps), `__launch_bounds__(128, 6)`:

- **Ownership.** Block y covers dv rows `8y .. 8y + 7`; warp w owns rows `dv0 = 8y + 2w` and `dv0 + 1`; lane l owns
  `dk = 4l .. 4l + 3` of both. Each lane holds 2 x 4 floats of state.
- **Loads.** State rows are FP16, loaded as one `uint2` per row per lane (4 halves, 64 bits), converted to two
  `float2`. q and k for the token come as `float4` `__ldg` loads of the same dk range.
- **Per token** (all in registers):

  ```
  g, beta computed per thread in FP32 (log1pf / __expf, softplus guard at 20)
  s0 *= g; s1 *= g
  kv_mem_r = warp_sum(dot4(s_r, k))          r = 0, 1
  delta_r  = (v[dv0 + r] - kv_mem_r) * beta
  s_r     += k * delta_r
  o_r      = warp_sum(dot4(s_r, q))          lane 0 writes o
  if snapshots and t + 1 < T: st.global.cs.v2.u32 of s0, s1 into snap_S[t]
  ```

- **Store.** The final state goes back as two `uint2` stores per lane after the token loop.
- **Shared memory 0, `BAR.SYNC` 0** in the SASS, as the source comment records.

The streaming store (`st.global.cs`, "cache streaming, likely accessed once") marks snapshot lines for early
eviction. During an M=8 verify, T-1 full state copies per layer are written and almost never read back (only on a
rejection), so letting them stay in L2 would push out the weights and activations the next kernels need.

q38x and qfnx use the same transposed layout with 4 dv rows per warp (grid `(nv, 8)`) and add a shared-memory
hoist of g and beta for the T tokens; that hoist needs one barrier at kernel start but none per token.

## Why it fits the hardware and the model

A 128-wide row of the transposed state is exactly 32 lanes x 4 halves, so one warp covers it with one 64-bit load
per lane and reduces it with 5 shuffle steps. GDN's decay and write strength are per-head scalars, so nothing needs
cross-warp communication. On an RTX 3090 the old kernel's per-token block barriers stalled four warps on the slowest
one T times per verify; with only warp shuffles, warps of a block run independently and 6 blocks per SM hide latency.

## Results

On 2x RTX 3090, Qwen4-35B-A3B, MTP/DFlash2 verify with M=8:

| Measurement | Before | After |
|---|---|---|
| GDN time per verify step, summed over 30 layers (release notes) | 0.88 ms | 0.39 ms |
| gdn_recurrent_f16 per layer (agent's profile, together with dropping FP64 decay math) | 147.1 us | 13.1 us |
| Full M=8 step | n/a | 15.17 ms (398.5 tok/s on pp512, gen128), 16/16 parity, mean KL 0.023508 |

The two "before" numbers do not reconcile (0.88 ms over 30 layers is about 29 us per layer, not 147 us); the
after numbers agree (13.1 us x 30 = 0.39 ms). Treat 0.88 -> 0.39 ms per step as the comparable pair.

## Tradeoffs and pitfalls

- The transposed layout changes the state format: the prefill (WY scan), snapshot, rollback and ReplaySSM kernels
  must all use `S[hv][dv][dk]`, and HF/reference states are `[hv][dk][dv]`, so tests must transpose (qfnx's header
  notes this).
- Every thread recomputes g and beta in FP32. That is cheaper than a barrier here; with FP64 it was not (see
  [gdn-decode-decay-hoist-barrier-cut](<./gdn-decode-decay-hoist-barrier-cut.md>) and [avoid-slow-libm-and-fp64-in-hot-kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)).
- Snapshot writes still cost HBM bandwidth (T-1 states per layer per step); the streaming hint only protects L2.
  ReplaySSM (record k, v, g, beta per token, replay accepted tokens later) removes them entirely: about 240 MB per
  step of snapshot writes in q4x.
- Skip the snapshot for the last token (`t + 1 < T`): the live state already holds it.
- After this change a DFlash2 acceptance swing between two runs (73.8% vs 7.8%) prompted a determinism check with and
  without CUDA graphs; it was a separate drafter issue, but any barrier-free rewrite deserves the same race check.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Hoist FP64 decay math to one thread and cut barriers in GDN decode](<./gdn-decode-decay-hoist-barrier-cut.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)

<!-- END GENERATED REFERENCES -->
