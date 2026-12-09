---
id: snapshot-recurrent-state-rollback
name: Snapshot-based recurrent/conv state rollback after rejected drafts
category: linear-attention-ssm
secondary_categories:
  - speculative
  - launch-fusion
summary: While verifying drafts, write the recurrent and conv state after each verified token into
  spare state slots or snapshots, and on rejection adopt or copy back the accepted position's state,
  using one batched copy kernel instead of dozens of memcpys.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4
hardware_features:
  - grid-stride vectorized D2D copy (uint4)
  - free state-slot pool
model_features:
  - Gated DeltaNet recurrent state
  - causal conv1d state window
  - PLE dilated conv state (Qwen4)
  - sparse attention indexer cache (Qwen4)
  - MTP head
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
bottleneck: VRAM capacity
related:
  - replay-ssm-verify-rollback
  - native-mtp-chained-self-speculation
  - hybrid-prefix-cache-periodic-state-anchors
  - gdn-in-kernel-prefix-snapshot
  - gdn-state-half-precision-storage-fp32-math
  - ple-conv-history-rewind-by-recompute
  - compressed-window-kv-speculative-rewind
  - speculation-on-off-governor
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "enables MTP drafting with zero recomputation: Qwen3.5-9B on an RTX 5090, 1 request 85 ->
      152 tok/s, 16 in flight 917 -> 1,274 tok/s (MTP as a whole); ~24 MB of borrowed slot per draft
      token on 9B"
  - project: q4x
    status: superseded
    date: 2026-12-03
    result: 61 cuMemcpyDtoDAsync calls -> 1 launch; rollback 0.07-0.10 ms host-visible, ~96 us/step
      kernel (v0.1.3 trace); GDN part superseded by ReplaySSM in v0.1.4 (87423ef), conv/PLE part
      kept
lineage:
  origin: Snapshot per draft position is the standard approach in vLLM and SGLang ('storeall' in the
    TreeWY paper). pocket-engine's variant of lending free state slots for the step, and q4x's
    single-launch batched copy, are original to those projects.
  credit:
    - project contributors (pocket-engine)
    - the project team + q4x agents
    - vLLM and SGLang (storeall baseline)
    - TreeWY authors (taxonomy)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2608.20961
    - https://arxiv.org/abs/2610.13778
---

## What it does

Checking T draft tokens advances a hybrid model's recurrent state (and its short conv history) through all T of
them. When the target model rejects draft i, the state must go back to what it was after the last accepted token.
Attention KV can simply be truncated; recurrent state cannot. The snapshot approach saves the state after every
verified token and, once the accept count is known, makes the right one current. It is exact and simple, and it
is what vLLM and SGLang do by default. Its cost is memory and write bandwidth: one full state per draft position per
sequence.

Two engines built two variants:

- **pocket-engine: spare state slots.** The verify step writes each position's state straight into a free state
  slot borrowed for that step, and "rollback" is adopting the slot of the last accepted token. There is no copy at
  all and no permanent per-sequence memory for drafting.
- **q4x: snapshots plus one batched restore kernel.** The verify step writes snapshots; after rejection a single
  kernel copies the accepted position's GDN states, conv tails and PLE conv state back, replacing 61 separate
  `cuMemcpyDtoDAsync` calls.

## How it works

**pocket-engine.** A sequence that verifies drafts names, in `outs[s * spec + i]`, the state slot that should hold
its state after its token i; `outs[s * spec] < 0` marks sequences that are not verifying. Its tokens run as decode
tokens (paged attention and the per-token recurrence), even though there are several. The recurrence kernel, after
finishing token i, stores the state to `slots[outs[s * spec + i]]` instead of the sequence's own slot. After
sampling, the engine adopts the slot of the last accepted position as the sequence's state and returns the others
to the pool. Slots come from the free pool of the step, so when capacity is available drafting costs nothing per
sequence; when not enough free slots exist, the step falls back to plain decoding for that sequence. Each draft
token borrows ~24 MB on Qwen3.5-9B (BF16 state). Verifying sequences only join while the step stays under 96 rows,
where the matmuls are still weight-read bound, and fully verifying steps replay CUDA graphs.

**q4x.** The verify kernels stream S after each token t < T-1 into snapshot buffers (`snap_S`), along with conv
history and the PLE conv ring. `rollback_gdn_ple_batched` takes device tables of destination and snapshot pointers
and copies, in one launch with grid `n_gdn * 9 (+1 for PLE)` and 256 threads: each layer's FP16 state (1 MB, 8
CTAs per layer) plus its conv history (96 KB, 1 CTA), and the PLE history (128 KB, 1 CTA), all with 128-bit `uint4`
loads and stores. The same kernel shape was later extended to looped per-pass states as `rollback_spec_batched`.
qfnx kept the same snapshot path (`gdn_rollback_batched` copying `snap_S[n_keep - 1]`) as `SpecRollback::Snapshot`,
the test and fallback mode behind ReplaySSM.

## Why it fits the hardware and the model

The approach pays when state memory is cheap relative to recomputation. For pocket-engine's small dense Qwen3.5
models at a few drafts per step, borrowed slots cost nothing permanent, and no kernel time is spent on copies at
all, since writing the state to a different slot is the same store. At 27B x 64 sequences x k=3 drafts, however,
the survey estimated ~18 GiB of slots, which binds; that is the regime where ReplaySSM or TreeWY become worth their
complexity.

On q4x's 3090, the separate memcpys were launch-bound (61 small calls per rejected step), so fusing them into one
grid-stride kernel removed host overhead. The bandwidth cost stayed: at M=8 the verify wrote ~210 MB of snapshots
per step, which is why q4x moved the GDN part to ReplaySSM in v0.1.4 and kept the batched copy only for the small
conv and PLE states.

## Results

| Project | Conditions | Measured |
|---|---|---|
| pocket-engine | RTX 5090, Qwen3.5-9B, `--mtp 2` | 1 request 85 -> 152 tok/s; 16 in flight 917 -> 1,274 tok/s (MTP speculation overall, which this rollback makes free of recomputation) |
| q4x v0.1.1-v0.1.3 | 2x RTX 3090, Qwen4-35B-A3B, MTP/DFlash2 M=8 | rollback 0.07-0.10 ms (ARCHITECTURE.md), 0.08-0.11 ms (agent swarm report); host rollback time ~0.00 ms; kernel ~96 us/step; still ~30 MB copied per rejected step |
| q4x v0.1.4 | same | GDN snapshots replaced by ReplaySSM: -468 MiB GPU0, ~0.01 ms rollback |

## Tradeoffs and pitfalls

- **Memory scales with drafts x sequences.** k drafts need k extra state copies per verifying sequence for the step
  (TreeWY's "storeall"). It is fine while memory does not bind; at 27B x 64 x k=3 it does.
- **Write bandwidth.** Every verify writes T-1 full states per layer even when everything is accepted. On a
  decode-bound GPU that is ~210 MB per step on Qwen4-35B-A3B at M=8.
- **Slot exhaustion must degrade gracefully.** pocket-engine falls back to plain decoding for a sequence when the
  step has too few free slots; without that, drafting under load would block admissions.
- **Many small copies are launch-bound.** Restoring 30 layers' states, conv tails and the PLE ring with individual
  memcpys took 61 calls; batch them into one kernel driven by a device pointer table.
- **All per-token state must be covered.** q4x's rollback also restores the conv1d ring, QSA KV position, PLE conv
  ring and the sparse-attention indexer cache; missing any one gives wrong next tokens while the GDN state looks
  right.
- **Keep it as the reference.** Even after moving to ReplaySSM, q4x and qfnx keep snapshot rollback as the oracle
  that replay must match byte for byte.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](<https://arxiv.org/abs/2608.20961>)
- [ReplaySSM: Cache SSM Inputs, Not State](<https://arxiv.org/abs/2610.13778>)

## Related techniques

- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<./gdn-in-kernel-prefix-snapshot.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [PLE conv history rewind by recompute for speculative rollback](<../speculative/ple-conv-history-rewind-by-recompute.md>)
- [In-place rewind of windowed/compressed attention state after verify](<../kv-cache/compressed-window-kv-speculative-rewind.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<../speculative/speculation-on-off-governor.md>)

<!-- END GENERATED REFERENCES -->
