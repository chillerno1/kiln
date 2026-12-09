---
id: ple-conv-history-rewind-by-recompute
name: PLE conv history rewind by recompute for speculative rollback
category: speculative
secondary_categories:
  - model-specific
  - linear-attention-ssm
summary: On speculative rejection, rebuild the per-layer-embedding (PLE) causal-conv history window
  for the accepted prefix from the pre-step history and the step's still-resident conv inputs,
  instead of snapshotting the whole history buffer after every verify row; qfnx uses it as the
  default rollback for Qwen3.8-Flash-Next and keeps snapshots only as a test path.
hardware:
  - 2x RTX 3090 (sm_86)
hardware_features:
  - device-to-device copies avoided
  - one small elementwise rewind kernel
model_features:
  - PLE (per-layer n-gram embedding) post-ops with a short depthwise causal conv over
    hyper-connection streams
  - hyper-connections (4 streams x 2, 560)
models:
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - ple-gate-and-dilated-conv-on-gpu
  - replay-ssm-verify-rollback
  - snapshot-recurrent-state-rollback
  - native-mtp-chained-self-speculation
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured as a speed change; avoids snapshotting 16 x 9 x 10,240 floats per verify; the
      hc.rs test checks rewind against snapshot rollback over a 13-token sequence in 7 steps
lineage:
  origin: Original to qfnx (built by the agent swarm's HC/PLE port agent; no outside source cited in
    the transcript). It applies the replay-instead-of-snapshot idea that qfnx's GDN ReplaySSM
    rollback uses to the PLE conv history.
  credit:
    - the project's qfnx agent swarm (HC/PLE port agent)
  confidence: high
  source_urls: []
---

## What it does

Qwen3.8-Flash-Next adds per-layer n-gram embeddings (PLE) whose post-ops include a short depthwise causal
convolution over the hyper-connection streams, and the conv keeps a history window of its recent inputs per layer.
Speculative verify advances that window by every verify row; when the target rejects drafts, the window must go back
to the state after the last accepted token.

The obvious way is to snapshot the history after every verify row and copy the accepted row's snapshot back. In
qfnx the snapshot is 16 x 9 x 10,240 floats (16 verify rows times the history window times the 4 x 2,560 stream
width), per PLE instance, every step. Rewind by recompute keeps only the pre-step history and the step's conv
inputs, which the forward already wrote, and rebuilds the accepted window from them.

## How it works

The relevant qfnx functions in `ops/hc.rs`:

- `ple_post_ops(..., t, save_snap)` runs three kernels for a t-token step: `ple_gate_and_norm` (gated key/value,
  norms, writes `conv_in`), `ple_conv_residual` (the causal conv over `hist` + `conv_in`, added to the streams), and
  `ple_history_advance`, which saves the pre-step window into `h.prev` and shifts the t new inputs into `h.hist`. With
  `save_snap` it also writes one window snapshot per token.
- `ple_rollback(accepted)` launches `ple_history_rewind` (one thread per channel of the HCD = 4 x 2,560 width,
  blocks of 256): each thread loads its channel's 9-entry pre-step window from `prev` into registers and runs the
  same `ple_hist_window` helper the advance uses, with n = `accepted` rows of `conv_in`, so the result is exactly
  the window the advance would have produced for an `accepted`-token step. The window length is
  `PLE_HIST = (PLE_KERN - 1) * PLE_DIL = 9` because the conv is dilated. It requires
  that `sc.conv_in` still holds that step's inputs, so it must run before the next step overwrites the scratch.
- `ple_rollback_snap(accepted)` is the snapshot alternative: one device-to-device copy of
  `HCD * PLE_HIST * 4` bytes from `snap[accepted - 1]`.

The spec engine (`engine/spec.rs`) commits a verify step as "GDN ReplaySSM commit + PLE rewind + QSA length (no state
copies)": linear-attention state is replayed for accepted tokens, the PLE window is rewound by recompute, and the
attention KV is cut by setting the length.

## Why it fits the hardware and the model

The conv is short and its inputs are already in scratch memory after the forward, so the rewind is a gather of
existing data, not a recomputation of the gate or projections. Snapshots would cost one window copy per verify row
per step in both bytes and launches, and VRAM for 16 windows per layer on 24 GB cards that are already full of
experts. The trick only works because the conv's state is a pure window of past inputs; a state that mixes inputs
non-linearly (GDN) needs replay of the update instead (see [replay-ssm-verify-rollback](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)).

## Results

No speed measurement was recorded. Correctness: the `hc.rs` test runs PLE post-ops over a 13-token sequence in 7
steps (prefill, decode, verify with rewind, and with snapshot rollback) against the CPU reference
(`qfnx_core::cpu_ref`), exercising both rollback kinds.

## Tradeoffs and pitfalls

- **Scratch lifetime.** The rewind reads `conv_in` from the step being rolled back; anything that reuses the PLE
  scratch between the verify and the commit breaks it silently.
- **Rollback depth.** It can only rewind within the last step (`accepted <= h.last_t`); multi-step rollback needs the
  older inputs.
- **PLE gate sign(0).** While porting PLE the agent hit a mismatch in the gate's sign(0) handling (the gate is
  sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), see [ple-gate-and-dilated-conv-on-gpu](<../model-specific/ple-gate-and-dilated-conv-on-gpu.md>)): q4x's `copysignf` gives
  sign(0) = +1, while `docs/QFN_SPEC.md` and `cpu_ref` give 0. The agent followed the spec.
- **Raw note vs code.** The harvest record describes the rewind as recomputing from token ids; the code rebuilds the
  window from `h.prev` and the step's `conv_in` (the normalized gated values), not from token ids.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<../model-specific/ple-gate-and-dilated-conv-on-gpu.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)

<!-- END GENERATED REFERENCES -->
