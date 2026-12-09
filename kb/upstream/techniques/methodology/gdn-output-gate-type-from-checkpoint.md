---
id: gdn-output-gate-type-from-checkpoint
name: Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)
category: methodology
secondary_categories:
  - model-specific
  - linear-attention-ssm
summary: A written port spec said the Gated DeltaNet output gate was SiLU(z), but the checkpoint
  config said output_gate_type = "sigmoid"; take activation and gate types from the checkpoint
  config and the reference modeling code, never from a spec or a sibling engine.
hardware:
  - RTX 5090 (sm_120)
  - RTX 3090 (sm_86)
hardware_features: []
model_features:
  - Gated DeltaNet linear attention
  - gated RMSNorm on the GDN output
models:
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - golden-reference-kernel-parity-gates
  - undo-gguf-gdn-conventions-at-load
  - gdn-gated-rmsnorm-half-warp
  - gdn-decode-register-resident-state
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: Spec mismatch caught before any real-weight run; all 7 GDN GPU tests pass against
      cpu_ref::gdn_step on the RTX 5090 with the sigmoid gate
lineage:
  origin: "Original to qfnx: found by the Claude subagent porting the Gated DeltaNet kernels, by
    comparing docs/QFN_SPEC.md with the checkpoint config and the HF modeling code"
  credit:
    - qfnx GDN port subagent (Claude)
    - the project team
  confidence: high
  source_urls: []
---

## What it does

When an engine is ported to a new model, the activation functions and gate types should be read from the
checkpoint's own config file and the reference modeling code. A written spec, a design doc or a sibling engine is
not enough. In qfnx (the project's Rust + CUDA engine for Qwen3.8-Flash-Next) the port spec `docs/QFN_SPEC.md` said the
Gated DeltaNet (GDN) output path was "Gated RMSNorm over V head, multiply by SiLU(z)". The checkpoint config has
`output_gate_type = "sigmoid"`, and the HF `modeling_qwen4_exp.py` builds the gated RMSNorm with
`activation=config.output_gate_type`, so the correct gate is sigmoid(z). A kernel written to the spec would have run
and produced plausible text with the wrong function.

## How it works

The GDN output step in qfnx is `y = rmsnorm(o[t, hv, :], eps) * norm_w * act(z)`. The gated-norm kernel
`gdn_gated_rmsnorm` takes the activation as a launch argument: `act == 0` is sigmoid (the HF config), `act == 1` is
SiLU. The engine passes sigmoid for Qwen3.8-Flash-Next. The CPU reference (`cpu_ref`, with
`output_gate_sigmoid: true`) also follows HF, and the GPU tests compare the kernel against it.

The rule that came out of this:

1. Parse the checkpoint `config.json` into a typed struct (`qfnx-core/src/config.rs` has a field
   `output_gate_type: String`) instead of hard-coding gate types.
2. Cross-check every activation against the reference modeling code line (here line 491 on the test machine), not only the
   config key name.
3. Make the activation a kernel parameter when sibling engines disagree, so one kernel serves both models.
4. Write the CPU reference from the HF code, not from the spec, so the parity tests check the right thing.

## Why it fits the hardware and the model

The bug class comes from the model family. q38x (the project's engine for the dense Qwen3.8-27B) used swish/SiLU for the
same gate because that model's config says swish. The qfnx spec was written partly from q38x and q4x, so it carried
the sibling's activation over. Hybrid linear-attention models vary in exactly these small details (gate activation,
norm gamma centering, conv history layout), and the details differ between related checkpoints.

## Results

| Project | What happened |
|---|---|
| qfnx | The GDN port subagent flagged the mismatch in its final report before integration. The engine uses sigmoid; `cpu_ref` agrees; all 7 GDN GPU tests pass against `cpu_ref::gdn_step` on the RTX 5090. The later 4-layer reference forward measured GDN sublayer error at <= 4.2e-4, and the first real-pack eval reached mean KL 0.00968 and 98.69% top-1 on 5 sequences. |

No speed effect: this is a correctness rule.

## Tradeoffs and pitfalls

- A wrong gate does not crash or produce NaNs. Sigmoid and SiLU are both smooth and bounded on the negative side,
  so the model still generates text. Only a reference comparison or a teacher-KL check catches it.
- The same GDN port report found two smaller spec/doc mismatches that were not numerics bugs: the doc comment on
  `cpu_ref::rms_norm_gated` says "one-centered" while the code (correctly) multiplies by the weight directly, and
  `qfnx_core::gdn_state_bytes` (58,834,944 B) assumes an FP16 conv history while the port keeps it F32.
- Other conventions in the same model need the same care: the hyper-connection norms use `1 + gamma` while GDN's
  norm uses the gamma directly, and GGUF converters fold or reorder some of these (see
  [undo-gguf-gdn-conventions-at-load](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<../linear-attention-ssm/gdn-gated-rmsnorm-half-warp.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<../linear-attention-ssm/gdn-decode-register-resident-state.md>)

<!-- END GENERATED REFERENCES -->
