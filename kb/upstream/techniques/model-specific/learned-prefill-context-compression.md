---
id: learned-prefill-context-compression
name: PHOTON-style learned 8x approximate prefill compression
category: model-specific
secondary_categories:
  - prefill-batching
  - kv-cache
summary: Run the first three layers at full resolution, then pool the context to 1/8 length with a
  learned, RMS-preserving chunker for the remaining layers and rebuild exact-position KV from the
  full-resolution layer-2 state; Nefon (@catonooka) reports 13.4K-15.4K tok/s prefill on one RTX
  3090 at a cost of 0.050-0.095 mean KL against BF16, which is why q4x did not adopt it.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - cuBLAS FP16 GEMMs
  - INT8 paged KV
  - 2 MB hugepage host DMA for cold KV
model_features:
  - 4-stream hyper-connections
  - 30 Gated DeltaNet + 10 QSA attention layers
  - PLE n-gram embedding at layer 1
  - trained PHOTON adapter for the model
models:
  - Qwen4-35B-A3B (EXL3 4 bpw)
bottleneck: compute
related:
  - teacher-logit-kl-quality-gate
  - position-bucketed-long-context-kl
  - int8-per-token-head-kv-cache
  - gdn-chunked-wy-tensor-core-prefill
projects:
  - project: other:nefon
    status: opt-in
    date: 2026-12-07
    result: "author's claim: cold prefill 13.4K / 14.9K / 15.4K tok/s at 32K / 64K / 128K on 1x RTX
      3090, 43.6K / 48.8K / 51.1K on 1x RTX 5090; BF16 mean KL 0.050 (<8K) and 0.095 (16K-18K)"
  - project: q4x
    status: rejected
    date: 2026-12-09
    result: q4x session read Nefon's sources and found q4x does nothing similar; the KL cost is far
      above q4x's quality bar
lineage:
  origin: Fujitsu's PHOTON hierarchical (multi-resolution) autoregressive design, credited by Nefon's
    author; the Qwen4-35B-A3B adapter, kernels and engine are by Cato Nooka (@catonooka) in Nefon.
  credit:
    - Fujitsu (PHOTON)
    - "@catonooka (Cato Nooka, Nefon)"
    - "@AgentSparko (shared it)"
    - "@tobiashaas_ (pointed out the KL cost)"
  confidence: medium
  source_urls:
    - https://github.com/catonooka/nefon
    - https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold
    - https://raw.githubusercontent.com/catonooka/nefon/main/nefon/csrc/photon/post_l2_chunker.cu
    - https://raw.githubusercontent.com/catonooka/nefon/main/nefon/include/photon_adapter.cuh
    - https://x.com/agentsparko/status/2130509824127361402
    - https://x.com/catonooka/status/2130000105642299658
---

## What it does

Prefill of a long prompt costs a full forward pass per token through every layer. PHOTON-style compression runs
only the first few layers at full resolution, then merges every 8 consecutive positions into one "coarse" position
and runs the rest of the network on 1/8 as many rows. A small trained adapter (about 80-112 MiB for Qwen4-35B-A3B)
makes the coarse pass usable: it learns how to pool, how to adjust the linear-attention recurrences for 8-token
jumps, and how to rebuild per-token attention keys and values so that decode still sees one KV entry per real
token.

The result is approximate. Nefon's author publishes the cost: mean KL against BF16 of 0.050 below 8K tokens and
0.095 at 16K-18K. Decode and speculative decoding in Nefon stay exact; only the prefill is lossy. None of the project's
engines use it. q4x looked at it on 2026-12-09 and kept its exact prefill.

## How it works

The description below comes from Nefon's `photon_adapter.cuh` and `post_l2_chunker.cu` as the q4x agent read them.
Qwen4-35B-A3B has hidden size 2048, 4 hyper-connection residual streams, 30 Gated DeltaNet (GDN) layers and 10 QSA
attention layers, with the PLE n-gram embedding in layer 1.

1. **Exact front.** Layers 0, the layer-1 PLE, 1 and 2 run at full resolution. Nefon's release notes also mention a
   512-token "Exact Front Anchor": the first 512 prompt tokens are never compressed.
2. **Post-L2 chunker (C = 8).** The 4-stream tensor `H^(2)` `[N, 4, 2048]` FP32 is collapsed with 4 learned
   weights into `h_bar^(2)` `[N, 2048]` FP16, kept at full resolution for step 4. For the coarse stream, each
   stream gets a content-gated attention pool over its 8 positions: a gate MLP (RMSNorm, 2048 -> 256 -> 4 scores,
   plus a learned `[4, 8]` positional bias) gives softmax weights over the 8 rows, and the pooled vector goes
   through a per-stream bottleneck refinement (2048 -> 512 -> 2048, SiLU/SwiGLU, residual). The pool preserves each
   stream's RMS energy, so the coarse residual has the same scale the later layers expect. When the gate and refine
   MLP weights are all zero, the loader sets `chunker_fast_rmspool` and a single fused kernel
   (`photon_collapse_and_rmspool_c8_fused_kernel`, 256 threads, 8 dims per thread) does collapse and pool in one
   launch, replacing 10 cuBLAS GEMMs and 9 small kernels per sub-chunk.
3. **Coarse GDN jump-step gates.** Each GDN layer after layer 2 processes one coarse row per 8 tokens, so its decay
   and write strength must cover 8 steps. Per layer and per value head the adapter stores `decay_mult` (about 8.0
   for C = 8), an additive pre-sigmoid `beta_bias`, a `v_scale` on the written values, and `c_eff` for the closed
   form of a multi-step delta-rule write, `beta_eff = 1 - (1 - beta)^c_eff` (default 4.4 for C = 8 and 1 for
   layers 0-2 when the file predates the field).
4. **Skip-KV for attention ("Mode A").** Attention needs exact per-token keys. For each of the 10 QSA layers a small
   MLP takes the full-resolution `h_bar^(2)` (RMSNorm, 2048 -> 1024 SiLU -> 1152) and outputs residuals
   `[dK 512 | dV 512 | dIdxK 128]`. These are added to the coarse K, V and indexer keys of the chunk the token
   belongs to, then the exact `k_norm` and the exact per-position NEOX RoPE are applied and the result is written
   into the INT8 paged KV cache (per-32-group scales) at every real position. Coarse queries use the chunk-centre
   position `base + 8m + 3.5` for RoPE. The v3 adapter format (`HFP5`) adds a 4-tap causal conv over `h_bar^(2)`,
   an intra-chunk mean-difference term, per-phase biases and interpolation from the left neighbour chunk.
5. **Optional extras.** "Mode B RecGen" keeps one compressed KV slot per 8-token chunk (mean-pool 8 -> 1 and
   requantize), trading recall for 8x KV capacity. "LazyPHOTON" re-runs selected 64-token spans exactly, chosen by
   an indexer probe. A tier-2 cold KV pool in 2 MB hugepage host memory, mapped with `cudaHostRegisterMapped`,
   extends exact KV beyond VRAM.

Decode after prefill reads normal per-token KV, which is why decode quality is unaffected apart from what the
approximate prefill already wrote into the cache and the GDN state.

## Why it fits the hardware and the model

On one 24 GB RTX 3090, prefill of a 35B-A3B MoE is compute-bound through 40 layers. Cutting 37 of them to 1/8 of the
rows removes most of that work. The hybrid design helps: 30 of 40 layers are GDN recurrences whose state is
fixed-size, so the coarse pass only has to get the final state approximately right, and only 10 layers need
per-token KV, which the Skip-KV MLP rebuilds. A dense-attention model would need exact KV in every layer, and the
approach would save much less. The adapter is model-specific: it must be trained (distilled) for each checkpoint,
and an adapter trained on one fine-tune is not known to transfer to another.

## Results

| project | measurement | result |
|---|---|---|
| Nefon (author's numbers, not reproduced by us) | cold prefill, 1x RTX 3090, 32K / 64K / 128K | 13.4K / 14.9K / 15.4K tok/s |
| Nefon | cold prefill, 1x RTX 5090, 32K / 64K / 128K | 43.6K / 48.8K / 51.1K tok/s (2.57 s at 128K, 6/6 needle recall) |
| Nefon | PHOTON v3 8x prefill, 18K-128K, 1x RTX 3090 | 9.2K-15.2K tok/s, 6/6 128K needle recall |
| Nefon | quality, mean KL vs BF16 | 0.050 below 8K, 0.095 at 16K-18K |
| Nefon | decode on the same card, for context | 194 tok/s at 350 W, 172 tok/s at 225 W; DFly2 speculative 280-326 tok/s (English), lossless |
| q4x | assessment | not implemented; q4x prefill is exact |

## Tradeoffs and pitfalls

- The loss grows with context: KL roughly doubles from below 8K (0.050) to 16K-18K (0.095). q4x's quality gates
  work at the 0.001-0.01 KL level, so this is one to two orders of magnitude over its bar.
- Marketing copy can hide the split. The @AgentSparko post said "all 100% accurate, no quality loss"; @tobiashaas_
  replied that only the speculative decode is lossless and that the prefill compression "is the part to check".
  Read the engine's own numbers before comparing prefill speeds with an exact engine.
- Needle recall (6/6 at 128K) is a weak quality test; it says nothing about average token-level fidelity.
- The adapter must be retrained per model, and its GDN gates assume the C = 8 factor.
- Some features trade more accuracy for capacity: Mode B keeps one KV slot per 8 tokens, which loses per-token
  attention detail on top of the prefill approximation.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [catonooka/nefon](<https://github.com/catonooka/nefon>) — [Citation 1](<https://github.com/catonooka/nefon>), [Citation 2](<https://raw.githubusercontent.com/catonooka/nefon/main/nefon/csrc/photon/post_l2_chunker.cu>), [Citation 3](<https://raw.githubusercontent.com/catonooka/nefon/main/nefon/include/photon_adapter.cuh>)
- [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](<https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold>)
- [Post by @agentsparko](<https://x.com/agentsparko/status/2130509824127361402>)
- [Post by @catonooka](<https://x.com/catonooka/status/2130000105642299658>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<../methodology/position-bucketed-long-context-kl.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<../linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md>)

<!-- END GENERATED REFERENCES -->
