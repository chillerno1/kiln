---
id: gemm-epilogue-writes-into-peer-comm-buffers
name: GEMM epilogue stores straight into peer or all-reduce buffers
category: multi-gpu
secondary_categories:
  - gemm-gemv
  - launch-fusion
summary: Have a projection GEMM's epilogue write its partial outputs directly into the peers'
  symmetric buffers (fusing the reduce-scatter into the GEMM) or into the all-reduce's input
  workspace (removing a copy); on 8x H200 the direct-peer-store version saved only 0.021 ms per call
  because the transfer was already at the NVLink floor, while tokenspeed's
  write-into-all-reduce-buffer version measured -2.4% verify step time on GB200.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch
  - GB200 (tokenspeed numbers)
  - 16-GPU H200 clusters (mKernel numbers)
hardware_features:
  - NVLink peer stores from the GEMM epilogue
  - symmetric-memory buffers
  - custom all-reduce workspaces
model_features:
  - tensor-parallel o_proj and other projections followed by a reduce-scatter or all-reduce
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model) + DFlash2 drafter
bottleneck: other
related:
  - fused-matmul-reduce-scatter
  - allgather-weight-shards-instead-of-reduce-scatter
  - allreduce-read-result-in-workspace
  - fused-allreduce-residual-rmsnorm
  - comm-compute-overlap-prior-art
  - custom-allreduce-size-threshold-tuning
  - symmetric-memory-epoch-flag-barriers
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "Direct peer stores from o_proj's epilogue saved 0.021 ms per slowest-rank call vs a 0.15 ms
      bar, bit-equal: killed (the GEMM just ran at link speed, 0.842 -> 0.819 ms per call); a second
      H200 GEMM peer-store port failed byte equality on all 12 nonzero controls;
      write-into-all-reduce-buffer (tokenspeed #3459) planned, published -2.4% verify step at 1
      request on GB200"
lineage:
  origin: "Epilogue-to-peer GEMM fusion is published prior art (FLUX, mKernel by the UCCL project, and
    others); the write-into-all-reduce-input-buffer variant for Muse is lightseekorg/tokenspeed PR
    #3459 (the tested revision). The H200 direct-store attempt was the Muse serving team's own."
  credit:
    - Muse serving team (codex-d / W2 lead)
    - lightseekorg (tokenspeed)
    - UCCL project (mKernel)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2609.13585
    - https://github.com/lightseekorg/tokenspeed
    - https://github.com/uccl-project/mKernel
---

## What it does

After a tensor-parallel projection GEMM, the partial outputs usually land in a local buffer, then a collective
(reduce-scatter or all-reduce) copies them out. Two fusions remove steps:

- **Direct peer stores.** The GEMM epilogue writes each output tile straight into the peer GPU's symmetric buffer
  that the reduce-scatter would have written to. The transfer starts tile by tile while the GEMM still runs, and the
  separate reduce-scatter kernel disappears.
- **Write into the all-reduce input buffer.** The epilogue writes into the custom all-reduce's registered input
  workspace instead of a private output tensor, removing the copy the all-reduce would otherwise do before it can
  start.

The Muse serving team tried the first on 8x H200 for o_proj in SP prefill and killed it; the second was found in
tokenspeed and recorded as planned.

## How it works

For direct peer stores, the GEMM's output tile for row block r is computed on the rank that owns those heads, but the
rows belong to rank r after the reduce-scatter. The epilogue computes the destination (peer r's symmetric buffer,
offset for this rank's partial) and issues NVLink stores there instead of local stores. The receiving rank waits on
a flag or barrier, then sums the partials from all ranks. This is the same data movement as the reduce-scatter's
push phase, moved into the GEMM.

For the all-reduce buffer variant, the projection output tensor is allocated as (a view of) the custom all-reduce's
input workspace, so the one-shot or two-shot all-reduce reads from where the GEMM wrote, with greedy output
unchanged.

## Why it fits the hardware and the model

The direct-store fusion only pays if the transfer is latency- or launch-bound, not if it is already at the link
floor. On 8x H200 the o_proj reduce-scatter tail already moved 235 MB per layer at about 290 GB/s (~0.8 ms, the NVLink
floor). Moving it into the GEMM did not make the bytes faster; it made the GEMM run at link speed instead (0.842 ->
0.819 ms per call). The supervisor recorded this as lesson 112: before pricing a transfer as "hideable", check whether
it already runs at its link floor; a link-bound transfer can only hide under compute that uses no link.

The all-reduce buffer variant targets small decode/verify all-reduces where a copy is a visible fraction of a few
microseconds, which is why it shows up as a percent of verify step time.

mKernel (UCCL) fuses GEMM with all-reduce for multi-node runs and reports up to 1.72x on 16-GPU H200 clusters; the
team judged it no fit for a single 8-GPU node where NVLink is not the slow hop it optimizes. Its paper describes
all-gather by NVSwitch multicast and reduce-scatter by TMA atomic add, with precision unstated.

## Results

| Variant | Conditions | Result |
|---|---|---|
| Direct peer stores from o_proj GEMM epilogue | 8x H200, slowest-rank call | saved 0.021 ms vs a 0.15 ms bar, bit-equal: killed |
| Separate H200 GEMM peer-store port | 8x H200 | failed byte equality on all 12 nonzero controls |
| tokenspeed #3459, epilogue writes into custom all-reduce input buffers (published) | GB200, Muse | verify steps -2.4% at 1 request, -1.2% at 4, greedy output identical |
| mKernel GEMM + all-reduce (published) | 16-GPU H200 clusters | up to 1.72x; not applicable to one node |

The direct-store lead had been bounded at 15-18 ms per prefill chunk before it was built; the measured 0.021 ms per
call shows how far the bound was from reality once link speed was accounted for.

## Tradeoffs and pitfalls

- Check the link floor first: if the existing collective already moves bytes at NVLink speed, fusing it into the GEMM
  only slows the GEMM.
- Peer stores from an epilogue change who writes what and when; the second H200 port failed byte equality on every
  nonzero control, so these kernels need byte-level checks against the unfused path.
- Writing into an all-reduce workspace ties the GEMM output's lifetime and address to the communicator's buffer; it
  has to be the registered buffer the all-reduce reads, and graph capture must see the same address every replay.
- The volume-bound fix for o_proj in Muse prefill was fewer bytes, not better overlap: gather the weight shards instead
  ([allgather-weight-shards-instead-of-reduce-scatter](<./allgather-weight-shards-instead-of-reduce-scatter.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](<https://arxiv.org/abs/2609.13585>)
- [lightseekorg/tokenspeed](<https://github.com/lightseekorg/tokenspeed>)
- [uccl-project/mKernel](<https://github.com/uccl-project/mKernel>)

## Related techniques

- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [All-gather the projection weight shards instead of reduce-scattering activations in long prefill](<./allgather-weight-shards-instead-of-reduce-scatter.md>)
- [Read-once all-reduce: consume the result in place from the custom all-reduce workspace](<./allreduce-read-result-in-workspace.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)

<!-- END GENERATED REFERENCES -->
