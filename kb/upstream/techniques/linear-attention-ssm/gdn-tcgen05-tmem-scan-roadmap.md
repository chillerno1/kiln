---
id: gdn-tcgen05-tmem-scan-roadmap
name: Planned fused tcgen05 GDN scan with state in TMEM
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - attention-kernels
summary: "Research-backed Blackwell roadmap to close the GDN prefill and decode gaps: fuse prep into
  a warp-specialized tcgen05 scan with the FP32 state in TMEM, use 64-token chunks, add intra-card
  context parallelism for long single prompts, fuse conv/norm/gates, and defer decode state writes;
  started but not built."
hardware:
  - B200 (sm_100a)
hardware_features:
  - tcgen05.mma
  - TMEM (tensor memory)
  - warp specialization
  - mma.sync vs tcgen05 throughput (150 vs 4,096 ops/clk per the session's numbers)
model_features:
  - Gated DeltaNet linear attention (128x128 state per value head)
  - 16 key heads, 32 (9B) or 48 (27B) value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: compute
related:
  - gdn-two-pass-prep-scan-prefill
  - gdn-scan-input-prefetch-smem-cut
  - gdn-chunked-wy-tensor-core-prefill
  - gdn-decode-persistent-prefetch
  - gdn-causal-conv1d-silu-fused
  - gdn-gated-rmsnorm-half-warp
  - warp-specialized-attention-producer
projects:
  - project: pocket-engine
    status: planned
    date: 2026-10-14
    result: "estimated 64k 9B prompt on B200: GDN prep+scan 138 -> ~50 ms, conv+norm 74 -> ~20 ms, with
      attention work 1.48 -> ~1.15 s first token (vLLM 1.32-1.38 s on the same pod); not measured"
lineage:
  origin: "Designs of FlashQLA (Qwen team, TileLang), FlashInfer's SM100 GDN kernels (PRs #3001,
    #3118, #6131), SGLang PR #26200, FLA, AMD aiter PR #5606 and the DeltaLog paper (arXiv
    2608.15533)"
  credit:
    - Qwen team (FlashQLA)
    - FlashInfer contributors
    - fla-org / FLA
    - SGLang contributors
    - AMD ROCm aiter
    - DeltaLog authors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2608.15533
    - https://arxiv.org/html/2607.16831v1
    - https://github.com/CentML/vllm/pull/86
    - https://github.com/QwenLM/FlashQLA
    - https://github.com/ROCm/aiter/pull/5606
    - https://github.com/fla-org/flash-linear-attention
    - https://github.com/flashinfer-ai/flashinfer/pull/3001
    - https://github.com/flashinfer-ai/flashinfer/pull/3118
    - https://github.com/flashinfer-ai/flashinfer/pull/6131
    - https://github.com/inclusionAI/cuLA
    - https://github.com/sgl-project/sglang/pull/26200
    - https://github.com/sgl-project/sglang/pull/42175
---

## What it does

This is a plan, not a shipped kernel. On a B200, pocket-engine's 64k-token Qwen3.5-9B prompt took 1.48 s to first
token against vLLM's 1.32-1.38 s on the same pod. Of that, GDN prep + scan was 138 ms (about 1.6x behind FLA's
Triton kernel, ~2.5x behind FlashInfer and ~4x behind FlashQLA, with GB200 numbers scaled) and GDN conv + norm 74 ms
(~7x off the bandwidth roofline, to be verified). GDN decode reached 2.6 TB/s in the research note (201 MB of BF16
state read and written in 78 us) and ~3.6 TB/s for 27B at 64 sequences in the 2026-10-15 B200 bench, against
FlashInfer's ~5.6 TB/s (64 x 64 heads in 48 us).

The research pass found that every fast Blackwell GDN kernel does the same few things, and wrote them up as an
ordered list for pocket-engine.

## How it works

What the leading kernels do on Blackwell, per the research note:

- **Chunk 64, state in TMEM, prep fused into the scan.** The 128x128 FP32 state lives in tensor memory across the
  whole sequence, and the chunk-local WY terms (w/u) are recomputed inside the scan rather than written to scratch.
  FlashInfer: one kernel, 7 GEMMs per chunk, 12 warps. FlashQLA: kkt + solve, then one fused forward kernel. SGLang
  PR [#26200](<https://github.com/sgl-project/sglang/pull/26200>): 3 kernels, 1.7-1.9x over Triton FLA.
- **Value-column split in the state pass** (FLA BV = 32/64).
- **Intra-card context parallelism for long single sequences** (FLA, FlashInfer, FlashQLA): split the prompt into
  segments, compute each segment's transfer map in parallel, do a short sequential merge, then finish all segments
  in parallel.

pocket-engine's ordered plan:

1. Split value columns across CTAs in the scan (32 -> 128 CTAs for 9B). This corresponds to `gdn_split` and the
   scan1/2/4 variants, which already existed (b89459b) and were retuned the next day (cfcc143).
2. Chunk 64, halving the 2,048 sequential chunk steps of a 64k prompt.
3. Fused tcgen05 scan with the state in TMEM, w/u recomputed in-kernel, the `Ag = A o G o b` product as an MMA, and
   the decay folded into a running scale.
4. Intra-card CP for single long prompts with exact transfer matrices (FlashQLA's gate truncation is approximate).
5. Fuse conv1d + SiLU + l2norm + gates, and the gated RMSNorm into the scan's epilogue (aiter's fused chain was
   2.1-3.1x on MI355X).

For decode: FlashInfer's BF16-state decode uses one CTA of 128 rows per head, 16-byte loads, and issues the state
loads before the q/k normalization. DeltaLog defers state writes, logging k and corrections and folding them every
4-16 steps (1.34-1.60x on H200 at batch 64-512).

Other prior art the research pass listed, none of it built in pocket-engine: SGLang PR [#42175](<https://github.com/sgl-project/sglang/pull/42175>) fuses the conv-state
update, gate and beta computation and small projections into the decode kernel (about 12% end to end at batch 1;
FlashInfer's `gdn_fused_decode_step` does the same on SM120 only), and CentML's vLLM fork (PR [#86](<https://github.com/CentML/vllm/pull/86>)) fuses conv1d,
SiLU, l2norm and gating for prefill. inclusionAI's cuLA publishes only KDA and Lightning Attention speedups
(1.33-2.08x over FLA), no GDN numbers. The MLSys 2026 GDN contest paper (arXiv [2607.16831](<https://arxiv.org/abs/2607.16831>)) reports only averages
for unstated shapes (decode 9.3 us, prefill 239 us); its top entries used chunked tensor-core WY forms. The same
pass found no public full associative-scan GDN kernel: each merge is two 128^3 GEMMs (about 8.4 MFLOP) against
about 15 MFLOP per 64-token chunk step, so a log-depth scan was judged not worth building.

## Why it fits the hardware and the model

The 5090 stall profile showed the scan scaling linearly with per-block work, i.e. tensor-throughput bound on the
legacy `mma.sync` path rather than latency-bound. The session's figures put B200 `mma.sync` at 150 ops/clk against
tcgen05's 4,096, so moving the scan to tcgen05 could take a chunk from ~1.48 us to ~0.5 us. TMEM also removes the
state's register pressure (a 128x128 FP32 state is 64 KB per head) and lets the state stay resident across chunks
without shared-memory copies. Chunk 64 doubles the work per sequential step, which tcgen05's larger MMA shapes
absorb.

None of this applies to sm_120 (RTX 5090), which has no tcgen05 or TMEM.

## Results

Not built. Estimated payoff on the B200 64k prompt: attention 420 -> ~270 ms (1,000 -> ~1,600 TFLOPS), GDN prep +
scan 138 -> ~50 ms, conv + norm 74 -> ~20 ms, for 1.48 -> ~1.15 s to first token.

Work started on 2026-10-14 and stopped the same hour: the TMEM data-path layout figures needed for 64-row tcgen05
matmuls did not survive the PTX ISA text export, which made the fused scan a bigger change than scoped for ~100 ms.
The session switched to the attention pipeline (a 5-slot K/V ring in FlashAttention-4's load order, ~130 ms
estimated). A second attempt late on 2026-10-15 (transcript timestamp 2026-10-16) began a B200-only
tcgen05 rewrite after stall counters suggested the scan was tensor-throughput bound, then turned into trimming
loads, barriers and dependent MMA chains instead, because the 5090's bottleneck (consumer Blackwell's halved
FP32-accumulate MMA rate) did not carry over to H100/B200, where latency dominated. That work became 1389bf2 (one
barrier per chunk, 128-register cap, two blocks per SM). As of pocket-engine HEAD (7cbdb50) no tcgen05 GDN kernel
exists; the scan is still chunk 32 on `mma.sync`.

## Tradeoffs and pitfalls

- **Documentation gap.** The TMEM layout tables are figures in the PTX ISA; a text export loses them. Get the PDF
  or HTML figures, or read CUTLASS/FlashInfer CuTe code, before scoping a TMEM kernel.
- **A stall profile on one GPU does not transfer.** The 5090 profile pointed at MMA throughput (its FP32-accumulate
  rate is halved); on H100/B200 the same kernel was bound by load latency, barriers and MMA dependency chains.
  Profile the target GPU before committing to a rewrite.
- **B200-only.** A tcgen05 scan needs a separate kernel from the sm_90 and sm_120 paths, so the maintenance cost is
  one more GDN code path.
- **Intra-card CP must be exact.** FlashQLA truncates gates for its segment transfer, which is approximate; the
  plan calls for exact transfer matrices.
- **Fusing prep removes scratch traffic** (~1.1 KB per token-head today, 143 MB for 4,096 tokens x 32 heads) but
  makes the scan kernel much larger and harder to tune.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding](<https://arxiv.org/abs/2608.15533>)
- [Technical Report: AI-Assisted Gated DeltaNet Optimization on NVIDIA Blackwell](<https://arxiv.org/html/2607.16831v1>)
- [\[Kernel\]\[GDN\] CUDA fused conv1d + SiLU + l2norm + gating kernel for GDN prefill](<https://github.com/CentML/vllm/pull/86>)
- [QwenLM/FlashQLA](<https://github.com/QwenLM/FlashQLA>)
- [\[Triton/Gluon\] Add fused Qwen3-Next GDN prefill (gfx950 Gluon) with fp8 group-quant epilogue](<https://github.com/ROCm/aiter/pull/5606>)
- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)
- [\[feat\] Add blackwell GDN prefill kernel](<https://github.com/flashinfer-ai/flashinfer/pull/3001>)
- [perf(gdn): fix bf16_state T=1 per-call overhead and add pool+padding …](<https://github.com/flashinfer-ai/flashinfer/pull/3118>)
- [perf(cake_gdn): Qwen3.5 BF16-state T=1 decode bands and five prefill head splits (SM100a, SM103a)](<https://github.com/flashinfer-ai/flashinfer/pull/6131>)
- [inclusionAI/cuLA](<https://github.com/inclusionAI/cuLA>)
- [\[GDN\] Support SM100 CuTeDSL GDN Prefill Kernel](<https://github.com/sgl-project/sglang/pull/26200>)
- [\[Performance\] Optimize Qwen3.8-Flash-Next BF16 decode on Blackwell](<https://github.com/sgl-project/sglang/pull/42175>)

## Related techniques

- [Two-pass GDN prefill: parallel chunk prep, sequential scan split by value columns](<./gdn-two-pass-prep-scan-prefill.md>)
- [GDN scan cp.async chunk prefetch and shared-memory cut](<./gdn-scan-input-prefetch-smem-cut.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<./gdn-causal-conv1d-silu-fused.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)

<!-- END GENERATED REFERENCES -->
