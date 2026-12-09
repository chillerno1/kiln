---
id: cpu-gpu-split-of-ram-resident-experts
name: CPU/GPU split of RAM-resident expert work
category: moe
secondary_categories:
  - cpu-kernels
  - offload-memory
  - multi-gpu
summary: "At batch 1 let the CPU compute RAM-resident experts in place at DRAM bandwidth instead of
  copying them to the GPU, give the GPU a measured share of the misses only when its link and the
  CPU's speed say so (Strata: share = L/(L+kR)) or during prefill where one copy serves many rows,
  and skip the GPU's CPU wait in layers with no CPU-owned pick."
hardware:
  - RTX 3090 (sm_86) on PCIe 4.0 x16
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4-3200 (the test machine)
  - RTX 5090 (sm_120)
  - consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata)
  - Ryzen 5 7600
hardware_features:
  - AVX-VNNI vpdpbusd
  - AVX-512 VNNI
  - DDR4/DDR5 bandwidth
  - hugepage pinned arena
  - PCIe H2D DMA
  - mapped-memory flags
model_features:
  - MoE with many small routed experts (DeepSeek-V4.1 384 x top-6; Qwen3.8-Flash-Next 512 x top-10)
  - one token per decode step reads each picked expert once
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - adaptive-gpu-expert-cache
  - expert-deferral-one-layer-late
  - prefill-cpu-share-few-token-experts
  - pcie-streaming-of-missed-experts-to-gpu
  - dram-contention-ceiling-host-expert-streaming
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - pinned-spin-then-park-cpu-expert-pool
  - multi-token-cpu-gemv-weight-decode-reuse
  - t16-trellis-avx-vnni-fused-decode-gemv
  - ggml-kquant-iquant-cpu-expert-kernels
  - hugepage-pinned-host-arena
  - predictive-expert-prefetch
  - route-tail-skip-missed-experts
  - layer-major-whole-prompt-moe-prefill
  - multi-gpu-tiered-expert-placement
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Foundation of the 12.5 -> 40+ tok/s decode path on 2x RTX 3090; CPU forward ~12.5 ms/token
      for ~22% of picks, GPU0 waits 9.2 ms/token for it (3K prompt, T16 IQ4_NL build)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "CPU-wait skip: verify wait for CPU 1.26 -> 0.71-0.78 ms (RTX 5090 local, with pinning);
      prefill the test machine 2,125 / 2,161-2,223 tok/s at 2K / 8K tokens with the adaptive split
      and other changes"
  - project: qfnx
    status: rejected
    date: 2026-12-08
    result: "Rejected by arithmetic: a 2.44 MB expert at ~12 GB/s is ~200 us vs ~113 us on the CPU at
      T=5; CPU wait averaged 34 us/layer"
  - project: other:strata
    status: default
    date: unknown
    result: "PCIe share rule on RTX PRO 6000 (12 GB free): one card with 4 pool workers 56 -> 79 tok/s,
      2 workers 31 -> 63, 32 workers unchanged; 2 x 12 GB layer split +12%; STRATA_PCIE_BALANCE
      A4000 +5.6%, others -1.3 to -1.6%"
lineage:
  origin: "Standard CPU/GPU hybrid MoE practice: Fiddler (efeslab, ICLR '25) computes missed experts
    on the CPU with the rule 'GPU only if cpu_lat > gpu_lat + transfer_lat'; KTransformers (Tsinghua
    MADSys, SOSP '25) moves no weights at batch 1. dsx reached the same rule from its own roofline
    (DESIGN.md) and confirmed it against the literature after a failed prefetch experiment. Strata
    (Niko1221) added the measured PCIe share of misses; qfnx's adaptive prefill share came from
    Basalt (jesdga95) and dsx."
  credit:
    - efeslab (Fiddler)
    - Chen et al., Tsinghua MADSys / kvcache-ai (KTransformers)
    - Niko1221 / @coldniko (Strata)
    - jesdga95 (Basalt --prefill-cpu-share)
    - project contributors (dsx)
    - qfnx agent swarm
  confidence: high
  source_urls:
    - https://ar5iv.labs.arxiv.org/html/2504.05897
    - https://arxiv.org/pdf/2502.05370
    - https://github.com/EfficientMoE/MoE-Infinity/
    - https://github.com/Niko1221/Strata
    - https://github.com/efeslab/fiddler
    - https://github.com/kvcache-ai/ktransformers/issues/2213
    - https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
    - https://raw.githubusercontent.com/jesdga95/basalt/main/README.md
---

## What it does

A hybrid MoE engine keeps some experts in VRAM and the rest in host RAM. For a RAM expert picked during decode there
are two options: copy its bytes over PCIe and compute on the GPU, or compute it on the CPU where it sits. At one
token per step, each expert's weights are read exactly once either way. The copy reads the same DRAM bytes (at the
link's speed, 24.7 GB/s on PCIe 4.0 x16 from hugepages) and then adds GPU compute and latency; the CPU reads them at
its DRAM speed (~36-42 GB/s on DDR4-3200) with nothing else to do. So at batch 1 the CPU computes RAM experts in
place, concurrently with the GPU computing its resident ones, and the results meet in a merge.

The split moves the other way when one copy serves many rows (prefill chunks, large verify batches), or when the
CPU is slow relative to the link. Strata measures that at run time and hands the GPU a share of the misses.

## How it works

**Decode split by residency (dsx).** Each layer's 6 picks go to whichever device owns the expert: GPU0's adaptive
slots, GPU1's fixed set (on a PCIe 3.0 x4 link too slow to stream), or the CPU arena. The CPU worker pool runs
AVX-VNNI kernels from a hugepage arena; GPU0 waits on a mapped-memory flag for the CPU's partial sums and merges
them. The rule in DESIGN.md: "The CPU computes RAM experts in place during decode. GPUs take RAM experts only during
prefill, where one copy serves a whole chunk." For prefill chunks of at most 512 tokens dsx lets the CPU take a
cost-selected subset of nonresident experts in 16-row windows while the GPU streams the rest (`DSX_PREFILL_CPU=0`
disables, `DSX_PREFILL_CPU_MAX_N` sets the cap); longer chunks stream every nonresident expert from the arena.

**Measured PCIe share of misses (Strata).** With a page-locked RAM copy, the GPU also takes part of each layer's
missed experts over PCIe and computes them. The share starts at a startup PCIe probe's value and is refined in the
first decode windows from the CPU pool's measured time per missed expert:

```
share = L / (L + k * R)       # L: probed link rate, R: CPU pool rate in GB/s of expert bytes
k     = 1.85 at R = 30 GB/s, falling linearly to 0.8 at R = 12 GB/s   # a weak pool is compute-bound
share rounded to 0.05, clamped to [0.10, 0.95], changed at most three times
```

A strong pool keeps the old shares (below 0.60); a weak one goes up to 0.95. `--pcie-frac N` overrides it, and a
CUDA layer split refines each stage by its own probed link. `STRATA_PCIE_BALANCE=1` instead balances per verify
layer. `STRATA_ADAPT_FETCH=1|2` makes the PCIe share take each layer's most-routed misses and copies a fetched
expert straight into the slot of the least-routed resident expert when it beats that expert by a margin
(`STRATA_ADAPT_FETCH_MARGIN`, 0.5), so the share also feeds the cache. CPU and GPU hand rows to each other through
doorbells, so neither waits for the other's whole layer. The CPU side uses ggml's AVX-512 / AVX2 kernels for i-quants, AVX-VNNI row forms (bit-identical, 4-25%
faster), 512-bit VNNI for Q4_K gate/up and Q5_1 / Q8_0 down at groups of 8+ tokens (`STRATA_NO_KQ512=1` turns it
off; the floor is 8 because a decode window's 2-7 token groups ran 1-6% slower on it), `STRATA_VNNI_TIER=1` for
512-bit VNNI rows on AVX-512 CPUs without VBMI (off by default: different rounding, no assumed gain),
`--pool-workers` / `--pool-cores` for the pool's size and logical processors, and `--pool-affinity measure` to time
all-cores vs P-cores at startup on hybrid CPUs.

**Adaptive prefill split (qfnx).** During prefill the CPU takes a fraction of the arena experts in place, fewest
rows first (its cost is per expert: the weights are read once from DRAM regardless of rows), and the rest stream to
GPU0. The share was a fixed 0.25 before this change; the fraction `pf_cpu_frac` is now adjusted per layer toward whichever side finished first, so the CPU finishes
with GPU0's streamed work. Batch-invariant (`--exact-spec`) engines keep a fixed row share so the same prompt gives
the same tiers and repeated prefills are bit-identical. A many-row AVX-VNNI kernel decodes each tile once per
128-group for all rows (bit-identical to the single-row kernel). This came from Basalt's `--prefill-cpu-share 0.6`
(the CPU computes 60% of the streamed prefill experts) and dsx's prefill CPU share. The reason for balancing rather
than streaming everything: the copy engine and the CPU experts read the same DRAM (~36 GB/s on the test machine), so neither alone
saturates prefill.

**Skip the CPU wait (qfnx).** A tiny kernel checks the owner table for the layer's picks; if none are CPU-owned it
writes a skip flag, GPU0 skips its wait on the CPU's flag, and the merge adds zero.

## Why it fits the hardware and the model

It leans on the fact that at batch 1 an expert is a weight-streaming GEMV: arithmetic intensity is ~1 op per byte,
so whoever reads the bytes fastest wins, and the CPU reads its own DRAM faster than PCIe can carry the same bytes.
Copies and CPU reads also share DRAM bandwidth, a contention none of the papers model; qfnx's prefill profile on the test machine measured GPU0's H2D falling to
4-7 GB/s (from 12.4 GB/s alone) when 2-16 arena-reading CPU threads ran. The model
side: fine-grained MoE with many small experts (2.44 MB each in qfnx's Qwen3.8 pack) and top-6/top-10 routing makes
the CPU's per-expert fixed cost small. Once a copied expert stays resident and is reused across tokens, the copy
pays, and that is the adaptive cache's job.

## Results

| Project | Hardware | Measurement |
|---|---|---|
| dsx | 2x RTX 3090, i7-12700K, DDR4-3200 | Decode built on this split went 12.5 -> 40+ tok/s over the project. 3K-token prompt profile: GPU0 attention segment 13.0 ms, waiting for CPU experts 9.2 ms (4.8 ms with `--defer-rank 3`); CPU forward 12.5 ms/token for ~22% of picks; isolated 1-expert CPU call ~36 GB/s vs 42.4 GB/s RAM ceiling |
| dsx | same | DSX_PREFETCH (next-layer prefetch into GPU0) failed: ~20% slower (~32% with deferral); the link time (300 MB at ~23 GB/s, ~13 ms) filled the whole attention segment |
| qfnx | RTX 5090 local | CPU-wait skip: verify wait for CPU 1.26 -> 0.71-0.78 ms (with worker pinning) |
| qfnx | 2x RTX 3090 the test machine | Adaptive CPU/stream prefill split plus other changes: 2,125 tok/s at 2K, 2,161-2,223 at 8K. Before the many-row CPU kernel the CPU tier was 1.55 s on the 8K critical path |
| qfnx | analysis | GPU0 reading a cold 2.44 MB expert from pinned RAM in verify: ~200 us at ~12 GB/s vs ~113 us on the CPU at T=5 (rejected) |
| Strata | RTX PRO 6000, 12 GB free | L/(L+kR) share: 4 pool workers 56 -> 79 tok/s, 2 workers 31 -> 63, 32 workers unchanged; 2 x 12 GB layer split +12%; first-window KL 0.03 (last-bit output changes) |
| Strata | RTX A4000 / others | STRATA_PCIE_BALANCE +5.6% on A4000, -1.3 to -1.6% elsewhere (opt-in) |
| Strata | Radeon AI PRO R9700 (gfx1201), IQ3_S, idle CPU cores | Start share 0.55 (the x16 probe value) -> 0.15: decode 8K 86.1 -> 94.6 tok/s (+9.9%), 32K 67.2 -> 84.4 (+25.6%), 64K 69.1 -> 72.3 (+4.7%); server chat 84.4 -> 93.2; prompt unchanged; first-token KL 0.0013 mean (max 0.0047, top-1 12/12). gfx12 native packs now start at 0.15 (0.2.7) |
| Strata | RX 6900 XT, Windows 11, i9-10900K, PCIe 4.0 x8 (probe 12.6 GB/s), engine 0.1.59 | PcieAuto refinement (#4007) moved 0.35 -> 0.20: 4K decode 38.0 -> 43.8 (+15.1%, 10/10 pairs), 32K 39.0 -> 44.1 (+13.3%) |
| Strata | RX 6900 XT Linux / RX 6700 XT Linux (x8 14.1 GB/s / x16 28.1 GB/s) | 0.39 -> 0.25: +4.9% / +1.0%; 0.55 -> 0.35: +4.9% / +3.4% (4K / 32K); on a 2.8 GB/s link the share stayed 0.08 and nothing changed (-0.2%) |
| Strata (paper, Sep 2026) | RTX 5070 12 GB, Ryzen 5 7600, DDR5-5200 | Missed experts read by a GPU copy kernel sat on the critical path and slowed decode beyond a 20% share; issuing them as DMA copies from the CPU thread the moment it plans the layer, with the GPU computing cached experts first, let 55% of misses go over PCIe for the i-quants (IQ2_XS 4K 70 -> 78 tok/s, IQ3_XXS 56 -> 65). Q2_0 kept the copy kernel at 20%: its AVX-512 VNNI kernel already uses the RAM bandwidth (about 42 GB/s, 41 concurrent / 52 alone), so DMA would only take bandwidth from it |
| Strata (paper) | same | A verify window at 4K: Q2_0 34.3 ms = GPU 14.6 + CPU experts 13.4 + drafting 2.0 + other 4.3, hit rate 0.72; IQ3_XXS 49.4 ms with CPU 27.1 (i-quant decode is arithmetic-bound at about 5 GB/s per core). Splitting a window into two token groups to overlap one group's CPU experts with the other's GPU work was exact but 7% slower (85.8 vs 91.8 tok/s): the dense weights are read twice and each group shares fewer experts (rejected) |
| Prior art (surveyed) | various | KTransformers (mostly static placement) 1.25-4.09x decode; HybriMoE (dynamic CPU/GPU scheduling + cache) 1.33x prefill, 1.70x decode; fMoE (semantic/trajectory prefetch) 48-70% lower TPOT than ProMoE / MoE-Infinity; MoE-Infinity (request-level activation tracing) 4.53x vs Accelerate; PowerInfer (hot/cold neurons, no number). The survey recalled PowerInfer and Fiddler from memory without re-checking them |

## Tradeoffs and pitfalls

- **The CPU is RAM-bound and contends with copies.** dsx's CPU kernels already read 30-35 GB/s against a ~42.6 GB/s
  controller ceiling; more threads or pinning one thread per P-core (`DSX_CPU_LIST`) was 1-2% slower than 14 threads
  on 7 P-cores with hyperthreads.
- **Hit-rate metrics lie with a PCIe share.** Strata's `hit_rate` excludes experts the GPU reads over PCIe, so a
  higher `--pcie-frac` raises the hit rate even when decoding gets slower. Measure tok/s.
- **Skip flags race the worker (qfnx).** With the CPU-wait skip, GPU0 could zero the route flags at step end before a
  lagging CPU worker (descheduled on a loaded host) had read them; the worker then waited on a cleared flag until its
  30 s timeout. Fix (`end_flags`): the worker sets every slot's CPU flag in order, picks or not, and GPU0 waits for the
  CPU flag of the step's last slot before zeroing. Under 24 busy-loop threads it failed 3/3 without the fix and
  passed 3/3 with it.
- **Determinism.** The CPU rounds one-token and multi-token groups differently, so the same prompt at T=0 can differ
  with drafting or cache state; Strata's `STRATA_IQ_MT_MIN=1` forces multi-token kernels for reproducible output,
  and qfnx keeps a fixed prefill share in exact-spec mode.
- **Prefetching into the GPU does not pay at batch 1** when a CPU computes experts (Fiddler's rule; ProMoE and HOBBIT
  lost or broke even against CPU compute in llama.cpp decode; AdapMoE's prefetch added nothing once a cache existed).
  KTransformers overlaps instead (expert deferral, +33% decode).

- **A share calibrated on one machine's link is wrong where the CPU pool is the cheap side** (Strata). The x16 start
  share of 0.55 was measured where the link was cheap; an R9700 with idle cores and several RX 6000 boxes were 5-26%
  faster at 0.15-0.25. Strata now refines the start value from the pool's measured time per missed expert in the first
  decode windows on CUDA, gfx12 and discrete gfx103x. Windows gains most because each GPU submission costs more there.
  The CPU lane rounds a missed expert's FP32 rows differently from the GPU lane, so the output changes in the last bits.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference](<https://ar5iv.labs.arxiv.org/html/2504.05897>)
- [Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading](<https://arxiv.org/pdf/2502.05370>)
- [EfficientMoE/MoE-Infinity](<https://github.com/EfficientMoE/MoE-Infinity/>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [efeslab/fiddler](<https://github.com/efeslab/fiddler>)
- [Support for Deepseek V4.1 Flash](<https://github.com/kvcache-ai/ktransformers/issues/2213>)
- [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](<https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf>)
- [jesdga95/basalt](<https://raw.githubusercontent.com/jesdga95/basalt/main/README.md>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<../cpu-kernels/pinned-spin-then-park-cpu-expert-pool.md>)
- [Multi-token CPU expert GEMV reusing each weight decode across tokens](<../cpu-kernels/multi-token-cpu-gemv-weight-decode-reuse.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)
- [Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K)](<../cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [Route tail skip for missed low-rank experts](<./route-tail-skip-missed-experts.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)

<!-- END GENERATED REFERENCES -->
