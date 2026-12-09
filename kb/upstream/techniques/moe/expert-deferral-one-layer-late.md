---
id: expert-deferral-one-layer-late
name: "Expert deferral: low-ranked CPU experts added one layer late"
category: moe
secondary_categories:
  - cpu-kernels
  - offload-memory
  - numerics
  - model-specific
summary: "In CPU+GPU hybrid decode, the CPU-resident experts that the router ranked R or lower (of
  the top-6) are not awaited inside their layer: the CPU finishes them during the next layer's
  attention, and their weighted output is injected into the residual (hyper-connection) streams one
  layer late using their own layer's post-mix weights; dsx runs R = 3 (ranks 3-5 deferred), and
  deeper deferral failed the KL gate."
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4"
  - i7-12700K AVX-VNNI
  - 128 GB DDR4-3200 (~42.4 GB/s measured)
hardware_features:
  - CPU/GPU overlap through mapped-memory sequence flags
  - alternating host result slots
model_features:
  - MoE 384 routed experts + 1 shared per layer, top-6, 40 layers, expert width 2304, hidden 5120
  - router rank order of the 6 picks
  - hyper-connections (per-layer hc_post mixing weights into the residual streams)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: host RAM
related:
  - cpu-gpu-split-of-ram-resident-experts
  - fused-moe-combine-finalize
  - hyper-connection-fusion
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - predictive-expert-prefetch
  - online-learned-expert-tiering
  - teacher-logit-kl-quality-gate
  - barrier-free-small-cpu-expert-schedule
  - t16-trellis-avx-vnni-fused-decode-gemv
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-20
    result: "v4b 2-bit: 29.9 -> 35.9 tok/s at ranks 3-5 (KL 0.369 -> 0.383); T16: CPU wait 8.01 -> 4.34
      ms/token, KL ~0.208 -> 0.237, ~13% faster decode; ranks 2 / 1 rejected on KL (fbb1318); 2x RTX
      3090 + i7-12700K, 3K agent prompt"
lineage:
  origin: "KTransformers expert deferral (Chen et al., SOSP '25, Tsinghua MADSys / kvcache-ai), which
    keeps top-ranked experts immediate and defers the rest. dsx's adaptation: defer by exactly one
    layer and inject with the deferred layer's own hyper-connection post weights, which is original
    to dsx (the tested revision)."
  credit:
    - Hongtao Chen et al., KTransformers (Tsinghua MADSys / kvcache-ai)
    - the project team + dsx agents (DSX Dev 1 literature review, DSX Dev 4 rank sweep)
  confidence: high
  source_urls:
    - https://github.com/kvcache-ai/ktransformers
    - https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
---

## What it does

dsx runs DeepSeek-V4.1-Flash on two RTX 3090s and an i7-12700K: the hottest experts live on the GPUs, and the rest are
computed by the CPU from DDR4. Without deferral each decode layer is strictly serial: GPU attention (about 0.35 ms), then
the CPU's experts (about 0.4 ms) while the GPU waits. RAM idles during the first phase and the GPU during the second.
FINDINGS section 8b put perfect overlap at max(~12.6 ms of RAM reads, ~14 ms of GPU work) per token against the ~35 ms
actually spent, and GPU0 waited 8.0 ms per token for the CPU.

Expert deferral breaks the dependency for the experts that matter least. The router orders a token's six picks by gate
weight. For the CPU's picks with rank at least R (0 is the best of six), GPU0 does not wait: it continues to the next
layer, and the CPU computes those experts in the background during the next layer's attention. Their output is added to
the residual one layer late. Routing stays exact top-6; only the point where those contributions land changes, so
outputs change slightly.

## How it works

Decode only, single-token passes:

1. The CPU worker receives layer L's picks and input. It computes the immediate picks (rank < R) first and raises layer
   L's sequence flag; GPU0 waits only on that flag. The CPU then raises `XACK` once it has copied layer L's picks and
   input, so the main GPU may publish layer L+1's over them (`handoff.rs`).
2. The CPU computes the deferred picks (rank >= R) during layer L+1's attention and writes them, already
   gate-weighted, into an alternating result slot: `y_cpu2` for even layer visits, `y_cpu3` for odd, each with its own
   sequence flag. Alternation lets layer L+1's deferred work start before layer L's slot is consumed.
3. Layer L+1's `combine_post` kernel waits on the deferred flag and adds layer L's deferred sum to the residual streams
   through `hc_add_post`, using layer L's own hyper-connection post weights.
4. The last layer waits for everything, so nothing is lost at the end of the token.

The injection step is the part dsx changed from the obvious version. The first build added the deferred output into
layer L+1's expert output, which then passed through layer L+1's hyper-connection mixing. That mixes layer L's
contribution with the wrong layer's weights. Commit [revision omitted] instead injects it directly into the residual streams with
layer L's `hc_post` weights, so it lands where it would have landed, just one layer of attention later. That recovered
about half the quality loss (KL at ranks 3-5 0.395 -> 0.383).

Multi-token verify passes do not defer; they use immediate results.

## Why it fits the hardware and the model

Two properties make this pay. The hardware is a hybrid box where the CPU's experts are RAM-bound (DDR4 at ~42.4 GB/s)
and the GPU's attention phase leaves RAM idle, so moving CPU work into the GPU phase is free bandwidth. The model gives
ranked gate weights: experts at ranks 3-5 carry the smallest weights, so delaying their contribution by one layer
perturbs the residual least. Hyper-connections make a clean injection point available (the per-layer post weights),
which a plain residual model would not need but which V4.1 requires to keep the math close.

It would not help when all experts are on the GPU, or when the GPU phase is too short to hide the deferred work: dsx
notes there is only about 0.14 ms of slack per layer, and shrinking attention also shrinks that window.

## Results

v4b 2-bit build, 2x RTX 3090 + i7-12700K, 3K agent prompt, decode-path eval (FINDINGS 8b):

| Deferred | Decode | KL | Top-1 |
|---|---:|---:|---:|
| none | 29.9 tok/s | 0.369 | 76.5% |
| ranks 3-5, next-layer injection | 36.3 tok/s | 0.395 | 75.2% |
| ranks 2-5, next-layer injection | 39.0 tok/s | 0.422 | 75.0% |
| ranks 1-5, next-layer injection | 37.6 tok/s | 0.466 | 72.7% |
| all | 36.8 tok/s | 0.537 | 70.9% |
| ranks 3-5, own-layer injection ([revision omitted]) | 35.9 tok/s | 0.383 | 75.7% |
| ranks 2-5, own-layer injection | 36.3 tok/s | 0.394 | 75.7% |

A repeat with two alternating rounds gave 29.8 / 29.9 tok/s without deferral, 36.5 / 36.3 at ranks 3-5 and 37.2 / 35.8
at ranks 2-5, so deferring rank 2 as well was no faster within run-to-run noise and `--defer-rank 3` became the setting.

T16 build (later production quant), same box:

| Setting | Free-running decode | Decode-eval KL |
|---|---:|---:|
| no deferral | n/a | ~0.208 |
| DSX_DEFER=3 | 37.4 tok/s | 0.237 |
| DSX_DEFER=2 | 38.3 tok/s | 0.260 |
| DSX_DEFER=1 | 39.1 tok/s | 0.306 |

KL is teacher-forced, 8 threads, `DSX_ADAPT=0`; the eval spread is about 0.005 (two DEFER=3 runs with adaptation on gave
0.2205 / 0.2151). Ranks 2 and 1 fail the +0.01 KL limit against production and stay off (fbb1318). DEFER=2 was only
+2.2% over DEFER=3 against a predicted 5% (DSX Dev 4's repeat runs: DEFER=3 37.4-37.6, DEFER=2 38.2-38.3, DEFER=1
39.08 / 39.14 tok/s); teacher-forced time went 60 -> 58 s per 2,046 tokens at DEFER=1. the project's decision on 2026-10-23: keep `--defer-rank 3`, about +0.029 KL against
no deferral for about 13% faster decode.

Stage table on the T16 production config: CPU wait 8.01 -> 4.34 ms per token (docs/techniques.md gives an earlier
measurement of about 9.2 ms per token waiting without deferral and 4.8 ms with rank 3), token time 30.8 -> 27.9 ms, DRAM read
412 -> 496 MB per token (the CPU is busier overall). Production decode went 33.1 -> 37.35 tok/s in the DSX_PREFETCH
table and 29.5 -> 35.7 tok/s in the hardware tuning report; the README quick start uses it (41.0 tok/s best run).

## Tradeoffs and pitfalls

- It is an approximation: KL rises (+0.014 on v4b, +0.029 on T16 at rank 3). Judge it by KL plus a reasoning-length
  check, not by speed alone.
- Deferring more than ranks 2-5 is slower again: the CPU's deferred work for one layer then delays its immediate work
  for the next layer.
- Inject with the deferred layer's own output weights; adding into the next layer's expert output mixes it with the
  wrong layer's hyper-connection weights and costs about twice the quality.
- Verify and scalar decode logits differ under deferral, because multi-token verify passes do not defer. Speculative
  acceptance and quality evals must state the deferral setting; dsx's published quality numbers are with deferral off.
- The host buffers for layer L's picks and input must not be overwritten by layer L+1 until the CPU has copied them
  (the `XACK` flag), and the deferred results need two alternating slots.
- The last layer must wait for all experts.
- Deferral makes the CPU busier and raises DRAM traffic per token (412 -> 496 MB), so it competes with any other CPU
  work such as prefetch.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [kvcache-ai/ktransformers](<https://github.com/kvcache-ai/ktransformers>)
- [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](<https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf>)

## Related techniques

- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Barrier-free scheduling for small CPU expert calls](<../cpu-kernels/barrier-free-small-cpu-expert-schedule.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)

<!-- END GENERATED REFERENCES -->
