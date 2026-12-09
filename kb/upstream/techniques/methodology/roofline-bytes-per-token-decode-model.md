---
id: roofline-bytes-per-token-decode-model
name: Bytes-per-token roofline model of decode speed
category: methodology
secondary_categories:
  - offload-memory
  - moe
  - speculative
summary: Predict decode tok/s and the remaining headroom from the bytes read per token (or per step)
  in each memory tier divided by measured bandwidth, plus fixed costs and an arithmetic-intensity
  check, before choosing quant formats, placements or kernels.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K + 128 GB DDR4-3200
  - RTX 5090 (sm_120)
  - MI325X (gfx942)
  - 8x V100-SXM2-32GB
  - H200 (sm_90a)
hardware_features:
  - VRAM bandwidth (~936 GB/s spec, ~840 GB/s achievable D2D on 3090)
  - host RAM bandwidth (~40 GB/s DDR4)
  - NVMe (~6 GB/s)
  - PCIe 4.0 x16 vs PCIe 3.0 x4
  - HBM2 on V100
  - H200 FLOP/byte balance
model_features:
  - MoE 384 routed experts top-6 (DeepSeek-V4.1)
  - MoE 256 experts top-8 (Qwen4-35B-A3B)
  - shared expert
  - Engram n-gram tables
  - speculative verify width
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - tiered-expert-placement-vram-ram-nvme
  - adaptive-gpu-expert-cache
  - step-decomposition-vs-floors
  - speed-of-light-ceiling-audit
  - verify-rows-in-weight-bound-regime
  - price-moe-floor-from-timed-routing-bytes
  - reference-engine-numerics-and-byte-accounting
  - vram-budget-planning-and-fit-checks
  - dram-contention-ceiling-host-expert-streaming
  - achievable-rate-reference-microbenchmarks
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: first estimate ~17 tok/s on 2x3090 with uniform routing, ~29-30 after plugging in measured
      routing skew; measured 30-37 tok/s later (within ~20%); set the rule 'no experts on NVMe' and
      the ~1.9-2.03 bpw expert budget
  - project: volta
    status: default
    date: 2026-10-21
    result: step time = expert bytes per GPU / bandwidth + fixed costs; predicted ~24-33 ms per step at
      256 tokens; final engine measured 105 ms at 256 sessions (2,440 tok/s) and 167 ms at 512
      (3,070 tok/s)
  - project: q4x
    status: default
    date: 2026-12-05
    result: q4x v0.1.2 at 46-51% of the bandwidth floor (M=1 7.46 ms vs 3.43-3.82 ms floor; M=8 13.10 ms
      vs 5.5-6.1 ms); earlier projection Q8 dense +37% at M=1 (149 -> 204 tok/s)
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "H200 balance ~206 FLOP/byte: BF16 projections stay bandwidth-bound below T ~200 and NVFP4
      experts below T_expert ~60 (unmeasured sanity check)"
lineage:
  origin: Roofline-style bandwidth accounting is standard practice; the per-tier bytes-per-token
    decode model in roofline.py is original to dsx (anchored on Xolotl's measured RTX 4090 dense
    time); Volta's step-time form came from a research sub-agent reading DeepInfer's deployment Q&A;
    the H200 intensity check extrapolated @akshithm_'s H100 numbers.
  credit:
    - dsx agents (DSX Dev 1)
    - Indras-Mirror / Niko1221 (Xolotl, dense-time anchor)
    - DeepSeek DeepInfer authors
    - Akshith Macharla (@akshithm_)
    - project contributors (Volta Main, q4x sessions)
  confidence: high
  source_urls:
    - https://akshithmacharla.vercel.app/blog/kv-cache-speculative-decoding/
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://x.com/akshithm_/status/2115658141782437984
---

## What it does

Decode of a large model at small batch reads every active weight once per token and does little math per byte, so
its speed is set by how many bytes it reads and from where. This model predicts decode speed before any kernel is
written: for each memory tier (VRAM, host RAM, NVMe), sum the bytes read per token (or per batched step) from that
tier and divide by the tier's measured bandwidth, take the slowest of the devices that work in parallel, and add the
fixed costs. The result picks quantization bit-widths and placements, tells which optimizations can matter, and,
once the engine runs, says how far measured time is from the floor and where the gap goes. An arithmetic-intensity
check (FLOPs per byte against the GPU's balance point) says when the model stops applying because the step becomes
compute-bound.

## How it works

**Single-stream hybrid decode (dsx, `roofline.py`).** For DeepSeek-V4.1-Flash on 2x RTX 3090 + 128 GB DDR4:

    time/token = dense_ms + max(t_ram, t_disk) + 0.3 * min(t_ram, t_disk)
    t_tier     = routed_bytes_per_token * share_tier / bw_tier

- Routed experts: 40 layers x 6 experts x 35.4M params = 8.49B params per token; at ~2 bpw ~2.1 GB per token.
- Dense part (attention, shared expert, routers, head): ~7.5B params, ~7.5 GB per token at Q8, read from VRAM every
  token. At VRAM bandwidth that alone is ~8-10 ms, a ceiling near 100 tok/s even with free expert reads. The script
  uses a measured anchor instead: ~20 ms, from Xolotl's ~19 ms/token for the dense half on an RTX 4090 at Q8_0
  (dsx later brought it to ~14 ms on a 3090).
- Tier bandwidths: VRAM 936 GB/s, DDR4-3200 dual channel ~40 GB/s achievable (51.2 peak), NVMe ~6 GB/s.
- Tier shares: the expert pool is split by capacity (11 GB of experts on one GPU, 32 GB on two, a 95 GB pinned RAM
  arena, the rest on NVMe). With uniform routing the traffic share equals the capacity share. With measured skew, the
  hot experts placed in VRAM serve more traffic: on the agentic calibration set the hottest 25% of experts took
  55-61% of routed tokens, so two GPUs get ~58% of traffic.
- Prefill ceiling: every chunk touches nearly every expert, so non-resident experts stream over PCIe once per chunk;
  tok/s = chunk / max(stream_s, flops_s).

Running it shows the decision: at 2.4 bpw, 36 GB of experts land on NVMe and 2-GPU decode is 8.0 tok/s uniform; at
1.9 bpw only 2 GB do and it is 17.0 uniform, 24.0 with measured skew. (The session's 2026-10-17 write-up quoted
~29-30 tok/s with measured skew, the figure in the Results table; the checked-in script, with its ~20 ms dense
anchor, prints 24.0.) One NVMe read costs ~7x the same read from RAM,
so the rule is no experts on NVMe, as many as fit in VRAM, the rest in RAM, and the expert bit-width (~1.9-2.03 bpw,
~127-148 GB) is chosen to make that fit.

**Batched weight-streaming decode (Volta, 8x V100).** At 128-256 sessions a step touches 330-377 of 384 experts per
layer, so a step reads the whole expert set once:

    aggregate tok/s ~= tokens per step / (expert bytes per GPU / bandwidth + fixed costs)

Three levers follow. (1) Expert bytes are linear in step time: 2.5 bpw steps ~40% faster than 4.25 bpw. (2) Extra
tokens per step (more sessions, DSpark draft tokens, chunked prefill mixed into decode) are nearly free until compute
or KV memory runs out. (3) Fixed costs (launches, collectives, attention, the dense half) must stay small next to a
~25 ms step. Later changes were predicted from per-kernel floors (bytes / 868 or 690 GB/s) and checked end to end.

**Headroom accounting (q4x, Qwen4-35B-A3B on 2x RTX 3090, 2026-12-05).** Count exact critical-path bytes per step
on the bottleneck GPU: GPU0 dense backbone 2.86 GB at M=1 and 3.11 GB at M=8 (including GDN snapshots); routed
trellis experts 2.11 MB each, 8 per layer at M=1 (0.35 GB per GPU) and ~24.5 unique per layer at M=8 split ~11 / 13.5
across GPUs (1.14 GB on the bottleneck GPU); DFlash2 drafter + KV-ring ingest + draft head 0.40 GB. Totals 3.21 GB
(M=1) and 4.65 GB (M=8). Divide by 936 GB/s spec and ~840 GB/s achievable device-to-device to get the floor, and
compare with a realistic kernel ceiling of ~65-70% of D2D.

**Arithmetic-intensity check (Muse, H200).** H100 balance is ~295 FLOP/byte (989 dense TFLOPS / 3.35 TB/s); for
H200, 989 / 4.8 TB/s ~ 206 FLOP/byte. A BF16 projection reads 2 bytes and does 2 FLOP per weight per token, so its
intensity is ~T FLOP/byte: bandwidth-bound below T ~200. NVFP4 experts (~0.56 bytes per weight with E4M3 block
scales) cross over near T_expert ~60 tokens per expert. Verifying k draft tokens in one pass reads the weights once,
so extra positions cost almost nothing below those points.

## Why it fits the hardware and the model

MoE decode at small batch has ~1 FLOP/byte, far below any GPU's balance point, so bytes decide time. Hybrid boxes
have tiers that differ by 20-150x in bandwidth (VRAM ~936 GB/s, RAM ~40 GB/s, NVMe ~6 GB/s), so where each expert
lives dominates. The model is invalid where math or latency binds: many tiny kernels (launch- and sync-bound), large
prefill chunks, or verify widths above the crossover.

## Results

| Project | Prediction | Measurement |
|---|---|---|
| dsx (2x3090 + DDR4) | ~17 tok/s exact routing on 2 GPUs; ~29-30 tok/s with measured routing skew | 30-37 tok/s later, within ~20% of the model |
| dsx (RTX 5090 + DDR5-5200 72 GB/s, extrapolated) | ~31 tok/s | 12-15 tok/s: RAM was too small to hold the non-VRAM experts. The model was right that capacity, not bandwidth, decides |
| volta (8x V100) | ~24-33 ms per step at 256 tokens (research estimate) | 105 ms at 256 sessions / 2,440 tok/s; 167 ms at 512 sessions / 3,070 tok/s in the final engine |
| q4x (2x3090, Qwen4-35B-A3B) | floor M=1 3.43-3.82 ms (262-291 tok/s); M=8 5.5-6.1 ms | v0.1.2: M=1 7.46 ms (134 tok/s, 51% of floor); M=8 DFlash2 step 13.10 ms (46%); ~65-72% of a realistic software ceiling; target 9-10 ms per step (300-370 tok/s live code) |
| q4x (projection, 2026-12-03) | moving GDN + QSA + shared + lm_head from BF16 (3.84 GB) to Q8_0 (2.04 GB): M=1 ~149 -> ~204 tok/s (+37%) | projection used to choose formats |

The q4x gap above the 6.1 ms floor was attributed from an nsys trace: small-tensor kernel overhead ~3.2 ms (81
hyper-connection mixers of 4.2 MB, 40 routers of 1 MB, GDN `a/b`, combine and reduce kernels bound by launch and
reduction latency), trellis expert ALU and dispatch ~1.0-1.5 ms (bit unpacking, Hadamard-128, uneven unique-expert
load), PCIe 3.0 x4 cross-GPU exchange ~0.8-1.0 ms (40 layers x 2 hops of 32 KB), drafter ~0.5 ms. Large GEMVs were
already near the wall (`lm_head` 768 GB/s, 91% of D2D).

## Tradeoffs and pitfalls

- **Fixed per-token overheads are the biggest uncertainty.** Launches, syncs and small kernels are outside the byte
  model and were the largest gap term in q4x (~3.2 ms of 7.0 ms). Volta's measured 105 ms step at 256 sessions was
  3-4x the research estimate of 24-33 ms; the byte term alone does not explain a step that long.
- **Routing skew depends on the text.** Skew measured on agent text overstated the VRAM hit rate for prose (15%
  instead of 47%); see [adaptive-gpu-expert-cache](<../moe/adaptive-gpu-expert-cache.md>).
- **Capacity can override bandwidth.** The 5090 estimate assumed the experts fit in RAM; they did not.
- **Use measured, not spec, bandwidth,** and the achievable rate at the transfer size in question.
- **Count the bottleneck device in multi-GPU splits.** With asymmetric links (GPU1 on PCIe 3.0 x4), the floor is the
  slowest GPU's bytes plus the exchange, not the average.
- **The intensity check is a sanity bound.** The H200 crossover numbers were an extrapolation by the X Digest agent,
  not a measurement, and skewed routing puts few tokens on most experts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Guess, Verify, Undo: KV Caches and Speculative Decoding on an H100](<https://akshithmacharla.vercel.app/blog/kv-cache-speculative-decoding/>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [Post by @akshithm_](<https://x.com/akshithm_/status/2115658141782437984>)

## Related techniques

- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Spend spare weight-bound step capacity on verify rows](<../speculative/verify-rows-in-weight-bound-regime.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<./price-moe-floor-from-timed-routing-bytes.md>)
- [Study the model vendor's reference engine for exact numerics, KV formats and per-token byte/FLOP accounting](<./reference-engine-numerics-and-byte-accounting.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)

<!-- END GENERATED REFERENCES -->
