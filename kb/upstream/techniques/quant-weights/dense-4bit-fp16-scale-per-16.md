---
id: dense-4bit-fp16-scale-per-16
name: 4-bit dense weights with an fp16 scale per 16 (vmoe layout)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - multi-gpu
summary: Requantize every dense projection (attention low-rank q_a/q_b/o_a/o_b and kv, the shared
  expert and the output head) from Q8_0 to symmetric 4-bit codes with one fp16 scale per 16 weights,
  stored in the same warp-interleaved layout as the routed experts so one register-dequant m8n8k4
  kernel runs both, which halves the dense bytes every GPU reads each step when dense weights are
  replicated.
hardware:
  - V100-SXM2-32GB (sm_70) x8
  - NVLink
hardware_features:
  - FP16 HMMA mma.m8n8k4
  - register dequant
model_features:
  - dense attention low-rank projections q_a/q_b/o_a/o_b and kv
  - shared expert
  - output head
  - dense half ~8 GB at Q8 replicated per GPU
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - volta-m8n8k4-register-dequant-gemm
  - dense-projection-sub-q8-quant
  - per-expert-scalar-quant-tiers
  - lm-head-embedding-requant
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: Dense 4-bit matmuls 9.2 ms of a 58.7 ms 64-session step (floor ~3.7 ms at 868 GB/s), 8x
      V100; whole build within the KL ~0.127-0.130 budget
lineage:
  origin: Original to the volta engine (project contributors, Volta Main session). Per-16 symmetric
    4-bit with an fp16 scale is a standard group-quant shape (like Q4_0 with smaller groups); the
    contribution is running dense layers through the expert kernel's layout.
  credit:
    - the project team
    - Claude (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Volta runs DeepSeek-V4.1-Flash-1017 on eight V100-SXM2-32GB GPUs with data-parallel attention: each GPU keeps a full
copy of the dense half (attention projections, shared expert, head; about 8 GB at Q8_0) and its own sessions'
attention, while the routed experts are split across GPUs. The price of that layout is that every GPU reads the
whole dense half every step, about 9 ms at Q8. Volta's fix was to store the dense matrices the way it already stored
experts: 4-bit codes with an fp16 scale per 16 weights, in the expert kernel's warp-interleaved layout, so dense
projections and the head run through the same `mma.m8n8k4` register-dequant kernel (`vmoe`) as the experts. That
halves the dense bytes and reuses a kernel that was already tuned.

## How it works

**Quantization (`quant4_16`, at load).** Each row is dequantized from its GGUF format to f32 and cut into groups of 16.
For each group, the starting scale is `s0 = max(-min/8, max/7)` (codes span -8..7). The quantizer then tries the
shrink factors 1.0, 0.95, 0.9, 0.85, 0.8, 0.75 of s0, picks the one with least squared error over the group, and
stores codes as offset binary (`round(x/s)` clamped to -8..7, plus 8). An all-zero group gets scale 0 and code 8.
Rows run in parallel with rayon, and the packed result is cached in a process-wide map keyed by the source tensor's
address, so the eight GPU threads quantize each matrix once and share it.

**Layout.** `pack(&Coded { bits: 4, ... })` writes the vmoe format: [32-row group][16-byte unit][lane], with two
fp16 scales per 16-byte unit (one per 16 weights at 4-bit). This is the format the expert kernel reads, so a warp
loads one 16-byte unit per lane and dequantizes in registers into m8n8k4 fragments.

**Kernel plumbing.** `upload_v4` builds per-launch work entries for 1 to TMAX tokens and an optional row partition
(the grouped output projection runs one partition per group). `upload_v4_cat` concatenates matrices with the same
input (q_a and kv are fused into one matrix, one launch). The kernel picks a K split automatically (`even_kc`: the
longest chunk, a multiple of 128 and at most 1,024, that divides K evenly and still gives enough blocks).

**Fallbacks.** Shapes the vmoe kernel can't take (`v4_ok` false) stay in dsx's layouts; Q8_0 matrices among them
become 6-bit planes unless `VOLTA_DENSE_Q8` is set (see [dense-projection-sub-q8-quant](<./dense-projection-sub-q8-quant.md>)). FP8-activation and FP8
block-32 matrices go to an f32 path. `VOLTA_DENSE=dsx` turns the 4-bit path off.

## Why it fits the hardware and the model

The V100 has 900 GB/s of HBM2 and only FP16 `mma.m8n8k4` tensor cores, no int8 or FP8 MMA. A 4-bit code with an
fp16 scale dequantizes to FP16 in a few integer ops per weight, which the V100 has room for at decode token counts,
and halving bytes halves the time of a bandwidth-bound read. DeepSeek V4.1's dense projections are low-rank pieces
(q_a / q_b, o_a / o_b) and a shared expert, all replicated in the data-parallel layout, so they are the part of the
step that does not shrink as more GPUs are added. At prefill token counts (64 per GPU) the same dense kernel turns
compute-bound: a 64-token prefill step spent 30.7 ms in dense 4-bit matmuls with only ~5 ms of weight reads.

## Results

| Measurement (8x V100-SXM2-32GB) | Result |
|---|---|
| One 64-session step on GPU0 (nsys) | dense 4-bit matmuls (attention, shared slice, head) 9.2 ms of 58.7 ms; floor at 868 GB/s ~3.7 ms |
| Phase 2 commit (128 sessions, includes this and other changes) | 197 -> 114 ms/step (1,124 tok/s) |
| Dense matmuls at 8 tokens, tuned (one row group per warp, longest K chunk with >= 3 blocks per SM) | 145 us per layer, from 250 us, against a 91 us floor |
| Head-parallel layer, later | dense matmuls ~42 us per layer against ~37 reachable (within ~1.5 us of bytes / 690 GB/s plus a ~2 us launch ramp) |
| Quality | overall build stayed within the KL ~0.127-0.130 budget (e.g. KL 0.1302 at the tested revision); the 4-bit dense step's own KL cost is not separated |

## Tradeoffs and pitfalls

- **Quality cost is not isolated.** Volta measured the whole build's KL, not the dense requant alone.
- **Prefill is compute-bound on this kernel.** 32-token tiles read each weight twice at 40-64 tokens per GPU; a
  64-token tile (one read) was slower (636 vs 702 tok/s prefill) and was dropped.
- **Load time.** Requantizing at load costs CPU time; the packed cache keyed by tensor address avoids doing it once
  per GPU.
- **Q3_K experts needed the per-16 scale anyway.** The vmoe format already carried two scales per 16-byte unit
  because Q3_K experts need a scale per 16 to convert exactly, which made 4-bit dense a small step.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [Dense attention projections below Q8 (6-bit planes, Q6, planned 3-4.5 bpw)](<./dense-projection-sub-q8-quant.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Output head and embedding requantization at load](<./lm-head-embedding-requant.md>)

<!-- END GENERATED REFERENCES -->
