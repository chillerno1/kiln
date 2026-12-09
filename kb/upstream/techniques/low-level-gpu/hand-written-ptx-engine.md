---
id: hand-written-ptx-engine
name: Hand-written PTX inference engine with no CUDA runtime libraries
category: low-level-gpu
secondary_categories:
  - launch-fusion
  - serving-system
summary: decodrs (lingster) writes each model's forward pass in hand-written sm_86 PTX assembled
  with `ptxas -arch=sm_86 -O3`, driven from pure Rust with no CUDA runtime libraries, to strip
  library and dispatch overhead on RTX 30-series cards; it reported 102.5-104.2 tok/s raw decode for
  Qwen3.8-Flash-Next at 2-bit on 2x RTX 3090 and 155.7 tok/s (257.8 with MTP/DFlash2) for
  Qwen4-35B-A3B on one 3090. Our projects studied it as a competitor and did not adopt the approach.
hardware:
  - RTX 3090 (sm_86)
  - RTX 3080 (sm_86)
  - RTX 3060 (sm_86)
hardware_features:
  - PTX assembled directly by ptxas for one architecture
  - CUDA driver API only (no cudart / cuBLAS)
model_features:
  - MoE 512 experts top-10 + shared
  - Gated DeltaNet layers
  - MTP head
models:
  - Qwen3.8-Flash-Next (QFN, 177B) GSQ-RCO Q2_0
  - Qwen4-35B-A3B UD-IQ4_XS
bottleneck: latency/launch
related:
  - hand-written-sass-kernels
  - typed-rust-kernels-cuda-oxide
  - decode-gemv-split-k-sizing
  - launch-bounds-register-cap-occupancy
  - megakernel-launch-gap-headroom-bound
projects:
  - project: other:decodrs
    status: default
    date: 2026-12-07
    result: "claimed (not reproduced by us): QFN GSQ-RCO Q2_0 on 2x RTX 3090 layer split 104.2 / 102.5 /
      102.8 tok/s raw decode, 3,239 tok/s prefill; Qwen4-35B-A3B on 1x RTX 3090 155.7 tok/s raw,
      257.8 tok/s with MTP/DFlash2"
lineage:
  origin: decodrs by Ling Li (GitHub lingster, X @Lingster888), open-sourced on X on 2026-12-05;
    reposted by @crazyMLguy (Dec 5) and @TeksEdge (Dec 8).
  credit:
    - Ling Li (lingster, @Lingster888)
    - David Hendrickson (@TeksEdge, announcement)
    - "@crazyMLguy (announcement)"
  confidence: high
  source_urls:
    - https://raw.githubusercontent.com/lingster/decodrs/main/README.md
    - https://x.com/Lingster888/status/2129267459895033993
    - https://x.com/TeksEdge/status/2130316482756436119
    - https://x.com/crazyMLguy/status/2129414048618061929
---

## What it does

Most consumer-GPU engines (llama.cpp, vLLM forks) write kernels in CUDA C++, link the CUDA runtime and often cuBLAS,
and dispatch generic kernels per op. decodrs takes the opposite extreme for one GPU family. It is a pure-Rust engine
whose kernels are hand-written PTX for sm_86 (RTX 3090 / 3080 / 3060), assembled with `ptxas -arch=sm_86 -O3` and
loaded through the driver without any CUDA runtime libraries. Each supported model gets its own specialized forward
pass rather than a generic graph of ops. The goal is to remove library and dispatch overhead and to control register
use directly at batch 1.

## How it works

What our research pass could see from the README and commits:

- **Per-model forward passes in PTX.** No generic op library; the forward pass for each model is written out, so
  shapes are constants and nothing is dispatched at run time.
- **No CUDA runtime libraries.** Kernels are PTX, assembled by ptxas for sm_86, loaded through the driver API from
  Rust.
- **Low-register batch-1 streaming GEMV plus single-launch split-K** (commit [revision omitted], Dec 5-7): registers per thread
  are kept low for sm_86 occupancy, and split-K is done within one launch rather than a GEMV plus a reduction kernel.
- **Fused Gated DeltaNet conv + recurrence + norm** in one launch (the tested revision): 2 launches saved x 36 GDN layers
  = 72 fewer launches per decode step on QFN.
- **Layer split across two GPUs** (`--backend gpu2`) and **MTP `n2` + DFlash2** drafting.

## Why it fits the hardware and the model

At batch 1 on a 3090, a hybrid MoE like QFN or Qwen4-35B-A3B runs hundreds of small kernels per token. Launch gaps and
generic-kernel inefficiency are a large share of step time when weights are small (2-bit QFN fits fully in 48 GiB of
VRAM across two 3090s). Writing everything for one architecture lets the author fix register counts and fuse per
model. The cost is portability: the PTX targets sm_86 only.

## Results

Numbers as decodrs reports them, collected in qfnx's NEO_ENGINES_RESEARCH.md (Dec 8, 2026); we did not reproduce them:

| Model and setup | Reported decode | Notes |
|---|---|---|
| Qwen3.8-Flash-Next, GSQ-RCO Q2_0, 2x RTX 3090 layer split | 104.2 / 102.5 / 102.8 tok/s raw (no draft) | prefill 3,239 tok/s |
| Qwen4-35B-A3B UD-IQ4_XS, 1x RTX 3090 | 155.7 tok/s raw | 257.8 tok/s with MTP / DFlash2 |

The research pass summarized this as "+35-40% over llama.cpp on QFN on dual 3090s" from eliminating dispatch overhead.
The research pass quoted llama.cpp at 77.8 / 75.7 / 73.5 tok/s for the same QFN setup against decodrs's
104.2 / 102.5 / 102.8 tok/s. The decodrs README puts llama.cpp at about 110 tok/s for Qwen4-35B-A3B on one 3090,
against decodrs's 155, and @crazyMLguy's X post summarized the 3090 Qwen4-35B-A3B claim as "110 -> 245 tok/s".

qfnx did not copy the approach. Its research doc notes that decodrs reaches 104 tok/s by shrinking QFN to 2-bit
GSQ-RCO Q2_0, below the quality floor qfnx chose (4.17 bpw T16 experts plus a Q8_0 PLE table in host RAM). The same
doc lists the borrowable pieces as low dispatch overhead and fused GDN launches, not hand-written PTX. qfnx's own
measured number at its quality floor was 96.19 tok/s median decode on the test machine box (NEO_ENGINES_RESEARCH_V2.md).

## Tradeoffs and pitfalls

- One architecture only. Ampere PTX does not use Hopper or Blackwell features, and supporting another GPU family means
  writing the kernels again.
- The headline speed is tied to a 2-bit quant. Comparing it to engines running 4-bit weights compares quants, not
  engines.
- Hand-written PTX still goes through ptxas, which allocates registers and schedules instructions. It controls the
  instruction mix and fusion, not the final SASS schedule (see [hand-written-sass-kernels](<./hand-written-sass-kernels.md>) for the SASS level, and
  hand-sass-headroom-gate for what that level was worth on RTX 5090).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lingster/decodrs](<https://raw.githubusercontent.com/lingster/decodrs/main/README.md>)
- [Post by @Lingster888](<https://x.com/Lingster888/status/2129267459895033993>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130316482756436119>)
- [Post by @crazyMLguy](<https://x.com/crazyMLguy/status/2129414048618061929>)

## Related techniques

- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)

<!-- END GENERATED REFERENCES -->
