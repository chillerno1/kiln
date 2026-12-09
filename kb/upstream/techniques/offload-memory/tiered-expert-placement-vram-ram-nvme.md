---
id: tiered-expert-placement-vram-ram-nvme
name: Tiered MoE expert placement across VRAM, host RAM and NVMe
category: offload-memory
secondary_categories:
  - moe
  - multi-gpu
summary: Rank routed experts by measured use and place them hottest-first in VRAM (fixed and
  adaptive stores), then a pinned host-RAM arena computed in place by the CPU, and size the quant so
  nothing is left on NVMe, because a disk read costs about 7x a RAM read and dominates batch-1
  decode.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200
  - RTX 5090 + 128 GB DDR5
  - RTX 3090 + CMP 170HX + i9-10900X
  - 8x V100-SXM2-32GB (sm_70)
  - consumer NVIDIA and AMD cards (Strata)
hardware_features:
  - VRAM vs DDR vs NVMe bandwidth tiers
  - asymmetric PCIe links (x16 and x4)
  - pinned host memory arena
  - AVX-VNNI CPU expert kernels
model_features:
  - MoE with skewed routing (DeepSeek V4.1 384 experts top-6 x 40 layers; Qwen3.8-Flash-Next 512
    experts top-10 x 48 layers)
  - shared expert
  - MTP layer with its own experts
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - multi-gpu-tiered-expert-placement
  - nvme-expert-tier-batched-reads-prefetch
  - roofline-bytes-per-token-decode-model
  - llama-cpp-tensor-override-expert-offload
  - cpu-gpu-split-of-ram-resident-experts
  - hugepage-pinned-host-arena
  - mtp-head-expert-placement
  - expert-deferral-one-layer-late
  - slow-pcie-slot-second-gpu-options
  - eplb-live-routing-placement-rebalance
  - low-ram-expert-modes-resident-complement
  - offline-expert-placement-estimate-test
  - moe-expert-split-across-gpus
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "T16 v1 serving placement on 2x3090 + 128 GB: GPU0 1,239 adaptive, GPU1 2,757 fixed, arena
      12,603, 0 file-only experts; a coding-calibration rank took UD-IQ2_XXS decode 9.69 -> 21.64
      tok/s on a 3090 + CMP 170HX; same Unsloth UD-IQ1_M file 12.3 tok/s in llama.cpp vs 27-29.5 (31
      with deferral) in dsx"
  - project: dsx
    status: opt-in
    date: 2026-11-01
    result: workflow for ranking on a machine owner's own traffic; superseded in practice by automatic
      tiering (docs/tiering.md), which learns the same counts online; never compared head-to-head
      with a workload-calibrated rank file
  - project: dsx
    status: rejected
    date: 2026-10-21
    result: slower in every one of 5 configs x deferral off/3 (Unsloth UD-IQ1_M, CPU only 9% of picks,
      CPU IQ kernels 28-39 GB/s); default fill-the-GPUs placement kept
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "10.6M live expert evaluations on 2x3090: 65.9% GPU1 + 28.7% GPU0 = 94.5% on GPU, 5.5% CPU,
      0% SSD (v1); v2 95.23%"
  - project: volta
    status: superseded
    date: 2026-10-21
    result: Whole-expert placement across 8 V100s by expected traffic; cut all-to-all waits, then
      superseded by splitting every expert 8 ways (wait ~200 us -> ~30 us per layer)
  - project: other:strata
    status: default
    date: unknown
    result: "Strata 0.1.44.1 IQ3_S on the test 2x3090: 82.97 tok/s median decode, 1.216 s TTFT (the qfnx
      baseline)"
  - project: other:llama.cpp
    status: default
    date: 2026-10-21
    result: "Unsloth UD-IQ1_M on 2x3090 + DDR4: 12.3 tok/s decode, 109 tok/s 3K prefill"
lineage:
  origin: "The per-tier cost model and the rule 'every expert in VRAM or RAM, size the quant to fit'
    are dsx's own (FINDINGS section 3, written by the project's dsx sessions). Hot/cold placement by
    routing popularity is common hybrid-MoE practice (Fiddler places experts statically by
    popularity; Strata and Xolotl run VRAM/RAM/NVMe tiers). The runtime-log ranking CLI came from
    Christian Butterweck's PR #13 to the project team/dsx; volta's traffic-weighted greedy placement
    follows DeepSeek's DeepInfer EPLB policy without replicas; the disk tier dsx declined is
    colibri's."
  credit:
    - the project team and the dsx agent sessions
    - "Christian Butterweck (butterwecksolutions, dsx PR #13)"
    - jesdga95 (Basalt, delta owner-table updates)
    - ikawrakow, Phylliida, 0xSero, vincalkr, 05yuki (field reports)
    - Niko1221 / @coldniko (Strata)
    - Indras-Mirror (Xolotl, Strata-DSV4.1)
    - DeepSeek (DeepInfer EPLB policy)
    - Kamahori et al. (Fiddler)
    - JustVugg (colibri)
    - Inco AI (Splash) and Neroued (ninfer), credited by the Strata paper for the
      one-engine-for-one-model idea
  confidence: high
  source_urls:
    - https://github.com/0xSero/dsv41-flash-offload
    - https://github.com/Indras-Mirror/Strata-DSV4.1
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/JustVugg/colibri
    - https://github.com/Neroued/ninfer
    - https://github.com/Niko1221/Strata
    - https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/eplb/policy.py
    - https://github.com/efeslab/fiddler
    - https://github.com/ikawrakow/ik_llama.cpp/pull/2449
    - https://github.com/ikawrakow/ik_llama.cpp/pull/2455
    - https://github.com/incoai/splash
    - https://github.com/kvcache-ai/ktransformers/issues/2213
    - https://github.com/vincalkr/Strata-DSV4.1
    - https://x.com/k375u/status/2123778158914949446
---

## What it does

A large MoE model at batch 1 reads only the experts its router picks, but it reads them every token, and where those
bytes live sets the decode speed. DeepSeek-V4.1-Flash-1017 has 40 layers of 384 routed experts (top-6), 15,360
experts in all, about 140 GB at ~2 bits per weight. A desktop has 48 GB of VRAM on two 3090s and 128 GB of RAM.
Tiered placement decides, per (layer, expert), which store holds it and which device computes it: a GPU store
(fixed set or adaptive cache), a pinned RAM arena whose experts the CPU computes in place, or the model file on
NVMe. The order is hottest first, from routing counts.

The design rule that came out of dsx is stricter than "hot in VRAM, cold elsewhere": choose the bit rate so the whole
expert pool fits VRAM plus RAM, and treat the disk tier as a fallback that should hold nothing.

## How it works

**Per-tier cost model.** dsx's FINDINGS section 3 prices each byte of a token's ~2.1 GB of routed-expert weights
(6 experts x 40 layers, 8.5B parameters at ~2 bpw) by its tier:

| Tier | Bandwidth | Computed by |
|---|---:|---|
| VRAM | 936 GB/s | GPU |
| RAM | ~40 GB/s | CPU, in place |
| NVMe | ~6 GB/s | read, then CPU |

One NVMe read costs ~7x the same read from RAM. Serving 10% of a token's expert bytes (~200 MB) from a 6 GB/s drive
adds ~30 ms to a ~30 ms token, so the first rule is that every expert lives in VRAM or RAM. With 2x24 GB of VRAM and
128 GB of RAM that allows ~140 GB of experts: about 2 bits per weight, which is why dsx's quants are ~2 bpw.

**Ranking.** A calibration pass counts every routed pick per (layer, expert); `quant/make_rank.py` writes
`expert-rank.json` as `[[layer, expert, tokens], ...]` hottest first. `quant/rank_from_routes.py` (PR #13) builds
the same file from a server's `DSX_LOG_ROUTES` log (grammar `layer expert expert ...`), with optional
`--single-token-only` to keep only decode picks, rejection of malformed input and deterministic expert-then-layer tie
breaking. Without `--rank` the order is layer-major round robin. Routing is skewed: on agentic text the hottest 10%
of experts take 32-41% of routed tokens, the hottest 25% take 55-61%, the hottest 50% ~80%, and the coldest 10% only
1.0-1.7%.

**Filling the stores** (`docs/placement.md`). At load, fixed GPU stores take the hottest experts first, spread evenly
across fixed GPUs; adaptive GPU stores take the next; the arena takes the rest in the same order until `--arena-gb` is
full; whatever is left stays in the GGUF and is read on demand through the page cache. Each GPU's budget is
`--main-gb` / `--aux-gb` (negative means free VRAM minus that much, defaults -1.5 and -1.0), measured after dense
weights, KV cache and prefill buffers. An expert on an adaptive GPU also keeps a backing copy in the arena, because the
cache may hand it back to the CPU at any token, so arena size must count those copies and resident counts do not
simply add up.

**Which GPU is fixed and which adapts.** The GPU with the best host link becomes the main GPU (dense weights, KV,
adaptive cache). A GPU whose link is under half the main GPU's (a PCIe 3.0 x4 slot at 3.3 GB/s) holds a fixed set and
never swaps, because copies over that link compete with the activations it needs every layer: forcing swaps on the
x4 card measured 22-31 tok/s against 29. On 2x3090 this gives GPU1 the hottest ~2,757 experts (23.3 GB) fixed,
GPU0 1,239 experts (10.5 GB) as an adaptive cache, and 12,603 experts (107.8 GB) in the arena. qfnx reuses the same
three-tier plan for Qwen3.8-Flash-Next (512 experts x 48 layers, top-10): GPU1 x4 fixed 9,206 experts (22.00 GiB),
GPU0 adaptive 6,085 (14.50 GiB), RAM arena 9,797 (38.09 GiB), and the planner (`placement.rs`) sizes budgets so the
file tier is empty and reports it if not. qfnx keeps the MTP layer's 512 experts fully on GPU because a draft step
that stalls on a CPU cold miss blocks the whole speculative step.

**Traffic-weighted variant for many GPUs (volta).** On 8x V100 with no CPU tier, volta placed whole experts per
layer by expected per-step cost: `lam = top_k * T * picks[e] / sum(picks)` (expected tokens per step at
`VOLTA_PLACE_T`, default 128), `cost = bytes * ((1 - e^-lam) + 0.03 * lam)`, sorted descending and assigned greedily
to the GPU with the least accumulated cost. The `1 - e^-lam` term is the chance the expert is picked at least once
(its weights must then be read); the small linear term charges per-token compute. The same commit sends partial sums
over the 8-GPU cube as fp16, halving those bytes.

**Strata's variant** (HOW_IT_WORKS.md, Qwen3.8-Flash-Next). The GPU holds the attention and DeltaNet mixers,
hyper-connection weights, routers, shared experts, the output head, the MTP layer and KV, and an expert cache fills the
rest of VRAM ("every extra GB holds ~700 more experts"). RAM holds all 24,576 experts pinned, and the CPU computes
cache misses in place with AVX-512/AVX2 kernels (ggml's for i-quants) concurrently with the GPU; the GPU can also take
a share of misses over PCIe (`--pcie-frac`). The cache adapts to the conversation (`--adapt-every`, `--adapt-swaps`).
The 28.8 GB n-gram (PLE) table stays on SSD and is read a few rows per token through the OS cache. During prefill the
next layer's experts stream to the GPU while the current layer's attention runs, with prompt chunks up to 8,192
tokens.

**qfnx v2 additions.** The planner first aimed for 82% of picks on GPU1's fixed set, 13% on GPU0's adaptive cache and
5% on the CPU. v2 added overlapped swap planning with delta owner-table updates (taken from jesdga95's Basalt) and
burst swapping on cold-miss spikes, moving the live GPU share from 94.5% to 95.23%.

## Why it fits the hardware and the model

The tiers differ by roughly an order of magnitude each (936 / 40 / 6 GB/s), so the bytes-per-token mix decides speed
almost alone. Routing skew is what makes VRAM placement pay: ~34 GB of VRAM serves over half of the routed traffic.
The CPU tier pays because a top-6 or top-10 MoE has small per-expert GEMVs that the CPU can run in place at near DRAM
bandwidth, so the GPU never waits on a PCIe copy for a cold expert. The plan stops working when RAM is too small to
hold the non-VRAM experts: then some experts fall to disk and that tier sets the speed.

## Results

| Project | Setup | Measurement |
|---|---|---|
| dsx | 2x3090 + 128 GB DDR4, T16 v1, arena 110 GB | 0 file-only experts; production decode 33.1 tok/s without deferral and 37.35 with `--defer-rank 3` (3K prompt, 2026-10-23) |
| dsx | first ranked placement, 2026-10-17 | hottest 25% of experts took ~58% of routing on agent text, about what fits in two 3090s; decode estimate rose to ~30 tok/s with exact routing; the coldest few hundred experts stayed in the mmapped GGUF |
| dsx | RTX 3090 + CMP 170HX, i9-10900X, UD-IQ2_XXS | median decode 9.69 -> 21.64 tok/s with a coding-calibration `--rank` vs no rank |
| dsx | static ranking from agentic calibration text | share of decode picks served from VRAM: 15% prose, 43% Python, 47% agent JSON; prose decoded 16.8 tok/s vs agent 22.7 |
| dsx vs llama.cpp | same Unsloth UD-IQ1_M file, 2x3090 + DDR4 | decode 12.3 -> 27-29.5 tok/s (31 with `--defer-rank 3`); 3K prefill 109 -> 261-283 tok/s; KL 0.275 vs 0.277 |
| dsx | RTX 5090 + 128 GB DDR5, ~40 GB of experts on disk | static placement (80 GB arena) 15.2 tok/s vs adaptive (75 GB arena) 7.8 tok/s on a 3K agent prompt; prose 12.0 vs 7.6 |
| qfnx | 2x3090, Flash-Next, 10.6M live evaluations | 94.5% of picks on GPU (65.9% GPU1 + 28.7% GPU0), 5.5% CPU, 0% SSD; v2 95.23%; load 23.6-35.5 s |
| Strata | the test 2x3090, Flash-Next IQ3_S (0.1.44.1) | 82.97 tok/s median decode, 1.216 s TTFT |
| Strata (qfnx research notes, v0.2.29) | Qwen4-35B IQ2_S; Flash-Next on a 3060 + 64 GB | 403 tok/s on a 4090, 520 on a 5090, 133 on a 3060; Flash-Next ~43 tok/s |
| volta | 8x V100 | expected-traffic placement reduced exchange waits; superseded by splitting each expert across all 8 GPUs |

The llama.cpp comparison (2026-10-21) split the 2.5x into scheduling rather than kernels: llama.cpp's `--n-cpu-moe` /
`-ot` places whole layers' experts on CPU by hand and never changes, while dsx ranks all 15,360 experts and keeps
77-90% of picks on GPU; llama.cpp's graph split synchronizes the host at every split, so the GPU idles while the CPU
computes, while dsx's GPU and CPU signal through shared-memory flags inside a token; its second GPU computes its own
experts in parallel instead of serially by layer. Kernel speed differences were smaller (CPU IQ2_XXS 6.0 vs 5.2 GB/s
per core; GPU Q8_0 ~770 vs ~450-550 GB/s). For prefill, dsx streams the CPU-placed experts to the GPU through four
staging buffers and runs batched GEMMs there, while llama.cpp leaves them on the CPU.

A placement sweep on the same file (2026-10-21, 5 configs x deferral off/3, 3K prompt, 300 tokens) tried to move
experts from GPU to CPU (`--main-gb -4/-8`, `--aux-gb -6`) to balance load, because the CPU handled only 9% of picks.
Every shift was slower: the CPU IQ kernels run 28-39 GB/s, so the default (fill the GPUs) won. Deferral can only hide
CPU time, so it is no help once the GPU is the bottleneck.

The release-day field survey (2026-10-17) placed these numbers against other engines on consumer hardware: an
ik_llama.cpp PR author ran Q3_K_M with six layers of experts on an A6000 + 3090 and a Threadripper 5975WX at
20.4-21.2 tok/s (it needed `GGML_CUDA_NO_PINNED_WEIGHTS=1`); Phylliida's one-3090 ik_llama.cpp draft ([#2449](<https://github.com/ikawrakow/ik_llama.cpp/pull/2449>)) with
384 GB DDR4-2933 (~40 GB/s) and Engram on SSD got 6-8.1 tok/s decode and 29 tok/s prompt; 0xSero's EXL3 3.0 bpw
offload on one 3090 with an EPYC 7443P and 503 GiB of 8-channel DDR4 got 16.4-20.9 tok/s from 8K to 261K context and
589-813 tok/s prefill; Indras-Mirror's Strata-DSV4.1 / Xolotl on one RTX 4090, a Ryzen 5700X and 90 GB DDR4 tiered a
GSQ quant (152 GiB of experts) across VRAM, pinned RAM and NVMe with Engram on disk, at 26.8 tok/s decode and 180-320
prefill; vincalkr's Strata AMD branch on an RX 7900 XTX + 128 GiB got 13.7-14.0 tok/s (24.3 with DSpark) and 240-363
prefill; 05yuki's KTransformers run ([#2213](<https://github.com/kvcache-ai/ktransformers/issues/2213>)) on 2x RTX 5070 Ti and dual EPYC with 512 GB got 27.6-28.0 tok/s decode.
dsx later reached 28-37 tok/s on 2x3090 + 128 GB DDR4. Contexts and evals differ per report.

## Tradeoffs and pitfalls

- Fitting everything in VRAM + RAM forces ~2 bpw experts on a 128 GB machine; that is a quality cost paid to avoid
  the disk tier.
- A static ranking fits the domain it came from. With an agentic ranking, prose decode had only 15% of picks in VRAM
  and ran 16.8 tok/s against 22.7 on agent text. What first looked like API slowness was placement. This is what
  motivated the adaptive GPU cache and, later, online-learned tiering.
- Adaptive stores need arena backing copies. On a RAM-limited host those copies push experts to disk: on the
  5090 + 128 GB DDR5 box adaptive placement ran at half the speed of static (7.8 vs 15.2 tok/s), and on 2x3090 forcing
  the x4 GPU adaptive took prose decode 29.1 -> 22.0 tok/s because GPU1's 23 GB of copies pushed ~2,200 cold experts
  out of the arena. dsx now keeps an aux GPU fixed whenever its copies would leave more than 5% of expert bytes in the
  file.
- Do not swap over a slow (x4) link: copies contend with per-layer activations.
- Keep a speculative draft layer's experts entirely on GPU (qfnx); a CPU cold miss in the draft blocks the step.
- GPU0's VRAM ends up nearly full (qfnx: 24,132 of 24,576 MiB), so expert swaps compete with activations and any
  later allocation (a vision tower, a bigger prefill chunk) must be reserved in the plan.
- A ranking from a separate calibration server (`DSX_LOG_ROUTES` -> `rank_from_routes.py`) is one more workflow to
  run per workload; dsx's automatic tiering replaced it in practice by learning the counts online and persisting them.
- Ranking pitfalls from the dsx docs: do not reuse expert IDs across unrelated models; a route-logging run is not a
  perf run; experts never seen in calibration stay at count zero and land last.
- Moving an expert between devices changes floating-point summation order, so a placement change can change outputs
  at routing near-ties even though routing itself is untouched.
- Do not move experts off a GPU to "balance" when the GPU-resident path is faster per byte than the CPU path; measure
  first.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sybil-solutions/dsv41-flash-offload](<https://github.com/0xSero/dsv41-flash-offload>)
- [Indras-Mirror/Xolotl](<https://github.com/indras-mirror/xolotl>) — [Citation 1](<https://github.com/Indras-Mirror/Strata-DSV4.1>), [Citation 2](<https://github.com/Indras-Mirror/Xolotl>)
- [JustVugg/colibri](<https://github.com/JustVugg/colibri>)
- [Neroued/ninfer](<https://github.com/Neroued/ninfer>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/eplb/policy.py>)
- [efeslab/fiddler](<https://github.com/efeslab/fiddler>)
- [\[Draft\] Deepseek V4.1 Flash support (7-8 tok/sec on a single 3090)](<https://github.com/ikawrakow/ik_llama.cpp/pull/2449>)
- [model : add DeepSeek-V4.1 (deepseek41)](<https://github.com/ikawrakow/ik_llama.cpp/pull/2455>)
- [incoai/splash](<https://github.com/incoai/splash>)
- [Support for Deepseek V4.1 Flash](<https://github.com/kvcache-ai/ktransformers/issues/2213>)
- [vincalkr/Almond](<https://github.com/vincalkr/Strata-DSV4.1>)
- [Post by @k375u](<https://x.com/k375u/status/2123778158914949446>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<./nvme-expert-tier-batched-reads-prefetch.md>)
- [Bytes-per-token roofline model of decode speed](<../methodology/roofline-bytes-per-token-decode-model.md>)
- [Whole-layer expert offload via llama.cpp tensor overrides](<./llama-cpp-tensor-override-expert-offload.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<./hugepage-pinned-host-arena.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<../multi-gpu/slow-pcie-slot-second-gpu-options.md>)
- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Low-RAM expert modes: mmap, resident complement, ranked RAM budget](<./low-ram-expert-modes-resident-complement.md>)
- [Offline expert placement estimate test from real routing ranks](<../methodology/offline-expert-placement-estimate-test.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)

<!-- END GENERATED REFERENCES -->
