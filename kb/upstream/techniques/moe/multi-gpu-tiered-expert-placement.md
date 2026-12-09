---
id: multi-gpu-tiered-expert-placement
name: Asymmetric multi-GPU tiered expert placement
category: moe
secondary_categories:
  - multi-gpu
  - offload-memory
  - cpu-kernels
summary: "Split a large MoE's routed experts across tiers chosen by measured host-link speed: a
  fixed hottest set on any slow-link GPU, an adaptive swapping cache on fast-link GPUs, every other
  expert in a pinned RAM arena computed by the CPU, and the file only as overflow, with each expert
  computed by exactly one device per token and no expert cached on two GPUs."
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 chipset slot (the test machine)"
  - i7-12700K AVX-VNNI
  - 128 GB DDR4-3200
  - dual RTX 3090 on PCIe 3.0 x16 (i9-10900X X299)
  - RTX 3090 + CMP 170HX
  - any multi-GPU CUDA box (up to 6 GPUs in dsx)
hardware_features:
  - measured host-to-device bandwidth per GPU
  - asymmetric PCIe links
  - pinned host memory (RAM arena)
  - mapped write-combined host memory flags (cuStreamWaitValue32)
  - side-stream expert copies
  - AVX-VNNI vpdpbusd CPU experts
model_features:
  - MoE 384 routed + 1 shared per layer, top-6, 40 layers (DeepSeek-V4.1-Flash)
  - MoE 512 routed, top-10, 48 layers + MTP (Qwen3.8-Flash-Next)
  - MoE top-8 of 256 + shared expert (Qwen4-35B-A3B)
  - strong routing skew (a minority of experts takes most picks)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - Qwen4-35B-A3B
bottleneck: PCIe
related:
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - mtp-head-expert-placement
  - miss-burst-adaptive-swap-budget
  - overlapped-expert-cache-swap-timing
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - prefill-expert-streaming-across-multiple-host-links
  - cpu-gpu-split-of-ram-resident-experts
  - moe-expert-split-across-gpus
  - pipeline-parallel-layer-split
  - expert-deferral-one-layer-late
  - dual-3090-hybrid-moe-deployment-recipe
  - offline-expert-placement-estimate-test
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "Automatic roles speed-neutral vs hand placement on the test machine (27.24-27.27 old vs
      27.03-27.19 tok/s new, same 3,199 swaps); dual-x16 box with GPU1 adaptive and arena 135 GB:
      decode 25.8 -> 28.8 tok/s, prefill +14% / +23%"
  - project: dsx
    status: rejected
    date: 2026-10-20
    result: "Forcing the x4 GPU to swap: prose 29.1 -> 22.0 tok/s, 3K agent prompt 28.8 -> 31.0 tok/s;
      another run 20.46 tok/s (-25%)"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: 95.2% of expert picks from VRAM (GPU1 66.9%, GPU0 28.3%, CPU 4.8%); engine decode 142.95
      tok/s, README median decode 133.88 tok/s vs Strata IQ3_S 82.97 on the same the test machine
      box
  - project: q4x
    status: default
    date: 2026-12-03
    result: "2x 3090, ctx 4096, int8 KV: expert-split prefill512 626.3 tok/s vs PP2 560.7, M=1 decode
      102.4 vs PP2 110.3, DFlash2 114.8 vs 122.4"
  - project: other:strata
    status: opt-in
    date: ""
    result: About 1,900-2,000 duplicate expert slots across helper and primary GPU removed; rotation
      costs about 1.4 GiB more pinned RAM
  - project: other:xolotl
    status: planned
    date: 2026-10-19
    result: Xolotl's between-turn NVMe-to-arena swap plan cut NVMe reads per turn 21-30% (8.48 -> 7.60 s
      per small turn), as reported by Xolotl
lineage:
  origin: "The dsx layout (slow-link GPU fixed, fast GPU adaptive, CPU on a RAM arena) is original to
    dsx: automatic role assignment from measured link speed was the project's request on 2026-10-20.
    The three-tier VRAM/RAM/SSD expert residency idea was already present in Strata (Niko1221) and
    Xolotl (Indras-Mirror), which the project team ran and read before dsx; qfnx and q4x copied the
    dsx design."
  credit:
    - the project team (dsx)
    - Niko1221 / @coldniko (Strata)
    - Indras-Mirror (Xolotl)
    - jesdga95 (Basalt elastic expert residency)
    - alesha-pro (Strata Flash-Next 4x3090 recipe hit-rate data)
    - qfnx and q4x agent swarms
  confidence: high
  source_urls:
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/jesdga95/basalt
    - https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/docs/xolotl/HOW_IT_WORKS.md
---

## What it does

A consumer box with two 24 GB GPUs and 128 GB of RAM cannot hold a 100-150 GB MoE in VRAM, and its GPUs are rarely
equal: on the project's the test machine desktop GPU0 sits on a PCIe 4.0 x16 slot (about 13.4 GB/s measured host-to-device) and GPU1 on a
PCIe 3.0 x4 chipset slot (about 3.3 GB/s). Routing is skewed, so a minority of experts takes most picks. The
technique places experts in tiers by how hot they are and by how fast each device can be fed:

1. **Fixed store on any slow-link GPU.** The hottest experts, chosen once at startup, never swapped.
2. **Adaptive cache on fast-link GPUs.** Seeded with the next-hottest experts, then swaps a few experts per token
   toward what the current conversation uses.
3. **RAM arena.** Pinned host memory holding every expert not on a fixed GPU (including backing copies of everything
   an adaptive cache may evict). The CPU computes arena experts that no GPU holds; the arena is also the copy source
   for swaps.
4. **File.** Whatever does not fit, read from disk. Budgets are sized to keep this empty.

Per layer, every device computes its own picks at the same time and the main GPU sums the partial results. The rule
that makes it correct is that each routed expert of each token is computed by exactly one device.

## How it works

### Roles from measured links (dsx)

dsx (`nvidia/src/gpumodel.rs`, commit `[revision omitted]`) times a 1-second pinned host-to-device copy to every visible GPU at
startup (`DSX_GPUS=0,2` restricts which). Device properties do not reveal a chipset x4 slot; the measurement does.

- The best-linked GPU becomes the **main GPU**. Links within 15% count as ties, broken by more free memory. It holds
  the dense weights, KV cache, indexer keys, prefill buffers and its own adaptive expert cache.
- Every other GPU (up to five) is an **expert store** with its own flag and result slot in the shared mapped-memory
  handoff buffer; a combine kernel sums all partials.
- An expert GPU whose link is at least half the main GPU's is **adaptive**: it swaps like the main cache and takes a
  share of prefill's expert stream. If making it adaptive would leave more than 5% of expert bytes in the file
  (adaptive residents need arena backing copies), it stays fixed but still streams.
- A slower GPU keeps a **fixed** set and only receives activations.
- Fixed GPUs take the hottest experts first, spread evenly across them so they share decode work; adaptive GPUs take
  the next; the arena takes the rest in rank order until `--arena-gb` is full.
- `--main-gb` / `--aux-gb` (aliases `--gpu0-gb` / `--gpu1-gb`) set expert GB per GPU; negative values mean free VRAM
  minus that much (defaults -1.5 for main, -1.0 for others). `DSX_AUX_ADAPTIVE=1/0` and `DSX_AUX_STREAM=1/0` override
  the link heuristics.

The recorded T16 v1 serving placement on the test machine (Oct 23, 128K context, 110 GB arena) was: main GPU 1,239 experts
(10.5 GB) adaptive, x4 GPU 2,757 (23.3 GB) fixed with no arena backing, RAM arena 12,603 (107.8 GB), file 0. Unique
count 2,757 + 12,603 = 15,360 = 40 layers x 384.

### Per-layer data flow

After attention and the router, the main GPU writes the expert input and the selected expert ids once into pinned,
mapped host memory. The slow GPU's stream sleeps on a flag there (`cuStreamWaitValue32`) and starts its experts as
soon as the flag rises; the CPU worker spins on the same flag. Each side writes one summed partial into its own slot.
The main GPU computes its cached experts and the shared expert meanwhile, then waits on every flag and adds the sums.
No GPU-to-GPU copy and no host sync happen mid-token (see [lock-free-cross-gpu-handoff-mapped-host-wait-value](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)).

### Adaptive cache swaps

After each token an adaptive GPU commits finished copies and starts up to `DSX_ADAPT` new ones (default 8): experts
with the highest decayed usage (x0.97 per token, seeded from the ranking) replace clearly colder residents of the same
quant type, copied from the arena on a side stream. A victim leaves the device's owner table before its slot is
overwritten (the CPU computes it from the next token); a new expert enters the table only after its copy completes.
The details are in [adaptive-gpu-expert-cache](<./adaptive-gpu-expert-cache.md>).

### qfnx: the same plan for Qwen3.8-Flash-Next (177B)

qfnx (`crates/qfnx-core/src/placement.rs`, `[revision omitted]`) fills tiers by actual record byte size from calibration router
counts (`calib/expert-rank.json`: 48 x 512 counts over 28,932 tokens). On the test machine: GPU1 fixed store 9,206 hottest
experts (22.0 GiB), GPU0 adaptive cache about 6,065-6,085 (14.5 GiB), RAM arena about 37 GiB (everything not on GPU1,
including GPU0 backing copies) inside a 125 GiB RAM budget that also holds the 50.7 GiB PLE table and a 14 GiB
reserve; file tier empty. GPU0 routes top-10 of 512 and consults a device owner table (expert -> GPU0 slot / GPU1 /
CPU); GPU1, the CPU (AVX-VNNI from the pinned arena) and GPU0 run their picks concurrently and GPU0 merges. The owner
table is updated incrementally on GPU0, and swap planning overlaps the running step. MTP experts are placed as a 49th
layer kept off GPU1 ([mtp-head-expert-placement](<./mtp-head-expert-placement.md>)).

### q4x: traffic-balanced expert split for a model that nearly fits

Qwen4-35B-A3B's 24.5 GB quant does not fit one 3090 with long context. q4x's `--topology expert-split` keeps all
dense and attention work on GPU0 and splits routed experts across both GPUs by calibrated traffic (65,536 calibration
tokens; per-expert hits skewed up to 32,333 of 65,536) with a greedy partition targeting 50/50 of picks, not of expert
count. Per layer GPU0 routes, publishes the top-8 picks and x to mapped memory (ROUTE flag), GPU1 computes its picks
and returns partials, GPU0 combines. This is the two-GPU, no-RAM-tier end of the same idea.

### Disjoint caches (Strata)

When two GPUs both run adaptive caches, nothing stops them from caching the same hot expert. Strata found about
1,900-2,000 duplicate slots during sustained requests and added `STRATA_DISJOINT_ADAPT=1`: each promotion candidate is
checked live against the helper GPU's cache (`RemoteExperts::holds`) and skipped if the helper holds it. Its companion
`STRATA_EXCHANGE_ROTATE=1` hands buffer ownership over on a RAM-to-GPU exchange instead of copying the evicted blob
back, at about 1.4 GiB more pinned RAM. dsx gets disjointness by construction: every expert has one owner in the
table, and tiering exchanges remove an expert from both tables before either copy ([online-learned-expert-tiering](<./online-learned-expert-tiering.md>)).

## Why it fits the hardware and the model

The tier boundaries follow three measured limits on the test machine: 3.3 GB/s into GPU1, about 13 GB/s into GPU0, and 36-42 GB/s
of DDR4 bandwidth that the CPU experts and every swap copy share. A slow-link GPU is still very fast at computing the
experts it already holds, and receives only about 1.6 MB of activations per token in total, so it is ideal for a
static hot set. A fast-link GPU can afford to swap. The CPU handles the long tail, which is small in picks because
routing is skewed: in alesha-pro's Strata Flash-Next recipe about 24% of experts in VRAM gave 74-79% hits and about 53%
gave 92-95%.

It pays when total expert bytes exceed VRAM and routing is skewed. On a box where all GPUs have equal fast links,
the heuristics make every GPU adaptive (dsx's dual-x16 result below). Where the model fits in VRAM, a plain split
(q4x) or pipeline parallelism may be better; see the q4x numbers.

## Results

| Project | Conditions | Result |
|---|---|---|
| dsx | the test machine, automatic roles vs hand placement | 27.24-27.27 tok/s old vs 27.03-27.19 new, same 3,199 swaps (speed-neutral) |
| dsx | dual RTX 3090 both on PCIe 3.0 x16, GPU1 fixed, arena 110 GB | prefill 441 / 273 tok/s, decode 25.8 tok/s |
| dsx | same box, GPU1 adaptive, prefill over both links, arena 135 GB | prefill 503 (+14%) / 335 (+23%) tok/s, decode 28.8 tok/s (+11%); CPU share of picks 24-26% -> lower |
| dsx (rejected) | the test machine, `DSX_AUX_ADAPTIVE=1` forces the x4 GPU to swap | prose 29.1 -> 22.0 tok/s; 3K agent prompt 28.8 -> 31.0; another run 20.46 tok/s (-25%) |
| qfnx | the test machine live, v2/v3 | 95.2% of picks from VRAM (GPU1 66.9%, GPU0 28.3%, CPU 4.8%); startup estimate was GPU1 81.9% / GPU0 13.1% / CPU 5.0% |
| qfnx | the test machine, 21-request live suite | engine decode 142.95 tok/s; README median 133.88 tok/s (max 148.07) vs Strata IQ3_S 82.97 |
| qfnx | the test machine, default swaps per step lowered 8 -> 2 | cold CPU experts 2.5x: T=1 0.51 -> 1.35 per layer, CPU wait 0.88 -> 2.64 ms; T=5 1.40 -> 3.56 per layer; default restored to 8 |
| q4x | the test machine, qwen4-best, ctx 4096, int8 KV; single GPU | 22.85 GB, prefill512 523.1 tok/s, M=1 99.5 tok/s, DFlash2 OOM |
| q4x | same, PP2 | 11.45 / 11.40 GB, prefill 560.7, M=1 110.3, DFlash2-Q8 122.4 tok/s (3.12 tokens/step, 25.5 ms/step) |
| q4x | same, expert-split | 12.39 / 10.46 GB, prefill512 626.3, prefill4096 519.8, M=1 102.4, DFlash2 114.8 (2.91 tokens/step, 25.3 ms), up to 128.8 at 3.50 tokens/step |
| Strata | 2 GPUs, disjoint caches | about 1,900-2,000 duplicate slots eliminated |
| dsx | the test machine T16 v1, correctness window 2026-10-24: GPU1 expert store shrunk 23.3 -> 19.0 -> 17.0 GB (2,757 -> 2,243 -> 2,004 experts, the rest in pinned RAM), same 128 IDs, static placement, rank-3 deferral | ordinary decode 34.41 -> 32.98 -> 32.35 tok/s; CPU pick share 38.8% -> 42.3% -> 44.0%; full-vocabulary KL drift from the full-capacity reference 0.0070 / 0.0077 (CPU and GPU experts round differently) |
| dsx | same window, 64-token traced decode | GPU1 link carried 1,640,320 bytes per output token (largest single transfer 20,480 bytes: ids, routing weights, activations, results), GPU1 kernels busy 3.189 ms per token vs GPU0 16.111 ms |

q4x shows the tradeoff when the model nearly fits: expert-split wins prefill and balances VRAM, PP2 wins single-stream
and speculative decode.

## Tradeoffs and pitfalls

- **Why the x4 GPU stays fixed has two explanations.** `docs/placement.md` and qfnx's `placement.rs` header say swap
  copies over x4 compete with the activations that GPU needs every layer. `FINDINGS.md` section 9 measured the cause
  as RAM capacity: evictable experts need RAM copies, and GPU1's 23 GB of them push about 2,200 cold experts out of the
  arena onto disk. A DSX Dev 3 session on 2026-10-21 first gave the PCIe explanation and then corrected it. Both
  argue for a fixed set; re-test on a box with more RAM before assuming either.
- **Arena sizing.** Adaptive residents must also live in the arena, so resident counts cannot be added across tiers.
  On the dual-x16 box, `--arena-gb 110` left 3,531 experts in the file and both prefill and decode lost; 135 fixed it.
- **Every swap byte is a DRAM read.** On 42.4 GB/s DDR4, GPU0 swap copies compete with CPU experts. Moving a cold
  expert (2.44 MB, about 200 us at 12 GB/s) costs more than the CPU computing it (about 113 us at T=5), so swaps pay
  only for experts that will be reused.
- **Device changes nudge quality.** CPU and GPU kernels quantize activations to int8 differently and sum in a
  different order, so changing which device computes an expert moves KL slightly (dsx: 0.3959 with GPU0 swapping vs
  0.3968 without; 0.3968 -> 0.402 between CPU and GPU activation rounding). Golden-output comparisons across
  placements need a tolerance.
- **Balance by traffic, not count.** q4x's first split left a 62% imbalance; placement imbalance shows directly as
  wait time on the main GPU.
- **Synthetic tests hide cold-cache behaviour.** qfnx's synthetic local models seeded the cache from the same rank
  file their routing followed, so they never missed. Test with real routing.
- **Swap bugs.** qfnx's planner once planned an in-flight expert into a second slot (duplicate-plan bug); early qfnx
  runs did 71,372 swaps per 12k tokens before the budget was tuned.
- **Static hot set cannot follow topic shifts.** That is what [online-learned-expert-tiering](<./online-learned-expert-tiering.md>) addresses.
- **Testing.** Only two GPUs were testable locally, so dsx's N-GPU paths (up to 6) are exercised mostly by logic, not
  by benchmarks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Indras-Mirror/Xolotl](<https://github.com/indras-mirror/xolotl>) — [Citation 1](<https://github.com/Indras-Mirror/Xolotl>), [Citation 2](<https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/docs/xolotl/HOW_IT_WORKS.md>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [MTP-layer expert placement](<./mtp-head-expert-placement.md>)
- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Overlapping expert-cache swaps with the decode step](<./overlapped-expert-cache-swap-timing.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<./moe-expert-split-across-gpus.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache, drafting, mmap PLE table)](<../model-specific/dual-3090-hybrid-moe-deployment-recipe.md>)
- [Offline expert placement estimate test from real routing ranks](<../methodology/offline-expert-placement-estimate-test.md>)

<!-- END GENERATED REFERENCES -->
