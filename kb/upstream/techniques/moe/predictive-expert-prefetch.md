---
id: predictive-expert-prefetch
name: Predictive expert prefetch (next-layer pregate, next-token pattern tables)
category: moe
secondary_categories:
  - offload-memory
  - cpu-kernels
  - speculative
summary: Guess which offloaded experts a layer will pick before it runs, by applying layer L+1's
  router to layer L's input (pre-gating) or by a next-token co-occurrence table, then copy the
  guessed experts into GPU slots or pull them into CPU caches; dsx measured good prediction (66-71%
  of CPU picks in a top-8) but every prefetch variant made decode slower on a DRAM-bound host, while
  Strata's CPU-cache variant gained about 6% on a different box.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine (GPU0 PCIe 4.0 x16, GPU1 x4)
  - i7-12700K (25 MB L3)
  - 128 GB DDR4-3200
  - RTX 3090 at PCIe 4.0 x8 + Ryzen 9 5950X (Strata)
  - RTX 3060 / Tesla P100 / RTX 5070 (Strata)
hardware_features:
  - PCIe host-to-device copies
  - zero-copy SM loads from mapped pinned host memory
  - CPU L3 cache
  - DDR4 bandwidth shared by CPU and DMA
model_features:
  - MoE top-6 of 384 routed experts + 1 shared expert
  - 40 layers
  - expert width 2304
  - hidden 5120 (DeepSeek-V4.1-Flash)
  - residual stream changes slowly between layers so the next router is predictable
  - top-10 routing (Qwen3.8-Flash-Next)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - GLM-5.3-Flash (Maya/Strata GLM path)
bottleneck: host RAM
related:
  - expert-deferral-one-layer-late
  - dram-contention-ceiling-host-expert-streaming
  - predict-confirm-kill-lever-budget
  - pcie-streaming-of-missed-experts-to-gpu
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - tiered-expert-placement-vram-ram-nvme
  - ds4-vram-lru-expert-streaming
  - nvme-expert-tier-batched-reads-prefetch
  - router-bias-toward-resident-experts
  - cpu-gpu-split-of-ram-resident-experts
projects:
  - project: dsx
    status: experimental
    date: 2026-10-23
    result: DSX_PREGATE=1 finds 71% of the CPU's picks in a predicted top-8 (66.4% in the T16 dump);
      DSX_PREGATE=2 only 52-55%; kept as a diagnostic
  - project: dsx
    status: rejected
    date: 2026-10-20
    result: decode 29.3 / 27.4 / 25.1 tok/s with 1 / 2 / 3 prefetched experts per layer vs ~29.9
      without, 2x3090 + i7-12700K
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: caught 35-54% of CPU picks but decode 33.1 -> 25.3 (m=1) / 22.2 (m=2) tok/s; with
      --defer-rank 3 37.4 -> 28.3 / 20.7 tok/s; 400 tokens after a 3K prompt on the test machine,
      one run per setting (bench/results/2026-10-22-102/pf102.out, docs/budget-102.md section 4 at
      60e9870; PL-22 in the playbook PR)
  - project: dsx
    status: rejected
    date: 2026-11-24
    result: top-4 next-token table guessed 8% of CPU picks beyond plain repeats (12%), at 7% precision
  - project: other:project-maya
    status: default
    date: 2026-10-27
    result: predictor hit rate by rank 97/91/81/70/57/41%; Maya's own measurement found streaming loses
      on a RAM-bound CPU
  - project: other:strata
    status: opt-in
    date: unknown
    result: "RTX 3090 x8 + Ryzen 9 5950X, Qwen3.8-Flash-Next UD-Q4_K_XL: chat 66.76-67.98 -> 70.54-71.79
      tok/s (+5.8%), 142K-174K agent session +6.0%; output unchanged"
  - project: other:strata
    status: rejected
    date: unknown
    result: decode B/A 0.95 (RTX 3060, misses only), 0.91 with look-ahead; P100 0.97/1.00; RTX 5070
      0.98; 2x RTX 3090 the same
lineage:
  origin: Pre-gated MoE (Hwang et al., ISCA 2024) runs a gate one block ahead to pick the next block's
    experts and copy them CPU->GPU. Project Maya (mw00, @PeasantSmith) applies it to DeepSeek V4.1
    as DS4_AHEAD. Strata (Niko1221, @coldniko) has the CPU-cache variant STRATA_L3_PF. dsx's
    DSX_PREGATE diagnostic, its CPU-cache and GPU0 prefetch builds and the resource-budget
    post-mortem are the project's dsx team's own. The next-token pattern table came from outside
    contributor butterwecksolutions (Christian Butterweck) in the dsx tiering PR.
  credit:
    - Ranggi Hwang et al. (Pre-gated MoE)
    - mw00 / @PeasantSmith (Project Maya)
    - Niko1221 / @coldniko and Strata contributors
    - butterwecksolutions (Christian Butterweck)
    - the project team + DSX Dev 1 / Dev 4 agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2308.12066
    - https://arxiv.org/abs/2401.14361
    - https://arxiv.org/abs/2402.07033
    - https://arxiv.org/abs/2408.10284
    - https://arxiv.org/abs/2410.22134
    - https://arxiv.org/abs/2411.01433
    - https://github.com/Niko1221/Strata
    - https://github.com/PKU-SEC-Lab/AdapMoE
    - https://github.com/alesha-pro/inference-optimization-playbook/pull/1
    - https://github.com/efeslab/fiddler
    - https://github.com/mw00/project-maya
    - https://github.com/ranggihwang/Pregated_MoE
    - https://x.com/peasantsmith/status/2113269229654769862
    - https://x.com/servasyy_ai/status/2113450585198641208
---

## What it does

In an offloaded MoE engine, some routed experts live in host RAM. They are either computed by CPU threads in place
(dsx, Strata) or copied over PCIe when picked. Either way the layer waits for slow memory once the router has spoken.
Predictive prefetch tries to learn the picks early, while the GPU is still busy with attention or the previous layer,
and use the idle time to bring the guessed experts closer: into a GPU slot (so the GPU computes them instead of the
CPU) or into the CPU's last-level cache (so the CPU computes them from cache instead of DRAM).

Two predictors appear in our sources:

- **Pre-gating (next-layer router lookahead).** Apply layer L+1's router weights to a hidden state that exists one
  layer earlier. The residual stream changes little between adjacent layers, so the top-k of that early score
  overlaps a lot with the real top-k.
- **Next-token pattern table.** For each expert picked at token t, look up which experts were most often picked at
  token t+1 (co-occurrence counts from logged routing) and prefetch the top 4.

GPU0 waited ~4-9 ms per token for the CPU's RAM-bound experts on the test machine, which is the time these schemes tried to
reclaim. The prediction part works. The prefetch part is where the trouble is: on a host where the CPU expert kernels already
saturate DRAM, every prefetched byte is a DRAM read that competes with the CPU's real work, and half the guesses are
wrong. dsx built and rejected three variants on that basis. Strata's CPU-cache variant gained about 6% on a different
host, which shows the outcome depends on the machine's budget rather than on the predictor.

## How it works

### The predictor (dsx DSX_PREGATE)

`DSX_PREGATE=1` adds one router GEMV per layer: layer L+1's gate applied to layer L's expert (FFN) input, top-8 kept.
`DSX_PREGATE=2` instead applies layer L's own router to its attention input. The engine prints the share of picks in
the predicted top-6 and top-8 and the CPU's share (nvidia/src/main.rs). `DSX_PREGATE_DUMP=path` (commit [revision omitted])
writes, per decode token and layer, the predicted top-8, the 6 actual picks and where each lives (`c` = CPU, `0` =
GPU0, `1` = aux GPU, `?` = swap in flight). `bench/pregate_dump.py` turns the dump into copy budgets: for "copy the m
best predicted non-resident experts per layer", the share of CPU picks caught, the copies per token and the wasted
copies. Run that before building any prefetch.

### Variant A: prefetch into the CPU's caches (dsx, rejected 2026-10-20)

After each layer the CPU worker made one more pass over each of the next layer's 1-3 predicted CPU experts (~9 MB
each) to pull them into the 25 MB L3. The motivation was real: with the same 2 experts reused, the CPU kernels run a
6-expert call in 0.69 ms (~87 GB/s) against 1.30 ms from RAM (~48 GB/s).

Before building it, a first-principles research agent (2026-10-20) estimated that the bandwidth fits ~1.6 experts
per GPU-attention window and projected 29 -> ~32-37 tok/s; the plan also included applying a layer's own router
before its attention. The measurement below contradicted the estimate.

### Variant B: prefetch into GPU0 slots (dsx DSX_PREFETCH, rejected 2026-10-23)

1. After layer L's router, a pick kernel applies L+1's router to L's output and selects the best m predicted experts
   held only by the CPU.
2. A third GPU0 stream copies them from the mapped hugepage arena with zero-copy SM loads plus a repack kernel into a
   dedicated ring of 4 prefetch slots (~40 MB; nothing resident is evicted), during L+1's attention.
3. A take-mask in a free line of the CPU/GPU exchange block (bytes 448-512) tells the CPU worker to skip exactly the
   picks whose copy finished. A copy that lands late is ignored and the CPU computes the expert as usual, so the
   output is exact either way.

### Variant C: next-token pattern table (dsx tiering PR, measured offline, not built)

On logged picks, predict each token's CPU picks from a top-4 table of experts most often picked at the next token.

### Strata's CPU-cache variant (STRATA_L3_PF)

After each layer the CPU workers run the next layer's router on this layer's input, pick its 4 most likely experts
that are not in VRAM (`STRATA_L3_PF_TOP`, 1-16) and read them from RAM into their caches while the GPU works. Two
details differ from dsx's attempt. The next batch of real CPU work stops the reading, so the prefetch never delays a
layer. And each worker always computes the same rows of every expert (`STRATA_POOL_STATIC=1`), so it computes the
rows it read into its own cache. The routers take 120 MiB of RAM.

### Project Maya (DS4_AHEAD)

While layer L runs, Maya applies layer L+1's gate to L's FFN input and hints the guessed experts' pages in. It also
keeps decayed heat counts for placement (heat +1 per pick, x0.9 every 256 tokens, swap when heat > coldest x 1.25 + 1,
at most 8 swaps in flight), which is a separate technique (see [online-learned-expert-tiering](<./online-learned-expert-tiering.md>)). The same repo study of Maya noted an opt-in
DISK_SKIP that skips a light non-RAM expert (changes answers), a RAM tier slower than the page cache on V100 (1.4 vs
2.2-2.4 tok/s), and in the related Strata GLM engine CPU-expert deferral plus route affinity at +21-26% decode on one
V100 (#252) and LRU eviction at +5% on 3x V100. For scale, a DSX Dev 3 comparison put dsx at 36.8 tok/s on 2x3090
against Maya's 21.5 tok/s on 2x4090 with speculative drafting.

## Why it fits the hardware and the model

The predictor leans on a model property: the residual stream drifts slowly across layers, and in DeepSeek V4.1 the
hyper-connection residual makes adjacent routers' inputs similar. Maya's numbers show the top-ranked expert is the
easiest to predict (97%) and the sixth the hardest (41%).

The prefetch leans on idle resources, and on the test machine there were none to spare. The host has dual-channel DDR4 measured
at ~42.4 GB/s; the CPU experts already read at ~37 GB/s whenever the CPU runs. GPU0 has a PCIe 4.0 x16 link (~23-24.6
GB/s) and GPU1 only x4 (3.3 GB/s). With `--defer-rank 3`, GPU0's SMs during attention are the binding resource. A
prefetch therefore takes DRAM from the CPU, link time that exceeds the attention window, and SM time from attention.
It can only pay on a host where at least one of those is slack: more DRAM channels, copy engines instead of SM loads,
or a large L3 relative to the expert size (Strata's 5950X has two 32 MiB L3s and Qwen3.8-Flash-Next experts are
smaller than V4.1's ~9 MB).

## Results

| project | variant | conditions | result |
|---|---|---|---|
| dsx | DSX_PREGATE=1 / =2 (prediction only) | V4.1-Flash, 2x3090 the test machine, decode | 71% of CPU picks in predicted top-8 (=1); 52-55% (=2) |
| dsx | pregate dump, T16 IQ4_NL build | 3,000-token prompt + 500 decode tokens, no deferral, 32.53 tok/s with the dump on | CPU picks 20.6% of all (1.23 per layer); 66.4% of CPU picks in top-8; m=1 catches 36.4% with 49.5% wasted copies, m=2 53.7% with 57.7% wasted (~450 MB/token link traffic) |
| dsx | budget from FINDINGS 8d | 500 tokens | copying 1 / 2 / 3 best predicted experts per layer catches 36 / 54 / 62% of CPU picks at 35 / 61 / 78 copies per token, half or more wasted |
| dsx | A: CPU-cache prefetch | i7-12700K, decode | ~29.9 tok/s baseline -> 29.3 (1 expert), 27.4 (2), 25.1 (3); ~6.5 ms per token per prefetched expert |
| dsx | B: DSX_PREFETCH into GPU0 | 400 tokens after a 3K prompt, the test machine | no deferral 33.12 -> 25.30 (m=1) / 22.19 (m=2) tok/s; DEFER=3 37.35 -> 28.30 / 20.66; CPU busy 12.2 -> 6.3-10.4 ms/token; KL 0.2082 off vs 0.2048 at m=2 (unchanged) |
| dsx | B, playbook write-up (60e9870) | one 400-token run per setting | no deferral: served 49.4% of CPU-bound picks, CPU expert work 12.2 -> 6.3 ms/token, decode 33.12 -> 22.19 tok/s; deferral run 54.1% coverage, 37.35 -> 20.66 tok/s |
| dsx | unconditional-load prefetch inside the expert kernel | B=8 | gate/up 5.9 -> 6.4 ms; reverted |
| dsx | P-core-only thread pinning (tried in the same A/B round as A) | i7-12700K, decode | 1-2% slower; rejected |
| dsx | C: next-token table | offline, logged picks | 8% of CPU picks beyond plain repeats (12%), 7% precision; not built |
| Project Maya | DS4_AHEAD | V4.1, 2x 4090 / 3090 | hit rate by rank 97/91/81/70/57/41%; Maya's own measurement: streaming loses on a RAM-bound CPU |
| Strata | STRATA_L3_PF=1, top 4 | RTX 3090 PCIe 4.0 x8, Ryzen 9 5950X, 96 GB DDR4, Flash-Next UD-Q4_K_XL, engine 0.1.64 | 8 chat prompts x 600 tokens: 66.76 / 67.98 / 67.37 -> 70.54 / 71.58 / 71.79 tok/s (+5.8%); 34-turn agent session (142K-174K-token prompts): 63.03 / 62.10 / 60.56 -> 65.63 / 66.81 / 64.31 (+6.0%); CPU time per missed expert 74 -> 60 us; top 2 to 8 about the same; static rows alone gave nothing; output identical |
| Strata | STRATA_FS_SLOTS=4 (VRAM slots per layer for misses and predictions) | 6 interleaved pairs | decode B/A: RTX 3060 0.95 (misses only), 0.91 with look-ahead; P100 0.97 / 1.00; 16 slots on P100 0.96; RTX 5070 0.98; 2x RTX 3090 the same |

## Tradeoffs and pitfalls

- **The DRAM is shared.** A copy from the arena reads the same bytes the CPU would have read. In DSX_PREFETCH at m=1
  the CPU's share of picks fell to 0.71x but its busy time only to 0.85x, so each remaining CPU expert ran ~20% slower
  (~32% with deferral). One copy per layer adds ~35 x 8.5 = ~300 MB per token, about half wasted, to a 412-496 MB
  budget already read at ~37 GB/s.
- **The link window is too short.** 300 MB at ~23 GB/s is ~13 ms, the whole attention segment; m=2 (~520 MB)
  overflows it.
- **SM loads steal from attention.** The repack ran a ~9.4k x 3-block grid per copy and pf_copy kept 24 blocks
  resident, plus a router GEMV and ~7 launches per layer, all during attention. The token grew ~9 ms more than the
  CPU saved. Any revival needs copy engines, copies gated on prediction confidence, and a budget showing GPU0's SMs
  are not the bottleneck.
- **A CPU-side prefetch must not sit on the critical path.** dsx's L3 pass ran on the same worker that computes the
  next layer, so a wrong guess cost a full DRAM read and delayed real work. Strata stops the read when real work
  arrives and keeps row ownership static so the warmed cache is the one that computes.
- **Bandwidth microbenchmarks mislead.** On the test machine a RAM benchmark gain of +3-6 GB/s from prefetch tricks did not
  transfer to the real kernels, which already read 30-35 GB/s against a controller maximum of ~42.6 GB/s.
- **Smaller main cache.** Strata's foresight slots reserved VRAM for predicted experts; the main cache shrank, and that
  cost more than the slots returned on every card measured.
- **The estimate counted the gain and treated DRAM and SM contention as free.** That post-mortem became dsx's rule:
  build a measured per-token resource budget (DRAM, each link, SM time per stage, CPU cores) and state the predicted
  gain, the confirming measurement and the kill criterion before building (see [predict-confirm-kill-lever-budget](<../methodology/predict-confirm-kill-lever-budget.md>)).
- The literature the dsx agents read (KTransformers, Fiddler, Pre-gated MoE, MoE-Infinity, ProMoE, HOBBIT, AdapMoE)
  has no case of one-shot prefetch paying off at batch 1 with a CPU computing experts, and none of it models DRAM
  contention between CPU expert compute and PCIe copies.
- A record from a dsx sub-agent's repo study notes that a Maya PR claim of "42 -> 68.5 tok/s" (#359) was not found in
  the checkout; treat Maya's PR descriptions as unverified.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference](<https://arxiv.org/abs/2308.12066>)
- [MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](<https://arxiv.org/abs/2401.14361>)
- [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](<https://arxiv.org/abs/2402.07033>)
- [AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](<https://arxiv.org/abs/2408.10284>)
- [ProMoE: Fast MoE-based LLM Serving using Proactive Caching](<https://arxiv.org/abs/2410.22134>)
- [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](<https://arxiv.org/abs/2411.01433>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [PKU-SEC-Lab/AdapMoE](<https://github.com/PKU-SEC-Lab/AdapMoE>)
- [DeepSeek V4.1 Flash: next-layer expert prefetch slowed decode in DSX](<https://github.com/alesha-pro/inference-optimization-playbook/pull/1>)
- [efeslab/fiddler](<https://github.com/efeslab/fiddler>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [ranggihwang/Pregated_MoE](<https://github.com/ranggihwang/Pregated_MoE>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)
- [Post by @servasyy_ai](<https://x.com/servasyy_ai/status/2113450585198641208>)

## Related techniques

- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [ds4 design: GPU-only experts streamed from SSD into a VRAM LRU cache, next-layer read-ahead, network tensor parallel](<./ds4-vram-lru-expert-streaming.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<../offload-memory/nvme-expert-tier-batched-reads-prefetch.md>)
- [Router bias toward GPU-resident experts](<./router-bias-toward-resident-experts.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)

<!-- END GENERATED REFERENCES -->
