---
id: pipeline-parallel-layer-split
name: Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)
category: multi-gpu
secondary_categories:
  - moe
  - speculative
  - methodology
summary: Give each GPU a contiguous block of layers and pass only the hidden state (plus any
  draft-model tap states, or a pipelined next verify window) across the link once per GPU boundary;
  on the project's no-P2P 2x RTX 3090 box it wins pure M=1 decode (q4x 110.3 vs 102.4 tok/s, later
  136.7 vs 127.7), while splitting each layer's experts across both GPUs wins speculative verify and
  prefill because many unique experts are active, so measure all topologies instead of guessing.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via chipset, no P2P/NVLink"
  - 3x Tesla V100-16GB
  - RTX 5080 + RTX 3090
  - 2x-4x RTX 3090
  - various AMD/Intel pairs (Strata)
hardware_features:
  - mapped write-combined host memory handoff
  - cuStreamWaitValue32 / cuStreamWriteValue32
  - aggregate HBM bandwidth of two GPUs
model_features:
  - MoE top-8 of 256 routed experts
  - DFlash2 draft taps from target layers 19/23/27/31/35
  - Gated DeltaNet recurrent state per layer
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - moe-expert-split-across-gpus
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - unique-expert-dedup-token-grouping
  - tensor-parallel-tp2-over-pcie
  - dual-gpu-per-token-bubble-scheduling
  - multi-gpu-topology-porting-map
  - dflash-block-diffusion-drafter
  - slow-pcie-slot-second-gpu-options
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-03
    result: "qwen4-best int8 KV, 2x RTX 3090: M=1 decode pp2 110.3 vs expert-split 102.4 tok/s; prefill
      560.7 vs 626.3 tok/s; DFlash2 122.4 vs 114.8-128.8 tok/s. After v0.1.0 kernels: M=1 pp2 136.7
      vs expert-split 127.7 tok/s. Expert-split stays default"
  - project: other:strata
    status: default
    date: unknown
    result: "2x RTX 3090 x16+x4: K=31 114-119 tok/s decode, K=27 130-136; 2x 2080 Ti on an AVX2 Xeon:
      decode 35.2 -> 51.0 tok/s with a plain split; alesha-pro 4x3090: second card +31-38% decode,
      cards 3-4 add only prefill, expert-helper cards -25-30%"
lineage:
  origin: Pipeline (layer) parallelism is a long-standing general technique (GPipe/Megatron-style
    layer partitioning). The q4x PP2 mode and the M=1 vs verify topology analysis are original to
    the project's q4x sessions; Strata (Niko1221) had shipped a layer-split multi-GPU mode with
    pipelined speculative verify windows before q4x, and q4x studied Strata's 3x V100 layer split
    when comparing prefill.
  credit:
    - the project team (asked whether a single x16 GPU would be faster, q4x step 273)
    - q4x agent swarm (cuda-kernels agent built PP2)
    - Niko1221 / @coldniko and Strata contributors
    - alesha-pro (4x3090 Strata measurements)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
---

## What it does

With two GPUs and a model that fits across them, there are three basic placements:

- **Single GPU**: everything on the fast card.
- **Pipeline split (PP2)**: GPU0 runs layers 0..k, GPU1 runs layers k..L. Only the residual stream crosses the link,
  once per forward per boundary.
- **Expert split**: both GPUs take part in every MoE layer; GPU0 holds the dense backbone and half the experts, GPU1
  the other half, and they exchange activations and partial sums every layer.

PP2 crosses the link the fewest times. At batch 1 the two GPUs take turns, so it buys capacity, not parallelism.
Expert split crosses the link twice per layer, but both GPUs' HBM serves the experts at once. Which one wins depends on
how many unique experts a forward touches, and that changes between plain decode, speculative verify and prefill.

## How it works

**q4x PP2.** `Topology::Pp2` in `crates/q4x-cuda/src/handoff.rs` (selected by `--topology pp2` or `Q4X_TOPOLOGY=pp2`):
GPU0 runs layers `0..split`, GPU1 `split..40` of Qwen4-35B-A3B. The handoff reuses the same mapped write-combined
host buffer as the expert split, with its own monotonic sequence counter (`seq_pp`, flags `PP_FWD`/`PP_BACK`) and
`cuStreamWaitValue32`/`cuStreamWriteValue32` (see [lock-free-cross-gpu-handoff-mapped-host-wait-value](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)). The measured
hop is 24.2 us at 4 KB (M=1) and 37.5 us at 32 KB (M=8). `pp_split_layer` sets the cut. The DFlash2 drafter reads
hidden states from target layers 19, 23, 27, 31 and 35, which straddle the cut, so the tap states are forwarded
across the link along with the residual and the drafter sees all five; the ARCHITECTURE doc's final layout is layers 0-19 on GPU0 and 20-39 on GPU1. Router logits are not
computed in advance for GPU1's layers (`model.rs:7784`).

**Why the answer differs by phase (q4x analysis).** At M=1 only 8 experts per layer run, about 20 us of work, so the
expert split's 40 layers x 2 hops per token cost more than they save. At M=5..8 in speculative verify, the birthday
problem predicts ~38-57 unique experts per layer out of 256 (later measured at 17-22 after deduplication for real
drafts), and splitting those across both GPUs' HBM nearly doubles the bandwidth serving them (~1,600 GB/s
aggregate). Prefill touches nearly all experts, so the same logic applies more strongly. The analysis was then
checked by building all three topologies and running them live.

**Strata's layer split.** Strata splits layers across cards (`--layer-split auto` or a first-layer list like `18` or
`16,32`; on the test 2x3090 a split at 0-22 / 23-47 for Qwen3.8-Flash-Next). Options worth copying:

- `STRATA_STAGE_TRIM` (default on): each card loads only its own layers' dense weights, and the freed VRAM goes to the
  expert cache.
- `STRATA_SPLIT_OVERLAP=1`: the handoff carries a ready flag, so the next stage's CUDA graph is launched while the
  earlier stage still runs and waits on the flag on its GPU. One stream sync and one graph launch per window leave
  the critical path. The wait is bounded by `STRATA_SPLIT_WAIT_MS` (default 30000).
- `--pipeline-windows 2`: the first card starts the next speculative verify window while the last card still
  verifies this one, guessing that this window is accepted whole and that the bonus token is the one the draft layer
  predicts. If the guess fails, the first card restores its state (two copies of its recurrent state, ~3 MiB per GDN
  layer) and rebuilds from the real tokens. Cost: a second verify window per card and 160 MiB less expert cache per
  card. Default on for AMD RDNA4 and two Intel Arc B-series cards; opt-in on NVIDIA.

**Prefill crossings.** In prefill, a contiguous split crosses PCIe once per GPU boundary per chunk. Strata's 3x V100
setup (12/14/14 layers) crosses twice per forward for a 4,096-token chunk, where q4x's expert split paid a round trip
per layer per chunk. q4x answered by making prefill chunks larger (cutting round trips from 640 to 80) rather than
switching to PP for prefill.

## Why it fits the hardware and the model

the project's the test machine box has no P2P: GPU1 sits on PCIe 3.0 x4 through the chipset (~3.3 GB/s), and every crossing is a
host-staged hop of tens of microseconds. PP2 minimises the number of crossings, which matters most when the work per
layer is small (A3B MoE at M=1). Expert split pays per layer, which only works when each layer's expert work is large
enough to hide the hop. A model with a draft that taps target hidden states (DFlash2) adds tap forwarding to PP; a
model whose experts are too big for one card forces a split of some kind.

Strata's documentation adds a further case: when the CPU expert pool is the bottleneck (experts that do not fit in
VRAM are computed on the CPU), a layer split onto a second identical card pays most, because it moves expert work off
the CPU, not because of link traffic.

## Results

q4x, Qwen4-35B-A3B `qwen4-best.q4x`, int8 KV, 2x RTX 3090 (the test machine):

| Topology | Prefill 512 | Prefill 4096 | M=1 decode | DFlash2 |
|---|---|---|---|---|
| expert-split | 626.3 tok/s | 519.8 tok/s | 102.4 tok/s | 114.8-128.8 tok/s |
| pp2 | 560.7 tok/s | - | 110.3 tok/s | 122.4 tok/s (avg 3.12 accepted, 25.5 ms/step) |
| single | 523.1 tok/s | OOM | 99.5 tok/s | OOM |

PP2 used 11.45 / 11.40 GB on the two GPUs. With Profile A Q8 weights, M=1 was 110.7 (pp2) vs 103.4 (expert-split).
After the v0.1.0 kernels, raw M=1 decode (`--spec none`) was 136.7 tok/s (7.31 ms/token) for pp2 against 127.7 tok/s
(7.83 ms) for expert-split at a 0.48 split, but expert-split prefill reached 1,968-3,244 tok/s against pp2's
1,483 / 1,736 tok/s at 512 / 2048. Since the server always runs speculative decoding, expert-split stayed the default
and PP2 stayed as an A/B mode. Single GPU fits the weights (22.21 GiB without MTP) but leaves ~1 GiB for KV.

Strata (third-party, from its MULTI_GPU.md):

| Setup | Result |
|---|---|
| 2x RTX 3090, x16 + x4 | K=31: 114-119 tok/s decode; K=27: 130-136 |
| RTX 5080 + RTX 3090, Coder model, 32K | best split K=26: 16K prompt 2,039 tok/s, decode 84 / 110 (story / code) vs 5080 alone 1,726-2,017 and 83-87 / 88-105; a third card (2080 Ti) slowed decode to 68 / 90 |
| 2x RTX 2080 Ti 22 GB, Xeon E5-2696 v4 (AVX2) | decode 35.2 -> 51.0 tok/s, 11.6K prompt 672 -> 908 tok/s; window 70.06 -> 37.96 ms, mostly the CPU pool falling 9.52 -> 0.79 ms |
| 2x RTX A4000 made unequal, `auto` rule | prompt 945 -> 1,441 tok/s, decode 50.2 -> 65.9 |
| `STRATA_SPLIT_OVERLAP=1`, 2x RX 7900 XTX | code decode 53 -> 70.1 tok/s; on 2x A4000 within noise |
| 3x V100-16GB, Qwen4-35B Q4_K_M, 12/14/14 | prefill 2,550-2,626 tok/s at 4K, 6,327 tok/s at 94K |
| alesha-pro, 4x RTX 3090 | second card +31-38% decode; cards 3-4 add only prefill; using extra cards as expert helpers instead was 25-30% slower (engine 0.1.40) |

## Tradeoffs and pitfalls

- **GPUs idle alternately at M=1.** PP2's win comes from fewer crossings, not from parallel work. Its prefill is slower
  than expert split's.
- **Pick the cut by measurement.** q4x's `pp_split_layer = 18` hit a cuBLAS OOM on GPU1 and moved to 20. Strata's hand
  sweep on a 4060 Ti + 3060 found prompt rates 582 / 693 / 762 / 802 / 803 tok/s for K = 12 / 18 / 24 / 28 / 32, while
  its old rule chose K = 3 (452 tok/s).
- **Size the exchange buffers for prefill.** q4x's `OFF_PP_STREAMS` region was sized for `MAX_EXCHANGE_TOKENS = 16`
  and overflowed when `PREFILL_CHUNK = 64` went through it; `MAX_PP_TOKENS` (2048) now sizes prefill handoffs.
- **Draft taps must cross too.** With DFlash2, every tap layer on the far side of the cut adds bytes to the handoff.
- **More cards can be slower.** A weak third card made Strata's 5080 + 3090 pair slower; Strata's auto mode prints a
  `FEWER CARDS` line when its cost model predicts that dropping a card is faster.
- **Pipelined verify windows are speculation on speculation.** They need state snapshots for rollback and are switched
  off beside batching, helper caches and repetition penalties.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)

## Related techniques

- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<./dual-gpu-per-token-bubble-scheduling.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<../methodology/multi-gpu-topology-porting-map.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)

<!-- END GENERATED REFERENCES -->
