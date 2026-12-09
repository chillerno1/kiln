---
id: adaptive-gpu-expert-cache
name: Adaptive GPU expert cache over a RAM copy of all experts
category: moe
secondary_categories:
  - offload-memory
  - methodology
summary: "Treat a GPU's routed-expert slots as a cache that follows the conversation: per-expert
  usage scores decayed every token (seeded from calibration routing) pick a few same-size
  replacements per token, copied from a full pinned-RAM copy on a side stream and committed between
  tokens, with an admission margin against thrash; on these machines the hit rate is set by
  capacity, not by the eviction rule."
hardware:
  - RTX 3090 (sm_86) on PCIe 4.0 x16
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4-3200 (the test machine)
  - RTX 5090 (sm_120) + 128 GB DDR5
  - RTX 5070 / 5090 / RTX PRO 5000
  - AMD gfx11/gfx12 (Strata)
hardware_features:
  - async H2D copies on a side stream from a pinned hugepage arena
  - CUDA events for commit-on-copy
  - PCIe 4.0 x16 (~24.7 GB/s from hugepages)
model_features:
  - MoE with per-conversation expert locality
  - DeepSeek-V4.1 384 routed experts top-6 x 40 layers
  - Qwen3.8-Flash-Next 512 experts top-10 x 48 layers
  - experts in several quant types (slot sizes differ)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
bottleneck: host RAM
related:
  - miss-burst-adaptive-swap-budget
  - overlapped-expert-cache-swap-timing
  - online-learned-expert-tiering
  - multi-gpu-tiered-expert-placement
  - tiered-expert-placement-vram-ram-nvme
  - cpu-gpu-split-of-ram-resident-experts
  - hugepage-pinned-host-arena
  - predictive-expert-prefetch
  - ds4-vram-lru-expert-streaming
  - llama-cpp-tensor-override-expert-offload
  - router-bias-toward-resident-experts
  - expert-deferral-one-layer-late
  - pcie-streaming-of-missed-experts-to-gpu
  - dram-contention-ceiling-host-expert-streaming
  - low-ram-expert-modes-resident-complement
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "Picks served from VRAM: prose 15% -> 68-72% (oracle 90%), Python 43% -> 73-74% (84%), agent
      JSON 47% -> 78-79% (86%); short prose decode 26.0 -> 29.9 tok/s, 2x RTX 3090 + 128 GB DDR4,
      quality unchanged"
  - project: dsx
    status: rejected
    date: 2026-10-20
    result: "Decay 0.90-0.995 and 16 swaps/token: all within +-1 tok/s. x4-GPU swapping: agent 28.8 ->
      31.0 tok/s but prose 29.1 -> 22.0. RTX 5090 + 128 GB: adaptive 7.6 vs static 12.0 tok/s prose"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Live 21-request suite on the test machine: 5.9 swaps/token, GPU0 serves 27.3% of picks, CPU
      5.4%; 2 swaps/step regressed the real model (CPU picks 13.9% -> 19%, CPU wait at T=5 1.64 ->
      5.6-8.4 ms), default restored to 8"
  - project: other:strata
    status: default
    date: unknown
    result: "Third-party engine the project team ran on the test machine from 2026-10-03: RTX 5070 12 GB
      + Ryzen 5 7600 Q2_0 decode 87.3 tok/s at 1K context; STRATA_ADAPT_FETCH=2 on RTX PRO 5000 (16%
      of experts cached) +10.2% decode, hit rate 54-61% -> 71-78%"
lineage:
  origin: "The dsx implementation is original to the project's dsx project (designed 2026-10-18 after
    logging decode-time expert picks per text type). The general idea of an expert cache is older:
    Strata (Niko1221) shipped an adaptive VRAM tier before dsx and the project team ran it on the
    test machine; colibri (JustVugg) updates its hot set per conversation; MoE-Infinity, ProMoE,
    HOBBIT and AdapMoE were surveyed later in dsx docs/budget-102.md section 4; llama.cpp merged a
    per-expert VRAM LRU (PR #29887) and has a heat-map version with admission hysteresis (PR #26563
    / #30059). qfnx ported the dsx protocol."
  credit:
    - project contributors (dsx, 2026-10-18)
    - Niko1221 / @coldniko (Strata)
    - JustVugg (colibri)
    - "ggml-org llama.cpp contributors (PR #29887, #26563, #27861, discussion #28248)"
    - EfficientMoE (MoE-Infinity)
    - qfnx agent (port)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.01433
    - https://github.com/EfficientMoE/MoE-Infinity/
    - https://github.com/JustVugg/colibri
    - https://github.com/Niko1221/Strata
    - https://github.com/ggml-org/llama.cpp/discussions/24528
    - https://github.com/ggml-org/llama.cpp/discussions/28248
    - https://github.com/ggml-org/llama.cpp/issues/20757
    - https://github.com/ggml-org/llama.cpp/issues/29949
    - https://github.com/ggml-org/llama.cpp/pull/26563
    - https://github.com/ggml-org/llama.cpp/pull/27861
    - https://github.com/ggml-org/llama.cpp/pull/29887
---

## What it does

On a hybrid CPU/GPU MoE box, only some routed experts fit in VRAM. The rest live in a pinned RAM arena and the CPU
computes them in place. A static VRAM set, ranked once from calibration routing counts, matches the text it was
ranked on and little else. dsx logged decode-time picks for three kinds of output on DeepSeek-V4.1-Flash and found
that its agent-text ranking served only 15% of prose picks from VRAM.

The adaptive cache makes the main GPU's expert slots follow the current conversation. Every token, each expert's
usage score is updated and decayed; the few hottest experts that are not resident replace clearly colder residents
of the same byte size. The new bytes come from the expert's RAM copy over PCIe on a side stream, overlapped with the
next token, and the residency table flips only after the copy finishes, so every pick in every token is computed by
exactly one device.

## How it works

**State.** One usage score per (layer, expert), stored as f32. Each decode token multiplies every score by the decay
(0.97 in dsx and qfnx) and adds the token's picks. Scores are seeded from the calibration routing probabilities, so
the cache starts in steady state rather than cold. An owner table maps each (layer, expert) to `Gpu0(slot)`,
`Gpu1` (a fixed set on a slow-link GPU), `Cpu` (arena) or `CpuFile` (mmapped file, NVMe tier).

**Plan, once per token, after the token's sync.**

1. Candidates: CPU-owned experts that have an arena copy and are not already in flight, ranked by usage. qfnx takes
   the top `budget` with `select_nth_unstable`; dsx keeps `room * 4` candidates.
2. Victims: resident slots grouped by size class (dsx keys by the expert's `(gate type, down type)` quant pair; qfnx
   by slot byte size), coldest last. Only same-size experts can swap, so the slot is reused in place.
3. Admission margin: skip the swap unless the candidate clearly beats the coldest victim. dsx requires
   `victim_score < 0.5 * candidate_score` (`gpumodel.rs:1288`); qfnx requires `victim * 1.25 < candidate`; the
   llama.cpp heat-map PR uses 1.3x plus a minimum dwell time.
4. Start up to `DSX_ADAPT` / `QFNX_ADAPT` (default 8) swaps.

**Swap protocol.** The order matters because kernels on the main stream read the slot table.

```
begin_swap(victim, new):
    remove victim from GPU0 table            # victim is CPU-owned from the next token (it still has an arena copy)
    record event after_main on main stream   # the current token may still be queued
    side stream waits after_main
    H2D copy gate/up/down of `new` from the pinned arena into a staging buffer (side stream)
    repack staging -> slot in the GPU fast layout (side stream)   # dsx; qfnx skips this, see below
    record copy-done event
commit_ready():                              # after the next token's sync
    for each pending swap whose event is done: write `new` into the table -> GPU0-owned from the next token
adapt_flush():                               # before prefill, verify, eval: commit everything (side_sync)
```

At 8 swaps per token dsx moves ~72 MB per token (~3 ms over PCIe 4.0 x16), well hidden behind a ~30 ms token.

**Backing copies.** Any resident may be evicted at any token and must then be computed by the CPU next token, so
every expert in the adaptive store also keeps its RAM copy. On dsx the arena grew by ~6 GB to ~110 GB of 128 GB, and
the ~530-550 coldest experts were pushed to the file / page cache.

**Same layout in RAM and VRAM (qfnx).** dsx repacks each swapped expert into the GPU tile layout on the side stream.
qfnx instead wrote its T16 GPU expert kernels to run directly on the stored CPU tile-stream layout (tile index
`nb*(K/16)+kb`, column-major), deviating from QFN_SPEC's suggestion to convert to EXL3's GPU layout on upload. A swap
is then a plain memcpy with no conversion kernel or scratch; T16 GPU vs CPU reference agree to 1.4e-6 relative.

**Incremental owner-table updates (qfnx).** `AdaptiveCache::take_changes` returns the flat indices whose owner
changed since the last call, so the device mirror of the `layers x 512` owner table is patched instead of
re-uploaded before every step and draft. The idea came from Basalt (jesdga95, commits `e14d0ea` / `6a097ab`, read in qfnx's
NEO_ENGINES_RESEARCH_V2.md), which passes the few residency changes as kernel arguments to its table-put kernel. It was part of a local pass that took T=1 decode 4.07 -> 3.42 ms, draft
x4 2.30 -> 1.66 ms and verify T=5 8.08 -> 6.22 ms (RTX 5090, 16-layer synthetic model, combined with other fixes).

**Strata's variant.** Strata targets 12-24 GB GPUs running Qwen3.8-Flash-Next (10 of 512 experts per layer, 48
layers). The GPU holds the attention/DeltaNet mixers, routers, shared experts, head, MTP layer and KV; all 24,576
routed experts stay pinned in RAM, and `--expert-cache N` fills the remaining VRAM (~700 experts per GB) with a cache ranked by a shipped profile of expert pairs, personalized from `--dump-routing`
traces via `make_profile.py --reorder`. `--adapt-every N` swaps hot misses in every N decode windows;
`--adapt-async 1` moves planning to a helper thread. `STRATA_ADAPT_FETCH` admits an expert that the PCIe share
already fetched straight into the slot of the layer's least-routed resident when it beats it by a margin.
`replay_cache_policy.py` replays a routing trace through the policy offline. Its adaptive swaps are not bit-exact
run to run.

## Why it fits the hardware and the model

The cache pays only when two things hold. First, routing must have locality within a conversation, which both
DeepSeek-V4.1 and Qwen3.8 show (prose, code and agent JSON route to visibly different expert sets). Second, the link
used for swaps must be fast and otherwise idle during decode: at batch 1 the CPU computes RAM experts in place and
PCIe 4.0 x16 sits mostly unused, so a few MB of swaps per token are nearly free. On a PCIe 3.0 x4 GPU the copies are
not free and, worse, every evictable expert needs a RAM copy that displaces cold experts to disk.

It also needs RAM headroom for the backing copies. With ~90 GB usable RAM and a 32 GB GPU, those copies cost space
the box does not have.

## Results

| Project | Hardware | Setting | Result |
|---|---|---|---|
| dsx | 2x RTX 3090, i7-12700K, 128 GB DDR4-3200 | DSX_ADAPT=8, decay 0.97 vs static ranking | Prose picks from VRAM 15% -> 68-72% (oracle 90%); Python 43% -> 73-74% (84%); agent JSON 47% -> 78-79% (86%). Short prose decode 26.0 -> 29.9 tok/s on v1, quality unchanged. A later v2 quant fit ~200 more experts: agent 30.0 tok/s, one prose run 37.2 tok/s |
| dsx | same | DSX_DECAY 0.90-0.995; DSX_ADAPT=16 | All within +-1 tok/s (rejected). ~75% of picks from VRAM against an 84-90% oracle |
| dsx | same | Swapping also on GPU1 (PCIe 3.0 x4), 1-2 per token (`DSX_AUX_ADAPTIVE=1` / `DSX_ADAPT_AUX`) | 3K agent prompt 28.8 -> 31.0 tok/s, prose 29.1 -> 22.0 tok/s (across runs agent 27.8-31.0, prose 22.0-24.6): GPU1's 23 GB of backing copies pushed ~2,200 cold experts onto disk. Off by default |
| dsx | same | DSX_ADAPT_EARLY=1 (plan before the logits sync) | CPU share 22.9 -> 26.2% at the same swap count, cause not found; opt-in |
| dsx | RTX 5090 + 128 GB DDR5 | adaptive (75 GB arena) vs static (80 GB arena) | Prose 7.6 vs 12.0 tok/s (a transcript quotes 7.7); 3K agent 7.8 vs 15.2; prefill 3K/8K 68/114 vs 93/172 tok/s. Static wins; the model card recommends `DS41_ADAPT=0` with an 80 GB arena there |
| qfnx | 2x RTX 3090, the test machine | 8 swaps/token, margin 1.25 | 5.9 swaps/token live; picks GPU1 67.3%, GPU0 27.3%, CPU 5.4% (v1 live suite) |
| qfnx | the test machine, real 48-layer model | 2 swaps/step (chosen on a 16-layer synthetic model, where >1-2 gave no hit-rate gain) | Cold CPU experts ~2.5x: T=1 0.51 -> 1.35 per layer, CPU wait 0.88 -> 2.64 ms; T=5 1.40 -> 3.56 per layer, CPU wait 1.64 -> 5.64-8.37 ms; CPU picks 13.9% -> 19%. Default restored to 8 |
| Strata | RTX 5070 12 GB + Ryzen 5 7600 | IQ/Q2 packs, adaptive tier | Q2_0 decode 87.3 tok/s at 1K, 60.3 at 262K; IQ3_S 52.4 at 1K. On the test machine IQ3_S logs showed 86-98 tok/s on short requests |
| llama.cpp `--moe-cache-mib` (PR [#29887](<https://github.com/ggml-org/llama.cpp/pull/29887>)) | RTX 5090 / 4090 | per-expert VRAM LRU, misses uploaded, batches <= 32 tokens | 5090 30.8 -> 67.8 tok/s at 89% hits; 4090 1.62x at 77%; on PCIe 3.0 lost to whole-layer offload (53.0 vs 58.5 tok/s at 83% hits) |
| llama.cpp heat map (PR [#26563](<https://github.com/ggml-org/llama.cpp/pull/26563>) / #30059) | consumer GPU + CPU | decayed heat (`--expert-heat-decay 0.999`), 1.3x admission (`--expert-hyst`), min dwell, cold experts via `MUL_MAT_ID_COLD`; single-token decode only | 0.84x to 2.07x; lost to static layer pinning on DeepSeek-V4-Flash, whose routing is too uniform |
| llama.cpp slot pool (RFC [#28248](<https://github.com/ggml-org/llama.cpp/discussions/28248>), draft PR [#27861](<https://github.com/ggml-org/llama.cpp/pull/27861>)) | RTX 4090 | per-tensor LRU slot pool that any batch able to touch more experts than the pool holds bypasses | RFC [#28248](<https://github.com/ggml-org/llama.cpp/discussions/28248>) +84% decode with N=64; draft [#27861](<https://github.com/ggml-org/llama.cpp/pull/27861>) ~67% hits with LRU-64. Neither merged |

**Strata's paper (September 2026).** On the RTX 5070 machine, a profile recorded on other prompts served 50% of routed
experts from about 4,500 VRAM slots (each prompt scored against a profile built from the other nine); swapping in the
conversation's own hot experts every four rounds (up to 96 per round, while the GPU drafts) raised that to about 72%.
Two sizing and timing lessons came with it. Sizing each VRAM slot to its own layer's expert instead of to the largest
expert (IQ3_XXS experts range from 1.3 to 2.3 MB by layer) fit 3,556 experts instead of 2,673 and raised decode 13% at
1K. Refilling used to copy up to 96 experts (130-200 MB) between rounds with the next round waiting on the copies;
evicting the old expert at once and admitting the new one only when its copy has landed removed the wait (Q2_0 at 4K
91.7 -> 94.4 tok/s).

**Persisting what the cache learned (Strata, opt-in).** `"expert_profile_save": "<file>"` writes the experts in VRAM,
then the counted routing, then the shipped order, on a clean exit and every 10 minutes between requests
(`"expert_profile_save_every"`), and the next start of the same model begins from it. Strata warns that a profile
learned from one kind of text speeds that kind up and can slow others, so it suggests one file per kind of work, and
that the file is a fingerprint of what the model was used for. No speed number is given.

## Tradeoffs and pitfalls

- **RAM is the cost.** Every evictable expert needs a backing copy in the arena. On RAM-limited machines (one GPU +
  128 GB) static placement wins by a wide margin. Only the best-linked GPU should swap; slow-link GPUs keep a fixed
  set.
- **Capacity sets the hit rate.** dsx swept decay and swap count with no effect beyond noise (~75% of picks from
  VRAM against an 84-90% oracle), and the CPU side was already at the RAM ceiling: its expert kernels read 30-35 GB/s
  against 33-36 GB/s for a plain multithreaded read on DDR4-3200. Spend effort on fitting
  more experts (smaller quants, freeing VRAM) rather than on eviction rules.
- **Too few swaps is worse than too many.** qfnx's 2-per-step default, chosen on a small synthetic model, could not
  track topic shifts across 48 x 512 experts. Validate cache policies on real routing traces of the real model.
- **Commit only between tokens, and flush before multi-token passes.** A table flip mid-token would let two devices
  compute one expert or none. dsx commits after the token's sync and runs `adapt_flush` (wait for the side stream,
  commit all) before prefill, verify and eval. qfnx removes the victim from the table before its slot is overwritten
  and makes the newcomer visible only after its copy event; `--sync-swaps` waits at token boundaries for
  deterministic tests.
- **Never plan an in-flight load twice.** qfnx hit a duplicate in-flight swap bug; candidates now exclude experts
  already loading.
- **Numerics drift.** Moving an expert between GPU and CPU changes summation order (and in qfnx, GPU exact vs CPU int8
  numerics), so KL takes a few discrete values per run (dsx: 0.1509, 0.1516, 0.1578). Exactness checks must run with
  `DSX_ADAPT=0` and equal resident counts; speculation is exact only with static placement. Equal-score evictions
  were unordered and changed CPU participation run to run; dsx traced the drift to tied evictions and added opt-in
  stable ordering (git d89ab26, 2026-10-24).
- **Admission margin and prefill bursts.** Without a margin, near-equal experts thrash. A prefill touches nearly
  every expert; llama.cpp RFC [#28248](<https://github.com/ggml-org/llama.cpp/discussions/28248>) lets any batch that could touch more experts than the pool holds bypass the
  cache so prefill cannot flush the decode hot set. dsx and qfnx only update usage on decode tokens.
- **Plain LRU is weak.** llama.cpp commenters reported that LRU without frequency-gated admission performs poorly,
  and a tester found it lost to static placement on V4-Flash.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](<https://arxiv.org/abs/2411.01433>)
- [EfficientMoE/MoE-Infinity](<https://github.com/EfficientMoE/MoE-Infinity/>)
- [JustVugg/colibri](<https://github.com/JustVugg/colibri>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [RFC: MoE expert cache, VRAM caching of hot CPU-resident experts with hybrid hit/miss execution](<https://github.com/ggml-org/llama.cpp/discussions/24528>)
- [RFC: Persistent expert slot pool for MoE CPU offload (--moe-expert-cache), +84% decode](<https://github.com/ggml-org/llama.cpp/discussions/28248>)
- [Feature Request: Two-tier GPU+RAM expert cache for MoE offload (pluggable eviction policy)](<https://github.com/ggml-org/llama.cpp/issues/20757>)
- [Feature Request: MoE expert cache with GPU-resident LRU - cache decisions and copies run on the GPU inside the compute graph](<https://github.com/ggml-org/llama.cpp/issues/29949>)
- [Expert caching that greatly increases performance. Self contained, off by default, use -ehs N to activate](<https://github.com/ggml-org/llama.cpp/pull/26563>)
- [llama: GPU-resident LRU cache for host-offloaded MoE expert weights](<https://github.com/ggml-org/llama.cpp/pull/27861>)
- [llama : add a GPU cache for MoE experts kept in host memory](<https://github.com/ggml-org/llama.cpp/pull/29887>)

## Related techniques

- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Overlapping expert-cache swaps with the decode step](<./overlapped-expert-cache-swap-timing.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [Asymmetric multi-GPU tiered expert placement](<./multi-gpu-tiered-expert-placement.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [CPU/GPU split of RAM-resident expert work](<./cpu-gpu-split-of-ram-resident-experts.md>)
- [Hugepage-backed pinned host arena for full-speed H2D DMA](<../offload-memory/hugepage-pinned-host-arena.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [ds4 design: GPU-only experts streamed from SSD into a VRAM LRU cache, next-layer read-ahead, network tensor parallel](<./ds4-vram-lru-expert-streaming.md>)
- [Whole-layer expert offload via llama.cpp tensor overrides](<../offload-memory/llama-cpp-tensor-override-expert-offload.md>)
- [Router bias toward GPU-resident experts](<./router-bias-toward-resident-experts.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [Low-RAM expert modes: mmap, resident complement, ranked RAM budget](<../offload-memory/low-ram-expert-modes-resident-complement.md>)

<!-- END GENERATED REFERENCES -->
