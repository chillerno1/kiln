---
id: low-ram-expert-modes-resident-complement
name: "Low-RAM expert modes: mmap, resident complement, ranked RAM budget"
category: offload-memory
secondary_categories:
  - moe
summary: When host RAM cannot hold every expert next to the OS, copy into RAM only the experts the
  GPU cache lacks (resident complement) or the N GiB the routing profile ranks hottest, read the
  rest from the model files through the OS page cache, optionally let the RAM copy follow the
  conversation, and on cache exchanges rotate buffer ownership instead of memcpy.
hardware:
  - PCs with 32-64 GB RAM
  - consumer NVIDIA (sm_60-sm_121) and AMD HIP (gfx11/gfx12) per Strata
  - RTX 3060 12 GB
  - RTX 5070
  - RTX 5090 32 GB with 64 GB DDR5
  - 2x 16 GB GPUs with 32 GB RAM
  - NVMe
hardware_features:
  - mmap and the OS page cache
  - page-locked GPU-mapped host memory
  - NVMe random reads
model_features:
  - MoE routing skew (a few experts per layer take most routes)
  - mixed per-layer quant block sizes in GGUF packs
models:
  - Qwen3.8-Flash-Next (Swift 1.5 IQ3_S / IQ3_XXS / IQ2_XS packs, Unsloth UD-Q4_K_XL)
bottleneck: host RAM
related:
  - adaptive-gpu-expert-cache
  - tiered-expert-placement-vram-ram-nvme
  - nvme-expert-tier-batched-reads-prefetch
  - mincore-residency-adaptive-stager-threads
  - online-learned-expert-tiering
  - overlapped-expert-cache-swap-timing
  - miss-burst-adaptive-swap-budget
  - cpu-gpu-split-of-ram-resident-experts
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "RAM budget on a 12 GB card in a 63 GB PC: IQ3_S at 128K 9.4 -> 25-28 tok/s (mapped,
      resident complement and RAM budget modes are picked by setup)"
  - project: other:strata
    status: opt-in
    date: unknown
    result: "STRATA_RAM_ADAPT on RTX 3060 / 32 GB: 43.26 -> 50.40 tok/s (+16.5%); exchange rotation on
      RTX 5090 / 64 GB: 161.6-165.1 -> 184.9-188.7 tok/s, RTX 3060 IQ3_XXS 58.96 -> 62.03 tok/s"
lineage:
  origin: "Strata (Niko1221 / @coldniko and Strata contributors, MIT). No the project team engine runs
    these modes: dsx and qfnx run on the test machine's 128 GB and hold every expert in a pinned
    arena."
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

Strata's normal layout copies every expert into pinned RAM (23-50 GB for Qwen3.8-Flash-Next packs) and keeps a VRAM
cache of the hottest. The GPU computes cached experts; CPU threads compute the rest in place from RAM. When the RAM
cannot hold all experts next to the system (experts plus about 10 GB), setup picks a low-RAM mode. Each mode trades
RAM for reads from the model files on SSD, and the routing profile decides which experts get the RAM.

## How it works

**Mapped (`--mmap-experts`).** Map the experts from one file: the pack's `experts.bin` (+23-50 GB of disk) or, for
native packs without it, the GGUF files themselves. The OS page cache holds what the GPU does not and can give the
memory back under pressure. With a small GPU most experts come from the SSD and it is much slower; setup says so.

**Resident complement (`--resident-experts`).** If the experts the GPU cache does not hold fit in RAM, copy exactly
those into RAM at start, so nothing is read from the SSD while serving. It keeps 4 GB of the free RAM it finds
(`STRATA_RESIDENT_HEADROOM_GIB`). The server log reports per request how many expert reads went to the file
(`resident RAM: ... blob reads from the file`), 0 in steady use. If even the complement does not fit, it falls back to
mapped mode.

**Ranked RAM budget (`--resident-budget-gib N`).** Copy into RAM the N GiB of non-GPU experts that the expert profile
ranks hottest, read the rest from files. It implies `--mmap-experts` and leaves 4 GiB headroom. On Windows the
available commit limit also caps N. This is what runs Unsloth's UD-Q4_K_XL on a 64 GB PC. Since a later release
(#4846), when the full arena does not fit, the engine falls back to this form automatically instead of reading every
expert through the file.

**RAM copy that follows the conversation (`STRATA_RAM_ADAPT=<n>`, opt-in).** Needs `--serve`, one GPU and
`--adapt-every`. Per window, a layer swaps up to 4 pairs: experts with a decayed routing count of 2 or more take the RAM
places of same-layer experts with count below 0.5, largest difference first. The incoming expert was usually read for
the previous window; if its blob still sits in that read's stage buffer it is copied from there and no file read is
made. `n` caps only the pairs that need a file read (`=1` is enough in practice).

**Pinning variants.** With a page-locked RAM copy the GPU also takes its share of misses over PCIe (`--pcie-frac`);
`--pcie-frac 0` or `STRATA_RESIDENT_PIN=0` (pageable RAM copy) gives mapped mode's exact tokens. On Linux,
`STRATA_ARENA_MMAP=1` maps a native pack's expert arena read-only from `experts.bin` instead of reading it into locked
RAM (run with `--pcie-frac 0`). On Windows, `STRATA_FILE_RELEASE=1` trims file-backed expert pages after their GPU
upload (a working-set hint, not an unmap), and `STRATA_PIN_BY_NEED=1` registers non-GPU experts by profile rank up to
`STRATA_ARENA_PIN_GIB` (29 by default) instead of the first ~30 GiB.

**Exchange buffer rotation (`STRATA_EXCHANGE_ROTATE=1`, opt-in).** When the resident complement exchanges an expert
with the GPU cache, the evicted expert lands in a temporary host buffer, and the old path then memcpys it into the
promoted expert's old RAM slot. Rotation drops that copy: the temporary buffer becomes the resident slot and the old RAM
slot becomes the next temporary buffer. Details that make it work:

- A swap always exchanges two experts of the same layer, so the freed slot has exactly the size the evicted blob
  needs. Spares are kept per block size; mixed-quant GGUFs have several (Swift 1.5 IQ3_S has seven, 1,510,400 to
  2,662,400 bytes; IQ3_XXS has nine). The first version required one size and fell back on every real pack.
- Exchange memory is `--adapt-swaps` (at most 96) times the sum of distinct sizes, reserved before rotation starts:
  growing a live exchange arena is refused because it may now hold resident experts. On IQ3_S with `--adapt-swaps 80`
  that is 1.06 GiB page-locked (1.26 GiB with `--adapt-async 1`), against 0.20 / 0.40 GiB for the copy path.
- Slot IDs are atomic so background residency queries see consistent host-pointer / GPU-alias pairs. It requires the
  complement and the exchange buffers to be fully pinned and GPU-mapped; otherwise it logs why and keeps the copy path.

## Why it fits the hardware and the model

MoE routing is skewed and drifts with the conversation, so a few GiB of well-chosen experts in RAM remove most SSD
reads. A 32-64 GB PC cannot hold a 23-50 GB expert set next to the OS, the GPU runtime and a KV cache, but it can hold
the complement of a 12-16 GB GPU's cache, or the hot part of it. On the test machine (128 GB) none of this is needed, which is why
the project's engines do not use it.

## Results

All numbers are Strata's (DETAILS.md and EXCHANGE_ROTATION.md), not repeated on the project's machines.

| Feature | Conditions | Result |
|---|---|---|
| RAM-budget fallback (#4846) | 12 GB card, 63 GB PC, 44.6 GiB available, IQ3_S, 128K | 9.4 -> 25-28 tok/s |
| `STRATA_ARENA_MMAP=1` (0.1.39) | 2x 16 GB GPUs, 32 GB RAM | available RAM while serving ~1 GB -> 25 GB |
| `STRATA_RAM_ADAPT` (0.1.43) | RTX 3060 12 GB, 32 GB, Linux, IQ2_XS, 20.5 GiB experts in RAM, 47 replayed requests | decode 43.26 -> 50.40 tok/s (+16.5%); file reads per token 14.15 -> 2.67; one machine, one quantization |
| `STRATA_RAM_ADAPT` with stage-buffer copy, `=1` vs `=8` (0.2.1) | RTX 3060, 32 GB, NVMe, 120 ShareGPT requests, page cache dropped per run | IQ2_XS decode 48.71 -> 51.40 tok/s, storage reads 408 -> 308 GB; IQ3_XXS 33.07 -> 38.71 tok/s, reads 1105 -> 717 GB |
| `STRATA_FILE_RELEASE=1` (Windows) | 32 GB laptop, RTX 4080 Laptop + Thunderbolt RTX 3090, IQ2_XS | median available RAM 0.51 -> 12.19 GiB; prefill 3.7-4.4% lower |
| `STRATA_EXCHANGE_ROTATE=1` | RTX 5090, 64 GB DDR5, Windows, Swift 1.5 IQ3_S, 128K, `--resident-experts` (31.4 GiB in RAM), 1,500 forced tokens | 161.6-165.1 -> 184.9-188.7 tok/s |
| same | 23 coding-agent turns, three rounds | 147.8 / 159.2 / 158.4 -> 175.2 / 184.9 / 172.8 tok/s; faster on 23 of 23 turns |
| same | RTX 3060, IQ3_XXS | 58.96 -> 62.03 tok/s (5/5) |
| same, token-identity A/B (2026-10-04, build 18a30ad on upstream 6f32ec0) | RTX PRO 6000 Blackwell 96 GB, Ryzen 9 7950X, 128 GB, GSQ-RCO Q2_0, GPU cache capped at 12,000 slots (15.45 GiB) with a 16.19 GiB pinned resident complement, FP16 KV, greedy, no drafts, 1,024 forced-length tokens | 104.90 -> 113.44 tok/s (+8.1%, one pair); 3,802 exchanges in both arms, 5,255,884,800 bytes of host copy avoided, all 1,024 output ids identical |

DETAILS.md summarizes the rotation as 164 -> 188 tok/s on one 1,500-token text and 155 -> 178 over the 23 coding-agent
turns. The rotation runs with matching expert-cache slot counts wrote identical per-window hashes for all 434 windows, so
rotation does not change arithmetic. On the 5090 the tier swapped about 30 experts per verify window, about 50 MiB of
RAM copies per window on the decode thread, which is the time rotation removes.

The Blackwell pair deliberately capped a 96 GB card that could hold all of Q2_0, to force resident-RAM exchanges: it
compares two storage paths, not the fastest configuration, and the +8.1% is one pair, so the doc does not claim a
general speedup. With `--adapt-async 1` the copy ran on the background job, yet the decode thread still lost about 1 ms
per window (0.4 to 2.5 by request) while it ran; rotated, the tier's part of a window is 0.06 ms, and a rotated round
also ends one verify window sooner because there are no bytes left for the background job to move. The ownership logic
is tested without CUDA (`engine/tests/core/exchange_storage_test.cpp`, ASan/UBSan, 6,144 to 12,304 exchanges across three
block sizes) and with a CUDA fixture in three modes (copy with pinned RAM, rotation, requested rotation with pageable RAM
falling back); Compute Sanitizer reported 0 errors.

## Tradeoffs and pitfalls

- Mapped mode with a small GPU is much slower; most experts come from the SSD.
- `STRATA_RAM_ADAPT` is listed among switches that "did not pay or were mixed" and stays out of every per-architecture
  default set.
- `STRATA_EXCHANGE_ROTATE` costs 1.06-1.4 GiB more page-locked RAM, and DETAILS.md says it "never reached READY on the
  RTX 3060" in the per-architecture sweep even though a separate 3060 run measured +5.2%. Treat it as unstable on small
  cards.
- The adaptive tier (`--adapt-async 1`) is not bit-exact from run to run.
- `--resident-budget-gib` with an 8 GiB conversation cache and a 256K context stalled for more than 60 s five times
  while parking a conversation; the cure was less RAM pressure (smaller budget or cache).
- `--pcie-frac` above 0 with a pinned RAM copy changes which device computes a miss, so tokens differ from mapped mode.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<./nvme-expert-tier-batched-reads-prefetch.md>)
- [Stager thread profile chosen by mincore page-cache residency](<./mincore-residency-adaptive-stager-threads.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Overlapping expert-cache swaps with the decode step](<../moe/overlapped-expert-cache-swap-timing.md>)
- [Miss-burst adaptive expert swap budget](<../moe/miss-burst-adaptive-swap-budget.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)

<!-- END GENERATED REFERENCES -->
