---
id: slow-pcie-slot-second-gpu-options
name: Handling a second GPU in a slow chipset PCIe slot
category: multi-gpu
secondary_categories:
  - hardware-os
  - offload-memory
  - moe
summary: "When the second GPU sits in a chipset-wired PCIe 3.0 x4 slot (~3.3-3.5 GB/s, shared with
  NVMe traffic), give it a fixed expert set and copy nothing to it during decode, then improve it
  with options ranked for the project's the test machine box: move it to the CPU-attached M.2 slot
  with an M.2-to-PCIe riser (~2x bandwidth, may cross dsx's 'half as fast as the main GPU'
  threshold), reshuffle its fixed experts while the link is idle between requests, rank its experts
  from your own traffic, or batch streams."
hardware:
  - MSI PRO Z690-A DDR4 with i7-12700K and 128 GB DDR4-3200 (the test machine)
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16 from the CPU, GPU1 PCI_E3 PCIe 3.0 x4 via the Z690
    chipset"
hardware_features:
  - chipset vs CPU PCIe lanes
  - CPU-attached M.2 slot (M2_1, PCIe 4.0 x4, root port 00:06.0)
  - M.2-to-PCIe x16 riser
model_features:
  - MoE with many routed experts that do not all fit in VRAM
  - hot-expert skew
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - multi-gpu-tiered-expert-placement
  - adaptive-gpu-expert-cache
  - moe-expert-split-across-gpus
  - pcie-streaming-of-missed-experts-to-gpu
  - prefill-expert-streaming-across-multiple-host-links
  - tensor-parallel-tp2-over-pcie
  - pipeline-parallel-layer-split
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: "Copying experts to GPU1 during decode: 3K agent prompt 28.8 -> 31.0 tok/s but prose 29.1 ->
      22.0 tok/s, so GPU1 keeps a fixed set"
  - project: dsx
    status: planned
    date: 2026-11-02
    result: Not measured; riser expected ~6.5-7 GB/s against a ~6.4 GB/s 'fast link' bar (half of GPU0's
      12.7 GB/s measured)
lineage:
  origin: Original analysis in the project's dsx session on 2026-11-02, answering the project's
    question about how to use GPU1 better; slot wiring checked on the test machine with lspci and
    against seller spec listings for the MSI PRO Z690-A DDR4.
  credit:
    - the project team
    - Claude (dsx session)
  confidence: medium
  source_urls:
    - https://geizhals.de/2625664
    - https://mdcomputers.in/product/msi-pro-z690-a-ddr4-motherboard
    - https://www.startech.com.bd/msi-pro-z690-a-ddr4-12th-gen-motherboard
---

## What it does

the project's the test machine machine has two RTX 3090s on an MSI PRO Z690-A DDR4 board. GPU0 is in the CPU-wired x16 slot (PCIe 4.0;
dsx measures it at 12.7 GB/s for its copies, ~24.6 GB/s from hugepages in other measurements). GPU1 is in PCI_E3, a
full-length slot that is wired through the Z690 chipset at PCIe 3.0 x4 (8 GT/s x4, root port `00:1c.4`), about
3.3-3.5 GB/s, and it shares the chipset's uplink to the CPU with the NVMe drives in chipset slots.

dsx (the project's DeepSeek-V4.1-Flash engine) measures each GPU's link at startup. A GPU whose link is less than half as fast
as the main GPU's gets a fixed set of the hottest experts (23 GB on GPU1) and no copies during decode. This page
records why, and the options considered to get more out of such a GPU.

## How it works

**Default policy: fixed set on the slow GPU.** dsx's adaptive expert cache swaps experts between RAM and VRAM as the
conversation changes. On GPU0 that works; on GPU1 the copies compete with the token on a link that is already slow,
and every evictable expert needs a RAM backing copy, which pushed ~2,200 cold experts onto disk. Measured on the test machine,
swapping experts on GPU1 (`DSX_ADAPT_AUX`, called `DSX_AUX_ADAPTIVE=1` in FINDINGS) moved a 3K agent prompt from 28.8 to 31.0 tok/s but prose from 29.1 to
22.0 tok/s, so `DSX_ADAPT_AUX` stays off.

**Options, ranked in the 2026-11-02 dsx session:**

1. **CPU-attached M.2 slot with a riser.** The board's M2_1 slot is PCIe 4.0 x4 straight from the CPU (root port
   `00:06.0` on the test machine). An M.2-to-PCIe x16 riser cable would give GPU1 about twice its current bandwidth and its own path
   to the CPU, away from the chipset. It might cross dsx's fast-link threshold (half of 12.7 = ~6.4 GB/s; PCIe 4.0 x4
   typically delivers ~6.5-7 GB/s), in which case GPU1 would become adaptive and take part in prefill expert
   streaming. Cost: M2_1 holds the WD SN850X with `/` and `/home` (including the model files), so that drive moves to
   a chipset M.2 slot (also PCIe 4.0 x4; disk speed matters mainly at model load), plus a riser, a mount for the card
   and power cables.
2. **Reshuffle GPU1's set while the server is idle.** The x4 link is free between requests, so GPU1's fixed set could
   be swapped toward what recent conversations used without ever competing with decode. New code; the most promising
   software option.
3. **Rank experts from your own traffic.** GPU1 holds the experts that were hottest on DeepSeek's calibration text. A
   `--rank` built from the project's own route logs would land more router picks on GPU1 instead of the CPU. Cheap; the gain
   depends on how far the real traffic is from calibration. The tool for it already existed: the project team/dsx PR #13, the
   route-log rank calibrator (`DSX_LOG_ROUTES` plus a script that builds the ranking), was validated in the same
   session (7,400 logged decode routes -> a complete 15,360-entry ranking that the server loaded and served with)
   and landed on main as ea1df9c.
4. **Batch 2-4 streams.** Raises total throughput for parallel agents but not single-stream speed, and the gain is
   limited because each extra stream adds its own CPU experts (the same reason speculative decoding did not help).

**Board replacement was ruled out.** Every LGA1700 board found with two CPU-wired x16 (x8/x8) slots takes DDR5, which
would retire the 4x32 GB DDR4-3200; x8/x8 slots are also usually two or three slots apart while the 3090s are about
three slots thick, so a riser might be needed anyway. The session's advice was to try the M.2 riser first; a real gain
at PCIe 4.0 x4 would justify a DDR5 x8/x8 platform later.

## Why it fits the hardware and the model

Consumer boards give the CPU 16 lanes for graphics plus 4 for one M.2 slot; everything else hangs off the chipset.
A second GPU therefore usually lands on a chipset x4 link. For dense models this matters little at batch 1, but for
MoE offload engines that move experts or activations over PCIe every token, the link sets what the second GPU can
usefully hold and do. dsx's rule of thumb is to treat a GPU as "adaptive" only when its link is at least half the main
GPU's.

## Results

| Measurement (the test machine, DeepSeek-V4.1-Flash, dsx) | Result |
|---|---|
| GPU0 link as measured by dsx | 12.7 GB/s |
| GPU1 link | PCIe 3.0 x4 via chipset, ~3.3-3.5 GB/s |
| Swapping experts on GPU1 during decode (DSX_ADAPT_AUX) | agent 28.8 -> 31.0 tok/s, prose 29.1 -> 22.0 tok/s; off by default |
| Riser, idle reshuffle, own-traffic ranking, batching | Not built or measured as of the 2026-11-02 session |

## Tradeoffs and pitfalls

- **Check the wiring before buying anything.** the project team asked whether the slot actually existed; the session confirmed it
  from `lspci -tv` (CPU root port `00:06.0` with the SN850X, chipset `00:1c.4` with GPU1 at 8 GT/s x4) and from seller
  listings, because MSI's own spec page could not be fetched.
- **The riser may land just under the threshold.** Even then GPU1 would get roughly double its bandwidth and leave the
  chipset path it shares with NVMe.
- **Moving the boot drive.** The model files live on the SN850X in M2_1; moving it to a chipset slot keeps PCIe 4.0 x4
  but shares the chipset uplink with the other NVMe.
- **Backing copies cost RAM.** Any scheme that lets GPU1 evict experts needs RAM copies of them, which on a 128 GB box
  displaces cold experts to disk; idle-time reshuffling has the same cost unless GPU1's set is a subset of what RAM
  already holds.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MSI PRO Z690-A DDR4 | Preisvergleich Geizhals Deutschland](<https://geizhals.de/2625664>)
- [MSI Pro Z690-A DDR4 ATX Motherboard](<https://mdcomputers.in/product/msi-pro-z690-a-ddr4-motherboard>)
- [MSI PRO Z690-A DDR4 Motherboard Price in Bangladesh](<https://www.startech.com.bd/msi-pro-z690-a-ddr4-12th-gen-motherboard>)

## Related techniques

- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Streaming CPU-picked experts to the GPU over idle PCIe time](<../offload-memory/pcie-streaming-of-missed-experts-to-gpu.md>)
- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)

<!-- END GENERATED REFERENCES -->
