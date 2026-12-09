---
id: nvlink-topology-verification-on-rentals
name: Verify NVLink topology on rented multi-GPU boxes before hydrating them
category: multi-gpu
secondary_categories:
  - hardware-os
  - methodology
summary: Rented 8-GPU SXM boxes can come with every NVLink inactive, which silently turns them into
  PCIe-only machines; filter marketplace offers on reported NVLink bandwidth (Vast `bw_nvlink > 0`)
  and run `nvidia-smi topo -m` / `nvidia-smi nvlink --status` within minutes of the rental starting,
  destroying the box before any weights are transferred if the links are not all up.
hardware:
  - 8x A100-SXM4-40GB (Vast)
  - 8x V100-SXM2-32GB DGX-1 hybrid cube-mesh (Vast)
hardware_features:
  - NVLink2 / NVLink3
  - NVSwitch fabric manager (A100 HGX)
  - nvidia-smi topo -m
  - nvidia-smi nvlink --status
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - dgx1-hybrid-cube-topology-collectives
  - r2-hydrated-ephemeral-gpu-jobs
  - reproducible-box-rehydration
  - multi-gpu-topology-porting-map
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "Vast 8x A100-SXM4-40GB m55633 (host 296571, bw_nvlink 0 in search): all NVLinks inactive,
      PCIe-only; released after ~10 min"
  - project: volta
    status: default
    date: 2026-10-24
    result: "Machine 153746 (8x V100-SXM2-32GB): every NVLink inactive, rejected before weight transfer;
      machine 54920 failed provider CDI GPU injection twice; machine 27801 verified with all 48
      NVLinks active, 754 GiB RAM, 6.3 GB/s NVMe, and ran the six-hour session"
lineage:
  origin: Original operational rule from the project's Volta rentals (Volta Scout and the Codex
    baseline sessions), learned from two bad boxes on 2026-10-21 and 2026-10-24; no outside source
    cited.
  credit:
    - the project team
    - Claude (Volta Scout session)
    - Codex (Volta baseline session)
  confidence: high
  source_urls: []
---

## What it does

Volta is the project's engine for DeepSeek-V4.1-Flash on eight V100-SXM2-32GB GPUs. Its collectives assume the DGX-1
hybrid cube mesh: two quads of four GPUs, each GPU with six NVLink2 links, and peer traffic routed over those links.
If the links are down, NCCL and the engine's own peer copies fall back to PCIe and the host bridges, which is roughly
two orders of magnitude slower for this traffic. Nothing fails loudly. The box just runs slowly.

Marketplace listings do not always tell you this. On Vast, an "8x SXM" listing can report 0 NVLink bandwidth, and in
the project's experience those boxes really had no working NVLink. So every rental gets a topology check within minutes of
SSH coming up, before the hours-long hydration of weights from R2, and boxes that fail are destroyed at once.

## How it works

1. **Filter offers.** On Vast, require `bw_nvlink > 0` in the offer search. Treat a 0 as "NVLink absent or broken",
   not "not measured". The volta-scout FINDINGS note that m117301 (8x A100-SXM4, 300 GB/s reported) was the only A100
   listing with NVLink measured; every listing reporting 0 was suspect.
2. **Check right after SSH.** Run `nvidia-smi topo -m` and `nvidia-smi nvlink --status` (or `nvidia-smi nvlink -s`).
   On a healthy DGX-1-style V100 box the topology matrix shows `NV1`/`NV2` entries between linked pairs, and the link
   status lists six active links per GPU (48 in total across 8 GPUs, which is how the Volta notes count them). On the
   bad box the matrix shows only `PIX`, `PHB` and `SYS`, and `nvlink --status` prints, for every GPU,
   `NVML: Unable to retrieve NVLink information as all links are inActive`.
3. **Reject before hydration.** A failed check means destroy the instance, verify via the provider API that it is
   gone, and move to the next offer. Weights and builds are only pulled after the check passes, so a bad box costs
   minutes, not a 221-510 GB download.
4. **Record the evidence.** The baseline session saved `hardware.txt` (topology matrix) and `nvlink.txt` (link
   status) for each attempt, plus rental and deletion receipts, in `[local path]`.

The same check belongs next to the other quick gates run on a fresh box: host RAM, disk size against the hydration
plan, NVMe read speed and R2 download rate.

## Why it fits the hardware and the model

Volta splits DeepSeek-V4.1-Flash across eight GPUs and moves activations, logits slices and expert results between
them every step; the design tables assume NVLink2 rates. On A100 HGX boxes the links go through NVSwitch, and the
NVSwitch fabric needs the fabric manager service; the memory note records "no fabric manager" as the cause on the
2026-10-21 A100 box. The V100 DGX-1 mesh has no NVSwitch, so the 2026-10-24 V100 failure (machine 153746) had some
other cause that the notes do not establish; the symptom was the same.

Any engine that depends on NVLink peer bandwidth should run this check. Engines built for PCIe-only boxes (dsx, q4x
on the project's 2x RTX 3090 machine) do not need it.

## Results

| Date | Box | Check result | Action |
|---|---|---|---|
| 2026-10-21 | Vast m55633, host 296571, 8x A100-SXM4-40GB, `bw_nvlink` 0 in search | All NVLinks inactive (no fabric manager), PCIe-only | Released after ~10 min |
| 2026-10-24 | Vast machine 153746, California, 8x V100-SXM2-32GB | `nvidia-smi topo -m` showed only PIX/PHB/SYS; every GPU's links "inActive" | Rejected before weight transfer; three sequential instances deleted |
| 2026-10-24 | Vast machine 54920, Washington, 8x V100-32GB, advertised NVLink 154.7 GB/s | Provider CDI GPU injection failed twice (four empty `nvidia.com/gpu=` entries) | Instance deleted |
| 2026-10-24/25 | Vast machine 27801, Minnesota, 8x V100-SXM2-32GB | All 48 NVLinks active, 754 GiB RAM, 6.3 GB/s NVMe read, R2 probe 152.9 MB/s | Used for the six-hour run |

The failed 2026-10-24 attempt cost about 34 minutes of rental, roughly $0.65 at listed rates (an estimate in
`volta-spend.md`, not an invoice), with no checkpoint transfer.

## Tradeoffs and pitfalls

- **A listing's NVLink number is not proof.** Machine 54920 advertised 154.7 GB/s and still could not start; 153746
  had links that NVML reported inactive. Only the on-box check counts.
- **Provider-side failures look like box failures.** The CDI injection failure on 54920 survived one recycle. Treat it
  as a dead offer.
- **Disk can disqualify a good NVLink box.** On 2026-10-24 the last available NVLink offer (machine 80764) had only
  117 GB of disk against a 510.3 GB original-checkpoint hydration plan; the remaining well-provisioned offers reported
  zero NVLink bandwidth. Check disk against the hydration plan in the same gate.
- **VM slices need the same check.** The scout notes for CloudRift's 8-of-16 V100 SXM3 VM slice say NVLink peer access
  inside the VM must be confirmed with `nvidia-smi topo -m` and a P2P bandwidth test.
- **Delete and verify.** Every rejected instance was deleted and its absence confirmed through the provider API, with
  receipts saved (`destroy-*.json`).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)](<./dgx1-hybrid-cube-topology-collectives.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [Rehydrate a rental box from scripts and HF/R2 with no unique data on it](<../methodology/reproducible-box-rehydration.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<../methodology/multi-gpu-topology-porting-map.md>)

<!-- END GENERATED REFERENCES -->
