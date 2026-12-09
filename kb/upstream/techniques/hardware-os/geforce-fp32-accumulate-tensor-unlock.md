---
id: geforce-fp32-accumulate-tensor-unlock
name: "gpu-unlock: lift GeForce Ampere half-rate FP32-accumulate tensor MMA"
category: hardware-os
secondary_categories:
  - gemm-gemv
  - prefill-batching
  - low-level-gpu
summary: A Linux kernel module (Zagitta/gpu-unlock) that runs from initramfs before the NVIDIA
  driver uses the CMP 90HX unlocker's V67 Booter exploit to open the PLM and set GA102
  speed-selector registers, doubling FP16/BF16 tensor math with FP32 accumulation on RTX 3090s; for
  dsx it is a prefill-only lever, budgeted from nsys traces at 2.5-9% on a 3000-token prefill and 0
  on decode, and was dropped.
hardware:
  - RTX 3090 (GA102, sm_86)
  - RTX 3090 Ti
hardware_features:
  - HMMA.16816.F32 (FP16/BF16 inputs, FP32 accumulate) half rate on GeForce
  - GA102 speed-selector registers SS0 0x82381c / SS1 0x823820, PLM 0x823804
  - GSP/SEC2 Falcon, FWSEC-FRTS, Booter
  - PCIe FLR
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017 (dsx prefill)
  - Qwen3.8-Flash-Next (Strata, @superalesha's report)
bottleneck: compute
related:
  - dequant-then-cublas-prefill
  - predict-confirm-kill-lever-budget
  - nsys-graph-node-hotspot-ranking
  - gpu-power-cap-software-fan-curve
  - prefill-expert-streaming-across-multiple-host-links
projects:
  - project: other:hw-tuning
    status: rejected
    date: 2026-10-21
    result: Not compatible with the test machine as it stood (kernel 6.8 needs an unmerged patch, driver
      580 untested); first estimate 0-5% on 4K-8K prefill, ~0 on short prompts, decode 0
  - project: dsx
    status: planned
    date: 2026-10-23
    result: "From nsys traces at s = 1.5: 3000-token prefill 0.13-0.48 s saved (2.5-9%), ~300-token
      server turn 35-146 ms (2-8%), ~60-token turn ~0, decode 0. Dropped, never enabled."
  - project: other:strata
    status: experimental
    date: 2026-10-21
    result: Reported BF16 tensor 82 -> 155 TFLOPS, cuBLAS GEMM 64 -> 99 TFLOPS, real prefill +10-12%,
      outputs byte-identical (not independently confirmed; x.com returned 402)
lineage:
  origin: Zagitta/gpu-unlock, which reuses the 'V67' exploit from WildFlash1st/cmp90hx-unlock (the CMP
    90HX mining-card unlocker). Surfaced to the project team by Alexey Fateev (@superalesha), who
    used it with Strata on 4x RTX 3090.
  credit:
    - Zagitta
    - WildFlash1st
    - Alexey Fateev (@superalesha)
    - "gpu-unlock issue #1 and #3 reporters"
    - NVIDIA GA102 whitepaper
  confidence: high
  source_urls:
    - https://github.com/WildFlash1st/cmp90hx-unlock
    - https://github.com/Zagitta/gpu-unlock
    - https://github.com/Zagitta/gpu-unlock/issues/1
    - https://github.com/Zagitta/gpu-unlock/issues/3
    - https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf
    - https://x.com/superalesha/status/2112894407036809562
---

## What it does

NVIDIA's GA102 whitepaper (Appendix A) lists the RTX 3090 at 142 dense TFLOPS for FP16 tensor math with FP16
accumulation, but 71 TFLOPS with FP32 accumulation, and BF16 also at 71. The half rate is a GeForce product limit
held in speed-selector registers, not a property of the tensor cores. gpu-unlock is a kernel
module that sets those registers back before the NVIDIA driver loads, so cuBLAS FP16/BF16 GEMMs with
`CUBLAS_COMPUTE_32F` and BF16 -> FP32 `mma.sync` kernels can run up to twice as fast. Integer tensor paths (IMMA) were
never limited.

For an inference engine, only compute-bound tensor work gains: prefill GEMMs and tensor-core prefill attention. Decode
on a 3090 is memory-bound and, in dsx, uses int8 expert kernels and a non-MMA decode attention, so decode does not
change.

## How it works

The mechanism, as documented in the repo and summarized in HW Tuning's REPORT.md:

1. The module loads from initramfs, before `nvidia` binds, and is opted in per GPU through `gpu_unlock.targets=` on
   the kernel command line. It refuses a GPU that any driver has used since power-on.
2. It runs FWSEC-FRTS from the board ROM (read-only).
3. It runs NVIDIA's Booter with the "V67" payload from cmp90hx-unlock: a buffer overflow in a debug Booter that
   executes code on the GSP/SEC2 Falcon after signature checks. That code opens the privilege level mask (PLM,
   `0x823804`) so the speed-selector registers become writable.
4. It writes SS0 `0x82381c` = `0x88888888` and SS1 `0x823820` = `0x8` and reads them back.
5. It removes the firmware framebuffer and issues a PCIe function-level reset, leaving SEC2 in reset and GSP halted.
   The stock driver then boots normally, and the selectors survive the FLR.

Nothing is flashed. Power-off clears the selectors, so the module must run on every cold boot; a warm reboot does not
re-unlock. Firmware images come from pinned NVIDIA 610.43.03 artifacts.

**Budgeting it for dsx** (DSX Dev 4, commit [revision omitted]). The method generalizes to any rate-limit unlock:

1. From the sm_86 SASS of every dsx kernel and the nsys kernel names, list the kernels that use FP32-accumulate HMMA.
   In dsx these were cuBLAS `ampere_s16816gemm_fp16_*` / `s1688gemm` (prefill dense and dequantized-expert GEMMs) and
   dsx's own `sparse_attn_tc` / `sparse_attn_tc_fast` (`HMMA.16816.F32.BF16`, prefill attention). Routed-expert
   kernels use int8 IMMA and decode attention is `sparse_attn_tile` with no MMA.
2. Sum their time in real traces, and separately the part that ran while GPU0's PCIe link was idle (time that is not
   hidden behind the expert stream).
3. Bound the saving at speedup s with `saved = time x (1 - 1/s)`: the low end counts only link-idle HMMA time, the
   high end all of GPU0's HMMA time.

| Trace | Prefill wall | GPU0 busy / link busy | FP32-acc HMMA on GPU0 (link idle) |
|---|---|---|---|
| lp3000: 3000-token prompt, hugepage arena | 4.94 s | 3.67 / 3.09 s | 1.43 s, 39% of GPU0 busy (0.38 s) |

At s = 1.5 that gives 0.13-0.48 s (2.5-9%) on the 3000-token prefill and 35-146 ms (2-8%) on a ~300-token server turn;
at s = 2, 0.19-0.71 s (4-14%). A ~60-token turn gains about nothing: its GEMMs have M around 60, below the ~76
FLOP/byte where a 3090's FP32-accumulate GEMM turns compute-bound.

## Why it fits the hardware and the model

It is specific to GeForce GA102 (3090, 3090 Ti) and to kernels that accumulate FP16/BF16 products in FP32. Engines
that run prefill through FP16-accumulate or int8 paths gain nothing. It pays most where prefill is compute-bound:
Strata on four 3090s with the whole model resident. dsx's prefill on the test machine streams non-resident experts over PCIe to
GPU0 (about 100 GB per 4K chunk at ~75% of 24.7 GB/s), so much of its GEMM time hides behind the stream.

## Results

| Who | Conditions | Result |
|---|---|---|
| gpu-unlock issue [#1](<https://github.com/Zagitta/gpu-unlock/issues/1>) | 3090 Ti, Ubuntu kernel 7.0, modified 610.43.02 driver, dense FP32-acc GEMM | FP16 87 -> 118, BF16 87 -> 157, TF32 43 -> 83 TFLOPS, no Xids |
| gpu-unlock issue [#3](<https://github.com/Zagitta/gpu-unlock/issues/3>) | patched 6.14 kernel | ~60 -> 90 TFLOPS |
| @superalesha (tweet) | 4x RTX 3090, Strata, Qwen3.8-Flash-Next | BF16 tensor 82 -> 155 TFLOPS, cuBLAS 64 -> 99, prefill +10-12%, byte-identical outputs |
| HW Tuning estimate | the test machine, model not trace | 0-5% on 4K-8K prefill, ~0 short prompts, decode 0 |
| dsx budget from traces | the test machine 2x3090, 230 W cap, lp3000 and srvturn traces | 2.5-9% on 3000-token prefill, 2-8% on ~300-token turns, 0 decode |

The planned confirm step was a cuBLAS FP16 -> FP32 GEMM at a prefill shape (M = 3000, K = 5120) before and after, one
process per config at 230 W, then re-tracing lp3000 and srvturn, with a kill if the GEMM speedup was under 1.2x or
the 3000-token prefill under 2% faster. It never ran: the lever was dropped, not scheduled (budget-102.md line 7).

## Tradeoffs and pitfalls

- **Bound it from traces, not from a model.** HW Tuning's first estimate (0-5%) assumed prefill is PCIe-bound. The
  traces showed GPU0's link idle for about 2.0 of 5.1 s, so compute is partly on the critical path and the real bound
  was higher (2.5-9%).
- **Platform versions.** Every report used driver 610/615 and kernels >= 7.0. On kernels 6.15 and older a
  never-POSTed card stays in PCI power state UNKNOWN and the claim step fails; issue [#3](<https://github.com/Zagitta/gpu-unlock/issues/3>) carries an unmerged
  `pci_set_power_state(D0)` patch. the test machine was upgraded from driver 580 to 615 and an HWE 7.0 kernel to remove both
  blockers; the 580 and 615 packages clashed, and 580 had to be removed first.
- **Cold boot only.** A full power cycle per boot; a warm reboot does not re-unlock. Recovery after an Xid or GPU reset
  was not tested and would likely relock the card. A failed partial unlock holds its DMA buffers until power-off.
- **Power cap.** The unlock does not raise power limits, so tensor-heavy work hits the 230 W cap sooner; that is why
  unlocked GEMMs land near 90-99 TFLOPS rather than 142.
- **Risk.** Bricking risk is low because the ROM is never written; the realistic failure is a box that will not boot
  after initramfs or command-line changes (remove the parameter at the GRUB edit screen).
- Only FP32-accumulate FP16/BF16 paths change. Check SASS for `HMMA.*.F32` before expecting anything.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [WildFlash1st/cmp90hx-unlock](<https://github.com/WildFlash1st/cmp90hx-unlock>)
- [Zagitta/gpu-unlock](<https://github.com/Zagitta/gpu-unlock>)
- [RTX 3090 Ti support: minimal device-ID extension](<https://github.com/Zagitta/gpu-unlock/issues/1>)
- [Fix for older kernels.](<https://github.com/Zagitta/gpu-unlock/issues/3>)
- [NVIDIA AMPERE GA102 GPU ARCHITECTURE](<https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf>)
- [Post by @superalesha](<https://x.com/superalesha/status/2112894407036809562>)

## Related techniques

- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [Predicted gain, confirming measurement and kill line per lever](<../methodology/predict-confirm-kill-lever-budget.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [Prefill expert streaming split across every fast host link](<../offload-memory/prefill-expert-streaming-across-multiple-host-links.md>)

<!-- END GENERATED REFERENCES -->
