---
id: dram-refresh-frequency-tuning-cpu-experts
name: DDR4 frequency and refresh (tRFC/tREFI) tuning for RAM-bound CPU experts
category: hardware-os
secondary_categories:
  - cpu-kernels
  - offload-memory
  - methodology
summary: When CPU-resident MoE experts run at the DRAM ceiling, recover the ~7% of rank time that
  JEDEC/XMP refresh wastes (tighter tRFC, longer tREFI) and raise DDR4 frequency in Gear 1, and
  estimate the decode gain by scaling only the CPU-expert fraction of token time with bandwidth;
  planned on the test machine, not applied.
hardware:
  - i7-12700K (Alder Lake IMC), MSI PRO Z690-A DDR4
  - 4x32 GB dual-rank DDR4-3200 (Micron 16 Gb dies, Corsair)
  - 2x RTX 3090 (sm_86) on the test machine
hardware_features:
  - DDR4 refresh timings tRFC / tREFI
  - Alder Lake memory controller Gear 1 / Gear 2, 1N / 2N command rate
  - MCHBAR register reads (QCLK ratio, SC_GS_CFG command stretch)
  - SPD over ee1004
model_features:
  - MoE routed experts executed on the CPU
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - cpu-rapl-cap-and-cpu-temp-pump-curve
  - hardware-tuned-cpu-expert-host-avx512-ddr5
  - dram-contention-ceiling-host-expert-streaming
  - cpu-gpu-split-of-ram-resident-experts
  - expert-deferral-one-layer-late
  - t16-trellis-avx-vnni-fused-decode-gemv
projects:
  - project: other:hw-tuning
    status: planned
    date: 2026-10-21
    result: Measured 43.2 GB/s peak read (8 threads), 84% of 51.2 GB/s; predicted 29.5 -> ~31.5 tok/s
      dsx decode (+7%) at 3600 Gear 1 2N plus refresh tuning; not applied
  - project: dsx
    status: planned
    date: 2026-10-21
    result: +4-7% decode without expert deferral, +3-5% with --defer-rank 3 (35.7 tok/s baseline);
      +8-14% predicted if the RAM-bound T16 CPU kernels land
lineage:
  origin: Standard DDR4 overclocking practice (refresh-timing tuning, Gear 1 frequency limits on Alder
    Lake) gathered by the HW Tuning session from TechPowerUp, TechSpot and overclock.net reports;
    the decode-gain model (scale only the CPU-expert share of token time) is original to the dsx
    work. @joaosump's heavily overclocked DDR5 dsx-based engine was the motivating comparison.
  credit:
    - overclock.net community
    - TechPowerUp
    - TechSpot
    - "@joaosump (Vieirowski)"
    - HW Tuning session
    - the project team
  confidence: high
  source_urls:
    - https://flashmyboard.com/mb/MSI_PRO_Z690-A_DDR4
    - https://www.overclock.net/posts/28899254
    - https://www.overclock.net/threads/chasing-the-40s-alder-lake-z690-12700k-build-help-needed.1795825/
    - https://www.techpowerup.com/review/intel-core-i9-12900k-alder-lake-ddr4-vs-ddr5/7.html
    - https://www.techspot.com/article/2402-intel-alder-lake-memory-scaling/
    - https://x.com/joaosump/status/2112469699867120002
---

## What it does

dsx keeps the routed experts that do not fit in the two 3090s in host RAM and runs them on the 12700K. Those CPU
kernels read weights at close to the DRAM ceiling, so the CPU part of each token's time scales with memory bandwidth.
This technique is a plan to buy that bandwidth in the BIOS: cut the time DRAM spends refreshing, and raise the DDR4
clock as far as four dual-rank DIMMs allow in Gear 1. It also gives a method for predicting the decode gain before
touching the BIOS.

## How it works

**Inventory first.** The HW Tuning session read the real running configuration rather than trusting the BIOS screen:
`dmidecode` for the DIMMs, SPD through the `ee1004` driver, and the memory controller's MCHBAR registers for the
live timings. Results on the test machine:

| Source | Value |
|---|---|
| JEDEC profile | 2133 15-15-15-36, 1.2 V, tRFC1 550 ns |
| XMP 2.0 | 3200 16-20-20-38, tRC 58, tRFC1 550 ns (880 clocks), tFAW 22 ns, 1.35 V |
| Running (MCHBAR) | 3200 MT/s (QCLK ratio 24 x 133 MHz), Gear 1, 2N (SC_GS_CFG command stretch = 1), tRFC 880, tREFI 12480 (7.8 us) |
| Measured read bandwidth | 43.2 GB/s peak at 8 threads, 41-42 GB/s at 12-20 threads (84% of 51.2 GB/s) |

**Refresh is the cheap win.** With tRFC 550 ns every 7.8 us, each rank spends about 7% of its time refreshing. A tuned
tRFC of about 300 ns with tREFI 65535 (about 41 us) cuts that under 1%.

**Frequency second.** Alder Lake DDR4 in Gear 1 usually tops out around 3600 (sometimes 4000 with two DIMMs). The
closest community report on this exact board would not boot dual-rank B-die above 3600 Gear 1. So the realistic
target for four dual-rank DIMMs is 3466-3600 Gear 1 at 2N; assume 1N will not work above 3600, and do not use Gear 2,
which adds latency without adding bandwidth.

**Stepwise plan** (REPORT.md steps 2-7):

1. Refresh only, at 3200: tRFC 880 -> 560 (350 ns), tREFI 12480 -> 32768. Test.
2. Then tRFC 480 (300 ns) and tREFI 65535. Test.
3. DDR4-3600, Gear 1, 2N, primaries 18-22-22-42, DRAM 1.40 V, VCCSA 1.25 V, VDDQ/TX 1.30 V.
4. Re-apply tRFC in nanoseconds at the new clock (300 ns at 3600 = 540 clocks) and tREFI 32768-65535.
5. Validate each step: memtest86+, `stressapptest -M 100000 -s 3600 -W`, y-cruncher, `journalctl -k` for
   machine-check errors, and dsx's own KL eval against the FP8 reference (any KL change means corruption). Re-test
   in a warm room, because refresh errors depend on temperature.
6. Measure with `[local path] 16` and dsx decode on the 3K prompt.

**Decode-gain model.** Without expert deferral, dsx spends about 0.4 ms per layer, roughly 16 ms of a ~34 ms token,
waiting on CPU experts. A bandwidth gain shrinks only that part:

| Change | Bandwidth | Decode (29.5 tok/s now, no deferral) |
|---|---|---|
| 3200, tRFC ~300 ns + tREFI 65535 only | ~45 GB/s (+3-5%) | ~30 tok/s (+2%) |
| 3600 Gear 1 2N, XMP subtimings | ~47 GB/s (+9%) | ~30.8 tok/s (+4%) |
| 3600 Gear 1 2N + tRFC/tREFI | ~49-50 GB/s (+14-16%) | ~31.5 tok/s (+7%) |

With `--defer-rank 3` (35.7 tok/s), more CPU time is already hidden behind GPU work, so the predicted gain falls to
+3-5%. If the RAM-bound T16 CPU kernels landed, the CPU share would grow and the predicted gain would rise to +8-14%.

## Why it fits the hardware and the model

It only pays when the CPU expert kernels are bandwidth-bound. dsx's Q-format expert kernels on the test machine were at 84% of
theoretical bandwidth, so they qualify. Some IQ formats run at only 28-39 GB/s because they are compute-bound on
decode, and those would gain little. MoE models with a large CPU-resident expert set (V4.1-Flash has 384 routed
experts plus one shared expert per layer, top-6, over 40 layers) are the case where host DRAM sits on the critical path.

## Results

Not applied. BIOS changes on the test machine need the project team at the machine, and the plan stayed on the shelf. The only measured number
is the baseline (43.2 GB/s peak, 84% of theoretical). The comparison that motivated it: @joaosump's dsx-based engine
on overclocked 2x64 GB DDR5 at 6200-6600 has about twice the test machine's bandwidth and decoded 37.5 tok/s against the test machine's 31.5
at the time.

## Tradeoffs and pitfalls

- Aggressive tREFI on hot dual-rank DIMMs can cause silent data corruption on a 24/7 box. That is why dsx's KL eval is
  in the validation list: a corrupted bit in an expert weight shows up as a KL change long before a crash.
- 1N command rate fails above 3600 with four dual-rank DIMMs on 12th gen; Gear 2 trades latency for nothing.
- tRFC is set in clocks in the BIOS but the requirement is in nanoseconds; re-derive it after every frequency change.
- The gain model scales only the CPU-expert time. Scaling whole-token time by bandwidth would overstate the win by
  roughly 2x on this split.
- Bandwidth gains only reach formats that are bandwidth-bound; profile the CPU expert kernels first.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MSI PRO Z690-A DDR4 BIOS - Analysis, Alerts & Downloads](<https://flashmyboard.com/mb/MSI_PRO_Z690-A_DDR4>)
- [Overclocking ADL - 12900k etc results, bins and discussion](<https://www.overclock.net/posts/28899254>)
- [Chasing the 40's..... alder lake z690 / 12700k...](<https://www.overclock.net/threads/chasing-the-40s-alder-lake-z690-12700k-build-help-needed.1795825/>)
- [DDR4 vs. DDR5 on Intel Core i9-12900K Alder Lake Review](<https://www.techpowerup.com/review/intel-core-i9-12900k-alder-lake-ddr4-vs-ddr5/7.html>)
- [Best RAM for Intel 12th-Gen Core: DDR4 vs. DDR5](<https://www.techspot.com/article/2402-intel-alder-lake-memory-scaling/>)
- [Post by @joaosump](<https://x.com/joaosump/status/2112469699867120002>)

## Related techniques

- [CPU RAPL power cap and CPU-temperature-driven AIO pump curve for sustained CPU-expert decode](<./cpu-rapl-cap-and-cpu-temp-pump-curve.md>)
- [Hardware-tuned CPU-expert host: AVX-512 kernels, overclocked DDR5, O_DIRECT hugepage arena](<../cpu-kernels/hardware-tuned-cpu-expert-host-avx512-ddr5.md>)
- [Measured DRAM-contention ceiling for RAM-to-GPU expert streaming](<../offload-memory/dram-contention-ceiling-host-expert-streaming.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [T16 trellis GEMV on AVX-VNNI with decode fused into vpdpbusd](<../cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md>)

<!-- END GENERATED REFERENCES -->
