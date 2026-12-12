## Summary
<!-- What mechanism or engine does this PR add or optimize? -->

## Pre-Declared Roofline & Hypothesis
- **Binding Resource:** `bandwidth` | `nax_compute` | `launch_latency` | `sram_occupancy`
- **`kiln kb` Cards Consulted:**
- **Predicted Gain & Kill Threshold:**

## Verification Gates
- [ ] `zig fmt --check` passes on modified Zig files
- [ ] `zig build test -Doptimize=ReleaseFast --summary all` passes (`0` failures)
- [ ] `zig build check-privacy` passes (`0` findings)
- [ ] `zig build check-docs` passes (`0` findings)
- [ ] `PipelineInfo.checkGate` passes with zero stack spills
- [ ] Paired order-swapped `A-B-B-A` non-zero flush timings recorded (if performance change)
- [ ] Golden reference / `200/200` bit-locked speculative equivalence verified (if kernel/decode change)
