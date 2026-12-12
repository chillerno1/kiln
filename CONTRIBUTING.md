# Contributing to `kiln`

`kiln` is engineered around a strict rule: **zero external dependencies, static single-command-buffer GPU execution, and physics-gated empirical optimization.**

## Optimization & Kernel Contribution Workflow

Before submitting a kernel change or new engine under `engines/<family>/`, follow the procedure in [`kb/SKILL.md`](./kb/SKILL.md):

1. **Establish the Hardware Roofline (`kiln bench-hw`):**
   - Measure non-zero streaming copy bandwidth (`GB/s`) and `FP16`/`BF16`/`INT8` Metal 4.0 NAX compute (`TFLOP/s` / `TOP/s`) on the target Apple Silicon chip.
2. **Consult `kiln kb` & [`kb/TRAPS.md`](./kb/TRAPS.md):**
   - Run `./zig-out/bin/kiln kb "<topic>"` to check existing `[NATIVE-METAL4]`, `[TIER-A]`, and `[NEGATIVE/REJECTED]` technique cards before writing shader code.
3. **Pass the Static Pipeline Gate (`PipelineInfo.checkGate`):**
   - Verify `max_threads_per_threadgroup`, 32-lane SIMD width, and static threadgroup SRAM allocation at pipeline creation time.
4. **Measure with Paired `A-B-B-A` Non-Zero Flush (`core.bench.pairedAbba`):**
   - Sequential `before -> after` timings are not accepted due to thermal drift and hardware zero-page compression. Use `pairedAbba` with non-zero SLC flush buffers and require gains exceeding `max(1%, 2 * aa_noise_ratio)`.
5. **Clear All Verification Gates:**
   - `zig fmt --check build.zig build_support.zig kiln.zig main.zig core engines/gateway.zig engines/registry.zig`
   - `zig build test -Doptimize=ReleaseFast --summary all`
   - Bit-exact tokenizer parity, golden reference parity, and `200/200` bit-locked speculative equivalence (`d=0 == d=k == auto`).

## Privacy, Docs & Repository Hygiene

Never commit hardcoded local paths (`/Users/...`, `/home/...`), machine hostnames, personal identifiers, model weight blobs, non-noreply commit emails, or unstripped binaries. All model directories must be configured through CLI flags or `KILN_*` environment variables.

When adding or renaming engines, served model IDs, or CLI flags, update [`README.md`](./README.md), [`engines/README.md`](./engines/README.md), and `core/harness/docs.zig` in the same change.

Enable the repository pre-push gate once per clone and run both the privacy and documentation checks before pushing:

```sh
git config core.hooksPath tools/hooks
zig build check-privacy
zig build check-docs
```
