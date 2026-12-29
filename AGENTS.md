# `kiln` Agent Guide

Zig 0.17.1 + Metal 4.0 (NAX) local inference monorepo on Apple Silicon Unified Memory (UMA), zero external dependencies.

- **Playbook & Knowledge Base**: Follow [.agents/skills/kiln-kb/SKILL.md](.agents/skills/kiln-kb/SKILL.md) (also at [kb/SKILL.md](kb/SKILL.md)) and check [kb/TRAPS.md](kb/TRAPS.md) before editing kernels. Query `./zig-out/bin/kiln kb "<topic>"` for Metal 4.0 / UMA cards.
- **Roofline & Theory**: Read [THEORY.md](THEORY.md) (and `engines/<family>/THEORY.md` where present). Measure host ceilings first via `zig build bench-hw` (non-zero buffers; never trust zero-filled bandwidth).
- **Kernel & Bench Discipline**: Enforce `PipelineInfo.checkGate`, keep single-command-buffer zero-malloc execution, and benchmark only with order-swapped `A-B-B-A` non-zero SLC flush (`core.bench.pairedAbba`).
- **Build & Test**:
  - `zig build -Doptimize=ReleaseFast`
  - `zig build test -Doptimize=ReleaseFast --summary all`
- **Verify & Hygiene Gates** (run before merging or recording runs via `--ledger <file>.jsonl`):
  - Engine `verify` checks (tokenizer parity, golden logits/waveforms, `200/200` bit-locked speculative equivalence).
  - `zig fmt --check build.zig build_support.zig kiln.zig main.zig core engines/gateway.zig engines/registry.zig`
  - `zig build check-privacy` and `zig build check-docs` (update `README.md`, `engines/README.md`, and `core/harness/docs.zig` when changing engines or CLI flags).
