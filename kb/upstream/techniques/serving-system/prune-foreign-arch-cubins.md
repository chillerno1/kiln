---
id: prune-foreign-arch-cubins
name: Prune cubins for other GPU architectures from the serving runtime
category: serving-system
secondary_categories:
  - hardware-os
summary: Derive a runtime profile for one GPU architecture (sm_89) by deleting the prebuilt
  FlashInfer cubins compiled for every other architecture, so the runtime artifact that each fresh
  host downloads and extracts is smaller.
hardware:
  - L40S (sm_89)
  - L4 (sm_89)
hardware_features:
  - per-architecture cubins in prebuilt kernel packages
model_features: []
models:
  - Qwen3.5-0.8B BF16
bottleneck: other
related:
  - per-arch-native-build-targets
  - runtime-env-from-object-storage
  - prebaked-compile-cache-per-gpu
  - object-store-shard-splitting
  - trim-vllm-startup-warmups
  - hydration-dirty-page-writeback-throttling
projects:
  - project: switchyard
    status: default
    date: 2026-10-10
    result: 42,704 cubin files (6,546,167,652 bytes on disk) removed; compressed transfer 5,432,616,775
      -> 4,975,192,841 bytes (-457 MB, 8.42%); post-gate startup 30.119 -> 26.097 s on the checked
      vLLM Qwen3.5-0.8B workload
lineage:
  origin: Original to Switchyard (Codex agents working for the project team); no external source is
    cited in the repo doc or the commit.
  credit:
    - the project team (Switchyard direction)
    - Codex agents (implementation)
  confidence: medium
  source_urls: []
---

## What it does

A Python serving runtime (vLLM plus FlashInfer, Torch, Triton and their wheels) ships prebuilt GPU kernels for many
architectures at once. FlashInfer's `flashinfer_cubin` package alone holds tens of thousands of cubins, one set per SM
version. Switchyard ships that runtime to every freshly rented GPU host as compressed shards, so every byte of it is
downloaded, decompressed and written to disk on every cold start.

When a fleet profile only ever runs on one architecture, the kernels for the others are dead weight. Switchyard's
"scoped SM89 runtime" is a derived runtime artifact for Ada GPUs (L40S, L4) with every non-sm_89 cubin payload
removed from the pinned `flashinfer_cubin/cubins` tree.

## How it works

The bake step (`scripts/serving-comparison/runtime-profile.py`) starts from the full, pinned runtime artifact and:

1. Walks the cubin directories (and inspects fatbins) and selects the payload files whose target architecture is not
   the profile's target.
2. Removes only those payload files. Package code, Python bytecode, native libraries, compiler tools, headers,
   checksums and directory paths stay as they were, so imports and path-based lookups behave identically.
3. Recompresses into new runtime shards and records a new outer runtime/cache identity that names its source artifact
   and this derivation, so the scoped runtime can never be mistaken for the full one.
4. Keeps the original compiler-cache prefix working: the launcher creates a checked alias to the original cache path in
   the fresh worker and refuses to replace a directory owned by another tree.

The profile is then validated, not assumed. Offline checks covered imports, timestamp-independent bytecode, C++
compilation, Ada CUDA compilation with CURAND headers and audio decoding with networking disabled. A fresh GPU run with
Torch AOT required, FlashInfer JIT and downloads disabled and checksum verification on completed all 222 calls with all
nine literal checks correct. A file-access audit saw FlashInfer package bytecode reads but no cubin payload reads,
which is the actual proof that the removed files were unused for that workload.

## Why it fits the hardware and the model

Fleets that pin a GPU type per profile (one model profile on L40S, another on H100) only ever execute kernels for that
SM. The fit depends on the engine configuration as well as the GPU: the checked workload used vLLM's ordinary
FlashAttention 2 backend (`FLASH_ATTN` in the native logs) with no speculative decoding, so it never loaded a FlashInfer
cubin at all. A profile that uses FlashInfer attention, sampling or MoE kernels needs the sm_89 cubins kept and must be
re-audited.

## Results

| Measure | Full runtime | Scoped SM89 runtime |
|---|---:|---:|
| Non-sm_89 cubin payload files | 42,704 | 0 |
| On-disk size of those files | 6,546,167,652 bytes | 0 |
| Compressed runtime transfer | 5,432,616,775 bytes | 4,975,192,841 bytes (-457,423,934, -8.42%) |
| Model gate to verified inference | 30.119 s | 26.097 s (post-gate startup) |

Conditions: Switchyard agent hydration of a vLLM runtime for Qwen3.5-0.8B BF16, measured by Switchyard on 2026-10-10.
The scoped launch's own milestones were runtime publication at 26.61 s, model publication and gate release at 30.78 s
and verified inference at 56.88 s; scheduled arrival to first content was 62.79 s. The two startup intervals come from
separate single runs on different fresh hosts, and the agent version also changed between them, so the Switchyard doc
explicitly declines to attribute the 4.0 s (and the 11.7 s earlier first content) to pruning alone. A matched control
with the same agent and controller was stopped before allocation, so no matched-repeat speedup is claimed.

The disk saving (6.55 GB) is far larger than the transfer saving (457 MB) because cubins compress well. In the scoped
run, raw reception telemetry showed all 4,975,192,841 bytes received in 22.40 s and extraction finishing 16 ms later
(buffer high-water mark 749,007,400 bytes), so that run did not show a sustained extraction bottleneck. The fewer bytes
written per host still matter because Switchyard later found that dirty-page writeback throttling, not the network,
dominated hydration on other runs (see [hydration-dirty-page-writeback-throttling](<./hydration-dirty-page-writeback-throttling.md>)).

## Tradeoffs and pitfalls

- The profile is bound to the exact tested engine configuration (Qwen3.5-0.8B BF16, FlashAttention backend, no
  speculative decoding). The Switchyard doc says plainly that it is not a general FlashInfer runtime profile for other
  hardware or kernels. Each new configuration needs its own access audit.
- Disabling FlashInfer JIT and downloads during validation is essential: otherwise a missing cubin is silently
  rebuilt or fetched at runtime and the test passes while cold start gets slower.
- Keep the derived artifact's identity separate from the full runtime's, or a cache keyed by runtime identity can mix
  them.
- Do not rename or move directories when pruning; some packages locate kernels by path and the compiler cache is
  keyed by path prefix.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Split giant checkpoint shards into ~5 GB parts for object-store downloads](<./object-store-shard-splitting.md>)
- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<./hydration-dirty-page-writeback-throttling.md>)

<!-- END GENERATED REFERENCES -->
