---
id: kv-streaming-resident-window
name: "KV streaming: full KV in host RAM with only the attended window resident in VRAM"
category: offload-memory
secondary_categories:
  - kv-cache
  - prefill-batching
summary: For long contexts, keep the whole KV cache in host RAM (about 13.7 KB per token for
  Qwen3.8-Flash-Next) and only a resident window of the cells attention reads most in VRAM, so the
  freed VRAM holds more experts; an opt-in prefetch uploads the next attention layer's cached prefix
  on a side stream while the current layer computes.
hardware:
  - consumer NVIDIA GPUs (sm_60-sm_121)
  - AMD HIP (gfx11/gfx12)
  - 2x modified RTX 3080 20 GB (sm_86) on PCIe 3.0 (prefetch validation)
hardware_features:
  - pinned host memory
  - async copy on a separate CUDA stream
  - CUDA events (release / ready)
model_features:
  - hybrid attention with few full-attention layers
  - sparse attention that reads a subset of cells
  - MoE with a VRAM expert cache
models:
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - elastic-kv-shared-with-expert-cache
  - adaptive-gpu-expert-cache
  - multi-session-prefix-cache-host-parking
  - hicache-host-kv-pool-sizing
  - stream-ordered-pinned-ring-uploads
  - side-stream-graph-branches
  - vram-budget-planning-and-fit-checks
projects:
  - project: other:strata
    status: default
    date: unknown
    result: "KV prefetch on 2x RTX 3080 20 GB, IQ3_S, 131,072 context, 32,768 resident cells: prefill
      32K 16.989 -> 16.082 s, 64K 32.604 -> 31.259 s; no 8K or decode gain"
lineage:
  origin: Strata (Niko1221 / @coldniko, MIT). The KV prefetch overlap was contributed by a Strata
    contributor whose validation engine was official v0.1.38 plus reviewed architectds/Strata
    changes, ported to official main 99f3dbd.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
    - architectds/Strata fork
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

On a consumer GPU serving a big MoE, the KV cache for a 128K-262K context competes with the expert cache for VRAM.
Strata's KV streaming moves the full KV to host RAM and keeps only a resident window in VRAM, by default 32,768 cells,
holding the part attention reads most. More VRAM is then left for experts. The rest of the KV is uploaded from RAM
when a layer needs it. For prefill, where each attention layer reads its whole cached prefix, an opt-in prefetch
overlaps the next layer's upload with the current layer's compute.

## How it works

**Placement.** `--kv-streaming on|off|auto` with `--kv-resident N` cells (default 32768). Host KV costs about 13.7 KB
of RAM per context token for Qwen3.8-Flash-Next, 1.7 GB at 128K. Setup turns it on from 64K context when RAM has
room; `on` overrides the RAM test with a note. It is never enabled under WSL, where the NVIDIA driver pins only about
1 GB, so there the KV stays in VRAM and experts are copied from unpinned RAM. Strata's docs describe what is resident
("the part attention reads") but not the selection policy; the engine code was not read for this page.

**Prefill prefetch** (`STRATA_KV_PREFETCH=1`, off by default). Without it, prefill uploads each attention layer's
cached prefix on the compute stream and the GPU waits. With it, the next attention layer's upload starts on a separate
stream while the current layer computes. It reuses the existing staging pool, so no second KV buffer is allocated.
Ordering uses two events per stage:

- a **release event** recorded after the last reader of a staging slot, which the copy stream waits on before
  overwriting that slot;
- a **ready event** recorded after the upload, which the next attention consumer waits on.

Early returns drain pending copies before the caller can refill borrowed expert slots (the staging pool shares
memory with expert-cache loans), and relayout and destruction also drain the copy stream.

## Why it fits the hardware and the model

Qwen3.8-Flash-Next has only 12 full-attention (QSA) layers out of 48 and its sparse attention reads a subset of cells
during decode, so a resident window covers most decode reads and host KV is small per token. The cost lands in
prefill, which reads every cached cell of every attention layer; that is why the prefetch helps long cold prompts and
not decode. On a card big enough to hold full KV and all hot experts, streaming only adds PCIe traffic.

## Results

Strata's prefetch validation: two modified RTX 3080 20 GB cards (sm_86, CUDA 13.1, Linux), Xeon E5-2686 v4, about
94 GiB RAM, PCIe 3.0 without peer access, 17 expert-pool workers, Qwen3.8-Flash-Next IQ3_S, 131,072-token context,
INT8 KV, 32,768 resident cells, A-B-B-A with two observations per arm, all 20 JSON checks passed.

| Cold input | Serial prefill | Overlapped prefill | Serial request | Overlapped request |
|---|---:|---:|---:|---:|
| 8K | 5.013 s | 5.025 s | 6.727 s | 6.726 s |
| 32K | 16.989 s | 16.082 s | 18.468 s | 17.559 s |
| 64K | 32.604 s | 31.259 s | 34.354 s | 32.775 s |

Prefill fell 5.3% at 32K and 4.1% at 64K. GPU power limits stayed at 250 W and 280 W, with medium thinking (2,048-token
reasoning cap, 8,192-token output cap). Profiling showed about 939 ms (32K) and 1,553 ms (64K) of serial KV-stage wait moving off the critical path; the copies
still run. There was no useful 8K gain and no decode gain. The VRAM freed for experts by KV streaming itself is not
quantified in the docs we read.

## Tradeoffs and pitfalls

- Host RAM: about 13.7 KB per context token, on top of the pinned expert arena.
- Needs pinned host memory; under WSL the driver's ~1 GB pin limit rules it out.
- The prefetch timings came from an isolated historical engine (v0.1.38 plus architectds/Strata changes), not from
  the pure-upstream port; the doc claims no pure-upstream speedup and no bitwise numerical parity yet, and HIP is
  unvalidated. The doc keeps the change as a draft until pure-upstream long-context, cancellation and image-history
  tests pass.
- KV streaming excludes Strata's `--kv-grow`, which needs the whole KV in VRAM (see
  [elastic-kv-shared-with-expert-cache](elastic-kv-shared-with-expert-cache.md)).
- Sharing the staging pool with expert-cache loans means every early return must drain pending copies before those
  slots are refilled, or a copy can overwrite a slot that was handed back to the expert cache.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<./elastic-kv-shared-with-expert-cache.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [Sizing the hierarchical host KV pool to host RAM](<../kv-cache/hicache-host-kv-pool-sizing.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<./stream-ordered-pinned-ring-uploads.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)

<!-- END GENERATED REFERENCES -->
