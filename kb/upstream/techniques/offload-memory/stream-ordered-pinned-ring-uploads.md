---
id: stream-ordered-pinned-ring-uploads
name: Stream-ordered async uploads from a pinned ring instead of pageable memcpy
category: offload-memory
secondary_categories:
  - serving-system
  - low-level-gpu
  - methodology
summary: A synchronous host-to-device copy from pageable memory is not ordered with non-blocking
  streams and can return before its DMA lands, so per-step tables uploaded that way race the kernels
  that read them; upload them with async copies on the consuming stream from a pinned ring whose
  regions map to distinct device regions and are reused only after a sync.
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3)
  - any CUDA GPU
hardware_features:
  - non-blocking streams (cudaStreamNonBlocking / hipStreamNonBlocking)
  - pageable vs pinned host memory
  - hipMemcpyAsync / cuMemcpyHtoDAsync
model_features:
  - per-chunk job descriptor tables for grouped MoE prefill GEMMs
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - pinned-staging-for-per-token-h2d-inputs
  - stream-ordered-pool-for-transient-buffers
  - async-pdl-race-bug-classes
  - golden-reference-kernel-parity-gates
  - binary-image-parity-harness
  - host-launch-bound-diagnosis
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: fixed a race where prefill's wo_b GEMM output was all zeros; with pinned async uploads (plus
      an hc_mix_t change in the same commit) 4K prefill on one MI325X went 773 -> 1,658 tok/s,
      removing ~1.5 s of host blocking per prompt
  - project: sass
    status: default
    date: 2026-10-13
    result: fixed false run-to-run mismatches between identical kernels (q8_0_1) in the parity harness;
      with stream-ordered copies or a context sync after uploads, all configs exact
lineage:
  origin: "Original to the project's projects: the dsx-amd session found it while bisecting a prefill
    mismatch on a rented MI325X, and the sass-lab harness agent found the same race on CUDA. The
    underlying semantics are documented CUDA/HIP behaviour (legacy synchronous copies from pageable
    memory and non-blocking streams)."
  credit:
    - dsx AMD session (DSX Dev 3)
    - sass-lab harness agent
  confidence: high
  source_urls: []
---

## What it does

Engines often build small per-step descriptor tables on the host (which expert, which rows, which tile goes to which
block) and copy them to the GPU just before the kernel that reads them. If that copy is a plain synchronous
`hipMemcpy` / `cuMemcpyHtoD` from a heap buffer while the kernels run on a non-blocking stream, there is no ordering
between the copy and the stream: a copy from pageable memory can return before its DMA has landed, and a non-blocking
stream does not wait for legacy-stream work. Two failure modes follow. The kernel may read a half-written table, and a
later upload may overwrite a table an earlier, still-queued kernel is about to read. The fix is to make every upload a
stream-ordered async copy on the consuming stream, sourced from pinned memory, and to stage successive uploads in
distinct regions of a ring so no in-flight table is overwritten.

## How it works

dsx's AMD prompt path (`amd/src/prefill.rs`) launches grouped expert GEMMs (`mm` / `mm2`) driven by an `MmJob` table
and a packed block list (`(job << 20) | (row_block << 8) | tile_block` per block). The final design:

```rust
const RING: usize = 192 << 20;           // 192 MB
// device: jobs = g.alloc(RING); host: pin = g.host_alloc(RING) (pinned)
let need = round_up(jb.len(), 256) + blk.len() * 4;
let mut o = pf.ring.get();
if o + need > RING { g.sync()?; o = 0; }  // reuse regions only after the stream is idle
copy jb, blk into pin[o..]                 // host writes into pinned staging
g.htod_async(jobs.at(o), pin.add(o), ...)  // same offsets on the device side
g.htod_async(jobs.at(o + jb_aligned), pin.add(o + jb_aligned), ...)
pf.ring.set(o + need);
g.launch("mm", blocks, ..., &[jobs.at(o), jobs.at(o + jb_aligned), ...]);
```

The device buffer has the same size as the pinned ring and each upload lands at its own offset, so a kernel queued
earlier still reads its own table while later tables are being copied. The ring wraps only after a full stream sync.
Because the source is pinned, `hipMemcpyAsync` is truly asynchronous and the host never blocks on it; with pageable
sources the host stalled on every upload, so CPU and GPU never overlapped.

The fix went in two steps on 2026-10-18. First `g.htod(...)` became `g.htod_async(...)` from the pageable `Vec` (comment:
"an earlier mm launch on the stream may still read the previous table"), which fixed correctness. Then, about an hour
later, the pinned 192 MB ring (commit [revision omitted]) removed the host blocking that pageable async copies still cause.

In sass-lab's parity harness the same race appeared on CUDA: identical kernels gave run-to-run differences
(q8_0_1 mismatches) because pageable `cuMemcpyHtoD` returned before its DMA landed and the kernels ran on a
pocket-engine-style non-blocking stream. The harness switched to stream-ordered async copies (a context sync after
uploads also made every config exact). pocket-engine itself stages uploads through pinned memory on its stream.

## Why it fits the hardware and the model

MoE prefill builds a new job table per layer per chunk, so there are hundreds of small uploads per prompt; on MI325X
those pageable uploads cost ~1.5 s of host time per 4K prompt. Non-blocking streams are used to avoid implicit
synchronization with the legacy default stream, which is exactly what removes the ordering a synchronous copy would
otherwise get. Pinned memory is what lets the DMA engine read the source asynchronously.

## Results

| Project | Setup | Result |
|---|---|---|
| dsx (AMD) | one MI325X, V4.1, prefill | wo_b output silently all zeros -> correct after `htod_async` |
| dsx (AMD) | 4K prompt, after [revision omitted] (pinned ring + `hc_mix_t` once per token) | 773 -> 1,658 tok/s prefill; the session attributed the gain to removing host overhead, but the two changes were not measured separately |
| sass-lab | CUDA parity harness | false mismatches gone; all configs exact |

## Tradeoffs and pitfalls

- The symptom is rarely a crash. dsx-amd saw one GEMM's output become all zeros while its input matched the
  reference; sass-lab saw nondeterministic mismatches between identical kernels. Suspect host uploads whenever a
  kernel's result changes run to run or is zero while its inputs are right.
- `hipMemcpyAsync` from pageable memory fixes ordering but still blocks the host, so it is only half the fix.
- A pinned staging buffer that is reused before the queued copy and kernel finish reintroduces the overwrite race; use
  distinct ring regions and wrap only after a sync (or per-region events).
- `CUDA_LAUNCH_BLOCKING` serializes kernels, not async copies, so it can move the fault to whatever synchronizes next
  (HyperQwen's WSL2 offload debugging hit this).
- Size the ring for the largest prompt's tables; dsx-amd uses 192 MB and asserts at most 1,024 jobs per launch.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Pinned staging buffers for per-token host-to-device inputs](<./pinned-staging-for-per-token-h2d-inputs.md>)
- [Stream-ordered memory pool for per-prefill buffers](<./stream-ordered-pool-for-transient-buffers.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<../methodology/binary-image-parity-harness.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)

<!-- END GENERATED REFERENCES -->
