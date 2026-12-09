---
id: cuda-graph-lifetime-safety-rules
name: CUDA graph capture and lifetime safety rules
category: launch-fusion
secondary_categories:
  - methodology
  - serving-system
summary: A captured CUDA graph holds raw pointers to every buffer it touched, including library
  workspaces and its memory pool, and it records only device work, not host-side values; so never
  free or reallocate a captured buffer, keep every captured graph (and its pool) alive, never cache
  per-forward values computed during eager warm-up, and test every patch with graphs on and off on
  identical inputs.
hardware:
  - H200 (sm_90a)
  - H200 SXM 8x NVLink node
hardware_features:
  - CUDA graphs
  - graph memory pools
  - cuBLAS workspace
model_features: []
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - cuda-graph-per-decode-step-shape
  - cuda-graphs-per-verify-width
  - graph-capturable-device-side-params
  - graph-replay-safe-flags-and-dependency-counters
  - graph-safe-custom-w4a16-expert-kernel
  - cuda-graph-executable-ring
  - bitwise-exact-switch-sets
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: fixed the router_ffma crash on the second M shape (illegal address after an earlier graph
      was freed)
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "root-caused two crash classes: a reallocated SP collective-GEMM workspace read after free
      on replay, and a fused verify attention that replayed warm-up sequence lengths (diverged at
      token 1-3 with graphs on, correct with graphs off)"
lineage:
  origin: original to the project's Muse teams (lessons from their own crashes); the underlying
    behavior is documented CUDA graph semantics (pointers are baked in at capture)
  credit:
    - Muse kernel team (bf16proj harness)
    - Muse serving team (Dev A dev-bench subagent; Supervisor lesson 87)
  confidence: high
  source_urls: []
---

## What it does

A CUDA graph is a recording of kernel launches with their arguments frozen: every pointer, every scalar, every
library workspace address. Replaying it later re-runs that device work exactly, with no host code in between. That
is what makes graphs fast, and it is also the source of a family of bugs where the graph and the live program
disagree about memory or about values computed on the host. This page collects the rules the project's Muse teams wrote down
after hitting those bugs, with the crash that taught each one.

## How it works

The rules, each with its mechanism:

1. **Never free or reallocate a buffer a captured graph uses.** That includes buffers the graph did not allocate
   itself, such as a cuBLAS workspace or a collective-GEMM workspace. If an eager pass grows a workspace (frees the
   old one, allocates a bigger one), the next replay reads freed memory. Size captured workspaces once before
   capture, as the maximum over every shape that will be captured, or route oversized shapes to an eager path that
   does not touch the captured buffer.
2. **Keep every captured graph alive for the life of the process (or harness run).** Graphs captured with a shared
   memory pool can own allocations other graphs reference. Freeing an earlier graph can free a cuBLAS workspace
   captured in its pool; the next shape's graph then faults with an illegal address. The fix in the SASS GEMM A/B
   harness was to hold references to every captured graph and its pool until the run ends.
3. **Never cache per-forward values on host objects that outlive a forward.** SGLang's graph runner warms up on the
   same forward-batch object before capture. A value computed and cached during the eager warm-up (here
   `forward_batch._verify_cached_lens`) is not part of the device work the capture records, so every replay uses the
   warm-up's value. Compute such metadata inside the captured region, or write it into a graph input buffer that the
   host refreshes before each replay.
4. **Test every patch with graphs on and graphs off, on the same inputs, including new inputs after capture.** A
   patch that is correct eager can be wrong only under replay (rule 3), and a test that captures and replays the same
   input it captured with will not catch it.
5. **Debug a crash right after a graph replay with `CUDA_LAUNCH_BLOCKING=1` first.** Asynchronous errors surface at
   a later sync, in whatever kernel happens to be running; ask which captured buffers can grow before blaming the
   kernel where the error appeared.

## Why it fits the hardware and the model

Graphs pay off most at small batch, where hundreds of short kernels per step make launch overhead dominant (see
[cuda-graph-per-decode-step-shape](<./cuda-graph-per-decode-step-shape.md>)), and serving stacks capture many shapes at startup and share pools between them
to save memory. Both conditions multiply the number of buffers whose lifetime the graph silently depends on.
Speculative verify paths are especially exposed because they carry per-step metadata (accepted lengths, cached
sequence lengths) that is easy to compute on the host.

## Results

| Incident | Project, date | Symptom | Rule |
|---|---|---|---|
| A/B harness freed earlier graphs between shapes | muse-kernel, 2026-10-23 (commit [revision omitted]) | router_ffma benchmark crashed on its second M shape with an illegal address | 2 |
| SP collective-GEMM workspace grew on an oversized eager pass | muse-serving, 2026-11-13 | next replay read freed memory; crash surfaced in FA3 two syncs later | 1, 5 |
| Fused verify attention patch (attn.diff on SGLang v0.5.23) | muse-serving, 2026-11-12 | matched stock with graphs off at 80K context; with graphs on, illegal memory access after the fourth 16,384-token prefill chunk, and on short prompts output diverged at token 1-3 and collapsed into repetition (22-156 distinct tokens of 200, against 188-199 with graphs off) | 3, 4 |

The attn.diff patch was rejected. The dev-bench report named `_verify_cached_lens` set during eager warm-up as the
likely cause but did not confirm it.

## Tradeoffs and pitfalls

The same class of bug showed up in other the project team engines; each is documented on its own page:

- A stale captured graph crashed a later batched eval on dsx's AMD engine (`DSXA_BGRAPH`); `new_batch` now clears
  captured graphs ([cuda-graph-per-decode-step-shape](<./cuda-graph-per-decode-step-shape.md>)).
- Graph keys must include every host-side choice baked into the capture. In the Nanbeige engine, a key without the
  attention algorithm would silently keep replaying the old kernel ([cuda-graphs-per-verify-width](<./cuda-graphs-per-verify-width.md>)).
- In q4x the graph body is a separate code path from the eager forward; a change that stopped writing
  `hc_normed_bf16` passed eager evals while graph-mode acceptance fell from 5.37 to 2.59 tokens per step
  ([cuda-graphs-per-verify-width](<./cuda-graphs-per-verify-width.md>)).
- In qfnx, `cuCtxSynchronize` and `cublasDestroy` from other threads invalidated an in-progress capture and
  `cuModuleUnload` deadlocked; only the engine-owner thread may touch CUDA ([cuda-graph-per-decode-step-shape](<./cuda-graph-per-decode-step-shape.md>)).
- Any per-step scalar passed by value (position, verify length) is frozen at capture; make it device-resident
  ([graph-capturable-device-side-params](<./graph-capturable-device-side-params.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<./cuda-graphs-per-verify-width.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<./graph-capturable-device-side-params.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [Ring of CUDA graph executables per dedup group (rejected)](<./cuda-graph-executable-ring.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<../methodology/bitwise-exact-switch-sets.md>)

<!-- END GENERATED REFERENCES -->
