---
id: graph-capturable-device-side-params
name: "Graph-capturable kernels: device-side params, fixed grids, no host sync"
category: launch-fusion
secondary_categories:
  - moe
  - sampling
  - serving-system
summary: Make kernels replayable from a frozen CUDA graph by reading positions, counts, routes and
  sampling params from device memory, launching fixed grid-stride grids instead of host-sized ones,
  and keeping the host out of the token loop.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU1 on PCIe 3.0 x4, no P2P)
  - V100-SXM2-32GB (sm_70)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
hardware_features:
  - CUDA graphs
  - grid-stride loops
  - pinned host memory for async parameter upload
  - cuBLAS fixed workspace
  - mapped host memory flags
model_features:
  - MoE top-6 of 384 routed experts (DeepSeek V4.1)
  - QSA sparse attention indexer (compress ratio 4, budget 2048)
  - DFlash2 drafter
  - SwiGLU with clamp 10
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - cuda-graphs-per-verify-width
  - cuda-graph-executable-ring
  - cuda-graph-lifetime-safety-rules
  - cuda-graph-draft-loop
  - graph-replay-safe-flags-and-dependency-counters
  - gpu-sampling-ids-only-readback
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - graph-safe-custom-w4a16-expert-kernel
  - device-side-counting-sort-route-grouping
  - grid-constant-kernel-params
  - host-launch-bound-diagnosis
  - greedy-accept-sync-elimination
  - sparse-indexer-topk-selection
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Host enqueues a whole token (40 layers, ~1,700 launches) with no readback; foundation of
      every later dsx number, not measured alone
  - project: q4x
    status: default
    date: 2026-12-04
    result: "DFlash2 M=8 step 15.34 -> 14.41 ms with graphs; indexer grid cap + tensor-core split-KV: 4K
      bench 137.7 -> 261.7 tok/s, live 6,037-token prompt 81.7 -> 141.2 tok/s (2x RTX 3090)"
  - project: volta
    status: default
    date: 2026-10-21
    result: "Phase 2 bundle (with device routing, 4-bit dense, cube collectives): 128 sessions 197 ->
      114 ms/step on 8x V100"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: Enables whole-step graph replay; avoiding TMA in graphed kernels saved ~3.4 GB of device
      memory on 9B decode graphs (OOM on the 5090 otherwise)
lineage:
  origin: CUDA graphs are NVIDIA's; the rules for making kernels replayable were worked out in each of
    the project's engines. No outside source is cited in the commits or session notes for the
    device-param designs.
  credit:
    - NVIDIA (CUDA graphs)
    - project contributors (dsx, Volta Main, pocket-engine sessions)
    - the project team + q4x agents
  confidence: medium
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
---

## What it does

A CUDA graph records a sequence of kernel launches once and replays it with one host call, which removes per-launch
CPU cost and most of the gap between kernels. The catch is that the graph freezes everything: kernel arguments, grid
sizes, memory addresses. A decode step changes every token (position, window slot, which experts were picked, how
many tokens are real, the sampling temperature), so kernels written the obvious way, with those values as arguments
and grids sized by the host, cannot be replayed.

This technique is the set of rules that make a kernel replayable: every value that changes per step lives in device
memory at a fixed address, grids have a fixed size and loop over the real count read from memory, and nothing in the
step needs the host to look at a result. The payoff is a whole token (or a whole verify step) launched with no host
round trip inside it.

## How it works

1. **Per-step scalars in a small device buffer.** q4x's attention and rope kernels take `pos_ptr` instead of `pos`;
   the DFlash2 kernels take `df2_params = [pos0, ctx_start, ctx_len, anchor]`. The host writes this buffer from
   pinned memory with an async copy on the same stream right before `cudaGraphLaunch`, so the copy is ordered before
   the replay. Volta goes further: `plan()` advances all session counters on the host and builds every layer's
   tables (positions, window and compressed row indices, counts) into one buffer, uploaded with one H2D copy at step
   start. Graph replays read the same device addresses.

2. **Routing decisions stay on the GPU.** dsx's router top-k writes expert ids and weights into device memory. The
   expert kernel launches a fixed grid covering the maximum number of picks; each block looks up
   `slot = table[layer][id]` in a residency table and returns early if that expert is not resident on this device.
   The host never learns the picks, so it can enqueue all 40 layers without waiting. Next-token selection is also a
   GPU top-k; only the final token id (and logits when needed) comes back. Mapped-memory flags coordinate the CPU
   expert workers and GPU1.

3. **Fixed grids, grid-stride over the real count.** Volta's `vswiglu_c`, `vfwht_c` and `vzero_c` take
   `const int *total` (the real number of (token, expert) pairs) and grid-stride over it, while the launch is sized for
   capacity (`vswiglu_c` also applies the model's SwiGLU clamp at 10 and writes fp16 for the down projection).
   q4x's sparse indexer is the cautionary case: the captured graph had to be valid for any position, so
   `qsa_indexer_score` launched `score_blocks = max_ctx / 4 = 262,144` X-blocks. At a 1M-token `--ctx` that was
   163,840 thread blocks per step across 10 QSA layers, 99% of them returning immediately. the tested revision caps the
   grid at <= 128 X-blocks with a persistent grid-stride loop over the real length read from device memory.

4. **Libraries must not allocate during capture.** pocket-engine gives cuBLAS a preallocated workspace with
   `cublasSetWorkspace_v2`, so `gemm_ex` never allocates inside a captured call. It also calls cuBLAS as
   `C(out x rows) = W^T X` (opA = T on the row-major `[out, in]` weight, `lda = ldb = in`, `ldc = out`), which computes
   the row-major product without a transpose copy (bf16 inputs, f32 compute).

5. **Watch per-node memory.** On B200 and RTX 5090, a kernel using TMA `cp.async.bulk` made each captured graph node
   reserve ~14 MB of device memory. Over 9B's decode graphs that was 3.4 GB and an OOM on the 5090, so pocket-engine's
   decode-graph kernels stage with plain `cp.async`. TMA stays in the ungraphed prompt kernels.

## Why it fits the hardware and the model

At batch 1 a decode step is hundreds to thousands of small kernels: dsx issues ~1,700 launches per token for 40
layers, Volta ~48 kernel boundaries per layer. Launch cost and host syncs dominate unless the step is a single graph
launch. MoE makes this harder than dense models because the work depends on routing; reading routes from device
memory and early-returning is what lets a fixed graph cover data-dependent experts. Sparse attention makes it harder
again because the work grows with context, which is exactly where a host-sized grid bakes in the worst case.

The rules cost something when the fixed grid is much larger than typical work (blocks that early-return still get
scheduled), so the grid should be sized to the hardware (number of SMs times a small factor), not to the maximum
problem.

## Results

| project | hardware | measured |
|---|---|---|
| dsx | 2x RTX 3090 + i7-12700K | Sync-free token is the base of all later dsx numbers; not measured alone |
| q4x | 2x RTX 3090 | DFlash2 graph: M=8 step 15.34 -> 14.41 ms. Graphs overall: 10.1-11.4 ms steps. Indexer grid cap together with tensor-core split-KV: 4K bench DFlash2 137.7 -> 261.7 tok/s; live 1M-ctx decode at a 6K prompt 81.7 -> 141.2 tok/s greedy and 90.7 -> 126.3 tok/s at T=1.0 |
| volta | 8x V100 | Phase 2 (session tables plus device routing, 4-bit dense and cube collectives): 128 sessions 197 -> 114 ms/step |
| pocket-engine | B200, RTX 5090 | No TMA in graphed kernels: 3.4 GB of graph memory avoided on 9B |

## Tradeoffs and pitfalls

- **Grid sizes inside graphs must not scale with `--ctx`** (q4x rule). A worst-case grid is correct but turns into
  hundreds of thousands of empty blocks per step; the symptom was live tok/s at roughly half the benchmark at long
  prompts.
- **Host-written parameter buffers need stream ordering.** The async copy into `pos_ptr`/`df2_params` must be on
  the stream the graph launches on, or a replay can read the previous step's values.
- **Without `cublasSetWorkspace`, capture fails or cuBLAS allocates per call.**
- **TMA kernels inflate graph memory** (~14 MB per node on sm_100/sm_120 as measured in pocket-engine); count it in
  the VRAM budget or use `cp.async` in graphed decode kernels.
- **Early-returning blocks are not free.** dsx's expert grid covers max picks on every device, so non-resident
  experts still cost a block launch each. That is cheap at top-6 and was never measured on its own; it is an
  inference, worth checking at higher top-k.
- In dsx the mapped-memory flags used for CPU/GPU1 handoff need graph-safe values too; see
  [graph-replay-safe-flags-and-dependency-counters](<./graph-replay-safe-flags-and-dependency-counters.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [4.2. CUDA Graphs — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<./cuda-graphs-per-verify-width.md>)
- [Ring of CUDA graph executables per dedup group (rejected)](<./cuda-graph-executable-ring.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<../sampling/gpu-sampling-ids-only-readback.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Graph-safe custom W4A16 expert kernel in the serving stack](<../moe/graph-safe-custom-w4a16-expert-kernel.md>)
- [Device-side counting-sort route grouping](<../moe/device-side-counting-sort-route-grouping.md>)
- [const __grid_constant__ kernel parameter structs](<../low-level-gpu/grid-constant-kernel-params.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<../speculative/greedy-accept-sync-elimination.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)

<!-- END GENERATED REFERENCES -->
