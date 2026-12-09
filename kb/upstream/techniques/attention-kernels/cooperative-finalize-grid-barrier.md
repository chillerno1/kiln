---
id: cooperative-finalize-grid-barrier
name: Cooperative finalize / spin merge across a co-resident grid
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: When the host can prove every split CTA of a split-KV attention grid is resident at once,
  each CTA publishes its partial, arrives at a software grid barrier (an acq_rel atomic after a CTA
  barrier, then ld.acquire polling) and then normalizes, gates and writes its own slice of the
  output rows, so the merge runs in parallel across CTAs instead of serially in one last-arriving
  CTA; without proven co-residency the spin can deadlock, so fan-in is capped or the kernel falls
  back to a last-CTA merge.
hardware:
  - H200 (sm_90a)
hardware_features:
  - atom.acq_rel.gpu / atom.add.release.gpu
  - ld.acquire.gpu polling with __nanosleep
  - cudaOccupancyMaxActiveBlocksPerMultiprocessor
  - L2 round-trip latency ~283-527 cycles
  - red.global.add.f32
model_features:
  - split-KV decode and verify at batch 1 (one request, 64-256 splits on full layers)
  - verify q_len 8
  - gated attention output
models:
  - Muse Spark challenge model (Open Kernel Challenge attention board)
  - Muse Spark Open 816B-A42B NVFP4 (serving verify attention)
bottleneck: latency/launch
related:
  - software-grid-barrier-parity-counters
  - one-round-parallel-split-merge
  - last-arriver-split-merge-ticket
  - fixed-reference-max-atomic-split-merge
  - cluster-dsmem-split-merge
  - split-partial-layout
  - release-atomic-instead-of-threadfence
  - cluster-occupancy-query
  - pdl-edge-selection-co-residency
  - instruction-cache-hot-code-budget
  - split-kv-split-count-policy
  - fused-split-merge-epilogue
projects:
  - project: muse-kernel
    status: superseded
    date: 2026-10-23
    result: d1 full merge_row_wide -> merge_row_cta (128 splits) 22.05 -> 17.55 us judge-like; 3 trips
      -> 1 batched trip 20.4 -> 18.7 us raw; separate L=8 RM build v1 full 31.9 -> 26.3 us raw
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "part of v298 (won 12 of 12 cases, +11.4% weighted locally); vjeux's notes: coop finalize
      beats clusters at b1, 13.0 -> 10.2 us"
  - project: muse-kernel
    status: rejected
    date: unknown
    result: all row/warp finalizer variants lost; native grid barrier warm win did not transfer to the
      cold call (Quick 0.9817)
  - project: muse-serving
    status: experimental
    date: unknown
    result: "last-CTA finalize replaced by cooperative finalize: b1_full_3k 18.75 -> 9.2 us"
  - project: muse-kernel
    status: experimental
    date: 2026-11-02
    result: attention-board +0.68% (vjeux 1102-020009-codex) did not transfer; cooperative grid barrier
      with all helpers M1 -.49%
lineage:
  origin: The spin merge (every resident CTA merges a slice after a counter) is original to the
    project's Muse kernel team (Dev 1, 2026-10-23), with its one-round batched load compared against
    FlashInfer's PersistentVariableLengthMergeStatesKernel and the Helion MERGE. The cooperative
    finalize with epoch-parity counters is vjeux's (okc-2026). The co-residency-gated merger fan-in
    cap is lee101's (openkernels).
  credit:
    - the project's Muse kernel team (Dev 1)
    - vjeux (Christopher Chedeau, okc-2026)
    - lee101 (openkernels)
    - FlashInfer (merge-states comparison)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV attention at batch 1 runs one request over many CTAs (64-256 on an 80K-key full layer). The splits' partial
(m, l, O) must be combined, normalized and, for the Muse model, gated before the output is written. In the
last-arriver pattern the CTA that arrives last on a counter does all of that for the whole request: it reads tens of
KB of partials through one SM as a chain of dependent L2 round trips (~0.3-0.55 us each) and is the call's tail.

If every CTA of the grid is resident at once, there is a better split of work: every CTA publishes its partial,
waits at a software grid barrier, and then finalizes its own slice of the output rows. The merge becomes as parallel
as the attention itself. The catch is correctness: a CTA spinning on a barrier that waits for a CTA which has not been
scheduled yet deadlocks. So the host must prove co-residency from occupancy, and the kernel falls back to the
last-CTA merge when it cannot.

## How it works

**Team spin merge (Dev 1, superseded).** `spin = (ns <= resident)`. Each CTA atomically bumps a counter, polls with
`ld.acquire.gpu` until all ns splits have arrived, then merges rows [split * R / ns, (split + 1) * R / ns). Three
generations:

- `merge_row_wide`: one warp did a max pass, an l pass and O in batches of 8 splits, ns / 8 dependent L2 rounds.
- `merge_row_cta`: all warps of the CTA merge, 3 dependent trips.
- one-round: every split's (m, l, O) for the CTA's rows is loaded as one batch of independent loads and combined
  online in shared memory, 1 dependent trip (see [one-round-parallel-split-merge](<./one-round-parallel-split-merge.md>)).

**vjeux cooperative finalize (default in v298).** Partials are accumulated into a workspace with `red.global.add.f32`
(no per-thread fences). Then:

1. CTA barrier, then one `atom.acq_rel.gpu.global.add.s32` by thread 0 adds this CTA's key count (`end - start`) to the
   request's counter. The CTA barrier plus acq_rel atomic releases every thread's reductions (cumulativity through
   `bar.sync`, as in CUTLASS's semaphore release).
2. Two counters alternate per launch, selected by an epoch parity (`S.sense`) loaded early in the prologue. The CTA
   whose add completes the key count resets the other counter (unused until the next launch) and bumps the epoch, so
   no departure counter or end-of-kernel atomic is needed.
3. Others poll `ld.acquire.gpu` with `__nanosleep(64)` until the count reaches n_keys.
4. Each CTA finalizes rows [split_idx * R, ...) with R = ceil(L * 16 / nact), nact = splits that have keys. The two
   divisions are computed before the wait and pinned with an empty `asm volatile` so ptxas does not sink them below
   the spin.
5. `SPIN_CHECK` traps after 2^24 polls. It is an iteration count; reading `%globaltimer` per poll slowed the barriers
   about 1%.

The host enables it only where it helps and is safe: not with clusters, only for non-flat grids with at least 64
splits and `n_splits * B * pairs <= 2 * num_SMs` (flat q_len 8 grids use a grid-wide variant), because "the short
sliding grids finalize faster in one CTA". After choosing the final kernel instance (generic, one-tile, or
speculative-length build), it re-checks that instance's occupancy x SM count against the grid size and falls back to
the plain build if the grid would not fit: "the instance actually launched must hold the whole grid, else its grid
barrier would wait forever". The kernel re-checks residency too.

**lee101's fan-in cap.** `nmg = min(grid <= capl ? nmgcap : 8, 1 << (31 - clz(nsplit)))`, with capl from
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`: up to 128 spinning mergers only when the whole grid is resident,
otherwise at most 8 ("Many spinning mergers deadlock when the grid is not co-resident"). The team applies the same
guard as an admission check (for example "actual 264 resident admits 256-CTA grid before SPIN", and 132 resident CTAs
for the paired 128-CTA grid).

## Why it fits the hardware and the model

H200 has 132 SMs and these kernels run 2 CTAs per SM, so a 256-264 CTA grid is exactly one resident wave. At batch 1
on full layers the split count is chosen to fill that wave, which is the case where co-residency holds and the merge
tail matters most. The barrier costs one atomic round trip plus polling per CTA, and the traced wait is mostly the
arrival spread of the slowest split (0.38-0.74 us); in exchange the finalize reads only 1/ns of the partials per CTA.
On short sliding grids the request has few splits and little to finalize, so one CTA is faster.

## Results

| change | conditions | result |
|---|---|---|
| merge_row_wide -> merge_row_cta (Dev 1) | d1 full, 128 splits, H200 judge-like | 22.05 -> 17.55 us (predicted -3.9 us, 13% under) |
| 3 trips -> 1 batched trip | d1 full, raw pod graph replay | 20.4 -> 18.7 us |
| separate L=8 RM instantiation | v1 full, raw | 31.9 -> 26.3 us |
| split count sweep with cheap merge | d1 full, ns 96/128/160/192/256 | 21.2 / 18.8 / 21.4 / 22.4 us raw (128 best: one CTA per SM; >132 puts a second CTA per SM and the merge reads more partials) |
| vjeux coop finalize vs clusters | b1 (vjeux's notes in okc-2026/muse_decode_layer.py:3742-3809) | 13.0 -> 10.2 us |
| cooperative finalize in serving verify op | b1_full_3k | last-CTA 18.75 -> 9.2 us |
| cooperative B1 row/warp finalizers (swarm 0253, 0526, 0950, 1104) | B1 | all lost; fewer barriers or MUFUs did not predict a whole-call gain |
| native cooperative grid barrier (cudaLaunchCooperativeKernel, 0950) | B1 | warm standalone win; cold call Quick 0.9817 |

**Muse decode layer (Nov 1-2, 2026).** vjeux's same-stream PDL successor finalize (one 128-thread CTA per token in place of a grid-wide finalize barrier) won +0.68% on the attention board and lost about 1.4% in the layer, because the external finalizer sent no dependent notification to O. A cooperative grid barrier with all helpers participating over 132 CTAs lost .0513% on the board and .49% at M1 (two extra MEMBAR/BAR).

## Tradeoffs and pitfalls

- Never spin on CTAs that may not be resident. Check occupancy for the exact kernel instance launched, not a sibling
  build with different registers or shared memory.
- Every CTA pays a polling round trip, and the barrier waits for the slowest split; if arrival spread dominates, a
  faster merge does not help.
- Code presence costs: compiling `merge_row_cta` into the verify kernel, where it was unused, cost v16/v32 full +1.5% /
  +1.2%; `__noinline__` did not fix it, so it went into its own instantiation (see [instruction-cache-hot-code-budget](<../low-level-gpu/instruction-cache-hot-code-budget.md>)).
- Keep slice arithmetic above the wait; ptxas otherwise sinks it below the spin onto the critical path.
- A timeout read from `%globaltimer` per poll costs ~1%; count iterations instead.
- Native `cudaLaunchCooperativeKernel` grid sync won warm but lost cold; attribute cold code and driver workspace
  before tuning it.
- Without residency, capping concurrent mergers (lee101's 8) keeps progress guaranteed.
- Counters must be reset for the next launch (and for CUDA graph replay); the alternating-epoch scheme avoids an extra
  atomic at the end.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [Last-arriver split merge with a self-resetting ticket](<./last-arriver-split-merge-ticket.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Split merge through thread-block cluster distributed shared memory](<./cluster-dsmem-split-merge.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Query cluster occupancy before choosing cluster layouts](<../low-level-gpu/cluster-occupancy-query.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<../launch-fusion/pdl-edge-selection-co-residency.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<../low-level-gpu/instruction-cache-hot-code-budget.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Fused split merge epilogue: inverse RoPE, output quant or output gate in the combine](<./fused-split-merge-epilogue.md>)

<!-- END GENERATED REFERENCES -->
