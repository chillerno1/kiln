---
id: greedy-accept-sync-elimination
name: Remove per-step host sync and broadcast of greedy accept results
category: speculative
secondary_categories:
  - serving-system
  - launch-fusion
summary: In a speculative serving loop, defer the host read of accepted lengths so the next draft
  and verify launches are queued before the host needs the result, and skip the NCCL broadcast of
  accepted tokens when every tensor-parallel rank already computes the same greedy argmax; on the
  Muse 8x H200 stack the deferred sync shipped inside the next5l build (2.679x official), while the
  broadcast skip stayed an unmeasured lead.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
hardware_features:
  - CUDA stream ordering with deferred D2H reads
  - NCCL broadcast
  - gloo CPU all-reduce
model_features:
  - greedy verification with an all-gathered argmax identical on every TP rank
  - DFlash2 block drafter
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - cuda-graph-draft-loop
  - graph-capturable-device-side-params
  - vectorized-long-block-accept-kernel
  - exact-spec-batch-invariant-verify
  - batch-invariance-score-test
  - dflash-block-diffusion-drafter
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: "8x H200: deferred greedy sync alone damaged 3 of 1,248 answers at 16 users (held as a
      standalone build); inside next5l (with read-once all-reduce, fused expert finalize, long-block
      accept) it passed all output gates and next5l scored 2.679x official, up 4.3% from speed3"
  - project: muse-serving
    status: experimental
    date: 2026-10-23
    result: unmeasured at freeze ('measure the idle first'); the later deferred greedy sync in next5l
      addressed part of the same host idle
lineage:
  origin: "Original to the project's Muse serving team: the notes cite no outside source. The deferred
    read builds on SGLang's overlap scheduler (spec v2), which already allows host reads to trail
    GPU work; SGLANG_SPEC_TP_SYNC and check_hicache_events are SGLang's."
  credit:
    - the project's Muse serving team
    - SGLang contributors (overlap scheduler, spec v2, HiCache)
  confidence: medium
  source_urls: []
---

## What it does

A speculative serving step on the host looks like: launch draft, launch verify, wait for the accept kernel, read the
accepted lengths and tokens, broadcast them to all ranks, update scheduler state, launch the next draft. The wait
and the broadcast sit on the critical path every step, and at 1-4 users a step is only ~10-30 ms of GPU time, so a
fraction of a millisecond of host idle per step is measurable.

Two removals:

1. **Deferred greedy synchronization.** Queue the next step's draft and verify launches before the host reads the
   accept outputs, and read them later in the step, so GPU work keeps flowing while the host catches up.
2. **Skip the redundant broadcast.** Under greedy verification each TP rank computes the argmax over the
   all-gathered logits itself, so every rank already has the same accepted tokens. The NCCL broadcast of accepted
   tokens (`SGLANG_SPEC_TP_SYNC=all`) carries nothing new.

A related lead from the same study: HiCache's `check_hicache_events` runs a gloo CPU all-reduce over the TP group on
every scheduler iteration; moving it off the per-step path removes another host collective.

## How it works

The team's study of the stock SGLang DFlashWorkerV2 greedy iteration on TP8 (serving/PLAN.md) lists where the host
and collectives sit:

1. host: grammar tree and `prepare_for_verify`;
2. the target verify graph (bs x 8 tokens, up to 256), with the lm head over the vocabulary shard inside the graph;
3. eager greedy `deferred_argmax`: a local softcapped argmax per shard plus an all-gather of [8, T, 2] (value, id);
4. accept: an NCCL broadcast of the accepted tokens (`SGLANG_SPEC_TP_SYNC` defaults to "all"), then a Triton
   accept/bonus kernel;
5. eager KV injection into the drafter;
6. the D2H result copy on a side stream, which the host waits for only after launching the next batch; the steady
   greedy path has no `.item()` or `.cpu()`.

The costs not overlapped were HiCache's `check_hicache_events` (a gloo CPU all-reduce over TP on every
`get_next_batch_to_run`) and the per-request Python prepare loop. Step 3 already leaves every rank holding the same
all-gathered argmax, which is what makes step 4's broadcast redundant under greedy.

The next5l change, "deferred greedy synchronization", moves the remaining host wait on the greedy accept outputs
later still, so the next draft and verify launches are queued first and the host reads accepted lengths afterwards.
Anything the host decides from the accept result (stop conditions, slot release) moves to that later read. The
LINEAGE records name the change but not its code-level diff.

For the broadcast skip, the precondition is that every rank's argmax is bit-identical: same all-gathered logits,
same reduction order and tie rule. Then each rank uses its local result and the broadcast is dropped. Sampled
verification needs shared random numbers on all ranks for the same property, so the skip is safe only for greedy
unless the sampler is also made rank-invariant.

## Why it fits the hardware and the model

On an 8x H200 node with a DFlash2 drafter, the drafter costs about 1 ms of a ~10-13 ms cycle, so host gaps between
launches are a visible fraction of each step at low concurrency. NVLink makes the broadcast itself small, but it is
a collective that every rank must enter, so it serializes the ranks once more per step.

## Results

| build | conditions | result |
|---|---|---|
| deferred greedy sync alone on next5f ("deferredsync-u1", full ladder) | 8x H200 Lium node, Muse Spark + DFlash2, load wall time vs speed3 | -8.95% / -0.50% / -1.61% / -0.74% at 1 / 4 / 16 / 32 users (negative is faster), but the per-request output gate failed: 3 of 1,248 answers damaged at 16 users (allowance 2; 4 users 1/312, within allowance): held, not shipped alone |
| next5l (deferred sync + read-once all-reduce + repaired fused expert finalize + shared helpers + batched weight packing + long-block accept/bonus + mapped integer route preparation) | official judge, Nov 15 | 2.679x official, up 4.3% from speed3; per load 2.5883 / 2.7071 / 2.7500 / 2.6744; passed all output gates |
| broadcast skip, HiCache all-reduce off the step | | unmeasured at freeze ("measure the idle first") |

The deferred sync's own contribution inside next5l was not isolated.

## Tradeoffs and pitfalls

- **It changed outputs alone.** The standalone deferred-sync build failed the per-request output gate (3 of 1,248
  answers differed at 16 users), while the combined next5l stack passed. The likely mechanism is that moving the
  read changed when batch composition updates took effect, and with it the batch shapes some rows ran at, which
  changes rounding in shape-dependent kernels; treat any scheduling change as output-affecting and gate it per
  request (see [batch-invariance-score-test](<../methodology/batch-invariance-score-test.md>)). The record does not state the root cause.
- **Host decisions move later (inferred, not stated in the records).** If stop tokens and slot reuse are seen one
  step late, the engine may run one extra draft/verify for a finished request whose outputs must be discarded.
- **Rank-invariance is a precondition** for skipping the broadcast; verify that argmax and tie rules are identical
  on every rank before removing it, and keep it for sampled requests unless noise is shared.
- **Measure the idle first.** The plan's own rule: profile host gaps per step before building either change.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Vectorized prefix-reduction accept/bonus kernel for wide verify blocks](<./vectorized-long-block-accept-kernel.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<./exact-spec-batch-invariant-verify.md>)
- [Batching tests compare log-probs alone vs in a batch](<../methodology/batch-invariance-score-test.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)

<!-- END GENERATED REFERENCES -->
