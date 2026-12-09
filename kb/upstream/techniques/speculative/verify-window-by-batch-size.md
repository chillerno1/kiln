---
id: verify-window-by-batch-size
name: Verify block width chosen by running batch size
category: speculative
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: Verify a 16-token DFlash block when exactly one request is running and the stock 8-token
  block otherwise, by extending SGLang's --speculative-adaptive runtime-state swap (one draft/verify
  CUDA-graph runner per width) to the DFlash worker; on the Muse Spark serving challenge (8x H200)
  it was priced at +6-8% at 1 user and +1.5-2% geomean and kept in every later build, while static
  widths 6, 10, 12 and 16 all lost.
hardware:
  - 8x H200 SXM (sm_90a), NVLink node
hardware_features:
  - CUDA graphs captured per batch size and per verify width
model_features:
  - DFlash2 block-diffusion drafter (LMSYS ran it with 16 verified tokens)
  - greedy verification
  - MoE target whose verify cost scales with window x batch
models:
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter
bottleneck: latency/launch
related:
  - cuda-graphs-per-verify-width
  - verify-rows-in-weight-bound-regime
  - token-tree-verification
  - vectorized-long-block-accept-kernel
  - dflash-block-diffusion-drafter
  - custom-paged-verify-attention-dflash
  - batch1-sliding-verify-one-tile-per-cta
  - cost-model-per-step-draft-length
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: priced +6-8% at 1 user, +1.5-2% geomean; kept in stack-next, next5l and Form A; removing it
      later worsened cycle-count work 16.58% / 20.99% at 1 / 4 users; static window 16 scored 0.943
      / 0.961 at 16 / 32 users, static 12 -6.0%, static 6 priced -1.5% geomean
lineage:
  origin: SGLang's --speculative-adaptive mechanism for EAGLE (AdaptiveController,
    AdaptiveSpeculativeParams, per-configuration SpecRuntimeState) extended by the Muse team to the
    DFLASH worker. Public evidence for window 16 came from LMSYS's Muse Spark ultrafast post and the
    facebookresearch/sgl-muse-mega TP8 launch.
  credit:
    - SGLang / LMSYS (adaptive speculative runtime state)
    - Meta FAIR (sgl-muse-mega)
    - Dev D (design and worker change)
    - Dev A (pricing, 16-row verify attention)
    - Muse Supervisor (findings)
  confidence: high
  source_urls:
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast
---

## What it does

A block drafter like DFlash2 proposes a fixed-size block of tokens, and the target verifies the whole block in one
pass. A wider block raises accepted tokens per verify, but every row in the block costs target work. Which width is
best depends on load. At one running request the step is weight-bound and 16 rows cost about the same as 8, so the
wider block is nearly free. At 16 or 32 users the MoE verify cost scales with window times batch, and the extra
rows lose.

The technique picks the width per step from the number of running requests: 16 when one request runs, 8 (stock)
otherwise. It needs a separate set of draft and verify CUDA graphs for each width, swapped in as the running count
changes.

## How it works

Stock SGLang has `--speculative-adaptive` for EAGLE. `AdaptiveController` (`speculative/adaptive_runtime_state.py`)
keeps one `SpecRuntimeState` per configuration (draft and target attention backends plus their CUDA graph runners);
`AdaptiveSpeculativeParams` (`adaptive_spec_params.py`) maps a batch size to a configuration and prunes each
configuration's captured batch sizes; the worker swaps the whole state before a step (`eagle_worker_v2.py`,
`build_adaptive_runtime_state` / `apply_runtime_state`).

Dev D added the same two hooks to `DFlashWorkerV2` with a two-tier default policy: batch size 1 uses twice the
configured block, larger batches the configured block. In policy terms
`{"1": {"candidate_steps": [2B-1]}, "2": {"candidate_steps": [B-1]}}`; with B = 8 the production config is
`{"1":[15],"2":[7]}`, giving blocks of 16 and 8. One candidate per tier, so the choice depends on batch size alone,
which is a general rule, not one keyed to the judge's four loads.

Graphs stay keyed by batch size: the block-16 state captures batch size 1 only, the block-8 state all others, so no
graph is captured twice and the shape key does not change. The swap has to cover every place the block size is
baked in:

- `block_size` itself and the `[cap, block]` draft and output buffers;
- the in-graph draft sampler, whose static outputs are sized `max_bs * (block - 1)`;
- `_block_pos_offsets`;
- the draft model's `set_block_size`, read by its grouped convolution (`position % block_size` is baked into graphs);
- the result's `speculative_num_draft_tokens`;
- one KV reservation line.

A survey of SGLang v0.5.23 listed every reader of the block size: argument resolution (`_handle_dflash`,
`resolve_max_speculative_num_draft_tokens`), memory sizing (per-request decode reservation 2x max, and
`dflash_info_v2.py:142` reserving `2 * block` from the current block), the CUDA graph runner width fixed at
construction (`can_run_graph` silently runs eager on a width mismatch), FA3 `target_verify_metadata` keyed by batch
size only with `cu_seqlens_q = arange(step=block)`, and the drafter's grouped convolution.

The gain depended on Dev A's three kernel changes: the router above 8 rows, the unpooler split, and a verify
attention kernel for 16 query rows. Without them the worker change alone was worth about zero, because the 16-row
verify fell back to FA3 (+1.1 ms) and paid the 8-row switches (+1.4 ms).

## Why it fits the hardware and the model

On 8x H200 a lone request's decode step is weight-bound, so the target's cost is nearly flat from 8 to 16 rows,
and acceptance rises with width: LMSYS's Muse Spark post ran DFlash2 with 16 verified tokens at an average of 6.6
accepted and said 16 reached that acceptance more practically than 8; sgl-muse-mega's TP8 launch also uses 16 (its
TP4 launch uses 8). At higher loads the MoE has to process window x
batch rows, which touch more experts and push GEMMs toward compute-bound, so the extra acceptance stops paying.
Choosing by batch size gets the wide block where it is free and the stock block everywhere else.

## Results

All Muse serving, Muse Spark Open 816B-A42B NVFP4 + DFlash2 on 8x H200, SGLang v0.5.23:

| Width policy | Result | Verdict |
|---|---|---|
| Adaptive: 16 at 1 running request, 8 otherwise | priced +6-8% at 1 user, +1.5-2% geomean; removing it later cost 16.58% / 20.99% more cycle-count work at 1 / 4 users | kept in stack-next and every later build |
| Static 16 | acceptance 3.98 -> 4.85 at 16 users and 4.20 -> 5.09 at 32, but scored 0.943 / 0.961 of baseline there; drafter-lane screen -7.2% | rejected |
| Static 12 | lane -6.0%, cycle +1.92 / +5.39 ms at 1 / 32 users | rejected |
| Static 10 | lane +0.8%, cycle +1.54 / +4.33 ms at 1 / 32 users | rejected |
| Static 6 | lane +0.5%, acceptance 3.81 / 3.62, priced about -1.5% geomean | rejected |
| 8 up to 4 requests, 6 above | at best +0.6% geomean | not built |
| N-gram hybrid on top of window 16 | about +0.35% (2.37 from 2.356) | not built |
| Draft attention FA3 instead of FA4 | lane +0.3%, cycle +1.74 ms at 32 users | rejected |
| Draft attention FlashInfer | lane +1.1%, cycle +3.23 ms at 32 users | rejected |

Correctness: on the tiny test architecture adaptive equalled static-16 at concurrency 1 in 16 of 16 requests with
logprob difference 0.0000, graphs on and off; on the Muse architecture adaptive vs static-16 had median logprob
difference 0.0083 (p90 0.023) against static-16's own run-to-run 0.0085 (p90 0.024). The one-user gain was not
confirmed in one later run (acceptance 3.79 in run 18), but the removal experiment showed the width mattered.

## Tradeoffs and pitfalls

- **KV reservation across a width switch.** On a 16 -> 8 switch the in-flight step can commit up to 16 tokens and
  the next step writes 8 from the true prefix, which can exceed a 2 x 8 reservation. Admission uses the published
  maximum while `dflash_info_v2.py:142` uses the current block, so they disagree. Raising the maximum to 16 doubles
  the shared logits buffer.
- **Silent eager fallback.** SGLang's graph runner width is fixed at construction and `can_run_graph` quietly runs
  eager on a width mismatch. A second runner per width is required, or the wide block runs eager and loses.
- **Late EOS under overlap.** With overlap scheduling, a request that hits EOS is filtered one step late, so the
  batch size the policy sees lags by a step.
- **Kernels first.** The wide block paid only after a 16-query-row verify attention kernel and router changes existed;
  without them the switch cost more than it saved.
- **Find the 8-row cliffs before pricing a wider block.** Dev A read both sides of each switch from run 12's 1- and
  4-user traces (Nov 13): three stock code paths change form above 8 rows. The unpooler goes from a column slice plus
  gather to the full replicated 67 MB GEMM (+0.66 ms per cycle), the router goes from one GEMM to two GEMMs, two
  reduces and an add (+0.63 ms), and the all-reduce after o-proj goes from one-shot to two-shot with staging copies
  (+0.14 ms). These summed to 1.43 of the 1.54 ms the comms lane measured; on stack-bhsda a fourth switch was the
  fused verify attention compiled for 8 rows per request, whose fallback to stock cost about +1.1 ms per cycle. With
  all four removed, window 16 at batch size 1 was priced at +6-8% at 1 user and a loss or break-even from 4 users up.
- **Acceptance gain against cycle cost.** On stack-bhs, a 16-token window raised acceptance 21-24% but lengthened
  the cycle 16% at 1 user and 31% at 32 users (Dev D); at 1 user the first two extra verify rows cost 1.54 ms and the
  next six 0.72 ms. The competitor's 4.80 accepted tokens matched a 16-token window (our run with that flag read 4.85
  at 16 users and 5.09 at 32).
- **Static widths lose somewhere.** Every fixed width traded a gain at one load for a loss at another; static 16
  raised acceptance at 16 and 32 users and still scored below baseline there.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second](<https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast>)

## Related techniques

- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [Vectorized prefix-reduction accept/bonus kernel for wide verify blocks](<./vectorized-long-block-accept-kernel.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<../attention-kernels/batch1-sliding-verify-one-tile-per-cta.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)

<!-- END GENERATED REFERENCES -->
