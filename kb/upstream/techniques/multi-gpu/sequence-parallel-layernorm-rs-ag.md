---
id: sequence-parallel-layernorm-rs-ag
name: Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on
  Hopper with rank-local experts
category: multi-gpu
secondary_categories:
  - prefill-batching
  - moe
summary: Replace each per-layer prefill all-reduce with a reduce-scatter before and an all-gather
  after the replicated stages, so each of 8 ranks runs the pooler, unpooler, norms, router and layer
  norm on only T/8 rows; the Muse serving team extended SGLang's Blackwell-only
  --enable-layernorm-sp to H200 with rank-local W4A16/Marlin experts (~150 lines), pricing 3.99 ->
  0.50 ms per layer at 16K tokens and measuring 1.104 / 1.121 score ratios at 16 / 32 users.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
hardware_features:
  - NCCL reduce-scatter / all-gather over NVLink
  - torch symmetric memory collectives
  - 16 MB custom all-reduce workspace
model_features:
  - pooler / unpooler projections around the MoE (8192 <-> 4096)
  - EP8 rank-local experts
  - long first turns (up to ~74K tokens) prefilled in 16K chunks
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: compute
related:
  - fused-matmul-reduce-scatter
  - copy-engine-allgather-overlapped-with-shard-gemm
  - symmetric-memory-epoch-flag-barriers
  - custom-allreduce-size-threshold-tuning
  - column-split-small-projections-across-tp-ranks
  - prefill-helper-experts-p2p
  - drafter-projection-tp-sp-sharding
  - nvls-multimem-collectives
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: Priced 3.99 -> 0.50 ms per layer at 16,384 tokens (prefill x1.17); standalone score ratios
      1.104 / 1.121 at 16 / 32 users; kept in stack-bhs and every later stack
  - project: muse-serving
    status: rejected
    date: 2026-11-17
    result: "512-token SP priced +77 us/layer slower (NCCL), not built; later short-pass SP build: wall
      +4.58% / +2.11% at 4 / 16 users, fresh acceptance -12%, parked"
lineage:
  origin: "Sequence parallelism is from Megatron-LM (Korthikanti et al., 'Reducing Activation
    Recomputation in Large Transformer Models'); SGLang implemented it for serving as
    --enable-layernorm-sp (srt/layers/layernorm_sp.py), Blackwell only, plus
    --layernorm-sp-min-tokens in PR #48947. Dev D of the Muse serving team generalised it to Hopper
    with rank-local experts."
  credit:
    - NVIDIA Megatron-LM (Korthikanti et al.)
    - "SGLang maintainers (layernorm_sp, PR #48947)"
    - LMSYS (Blackwell launch line using it)
    - Muse serving Dev D
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2205.05198
    - https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen
    - https://github.com/sgl-project/sglang
    - https://github.com/sgl-project/sglang/pull/48947
---

## What it does

Under tensor parallelism, every all-reduce leaves every rank holding the full activation for all T tokens, so whatever
runs between two all-reduces is computed eight times. In Muse Spark's prefill that included the pooler (8192 -> 4096)
and unpooler (4096 -> 8192) around the MoE, two norm + residual kernels, the router gate and the layer norm: 3.99 ms of
a 23.8 ms layer at 16,384 tokens, replicated on every rank.

Sequence parallelism splits each all-reduce into its two halves. A reduce-scatter leaves rank r with the reduced
rows r*T/8 .. (r+1)*T/8; the replicated stages run on those T/8 rows only; an all-gather rebuilds the full activation
just before the next tensor-parallel GEMM needs it. Bytes on the wire stay the same (an all-reduce is a reduce-scatter
plus an all-gather), and the per-row work shrinks eightfold.

## How it works

SGLang already had this as `--enable-layernorm-sp` (`srt/layers/layernorm_sp.py`). Muse Spark was on its allowlist,
but only for Blackwell: validation demanded `--moe-runner-backend flashinfer_trtllm` with the FlashInfer A2A dispatcher
or MegaMoE, and the participant linears were forced onto tcgen05 CUTLASS collectives (`_sp_use_cutlass`). The H200
launch used the Marlin runner, so the flag was refused there.

Dev D's Hopper patch (five files, ~150 added lines):

1. **Admit the configuration** (`arg_groups/layernorm_sp_hook.py`): Muse Spark with `--moe-runner-backend marlin`,
   TP4/EP4 or TP8/EP8, no A2A backend, no MegaMoE. The NVFP4 dispatch check applies only to the A2A path.
2. **Experts stay rank-local** (`models/muse_spark.py`, `sp_gathers_expert_rows`): compute the pooled rows and the
   routes on this rank's T/8 rows; all-gather them (134 MB of activations + 1 MB of routes at 16K); run the ordinary
   rank-local expert call on all T rows; reduce-scatter the [T, 4096] expert output before the unpooler, so the
   unpooler runs on T/8 rows. No dispatcher is built.
3. **Participant linears on SM90**: CUTLASS collectives are set only on SM10x; elsewhere the linears take a plain group
   all-gather / reduce-scatter around the ordinary GEMM (`_sp_unfused`), the same NCCL call family stock uses.
4. **`sp_reduce_scatter`** (`layers/layernorm_sp.py`): pad T to a multiple of the group, then reduce-scatter.
5. **Small passes stay replicated**: backport of upstream PR [#48947](<https://github.com/sgl-project/sglang/pull/48947>) (`--layernorm-sp-min-tokens`, merged Nov 12).
   Up to 1,024 tokens, stock's reductions fit the 16 MB custom all-reduce, which beats NCCL collectives. Because the
   team's gate refuses flags the base does not know, the default is unset and resolves in `handle_layernorm_sp`: 0 as
   upstream, except Muse + Marlin, where it is the largest captured prefill bucket of at most 1,024 tokens. First-turn
   16K chunks run SP; later-turn chunks (~900 tokens) keep stock's path.

Per layer at 16,384 tokens the patch moves all-gather 268 MB (attention input), reduce-scatter 268 MB (attention
output), all-gather 134 MB + routes (expert input) and reduce-scatter 134 MB (expert output), against stock's
all-reduce 268 + 134 MB.

Where the time goes (section 14 profile, per layer at 16K):

| Stage | Stock ms | On T/8 rows | Saved |
|---|---|---|---|
| Pooler + unpooler | 2.80 | 0.35 | 2.45 |
| Two norm + residual kernels | 0.81 | 0.10 | 0.71 |
| Router gate, layer norm, routing | 0.38 | 0.05 | 0.33 |
| Total | 3.99 | 0.50 | 3.5 of 23.8 (prefill x1.17) |

## Why it fits the hardware and the model

The gain is proportional to the replicated per-row work between reductions. Muse Spark has unusually much of it: a
pooler and unpooler of hidden size 8192 <-> 4096 wrap every MoE block. Prefill chunks are large (16K rows), so the
extra collective launches cost little next to the saved rows; at 1K rows and below they cost more, which is why the
min-tokens threshold exists. On an NVLink node with rank-local experts, the expert input all-gather is cheap compared
with an all-to-all dispatcher; SGLang's stock A2A workspaces for SP would have added 4.84 GB at load, and the Hopper
patch builds none.

## Results

| Test | Result |
|---|---|
| `bench/sp_check.py` (one GPU) | Thresholds resolve as intended (1,024 with stock buckets; 512 if 1,024 is not a bucket; 0 for other runners). Reduce-scatter helper + exit gather equal the 8-rank sum bit for bit at T = 16,384, 16,381, 901, 9, 3. Pooler 1.42 ms at 16,384 rows vs 0.21 at 2,048; unpooler 1.64 vs 0.19; RMSNorm 0.21 vs 0.02 |
| `bench/sp_emul.py` (8 emulated ranks) | 90-96% of elements bit-equal; rows with equal routes differ by at most two BF16 steps; 1 row of 4,096 picked a different expert (a near-tie in top-8) |
| Upstream SP unit tests under the patch | 10 pass, 1 fails for the reason upstream's [#48947](<https://github.com/sgl-project/sglang/pull/48947>) fixes in the test file |
| Standalone, 8x H200, run 5 | Score ratios 1.104 / 1.121 at 16 / 32 users |
| stack-bhs (stack-bh + SP) | Run 7: 1.198 / 1.702 / 2.009 / 1.987 at 1 / 4 / 16 / 32 users (geomean 1.689); run 9: 1.381 / 1.654 / 2.008 / 2.018 (1.744) |

SP stayed in every later stack, including next2 (official 2.527x) and speed3 (official 2.569x), alongside other items.

## Tradeoffs and pitfalls

- **"Lossless" means same sums, not same bits.** Only the order in which the eight ranks' terms are added changes, but
  that flips a few BF16 results, and a router GEMM on a shard vs on all rows can differ in the last bit and change a
  near-tied top-8 pick. Treat it as a numerics change and run the usual teacher-forced checks.
- **Do not apply it to short passes.** SP on 512-token later-turn passes was priced +77 us/layer slower with NCCL and
  never built. A later short-pass SP build passed technical gates but raised full wall 4.58% / 2.11% at 4 / 16 users,
  and fresh speculative acceptance fell about 12% at 4 and 16 users; it was parked. The one-layer version of it also
  failed bit equality.
- **Raising the custom all-reduce workspace is not a substitute.** Option A (custom all-reduce above 16 MB) measured
  0.63 vs NCCL 0.56 ms at 128 MiB and 1.26 vs 1.05 at 256 MiB, and was killed.
- **Barrier overhead follows.** SP's symmetric-memory collectives added 18 barrier kernels per layer (33.7 ms per 16K
  chunk), which led to the barrier coarsening in [symmetric-memory-epoch-flag-barriers](<./symmetric-memory-epoch-flag-barriers.md>).
- **Untested at first on one GPU.** The collectives, graph capture of the SP path at every bucket, DFlash's auxiliary
  taps under SP and capture memory could only be checked on the 8-GPU node.
- **Captured workspaces must not grow.** The SP collective-GEMM workspace once grew on an oversized eager pass, freed
  the old buffer and broke the next graph replay (LESSONS 87).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Reducing Activation Recomputation in Large Transformer Models](<https://arxiv.org/abs/2205.05198>)
- [Muse Spark Open - SGLang Documentation](<https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [\[Perf\] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated](<https://github.com/sgl-project/sglang/pull/48947>)

## Related techniques

- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<./fused-matmul-reduce-scatter.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Column-split replicated small projections across TP ranks with an all-gather](<./column-split-small-projections-across-tp-ranks.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)
- [Sharding the drafter's feature projection across TP and SP ranks](<./drafter-projection-tp-sp-sharding.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)

<!-- END GENERATED REFERENCES -->
