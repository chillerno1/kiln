---
id: two-stream-prefill-microbatch-overlap
name: Split prefill into micro-batches on two streams to overlap compute with memory or communication
category: prefill-batching
secondary_categories:
  - multi-gpu
  - launch-fusion
summary: Split a long prefill chunk into two (or more) token micro-batches, or pair two requests'
  chunks, and run them on two CUDA streams one phase apart, so one lane's memory-bound glue,
  collectives or busiest-rank expert wait hide under the other lane's GEMMs; on H200 all three Muse
  attempts lost to SM and HBM interference, persistent-kernel deadlocks or memory caps.
hardware:
  - H200 SXM (sm_90a)
  - 8x H200 NVLink node
  - single H200 (kernel challenge)
hardware_features:
  - concurrent kernels on SM subsets (CTA caps, cluster caps)
  - CUDA streams and events
  - NCCL with one communicator per micro-batch
  - NVLink peer copies
model_features:
  - MoE with expert-parallel rank skew (busiest/mean - 1 = 0.566)
  - sequence-parallel attention with all-gather / reduce-scatter per layer
  - memory-bound per-token glue between GEMMs
  - 62 layers (16 full + 46 sliding-window 2048)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - DFlash2 drafter
bottleneck: other
related:
  - comm-compute-overlap-prior-art
  - copy-engine-allgather-overlapped-with-shard-gemm
  - early-allgather-on-comm-stream
  - green-context-dispatch-partition
  - in-house-persistent-megakernel-attempts
  - prefill-glue-byte-floor-audit
  - prefill-gemm-power-throttling
  - nvls-multimem-collectives
  - fused-matmul-reduce-scatter
  - sequence-parallel-layernorm-rs-ag
  - prefill-helper-experts-p2p
  - large-prefill-chunk-size
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "probe on H200: pooler-shaped GEMM (1398 us) beside a boundary-shaped memory kernel (584 us)
      hid only 115 us at the best 48-CTA cap (20% vs a 40% gate); GEMM slowed to ~1875 us; not
      built"
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "pair streams on 8x H200: 3.39% / 5.71% faster at 8K / 40K prefix vs a 6% gate, KILL;
      repaired mb2 on next5l: 16-/32-user wall +5.50% / +4.34% slower, 137.47 GB peak, KILL;
      reopened Nov 19 on exact AF, paired read KILL: median saving -90.4 ms per full 16K chunk
      against a +20 ms bar (slowest rank ~419-422 ms control vs ~506-522 ms mb2)"
lineage:
  origin: Two micro-batch overlap of communication and compute in prefill is DeepSeek's (profile-data
    / open-infra-index) and SGLang's --enable-two-batch-overlap; mb2 reused SGLang's
    TboForwardBatchPreparer.filter_batch splitter. Intra-device nano-batching of compute, memory and
    network ops is NanoFlow (efeslab). The compute/memory variant for the single-GPU kernel was
    proposed independently by the 2026-10-26 ceiling audit; the two-request pairing study (pair8x2)
    was Dev B's / codex-b's own design.
  credit:
    - DeepSeek (deepseek-ai/profile-data)
    - SGLang / LMSYS (two-batch overlap)
    - efeslab (NanoFlow)
    - "vLLM (DBO, PR #63483)"
    - Microsoft (TokenWeave)
    - the project's Muse kernel team (ceiling audit, Dev C probe, Dev D design)
    - the project's Muse serving team (Dev D mb2, Dev B / codex-b pair streams)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2408.12757
    - https://arxiv.org/abs/2505.11329
    - https://github.com/deepseek-ai/profile-data
    - https://github.com/efeslab/Nanoflow
    - https://github.com/microsoft/tokenweave
    - https://github.com/sgl-project/sglang/pull/8144
    - https://github.com/vllm-project/vllm/pull/63483
    - https://lmsys.org/blog/2025-05-05-large-scale-ep/
---

## What it does

A single prefill chunk runs its layer as a strict sequence: GEMMs that keep the tensor cores busy and leave HBM
mostly idle, then memory-bound glue (norms, SwiGLU, routing, gathers, combines) that saturates HBM and leaves the
tensor cores idle, and on a multi-GPU node, collectives during which both may idle. If the chunk is split into two
micro-batches and the second runs one phase behind the first on another stream, each lane's idle resource can be
filled by the other lane's work. The same idea applies across requests: two requests' chunks on two streams average
out each other's expert-parallel rank skew.

the project's Muse work tried three variants on H200. None survived its gate. This page records the mechanism, the numbers
and why each lost, because the interference terms they ran into apply to any second-stream scheme on Hopper.

## How it works

**Compute vs memory, single GPU (Muse kernel challenge, `prefill_layer`).** At first-turn prefill (16,384 new
tokens) the v26 trace spent about 7.0 ms of a ~8.86 ms first-turn sliding layer in compute-bound GEMMs and about 1.4 ms
in memory-bound kernels: boundaries 882 us, SwiGLU 180, combine 121, gather 99, router reduce 80, rmsnorm 70 (1,432 us
post-attention). Dev D's design split the 16K tokens into C chunks, ran chunk k on stream `S[k % 2]` with an event per
phase, and lagged chunk k+1 by one phase so its GEMMs ran while chunk k ran a memory phase. Causal attention needs
chunk k's K/V written before chunk k+1's attention, so stage 1 chunked only the post-attention part (o-proj onward),
which is per token. The GEMMs had to leave a share f of the SMs free: cuBLASLt's SM-count target for dense GEMMs, the
existing max-active-clusters cap for QuACK, and a grid cap (a second context with a smaller `hw_info.sm_count`) for
CUTLASS's persistent grouped MoE. Chunking has its own costs, which the design priced at T = 16,384:

| C | MoE padding (TN256) | extra weight reads | extra graph nodes | dense M |
|---|---|---|---|---|
| 1 | 3.9% | 0 | 0 | 16,384 |
| 2 | ~8% (+~120 us) | +570 MB (~140 us of HBM) | ~+25 (~+25 us) | 8,192 |
| 4 | ~15% (+~330 us) | +1.7 GB | ~+75 | 4,096 |

The build was gated on a probe: a pooler-shaped GEMM beside a boundary-shaped memory kernel capped at 32, 48 and 64
CTAs, against the serial sum. It had to hide at least 40% of the memory kernel's serial time.

**Two micro-batches per sequence-parallel chunk (mb2, Muse serving, 8x H200 TP8).** Each 16K SP prefill chunk was
split into two halves with SGLang's `TboForwardBatchPreparer.filter_batch` (balanced sequence boundary; a sequence is
cut in two when the split is worse than 48/52, and the second half reads the first half's KV as prefix). Half B ran
one layer behind half A on a side stream. A's collectives used the torch TP group and B's a separate pynccl
communicator, so the two halves never shared a NCCL queue. Split passes ran eagerly, outside CUDA graphs. Variants
added an adaptive split with KV reserve (mb2), a multimodal split (mb2a), an embedding fallback (mb2c), a strict
multimodal fallback (mb2d) and a graph-only FA3 split guard (mb2e). The target was the chunk's exposed communication:
about 106 ms of a ~503 ms per-GPU 16K first-turn chunk, plus ~16 ms idle.

**Two requests' chunks on two streams (pair streams, Dev B structural item #2).** Instead of one 16K chunk of one
request, run two 8K chunks of different requests on two streams, each with its own NCCL group, launched layer by
layer. The emulator (`serve/candidates/devb-pair-streams.py`) ran an emulated 62-layer Muse SP forward per rank with
the real per-rank shapes and op order: all-gather [T, 8192], qkv GEMM, FA3 (16 q / 2 kv heads x 64; 16 full layers on
prefix P, 46 sliding with window 2048), o GEMM, reduce-scatter, pooler GEMM on T/8 rows, all-gather [T, 4096],
experts, reduce-scatter, unpooler. Experts were BF16 GEMMs with the same FLOPs as the NVFP4 grouped kernel, scaled by a
per-(layer, rank) load factor drawn from gamma-distributed expert popularity tuned to busiest/mean - 1 = 0.566 (from
real run-9 counts). Variants: `one16` (today), `seq8x2` (two 8K passes in series, the cost of halving the GEMMs),
`pair8x2` (two streams, same load factors), `pair8x2i` (independent load factors, the realistic two-request case),
and `nocomm` arms with collectives skipped. The go rule was fixed before the 8-GPU run: pair8x2 at least 6% faster
than one16 on skewed loads at both prefixes (about 37 ms per chunk, roughly +1.2% geomean), and seq8x2 within 3% of
one16.

## Why it fits the hardware and the model

The idea needs one lane's bottleneck resource to be idle while the other lane runs. On a single H200 that holds for
SMs vs HBM only if the GEMM can give up SMs without slowing in proportion, and only if the memory kernel and the GEMM
do not compete for HBM. Neither held. Prefill GEMMs at M = 16K still read weights and activations from HBM, so the
probe's GEMM slowed by about a third beside the memory kernel. Persistent GEMMs take every SM, so a concurrent kernel
waits unless the GEMM is capped, and capping costs the GEMM roughly its share of SMs.

Across GPUs the case is better, because collectives leave SMs idle and MoE rank skew leaves some ranks waiting for the
busiest one. Two independent requests have independent skew, so pairing them averages the busiest-rank wait, which
is why pair8x2i beat pair8x2. But NCCL kernels run on SMs, and the outside data (below) shows SM interference eats most
of the hidden time on Hopper unless communication moves to copy engines or multimem. Muse's MoE also used a
persistent kernel (`moe_wgs`) that needs every CTA resident, which makes any second stream a deadlock risk.

## Results

**Kernel challenge (single H200, first-turn case 4, Dev C's probe, 2026-10-26):**

| Arm | Time |
|---|---:|
| GEMM alone | 1,398 us |
| Memory kernel alone, uncapped (~2.76 TB/s) | 584 us |
| Memory kernel capped at 32 / 48 / 64 CTAs | 1,604 / 1,130 / 906 us |
| Serial sum, uncapped | 1,990 us |
| Overlapped on a side stream, cap 32 / 48 / 64 | 1,905 / 1,875 / 1,898 us |

The best cap (48 CTAs) hid 115 us of the 584 us kernel, 20% against the 40% gate. Priced over the real memory phases
(0.20 x 1,432 us = ~285 us gross upper bound) against C = 2's own ~120 us padding, ~25 us of nodes and part of ~140 us
of weight rereads, the net was about zero, so it was not built. The audit's original estimate had been -0.4 to -0.9 ms
per first-turn case (board +1.2 to 3.0%). An earlier compute-vs-compute attempt (v27: QuACK W13 beside the dab2 MoE
kernel at T <= 1024, with `Q_SMS` cluster caps and a `D2_CTAS` grid cap) was also killed: QuACK caps alone gave
0.994 / 0.989 (Q_SMS 116) and 0.965 / 0.981 (Q_SMS 100) of v26's speed, and any dab2 cap was far worse (0.933 / 0.942
down to 0.534 / 0.637), because dab2 at small T needs every SM and QuACK loses time in proportion to SMs taken.

**Pair streams (8x H200, slowest rank, median of 3, ms per 62-layer forward of 16,384 new tokens, 2026-11-16):**

| Variant | 8K prefix, skewed | 40K prefix, skewed | 8K balanced | 40K balanced |
|---|---:|---:|---:|---:|
| one16 (today) | 500.71 | 572.34 | 434.92 | 509.23 |
| seq8x2 | 505.35 (+0.93%) | 582.08 (+1.70%) | 434.47 | 511.18 |
| pair8x2 | 483.75 (-3.39%) | 539.64 (-5.71%) | 392.46 (-9.76%) | 460.54 (-9.56%) |
| pair8x2i (independent loads) | 458.34 (-8.46%) | 529.65 (-7.46%) | | |
| nocomm16 (no collectives) | | | 325.38 | 399.60 |

The verdict line in the job log is `VERDICT KILL {"8192": {"pair_saving": 0.0339, "seq_cost": 0.0093}, "40960":
{"pair_saving": 0.0571, "seq_cost": 0.017}}`. The 4-GPU rig run two days earlier had given 6.8% / 6.4%, which is
why it went to 8 GPUs. On balanced loads pairing hid about 42-49 ms of the ~110 ms gap between one16 and the
no-collective floor, roughly 39-44%. The realistic pair8x2i arm did better than the gated arm, but the design also
needed a scheduler rewrite and was priced at only +1.2 to 1.5% of the score, and the emulator used stand-ins (eager
mode, BF16 expert GEMMs instead of the persistent NVFP4 grouped kernel, plain NCCL, qkv width 1,280 against the real
2,304). Real serving also has about 91 ms per chunk of copy-engine peer copies that both lanes would share. It was
shelved.

**mb2 (8x H200 TP8 serving):** the first 8-GPU comparison hit an illegal access and peaked at 137.24 GB, over the
+2 GB memory cap. The write-back/workspace version timed out in the watchdog. mb2 with adaptive split and KV reserve
passed the small rig with peak memory 1.4 GB lower, but TP8 failed on input embeddings before serving. mb2a passed a
small rig at 124,242 MiB peak and mb2c a forced TP4 split at 8,192 + 8,192 rows, both inconclusive on eight GPUs.
mb2d hit an illegal access on all four ranks at 40K. mb2e hit illegal accesses in both arms and was reverted; a
separate workspace-lifetime fix resolved that crash. Run 22 (wsmb2-q) hung at 32 users with every rank hitting the
300 s watchdog. The repaired two-micro-batch build on the next5l stack finally served cleanly but made 16- and 32-user
walls 5.50% and 4.34% slower and peaked at 137.47 GB, and was killed on speed and memory. On Nov 19 mb2 was reopened
on the exact AF stack for a one-rig first-failure reproduction, with an all-eight-GPU peak of at most 134.52 GB and a
gate of at least 20 ms median paired savings on the slowest rank per full 16K chunk. The unforced probe passed closed
all-eight-GPU memory at 129.021 GB (a forced-cap probe had peaked at 140.958 GB live), and the closed paired read
(`MB2_DIRECT_KILL`) then gave a median saving of -90.40 ms per full 16K chunk against the required +20 ms: the
slowest rank took about 419-422 ms per chunk on the control and 506-522 ms on mb2, with peaks of 130.871 and
129.608 GB. That closed mb2 again.

**Outside numbers collected on 2026-11-17 (claims and published tables, not reproduced):** SGLang's TBO on H100 EP32
prefill +27-35% (all-to-all only, LMSYS); vLLM DBO pure-TP all-reduce overlap on MI355X TP4, TTFT at 16K 468 -> 304
ms; vLLM PR #44677 on 4x H200 Qwen3-32B TP4, prefill +5.0 to +8.1% from 8x4K up, but compute kernel time rose 838 ->
987 ms and NCCL all-reduce time 248 -> 541 ms, so only ~63 of 248 ms of exposed all-reduce was recovered; NanoFlow's
ablation, overlapping network-bound kernels alone 1.07x on 8x A100; TokenWeave on 8x H100 up to 1.28x prefill latency
with comm capped at 2-8 SMs via multimem. See [comm-compute-overlap-prior-art](../multi-gpu/comm-compute-overlap-prior-art.md).

## Tradeoffs and pitfalls

- **HBM is shared, not just SMs.** The probe's GEMM slowed from 1,398 us to ~1,875 us beside a capped memory kernel.
  A plan that assumes the GEMM only loses its capped SM share overestimates the gain by about 2x.
- **Capping SMs costs persistent GEMMs in proportion.** dab2 at small T and QuACK both lost time roughly in proportion
  to the SMs taken. Before building, run the side-by-side probe with the real kernel shapes and caps, against the
  serial sum, and set a hide-fraction gate.
- **Persistent spin kernels deadlock beside a second instance.** Muse's `moe_wgs` (132 CTAs, one per SM, spinning on
  counters other CTAs publish) makes progress only when every CTA is resident. In SP passes of about 2K-6K tokens
  each half has at most 3,072 MoE tokens and so picks `moe_wgs`. Two of them side by side, or one beside the other
  half's peer-spinning collectives, can each be partly resident and wait forever. Rule from the hang audit: refuse the
  split whenever a half would use `moe_wgs`, or serialize the halves' MoE. Larger halves use the grouped kernel, which
  is safe.
- **One communicator per micro-batch.** Both mb2 and vLLM's DBO give each micro-batch its own NCCL communicator; two
  lanes sharing one queue serialize. Separate signal pads and channels per lane too.
- **Memory.** Two halves in flight need two sets of activations and workspaces. mb2 repeatedly ran over the serving
  memory cap (137.24 and 137.47 GB against a 134.52 GB ceiling), and workspace lifetimes across streams caused illegal
  accesses until fixed.
- **A backend swap at startup can silently disable the split.** In run 20 (8x H200, Nov 13) mb2 never split a pass:
  `--speculative-adaptive` switched the DFlash block from 8 to 16 before the first request and replaced the target's
  attention backend, and mb2 had attached its two micro-batch backends only to the original one. The server log had
  no split message at all, and the TP4 rig runs had not used that flag. The only active change was that every
  4,096+-token pass ran eagerly and unsplit, which also freed 7.25 GB of prefill graphs that post-capture KV sizing
  then gave to the KV cache (40.12 vs 32.79 GB), raising the peak about 7 GB when those eager passes needed their
  activations. Dev D's fixes: attach the micro-batch backends to any swapped-in backend (cd2370f), run one
  micro-batched 16,384-token pass at startup and hold its peak out of KV sizing (b8645b4, 5.69 GB reserved; peak
  123.99-124.09 GB vs 125.02-125.50 GB without mb2 on the rig), and keep the prefill input buffers at stock size so
  the startup dummy batch fits (af54428). Grep the server log for the split marker in every run.
- **The run 20 crash was a regrown workspace, not the split.** The SP all-gather and reduce-scatter GEMMs share a
  symmetric-memory workspace; an unsplit eager pass larger than any captured graph made the code allocate a bigger
  one and free the old one, while captured prefill graphs still pointed at it. The illegal access surfaced later at
  FA3's `_balanced_split_metadata`, the next sync point. Keeping outgrown workspaces allocated (devd-wsfix 165a843,
  4 lines) fixed prompts up to 126,000 tokens with and without graphs (see cuda-graph-lifetime-safety-rules).
- **A logprob gap on a split can be rounding.** On the TP4 tiny-model rig, 2 of 4 prompts ended on a different
  token with the split: each GEMM sees half the rows and plain NCCL collectives, which moves last bits, and in a tiny
  random model a last-bit change can flip one row's expert. A debug build that reran each split pass unsplit and
  compared residuals per layer found 3-17 scattered differing rows per sequence at layer 0, not whole sequences,
  which rules out wrong prefix or attention metadata; running both halves on one stream gave the same differences,
  which rules out a race.
- **CUDA graphs.** No known Hopper implementation keeps split prefill steps inside graphs; SGLang and vLLM run them
  eagerly. mb2's graph-only FA3 guard (mb2e) crashed.
- **Smaller GEMMs and padding.** Halving M costs efficiency and adds MoE tile padding (3.9% -> ~8% at C = 2), and each
  chunk rereads weights. Measure the series arm (seq8x2, or C = 2 without overlap) and require it to stay near free.
- **Emulators flatter the idea.** The pair-streams emulator lacked the persistent NVFP4 kernel, CUDA graphs and the
  ~91 ms per chunk of copy-engine traffic that both lanes would share.
- **Overlap of two compute-bound kernels cannot win.** The v27 kill said nothing about compute vs memory; the audit
  caught that conflation, and the later probe answered it separately.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NanoFlow: Towards Optimal Large Language Model Serving Throughput](<https://arxiv.org/abs/2408.12757>)
- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](<https://arxiv.org/abs/2505.11329>)
- [deepseek-ai/profile-data](<https://github.com/deepseek-ai/profile-data>)
- [efeslab/Nanoflow](<https://github.com/efeslab/Nanoflow>)
- [microsoft/tokenweave](<https://github.com/microsoft/tokenweave>)
- [\[Feature\] improve TBO: two chunk overlap](<https://github.com/sgl-project/sglang/pull/8144>)
- [\[Core\]\[DBO\] Dual batch overlap under pure tensor parallelism (split PR of M3.1)](<https://github.com/vllm-project/vllm/pull/63483>)
- [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](<https://lmsys.org/blog/2025-05-05-large-scale-ep/>)

## Related techniques

- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<../multi-gpu/comm-compute-overlap-prior-art.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<../multi-gpu/copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Early expert-input all-gather on a side communication stream](<../multi-gpu/early-allgather-on-comm-stream.md>)
- [Green-context SM partition for MoE token dispatch](<../multi-gpu/green-context-dispatch-partition.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<../launch-fusion/in-house-persistent-megakernel-attempts.md>)
- [Prefill glue kernel byte-floor audit and launch-shape tuning](<../methodology/prefill-glue-byte-floor-audit.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<../hardware-os/prefill-gemm-power-throttling.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<../multi-gpu/nvls-multimem-collectives.md>)
- [Fused matmul + reduce-scatter for the output projection (torch symm_mem)](<../multi-gpu/fused-matmul-reduce-scatter.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<../multi-gpu/sequence-parallel-layernorm-rs-ag.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<../multi-gpu/prefill-helper-experts-p2p.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)

<!-- END GENERATED REFERENCES -->
