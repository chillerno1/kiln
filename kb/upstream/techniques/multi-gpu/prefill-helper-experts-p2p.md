---
id: prefill-helper-experts-p2p
name: Peer-to-peer helper experts for the busiest expert-parallel rank in prefill
category: multi-gpu
secondary_categories:
  - moe
  - prefill-batching
summary: For each prefill chunk, every rank computes the same deterministic plan from the
  all-gathered routes; the least-loaded ranks pull 1-2 of the busiest rank's hottest experts
  peer-to-peer from the owner's symmetric-memory weight bank into a small transient bank and compute
  part of their routes, so the chunk no longer waits for the slowest expert rank; on 8x H200 it cut
  the busiest-rank median from 3.94 to 3.64 ms/layer and p90 from 5.00 to 3.73 ms with 54 MiB of
  scratch instead of a 1.6 GiB resident replica.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
hardware_features:
  - NVLink P2P loads and copies
  - torch symmetric memory (symm_mem.empty + rendezvous)
  - CUDA VMM allocations
model_features:
  - MoE top-8 of 256 routed experts with skewed per-rank load
  - EP8 static expert placement
  - ~27 MiB per NVFP4 expert
  - 16K-token prefill chunks
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - eplb-live-routing-placement-rebalance
  - vmm-symmetric-memory-not-legacy-ipc
  - symmetric-buffers-without-multicast
  - per-step-expert-replica-assignment
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - sequence-parallel-layernorm-rs-ag
  - ep-all-to-all-vs-allgather
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "One H200: busiest-rank median 3.94 -> 3.64 ms/layer, p90 5.00 -> 3.73 ms; modeled wait
      0.566 -> 0.030 ms (cap 1); removing helpers later hurt fixed-history walls 1.42% / 0.65% at 1
      / 4 users; in speed3 (official 2.569x)"
lineage:
  origin: "ISER-MoE-style per-chunk helper slots from TensorRT-LLM (#21492 / #21373, as cited in Dev
    D's notes), adapted by the Muse serving team: a peer-to-peer pull from the owner's static bank
    replaces ISER's multicast push."
  credit:
    - TensorRT-LLM ISER-MoE authors
    - Muse serving Dev D (design, plan, banks)
    - Muse serving Dev B (E as a launch parameter, in-domain bank construction)
    - Muse Supervisor (asked for the ISER pricing)
  confidence: medium
  source_urls: []
---

## What it does

In expert-parallel serving, each of the 8 ranks owns 32 of the model's 256 routed experts. A prefill chunk's routing
is skewed, so one rank usually has more routes than the others, and the post-expert reduce-scatter waits for it. On
the Muse Spark stack this wait was 77.8 ms per 16K-token chunk on rank 0 (run 12), and 68.7-86.7 ms across ranks in
run 23, out of a 581 ms chunk.

Helpers move part of the busiest rank's work to idle ranks for that chunk only. Every rank already sees all routes
(they are all-gathered for sequence parallelism), so every rank can compute the same plan without communicating. A
helper rank pulls the chosen expert's weights directly from the owner's memory over NVLink and computes a share of
that expert's routes; the owner computes the rest. Every route is still computed on exactly one rank.

## How it works

1. **Static banks in symmetric memory.** At load, each layer's four expert-bank tensors are placed in one
   `symm_mem.empty` buffer (16-byte-aligned offsets) and `symm_mem.rendezvous(buffer, tp_group.device_group.group_name)`
   gives every rank the peer base pointers. A peer's tensor address is peer base + offset. The banks hold static
   weights, so there is no cross-rank flag: the owner never waits for a reader.
2. **Per-chunk plan, identical on every rank.** From the all-gathered routes, count each expert's rows. A
   deterministic split assigns part of an overloaded expert's routes to the least-loaded rank(s), with a cap of 1-2
   helper experts per rank per layer and moves of at least 128 rows. An expert can be split to two receivers.
3. **Pull.** The helper fetches the expert into one of two transient banks (layers L and L+1), cap x 27 MiB each, by
   P2P copy from the owner's bank. The copies run during the expert phase, when no sequence-parallel collective is
   using NVLink, and the receiver is by construction the least-loaded rank, so it has slack before it needs the
   weights.
4. **Compute.** The helper runs one extra grouped-kernel launch on an E = 1 bank (Dev B made the expert count E a
   launch parameter; E = 32 stays bit-equal to before). The owner runs its own launch on the reduced route set.
5. **Fallback.** If the symmetric bank fails to allocate on any rank, helpers turn off on every rank, and the server
   still serves ("Muse expert helpers off on every rank: symmetric bank failed on rank 1"). Decode never takes the
   helper path; helpers turn on for passes of at least 4,096 tokens.

**Design choice against alternatives (run-9 counts, fit on 32 forwards, tested on 195):**

| Design | Prefill wait (stock 0.566 ms) | Memory per GPU | Decode effect |
|---|---|---|---|
| eplb3 home placement (one rebalance on real traffic) | 0.148 | 0 | removes the repeating part, 0.9-1.3 ms per cycle |
| Resident replica (option A), cap 1, refit every 32 | 0.100 (0.086 with placement) | 1.6 GiB | none |
| Per-chunk helpers, cap 1 | 0.029 (0.004 with placement) | 54 MiB | none |

The team took home placement plus per-chunk helpers; option A was dropped. The busiest sender ships 2.66 experts per
layer on average, at most 6 (72-160 MiB, ~0.2-0.4 ms of copy).

## Why it fits the hardware and the model

NVLink P2P on an 8x H200 node lets a rank read a 27 MiB NVFP4 expert from a peer in roughly 0.07 ms, cheap compared
with the ~1 ms of imbalance it removes per layer. Muse Spark's 256-expert top-8 routing gives per-rank loads that
differ by several percent within a chunk, and because the plan uses that chunk's own counts it needs no history, no
rebalancing pause and no fit to warm-up traffic. On a PCIe box without P2P the same idea would need host staging and
would rarely pay.

## Results

| Measurement | Result |
|---|---|
| Modeled wait per layer (route_offload_price.py --same-chunk) | 0.566 -> 0.030 ms at cap 1 (p90 0.064), 0.001 at cap 2 |
| Split microbench, Modal H200:1, run-9 skews, owner unsplit -> split (E = 1 bank) | median 3.78 -> 2.77 ms, p90 4.94 -> 2.85, max 8.07 -> 2.80 |
| Helper launch vs rows | 0.46 / 0.50 / 0.51 / 0.57 / 0.69 / 0.97 ms at 128 / 256 / 512 / 1,024 / 2,048 / 4,096 rows (~0.45 ms floor + 0.13 us/row; owner saves 0.157 us per moved row) |
| Realized share of modeled reduction | 75% (median), 90% (p90), 89% (max) |
| Predicted per 16K chunk | 50-61 ms saved of 581 ms (8.6-10.5%) |
| LINEAGE summary, one H200 | busiest-rank median 3.94 -> 3.64 ms/layer, p90 5.00 -> 3.73 ms |
| e2e3 joint gate, H200:4, 10-20K prompts | rc 0 in modes off / on / fail / joint; peak +12 MiB per GPU for helpers; logprob drift inside run-to-run noise |
| Ablation in the final stack | removing helpers hurt fixed-history walls 1.42% / 0.65% at 1 / 4 users; removal killed |

## Tradeoffs and pitfalls

- **Legacy CUDA IPC does not work with VMM allocators.** The first build shared banks with `cudaIpcGetMemHandle`-style
  handles. This SGLang image allocates through CUDA VMM ("CUDA VMM selected POSIX_FD backing"), so the handles did not
  describe the memory: mapping "succeeded" and the pull kernel read an illegal address in the first prefill graph
  warm-up. `CUDA_LAUNCH_BLOCKING=1` put the fault in the pull. The fix was symmetric memory ([revision omitted]); see
  [vmm-symmetric-memory-not-legacy-ipc](<./vmm-symmetric-memory-not-legacy-ipc.md>).
- **A correctness check on random bytes proves nothing.** The first split check filled banks with
  `randint(0, 0x78)`, which made every expert output zero, so "bit-equal" compared zeros (LESSONS 88). In-domain banks
  (`pack_projection` on random codes, block scales 64-126, Marlin global scales) gave nonzero outputs.
- **Results are not bit-identical, and that is normal.** With real banks, 0.005-0.4% of elements on split experts
  differed by 1-4 BF16 steps: the grouped kernel's result for a row depends on how many rows its expert has (tile
  shapes). Stock already has this effect whenever chunk composition changes, so the helpers add no new kind of
  difference, but they need the same teacher-forced check as any numerics change.
- **The helper launch has a ~0.3-0.45 ms floor.** Most of it was torch prep in `expert_rows` over all 131K route
  slots. Compacting the helper's routes to its own tokens helped only at small sizes (0.28 vs 0.41 ms at 128 rows,
  nothing from ~4K rows). Removing the floor means running the helper expert inside the receiver's own launch, or a
  planner that charges the floor per move.
- **Fuse the split.** The torch route split took 0.59-0.84 ms per call and had to become one fused kernel (~20-50 us).
- **Memory during load.** Rebinding bank attributes to views of the symmetric buffer frees the old tensors, but at most
  one layer's old bank (~864 MiB at TP8) is held twice during weight load, before KV sizing. The joint build with
  EPLB took 3.53 GB/GPU of peer warmup before KV sizing.
- **Too many multicast mappings.** 60 symmetric banks per rank each got a multicast mapping by default, which raised
  the exposure to a node's multicast setup failure; they were later mapped without multicast (see
  [symmetric-buffers-without-multicast](<./symmetric-buffers-without-multicast.md>)).
- **Test rigs can lie.** The tiny-model TP4 rig lacks features of the real checkpoint (text-only, smaller host memory),
  and rig prompts must cross every size threshold the patch branches on, in both eager and graph-replay modes
  (LESSONS 86, 86b). On Nov 14 every TP4 rig run of the helpers silently served Marlin, because the tiny checkpoint's
  FP8 scales were outside the grouped kernel's domain; Dev C caught it before the 8-GPU run. A rig run proves a path
  only if the log shows that path engaged, so each new path needs in-domain weights and a one-shot log line
  (LESSONS 86c).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [EPLB expert placement rebalance from live routing](<../moe/eplb-live-routing-placement-rebalance.md>)
- [Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory](<./vmm-symmetric-memory-not-legacy-ipc.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)
- [Per-step expert replica and token-split assignment](<../moe/per-step-expert-replica-assignment.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)

<!-- END GENERATED REFERENCES -->
