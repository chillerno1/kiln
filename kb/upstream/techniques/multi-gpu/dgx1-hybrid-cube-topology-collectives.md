---
id: dgx1-hybrid-cube-topology-collectives
name: Topology-aware NVLink-only collectives on the DGX-1 hybrid cube-mesh (quad first, then twin relay)
category: multi-gpu
secondary_categories:
  - low-level-gpu
  - moe
summary: On the 8x V100 DGX-1 hybrid cube-mesh, where every GPU has NVLink to its 3 quad-mates and
  its twin (g^4) but only PCIe to the other 3, route all-gather, all-to-all and all-reduce in two
  NVLink stages (quad-mates and twin first, then the twin forwards for the far quad) with in-kernel
  peer stores and per-block sequence flags, beating NCCL's small-message floor and never touching
  PCIe.
hardware:
  - 8x V100-SXM2-32GB (sm_70)
  - DGX-1 hybrid cube-mesh NVLink2 (two quads + twin pairs; twins on double links)
hardware_features:
  - NVLink2 peer stores via UVA (peer access)
  - __threadfence_system
  - per-(stage, src, block) u32 flags with spin waits
  - uint4 copies feeding several destinations
  - sequence base in device memory for CUDA-graph replay
model_features:
  - MoE with experts split 8 ways (every GPU needs every token)
  - DP attention per GPU
  - head-parallel attention exchange
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: latency/launch
related:
  - dp-attention-ep-moe-allgather-alltoall
  - flag-in-data-small-allreduce-ll-lamport
  - head-parallel-attention-mode
  - expert-tensor-parallelism
  - nvlink-topology-verification-on-rentals
  - multi-gpu-topology-porting-map
  - graph-replay-safe-flags-and-dependency-counters
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "8 KB per GPU: 15 us (NCCL all-gather 38 us at 64 KB total); 128 KB: 25 us; 320 KB: 40 us;
      in-engine collectives about 13-17 us each after tuning, 2.2 ms of a 58.7 ms 64-session step"
  - project: volta
    status: default
    date: 2026-10-21
    result: About 20-30 us per all-to-all initially; partials sent as fp16
  - project: volta
    status: default
    date: 2026-10-23
    result: Lab LL all-reduce 7.44 -> 4.80 us at t=1, 11.3 -> 7.74 at t=2, 20.6 -> 14.7 at t=4, 36.2 ->
      27.2 at t=8; engine one session 10.73 -> 10.66 ms per step; 4 drafts on code 18.42 -> 18.08 ms
      (276.5 tok/s)
  - project: volta
    status: rejected
    date: 2026-10-23
    result: "Slower at every width: 5.77 -> 7.09 us at t=1, 7.53 -> 11.2 at t=2, 11.4 -> 20.1 at t=4,
      20.7 -> 38.9 at t=8 (18.2 us lost); not adopted"
lineage:
  origin: Original to the project's volta engine (Volta Main and Volta Scout Claude sessions),
    designed from a topology probe of the rented DGX-1; documented in [local path] DESIGN.md and
    commit messages. The 'one-shot peer-to-peer stores with ready flags' approach was in the
    original DESIGN.
  credit:
    - project contributors (Volta Main session)
    - project contributors (Volta Scout session, LL quad lab)
  confidence: high
  source_urls: []
---

## What it does

The DGX-1 (8x V100-SXM2) wires its GPUs as a hybrid cube-mesh: two quads {0..3} and {4..7}, each GPU linked by NVLink
to its 3 quad-mates and to its twin g^4 in the other quad. The other 3 GPUs (the far quad minus the twin) are reachable
only over PCIe. On volta (the project's batched DeepSeek-V4.1-Flash engine on that box), pushing a chunk to all 7 peers took
2 ms for a 2.2 MB gather because 3 of the destinations went over PCIe, and NCCL's small-message floor of 38-60 us
would have cost 4 ms or more per step at 2 collectives per layer.

The cube route uses only NVLink and needs at most 2 hops: in stage 1 a GPU sends to its quad-mates and its twin; in
stage 2 it forwards what its twin sent to its own quad-mates. Every far-quad GPU's data reaches you through its twin,
which is one of your quad-mates.

## How it works

All three collectives share one structure (`VxPeers` in `volta.cuh`): per-GPU exchange buffers reached by UVA peer
pointers, per-GPU relay buffers (all-to-all only), and per-GPU flag arrays indexed [3 stages][8 sources][8 blocks].

- `vx_copy`: 8 blocks of 256 threads; each thread loads a `uint4` from the source once and stores it to every
  destination, so one load feeds up to 4 stores.
- `vx_signal`: `__syncthreads()`, then thread 0 does one `__threadfence_system()` and bumps each receiver's
  per-(stage, src, block) u32 flag to the exchange's sequence number.
- `vx_wait`: thread 0 spins until the flag reaches the sequence number, then `__syncthreads()`.
- The sequence number is read from device memory (`*seqp + layer index`), so a captured CUDA graph can replay without
  host updates.

### All-gather (`vx_allgather`)

Stage 1: copy my chunk to my 3 quad-mates and my twin, signal. Wait for my twin's chunk. Stage 2: forward the twin's
chunk to my 3 quad-mates, signal. Then wait for the 3 quad-mates' stage-1 flags and for the 3 far-quad chunks that
arrive as stage-2 forwards from their twins. One system fence per stage.

### All-to-all (`vx_alltoall`)

Each GPU has a different message per destination (MoE partial sums going back to each token's home GPU). Stage 1:
copy my own part locally, send to the 3 quad-mates and the twin directly, and write the 3 far-quad messages into
`relay[twin][far index][from me]`; signal, including a stage-2 flag. The twin waits and forwards what I left for each
of its quad-mates. A GPU is done when its 4 neighbours (stage 0) and the far quad's 3 (stage 1, relayed) have landed.
Partials are sent as fp16.

### Quad partial-sum LL all-reduce (`vx_llquad_b`, mode 2)

The earlier LL all-reduce (`vx_llreduce`) did the all-gather pattern and then every GPU summed 8 blocks in GPU order,
so each quad link carried every block twice (2 x 8W bytes). Volta Scout's version:

1. Stage 1: send my W words only to my 3 quad-mates.
2. Each quad member sums its quad's 4 blocks in fixed GPU order, so every member of a quad holds identical S_quad bits.
3. Stage 2: send S_quad to the twin word by word as it completes; receive S_other from the twin (which computed its
   own quad's sum).
4. a = S_quad + S_other. Two-operand float addition commutes exactly, so all 8 GPUs hold the same bits, though the
   association differs from the 8-term ordered sum (about 1e-7 relative).

LL words are 8 bytes carrying 4 data bytes (flag in the data). The twin links are the double links (NV2, 48.5 GB/s vs
24.3 GB/s single), so the extra twin traffic is cheap while the quad links carry half the bytes. `VOLTA_LLQ=0` reverts
to the 8-block sum. It is used for the f32 head-parallel attention exchange (mode 0).

## Why it fits the hardware and the model

The DGX-1's link graph is not all-to-all, and the PCIe path is far slower: direct one-shot PCIe stores to the far quad
took 130-270 us, against NVLink copies at 24.3 GB/s on single-link pairs and 48.5 GB/s on double-link pairs. Measured hop latency is 1.0 us to quad-mates and twin
and 1.26 us routed to the far quad. At volta's sizes (8-320 KB per GPU per collective) the cost is dominated by hops
and flags, so a hand-written 2-stage route beats NCCL's general rings. The model side makes these collectives
frequent: with every expert split 8 ways, every token's hidden state goes to every GPU each layer (all-gather), and
partial sums come back (all-to-all), twice per layer for 40 layers.

On NVSwitch boxes (A100/H100 HGX) the same all-gather and all-to-all are a single hop and this routing is unneeded; on
PCIe-only boxes a host-staged or NCCL path is needed instead (DESIGN porting table).

## Results

| Collective | Conditions | Result |
|---|---|---|
| Cube all-gather (bench) | 8x V100, 8 KB per GPU | 15 us vs NCCL all-gather 38 us (64 KB total) |
| Cube all-gather (bench) | 128 KB / 320 KB per GPU (320 KB = 256 tokens of 5120 fp16 split 8 ways) | 25 / 40 us |
| Naive push to all 7 peers | 2.2 MB gather | 2 ms (3 PCIe peers) |
| In-engine collectives after tuning | 64-session step | about 13-17 us each, 2.2 ms of a 58.7 ms step |
| Twin-relay all-to-all | initial | about 20-30 us each |
| LL quad all-reduce, mode 2 (lab) | t = 1 / 2 / 4 / 8 tokens | 7.44 -> 4.80, 11.3 -> 7.74, 20.6 -> 14.7, 36.2 -> 27.2 us (2.65 us saved at t = 1 vs a 1.5-2 us prediction) |
| LL quad all-reduce in the engine | one session, head-parallel | 10.73 -> 10.66 ms per step; 4 drafts on code 18.42 -> 18.08 ms (276.5 tok/s) |
| Mode 1 quad sum (fp16 pairs, MoE exchange), rejected | t = 1 / 2 / 4 / 8 tokens | 5.77 -> 7.09, 7.53 -> 11.2, 11.4 -> 20.1, 20.7 -> 38.9 us (slower, losing more as t grows); not adopted |

Best configuration for the all-gather: 8 blocks, one load feeding all destinations, one system fence per stage.

## Tradeoffs and pitfalls

- Never take the PCIe hop: direct one-shot PCIe stores to the far quad took 130-270 us. Always route via NVLink in 2
  hops.
- The 2-hop structure keeps its latency (stage 2 waits on stage 1); the quad-sum trick only halves quad-link bytes, so
  at t = 1 the predicted gain sat right at the kill line (under 2 us saved per exchange) and the result had to be
  measured.
- Determinism: all 8 GPUs must hold identical bits (checked by hash every step in the engine). Any summation scheme
  must give every GPU the same association, even if it differs from the old one.
- Mode 1 lost because sending the quad sum as f32 doubled twin traffic for fp16 data and the extra conversion work
  outweighed the halved quad bytes at small t.
- Flags keyed by a device-memory sequence base are what allow CUDA-graph replay; host-written sequence numbers would
  force re-capture or host work per step.
- The kernels assume this exact topology. Read `nvidia-smi topo -m` on a rented box first: a DGX-1 with a dead link
  breaks the route silently.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Data-parallel attention per GPU with MoE across all GPUs (one all-gather and one all-to-all per layer)](<./dp-attention-ep-moe-allgather-alltoall.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<./flag-in-data-small-allreduce-ll-lamport.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [Expert tensor parallelism instead of expert parallelism](<./expert-tensor-parallelism.md>)
- [Verify NVLink topology on rented multi-GPU boxes before hydrating them](<./nvlink-topology-verification-on-rentals.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<../methodology/multi-gpu-topology-porting-map.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)

<!-- END GENERATED REFERENCES -->
