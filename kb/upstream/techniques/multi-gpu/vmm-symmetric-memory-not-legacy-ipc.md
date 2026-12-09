---
id: vmm-symmetric-memory-not-legacy-ipc
name: Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory
category: multi-gpu
secondary_categories:
  - methodology
  - serving-system
summary: Legacy CUDA IPC handles (cudaIpcGetMemHandle, torch's _share_cuda_ / _new_shared_cuda) do
  not describe memory from CUDA VMM allocators, so in a stack that allocates through VMM the peer
  mapping appears to succeed and the first peer read faults with an illegal address; allocate
  peer-readable buffers with torch symmetric memory (symm_mem.empty + rendezvous) and build peer
  pointers from the rendezvous instead.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node
hardware_features:
  - CUDA VMM (cuMemCreate / cuMemMap, POSIX_FD shareable handles)
  - legacy CUDA IPC (cudaIpcGetMemHandle)
  - NVLink P2P
  - torch symmetric memory
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - prefill-helper-experts-p2p
  - symmetric-buffers-without-multicast
  - symmetric-memory-epoch-flag-barriers
  - cuda-graph-lifetime-safety-rules
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: Fixed the helper banks' illegal-address fault on first prefill graph warm-up; e2e3 gate
      passed in modes off / on / fail / joint on H200:4
lineage:
  origin: Original lesson of the Muse serving team (Dev D, Nov 14, 2026), recorded as Supervisor
    LESSONS 90; the fix uses PyTorch's symmetric memory API, which the team's sequence-parallel
    workspace already used.
  credit:
    - Muse serving Dev D
    - Muse serving Dev A (e2e rig that exposed the crash)
    - PyTorch symmetric memory
  confidence: high
  source_urls: []
---

## What it does

To let one GPU read another's buffer, a process can export a legacy CUDA IPC handle (`cudaIpcGetMemHandle`, or
PyTorch's `_share_cuda_` / `_new_shared_cuda` which wrap it) and the peer opens it. That only works for memory from the
classic `cudaMalloc` path. Allocators built on CUDA's virtual memory management API (VMM: `cuMemCreate`, `cuMemMap`,
exportable as POSIX file descriptors) produce memory that legacy IPC handles do not describe.

The Muse serving stack's SGLang image allocates through VMM. When the team's prefill helper experts shared their weight
banks through legacy IPC, the peer mapping returned without error and the first P2P read crashed. The fix is to
allocate those buffers through PyTorch symmetric memory and take peer addresses from its rendezvous.

## How it works

1. Allocate each layer's peer-readable tensors (four bank tensors) as views into one `symm_mem.empty` buffer, at
   16-byte-aligned offsets.
2. Call `symm_mem.rendezvous(buffer, tp_group.device_group.group_name)` once at startup. It returns each peer's base
   pointer for the buffer.
3. The address of a peer's tensor is that peer's base pointer plus the tensor's offset. Put these in the pointer
   table the pull kernel reads.
4. Rebind the model's bank attributes to the views so the old tensors are freed when the function returns.
5. If the symmetric allocation fails on any rank, turn the feature off on every rank.

Symmetric memory handles VMM allocations itself, so the peer pointers it returns are valid for P2P loads and copies.

## Why it fits the hardware and the model

Any multi-GPU stack that mixes a VMM-based allocator (expandable segments, custom pools, frameworks that use
`cuMemCreate`) with hand-rolled peer sharing is exposed. The failure does not show at mapping time, only at the first
access, which can be deep inside a CUDA graph warm-up.

## Results

| Before | After ([revision omitted]) |
|---|---|
| Illegal address in `_pull_kernel` during the first prefill graph warm-up (Dev A's modal-rig-cleanup-e2e-tp4-1114-041409, Dev D's e2e2) | e2e3 gate on H200:4 (dflash_e2e_w4.py, in-domain scales, 10-20K prompts, concurrency 1 and 4): rc 0 in modes off / on / fail-on-rank-1 / joint; helpers on 4/4 ranks; peak memory +12 MiB per GPU; logprob drift inside run-to-run noise |

The helpers built on this fix were kept in the speed3 stack (official 2.569x).

## Tradeoffs and pitfalls

- **"Succeeds" is not success.** The mapping returned normally; the first read faulted with an invalid device ordinal
  or illegal memory access, past any startup fallback that only catches errors at allocation.
- **Find the faulting kernel with blocking launches.** `CUDA_LAUNCH_BLOCKING=1` on the rig moved the reported fault from
  wherever it surfaced to the pull kernel.
- **Look for the allocator's log line.** "CUDA VMM selected POSIX_FD backing" in the server log is the tell.
- **Memory during load.** While rebinding, at most one layer's old bank (~864 MiB at TP8) is held twice, during weight
  load and before KV sizing; plan the KV pool after that.
- **Symmetric memory brings multicast by default.** Each rendezvous also creates an NVSwitch multicast mapping unless
  disabled; for buffers read only by P2P, disable it (see [symmetric-buffers-without-multicast](<./symmetric-buffers-without-multicast.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)
- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
