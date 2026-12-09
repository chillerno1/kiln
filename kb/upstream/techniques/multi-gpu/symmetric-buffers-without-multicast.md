---
id: symmetric-buffers-without-multicast
name: Point-to-point symmetric buffers allocated without multicast mappings
category: multi-gpu
secondary_categories:
  - serving-system
summary: Buffers that peers only read by point-to-point loads or copies (helper expert banks,
  sequence-parallel reduce-scatter slots and flags, all-gather storage) do not need NVSwitch
  multicast objects, so rendezvous them with TORCH_SYMM_MEM_DISABLE_MULTICAST set for that one call;
  on the Muse Spark 8x H200 stack this cut multicast mappings per rank from ~65 to 2, made each
  rendezvous 14-35 ms instead of ~150 ms, and removed most of the exposure to a node fault that hung
  a TP8 server at weight load.
hardware:
  - 8x H200 SXM (sm_90a) NVLink node with NVSwitch
hardware_features:
  - NVSwitch multicast objects (cuMulticastCreate / cuMulticastAddDevice)
  - CUDA VMM
  - torch symmetric memory
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - vmm-symmetric-memory-not-legacy-ipc
  - prefill-helper-experts-p2p
  - symmetric-memory-epoch-flag-barriers
  - nvls-multimem-collectives
  - sequence-parallel-layernorm-rs-ag
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: Multicast mappings per rank ~65 -> 2; rendezvous 14-35 ms vs ~150 ms each (first 2.2 s); TP4
      A/B vs speed2 24/24 requests, branch counters identical, outputs and speed unchanged
lineage:
  origin: Original to the Muse serving team (Dev D, on a Supervisor request after a startup hang);
    uses PyTorch's TORCH_SYMM_MEM_DISABLE_MULTICAST environment variable, probed to be read at each
    rendezvous in torch 2.14. No outside source cited in the notes.
  credit:
    - Muse serving Dev D
    - Muse Supervisor (robustness request)
    - PyTorch symmetric memory (TORCH_SYMM_MEM_DISABLE_MULTICAST)
  confidence: medium
  source_urls: []
---

## What it does

PyTorch symmetric memory (`torch.distributed._symmetric_memory`) allocates a buffer on every rank and, at rendezvous,
exchanges peer pointers. By default it also creates an NVSwitch multicast object for the buffer and adds every GPU to
it, so the buffer gets a `multicast_ptr` usable by `multimem.*` instructions. That costs setup time and driver
resources, and it can fail.

Most of the Muse serving team's symmetric buffers are never read through a multicast address. Peers read them with
plain P2P loads or `cuMemcpy` copies. For those buffers the team turns multicast off at allocation time and keeps it
only where a kernel needs it.

## How it works

`rendezvous_without_multicast` (in the team's `sp_collective_gemm_workspace.py`):

1. Set `TORCH_SYMM_MEM_DISABLE_MULTICAST` in the environment.
2. Allocate and rendezvous the buffer. torch 2.14 reads the variable at each rendezvous, so this buffer comes back with
   `multicast_ptr == 0`.
3. Restore the variable's previous value, so later buffers (stock custom all-reduce) get multicast again.
4. If a multicast mapping appears anyway, raise into the helpers' existing all-ranks fallback, which turns the feature
   off on every rank.
5. Log once: "Point-to-point symmetric buffers are mapped without multicast".

The team classified every symmetric buffer by how peers read it:

| Buffer | Peer access | Multicast |
|---|---|---|
| Helper expert banks (60 per rank, ~54 GB) | P2P loads and copies | off |
| SP point-to-point reduce-scatter slots and flags | P2P | off |
| SP all-gather storage (kind "ag") | P2P copies | off |
| Stock custom all-reduce buffers (2) | multicast reads | kept |
| CUTLASS GEMM-RS workspace (kind "rs") | multicast reads | unused under the team's flags |

speed2's other symmetric buffers (`torch_symm_mem.py`, `triton_symm_mem_ag.py`) are stock and read multicast, so they
kept it too.

## Why it fits the hardware and the model

Multicast objects exist only on NVSwitch systems and are a finite driver resource that must be set up on every GPU
in the group. A design with many symmetric buffers per rank (here 60 helper banks, one per layer) multiplies both the
setup time and the chance that one `cuMulticastAddDevice` call fails on one rank. Any engine that uses symmetric
memory for point-to-point exchange can apply this; only buffers touched by `multimem.ld_reduce`, `multimem.st` or
`multimem.red` need multicast.

## Results

| Check | Result |
|---|---|
| Probe `bench/online/mcast_probe.py`, H200:4 | Buffers allocated with the variable set have `multicast_ptr` 0; buffers allocated after unsetting it get multicast again, on all 4 ranks |
| Rendezvous time | 14-35 ms without multicast vs ~150 ms with (the first one 2.2 s); 60 banks start several seconds faster |
| Mapping count per rank at load | ~65 (custom all-reduce 2, helper banks 60, SP 3) -> 2 (custom all-reduce) |
| TP4 A/B vs speed2, in-domain, graph mode | 24/24 requests per arm; 1,089 branch counters identical; cross logprob 1.41 vs own-noise 0.80-1.42 (speed2) / 0.95-1.38 (candidate); custom all-reduce still "multicast = True"; no driver or symmetric-memory errors |
| Helpers in modes on / fail on rank 1 / joint | All rc 0; fail mode turns helpers off on every rank and still serves |

No isolated speed gain was shown; it was kept in speed3 for reliability.

## Tradeoffs and pitfalls

- **A warning can be a hang.** The trigger: on speed1's TP8 server rank 6 logged `CUDA_ERROR_UNKNOWN` from
  `cuMulticastAddDevice` (`init_multicast_for_block`, `CUDASymmetricMemory.cu:691`) as a warning, then every rank waited
  in the rendezvous until the c10d timeout. A fallback that only catches allocations that raise does not cover a
  warning followed by a hang.
- **It was a node fault.** The same build later started cleanly, and LINEAGE records it as a node fault. The change reduces exposure; it does
  not fix the driver. A run that times out with no startup log (Nov 13's scored run cfe8af29) cannot be checked for
  this error after the fact.
- **The variable is process-global.** Set it for one rendezvous and restore it, or every later symmetric buffer,
  including those that need multicast, loses it.
- **Check after allocation.** The per-call behaviour was probed on torch 2.14 only. The team's helper raises if a
  multicast mapping appears anyway, which is what catches a torch version that reads the variable differently.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Use symmetric-memory rendezvous, not legacy CUDA IPC, for peer access to VMM-allocated memory](<./vmm-symmetric-memory-not-legacy-ipc.md>)
- [Peer-to-peer helper experts for the busiest expert-parallel rank in prefill](<./prefill-helper-experts-p2p.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)

<!-- END GENERATED REFERENCES -->
