---
id: tensor-parallel-tp2-over-pcie
name: Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active
  MoE and for MLA q/o splits on x4)
category: multi-gpu
secondary_categories:
  - methodology
summary: "Megatron-style tensor parallelism splits every layer's projections across two GPUs and
  all-reduces each layer's output; on the project's 2x RTX 3090 box with no P2P and a PCIe 3.0 x4
  second link it works for a dense 27B (the project's HyperQwen fork: 77-104 tok/s on Qwen3.8-27B
  with MTP-4) but was rejected for Qwen4-35B-A3B in q4x (80+ all-reduces per token, ~3.2 ms of sync)
  and, by a cost model, for splitting DeepSeek-V4.1's q_b/o_b projections in dsx (break-even round
  trip ~39 us against an expected 80-110 us)."
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via chipset (PHB), no NVLink/P2P"
  - i7-12700K + 128 GB DDR4-3200 (the test machine)
hardware_features:
  - NCCL all-reduce over host-staged PCIe
  - mapped host memory + stream memory ops (dsx/q4x handoff)
model_features:
  - A3B MoE with small per-token compute
  - Gated DeltaNet + Qwen Sparse Attention layers
  - MLA q_b / o_b dense projections
  - 4 KV heads x 64 layers (Qwen3.8-27B)
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-27B
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: PCIe
related:
  - pipeline-parallel-layer-split
  - moe-expert-split-across-gpus
  - nccl-free-allreduce-via-mapped-host-memory
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - column-split-small-projections-across-tp-ranks
  - vocab-sharded-sampling-across-gpus
  - slow-pcie-slot-second-gpu-options
  - expert-tensor-parallelism
  - compressed-activation-exchange-over-pcie
projects:
  - project: q4x
    status: rejected
    date: 2026-12-03
    result: Estimated 80+ NCCL all-reduces per token, ~3.2+ ms pure sync per token; projected 170 tok/s
      M=1 vs 204 for the chosen split; never built
  - project: dsx
    status: rejected
    date: 2026-10-23
    result: "Split q_b/o_b across GPU0/GPU1: break-even round trip R ~39 us, expected 80-110 us,
      predicted -4.1 ms/token at R ~90 us; best case +1.9 ms at R ~15 us; not proposed; kill
      criterion R >= 40 us"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Golden profile TP=2, 262,144 context, BF16 KV, MTP-4, 12 GiB KV per GPU: creative 77.44 /
      code 103.84 / long_context 76.46 tok/s vs llama.cpp Q5 41.72 / 60.43 / 38.85; prompt ~740-913
      tok/s"
lineage:
  origin: Tensor parallelism is Megatron-LM's (Shoeybi et al.). HyperQwen (syv-ai, maintainer
    mhenrichsen) runs vLLM TP=2; the project team forked it. The rejections for q4x and dsx are
    original cost analyses in the project's projects.
  credit:
    - NVIDIA Megatron-LM (Shoeybi et al.)
    - syv-ai / mhenrichsen (HyperQwen)
    - the project team (HyperQwen fork, golden profile)
    - q4x coordinator (greenfield research)
    - DSX Dev 4 (q/o split budget, on a Supervisor idea)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1909.08053
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Tensor parallelism (TP) splits each weight matrix across GPUs: column-parallel for the first projection of a block,
row-parallel for the second, so each GPU reads half the weights and produces a partial sum that an all-reduce
combines. For decode at batch 1, which is weight-bandwidth bound, TP=2 halves the bytes each GPU reads per token. The
price is one or two all-reduces per layer, every token, on the critical path.

On NVLink that price is a few microseconds. On the project's the test machine box it is much more: there is no P2P between the two
3090s, so NCCL stages every all-reduce through host memory, and GPU1 hangs off a PCIe 3.0 x4 chipset link. Three
projects looked at TP on this box and reached different answers depending on how much work each layer does per
all-reduce.

## How it works

**The cost model.** Per token, TP=2 saves about half of each layer's weight-read time and adds one all-reduce per
reduction point. It pays when

```
sum over layers (t_layer / 2)  >  n_allreduce x t_allreduce   (+ any extra dense work)
```

With exchanges measured at 12-25 us over this link (q4x's handoff: 24.2 us per hop at 4 KB, 37.5 us at 32 KB), a
model needs on the order of 100 us of weight reads per reduction point before TP=2 helps.

**Dense 27B: works.** the project's fork of HyperQwen (vLLM with ~60 patches) runs Qwen3.8-27B / Twin-Turbo-709 AWQ with
`--tensor-parallel-size 2`, 262,144 context, BF16 KV, four-token MTP, vision and prefix caching, with a fixed 12 GiB KV
budget per GPU, from `start-twin-turbo-golden.sh` (backend on loopback :18020, UI on :8090; power limits unchanged).
Each layer of a dense 27B reads enough bytes that halving them outweighs the all-reduce. the project's own native engine for
the same model, q38x, also runs TP=2 on this box, with two all-reduces per layer (after attention and after the MLP,
each fused with the residual add and the next RMSNorm) exchanged through mapped host-memory slots and flags instead of
NCCL, and a Q8 payload for the all-reduce once a pass has at least 4 tokens (`use_q8_ar = tp2 && t >= 4` in
`crates/q38x-cuda/src/model.rs` ~line 1619); see [nccl-free-allreduce-via-mapped-host-memory](<./nccl-free-allreduce-via-mapped-host-memory.md>) and
[compressed-activation-exchange-over-pcie](<./compressed-activation-exchange-over-pcie.md>). Its lm_head is split by vocabulary across the two GPUs (see
[vocab-sharded-sampling-across-gpus](<./vocab-sharded-sampling-across-gpus.md>)).

**A3B MoE (q4x): rejected.** Qwen4-35B-A3B activates ~3B parameters per token across 40 layers that each contain
attention or GDN, QSA and MoE blocks. TP=2 would issue 80+ NCCL all-reduces per token; at 12-25 us each that is more
than the whole ~10 ms step budget the blueprint targeted, and the research projected ~3.2+ ms of pure sync per token
and 170 tok/s at M=1 against 204 for the alternative. It would also complicate GDN and QSA state. q4x chose an
asymmetric expert split instead (two handoffs per layer through mapped memory, with GPU0's shared expert and own
experts hiding GPU1's round trip), and kept a layer pipeline as an A/B mode.

**Within-layer q/o split for MLA (dsx): rejected by budget.** In dsx (DeepSeek-V4.1-Flash), the dense `q_b` and `o_b`
GEMVs are 8.0 ms of the critical path at 766-796 GB/s. The Supervisor proposed running half of each on GPU1. Whole-layer
splits cannot help batch-1 decode (the GPUs would take turns), so it would be a TP split of two matrices per layer, each
adding a GPU0 -> GPU1 -> GPU0 round trip R over the x4 link. DSX Dev 4's budget:

- q (~81 us per layer) gains only if R < ~40 us (half its work); o (~118 us) only if R < ~59 us.
- The existing GPU1 expert handoff, the same kind of round trip, bounds R at roughly 80-110 us.
- Half of q/o is ~3.1 GB of Q8_0 weights, which would evict ~370 of GPU1's ~2,181 resident experts, putting ~3 more
  points of expert picks on the CPU (~+0.9 ms of wait).
- Per token: 40 x (100 - 2R) us minus ~0.9 ms. At R ~ 90 us: -4.1 ms (loses). Break-even R ~ 39 us. Best case
  (R ~ 15 us): +1.9 ms.

It was not proposed; the kill criterion was a measured round trip of at least 40 us.

## Why it fits the hardware and the model

TP=2 needs a high ratio of per-layer weight bytes to all-reduce latency. A dense 27B has it even over host-staged PCIe;
a 3B-active MoE does not, because each layer's active weights are small and the all-reduce count per token stays the
same. MLA's q/o projections are big enough to tempt, but they are two separate reduction points per layer and moving
their weights to GPU1 displaces experts that GPU1 was serving. On NVLink or P2P-capable PCIe the latency floor drops and
the trade looks different.

TP also constrains shapes. HyperQwen's docs note `--tensor-parallel-size 3` is invalid for Qwen3.8-27B: TP needs the KV
head count (4) and the TP size to divide one another, and pipeline parallelism needs an even split of 64 layers, so a
third card cannot join; the advice is a TP=2 engine on two cards plus a second standalone engine on the third.

## Results

| Project | Model | Setting | Result |
|---|---|---|---|
| HyperQwen (the project team fork) | Qwen3.8-27B Twin-Turbo-709 AWQ | TP=2, MTP-4, 262K context, BF16 KV | creative 77.44, code 103.84, long_context 76.46 tok/s (llama.cpp Q5: 41.72 / 60.43 / 38.85); prompt 740-913 tok/s |
| q4x | Qwen4-35B-A3B | TP=2 costing | ~3.2+ ms/token sync, 170 vs 204 tok/s projected; not built |
| dsx | DeepSeek-V4.1-Flash | q_b/o_b split across GPUs | -4.1 ms/token predicted at R ~90 us; break-even ~39 us; not proposed |

q4x's eventual expert split reached 102.4-127.7 tok/s at raw M=1 (136.7 with its layer pipeline) and 308-454 tok/s
with speculative decoding in live serving at 2.8K-3.5K agent context on the same box, which is the comparison that matters for the rejection.

## Tradeoffs and pitfalls

- **Count all-reduces per token, not per layer.** Hybrid models put several reduction points in each layer (attention
  or GDN, QSA, MoE); the count, times the per-exchange latency, decides.
- **Moving dense weights onto the second GPU evicts what it was doing.** dsx's budget charged the q/o split for the
  ~370 experts it would push off GPU1.
- **Pin the KV pool under TP.** HyperQwen's launcher skips its single-card `KV_MEM` pin when TP > 1, so the pool is
  sized from `GPU_UTIL` and moves by ~0.92 GiB depending on whether the torch.compile cache was warm: "booted at 146k
  yesterday, OOMs today". Set `KV_MEM` explicitly before measuring.
- **Device order.** On mixed boxes `CUDA_VISIBLE_DEVICES=0,1` can name a different pair than `nvidia-smi` shows unless
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set (HyperQwen issue #216).
- **Projections are not measurements.** The q4x and dsx numbers are cost-model estimates; the HyperQwen numbers are
  the only measured TP=2 results on this box.

- **Expandable allocator segments break custom all-reduce graph capture (HyperQwen gotcha 3).** With
  `--tensor-parallel-size 2` and CUDA graphs, capture aborted at `custom_all_reduce.cuh:164 'invalid argument'`: that
  line is the `cudaIpcGetMemHandle` in `get_graph_buffer_ipc_meta()`, and a VMM (expandable) segment has no IPC handle to
  export (2x RTX 3090 NVLink, driver 595.91.07, CUDA 13.2, vLLM 0.28.0, HyperQwen issue #163). `NCCL_P2P_LEVEL=SYS` did
  not help; `--enforce-eager`, `--disable-custom-all-reduce` or `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` all
  got a server up, but they are not equivalent: C1 greedy decode was 171.8 tok/s on NCCL against 182.8 on custom
  all-reduce (+6.4%, same 3.32 tokens per step, every concurrency up to C8 better). Turn the allocator option off before
  turning custom all-reduce off; long-context fragmentation with it off was not yet soaked.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](<https://arxiv.org/abs/1909.08053>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Column-split replicated small projections across TP ranks with an all-gather](<./column-split-small-projections-across-tp-ranks.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [Expert tensor parallelism instead of expert parallelism](<./expert-tensor-parallelism.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)

<!-- END GENERATED REFERENCES -->
