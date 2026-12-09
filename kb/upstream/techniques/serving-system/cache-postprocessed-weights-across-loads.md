---
id: cache-postprocessed-weights-across-loads
name: Save post-processed/packed weights so later loads skip transforms (expert packs, final-state
  tensors)
category: serving-system
secondary_categories:
  - offload-memory
summary: Persist the tensors exactly as the engine uses them after its load-time transforms (Volta's
  per-GPU packed experts plus the tier plan that made them; vLLM's final named parameters after key
  mapping, fusion and dtype conversion, plus a fixed KV byte budget), so later starts copy bytes
  straight to their GPU destinations instead of re-quantizing, repacking or profiling memory.
hardware:
  - 8x V100-SXM2-32GB (DGX-1 NVLink2)
  - RTX 5090
  - L40S
hardware_features:
  - /dev/shm tmpfs
  - direct writes into destination GPU tensors
model_features:
  - MoE routed experts repacked per GPU placement
  - fused qkv/gate-up projections
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5-0.8B
bottleneck: latency/launch
related:
  - fixed-kv-byte-budget-skip-profiling
  - prebaked-compile-cache-per-gpu
  - gpu-memory-snapshot-restore
  - process-checkpoint-restore-startup
  - resident-weight-daemon-across-restarts
  - on-gpu-codebook-requant-at-load-scale-search
  - multi-gpu-tiered-expert-placement
  - direct-io-parallel-pread-pinned-staging-loader
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: "a pack skips the ~3 minute GPU repack at load; published pack: 15,172 cb3 + 188 cb2
      experts, 27.5 GB per GPU on 8x V100"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: initial profile Qwen3.5-0.8B BF16 on RTX 5090 (CPU checks only); a related L40S cache-bundle
      run cut vLLM profile/cache/warmup 77.32 -> 1.42 s and ready time 171.1 -> 61.5 s
lineage:
  origin: Volta's expert packs are original to Volta (project contributors, Volta Main session).
    Switchyard's final-state profile builds on vLLM's sharded_state loader
    (ShardedStateLoader.save_model), extended with a layout receipt and a fixed KV budget that skips
    vLLM's profile_run.
  credit:
    - the project team
    - Volta Main session
    - Codex Switchyard agents
    - vLLM project (sharded_state loader)
  confidence: high
  source_urls:
    - https://docs.vllm.ai/en/stable/examples/features/sharded_state/
---

## What it does

Many engines transform weights on every start: requantize experts into a kernel layout, fuse q/k/v, convert dtypes,
map checkpoint keys, then measure free memory with a dummy forward to size the KV cache. When the inputs (model,
format, GPU, placement) have not changed, the output of all that work has not changed either. This technique saves
the final, device-ready bytes once, together with the parameters that produced them, and loads them directly on later
starts.

## How it works

### Volta: expert packs and the /dev/shm cache

Volta serves DeepSeek-V4.1-Flash over 8 V100s with routed experts quantized to codebook formats and placed per GPU by
a tier plan. Building that store from the official checkpoint takes about 3 minutes of GPU packing per start.

- **Pack (`VOLTA_PACK`).** A pack directory holds each GPU's packed experts and a `manifest.json` with the tier plan
  and placement that made them. The engine then loads a checkpoint without routed experts (the `base/` directory,
  made by `hf/strip_experts.py`, which strips and re-shards) plus the pack, with no requantization. The published HF
  repo carries `base/` and `pack-27.5gb-8xv100/`; `plans/` in the repo holds that pack's plan (15,172 cb3 and 188
  cb2 experts) and the routing counts that chose the tiers. A pack requires the original GPU topology.
- **Cache (`/dev/shm/vcache`).** Without a pack, `Experts::build` converts and uploads the experts each GPU owns,
  layer by layer, and writes the packed store to `/dev/shm/vcache`. The cache key hashes `FORMAT`, the total word and
  scale sizes, the owner map, layer and expert counts, and a content sample of the model: for every layer, the length
  plus the first and last 512 bytes of the gate, up and down matrices of the first and last expert. The file layout is
  a header `[n][l, e, bits, gu_w, gu_s, dn_w, dn_s as u64]`, then the words, then the scales. `VOLTA_CACHE=0`
  disables it.

### Switchyard: vLLM final-state tensors and a fixed serving profile

- **Bake.** On the target GPU, the preparation helper runs vLLM's normal loading, warmup and one representative
  decode, then calls `ShardedStateLoader.save_model`. HF key mapping, projection fusion, dtype conversion and
  sharded-state export all happen here. `switchyard-final-state.json` records runtime ID, source model content ID,
  model class, vLLM/Torch versions, rank, partition size, every final tensor's name, shape, dtype and stride, a layout
  hash, and that the post-load bake completed. The safetensors are packed into 4 MiB extents for transport.
- **Serve.** The loader builds the model, verifies its filtered state against the receipt, and copies each tensor
  straight into its destination: `CompletedWeights.destinations` maps final tensor name to the contiguous GPU tensor,
  and direct staging writes to its `uint8` view, so there is no full temporary GPU tensor and no second
  device-to-device copy. The model's HF `load_weights` is never called.
- **Fixed memory.** The serving profile (`compiled/serving-profile.json`, schema version 1, purpose
  `fixed_serving_budget`) binds runtime ID, model content ID, layout hash, library builds, GPU name/capability/total
  memory, dtype, context/batch limits, partition, attention backend, KV settings and compile/graph modes. The engine
  must be started with `--kv-cache-memory-bytes 1073741824`. A patched `Worker.determine_available_memory` checks all
  identities and current free memory and returns the fixed budget without `profile_run`. Any mismatch fails rather
  than silently falling back to profiling.

## Why it fits the hardware and the model

Both cases have deterministic, expensive transforms keyed by a small set of inputs. For Volta the transform is a
GPU requantization of hundreds of GB of MoE experts into a placement-specific layout. For Switchyard's small Qwen
models the transforms are cheap per tensor, but vLLM's memory profiling and warmup dominated startup on rented GPUs,
where every start is a cold start. `/dev/shm` works for Volta because the 8x V100 host has the RAM to hold the packed
store between engine restarts.

## Results

| project | conditions | result |
|---|---|---|
| Volta | 8x V100, DeepSeek-V4.1-Flash-1017 | pack or cache skips the ~3 minute GPU repack (`--model` path packs at load and caches in /dev/shm/vcache); for scale, the earlier phase-1 engine (dsx v5 2-bit experts) loaded in ~200 s with Q8 dense weights and ~330 s when it requantized dense weights to 6-bit (DESIGN.md line 237) |
| Switchyard | Qwen3.5-0.8B BF16, RTX 5090, eager, context 64, 1 sequence, KV 1 GiB + 1 GiB headroom | initial profile; CPU checks only (budget admission, layout mismatch, direct named copies, incomplete-state rejection); CUDA correctness needs a serving rollout |
| Switchyard | fresh L40S, Qwen3.5-0.8B, prepared 3.9 MB cache bundle (compile caches plus persisted memory plan) | ready 171.1 -> 61.5 s; vLLM profile/cache/warmup phase 77.32 -> 1.42 s; 32-call burst 656 output tok/s, p95 first content 633 ms |

The L40S measurement is from Switchyard's "GPU compiler-cache reuse" result, where vLLM logs confirm the persisted
memory plan was applied. It measures cache reuse plus the skipped profiling together, on one pair of allocations, and
does not isolate the final-state tensor copy.

## Tradeoffs and pitfalls

- The fixed KV size must be re-measured per GPU memory size and per context/batch profile; the initial profile covers
  one model on one GPU.
- Bind every input into the key or receipt. A stale pack or cache silently serves wrong weights. Volta's content
  sample (first and last expert of each layer) is a cheap guard, not a full hash: an edit confined to middle experts
  would not change the key.
- Switchyard's initial path rejects quantization, MoE, noncontiguous state and multi-worker partitions.
- A Volta pack is tied to its GPU topology (8-way placement); a different GPU count needs a new pack.
- `/dev/shm` contents vanish on reboot and count against RAM.
- CPU-to-GPU DMA remains; this removes the transforms and profiling, not the copy itself.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Sharded State - vLLM](<https://docs.vllm.ai/en/stable/examples/features/sharded_state/>)

## Related techniques

- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Weight cache daemon keeping sharded weights resident across server restarts](<./resident-weight-daemon-across-restarts.md>)
- [On-GPU codebook re-quantization at load with group-scale search](<../quant-weights/on-gpu-codebook-requant-at-load-scale-search.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)

<!-- END GENERATED REFERENCES -->
