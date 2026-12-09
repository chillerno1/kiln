---
id: resident-weight-daemon-across-restarts
name: Weight cache daemon keeping sharded weights resident across server restarts
category: serving-system
secondary_categories:
  - offload-memory
summary: Per-GPU daemon processes hold the already-loaded, already-sharded weights and hand them to
  a restarted server, so a restart skips weight loading; it helps restarts only, not first starts.
hardware:
  - 8x H20-3e (SGLang's measurement)
  - 8x H200 (sm_90a)
hardware_features:
  - CUDA IPC memory handles between processes
model_features: []
models:
  - Ling-2.6-1T FP8 (upstream measurement)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - gpu-memory-snapshot-restore
  - process-checkpoint-restore-startup
  - cache-postprocessed-weights-across-loads
  - fast-load-time-weight-repack
  - preimported-forkserver-engine-core
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: "Not adopted: upstream reports ~495 s -> <1 s weight load on restart, but it only helps
      restarts and its allowlist accepts only unquantized or block-FP8 weights (Marlin/AWQ/GPTQ
      raise errors), so the team's W4A16 checkpoint would need an allowlist change"
lineage:
  origin: SGLang Weight Cache Daemon, described in the LMSYS blog post 'SGLang fast recovery' (2026-08-21).
  credit:
    - SGLang
    - LMSYS
  confidence: high
  source_urls:
    - https://huggingface.co/moonshotai/Kimi-K3/discussions/136
    - https://www.lmsys.org/blog/2026-08-21-sglang-fast-recovery
---

## What it does

Restarting a large-MoE server spends most of its startup reloading weights. SGLang's numbers for Ling-2.6-1T FP8 on
8x H20: weight loading took 495 of 527 s of startup, against 7.7 s for CUDA graph capture and 13 s for tokenizer init
(another table in the same post shows 34.9 s for graphs and 23.1 s for DeepGEMM warmup). Kimi-K3 at 1.56 TB on 2x8
H200 took 669 s to load.

SGLang's Weight Cache Daemon keeps the weights alive outside the server. One daemon process per GPU holds that GPU's
shard of the loaded weights in device memory. When the server process restarts (crash, config change, upgrade), the
new process attaches to the daemon's memory instead of reading and sharding the checkpoint again.

## How it works

Per the Muse research write-up of the upstream blog, per-GPU daemons hold the sharded weights in device memory and pass
them to a new engine through CUDA IPC, so the restarted server's tensors alias the daemon's buffers instead of being
read and sharded again. Our sources do not record SGLang's exact API or flags.

Two limits follow from the design:

- **Restarts only.** The daemon must already be running with the weights loaded. A fresh host, or a judge that
  provisions a new machine, still pays the full load.
- **Weight format must be on the daemon's allowlist.** The upstream implementation accepts only unquantized or
  block-FP8 weights; Marlin, AWQ and GPTQ checkpoints raise errors. (A likely reason, not stated in our sources: those
  paths repack weights at load time into kernel-specific layouts.)

## Why it fits the hardware and the model

The saving scales with checkpoint size and with how often a server restarts on the same machine: a 1T-parameter FP8
model on a long-lived 8-GPU node that is redeployed often gains minutes per restart. It does nothing for ephemeral GPUs
that are rented, hydrated once and released, which is how the project's Pocket Model fleets and the Muse challenge judge run.

## Results

| Source | Conditions | Weight load |
|---|---|---|
| LMSYS blog (upstream) | 1T FP8 model, 8x H20-3e, restart with daemon | ~495 s -> under 1 s |
| Muse serving (ours) | not run | rejected after research |

The Muse serving research pass logged it as "restarts only" and not a drop-in: it does not speed up the first load,
and its allowlist rejects Marlin weights, so the team's W4A16 checkpoint would have needed an allowlist change.

## Tradeoffs and pitfalls

- The daemon pins a full copy of the weights in VRAM for as long as it lives; it cannot be combined with freeing that
  memory between runs.
- Quantized formats that repack at load time are excluded unless the daemon stores the post-repack layout. See
  [cache-postprocessed-weights-across-loads](<./cache-postprocessed-weights-across-loads.md>) for the host-side version of caching the repacked form.
- For first starts, look instead at memory snapshots ([gpu-memory-snapshot-restore](<./gpu-memory-snapshot-restore.md>)), process checkpoint/restore
  ([process-checkpoint-restore-startup](<./process-checkpoint-restore-startup.md>)) and faster loaders.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [moonshotai/Kimi-K3](<https://huggingface.co/moonshotai/Kimi-K3/discussions/136>)
- [Fast Engine Recovery: Sub-Second Engine Restart for SGLang via Weight Cache Daemon](<https://www.lmsys.org/blog/2026-08-21-sglang-fast-recovery>)

## Related techniques

- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<./fast-load-time-weight-repack.md>)
- [Fork the engine core from a pre-imported process before CUDA init](<./preimported-forkserver-engine-core.md>)

<!-- END GENERATED REFERENCES -->
