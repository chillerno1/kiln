---
id: single-gpu-quantizer-worker-pool
name: Independent single-GPU quantizer worker pool
category: quant-calibration
secondary_categories:
  - methodology
  - multi-gpu
summary: Run one isolated quantizer process per GPU (CUDA_VISIBLE_DEVICES pinned) over a job list of
  (layer, role, bpw) tiles with an on-disk cache, instead of exllamav3's multi-GPU tile
  quantization, so no data crosses a slow PCIe link and no CUDA context is shared between devices.
hardware:
  - 2x RTX 3090 (sm_86)
  - GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via PCH
  - no P2P/NVLink; 8-GPU rented pods
hardware_features:
  - process-level GPU isolation via CUDA_VISIBLE_DEVICES
  - atomic file rename as a job claim
model_features:
  - many independent expert matrices per layer (256-384 routed experts)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
bottleneck: PCIe
related:
  - resumable-layer-cache-quant-pipeline
  - exclusive-gpu-lock-idle-check
  - exl3-qtip-trellis-quant
  - patch-exllamav3-quantizer-new-trellis
  - batched-cuda-gptq-many-experts
  - multi-pod-layer-block-quantization
  - teacher-logit-kl-quality-gate
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: exllamav3 multi-GPU quantize corrupted L00-L08 (rel-RMSE 1.44, KL 0.9886); single-GPU pool
      tiles had rel-RMSE 0.018-0.045 and the rebuilt model scored KL 0.1479; one 3090 does a 5.0 bpw
      gate_up tile in 72-73 s, down in 42-44 s
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured (tooling)
  - project: dsx
    status: default
    date: 2026-10-21
    result: 21 workers (3 per GPU on GPUs 1-7) quantized the full DeepSeek-V4.1-Flash T16 model on an
      8-GPU pod; throughput not recorded
  - project: q38x
    status: default
    date: 2026-12-07
    result: 64 layers of Qwen3.8-27B in about 49 min on one 3090; the second GPU only holds the
      17408x17408 down_proj Hessian
lineage:
  origin: "Original to the project's projects: a workaround for exllamav3's multi-GPU quantize path
    (turboderp's ExLlamaV3, whose single-GPU quantize_exl3 the workers still call). No external
    source for the pool design was found."
  credit:
    - turboderp (ExLlamaV3 quantizer)
    - the project team + q4x/qfnx/dsx/q38x agent sessions
  confidence: medium
  source_urls:
    - https://github.com/turboderp-org/exllamav3
---

## What it does

Quantizing a MoE model's experts with a trellis quantizer is GPU-hours of Viterbi search, but the work is
embarrassingly parallel: each expert matrix is quantized against its own Hessian with no dependence on the others.
ExLlamaV3 offers a multi-GPU path (`quantize_tiles_multigpu`) that splits one tensor's tiles across devices and
synchronizes them. On the project's the test machine box the second 3090 hangs off the chipset at PCIe 3.0 x4 with no peer-to-peer, so
any cross-GPU traffic is slow, and q4x found that the multi-GPU path silently produced corrupted layers.

The pool replaces it with one independent process per GPU. Each process sees exactly one device
(`CUDA_VISIBLE_DEVICES=<id>`, so it addresses it as `cuda:0`), loads its own weights and Hessians from disk, quantizes
whole tiles with the single-GPU quantizer, and writes each result to a shared on-disk cache. Nothing is exchanged
between GPUs, and a crash or a bad device affects only its own jobs.

## How it works

**q4x `quant/trellis_pool.py`.**

1. Expand one or more bit plans (`--plans trellis_backhalf_5.0,trellis_5.0`) into jobs `(layer, role, bpw)` with role
   `gu` (gate_up) or `dn` (down). Deduplicate across plans by `(layer, role, k2)` where `k2 = round(2 * bpw)`, and
   drop any job whose tile file `L{l:02d}_{role}_k2_{k2}.safetensors` already exists in the cache.
2. Optionally cut the list to `--limit N` jobs, to keep a GPU lease bounded on a shared box.
3. Assign whole layers to GPUs round-robin (`layer_to_gpu = gpus[i % n]` over the sorted pending layers), so each
   layer's Hessian file `L{l:02d}.pt` is loaded on only one GPU and only once.
4. Start one `multiprocessing` process per GPU with the `spawn` context. Each sets `CUDA_VISIBLE_DEVICES`, limits torch
   to 4 CPU threads, reads the expert tensor for its job from the safetensors source, and calls
   `quantize_experts_trellis(W, H, bpw, devices=[cuda:0], sigma_reg=0.025, batch_size=32 or 64, codebook="mul1")`.
5. Each finished tile is saved to `<path>.gpu{id}.tmp` and renamed into place with `os.replace`, then logged with its
   proxy error and time (`[gpu1] L10 gu k=5.0 (k2=10) proxy=0.000166 in 73.1s`). The parent raises if any worker exits
   non-zero.

`ablate.py` and `quantize_trellis.py` read the same tile cache, and q4x's later RCO bit-allocation experiment used
the tile database as its candidate set.

**qfnx Phase A** improves the scheduling: instead of a static round-robin, it puts one task per layer on a
`multiprocessing` queue, followed by one `None` sentinel per GPU, and each per-GPU worker pulls the next layer when
it is free (work stealing). Worker tracebacks go to an error queue that the parent prints before failing. Phase B then
streams the cached tensors into the pack, quantizing inline on one GPU anything still missing.

**dsx `quant/t16/t16_worker.py`** decouples the pool from the forward chain. The chain writes each expert's weights
and Hessians to `DUMPDIR/LNN/eNNN.pt`; workers claim an expert by renaming its file (atomic on one filesystem),
quantize gate, up and down with exllamav3's single-device `quantize_exl3` on the T16-patched build, and write a stats
JSON that marks the expert done. A restart skips finished experts and first reclaims the files the worker had
claimed. `Q_THREADS` (default 2) caps torch's CPU threads because pods cap CPUs by cgroup, and `t16_full.sh` runs three
workers per GPU on GPUs 1-7.

**q38x** takes the minimal form: it calls the quantizer strictly sequentially on one device "to avoid any
cross-thread/P2P CUDA context races inside exllamav3_ext", and uses the second GPU only to hold the 1.2 GB
17408 x 17408 `down_proj` input Hessian.

## Why it fits the hardware and the model

The pool fits any box where GPUs are poorly connected. On the test machine GPU0 has PCIe 4.0 x16 to the CPU and GPU1 has PCIe 3.0
x4 through the chipset (about 3.3 GB/s), with no NVLink and no P2P, so splitting one tensor's tiles across the two
cards means staging data through host memory at x4 speed. Independent processes keep each GPU busy on its own
layers with only local traffic.

The total work is large enough that parallelism matters. dsx estimated about 50 GPU-hours on a 3090 for all
40 x 384 DeepSeek-V4.1-Flash experts in T16 (16.3 s per expert at K 1.5/1.5/2, mostly exllamav3's fractional-K
Viterbi kernel; the tested revision), which is why it ran 21 workers on a rented pod.

MoE models make the jobs naturally coarse. A Qwen4-35B-A3B layer has 256 experts per role, so one job (all experts of
one role in one layer) runs for 40-75 s and the per-job overhead of loading a Hessian file is small. Partitioning by
layer means each layer's Hessians (per-expert `H1[e]` of 2048 x 2048 and `H2[e]` of 512 x 512) are loaded once.

## Results

The decisive result was a correctness failure, not a speedup. In q4x, the `trellis_backhalf_int5.2` configuration
first scored KL 0.988610 and top-1 74.49% against the BF16 teacher on the 6-sequence, 7,418-position eval, even
though the quantizer's H-weighted proxy error looked normal (about 0.00017). Per-layer
dequant relative RMSE showed that layers 9-39, quantized by the single-GPU pool, had no bad experts (rel-RMSE
0.018-0.045), while layers 0-8, cached from an earlier run with `devices=[cuda:0, cuda:1]` through exllamav3's
`quantize_tiles_multigpu`, had rel-RMSE 1.44. The agent deleted those 18 tile files, patched `ablate.py` to stay
single-GPU per call, and re-ran the pool: 18 jobs in 605.9 s on two 3090s. The same configuration then scored KL
0.147851, top-1 91.56%, NLL 0.5629, the numbers that shipped as `qwen4-best.q4x` (All-6 column).

Per-job times on one RTX 3090 at 5.0 bpw (`k2=10`, mul1 codebook, per-expert Hessians): 71.6-73.4 s for a layer's
256 gate_up experts and 41.8-44.1 s for its 256 down experts; a 6.0 bpw down tile took 50.8 s. A 16-job chunk (layers
9-16, both roles) finished in 487.1 s on the pair. No timing for the exllamav3 multi-GPU path was recorded in a form
we could check, so the pool's speed advantage over it is unmeasured. (One harvest note puts the multi-GPU path at
about 75 s per layer over the x4 link; no log backing that figure was found.)

## Tradeoffs and pitfalls

- **Validate every layer by dequantized error, not by the quantizer's own proxy.** The corrupted layers were caught
  only by the end-to-end KL eval and localized by per-layer dequant rel-RMSE against the source weights. Make that
  check part of the pool (q4x's good range for 5 bpw experts was 0.018-0.045).
- **Static round-robin leaves a GPU idle** when layers differ in cost (6.0 bpw down tiles take longer than 5.0).
  qfnx's work-stealing queue fixes that; dsx's claim-by-rename does too, at expert granularity.
- **Each process loads its own copy** of the source tensor and Hessians, so host RAM use scales with the number of
  workers. dsx's pods apply backpressure (at most about 3 layers of dumps on disk) to bound it.
- **Pin CPU threads per worker.** Torch defaults to all cores in every process; with several workers per GPU and a
  cgroup CPU cap, oversubscription slows everything (`torch.set_num_threads(4)` in q4x, `Q_THREADS=2` in dsx).
- **Take the box's GPU lock.** On the shared the test machine box every run goes under `flock [local path]`
  ([exclusive-gpu-lock-idle-check](<../methodology/exclusive-gpu-lock-idle-check.md>)), and `--limit N` keeps one lease short.
- Use the `spawn` start method. Forked children inherit a parent CUDA context, which is unsafe once torch has touched
  the GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [Resumable per-layer cache in quantize/pack pipelines](<./resumable-layer-cache-quant-pipeline.md>)
- [Exclusive GPU lock and idle check before benchmarks](<../methodology/exclusive-gpu-lock-idle-check.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
