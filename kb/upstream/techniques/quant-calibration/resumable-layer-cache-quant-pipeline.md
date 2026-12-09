---
id: resumable-layer-cache-quant-pipeline
name: Resumable per-layer cache in quantize/pack pipelines
category: quant-calibration
secondary_categories:
  - methodology
summary: Write each finished unit of quantization (a layer, a tile or an expert) to disk atomically
  and skip it on restart, so a crash late in a multi-hour quant, often in the cheap pack step, costs
  seconds to rerun instead of a full recalibration.
hardware:
  - 2x RTX 3090 (sm_86)
  - 8-GPU rented pods
hardware_features: []
model_features:
  - layer-by-layer calibration of models too large for VRAM
models:
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - single-gpu-quantizer-worker-pool
  - layer-streamed-calibration-forward
  - multi-pod-layer-block-quantization
  - sequential-quantized-input-calibration
  - exclusive-gpu-lock-idle-check
projects:
  - project: q38x
    status: default
    date: 2026-12-07
    result: Twin-Turbo-709 pack crashed on a TensorSpec missing nbytes after ~49 min of layer
      quantization; the 64-layer tile cache let the pack be rerun alone (packed file 5 min after the
      crash); vanilla 27B pack 867 tensors, 19.47 GiB in 17.3 s
  - project: q4x
    status: default
    date: 2026-12-03
    result: Corrupted layers L00-L08 were found, their 18 tile files deleted and only those rebuilt
      (605.9 s on 2x3090); KL 0.9886 -> 0.1479
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured (tooling)
  - project: dsx
    status: default
    date: 2026-10-22
    result: unmeasured (tooling); resumes the full-model T16 quant on a pod after an MPS fault
lineage:
  origin: Original to the project's projects as an engineering pattern (checkpoint-and-skip is a
    general practice, not from a specific source). dsx's v41 chain (October 2026, derived from
    Xolotl's tools) and T16 pod scripts had it first; q4x, q38x and qfnx carried it forward.
  credit:
    - project contributors/Codex/Antigravity agent sessions
  confidence: medium
  source_urls: []
---

## What it does

A post-training quant of a large model is a long pipeline: build the calibration set, stream it through the model
layer by layer collecting Hessians, run an expensive quantizer (EXL3/T16 trellis Viterbi search, GPTQ) on every
matrix, then pack everything into the engine's container. The expensive part is in the middle, and the most
bug-prone part is often the pack step at the end, which is new code that runs only once per build. If the pipeline
holds its results only in memory, a typo in the packer throws away an hour of GPU work.

The pattern is to make every expensive unit a file. Each layer (or tile, tensor or expert) is written to a cache
directory as soon as it is finished, using a temp file plus atomic rename, and every run first checks which units
already exist and skips them. A rerun after a crash then costs only the cheap forward passes needed to rebuild the
calibration activations plus whatever was not finished.

## How it works

The projects differ in what they cache, but the pieces are the same.

**Unit of work and its file.** q38x caches one safetensors file per decoder layer (`L{l:02d}_{plan}.safetensors`,
holding `trellis`, `suh` and `svh` for every matrix in that layer). q4x caches one file per (layer, role, bit width)
tile, for example `L09_gu_k2_10.safetensors` for layer 9's gate_up experts at 5.0 bpw, so several bit plans share
tiles. qfnx caches one raw byte file per tensor and bit width (`<tensor>.k{k2}.bin`). dsx's T16 pod quant marks one
JSON per expert (`STATSDIR/LNN/eNNN.json`), and its v41 GGUF chain marks one JSON per layer (`DIR/q/LNN.json`).

**Atomic completion.** Every writer saves to `<path>.tmp` (q4x adds the GPU id, `<path>.gpu{id}.tmp`, so two
workers never collide) and then calls `os.replace`, so a crash mid-write never leaves a file that looks finished.
qfnx goes further and treats a cache entry as valid only if its size equals the expected byte count
(`ecount * matrix_bytes(nb, k, k2)`), which also catches files truncated by a full disk.

**Skipping on restart.** q38x checks whether the layer file exists. If it does, the layer is still loaded and the
calibration sequences are still pushed through it, because layer `l+1` needs layer `l`'s outputs as its inputs, but
no Hessians are accumulated and nothing is quantized. If every remaining layer is cached, the loop exits early. In
the Twin-Turbo run a cached layer cost 0.5-0.9 s of forward pass against 48-54 s to quantize it.

**A frozen calibration set.** q38x saves the calibration token sequences (`calib_24x1024.pt`, 12 code and 12
agent/prose sequences of 1,024 tokens) in the tile directory and reloads them on restart. Without this, a resumed
run would quantize its remaining layers on different text from the cached ones. The teacher eval file is cached the
same way (`[teacher] Already exists`).

**Saving activations instead of recomputing them.** dsx's v41 chain stores each layer's hidden states on disk as a
memmap (`h/LNN.bin`, bf16 bits, shape sequences x tokens x 4 hyper-connection streams x 5120), so a restart can start
at layer L directly without running layers 0 to L-1 again. With `--gc` it deletes layer L-1's file once layer L is
done to bound disk use. Its T16 pod variant (`t16_pod_resume.sh`) restarts the forward chain "from the first layer
that has neither an upload nor a DONE", with two attempts per layer, and restarts workers that first reclaim the
experts they had claimed before the fault.

## Why it fits the hardware and the model

It pays off whenever one quant run is much longer than one bug fix. On a 2x RTX 3090 box q38x needs about 49 minutes
of GPU time for Qwen3.8-27B's 64 layers, and the q4x expert tiles take 72-73 s (gate_up) and 42-44 s (down) each on
one 3090. On rented 8-GPU pods the run costs money and pods can fault, so the dsx T16 scripts lean on resume harder
than the local quantizers do.

How cheap a resume is depends on how calibration activations are propagated. All the pipelines above propagate the
teacher's (unquantized) outputs from layer to layer during calibration, so rebuilding layer L's inputs needs only
the original weights. With sequential calibration on the quantized model ([sequential-quantized-input-calibration](<./sequential-quantized-input-calibration.md>)),
rebuilding those inputs would require running the cached quantized layers exactly as the original run did. dsx's
v41 chain supports that mode (`--propagate quant`, its default) and stores the activations on disk, which is why it
can resume without recomputing anything.

## Results

The case that taught the lesson was q38x on 2026-12-07. The Twin-Turbo-709 run (`[local path]` on
the test machine) was itself a resumed run: layers 0-3 came from cache, layers 4-63 were quantized at about 48.5 s each, and the
MTP layer took 52 s. Then `run_pack` crashed with `TypeError: TensorSpec.__init__() missing 1 required positional
argument: 'nbytes'`, because the packer built tensor specs without the new `nbytes` field. The fix was a
`tensor_nbytes` helper used for every spec. The log's last write was at 15:53, and `twin-turbo-709-best.q38x` was
written at 15:58 from the 66 cached files in `trellis_tiles/`, with no recalibration. The later vanilla Qwen3.8-27B
build (`quant_vanilla.log`, its own `trellis_tiles_vanilla/` cache) quantized all 64 layers fresh and then packed
867 tensors, 19.47 GiB, in 17.3 s.

In q4x the tile cache made a corruption repair surgical. After a configuration scored KL 0.9886 against the BF16
teacher, per-layer dequant checks showed that only layers 0-8 were bad (they came from an earlier multi-GPU
quantize run; see [single-gpu-quantizer-worker-pool](<./single-gpu-quantizer-worker-pool.md>)). The agent deleted those 18 tile files, `trellis_pool.py`
rebuilt only the missing tiles (18 jobs in 605.9 s on two 3090s), and the same configuration then scored KL 0.1479,
top-1 91.56% on the 6-sequence, 7,418-position eval.

## Tradeoffs and pitfalls

- A cache keyed only by file name trusts that nothing else changed. If you change the quantizer's settings
  (`sigma_reg`, codebook, Hessian shrinkage) without changing the key, a rerun silently mixes old and new tiles.
  q4x keys tiles by layer, role and `k2` only, so a sigma change needs a new cache directory. Put every setting that
  changes the bytes in the key or in the directory name.
- Cache validity should be checked by content, not presence, when you can: qfnx's size check catches truncated
  files, and a per-layer dequant rel-RMSE check (q4x's good range was 0.018-0.045) catches files that are complete
  but wrong.
- Cached layers still cost their forward pass on resume unless activations are stored. Storing them costs disk:
  dsx's T16 dumps of weights plus Hessians ran about 75 GB per layer, which is why its chain applies backpressure
  (at most about 3 layers of dumps on disk).
- The pack step deserves a smoke test on a tiny model or a few layers before the long run. In q38x the bug sat in
  code that only ran after 49 minutes of quantization.
- On a shared GPU box the resumable runs still take the GPU lock (`flock [local path]` in q4x; see
  [exclusive-gpu-lock-idle-check](<../methodology/exclusive-gpu-lock-idle-check.md>)). `--limit N` in `trellis_pool.py` bounds one lease, and resume picks up the rest.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Independent single-GPU quantizer worker pool](<./single-gpu-quantizer-worker-pool.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [Exclusive GPU lock and idle check before benchmarks](<../methodology/exclusive-gpu-lock-idle-check.md>)

<!-- END GENERATED REFERENCES -->
