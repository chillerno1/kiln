---
id: multi-pod-layer-block-quantization
name: Multi-pod full-model quantization by layer blocks
category: quant-calibration
secondary_categories:
  - methodology
summary: Split a full-model requant across several rented pods by contiguous layer blocks, each pod
  running the teacher-propagated calibration forward only up to the end of its block and quantizing
  its own layers, so pods never wait on each other's quantization (planned at ~2 hours on 4 pods
  against ~6 hours on one; the real calib5 run took 6.3 hours and $33.20).
hardware:
  - rented RTX PRO 6000 pods (Vast.ai, RunPod)
  - Cloudflare R2
hardware_features:
  - object storage hydration (R2)
model_features:
  - layer-sequential calibration forward
  - 384 independent experts per layer
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - layer-streamed-calibration-forward
  - sequential-quantized-input-calibration
  - r2-hydrated-ephemeral-gpu-jobs
  - resumable-layer-cache-quant-pipeline
  - single-gpu-quantizer-worker-pool
  - rare-expert-calibration-coverage-topup
  - batched-cuda-gptq-many-experts
projects:
  - project: dsx
    status: default
    date: 2026-10-22
    result: Planned ~2 h on 4 pods vs ~6 h on one; the run started on 3 secure-cloud RTX PRO 6000 pods
      ($2.611/h) and, per the T16 paper, finished as two blocks on two pods in 6.3 h wall time for
      approximately $33.20
lineage:
  origin: "Original to dsx: planned by DSX Dev 1 on 2026-10-22 after the project team pushed to
    parallelize the requant under a $50 budget; DSX Dev 4 built and ran the pod pipeline, on DSX Dev
    3's calib5 calibration set."
  credit:
    - dsx (DSX Dev 1, DSX Dev 3, DSX Dev 4)
    - the project team
  confidence: high
  source_urls: []
---

## What it does

A full quantization of DeepSeek-V4.1-Flash-1017 has two parts. The calibration forward is sequential: layer 21's
inputs are layer 20's outputs, so it goes one layer at a time through the 510 GB checkpoint. The quantizing is
embarrassingly parallel: within a layer all 384 experts are independent, given their Hessians. The block split
exploits one design choice, feeding each layer the original model's (teacher) outputs rather than the quantized
model's, so the calibration chain never depends on quantization results. Then any pod can compute layer N's inputs on
its own by running the teacher forward from layer 0 to N, and pods need no coordination at all.

## How it works

1. Partition the 40 layers into contiguous blocks, one per pod. A pod that owns layers a..b must run the calibration
   forward from layer 0 through b, so pods with later blocks pay a longer prefix. dsx sized the blocks 12 / 10 / 9 / 9
   layers so that the pod with the shortest prefix does the most quantizing and all four finish together.
2. On each pod, hydrate the checkpoint and calibration set from R2, run the forward to the end of the block, and
   quantize (or dump inputs and Hessians for) each layer of the block as it arrives.
3. Upload each finished layer immediately and shut the pod down when its block is done. Per-layer dumps saved to R2
   let later variants (a different bit plan, a different gain) skip re-hydrating the 510 GB checkpoint.
4. Before renting, run one layer end to end on the test system (the test machine) to test the pipeline.

The same structure ran the calib5 routing-only coverage pass sharded across pods (`T16_ROUTE=1 T16_SHARD`: each pod
routes its own rows; the counts are merged), with a watchdog (`t16_newcal_watch.py`) that totals spend from a
ledger, terminates each pod once its block is uploaded, deletes orphaned pods and stops everything at the cap. Both
the block mode and the coverage mode were tested on the test machine first (the block test exited 0 after 23 minutes and
uploaded L01, 2,718 MB).

## Why it fits the hardware and the model

Rented GPUs are cheap per hour but slow to provision and fail often; splitting by layer block keeps every pod's job
independent, so a failed pod costs only its block. The approach depends on teacher-propagated calibration. With
sequential (quantized-input) calibration, where layer L+1 is fit on the outputs of the already-quantized layer L, each
block would have to wait for the previous block's quantized weights and the split would serialize (see
[sequential-quantized-input-calibration](<./sequential-quantized-input-calibration.md>)).

## Results

DSX Dev 1's plan (2026-10-22) was 4 pods with 12/10/9/9-layer blocks, about 2 hours against about 6 hours on
one pod. DSX Dev 4's sizing script later proposed blocks 0-17 / 18-27 / 28-34 / 35-39 for 4 community pods (~2.6 h,
~$19 plus ~$4.3 for coverage), but community cloud had no RTX PRO 6000s, so the run started on three secure-cloud
pods at $2.611/h with blocks 0-20 / 21-31 / 32-39, rebalanced from measured times. The T16 paper records the calib5
requant (1,177,600 fit tokens) as two blocks on two pods, 6.3 hours of wall time and $33.20, with time per expert up
from 2.45-2.6 s to 2.9-3.0 s because of the larger calibration set; the first full run, on one pod, had taken
6.1 hours and $16.00. So in practice the split did not deliver the planned 3x wall-time cut. The watchdog cap was
A predetermined cost cap was adjusted during the run. The resulting model did not beat T16 v1 on
quality (see [rare-expert-calibration-coverage-topup](<./rare-expert-calibration-coverage-topup.md>)), which is a calibration result, not a pipeline
one.

## Tradeoffs and pitfalls

- Pod setup failures dominated early cost: on one day about half of $22 went to pods that never did useful work.
  Test pipelines end to end on one layer locally before renting.
- Replace any pod that hydrates from R2 below ~600 MB/s in its first minute.
- Save per-item (per-layer, per-expert) results as you go so a crash does not discard work, and make uploaders
  restartable: a restarted uploader must skip layers already flagged as uploaded.
- Dumps need backpressure: the p1 pod's disk (pods were rented with 850 GB) filled up, and dsx lowered the dump
  backpressure to 400 files.
- Do not edit a bash script while a loop is running it: that caused syntax errors and a stray rental, and the orphan
  pods had to be adopted or terminated.
- The prefix cost grows with block index; balance block sizes, not layer counts.
- Set go/no-go gates and a budget before escalating scope.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [Resumable per-layer cache in quantize/pack pipelines](<./resumable-layer-cache-quant-pipeline.md>)
- [Independent single-GPU quantizer worker pool](<./single-gpu-quantizer-worker-pool.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)

<!-- END GENERATED REFERENCES -->
