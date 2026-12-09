---
id: layer-streamed-calibration-forward
name: Layer-streamed calibration through the reference model
category: quant-calibration
secondary_categories:
  - methodology
  - offload-memory
  - model-specific
summary: Run calibration text through a checkpoint far larger than VRAM one decoder layer at a time
  (load layer, push every calibration token through it, save its outputs as the next layer's inputs,
  free it), collecting per-expert Hessians, routing counts and held-out error along the way.
hardware:
  - RTX 3090 24 GB (sm_86)
  - RTX PRO 6000 (rented)
  - H100 (rented)
hardware_features:
  - safetensors mmap per shard
  - host RAM / disk staging of activations
model_features:
  - hyper-connections (4 residual streams)
  - Engram n-gram hashes
  - compressed sparse attention with indexer
  - MoE 384 routed experts top-6 (DeepSeek)
  - MoE 256 experts (Qwen4)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: VRAM capacity
related:
  - per-expert-gptq-routing-weighted-down-hessian
  - per-expert-hessian-shrinkage-to-layer-hessian
  - per-expert-hessians-from-stored-activations
  - multi-pod-layer-block-quantization
  - sequential-quantized-input-calibration
  - batched-cuda-gptq-many-experts
  - agent-session-calibration-corpus
  - calibration-with-model-own-reasoning-traces
  - disjoint-calibration-heldout-corpora
  - resumable-layer-cache-quant-pipeline
  - host-launch-bound-diagnosis
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Calibrated the 510 GB FP8/FP4 checkpoint on one 24 GB 3090 at ~5-8 min per layer; basis of
      every dsx quant (v1-v7, T16)
  - project: q4x
    status: default
    date: 2026-12-03
    result: "All 40 layers of 70 GB BF16 Qwen4-35B-A3B on one 3090 (calibrator docstring: under 10 GB
      VRAM; the streamed forward engine: under 6 GB VRAM); a 65,536-token calibration pass reported
      at 142.6 s"
lineage:
  origin: dsx's version derives from Xolotl / Strata's tools/v41 (Niko1221 and the Strata
    contributors, MIT, the tested revision), which drives DeepSeek's own reference
    inference/model.py; layer-by-layer calibration itself is the standard GPTQ recipe. The q4x
    version was written from scratch by the project's agent sessions.
  credit:
    - Niko1221 and the Strata contributors (Indras-Mirror/Xolotl)
    - DeepSeek (reference model.py)
    - Frantar et al. (GPTQ)
    - antirez (ds4 imatrix prompt set)
    - dsx
    - q4x
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://github.com/Indras-Mirror/Xolotl
    - https://github.com/antirez/ds4
---

## What it does

GPTQ-family quantizers need, for every weight matrix, the second-moment matrix of its inputs on real text. Collecting
that normally means running the whole model forward with hooks, which is impossible when the checkpoint is 510 GB
(DeepSeek-V4.1-Flash-1017, FP8 dense + FP4 experts) and the GPU has 24 GB. Because a transformer is a chain of layers,
the forward can be done breadth-first instead: push all calibration tokens through layer 0, save the activations, free
layer 0, load layer 1, and so on. Only one layer's weights and the activation buffer are ever resident. A layer can
even start as soon as its safetensors shard has downloaded.

## How it works

dsx's `quant/v41/v41_calib.py` keeps all state between layers in a work directory (`V41_WORK`):

| File | Shape / content |
|---|---|
| `tokens.npy` | [N, S] int32 calibration tokens |
| `hashes.npy` | [N, S, 2, 24] int64 Engram n-gram ids |
| `meta.json` | domain and fit/eval flag per sequence |
| `h/LNN.bin` | [N, S, 4, 5120] bf16 hyper-connection stream entering layer NN (Engram not yet added) |
| `pre/LNN.npy` | [N, S, 4] f32 pre-mix for layer NN's attention (the previous FFN's hc mixes) |
| `shared/LNN.pt` | the shared attention runtime per batch: compressed KV, index keys, top-k candidates |
| `route/LNN.npz` | routing for every token: indices int16, weights f16 |
| `stats/LNN.json` | per-expert REAP saliency, token counts, held-out output error per tier |

Per layer (`v41_calib.py layer L`), it runs the attention half for every batch through DeepSeek's own `model.py`
(with a torch stand-in for the tilelang `kernel.py`, taken from Xolotl), then the MoE expert-major over all tokens so
each FP4 expert is dequantized exactly once, then per-expert GPTQ screening at three tiers (ptq1, q2_0, q3_k) plus an
RTN control, then `hc_post` to produce `h/L+1`. A layer is done when its outputs exist, so the chain resumes after a
crash. `--no-gptq` turns it into a routing-only pass (used later for coverage top-up).

The screening error is `||f(x; W) - f(x; Q)||^2` summed over held-out sequences only (GPTQ fits on the others),
including the routing gate weight, with the same fp32 math for teacher and student, so it measures weight damage and
not activation-quantization noise. The original corpus was 128 sequences x 2,048 tokens (~262K): the project's coding-agent
transcripts re-rendered in V4.1 chat format by Xolotl's `build_corpus.py` (agentic_long 40, agent 20) and antirez's
ds4 imatrix prompt set (code 24, web 20, reasoning 16, chat 4, multi-turn 4). 96 sequences built the Hessians (5120^2
for gate/up and 2304^2 for down, per expert) and 32 were held out to score each tier for the bit allocator. The same
pass counted expert routing for the hot/cold placement ranking. At ~5-8 minutes per layer on a 3090, the quantize pass
ran one layer behind on the other GPU.

Engram rows were the other memory problem: random reads of a 200 GB table page-fault one row at a time. dsx's patch to
Xolotl (`_preload` in `quant/xolotl-v41.patch`) gathers the unique row ids the run needs once and reads them in one
sequential sweep with `MADV_SEQUENTIAL`.

q4x's `quant/calibrate.py` does the same for Qwen4-35B-A3B in BF16 (70 GB): 64 sequences x 1,024 tokens (65,536)
run through one `Qwen4MoeTextDecoderLayer` (~1.7 GB) at a time on one RTX 3090 (its docstring budgets under 10 GB VRAM;
the companion streamed forward engine `qwen4_stream.py` runs under 6 GB VRAM and 12 GB RAM), with layer i+1's inputs
kept on the host and the PLE n-gram rows gathered by zero-copy mmap on the CPU. It groups routed
tokens per expert with `argsort` (much faster than `one_hot` at T = 16,384) and accumulates per-expert Hessians in fp32,
saved as packed upper triangles (`H1_tri` ~2.15 GB and `H2_tri` ~0.13 GB per layer); the full matrices for all 40
layers would be about 171 GB (the agent's estimate). qfnx's `collect_calib_qfn.py` (2026-12-08) is a third instance that saves activation factors
instead of Hessians (see [per-expert-hessians-from-stored-activations](<./per-expert-hessians-from-stored-activations.md>)).

## Why it fits the hardware and the model

The trick trades VRAM for disk and host RAM: activations for N x S tokens of one layer are small next to the layer's
weights. It needs an exact reference forward that can be cut at layer boundaries, which is why dsx drove DeepSeek's own
`model.py` instead of an engine: hyper-connections, compressed sparse attention and Engram all have to match the
checkpoint exactly or the Hessians describe the wrong distribution. It breaks down when activations get large: at 192
sequences dsx had to chunk the routed-energy sums and process the shared expert in 16K-row chunks to stay inside 24 GB
(commit `[revision omitted]`).

## Results

- dsx: every quant from dsx-2bit v1 through T16 was calibrated this way, starting while shards were still
  downloading. v3a extended the corpus to 192 sequences with 64 full-model reasoning traces.
- q4x: all 40 Qwen4 layers on one 3090 (under 10 GB VRAM by the calibrator's docstring). The agent reported the 65,536-token pass that produced
  `expert-rank.json` at 142.6 s; the transcript does not say whether that figure includes Hessian accumulation.
- On a rented H100 pod (224 cores) the dsx chain ran the GPU at 2-3%: the loop is single-threaded Python host work
  (reading and dequantizing checkpoint tensors, many small launches, Engram page faults; layer 1 alone took over
  5 minutes on faults). A faster or multi-GPU pod would not have helped. The planned fixes (thread-pooled Engram reads
  as the engine does at inference, loading the next layer's weights while the GPU works on the current one) were
  estimated to cut a build from 1.5 h to 40-50 min; they are recorded as planned, not measured.

## Tradeoffs and pitfalls

- Check GPU utilization on rented boxes before scaling up. Python host work, not the GPU, set this chain's speed.
- Decide what propagates. Feeding layer L+1 the teacher's outputs keeps calibration independent of quantization
  (and lets several pods work in parallel); feeding it quantized outputs lets later layers compensate (see
  [sequential-quantized-input-calibration](<./sequential-quantized-input-calibration.md>)). dsx's screening always propagates teacher activations.
- Corpus bias carries straight into the result: dsx's corpus was ~75% agent/code with no math, and the hot set and
  quant were domain-biased, with longer reasoning on math. Private transcripts in the corpus also mean the calibration
  data cannot be published.
- Upper-triangle fp32 storage halves Hessian disk; for MoE models with hundreds of experts even that can reach
  hundreds of GB, which is what pushed qfnx to store activation factors.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [Indras-Mirror/Xolotl](<https://github.com/Indras-Mirror/Xolotl>)
- [antirez/ds4](<https://github.com/antirez/ds4>)

## Related techniques

- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Exact per-expert Hessians built on demand from stored activations](<./per-expert-hessians-from-stored-activations.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)
- [Sequential calibration on the already-quantized model](<./sequential-quantized-input-calibration.md>)
- [Native batched CUDA GPTQ over many experts](<./batched-cuda-gptq-many-experts.md>)
- [Calibration corpus from real agent sessions and own code, rendered with the model's chat template](<./agent-session-calibration-corpus.md>)
- [Calibration on the full model's own reasoning traces](<./calibration-with-model-own-reasoning-traces.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<./disjoint-calibration-heldout-corpora.md>)
- [Resumable per-layer cache in quantize/pack pipelines](<./resumable-layer-cache-quant-pipeline.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)

<!-- END GENERATED REFERENCES -->
