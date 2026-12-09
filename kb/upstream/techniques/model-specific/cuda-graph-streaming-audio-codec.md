---
id: cuda-graph-streaming-audio-codec
name: Streaming audio codec as Triton kernels replayed from CUDA graphs
category: model-specific
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Haru runs the causal VibeVoice codec's per-frame encode and decode as fused bf16 Triton
  kernels on frame-major activations, captured into two CUDA graphs per direction with
  double-buffered conv state, so one 133 ms frame costs about 0.7 ms instead of 6 ms in PyTorch;
  each strided convolution picks the deepest software-pipeline depth (3, 2, 1) that compiles within
  the GPU's shared memory before capture.
hardware:
  - RTX 5090 (sm_120)
  - RTX 4090 (sm_89, 99 KiB smem per block)
  - NVIDIA GPUs with Triton
hardware_features:
  - CUDA graphs
  - Triton software pipelining (num_stages)
  - shared memory per block limit
  - tanh.approx.f32
model_features:
  - causal convolutional audio codec (VibeVoice acoustic tokenizer)
  - one 64-dim latent per 3,200 samples at 24 kHz
  - fixed frame shape
  - per-layer left-context state
models:
  - Haru-4B (Qwen3.5-4B backbone)
bottleneck: latency/launch
related:
  - full-duplex-speech-lm-summed-streams
  - duplex-speech-resumable-engine-request
  - cuda-graph-per-decode-step-shape
  - cuda-graph-lifetime-safety-rules
projects:
  - project: other:haru
    status: opt-in
    date: 2026-11-13
    result: ~0.7 ms vs ~6 ms per encoded or decoded frame; on RTX 4090, 3 of 10 convolutions keep 3
      stages and 7 use 2; first use compiles ~15 s
lineage:
  origin: higurashi-ai's Haru repository (fushigu and contributors). the project team cloned it and
    runs it on the RTX 5090; the stage-fitting fix is upstream the tested revision by fushigu.
  credit:
    - higurashi-ai
    - fushigu
  confidence: high
  source_urls:
    - https://blog.higurashi.ai/melte/haru4b/
    - https://github.com/higurashi-ai/Haru
    - https://huggingface.co/higurashi-ai/Haru-4B
---

## What it does

A full-duplex speech model has to encode the user's frame and decode its own frame every 133 ms, on top of the LM
step. Haru's codec is the causal VibeVoice acoustic tokenizer: 24 kHz audio to and from one 64-dim latent per
3,200 samples. In plain PyTorch each frame runs dozens of small convolution, norm and MLP modules, about 6 ms per
direction, which is a large part of the frame budget (the project's Haru session on the 5090 put the whole step at ~20 ms per 133 ms frame, with the PyTorch codec). The Triton
backend replaces those modules with a few fused kernels and replays the whole one-frame step from a CUDA graph,
about 0.7 ms per encoded or decoded frame, with the same output up to bfloat16 rounding.

## How it works

Layout. Activations are frame-major `[B, T, C]` in bf16. Every per-frame access is contiguous over channels: the
seven depthwise taps become whole-row shifts, the block MLP is a plain `[T, C] x [C, H]` GEMM, and the input window
of a strided convolution is one contiguous run of frames. Each layer reads its left context from `state` and writes
the next call's context to `new_state` (two distinct tensors `[B, context, C_in]`).

Kernels (`codec_triton/kernels.py`):

- `block`: RMSNorm -> causal depthwise conv -> scaled residual -> RMSNorm -> MLP -> scaled residual. Up to
  `FUSED_MAX_CHANNELS = 128` channels one kernel does everything after the first RMSNorm and the 4C hidden
  activations never leave the chip; wider blocks run the two linears in cuBLAS.
- `conv`: dense causal conv (stem, downsampling, head) as a GEMM over contiguous windows; convs with at least
  `CUBLAS_MIN_CHANNELS = 1024` input channels use cuBLAS.
- `conv_transpose`: causal transposed conv (kernel 2S, stride S) as a stride-1 conv over windows
  `(x[t-1], x[t])` with `S * C_out` outputs per input frame.
- Every layer function takes the next block's first RMSNorm weight and, when the output tile holds whole channel
  groups (`NORM_MAX_CHANNELS = 256`), writes that RMSNorm in the same kernel.
- Arithmetic follows the PyTorch modules: fp32 accumulation, rounded to bf16 wherever a module stores a tensor
  (`_rnd`). Three deliberate differences stay within rounding noise: tanh-form GELU on `tanh.approx.f32`, fp32
  hidden activations up to the GELU output in the fused block, and a transposed conv that adds both overlapping
  frames and the bias before one rounding.

Window GEMM tiles: `BT = 64` frames, `BO = max(NC, 64)` outputs when a fused norm needs whole groups (else 64),
`BK` the largest of 128/64/32 that divides `K * C_in` with `BK * BO <= 16384`, 8 warps.

Graphs (`codec_triton/stream.py`, `_FrameGraph`). Per codec direction and fixed batch, static input and two state
buffer sets are allocated. `build()` runs one eager step (which compiles the kernels and settles pipeline depths),
then captures two graphs, one per state-swap direction (state A -> B and B -> A), into a shared graph pool with
`capture_error_mode="thread_local"`. `step()` copies the frame into the static input, replays the graph for the
current state set, flips the index and returns a copy of the output. `reset(rows)` zeroes the state of chosen
conversations, so one graph serves a batch of independent calls.

Fitting the pipeline to the GPU (commit [revision omitted]). The window GEMM originally always launched with
`num_stages=3`, which needs up to 144 KiB of shared memory, so the Triton codec failed to start on an RTX 4090
(99 KiB per block), and haru_vllm, which picks Triton automatically, failed to serve there. `launch_deepest(key,
launch)` now tries depths `(3, 2, 1)` in order; Triton raises `OutOfResources` at compile time, before anything runs,
so a failed depth is skipped. The depth found is cached per launch configuration
`(device, c_in, c_out, K, S, NEXT_NORM, NC, bo, bk)`, and because the eager warm-up step fills that cache, the graph
capture launches exactly the same kernels. An explicit `num_stages` is used as given.

## Why it fits the hardware and the model

The codec has a fixed per-frame shape and carries all history in explicit state tensors, so a whole frame is a
static graph: the only per-call work is one input copy and one replay. At batch 1 to a few conversations the
kernels are tiny and launch-bound, which is exactly what graph replay removes, and fusing norm, depthwise conv and
MLP keeps intermediate activations on chip. Shared memory per block varies a lot across NVIDIA parts (99 KiB on the
4090, more on datacenter and Blackwell parts), so a pipeline depth hardcoded on one GPU breaks another; probing at
compile time is cheaper than maintaining per-architecture tables.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| Per-frame encode or decode | "recent GPU" (README), Haru-4B codec | ~0.7 ms Triton vs ~6 ms PyTorch |
| Stage fitting | RTX 4090, upstream test run in [revision omitted] | Triton codec GPU tests pass; 3 of 10 convolutions keep 3 stages, 7 use 2 |
| vLLM serving | RTX 4090, vLLM 0.32.0 / vLLM-Omni 0.32.0 | serves 2 conversations x 16 frames with both auto (Triton) and torch backends |
| Cold start | first use in a new environment | ~15 s compile; later processes ~1 s for the first stream (Triton disk cache), tens of ms for each further stream |

the test 5090 setup runs the PyTorch Haru server; no local A/B of the codec backend was recorded.

## Tradeoffs and pitfalls

- Shared-memory limits differ per GPU. A Triton `num_stages` that compiles on one card can raise `OutOfResources`
  on another; resolve depth at compile time and cache it before graph capture.
- The kernel parameters are derived from the codec weights once per codec and shared by all its streams; they are
  not refreshed if the weights change afterwards.
- Threading rules: a stream may be built on one thread and used on another, but calls on one stream must not
  overlap, it cannot be called while its thread is capturing another CUDA graph (it raises), and the codec's device
  must be the calling thread's current device.
- Output matches PyTorch only up to bf16 rounding (tanh GELU, fp32 hidden, single rounding in transposed convs), so
  bit-exact tests against the PyTorch path are not possible.
- Code size: both paths live in the package, and the default CLI backend stays `torch`; `auto` picks Triton when it
  is usable.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Haru-4B: A Low-Latency and Multilingual Full-Duplex Continuous Spoken Dialogue Foundation Model](<https://blog.higurashi.ai/melte/haru4b/>)
- [higurashi-ai/Haru](<https://github.com/higurashi-ai/Haru>)
- [higurashi-ai/Haru-4B](<https://huggingface.co/higurashi-ai/Haru-4B>)

## Related techniques

- [Full-duplex speech LM with summed input streams per frame and a one-step MeanFlow audio-latent head](<./full-duplex-speech-lm-summed-streams.md>)
- [Full-duplex speech as one resumable engine request growing one position per frame](<./duplex-speech-resumable-engine-request.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)

<!-- END GENERATED REFERENCES -->
