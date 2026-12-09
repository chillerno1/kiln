# Techniques

Reusable LLM inference optimizations, with implementation details, observed results, tradeoffs, and linked references.

## Kernel and hardware optimization

- [Attention kernels](attention-kernels/) — attention computation and memory access.
- [GEMM and GEMV](gemm-gemv/) — matrix multiplication and projection kernels.
- [CPU kernels](cpu-kernels/) — CPU inference and vectorized computation.
- [Low-level GPU](low-level-gpu/) — instructions, scheduling, and memory access.
- [Hardware and OS](hardware-os/) — device configuration and resource management.
- [Launch and fusion](launch-fusion/) — kernel fusion, launch overhead, and CUDA graphs.
- [Numerics](numerics/) — precision, stability, and numerical approximations.

## Model execution and memory

- [Weight quantization](quant-weights/) — weight formats, codecs, and reconstruction.
- [Quantization calibration](quant-calibration/) — calibration and quantization accuracy.
- [KV cache](kv-cache/) — cache formats, layouts, and reuse.
- [Offload and memory](offload-memory/) — memory placement, transfers, and offloading.
- [Mixture of experts](moe/) — expert routing, execution, and placement.
- [Linear attention and SSMs](linear-attention-ssm/) — recurrent and state-space model kernels.
- [Model-specific techniques](model-specific/) — architecture-specific optimizations.

## Decoding and serving

- [Speculative decoding](speculative/) — drafting, verification, and acceptance.
- [Sampling](sampling/) — token selection and logits processing.
- [Prefill and batching](prefill-batching/) — prompt processing and request batching.
- [Multi-GPU](multi-gpu/) — parallelism and inter-device communication.
- [Serving systems](serving-system/) — routing, scheduling, and runtime efficiency.

## Research and measurement

- [Methodology](methodology/) — profiling, benchmarking, validation, and experiment design.

Use the [interactive library](https://inference-optimization.lxe.co/) to search across categories, hardware, models, and sources. See [AGENTS.md](../AGENTS.md) for contribution guidance.
