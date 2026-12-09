---
id: native-single-binary-engine
name: Native single-binary inference engine with no Python on the serving path
category: serving-system
secondary_categories:
  - launch-fusion
  - model-specific
summary: Serve from one Rust binary with kernels compiled ahead of time into it, and the tokenizer,
  chat templates, grammar engine, scheduler and HTTP server in the same process, so the engine is
  ready 2-5 s after launch instead of vLLM's 61-316 s and spends 0.01-0.04 ms of host time planning
  each step.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - L4
  - RTX 4090
hardware_features:
  - kernels compiled by nvcc/hipcc in build.rs (no JIT)
  - cuBLAS/hipBLAS
model_features:
  - Qwen3.5/Qwen3.8 hybrid Gated DeltaNet + full attention
  - built-in MTP layer
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.5-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - trim-vllm-startup-warmups
  - trim-python-imports-startup
  - async-overlap-scheduler-unneeded
  - direct-io-parallel-pread-pinned-staging-loader
  - process-checkpoint-restore-startup
  - gpu-memory-snapshot-restore
  - per-arch-native-build-targets
  - conservative-kv-admission-no-preemption
  - flat-token-budget-continuous-batching
  - tokenizer-build-concurrent-with-load
  - fixed-kv-byte-budget-skip-profiling
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: Ready in 2-5 s vs vLLM 0.31.0's 61-170 s on one RunPod H100; leads up to 9B (1.5x vLLM at 64
      in flight on 0.8B/2B), first trailed on 27B bf16 (924 vs 1,092 tok/s at 64), later 1,069 vs
      1,092; MI325X ready in 2-3 s vs 260-316 s
  - project: switchyard
    status: superseded
    date: 2026-10-11
    result: L4 launch to first streamed content 33.8 s (2B) and 43.5 s (4B) with no Python, Torch or
      CRIU in the serving process; peak throughput far below vLLM, which led to the fused CUDA
      engine that became pocket-engine
lineage:
  origin: "Original to the project's projects: the project team asked the switchyard agents to 'rip
    out the parts ... rewrite the whole thing in Rust' (2026-10-10); switchyard's first native
    engine adapted Hugging Face Candle's unmerged Qwen3.5 PR, and pocket-engine replaced Candle with
    hand-written fused kernels."
  credit:
    - the project team (direction)
    - Codex agents (switchyard-engine)
    - Claude sessions (pocket-engine)
    - Hugging Face Candle contributors (PR 3396 Qwen3.5 adapter)
  confidence: high
  source_urls:
    - https://github.com/huggingface/candle/pull/3396
---

## What it does

A Python serving engine pays a large fixed cost before its first token: importing torch and the engine, compiling
graphs, profiling memory to size the KV cache, capturing CUDA graphs. For vLLM 0.31.0 on an H100 that was 61-170 s, and
on an MI325X 260-316 s. For a scale-to-zero product serving small fine-tuned models, that startup is most of a cold
request's latency. The same Python also runs the scheduler every step, so Python engines need an overlap scheduler to
hide host time behind GPU work.

pocket-engine (the project's Rust + CUDA engine for Qwen3.5 and Qwen3.8) removes both costs by having no Python at all. One
binary holds the scheduler, HTTP server, tokenizer, chat-template renderer, grammar engine and the GPU kernels, which
are compiled when the binary is built. Launch-to-ready is the time to read weights into GPU memory, 2-5 s on the tested
GPUs. Planning a step costs the CPU 0.01-0.04 ms.

## How it works

pocket-engine's layout (`docs/design.md`, "One process, no Python"):

| Part | Job |
|---|---|
| `src/sched.rs` | decides what runs in each step; no GPU code, unit-tested on the CPU |
| `src/engine.rs` | runs steps on the GPU and streams tokens back |
| `src/model.rs` | launches each layer's kernels |
| `src/kernels/` | CUDA kernels, also built for AMD through a hip compatibility layer |
| `src/server.rs` | OpenAI-compatible API |

Key choices:

- No JIT anywhere. `build.rs` compiles kernels with nvcc or hipcc for one target arch (`CUDA_COMPUTE_CAP=90a`, `100a`,
  `120a`, or ROCm gfx942) into the binary. `POCKET_KERNELS` can swap in a different kernel image at runtime for A/B
  tests without rebuilding the Rust side.
- Tokenizer (`tokenizers` crate), chat templates (`minijinja`, rendering matched to transformers' output including
  `trim_blocks`/`lstrip_blocks`, Python `json.dumps` spacing and key order) and `llguidance` for structured output all
  run in-process.
- FlashAttention-3's design and FlashInfer's CuTe-DSL Gated DeltaNet kernel were ported as designs rather than linked,
  because linking them would pull in CUTLASS or a Python JIT and bring startup cost back.
- No memory profiling pass: the KV budget is a fixed byte count, and admission reserves a request's whole prompt plus
  `max_tokens`, so there is no preemption.
- Steps are flat token batches (every running request's next token, topped up with prompt tokens to
  `--max-batch-tokens`), so host planning is a short loop over request state.

Switchyard's earlier native engine (`crates/switchyard-engine`, 2026-10-11) took the same no-Python stance with Candle
tensors on CUDA. Its Qwen3.5 text model was adapted from Candle PR 3396 (the tested revision), with partial rotary
embeddings, F32 recurrent normalization and state, and batched state isolation added. Vision came from Candle's
qwen3_vl, plus custom paged-decode kernels, a prefix cache, merged decode, LoRA and GGUF. Startup was mmap or copy of
weights, tokenizer, and a CUDA kernel cache load.

## Why it fits the hardware and the model

The advantage is largest where startup dominates and where the GPU step is short. Small models (0.8B-9B) have short
decode steps, so host overhead per step is a large fraction in Python engines and nothing here. Qwen3.5's hybrid
layers favour hand-written kernels (Gated DeltaNet recurrence, built-in MTP drafting), which general engines handled
less well at the time. At 27B and high concurrency the GPU work per step is large and well served by vLLM's mature
GEMM and attention paths, so the startup and host-time advantages no longer show up as throughput. The cost is breadth:
an engine like this supports one model family, with no MoE, multi-GPU, AWQ or GPTQ.

## Results

pocket-engine, initial comparison ([revision omitted], 2026-10-12): Qwen3.5 0.8B-9B and Qwen3.8-27B in bf16, FP8 and Q4_K_M,
`scripts/load.py` at 1-64 requests in flight, one RunPod H100, against vLLM 0.31.0 with and without prefix cache and
llama.cpp with and without its host prompt cache. pocket-engine led up to 9B (1.5x vLLM at 64 in flight on 0.8B and
2B), was level on 4B and 9B FP8, and trailed on 27B from 16 in flight (924 vs 1,092 tok/s bf16 at 64). It was ready in
2-5 s against 61-170 s. llama.cpp was 3-15x slower on GGUF at 64 in flight.

Later measurements after the attention, GDN-scan and MTP work (`docs/benchmarks.md`, `README.md`):

| GPU | Model, format | Ready (pocket / vLLM) | 64 in flight, out tok/s (pocket / vLLM) |
|---|---|---|---|
| H100 | 2B bf16 | 2 s / 61 s | 7,530 / 5,172 |
| H100 | 9B bf16 | 3 s / 69 s | 3,133 / 2,921 |
| H100 | 9B bf16, MTP 2 drafts both | | 4,155 / 2,882 |
| H100 | 27B bf16 (re-measured Oct 13) | 5 s / 101 s | 1,069 / 1,092 |
| H100 | 27B FP8 | 4 s / 117 s (170 s with prefix cache) | 1,380 / 1,299 |
| B200 | 9B bf16, first token for a 64k-token prompt (after the B200 tcgen05 prompt-attention kernels) | | 1.36 s / 1.32-1.38 s (was 2.50 s) |
| B200 | 27B bf16, after the B200 kernels | | 1,766 / 1,236 same pod (was 1,583) |
| MI325X | 9B bf16 | 2-3 s / 260-316 s | 4,103 / 3,273 (256 in flight: 6,170 / 5,445) |
| MI325X | 27B bf16 | 2-3 s / 260-316 s | 1,269 / 1,166 |

The README's current headline table, from receipts newer than the rows above, puts H100 9B launch-to-serving at 2.6-3.5 s
against vLLM's 89-165 s, H200 at 2.4-3.5 vs 70-108 s, B200 at 1.7-5.1 vs 61-132 s and RTX 5090 at 1.9-2.9 vs 62-178 s
(`docs/benchmarks.md` lines 9-18); 27B vLLM startup reached 96-180 s.

The harvest record's MI325X figures (3,235 vs 3,273 at 64, 4,857 vs 5,445 at 256) are from an earlier MI325X run. The
current receipts show pocket-engine ahead at both. Median TTFT at 64 in flight on MI325X was 77 ms vs 135 ms (9B) and
313 vs 353 ms (27B).

Switchyard's Candle engine (L4 and RTX 4090 pods, Qwen3.5 2B/4B, F32 math): controller launch to first streamed
content 33.828 s (2B) and 43.539 s (4B) with raw-range hydration. Earlier archive runs took 71.586 and 146.736 s, but
with a different prompt and controller, so the docs call this historical context, not a controlled A/B. A published
GPU kernel cache cut the 4B first prefill from 10.062 s (unseeded) to 0.124 s on an RTX 4090. Throughput was far
below vLLM. On one H100 SXM under the same continuous load (switchyard the tested revision, 2026-10-12), vLLM 0.31.0 served
Qwen3.5-2B at 359 tok/s for one stream and 5,308 at 64 in flight, against the native engine's 50-56 and 147 (7x and
36x slower), with median TTFT 0.13 s against 10-19 s at 64. The native engine started in 4-9 s against vLLM's 90 s.
Its one-row steps took 14.4 ms on the H100 against 8.0 ms on an RTX 5090, because they were mostly host-side kernel
launches without CUDA graphs, on a slower server CPU. On the RTX 5090 (the tested revision) throughput levelled off near
200 tok/s at 8 in a batch and 280 at 32. Decode steps batched well (15.4 ms for 32 rows, about 2,000 tok/s), but
prefill ran one prompt at a time at about 120 ms and took 57-67% of serving time, and batches drained as rows finished
(4.7 of 8 active on average). The gap motivated the fused hand-written CUDA engine that became pocket-engine.

Fresh RunPod launches of switchyard's accepted Ubuntu SM89 binary (source 1c966bb, BF16, one RTX 4090, driver
580.159.04, empty model and runtime storage, a pre-baked driver-cache family; `docs/native-runpod.md`) show where a
no-Python cold start goes once the engine itself is fast. Allocation to `/health` ready took 22.97 s (0.8B), 60.85 s
(2B) and 111.55 s (4B), and allocation to first streamed content 24.07, 61.85 and 112.59 s. Agent hydration of the
runtime, model and cache artifacts took 14.26, 48.57 and 94.95 s of that, while the engine process itself had CUDA
initialized at about 0.22 s, read weights for 1.03, 2.86 and 6.01 s and was listening at 1.59, 3.90 and 8.14 s after
process start. So the remaining cold start is the network transfer, not the engine. The frozen baseline binary
(600d6dd) had taken 35.20, 59.71 and 172.17 s to health. Its equal-prompt-length cohorts made varied-length bursts
slow (8 calls of 32 tokens: 2B 82.7 tok/s, 4B 33.5 tok/s, 4B first-content p95 6.79 s); the final mixed-length engine
served the same bursts at 110.6 and 80.5 tok/s (4B p95 2.21 s), with equal-length bursts unchanged at about 160 (2B)
and 116 (4B) tok/s. Proxy arrival times split each 8-call burst into native batches of 1 and 7 rows, or 3 and 5.

## Tradeoffs and pitfalls

- Breadth is the price. One model family, one GPU arch per build, and each new feature (vision, FP8, GGUF, LoRA,
  structured output) is engine work. Most RunPod pods capped containers at 20 CPUs, which slowed vLLM's scheduler, so
  same-pod vLLM numbers understate it somewhat.
- Startup still includes weight reads and GPU copies. Switchyard's native engine, with local prepared BF16 files,
  spent 0.429 s, 1.000 s and 3.407 s reading weights for 0.8B, 2B and 4B, then 0.178 s, 0.363 s and 0.799 s on model
  construction, tensor copies and synchronization, for launch to first token of 0.840 s, 1.596 s and 4.454 s
  (`docs/native-model-fleet.md`). Once Python is gone, the loader is most of what remains.
- First-request kernel work does not vanish without AOT compilation. Candle's CUDA ops JIT-compiled on first use (the
  10 s first prefill above) until a per-driver kernel cache was published. pocket-engine avoids this by compiling
  everything in `build.rs`.
- Template rendering must match transformers exactly (whitespace control, `json.dumps` spacing, key order), or prefix
  caching misses and outputs drift.
- On the MI325X, the driver could take up to 5 s to free a previous process's memory before the new one started.
- Don't link Python-JIT kernel libraries into a startup-critical engine. Port the design instead.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Support for Qwen 3.5 Model Series (Dense and Quantized)](<https://github.com/huggingface/candle/pull/3396>)

## Related techniques

- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Trim Python import cost at engine start (unchecked-hash bytecode, serve-only entrypoint, lazy Inductor)](<./trim-python-imports-startup.md>)
- [Overlap (async) scheduler unnecessary when host time per step is tiny](<../prefill-batching/async-overlap-scheduler-unneeded.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [Checkpoint/restore the engine process tree (CRIU, DMTCP, cuda-checkpoint) to skip imports](<./process-checkpoint-restore-startup.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)
- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<../prefill-batching/conservative-kv-admission-no-preemption.md>)
- [Flat token-budget continuous batching step](<../prefill-batching/flat-token-budget-continuous-batching.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)
- [Fixed KV byte budget instead of memory profiling at startup](<./fixed-kv-byte-budget-skip-profiling.md>)

<!-- END GENERATED REFERENCES -->
