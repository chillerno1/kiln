---
id: triton-attention-on-sm120
name: Triton attention backend on sm_120 where FlashAttention 2 has no build
category: serving-system
secondary_categories:
  - attention-kernels
  - hardware-os
summary: On consumer and workstation Blackwell (RTX 50xx, RTX PRO Blackwell, sm_120), start vLLM
  with --attention-backend TRITON_ATTN, because vLLM's bundled FlashAttention 2 has no sm_120 binary
  and its first call spent about 120 s in the driver's PTX JIT on every fresh pod.
hardware:
  - RTX PRO 4500 Blackwell (sm_120)
  - RTX 5090 (sm_120)
  - RTX PRO 6000 Blackwell (matched by the same rule)
hardware_features:
  - sm_120 SASS availability
  - CUDA driver PTX JIT and its cache
model_features: []
models:
  - Qwen3-0.6B
  - Qwen3.5-0.8B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - trim-vllm-startup-warmups
  - prebaked-compile-cache-per-gpu
  - exact-driver-bake-parity-gate
  - persistent-tma-mbarrier-ring-gemm-sm120
projects:
  - project: other:podtrain
    status: superseded
    date: 2026-10-04
    result: "RTX PRO 4500 Blackwell, Qwen3-0.6B: warm start 187 s -> 54 s, cold 276 s -> 142 s;
      afterwards, warm starts saw a server-side first token of 42-51 ms, then 12-31 ms"
  - project: other:bullettrain
    status: default
    date: 2026-10-06
    result: carried over unchanged from podtrain; no new measurement
lineage:
  origin: original to the project's podtrain serving work (Claude Code session); found by
    stack-dumping a stalled vLLM start. TRITON_ATTN is vLLM's own Triton attention backend.
  credit:
    - project contributors (podtrain session, 2026-10-04)
    - vLLM project (Triton attention backend)
  confidence: high
  source_urls: []
---

## What it does

When a CUDA library ships no SASS for the GPU's architecture, the driver JIT-compiles the PTX it does ship on first
use. vLLM's bundled FlashAttention 2 build (as of the vLLM version podtrain ran in early October 2026) had no sm_120
target, so on RTX 50xx and RTX PRO Blackwell cards the first attention call compiled FA2 from PTX. That took about
120 s, and on rented pods it happened on every start, because the driver's JIT cache lives in the container and did
not survive to the next pod. Selecting vLLM's Triton attention backend instead replaces the precompiled-but-missing
kernels with Triton kernels compiled for sm_120, which land in the compile cache that podtrain already saves and
restores per (model, GPU, image).

## How it works

A small table maps GPU name patterns (as RunPod reports them) to extra vLLM flags:

```python
VLLM_GPU_ARGS = [(re.compile(r"RTX 50\d0|RTX PRO \d+ Blackwell"), ["--attention-backend", "TRITON_ATTN"])]

def vllm_gpu_args(gpu):
    return [a for pat, args in VLLM_GPU_ARGS if pat.search(gpu or "") for a in args]
```

The flags are appended to the vLLM command in `start_vllm`, and because the compile-cache key includes the engine
arguments, Triton-attention nodes get their own cache entry. A unit test pins the behaviour: RTX PRO 4500 Blackwell
and GeForce RTX 5090 get the flag; B200 (sm_100) and RTX 4090 (sm_89) do not.

## Why it fits the hardware and the model

The issue is purely binary coverage for one architecture. sm_120 is consumer and workstation Blackwell; data-center
Blackwell (B200, sm_100) is a different target and was not seen to stall this way. Triton generates native code for whatever
GPU it runs on, and its output is an ordinary cacheable artifact, so the compile cost is paid once per cache key, not
once per pod. On a long-lived machine with a persistent `[local path]` the FA2 JIT would also be paid once, so
the switch matters most for ephemeral containers. The rule should be revisited whenever vLLM's FA build adds sm_120:
then the native FA kernels would likely be faster than Triton's at long context.

## Results

| Conditions | Before (FA2 via PTX JIT) | After (TRITON_ATTN) |
|---|---|---|
| RTX PRO 4500 Blackwell, RunPod EU-RO-1, Qwen3-0.6B, warm compile cache, create to ready | 187 s | 54 s |
| Same, cold compile cache | 276 s | 142 s |
| Server-side first token after a warm start (first request / later) | not reported | 42-51 ms / 12-31 ms (4 runs) |

After the switch, RTX PRO 4500 warm starts in the timing table ran 53.5-60.5 s from create to first answer for
Qwen3-0.6B, in line with A40 and RTX 3090 hosts. After a cold start on Blackwell the first request
still took 437-518 ms server-side (Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-4B), against 37-71 ms for the first request of a
warm start and 12-65 ms for later ones, so some first-use work remained.

## Tradeoffs and pitfalls

- Decode and prefill attention speed under Triton was not benchmarked against a native FA2 build, because no native
  build existed; the 64-request burst throughput on RTX PRO 4500 (2,760-5,694 tok/s for Qwen3-0.6B) was comparable to
  other cards.
- The same startup on Blackwell had a second, separate JIT cost: 67 s of the first CUDA graph capture went to the
  driver JIT-compiling other kernels. That was fixed by putting `CUDA_CACHE_PATH` into the saved compile cache
  (the tested revision), not by this switch. Look for both.
- Matching by marketing name is brittle; a new card name (for example a future "RTX PRO 5000 Blackwell" variant)
  matches only if it fits the regex. Matching on compute capability would be sturdier.
- Use stack dumps (Python `faulthandler`, or an in-process sampler where ptrace is unavailable on pods) when a start
  stalls; the stall showed no log output and looked like a hang.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Trim vLLM startup work: one CUDA graph capture, no FlashInfer autotune, no unused multimodal warm-ups](<./trim-vllm-startup-warmups.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Exact-driver bake hosts with cross-GPU generation parity gate](<./exact-driver-bake-parity-gate.md>)
- [Persistent TMA + mbarrier-ring + ldmatrix/mma.sync GEMM for consumer Blackwell](<../gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md>)

<!-- END GENERATED REFERENCES -->
