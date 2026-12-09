---
id: head-to-head-baseline-engines
name: Head-to-head benchmarks against baseline engines on the same hardware
category: methodology
secondary_categories: []
summary: Before and while building an engine, run the existing engines that can serve the model
  (llama.cpp, vLLM, SGLang, Strata, HyperQwen, stock serving recipes, reference CPU kernels) on the
  same box with the same requests, record exact versions and settings, and use the result both as
  the number to beat and to attribute each gain to runtime, format or scheduling.
hardware:
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4 (the test machine)
  - MI325X (gfx942)
  - 8x V100-SXM2-32GB
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - L40S
hardware_features: []
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Qwen3.5 0.8B-9B
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - fair-cross-engine-benchmark-config
  - competitor-engine-mining
  - agent-coding-gauntlet-e2e
  - audit-stock-sglang-levers
  - stock-serving-bottleneck-profile
  - llama-cpp-tensor-override-expert-offload
  - interleaved-paired-ab-order-swap
  - host-launch-bound-diagnosis
  - hardware-fixed-cost-constant-tables
  - r2-hydrated-ephemeral-gpu-jobs
projects:
  - project: dsx
    status: default
    date: 2026-10-19
    result: "MI325X: dsx MXFP4 + 3-bit 115.6 tok/s decode, 1,488 tok/s prefill vs llama.cpp PR #30817
      with Unsloth UD-IQ1_S 54 tok/s, 554 tok/s; 2x RTX 3090: dsx v3a about 30 tok/s decode, 334
      prefill vs llama.cpp + UD-IQ1_M 12.3, 109"
  - project: volta
    status: default
    date: 2026-10-21
    result: "llama.cpp (deepseek41 branch, UD-IQ1_M) layer split 26.7 tok/s at B=1, 72.1 at B=8, 73.4 at
      B=32; vLLM, SGLang and DeepInfer could not run the checkpoint on 8x V100. Volta's final
      engine: 2,440 tok/s at 256 sessions"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "21-request suite on 2x RTX 3090: qfnx v3 median decode 133.88 vs Strata 0.1.44.1 IQ3_S
      82.97 tok/s, end-to-end 121.16 vs 69.81, TTFT 0.351 vs 1.216 s"
  - project: q38x
    status: default
    date: 2026-12-07
    result: Compares against recorded HyperQwen (77.44 / 103.84 / 76.46 tok/s) and llama.cpp Q5 (41.72 /
      60.43 / 38.85) baselines for creative, code and long-context requests on 2x RTX 3090
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "Same-pod gauntlets vs vLLM 0.31.0 on H200, B200 and RTX 5090: led or level everywhere
      except B200 long prompts, about 2.5x slower than vLLM on generic kernels (64k-token first
      token 2.86 vs 1.12 s on Qwen3.5-9B), which motivated the tcgen05 work"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: SGLang led every 0.8B case by 7.5-38.8%, larger models mixed; on 8 serial shared-prefix
      calls (16,744 input tokens) vLLM reported 13,056 cached tokens, SGLang 16,384
  - project: other:podtrain
    status: default
    date: 2026-10-06
    result: "Qwen3.5-2B bf16 on one L40S: vLLM 0.30 129 vs llama.cpp b11312 74-81 tok/s at 1 request,
      3,044 vs 618-674 at 64; llama.cpp starts in 45-63 s vs 80-216 s"
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "Stock SGLang v0.5.23 calibration on 8x H200 from InferenceX (AgentX trace): c1 15.54
      tok/s/GPU, TPOT 4.21 ms; c32 70.7 tok/s/GPU with TTFT 28.3 s"
  - project: other:exl3bench
    status: experimental
    date: 2026-10-21
    result: CPU-only build of exllamav3's moe_mul1.cpp timed on DeepSeek-V4.1-Flash-shaped experts; no
      saved results file found (the CUDA build failed on a CUDA 13.3 vs torch 12.8 mismatch)
lineage:
  origin: Standard practice, asked for explicitly by the project team ('I want to first try running
    those, like actual inference providers first', Volta Main 2026-10-21; 'I also think we should
    investigate SGLang', switchyard 2026-10-10). The baselines themselves belong to their authors
  credit:
    - the project team
    - ggml-org (llama.cpp)
    - "Daniel Han / Unsloth (llama.cpp PR #30817, GGUF quants)"
    - vLLM team
    - SGLang team
    - Niko1221 / @coldniko (Strata)
    - syv-ai (HyperQwen)
    - SemiAnalysis (InferenceX)
    - turboderp (exllamav3)
  confidence: high
  source_urls:
    - https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.5/
    - https://github.com/Niko1221/Strata
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4943
    - https://github.com/danielhanchen/llama.cpp
    - https://github.com/ggml-org/llama.cpp/pull/25860
    - https://github.com/ggml-org/llama.cpp/pull/30817
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/turboderp-org/exllamav3
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

## What it does

A custom engine number means little without the number an existing engine gets on the same box for the same
requests. Every engine project for the project team therefore ran the available production engines first, on the exact target
hardware, with the closest quant and request mix, and kept rerunning them as the engine improved. The baseline
answers three questions: is a custom engine needed at all, what number must it beat, and which part of a gain comes
from the runtime, which from the weight format and which from scheduling.

## How it works

1. **Try every engine that might run the model, time-boxed.** On the 8x V100 box Volta gave this about 30 minutes:
   only llama.cpp (Daniel Han's `deepseek41` branch, PR [#30817](<https://github.com/ggml-org/llama.cpp/pull/30817>), b72050d, CUDA 12.9 sm_70) with Unsloth's UD-IQ1_M
   GGUF (250 GB including Engram) ran. vLLM, SGLang and DeepInfer could not load the ~320 GB FP8+FP4 checkpoint into
   256 GB, need FP8/FP4 math V100 lacks, and vLLM's GGUF loader had no `deepseek41` support. llama.cpp PR [#25860](<https://github.com/ggml-org/llama.cpp/pull/25860>)
   (V4 split-mode tensor) did not apply to V4.1. The infeasibility list is itself a result.
2. **Run the same box, same requests, same settings.** pocket-engine rented H200, B200 and RTX 5090 pods in parallel
   (`runpod.py up/down`, `kit.sh` builds from the checkout and fetches models from R2, `gauntlet.sh` runs both
   engines), ran pocket-engine and vLLM 0.31.0 on the same pod, and reran suspicious results on fresh pods. podtrain
   used one RunPod offer (L40S, EU-NL-1) for both llama.cpp and vLLM with 32 slots each, 256 tokens per request with
   `ignore_eos`, greedy, thinking off.
3. **Use a fixed, realistic request suite.** qfnx's `bench_compare.py` streams the same 21 requests (coding,
   reasoning, a two-turn edit case, 3 vision prompts) to each engine's OpenAI endpoint with `--repeats 3`,
   `--max-tokens 1024`, temperature 0, seed 42, and records per case `ttft_s`, `first_answer_s`, `wall_s`, usage
   (cached tokens) and finish reason, plus raw output and build provenance. `--dry-run` never contacts servers;
   `--allow-live` is required for measured requests. q38x's `bench-vs-hyperqwen.py` does the same for three prompt
   kinds with OpenAI streaming and `include_usage` (temperature 1.0, top_p 0.95, top_k 20, reasoning off).
4. **Record exact versions and flags.** The qfnx baseline found the installed binary was Strata 0.1.44.1, not the
   newer release in the research doc, and recorded its settings (131,072 context, int8 KV, layer split 0-22/23-47,
   MTP with 4 drafts). The MI325X run recorded llama.cpp's flags from Unsloth's guide
   (`-ngl 999 -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU`).
5. **Stop the baseline cleanly and check the GPU is idle** before measuring your own engine (Strata stopped through
   its own shutdown handler; NVIDIA reported no compute processes and 4 MiB idle allocation per GPU).
6. **Attribute.** On the test machine the dsx session split dsx's 2.4x decode lead over llama.cpp into (1) CPU expert kernels,
   (2) per-layer hottest-expert VRAM placement plus an adaptive cache versus llama.cpp's static `--n-cpu-moe 36`
   whole-layer split, and (3) prefill expert streaming plus decoder-layer tail trimming.

When the model is too big to rent for a baseline, take a published one: the Muse serving work calibrated its stock
SGLang numbers against SemiAnalysis's InferenceX run (PR [#4943](<https://github.com/SemiAnalysisAI/InferenceX/pull/4943>)) on 8x H200.

Reference kernels count too. Before adopting EXL3 trellis codes for CPU-computed experts, a harness on the test machine
(`exl3bench.py`) bound a CPU-only build of exllamav3's `moe_mul1.cpp` to Python and timed it on DeepSeek-V4.1-Flash
expert shapes (hidden 5120, intermediate 2304, calls of 6 experts from a pool larger than the caches, 1 token) at
1.5-3 bpw and 8/14/16 threads, in the same GB/s and ms-per-call units as dsx's `cpubench`.

## Why it fits the hardware and the model

The comparisons that mattered were on consumer and old hardware, where production engines either cannot load the
model (V100, 2x3090 for the full checkpoint) or fall back to generic paths (llama.cpp keeps the ~110 GB Engram table
in CPU memory and reads rows from host each token). There, a same-box baseline shows how much of the gap is the
hardware and how much is the engine. On data-center GPUs vLLM and SGLang are strong and the baseline keeps a custom
engine honest; pocket-engine's B200 result is an example of a baseline finding a real hole.

## Results

| Project | Box | Baseline | Our engine |
|---|---|---|---|
| dsx-amd | 1x MI325X | llama.cpp PR [#30817](<https://github.com/ggml-org/llama.cpp/pull/30817>) HIP + Unsloth UD-IQ1_S (233 GB incl. 110.6 GB Engram): 54 tok/s decode (56 after a short prompt), 554 tok/s prefill on 3,000 tokens; KL 0.361 | dsx MXFP4 + 3-bit (270 GB + 203 GB FP8 Engram): 115.6 tok/s, 1,488 tok/s prefill (961 on a cold Engram cache); KL 0.049 |
| dsx | 2x RTX 3090 + i7-12700K | llama.cpp + Unsloth UD-IQ1_M: 12.3 tok/s decode, 109 prefill | dsx v3a: about 30 tok/s decode, 334 prefill |
| volta | 8x V100 | llama.cpp layer split: 26.7 tok/s at B=1 (prefill 250), 72.1 at B=8 (361), 73.4 at B=32 (367); tensor split: 17.8 at B=1, 96.7 at B=8 | 2,440 tok/s at 256 sessions |
| qfnx | 2x RTX 3090 | Strata 0.1.44.1 IQ3_S: median decode 82.97 tok/s, e2e 69.81, TTFT 1.216 s, 12/12 auto-checks | qfnx v3 (T16 4.17 bpw): 133.88 (max 148.07), 121.16, 0.351 s; qfnx v2 129.07, 116.62, 0.456 s |
| q38x | 2x RTX 3090 | HyperQwen 77.44 / 103.84 / 76.46 tok/s; llama.cpp Q5 41.72 / 60.43 / 38.85 (creative / code / long context) | compared live by the script; no result recorded in the harvest |
| pocket-engine | H200, B200, RTX 5090 pods | vLLM 0.31.0 on the same pod | led or level everywhere except B200 long prompts: 64k-token first token 2.86 vs 1.12 s (Qwen3.5-9B) and 7.94 vs 3.54 s (Qwen3.8-27B), on generic tensor-core kernels with no Blackwell-specific attention or recurrence; B200 64 in flight 5,457 vs 4,782 tok/s (9B) |
| switchyard (engine choice) | L40S | vLLM 0.31 vs SGLang 0.5.21, Qwen3.5 0.8B/2B/4B | SGLang led every 0.8B case by 7.5-38.8%; on 2B and 4B SGLang led serial decode by 14.2% and 7.4%, vLLM led unique-prefix bursts by 7.5% and 13.0% |
| podtrain (engine choice) | L40S | llama.cpp b11312 vs vLLM 0.30, Qwen3.5-2B bf16 | vLLM 129 vs 74-81 tok/s at 1 request, 466 vs 235-253 at 8, 2,525 vs 591-645 at 32, 3,044 vs 618-674 at 64; prefill of 32 x 2K prompts 3.2 vs 16.5-18.3 s; start 80-216 s vs 45-63 s |
| muse-serving | 8x H200 (published) | InferenceX stock SGLang v0.5.23, TP8/EP8, DFlash, AgentX trace: c1 15.54 tok/s/GPU, TTFT 1,520 ms, TPOT 4.21 ms; c16 64.54, TTFT 2,229 ms; c32 70.7, TTFT 28,317 ms; c64 timed out | used as a sanity check: TTFT rising from 2.2 s at c16 to 28 s at c32 is prefill queueing, so a "TTFT <= 2x stock" gate is loose at 32 users |

Prefix caching on hybrid models (switchyard): on 8 serial shared-prefix calls (16,744 input tokens), vLLM
(`--enable-prefix-caching --mamba-cache-mode align`, aligned blocks of 544/528 tokens) reported 13,056 cached tokens
and SGLang (`extra_buffer` mamba radix cache, 64-token pages) 16,384. Shared prefixes cut the 64-call queue's service
p95 from 1.426 to 0.467 s on vLLM 0.8B and from 0.777 to 0.251 s on SGLang 0.8B.

## Tradeoffs and pitfalls

- **Quants are rarely matched.** On MI325X the dsx file was 270 GB against Unsloth's ~122 GB of non-Engram weights,
  with KL 0.049 vs 0.361 (Unsloth's larger UD-Q2_K_XL, 335 GB, measured KL 0.114 and 85.7% top-1, but its speed was
  not measured); qfnx's T16 4.17 bpw ran against Strata's IQ3_S. Report size and KL next to speed, or the
  comparison says nothing about the runtime alone.
- **Live-system baselines are not peaks.** The Strata baseline ran while the BF16 checkpoint was downloading. 12/12
  auto-checks covered only 12 of 21 requests, and six coding-merge requests hit the 1,024-token cap.
- **Sequential runs drift.** A "4-6% faster" llama.cpp Q6_K change on the test machine turned out to be a slow first baseline;
  interleave A-B-B-A (see [interleaved-paired-ab-order-swap](<./interleaved-paired-ab-order-swap.md>)).
- **Engine quirks change the result.** llama-server with LoRAs loaded (`--lora-init-without-apply`, request `lora: []`)
  degenerated on base requests (218 characters on average with 1 adapter, 48 with 5), and llama-server does not batch
  requests with different LoRA configurations (441 tok/s over 4 adapters vs 746 on one).
- **Templates differ.** The MI325X overthinking comparison did not check that both engines render the same prompt
  text for "low" reasoning effort.
- **Build failures hide baselines.** exllamav3's CUDA build failed on the test machine (CUDA 13.3 vs torch 12.8), so only a
  CPU-only extension was built, and no saved result file was found.
- **llama.cpp's KV is large for this model**: about 1.25 MB/token (98K context = 15 GB per GPU, OOM on V100) vs 890
  B/token for the native FP4 compressed cache.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen3.5 - SGLang Documentation](<https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.5/>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [\[Klaud Cold\] Update Muse-Spark-Open FP4 H200 SGLang AgentX DFlash image to v0.5.23 / \[Klaud Cold\] 将 Muse-Spark-Open FP4 H200 SGLang AgentX DFlash 镜像更新到 v0.5.23](<https://github.com/SemiAnalysisAI/InferenceX/pull/4943>)
- [danielhanchen/llama.cpp](<https://github.com/danielhanchen/llama.cpp>)
- [Deepseek V4: split-mode tensor](<https://github.com/ggml-org/llama.cpp/pull/25860>)
- [model : add DeepSeek-V4.1-Flash (deepseek41)](<https://github.com/ggml-org/llama.cpp/pull/30817>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<./agent-coding-gauntlet-e2e.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<./audit-stock-sglang-levers.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<./stock-serving-bottleneck-profile.md>)
- [Whole-layer expert offload via llama.cpp tensor overrides](<../offload-memory/llama-cpp-tensor-override-expert-offload.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Host launch-bound step diagnosis](<./host-launch-bound-diagnosis.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<./r2-hydrated-ephemeral-gpu-jobs.md>)

<!-- END GENERATED REFERENCES -->
