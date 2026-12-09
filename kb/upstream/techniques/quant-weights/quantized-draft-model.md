---
id: quantized-draft-model
name: Quantizing the draft model (INT8, INT4 and codebook drafters)
category: quant-weights
secondary_categories:
  - speculative
  - gemm-gemv
summary: Quantize the speculative drafter (MTP module, DFlash2 block-drafter layers and selector
  codebooks, DSpark draft experts) to int8, int4 or 2-bit codebooks and share the target's quantized
  lm_head, so a draft step costs a fraction of its bf16 cost; on RTX 3090 an int4 drafter only beat
  int8 once it ran on int8 tensor cores.
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - mma.sync m16n8k32 INT8 tensor cores
  - INT4-to-INT8 nibble unpack in registers
  - CUDA graphs
model_features:
  - MTP head
  - 248k vocab lm_head
  - DFlash2 block drafter conditioned on target hidden states
  - DFlash2 candidate selector codebooks
  - DSpark 3-layer draft with its own MoE
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - dflash-block-diffusion-drafter
  - dflash-candidate-selector-markov-walk
  - native-mtp-chained-self-speculation
  - truncated-draft-vocabulary-head
  - dspark-builtin-block-draft-layers
  - cuda-graph-draft-loop
  - marlin-w4a8-int8-activation
  - int8-mma-small-batch-verify-gemm
  - mtp-layer-identity-hessian-quant
  - per-expert-scalar-quant-tiers
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: MTP draft ~3 ms -> ~0.5-1 ms; DFlash2 W4A16 drafter 3.85 GB -> 1.19 GB, 117.8 tok/s default
      sampling / 125.7 greedy at 1 stream vs MTP 111-115 / 115-124, one RTX 3090
  - project: q4x
    status: default
    date: 2026-12-06
    result: DFlash2 W4-Sel4 0.88 ms vs Q8 1.05 ms per draft, 0.220 GB vs 0.525 GB, -136 MiB GPU0,
      identical 2.64583 mean accepted/step, 2x RTX 3090; earlier scalar INT4-g128 drafter ~2.0
      ms/step slower than Q8 (rejected)
  - project: volta
    status: default
    date: 2026-10-22
    result: "DSpark draft experts in cb2: same acceptance as cb3, ~0.2 GB less per GPU freed for CUDA
      step graphs, 8x V100"
lineage:
  origin: "HyperQwen (syv-ai, maintainer mhenrichsen) quantized Qwen3.8-27B's MTP drafter and the
    DFlash2 drafter for one RTX 3090; DFlash2 itself is Inco's (Aug 2026), with native vLLM support
    in PR #52816. q4x took the int4-drafter-plus-int4-selector idea from the Strata fork by
    @superalesha, which packs the DFlash2 drafter and selector codebooks as Q4_0 (~213 MiB), and
    rebuilt it on int8 tensor cores. Volta's cb2 draft experts are original to Volta."
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - Inco (DFlash2)
    - "@superalesha (Strata fork, alesha-pro/Strata)"
    - Niko1221 / @coldniko (Strata upstream)
    - project contributors (Volta Main session)
    - the project team + Antigravity agent (q4x)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/vllm-project/vllm/pull/52816
    - https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16
    - https://inco.ai/blog/dflash2/
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

A speculative drafter runs several times per target step, so its own weight reads are on the critical path. At
batch 1 they are as bandwidth-bound as the target's. Shipping the drafter in bf16 next to a 4-bit target makes each
draft token cost almost as much as it saves. The fix is to quantize the drafter about as hard as the target (int8,
int4, or a 2-bit codebook for draft MoE experts) and to reuse the target's already-quantized lm_head instead of a
separate bf16 head. A smaller drafter also frees VRAM that a 24 GB card needs for KV cache or CUDA graphs.

## How it works

**MTP drafter plus a small draft head (HyperQwen, Qwen3.8-27B).** Qwen3.8-27B's shipped MTP draft module is bf16
(850 MB), and every draft token also ran the full 248k-row lm_head (1.3 GB), so each extra draft cost about 3 ms and
MTP-3 was already slower than MTP-2. `prepare/quant_mtp.py` requantizes the draft module to int8 (the fast variant
uses GPTQ int4), `prepare/build_draft_vocab.py` builds a 40k-token draft head, and
`patches/qwen3_5-mtp-draft-vocab.patch` makes the drafter use it. The id list matters: a token outside the draft
vocabulary can never be proposed, so it is a guaranteed rejection that also cuts the chain. The shipped list
(`prepare/draft_vocab_ids.json`) is counted over 5.4M tokens of the model's own outputs and covers 97.5% of what it
generates (96% on code); a web-text list covered 92% (83% on code).

**DFlash2 drafter in W4A16 (HyperQwen).** DFlash2 is 5 Qwen3-style layers that predict a whole 7-token block in one
non-autoregressive pass from the target's layer 5/19/33/47/61 hidden states, plus a selector that walks 16 candidates
per slot. In bf16 it is 1.92B parameters (3.85 GB) and added about 5 ms per step for no gain. `drafter/capture_dflash2.py`
hooks the drafter's linears inside vLLM on 400 prompts (about 290k rows per layer), and `drafter/quant_dflash2.py`
GPTQ-quantizes its 36 matrices to W4A16 (1.19 GB, published as `syvai/Qwen3.8-27B-DFlash2-W4A16`). The drafter shares
the target's quantized lm_head. Making it fit also needed `hybrid-kv-groups-v2-cudagraph.patch`, which fixes KV group
padding when the drafter's sliding-window layers are the smallest bucket (KV pool 105 -> 78 KB/token, 40k -> 64k
context) and makes V2 CUDA-graph memory explicit; KV is pinned by bytes (`KV_MEM` 5.2 GiB).

**INT4 drafter on INT8 tensor cores (q4x W4-Sel4, Qwen4-35B-A3B).** q4x packs the DFlash2 drafter layers and the
candidate-selector codebooks as symmetric INT4 with a scale per 128 (`INT4_G128`, value q - 8), 0.220 GB in total
against 0.525 GB for Q8. Activations are Q8_0. The kernels (`gemv_i4g128_mma_t8`, the triple and split-K variants,
`shared_gu_swiglu_i4g128_mma_t8`) load 16 rows x 64 bytes (one 128-weight group) per warp step with `cp.async.cg`,
expand nibbles to signed int8 in registers, and run `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`:

```
// u = (q0 | q1<<4) | ((q2 | q3<<4) << 8)  ->  [q0-8, q1-8, q2-8, q3-8] as int8x4
packed = (v & 0x000F) | ((v & 0x00F0) << 4) | ((v & 0x0F00) << 8) | ((v & 0xF000) << 12);
return (packed & 0x07070707) | ((~packed & 0x08080808) * 31);   // bit3 clear -> 0xF8|q = q-8
```

The trick avoids a subtract per byte: for a nibble with bit 3 clear, OR-ing 0xF8 into its low 3 bits gives q - 8 as
a signed byte; with bit 3 set, the low 3 bits alone are q - 8. The same commit adds a bit-exact
`if (k_begin >= nkeys) return` skip for empty attention splits in `df2_block_attn`.

**2-bit codebook draft experts (Volta, DeepSeek-V4.1-Flash).** The DSpark draft is 3 layers with its own MoE (384
experts, split 8 ways across GPUs). Volta packs those experts in cb2, its 2-bit codebook, by default
(`VOLTA_SPARK_CB2=0` keeps cb3).

## Why it fits the hardware and the model

At batch 1 on an RTX 3090, both target and drafter are weight-bandwidth-bound, so draft cost scales with drafter
bytes, and the lm_head is often the largest single read (248k rows for Qwen). That is why HyperQwen's draft vocab
and shared quantized head matter as much as the drafter weights. The q4x result adds a caveat for small drafters:
bytes alone do not set the time. A scalar INT4 dequant kernel lost to Q8 on INT8 tensor cores despite reading fewer
bytes, and INT4 won only once it fed the same tensor cores. Volta's case is about memory, not speed: each V100 needs
about 0.2 GB for captured step graphs, and the draft experts are where it could be taken without moving acceptance.

## Results

| Project | Change | Before | After | Conditions |
|---|---|---|---|---|
| HyperQwen | int8 MTP drafter + 40k draft head | ~3 ms per draft, MTP-2 66/79 tok/s | ~0.5-1 ms per draft, MTP-4 int8 78/99 tok/s | Qwen3.8-27B W4A16, one RTX 3090 at 250 W |
| HyperQwen | GPTQ-int4 MTP drafter (shipped) | | ~114 / 118-124 tok/s | same |
| HyperQwen | own-output draft vocab vs web-text list | 93/99 tok/s | 107/109 tok/s | single stream; web list cost 10% |
| HyperQwen | DFlash2 bf16 drafter | MTP 111-115 / 115-124 tok/s | 106 / 112 tok/s (no gain) | default sampling / greedy, 1 stream |
| HyperQwen | DFlash2 W4A16 drafter | 24.8 ms/step, 2.8-2.9 tok/step (MTP) | 26.5 ms/step, 3.14-3.34 tok/step, 117.8 / 125.7 tok/s | default / greedy, 1 stream |
| q4x | scalar INT4-g128 W4 drafter (0.42 GB) vs Q8 on INT8 mma (0.55 GB) | | W4 ~2.0 ms/step slower (rejected) | Qwen4-35B-A3B, 2x RTX 3090 |
| q4x | W4-Sel4 on INT8xINT4 mma | 1.05 ms per draft (Q8) | 0.88 ms, -136 MiB GPU0, 2.64583 mean accepted/step unchanged | same; 917 tok/s agentic code edit |
| Volta | DSpark draft experts cb3 -> cb2 | | same acceptance, ~0.2 GB less per GPU | DeepSeek-V4.1-Flash, 8x V100-SXM2-32GB; 64 sessions adaptive: code 24.0, prose 17.6 tok/s per session |

HyperQwen's int4 DFlash2 drafter costs about 5% acceptance at default sampling against bf16.

## Tradeoffs and pitfalls

- On small drafters the compute path matters more than bytes: q4x's first INT4 drafter (scalar INT4-g128 dequant)
  was about 2.0 ms per step slower than Q8 on INT8 tensor cores. INT4 only wins with a tensor-core path.
- A draft vocabulary built from web text cost HyperQwen 10% of single-stream throughput on its own; count it over
  the model's own outputs, and check code coverage separately (83% vs 96%).
- Quantizing the drafter costs some acceptance (about 5% for HyperQwen's int4 DFlash2 at default sampling); Volta's
  cb2 draft experts and q4x's W4-Sel4 measured none.
- DFlash2 on a 24 GB card: each resident request holds 1 + 7 recurrent-state slots (0.88 GiB), the drafter's
  2,048-token window loses acceptance at 12-36k context, and per-stream decode falls with concurrency (137 / 97 / 46
  tok/s at 1 / 2 / 4 streams).
- HyperQwen calibrated the GPTQ drafter on its real inputs, captured by hooking the drafter's linears inside the
  running vLLM server (about 290k rows per layer from 400 prompts), not on a standalone text pass.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [\[Spec Decode\] DFlash2: local convolution + candidate selector](<https://github.com/vllm-project/vllm/pull/52816>)
- [syvai/Qwen3.8-27B-DFlash2-W4A16](<https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16>)
- [DFlash 2: Keep drafting parallel](<https://inco.ai/blog/dflash2/>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<../speculative/dflash-candidate-selector-markov-walk.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [MTP draft layer quantized with an identity Hessian at higher bits, plus a calibrated draft vocabulary](<../quant-calibration/mtp-layer-identity-hessian-quant.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)

<!-- END GENERATED REFERENCES -->
