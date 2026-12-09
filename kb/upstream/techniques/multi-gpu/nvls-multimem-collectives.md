---
id: nvls-multimem-collectives
name: NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues
category: multi-gpu
secondary_categories:
  - launch-fusion
  - hardware-os
summary: Use NVSwitch in-network reduction (multimem.ld_reduce, multimem.st, multimem.red) so one
  instruction reduces or broadcasts across all GPUs, for all-reduce, fused reduce-scatter + norm +
  all-gather, FP8-quant epilogues and cross-GPU barriers; for the Muse Spark serving challenge on 8x
  H200, traffic accounting showed a single NVLS all-gather or reduce-scatter no better than ring,
  stock --enable-nccl-nvls gave no TP4 gain, and the TP8 NVLS reduce-scatter component lost to ring
  (0.986 vs 1.041 ms at 16K) and was killed.
hardware:
  - 8x H200 SXM (sm_90a) HGX with NVSwitch
  - 8x H100 SXM
hardware_features:
  - NVLink SHARP multimem.ld_reduce / multimem.st / multimem.red
  - NVSwitch multicast objects (cuMulticast)
  - NCCL symmetric windows
  - copy engines
model_features:
  - TP8 prefill collectives on 16K-token chunks
  - hidden 8192
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: other
related:
  - symmetric-buffers-without-multicast
  - fused-allreduce-residual-rmsnorm
  - flag-in-data-small-allreduce-ll-lamport
  - custom-allreduce-size-threshold-tuning
  - sequence-parallel-layernorm-rs-ag
  - copy-engine-allgather-overlapped-with-shard-gemm
  - comm-compute-overlap-prior-art
  - allreduce-read-result-in-workspace
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: "TP4: no speed change, +0.18 GB memory"
  - project: muse-serving
    status: rejected
    date: 2026-11-18
    result: "16K direct shape: ring 0.986064 ms vs NVLS 1.041152 ms (-7.77%, needed +15%); other shapes
      +2.38-5.92%; killed, no serving credit"
  - project: muse-serving
    status: planned
    date: 2026-11-17
    result: "Literature only: SiFAR ~2.4 us small all-reduce at TP2/4/8 on 8x H200 vs 3.36/4.38/5.11 us;
      TokenWeave up to 1.39x kernel on 8x H100; SGLang #48563 fused AR+norm+FP8 quant 24.3 -> 15.2
      us at 128 tokens (H200 TP8)"
lineage:
  origin: "NVIDIA NVLink SHARP hardware and NCCL's NVLS algorithms; kernel patterns from DeepEP V2
    (deepseek-ai), PyTorch symmetric memory, SiFAR (arXiv 2607.08973), TokenWeave (Microsoft, arXiv
    2505.11329) and SGLang PR #48563. The traffic accounting is the Muse serving research teammate's
    own reading of NCCL 2.30.7 source."
  credit:
    - NVIDIA (NCCL, NVLS)
    - deepseek-ai (DeepEP V2)
    - PyTorch symmetric memory authors
    - SiFAR authors
    - Microsoft TokenWeave authors
    - "SGLang contributors (PR #48563, #49346)"
    - Muse serving team (Dev B, Dev C, research teammate)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2505.11329
    - https://arxiv.org/abs/2607.08973
    - https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-28-3.html
    - https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html
    - https://github.com/deepseek-ai/DeepEP
    - https://github.com/microsoft/tokenweave
    - https://github.com/sgl-project/sglang/pull/48563
    - https://github.com/yifuwang/symm-mem-recipes
---

## What it does

On an HGX box with NVSwitch (H100, H200), the switch can do arithmetic. A buffer mapped into a multicast object has a
single "multicast address" that refers to the same offset on every GPU. Three PTX instructions use it:

- `multimem.ld_reduce` reads that offset from all GPUs and returns the sum, with the reduction done in the switch.
- `multimem.st` writes one value to that offset on every GPU at once.
- `multimem.red` performs an atomic reduction into all GPUs' copies, which makes a one-instruction cross-GPU barrier
  arrival.

Collectives built on these (NCCL's NVLS algorithms, PyTorch symmetric memory's multimem all-reduce, DeepEP V2's bucket
collectives) can use fewer SMs and less link traffic than ring or one-shot algorithms, and they let a kernel fuse a
reduction with an epilogue: reduce in the switch, apply RMSNorm or FP8 quantization in registers, broadcast the result
with `multimem.st`.

The Muse Spark serving team (the project's 8x H200 challenge entry on SGLang) studied this in depth and tested two forms. Neither
earned a place in the final stack, and the reasons are as useful as the technique.

## How it works

**All-reduce.** One-shot NVLS: every GPU `multimem.ld_reduce`s the whole payload and writes its own result; two-shot:
each GPU reduces 1/N of the payload (`ld_reduce`), then broadcasts it (`multimem.st`), so the operation is a fused
reduce-scatter + all-gather. Barriers between phases can be one `multimem.red.release.sys.global.add.u32 [mc], 1`,
which signals every rank at once (PyTorch `CUDASymmetricMemory-inl.cuh:196-200`).

**Fused epilogues.** TokenWeave (Microsoft) runs reduce-scatter through `multimem.ld_reduce`, applies RMSNorm on the
rank's shard, and all-gathers via `multimem.st`, in one kernel on 2-8 SMs. SGLang PR [#48563](<https://github.com/sgl-project/sglang/pull/48563>) (merged 2026-11-07) does
all-reduce + norm epilogue + FP8 quant in one kernel; its code is Gemma-4-specific. DeepEP V2's
`deep_ep/include/deep_ep/impls/bucket/all_reduce/nvlink.cuh:35-49` is a "fused reduce-scatter + multicast-store
all-gather over this rank's shard slot" with predicated `multimem.ld_reduce.relaxed.gpu.global.add.v4.f32` and
`multimem.st.relaxed.gpu.global.v4.f32`, and also uses `multimem.cp.async.bulk` (a TMA bulk store to all ranks);
DeepEP drives its all-gather from copy engines (`num_sms=0`).

**Small-message all-reduce (SiFAR).** For 8-32 KB payloads inside a megakernel, SiFAR removes both barriers:
"redundant pull" has every GPU `ld_reduce` the whole payload, so there is no bottom barrier, and speculative
reduction skips the top barrier and validates the result through a flag sum, with dual buffering co-designed with the
model.

**Traffic accounting (the team's key analysis).** For a payload of D bytes per GPU on N = 8 GPUs, per-GPU NVLink
bytes are:

| Operation | Out of each GPU | Into each GPU |
|---|---|---|
| Ring or copy-engine all-gather | 7/8 D | 7/8 D |
| Ring reduce-scatter | 7/8 D | 7/8 D |
| NVLS all-gather (`multimem.st`) | D/8 | D |
| NVLS reduce-scatter (`ld_reduce`) | D | D/8 |

The heavy direction of each NVLS op carries the full D, so a single NVLS all-gather or reduce-scatter moves slightly
more on its bottleneck direction than ring does (D vs 7/8 D). NVLS only wins when an NVLS all-gather and an NVLS
reduce-scatter run at the same time on two communicators, filling opposite directions: 9/8 D per direction instead of
14/8 D. The team estimated a 268 MB pair at 0.94 ms against 1.47 ms for ring, unmeasured.

Running kernels on two NCCL communicators concurrently is only safe if all ranks launch them in the same order, or
with `NCCL_LAUNCH_ORDER_IMPLICIT` (NCCL 2.26+). NCCL's symmetric NVLS kernels (`AllGather_STMC`,
`ReduceScatter_LDMC`) require buffers registered as NCCL symmetric windows (`NCCL_WIN_COLL_SYMMETRIC`, SGLang
`--enable-symm-mem`), and on Hopper they get 2 CTAs of up to 512 threads at 8 ranks. NCCL models Hopper NVLink at
360 GB/s (`sym_kernels.cc:187`) and caps non-all-reduce symmetric kernels at ~344 GB/s; the team measured 320 GB/s,
90-93% of NCCL's own expectation.

## Why it fits the hardware and the model

NVLS needs NVSwitch, so it applies to HGX H100/H200/B200 nodes and not to PCIe boxes or the DGX-1 V100 mesh. It pays
most where SMs are scarce (fused epilogues on 2-8 SMs) or the message is small enough that barrier latency dominates
(SiFAR found barriers were 32-62% of small all-reduce latency). For Muse's prefill, the collectives are large
(268 MB all-gathers and reduce-scatters on 16K-token chunks with hidden 8192) and bandwidth-bound in one direction,
which is exactly where the accounting above says one NVLS op cannot beat ring.

## Results

| Who | Setting | Result |
|---|---|---|
| Muse serving | Stock SGLang `--enable-nccl-nvls`, TP4 A/B arm | No speed change, +0.18 GB memory; not adopted |
| Muse serving (Dev B) | Single NVLS op at 268 MB | 659 / 672 us, unchanged against ring |
| Muse serving (Dev C's component, Kimi-b's closed read, Nov 18) | TP8 NVLS reduce-scatter component (packet `[revision omitted]`, job 223354), direct shapes, registered +15% bar | 16K: ring 0.986064 ms vs NVLS 1.041152 ms, paired saving -0.076624 ms (-7.77%). Other positive shapes +4.19 / +2.38 / +5.92%. The real 16K layer arm stopped at the ring plan parser and produced no timing. Killed |
| Muse serving | Native NVLS rounding component | Tested as a component; no stand-alone release |
| SiFAR (paper) | 8x H200, 8-32 KB, inside a megakernel | 2.36 / 2.39 / 2.44 us at TP2/4/8 vs best vLLM/SGLang one-/two-shot 3.36 / 4.38 / 5.11 us; 46-62% faster than NCCL 2.30 LL; +18.6% throughput Llama-3.1-8B and +13.1% Qwen3.5-397B at TP8 |
| TokenWeave (paper) | 8x H100, hidden 8192, BF16, 64 to 32K tokens | Up to 1.39x kernel over separate all-reduce + RMSNorm; 1.19-1.29x end to end over vLLM depending on version |
| SGLang [#48563](<https://github.com/sgl-project/sglang/pull/48563>) | H200 TP8 per call site | 24.3 -> 15.2 us at 128 tokens, 189 -> 91 us at 2,048, 561 -> 331 us at 8,192 |
| NCCL (NVIDIA staff, GitHub issues) | 8x H100 | NVLS ~480 GB/s busbw vs ~370 ring, but algbw ~275 GB/s |
| NCCL contrib README | GB200 (not H200), 8 GPUs, 4 CTAs, graph replay | One-shot `ld_reduce` 3.5-4.2 us up to 64 KB; two-shot + poison 5.7-6.3 us; NCCL 8.7-9.5 us; two-shot overtakes one-shot at >= 128 KB |

The team's research notes list where the pattern could still carry: prefill reduce-scatter/all-gather (41 ms per
chunk) and decode collectives (1.26 ms per cycle). None was built.

## Tradeoffs and pitfalls

- **busbw overstates NVLS.** nccl-tests' busbw multiplies by the ring factor 2(n-1)/n, so NVLS numbers must be compared
  by algbw (nccl-tests issue #312, cited in the notes). 480 GB/s busbw is ~275 GB/s algbw.
- **Kernel names do not prove the algorithm.** The Muse team first claimed that `RING_LL` outer kernel names proved
  NVLS was inactive; that was withdrawn because NCCL 2.30.7 dispatches several algorithms through those names. Prove
  which algorithm ran from NCCL's own logs or kernel internals.
- **BF16 `ld_reduce` is not round-to-nearest** (SGLang #49346), so an NVLS reduce-scatter changes numerics and needs a
  precision ruling under a lossless rule. A BF16 `ld_reduce` with `.acc::f32` (FP32 accumulate, one rounding) exists: SGLang v0.5.23's
  `ptx.cuh:115` uses `multimem.ld_reduce...add.acc::f32.v4.bf16x2`, the same arithmetic as its stock custom
  all-reduce (research note 2026-11-17-0025.md).
- **NCCL's zero-SM copy-engine path never covers reduce-scatter.** It covers AlltoAll, AllGather, Gather and Scatter,
  and in 2.30.7 the CE all-gather is seven unicast peer copies, not a multicast.
- **Multicast mappings are a startup risk.** One rank's `cuMulticastAddDevice` failure hung a TP8 server at weight
  load; the team then mapped every point-to-point buffer without multicast. See
  [symmetric-buffers-without-multicast](<./symmetric-buffers-without-multicast.md>). In their build `TORCH_SYMM_MEM_DISABLE_MULTICAST` is set for those
  rendezvous, so stock custom all-reduce's two buffers are the only multicast users.
- **Coalescing and caching rules.** The Hazy Research PGL write-up (B200) notes `multimem.ld_reduce`/`red` need fully
  coalesced warp access or transfers serialize, peer data is never cached in local L2, and reading through a multicast
  address with plain loads is undefined.
- **Store scope.** SGLang's `ptx.cuh:67-73` notes load scope measures the same at `.gpu` and `.sys`, but a store a
  peer must observe has to be `.sys`.
- **Two communicators can deadlock.** Concurrent NVLS AG + RS needs two communicators; the Muse team killed a related
  two-stream design because it could deadlock two NCCL communicators against persistent experts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](<https://arxiv.org/abs/2505.11329>)
- [SiFAR: Synchronization-Free All-Reduce for Low-Latency LLM Inference](<https://arxiv.org/abs/2607.08973>)
- [Release Notes :: NVIDIA Deep Learning NCCL Documentation](<https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-28-3.html>)
- [User Buffer Registration — NCCL 2.32.3 documentation](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html>)
- [deepseek-ai/DeepEP](<https://github.com/deepseek-ai/DeepEP>)
- [microsoft/tokenweave](<https://github.com/microsoft/tokenweave>)
- [\[Perf\] \[NVIDIA\] gemma4: fuse the TP all-reduce with the layer epilogue and FP8 quant on NVLink multicast](<https://github.com/sgl-project/sglang/pull/48563>)
- [yifuwang/symm-mem-recipes](<https://github.com/yifuwang/symm-mem-recipes>)

## Related techniques

- [Point-to-point symmetric buffers allocated without multicast mappings](<./symmetric-buffers-without-multicast.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<./flag-in-data-small-allreduce-ll-lamport.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Megatron-style sequence parallelism (reduce-scatter / all-gather around norms) for prefill, on Hopper with rank-local experts](<./sequence-parallel-layernorm-rs-ag.md>)
- [Copy-engine all-gather overlapped with per-shard GEMMs](<./copy-engine-allgather-overlapped-with-shard-gemm.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Read-once all-reduce: consume the result in place from the custom all-reduce workspace](<./allreduce-read-result-in-workspace.md>)

<!-- END GENERATED REFERENCES -->
