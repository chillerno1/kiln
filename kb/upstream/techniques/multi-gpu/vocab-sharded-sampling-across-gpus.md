---
id: vocab-sharded-sampling-across-gpus
name: Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)
category: multi-gpu
secondary_categories:
  - sampling
  - launch-fusion
summary: When the output head is split by vocabulary rows across GPUs, reduce each shard locally
  (argmax, or top-k) and exchange only (value, id) candidates, merging with ties to the lower id, or
  for full sampling gather the packed slices peer-to-peer into one GPU's sampler, instead of
  collecting full-vocabulary logits on one device or the host; volta's peer-copy GPU sampling took
  head-parallel V100 serving from 48.98 to 75.40 tok/s, q38x's per-GPU top-k cut logit traffic from
  ~6 MB to ~1.5 KB per step.
hardware:
  - 8x V100-SXM2-32GB DGX-1 hybrid cube-mesh NVLink2
  - 2x RTX 3090 (sm_86), no P2P, GPU1 on PCIe 3.0 x4
  - 8x H200 SXM
hardware_features:
  - CUDA graphs
  - cuMemcpy3DPeerAsync pitched peer copies over NVLink
  - mapped write-combined host memory
  - NCCL all-gather
  - warp shuffles
model_features:
  - large vocabulary (129,280 DeepSeek-V4.1; 248,320 Qwen3.8; 202,048 Muse Spark)
  - logit softcap (Muse Spark)
  - 40,960-row truncated draft vocabulary head (q38x MTP)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: other
related:
  - gpu-sampling-ids-only-readback
  - sort-free-small-k-topk-multiblock-softmax
  - deterministic-multiblock-argmax-lowest-index
  - exact-speculative-rejection-sampling
  - truncated-draft-vocabulary-head
  - head-parallel-attention-mode
  - screened-lm-head-exact-argmax
  - tensor-parallel-tp2-over-pcie
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
projects:
  - project: volta
    status: opt-in
    date: 2026-10-23
    result: "Each GPU computes 1/8 of the 129,280 x 5,120 head; greedy steps compare per-slice (id,
      logit), ties to the lower id: one session head-parallel 12.09 -> 11.64 ms/token (85.9 tok/s),
      KL 0.132"
  - project: volta
    status: opt-in
    date: 2026-10-24
    result: "A/B/B/A, HP 4 slots, 256K context: fixed 48.98 / 49.48 -> 75.40 / 75.10 tok/s
      whole-request, mixed 42.00 / 42.14 -> 62.13 / 62.29; teacher KL 0.129370-0.131653; default HP
      sampling unchanged"
  - project: volta
    status: rejected
    date: 2026-10-24
    result: "Compacting only sampled rows before the gather: copy-saving bound < 3.5% on old traces,
      deferred"
  - project: q38x
    status: default
    date: 2026-12-07
    result: "Greedy: in-graph (val, id) merge, no full-logit copy. T>0: per-GPU top-32/64 raw
      candidates, ~6 MB -> ~1.5 KB per step; CPU < 2% during decode"
  - project: muse-serving
    status: default
    date: unknown
    result: Greedy verify all-gathers a [8, T, 2] (max, id) tensor instead of [T, 202,048] FP32 logits;
      not measured separately (lm head + argmax 0.14 ms per cycle)
lineage:
  origin: Vocabulary-parallel output layers are standard in tensor-parallel serving (Megatron-style
    vocab-parallel embedding / lm_head). SGLang's deferred_argmax is SGLang's. volta's head-parallel
    split and its peer-copy GPU sampling are original to the project's volta project; q38x's two-GPU
    merge and per-GPU top-k extend q4x's GPU top-k sampler.
  credit:
    - project contributors (volta head-parallel, 2026-10-23)
    - project contributors (volta HP GPU sampling, 2026-10-24)
    - the project team + q38x agent sessions (Dec 2026)
    - SGLang team (deferred_argmax)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html
    - https://github.com/sgl-project/sglang
---

## What it does

The output head of a large-vocabulary model is a big GEMV: DeepSeek-V4.1's is 129,280 x 5,120 (~372 MB read per
token, ~0.6 ms on a V100), Qwen3.8's has 248,320 rows, Muse Spark's 202,048. If several GPUs work on the same tokens,
each computing the whole head wastes bandwidth, so the head is split by vocabulary rows: GPU g computes logits for
rows [g*V/N, (g+1)*V/N).

The question is then how to sample. Gathering full logits is expensive: [T, V] FP32 is ~1 MB per token for V = 248K,
and the gather crosses NVLink, PCIe or the host. Most sampling decisions need far less:

- **Greedy** needs only each shard's maximum and its index.
- **Top-k sampling** (k <= 64) needs only each shard's top k (value, id) pairs, because the global top k is contained
  in the union of the shards' top k.
- **Full-distribution sampling** (no top-k, penalties) does need everything, but can still be gathered GPU-to-GPU into
  one GPU's sampler instead of going through the host.

## How it works

**Greedy merge with deterministic ties.** Each shard computes `(max logit, argmax id)` over its rows, with ids
offset by the shard's first row. The merge picks the largest value and, on equal values, the lower global id, which is
what `argmax` over the gathered full row would return.

- volta (`Shard::head_hp`): each GPU returns its slice's (id, logit); the engine compares them in GPU order, ties to the
  lower id. The draft model keeps the whole head unless `VOLTA_DRAFT_SPLIT` is set.
- q38x (`tp2_merge_argmax`, grid 1, one thread per token): GPU1 writes its local `(val1, id1)` into the mapped
  write-combined exchange buffer; GPU0 merges inside its CUDA graph: `if (val1 > val0) id = id1 + V0 else id = id0`. The
  strict `>` gives ties to GPU0, the lower ids.
- SGLang `deferred_argmax`: each TP rank applies the final logit softcap and computes its row argmax
  (`softcap_row_argmax`, masking padding columns beyond the real vocabulary with `valid_width`), producing a
  `[T, 2]` tensor of (max, id). One `all_gather_into_tensor` builds `[world, T, 2]`; `argmax` over the rank axis picks
  the winning rank (first maximum, so the lowest rank and therefore the lowest id on ties), and its id is gathered.
  The full `[T, 202048]` FP32 gather is skipped for greedy verify.

**Per-GPU top-k (q38x).** When the request has no presence or repetition penalty and `top_k` is between 1 and 64
(`gpu_topk_cap`), each GPU runs a two-pass top-k on its half of the head inside the captured graph:
`sampler_topk_p1` (64 blocks per token, each keeping its top K) and `sampler_topk_raw_p2` (one block per token merges
64 x K candidates into the exact top K raw FP32 logits and local ids, with warp-shuffle max and ties to the lower id).
K is 32 or 64. The host merges the two GPUs' raw candidates, applies temperature and top-p, and samples. The same path
serves speculative decoding at T = 1.0: exact Leviathan rejection sampling uses the target's top-k distribution p and
the MTP draft's q from its 40,960-row truncated head, and on rejection resamples from the normalised max(0, p - q).
Logits copied per step fall from ~6 MB to ~1.5 KB.

**Full gather to one GPU's sampler (volta).** With `VOLTA_HP_GPU_SAMPLE=1`, volta collects the eight packed
vocabulary slices into a separate ~31.56 MiB GPU0 buffer with seven cross-context `cuMemcpy3DPeerAsync` copies and
one local `cuMemcpy3DAsync` per collection (pitched copies, because each slice is a column block of a row-major
[rows, V] matrix), then runs the existing GPU sampler `vspec_sample` there instead of downloading to the CPU.
A bounded audit mode (`VOLTA_HP_SAMPLE_AUDIT`) compares the gathered bits against an independent CPU concatenation and
replays the sampler with identical tables and uniforms.

**Scatter for the full path (q38x).** When full logits are needed, `scatter_f32_cols_vec4` copies GPU1's [T, V1] half
into GPU0's [T, V] buffer at column offset V0, four floats per thread.

## Why it fits the hardware and the model

The bigger the vocabulary and the slower the link, the more this matters. On q38x's PCIe-only pair, GPU1's half of a
248K head is ~0.5 MB per token of FP32, crossing a 3.3 GB/s x4 link; a (val, id) pair is 8 bytes. On volta's NVLink
mesh the bytes are cheaper, but CPU sampling of 129K-wide rows still cost ~17 ms per pass. Greedy verify in speculative
decoding is the best case: T positions need only T (val, id) pairs per shard.

The limits come from the sampler: penalties that depend on full rows, min-p or top-p without a top-k cap, and grammar
masks all need the full distribution (or a candidate set guaranteed to contain all allowed tokens).

## Results

| Project | Hardware | Setting | Result |
|---|---|---|---|
| volta | 8x V100-SXM2-32GB | Head split by vocabulary, greedy (id, logit) merge | One session head-parallel 12.09 -> 11.64 ms/token (85.9 tok/s); KL 0.132 |
| volta | same | Peer-copy diagnostic | 0.076 ms median for 1 row, 0.384 ms for 12 rows, 1.843 ms for 64 rows (33 MB) |
| volta | same | `VOLTA_HP_GPU_SAMPLE=1` vs CPU sampling, A/B/B/A, 4 slots, 262,144 context, spec-k 5, 2,048 output tokens per phase | Fixed 48.98 / 49.48 -> 75.40 / 75.10 tok/s (+53.92% / +51.78%); mixed 42.00 / 42.14 -> 62.13 / 62.29 (+47.94% / +47.82%); teacher-eval KL 0.129370-0.131653, within bounds |
| volta | same | v3 audit | 598 real-row collection/replay checks over 9,032,535,040 bytes, 735 dispatch records, zero log errors |
| volta | same | Compact only rows that sample before the gather | Bound < 3.5% copy saving on old traces; not built |
| q38x | 2x RTX 3090, no P2P | Per-GPU top-k at T > 0 | ~6 MB -> ~1.5 KB of logits per step; CPU < 2% during decode |
| Muse serving (SGLang) | 8x H200 | `deferred_argmax` in greedy verify | Not measured separately; lm head + argmax 0.14 ms per cycle |

The volta GPU-sampling profile was motivated by a measurement that CPU sampling was 21.8% (fixed) / 21.3% (mixed) of
head-parallel request time, about 17 ms per pass. Default head-parallel serving still uses CPU sampling.

## Tradeoffs and pitfalls

- **Ties must follow one rule everywhere.** volta, q38x and SGLang all resolve equal logits to the lower global id, so a
  vocab-split greedy result matches the unsplit `argmax`. Merging in arbitrary order makes outputs depend on shard
  timing.
- **Mask the padding.** Shards are often padded to a multiple of the TP size; SGLang's `valid_width` keeps padding
  columns beyond the real vocabulary out of the argmax.
- **Softcap before the reduction.** With a logit softcap, apply it on each shard before taking the max (monotonic, so
  the argmax is unchanged, but the returned value must match what the full path would compute).
- **Ids in float tensors.** SGLang packs (value, id) into one tensor of the logits' dtype; with FP32 that holds ids
  exactly up to 2^24, enough for 202,048, but a BF16 or FP16 pair tensor would not.
- **Top-k is exact only when the sampler is top-k-capped.** q38x falls back to full logits when `top_k` is 0 or above
  64, or any presence / repetition penalty is set.
- **Pitched peer copies are easy to get wrong.** volta's v1 failed with invalid CUDA copy descriptors and a Rust abort
  (0 audits). v2 failed the strict log gate because audit lines from several threads interleaved on stderr; v3 writes
  each audit record in one locked stderr operation.
- **The audit is not a statistical proof.** It establishes that collection and addressing are correct and that the
  sampler replays identically, not that the sampler's distribution is right.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [6.27. Memory Management — CUDA Driver API Reference Manual 13.5 documentation](<https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)

## Related techniques

- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<../sampling/gpu-sampling-ids-only-readback.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)

<!-- END GENERATED REFERENCES -->
