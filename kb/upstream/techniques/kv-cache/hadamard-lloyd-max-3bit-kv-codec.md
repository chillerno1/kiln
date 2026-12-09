---
id: hadamard-lloyd-max-3bit-kv-codec
name: "3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring"
category: kv-cache
secondary_categories:
  - numerics
  - attention-kernels
summary: Rotate each 128-dim K/V head vector with a random-sign Walsh-Hadamard transform so its
  entries are near-Gaussian, snap each entry to one of 8 fixed Lloyd-Max centroids with one
  norm-corrected BF16 scale (50 bytes per head per token), attend in the rotated domain, and keep
  the newest 2,048 tokens exact in a BF16 ring; 256K context of a dense 33B model then fits in 10.16
  GiB on one 32 GB GPU.
hardware:
  - RTX 5090 (sm_120, 32 GiB)
  - i7-13700 + 128 GiB DDR5-5200
hardware_features:
  - shared-memory butterfly Walsh-Hadamard (128 threads)
  - block reductions
  - warp-per-head decode attention
  - tensor-core / INT8 GQA attention variants
model_features:
  - GQA with 56 query / 8 KV heads (7 per group)
  - head_dim 128
  - RoPE
  - 52 layers
  - 256K context
models:
  - Nanbeige4.3-33B (dense Llama-style, GQA)
bottleneck: VRAM capacity
related:
  - int8-gqa-decode-attention
  - hadamard-q4-and-k8v4-kv-formats
  - kvarn-variance-normalized-kv
  - longest-common-token-prefix-reuse
  - prompt-boundary-checkpoints-exact-retry
  - hadamard-128-expert-rotation
  - exl3-qtip-trellis-quant
  - split-kv-flash-decoding
projects:
  - project: dsx
    status: default
    date: 2026-10-25
    result: 262,144-token KV in 10.15625 GiB (52 GiB in BF16); short-context PPL penalty ~9% without the
      BF16 ring, ~1.4% with it; default config PPL 11.1642 vs 11.1146 (+0.45%, with INT8 GQA
      attention, eb15cf1)
lineage:
  origin: The rotate-then-scalar-quantize idea is Google Research's TurboQuant (Zandieh, Daliri,
    Hadian, Mirrokni), which adds a 1-bit QJL residual stage that this codec omits. The
    implementation, centroid table, norm correction and BF16 recent ring are original to the dsx
    Nanbeige session (a Codex agent working for the project team); a full-precision recent window is
    also the approach KIVI takes.
  credit:
    - Amir Zandieh
    - Majid Daliri
    - Majid Hadian
    - Vahab Mirrokni (TurboQuant, Google Research)
    - Codex agent in the project's dsx Nanbeige session
    - Zirui Liu et al. (KIVI)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2402.02750
    - https://arxiv.org/abs/2504.19874
    - https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
---

## What it does

Nanbeige4.3-33B is a dense GQA model with 52 layers, 8 KV heads of 128 dims. BF16 KV for 256K tokens is
`262,144 x 52 x 8 x 128 x 2 (K,V) x 2 B = 52 GiB`, which cannot sit next to the weights on a 32 GB RTX 5090. The
dsx Nanbeige branch stores every K and V head vector older than the newest ~2,048 tokens at 3 bits per element:
48 bytes of packed codes plus a 2-byte BF16 norm, 50 bytes per head per token. That brings 256K capacity to
10.15625 GiB. The newest 2,048 keys and values stay exact in a BF16 ring, which recovers most of the quality the
3-bit codec loses at short context.

## How it works

**Encode (fused into RoPE, `nb_rope_q3`, one block of 128 threads per head and token).**

1. Apply RoPE to K (V gets no RoPE). Round to BF16.
2. Multiply element `j` by a pseudo-random sign `nb_sign(j) = (popc((j * 0x9e3779b9) ^ 0x3a2f91ab) & 1) ? -1 : 1`.
3. Run a 128-point Walsh-Hadamard transform in shared memory (`nb_hadamard`: 7 butterfly stages, `a[j] = (j & bit)
   ? y - x : x + y`, two `__syncthreads` per stage) and scale by `1/sqrt(128) = 0.08838834765`. This orthonormal
   random rotation spreads outlier channels so each coordinate is close to Gaussian.
4. Write the rotated BF16 vector into the recent ring at slot `p % 2592`.
5. Compute the RMS `n = sqrt(sum(x^2) / 128)` and code each `x / n` to the nearest of 8 Lloyd-Max centroids for a
   unit Gaussian: `+-0.2450942, +-0.7560053, +-1.3439093, +-2.1519457`, with thresholds `+-0.50054975, +-1.0499573,
   +-1.7479275`.
6. Norm correction: rescale the stored norm by `sqrt(128 / sum(c_i^2))`, so the reconstructed vector has the same
   L2 norm as the input (quantization otherwise shrinks or grows it).
7. Pack: 16 threads each pack 8 three-bit codes into 3 bytes, giving 48 bytes after the 2-byte BF16 norm.

The query is rotated by the same signs and Hadamard (step 2-3 on Q, all 56 heads), so `<Hq, Hk> = <q, k>` and
scores are computed directly in the rotated domain. The attention output is a mix of rotated values and is
un-rotated once per head (`nb_unrotate`).

**Decode (`nb_attn_q3`).** One warp per query head, 4 elements per lane, split into partitions of `part_size`
tokens (8K-32K, `DSX_NB_PART_SIZE`) merged later. For each position `p` the kernel decides
`recent = p >= floor((pos + t) / 32) * 32 - 2048`. Recent positions read BF16 from the ring; older ones decode
`nb_load_q3`: three bytes give 8 codes, `centroid(code) * norm`. An online softmax accumulates K-scores and V.
Faster variants followed: tensor-core prefill, INT8 QK, INT8 PV and a GQA-shared version (the default after
`eb15cf1` uses `DSX_NB_GQA_I8PV=1`).

**The BF16 ring.** 2,592 slots per KV head: 2,048 recent tokens plus a 512-token prefill-batch guard. Out of the
guard, 32 slots are reserved for the 32-token cutoff alignment (the cutoff advances in steps of 32 so whole tiles
switch format together) and 8 for speculation, so a GPU-only rewind is safe up to `2592 - 2048 - 32 - 8 = 504`
tokens (`safe_rewind` in `nanbeige.rs` ~1440).
Cost: about 2,592 x 8 heads x 128 x 2 (K,V) x 2 B = 10.6 MB per layer.

**Prefix reuse.** Follow-up requests reuse the longest common token prefix. Short rewinds reuse the GPU cache; a
longer rewind cannot, because the ring has already overwritten the older BF16 rows, so the worker restores a
pinned-RAM snapshot of the BF16 recent window. Exact prompt retries also restore the saved logits.

## Why it fits the hardware and the model

The codec is data-oblivious: no calibration, fixed centroids, one scale per vector, which keeps encode cheap
enough to fuse into RoPE. A 128-dim head is exactly one Hadamard block and one 128-thread CUDA block. Decode at
256K is bound by KV reads, and 3.125 bits per element (with the norm) is 5.1x fewer bytes than BF16. The BF16 ring
exists because most attention mass at short context sits on recent tokens; quantizing those costs the most quality
and saves the least memory.

## Results

| Measurement (RTX 5090, Nanbeige4.3-33B) | Result |
|---|---|
| KV allocation for 262,144 tokens | 10.15625 GiB (BF16 would be 52 GiB); full capacity fits with ~1.2 GB free in the CLI quality run |
| Short-context perplexity, 3-bit KV without BF16 ring (WikiText-2 4,096-token prefix, last 128 tokens scored) | about +9% vs BF16 KV |
| Same, with the 2,048-token BF16 ring | about +1.4% |
| Default config after `eb15cf1` (4.0 bpw decoder, 3-bit KV, INT8 GQA PV attention, 4-bit head) | PPL 11.1642 vs 11.1146 with the previous attention path (+0.45%) |
| Needle retrieval | 262,016-token needle passed (NVFP4 weights build) |

The quality checks are 128-token precision fixtures, not task benchmarks; populated long-context task quality was
left untested.

## Tradeoffs and pitfalls

- 3 bits alone cost ~9% perplexity at short context. Do not ship it without a full-precision recent window.
- The ring size couples to the maximum prefill batch: it had to grow 2,560 -> 2,592 for the prefill guard plus
  alignment plus speculation slots. Batches of 1,024+ tokens push keys out of the ring before they are attended,
  so `72b1fb1` added a bounded fallback that reads canonical 3-bit KV for keys that have left the ring.
- Unaligned prefill boundaries needed guarding, and snapshot copies must use the exact GPU payload size, not the
  host allocation's padded size (`f920faf`).
- An early version forced a full re-prefill (`lcp = 0`) whenever a 3-bit rewind went back more than one token,
  because the ring no longer held the BF16 rows; the pinned-RAM snapshot of the window replaced that.
- This is not the full TurboQuant: it omits the 1-bit QJL residual that makes TurboQuant's inner products
  unbiased (the code says so in a comment), so q.k scores against quantized keys carry a small bias that the
  norm correction only partly offsets.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](<https://arxiv.org/abs/2402.02750>)
- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](<https://arxiv.org/abs/2504.19874>)
- [TurboQuant: Redefining AI efficiency with extreme compression](<https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/>)

## Related techniques

- [INT8 QK and PV GQA decode attention](<../attention-kernels/int8-gqa-decode-attention.md>)
- [Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)](<./hadamard-q4-and-k8v4-kv-formats.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)

<!-- END GENERATED REFERENCES -->
