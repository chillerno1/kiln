---
id: fast-fractional-k-trellis-viterbi-kernel
name: Fast dense fractional-K Viterbi kernel for trellis quantization
category: quant-calibration
secondary_categories:
  - low-level-gpu
summary: Rewrite ExLlamaV3's half-bit (K+0.5 bpw) Viterbi tile quantizer the way its dense integer-K
  kernels are built (threads own fixed state pairs, decoded values in registers, path costs in two
  alternating shared-memory buffers, ballot-packed traceback), cutting a K=1.5 matrix from 5.01 s to
  0.98 s on an RTX 3090 with bit-identical indices.
hardware:
  - RTX 3090 (sm_86)
  - RTX PRO 6000
  - any CUDA GPU with ~97 KB of dynamic shared memory per block
hardware_features:
  - shared memory (opt-in large dynamic smem)
  - warp ballot (__ballot_sync)
  - warp shuffle reductions
  - register-resident half2 codebook values
  - one block per SM at 1024 threads
model_features:
  - EXL3 / QTIP bitshift trellis with 16-bit state
  - 16x16 tiles (L = 256)
  - fractional rates K = 1.5 / 2.5 / 3.5
models:
  - DeepSeek-V4.1-Flash-1017
  - Nanbeige4.3-33B
bottleneck: memory bandwidth
related:
  - patch-exllamav3-quantizer-new-trellis
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - depth-and-down-proj-weighted-expert-bit-layout
  - integer-k-trellis-branchless-decode
  - multi-pod-layer-block-quantization
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "46,080 Gaussian tiles on a 3090 at 250 W: K=1.5 5.01 -> 0.98 s, K=2.5 2.44 -> 1.15 s; per
      DeepSeek expert L5 (1.5/1.5/2) 16.3 -> 5.0 s, L20 (2/2/2.5) 7.5 -> 5.9 s; full T16 quant ~50
      -> ~23 GPU-hours, ~$17 on one RTX PRO 6000"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "2.5 bpw EXL3 conversion of Nanbeige4.3-33B on a rented RTX PRO 6000; 17-tile check: indices
      and decoded values bit-identical to stock (MSE 0.08709); speed not recorded"
lineage:
  origin: Modelled on ExLlamaV3's own dense integer-K kernels (quantize_tiles_optimized.cuh) by
    turboderp; the fractional-rate rewrite is original to dsx (DSX Dev 3, 2026-10-21). MiaAI-Lab
    later published an independent faster bit-exact quantize_tiles kernel (exl3-fast-quant, Dec
    2026).
  credit:
    - turboderp (ExLlamaV3 quantizer and integer-K kernels)
    - Cornell RelaxML (QTIP trellis)
    - DSX Dev 3 (dsx)
    - MiaAI-Lab (independent later work)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/MiaAI-Lab/exl3-fast-quant.git
    - https://github.com/turboderp-org/exllamav3
    - https://x.com/MiaAI_lab/status/2128386084098711808
---

## What it does

EXL3 (ExLlamaV3's QTIP-style trellis) quantizes each 16x16 tile of a rotated weight matrix by running a Viterbi
search: 256 positions, a 16-bit trellis state, and at each position every state chooses its cheapest predecessor.
That is 65,536 states x 256 positions, about 17M state updates per tile, and a full DeepSeek V4.1 T16 quant runs
about 2B tiles. ExLlamaV3 has fast dense kernels for integer
K (whole bits per weight) and a generic kernel for fractional rates such as 1.5 and 2.5 bpw, where positions
alternate between K and K+1 new bits.

dsx's T16 v1 layout used K=1.5 for gate/up in layers 0-19, and there the generic kernel took 5.0 s per 46,080-tile
matrix against 1.4 s for integer K=2. One expert at 1.5/1.5/2 took 16.3 s against 7.5 s at 2/2/2.5, and the K=1.5
layers were about 70% of a full model quant. The rewrite applies the integer-K kernels' structure to the fractional
case and keeps the output bit-identical.

## How it works

The stock fractional kernel keeps path costs in global memory and writes a traceback history of one 16-bit in-node
index per out-node at the widest stride, 16 MB per tile, also to global memory. ncu showed it DRAM-bound (68% of
DRAM bandwidth, IPC 1.0). The rewrite (`quantize_tiles_frac_opt_kernel<KA, MASK, NT=1024>`, one 256-weight tile per
block, `__launch_bounds__(1024, 1)`) changes three things:

1. **Fixed state ownership, values in registers.** Each of the 1,024 threads owns the same 32,768 / NT = 32 state
   pairs (`state = 2*thread + 2*NT*m`) at every step, whatever that step's out-width. The decoded codebook values for
   those states (`decode_3inst_2<2>`, a `half2` per pair) are computed once before the loop and stay in 32 `half2`
   registers for all 256 positions.
2. **Costs in shared memory, two buffers.** With a rate of KA+0.5, positions alternate between KA and KA+1 new bits
   (MASK `0xaaaa`), so a step's node count alternates between `65536 >> KA` and `65536 >> (KA+1)`. One shared buffer
   per width: each step reads one and writes the other, so a step needs a single `__syncthreads()`. Dynamic shared
   memory is `256*2 + 32*4 + (65536 >> KA)*2 + (65536 >> (KA+1))*2` bytes, 98,944 bytes at KA=1, just under sm_86's
   99 KB per-block limit. A `static_assert` rejects masks whose widths do not alternate.
3. **Packed traceback.** Instead of a 16-bit predecessor index per out-node, each out-node stores only which of its
   `2^KOUT` branches won: KOUT bits, gathered across the warp with `__ballot_sync` and written by lane 0 as a `uint2`.
   That is a fixed 4 KB per position (`QTF_HIST_POS_WORDS = 1024` words) and 1 MB per tile instead of 16 MB.

The inner step, per owned pair and branch `c`:

```
state = 2*thread + 2*NT*(j + NP*c);  pred = state >> KIN
d   = values[j + NP*c] - w            # half2, two states at once
err = d*d + cost_in[pred]             # FIRST step: d*d, with H_INF where pred != the tail-biting pre_state
keep the lower err per half and its branch c (b0, b1)
```

The trellis is tail-biting: as in the stock kernel, a first forward pass over a rolled tile finds the start state,
then a second pass constrained to it produces the indices; history for the half of the first pass that is never
traced back is not written. The final argmin packs `(fp16 cost << 16) | rank`, where `rank` reproduces the stock
kernel's historical 512-thread reduction order with bit reversals, and reduces with `__shfl_xor_sync`. Same fp16
arithmetic plus the same tie order is what makes the indices bit-identical.

`patch_qtf_opt.py DST` copies the header into an exllamav3 v1.6.4 tree (after `make_mul16_exllamav3.sh`'s T16
codebook patch), adds instances for KA = 1, 2, 3 (1.5, 2.5, 3.5 bpw) and routes `quantize_tiles_frac` to them;
`EXL3_QTF_OPT=0` selects the stock kernel again.

## Why it fits the hardware and the model

The search is a dynamic program whose working set per tile (costs for 65,536 + 32,768 nodes in fp16, about 96 KB)
fits in one SM's shared memory on Ampere and later, so moving it out of DRAM turns a bandwidth-bound kernel into a
shared-memory-bound one: after the rewrite ncu shows 79% shared-memory utilization and IPC 2.5. Fixed state ownership
is what lets the codebook decode be hoisted out of the position loop; in the generic kernel the mapping of threads to
states changed with each step's width, so values were re-decoded. One block of 1,024 threads per SM leaves up to 64
registers per thread, enough for the 32 `half2` values plus the step's working set.

It only matters if you quantize at fractional rates. Integer-K plans (q4x, q38x, qfnx) use ExLlamaV3's existing dense
kernels and never hit this path.

## Results

| Measurement | Stock kernel | qt_frac_opt | Conditions |
|---|---:|---:|---|
| One matrix, K=1.5 | 5.01 s | 0.98 s | 46,080 Gaussian tiles, RTX 3090 at 250 W |
| One matrix, K=2.5 | 2.44 s | 1.15 s | same |
| Integer K=2 (reference, stock integer kernel) | 1.4 s | | same |
| DeepSeek expert, layer 5 (1.5/1.5/2) | 16.3 s | 5.0 s | gate+up+down, Hessians on GPU |
| DeepSeek expert, layer 20 (2/2/2.5) | 7.5 s | 5.9 s | same |
| Full T16 v1 quant | ~50 GPU-hours | ~23 GPU-hours | 40 x 384 experts, 3090 time |
| ncu | DRAM 68%, IPC 1.0 | shared memory 79%, IPC 2.5 | |

Changing the stock kernel's batch from 128 to 256 or 512 tiles gave the same indices in 5.2 / 4.7 s, so batching was
not the fix. Bit-identity was checked on Gaussian tiles and on the trellis, suh and svh of three real experts (L5 e24,
e32, L20 e0). A full T16 v1 quant then cost about $17 on one rented RTX PRO 6000 (100% busy at 500-520 W; two workers
saturate it, a third adds nothing). The nanbeige runner's 17-tile check at 2.5 bpw (seed 20261025) also came back
bit-identical in indices and decoded values.

## Tradeoffs and pitfalls

- Bit-identity depends on matching the stock kernel's fp16 arithmetic and its tie-breaking order exactly; the
  `rank` key reproduces the old 512-thread reduction order for that reason. Any change in either breaks golden-file
  tests (see [patch-exllamav3-quantizer-new-trellis](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)).
- KA=1 needs ~97 KB of dynamic shared memory per block: it fits sm_86 and later, not GPUs with a smaller opt-in limit.
- The kernel is specific to the patched T16 / mul1 path in exllamav3 v1.6.4 and to 16x16 tiles (`L == 256` is
  asserted); upstream refactors of `quantize_tiles_frac` need the patch re-applied by hand.
- After the rewrite the fractional kernel is no longer the dominant cost of a K=1.5 expert (16.3 -> 5.0 s); the rest
  of `quantize_exl3` (LDLQ, Hadamard, refits) becomes the next target.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [MiaAI-Lab/exl3-fast-quant](<https://github.com/MiaAI-Lab/exl3-fast-quant.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [Post by @MiaAI_lab](<https://x.com/MiaAI_lab/status/2128386084098711808>)

## Related techniques

- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Integer-bit trellis rates for branchless GPU decode](<../quant-weights/integer-k-trellis-branchless-decode.md>)
- [Multi-pod full-model quantization by layer blocks](<./multi-pod-layer-block-quantization.md>)

<!-- END GENERATED REFERENCES -->
