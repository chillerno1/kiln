---
id: integer-k-trellis-branchless-decode
name: Integer-bit trellis rates for branchless GPU decode
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: Restrict EXL3/QTIP trellis bit widths to whole bits per weight (k2 even) so the GPU decoder
  unpacks each 4-weight group with one or two 32-bit funnel shifts instead of the 64-bit,
  variable-span path that half-integer rates need, and extend the fast path down to 4-bit codes.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
hardware_features:
  - __funnelshift_r (SHF)
  - dp4a
  - hfma2
  - mma.sync m16n8k16 FP16
model_features:
  - MoE routed experts (256 per layer)
  - per-tensor trellis bit plans
models:
  - Qwen4-35B-A3B
bottleneck: compute
related:
  - exl3-qtip-trellis-quant
  - funnelshift-trellis-state-extract
  - exl3-trellis-mma-decode-gemv
  - fast-fractional-k-trellis-viterbi-kernel
  - rco-riemannian-bit-allocation-teacher-kl
  - compile-time-shape-specialization
  - hadamard-in-register-gemv-input
  - patch-exllamav3-quantizer-new-trellis
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: "qwen4-best.q4x (5.20 bpw, 100% integer K): all-6 KL 0.14785, top-1 91.56% vs BF16 teacher,
      24.51 GB on 2x RTX 3090; k2 = 8 MMA dispatch added in 87423ef (v0.1.4)"
lineage:
  origin: "The trellis format is ExLlamaV3's EXL3 (turboderp), itself built on QTIP (Tseng et al.).
    Restricting plans to integer K and specializing the decoder per K is original to q4x: the plan
    comments in quantize_trellis.py and quant/PARETO_REPORT.md state the reason and cite no outside
    source."
  credit:
    - turboderp (ExLlamaV3)
    - Albert Tseng et al. (QTIP, Cornell RelaxML)
    - q4x agent team (the project team)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip.git
    - https://github.com/turboderp-org/exllamav3
---

## What it does

EXL3 (ExLlamaV3's trellis format, derived from QTIP) stores each weight as K new bits appended to a 16-bit
shift-register state. The rate is given as `k2 = 2K`, so even `k2` means a whole number of bits per weight (k2 = 8,
10, 12 for 4, 5, 6 bpw) and odd `k2` means a half-integer rate (k2 = 9, 11 for 4.5 and 5.5 bpw). Upstream supports
both. Half-integer rates make the bit window for a group of weights straddle a variable number of 32-bit words, so the
decoder needs a 64-bit merge, a variable shift and a modulo on every group (exllamav3's `dq8_half`).

q4x, the Qwen4-35B-A3B engine for two RTX 3090s, chose to quantize only at integer K. Every bit plan it ships
(`trellis_backhalf_int5.2`, `trellis_backhalf_int4.7`, uniform 5.0 and 6.0) and the RCO bit-allocation search space use
whole bits, and the CUDA decoder gets a separate, lean code path per K. Bit allocation becomes coarser (1 bpw steps per
tensor), and in exchange the inner decode loop of every trellis GEMV and MMA kernel never touches 64-bit arithmetic.

## How it works

A 16x16 EXL3 tile holds 256 weights in `16 * k2` 16-bit words, read as `4 * k2` little-endian 32-bit words. Weight t's
16-bit state is the 16 bits that end at bit `(t + 1) * K` of the tile's circular bit stream; the codebook (q4x uses
`mul1`, multiplier `0x83DCD12D`, an Irwin-Hall(4) Gaussian produced by one IMUL, one `dp4a(x, 0x01010101, 0x6400)`
and one `hfma2`) turns each state into an FP16 weight. `exl3_dq8<K2, CB>` decodes 8 consecutive weights per call. With
K known at compile time it picks one of four paths:

| k2 (bpw) | Bits that cover a 4-weight group | Unpack per 4 weights |
|---|---|---|
| 8 (4.0) | all 8 weights fit exactly in 32 bits | one 32-bit word gives 5 states by plain shifts, one `__funnelshift_r(b, a, 20)` gives the other 3 |
| 4, 6, 10 (2, 3, 5) | `3K + 16 <= 31` bits | one `__funnelshift_r` of two adjacent words, then `v >> K`, `v >> 2K`, `v >> 3K` |
| 12 (6.0) | 34 bits | two funnel shifts; the second is a select (`s2 < 32 - 3K ? funnelshift : a >> ...`), not a branch |
| 9, 11 (half-integer) | span up to 33 bits, position depends on t | 64-bit `((a << 32) | b) >> s`, computed word indices with `% NWORDS` |

On the integer paths the word index wraps with a conditional subtract (`if (i0 >= NWORDS) i0 -= NWORDS`) instead of
the `%40` / `%48` modulo the half-integer path needs, and every shift amount is a compile-time function of the group
offset. The kernels dispatch on k2 at launch (`if (k2 == 4) ... else if (k2 == 12)`), so each specialization compiles
to straight-line SHF/IMAD/dp4a/HFMA2 code with no 64-bit registers. The half-integer path is still compiled for
parity with exllamav3 files but no q4x plan uses it.

The bit plans are per (layer, projection) pairs of K. The shipped one is:

```
trellis_backhalf_int5.2:  gate_up K = 5 (all 40 layers)
                          down    K = 5 (layers 0-15), K = 6 (layers 16-39)
```

`trellis_backhalf_int4.7` drops gate_up to K = 4 in layers 0-23 (following Unsloth UD-Q4_K_XL's layer sensitivity
map). The k2 = 8 (K = 4) variant of the trellis MMA kernels was added in q4x v0.1.4 so these lower-rate plans run on
the same fast path as 5 and 6 bpw.

## Why it fits the hardware and the model

On sm_86 the decode of trellis-coded experts, not DRAM, sets the speed of a batch-1 or small-M expert GEMV: each
weight costs a window cut, an IMAD and a dp4a/hfma2 at 64 lanes per clock per SM, and the budget at memory speed is
only about two ops per weight (see the decode cost model in dsx's `docs/t16.md`). A 64-bit shift is two or three SHF
instructions plus extra registers, and the variable word index adds IMAD and compare work, so removing them from the
hot loop is worth more than the finer bit allocation half-integer rates give. Qwen4-35B-A3B's 40 layers x 256 experts
x 2 projections make per-tensor allocation the lever that matters; 1 bpw granularity per tensor still lets the plan
put 6 bits only where down_proj is most sensitive.

The trick does not pay when decode is already memory-bound (large K on a slow link, CPU paths limited by RAM) or when
the quality target falls between two integer rates and a whole-bit step costs too many bytes.

## Results

All numbers are q4x on 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4), scored against an exact BF16 teacher fixture
of 6 sequences / 7,418 positions (`quant/PARETO_REPORT.md`):

| Plan | Expert bpw | VRAM | All-6 KL | All-6 top-1 | Prose+long KL |
|---|---:|---:|---:|---:|---:|
| `trellis_backhalf_int5.2` (shipped as `qwen4-best.q4x`) | 5.20 | 24.51 GB | 0.14785 | 91.56% | 0.01941 |
| `trellis_5.0` (uniform) | 5.00 | 23.69 GB | 0.15704 | 91.35% | 0.02017 |
| `trellis_backhalf_int4.7` | 4.80 | 22.87 GB | 0.16623 | 90.63% | 0.02327 |

(The plan's code comment computes 4.667 bpw for int4.7; the report's table lists 4.80.) The report gives no separate
speed number for the integer-only restriction; it is a precondition for the lean MMA kernels. Decoder parity on the
shipped file: layer 0 expert 0 at k2 = 10 reconstructs with rel_l2 0.04034 and layer 39 expert 255 at k2 = 12 with
0.01954 against the BF16 weights, matvec difference <= 2e-6, and `trellis-test` passed 15/15 against exllamav3. The
quant-lab agent also reported that integer-K plans quantize about 2x faster (about 30 minutes for the int5.2 plan at
21-45 s per layer on one or two GPUs); that speed-up was stated, not benchmarked against a fractional plan.

## Tradeoffs and pitfalls

- **Granularity.** One bpw steps per tensor; int4.7 vs int5.2 is a 1.64 GB step with a KL change of 0.018.
- **exllamav3 takes K as an int.** Passing `5.0` instead of `5` to `exllamav3_ext` fails; the agents also had to add
  template instantiations to exllamav3 for the 4.5/5.5 bpw experiments.
- **33-bit spans at k2 = 11.** A first port of `exl3_dq8` truncated the half-integer span to 32 bits and corrupted
  weights; the half-integer path must use the 64-bit merge. This is one more reason to keep production plans integer.
- **Static shared memory blow-up.** Templating the GEMV over MT = 1/8/16 with per-instance static buffers exceeded the
  48 KB static limit (0x10e00 > 0xc000); the fix was one outer shared buffer passed by pointer.
- The 6-bit path still has a data-dependent select per group, so it is slightly heavier than 4 and 5 bits.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)

## Related techniques

- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Trellis state extraction with one 32-bit funnel shift](<./funnelshift-trellis-state-extract.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [Fast dense fractional-K Viterbi kernel for trellis quantization](<../quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md>)
- [RCO Riemannian constrained bit allocation on teacher KL](<../quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md>)
- [Compile-time specialization of launch shapes and kernel variants](<../low-level-gpu/compile-time-shape-specialization.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<./patch-exllamav3-quantizer-new-trellis.md>)

<!-- END GENERATED REFERENCES -->
