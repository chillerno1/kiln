---
id: nvfp4-e2m1-bf16-shift-mask-decode
name: Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - numerics
  - moe
summary: Permute NVFP4 codes offline so each 32-bit word decodes into four bf16x2 registers with a
  few LOP3/SHF/IMAD.SHL ops, landing E2M1 bits directly in BF16 bit positions as value x 2^-126 and
  folding that factor and the global scale into the scale decode and FP32 epilogue; needed on GPUs
  without a hardware FP4 convert.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90a)
  - RTX 3090 (sm_86)
hardware_features:
  - LOP3
  - SHF funnel shift
  - PRMT
  - IMAD.SHL on the FMA-heavy pipe
  - HMUL2.BF16_V2
  - wgmma RS operand path
  - mma.sync m16n8k16 A fragments
model_features:
  - NVFP4 routed experts (E2M1 + E4M3 scale per 16 + per-expert FP32 global scale)
  - W4A16 MoE at small token counts
  - NVFP4 KV cache
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
  - Qwen4-35B-A3B
bottleneck: compute
related:
  - fp4-bf16-converter-census
  - fp4-scale-reencode-exponent-fold
  - nvfp4-expert-scale-handling
  - smem-lut-fp4-decode
  - byte-permute-register-lut-decode
  - magic-number-byte-perm-dequant
  - e2m1-to-e4m3-exact-upconvert
  - k-permuted-nvfp4-scale-layout-wgmma
  - mixed-input-rs-wgmma-mainloop
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - nvfp4-qat-matched-kv-cache
  - nvfp4-entropy-no-repack-lever
  - native-fp4-block-scaled-mma
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "v15: 15 -> 12 instructions per 8 weights, static loop 19.56 -> 16.56 instr/HMMA, full MoE
      call +1.005% geomean; grouped 16K tokens 450 -> 545 TF from v11; DQ7 fastest of nine bit-exact
      decoders on H200"
  - project: q4x
    status: default
    date: 2026-12-04
    result: qsa_attn_prefill_mma 150.7 -> 36.0 ms on 4K prefill, 2x RTX 3090 (together with
      warp-coalesced uint32 loads)
  - project: muse-kernel
    status: default
    date: 2026-11-04
    result: smallt XOR-format stack full12 1.003774/1.003570, fresh 1.004635/1.006239, Quick 1.0091; rw
      single-word XOR decoder (6 ALU + 2 IMAD, -512 LOP3 per WGS core) primary 1.003155, held-out
      1.002603, six-group 1.002923
lineage:
  origin: "Mixed: the 0x81C081C0 bit-placement encoding and the v15 rotate/0x1084 codec are original
    to the project's Muse team (Dev 4, analyst4); the DQ7 SASS shape matches vjeux's and alygg77's
    public Open Kernel Challenge decoders; the 8-op variant comes from lee101's fp4_dequant_survey;
    the GF(2) IMAD.SHL re-layout from bobrenjc93; the same shift/mask idea appears independently in
    triton_kernels and vLLM Marlin."
  credit:
    - the project's Muse team (Dev 4, analyst4, hj lanes)
    - vjeux (Christopher Chedeau)
    - alygg77
    - lee101
    - bobrenjc93
    - ZhimaoL
    - ScrashOff
    - IST-DASLab / vLLM Marlin
    - Dao-AILab QuACK
    - NVIDIA CUTLASS
    - triton-lang
    - HanGuo97 FLUTE
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2509.01229
    - https://bobrenjc93.github.io/explanations/okc-kernels/
    - https://github.com/Dao-AILab/quack/blob/main/quack/blockscaled/nvfp4_utils.py
    - https://github.com/HanGuo97/flute/blob/main/flute/csrc/packbits_utils.hpp
    - https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/numeric_conversion.h
    - https://github.com/ZhimaoL/sglang.git
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/bobrenjc93/explanations/commit/e4850a46
    - https://github.com/lee101/openkernels
    - https://github.com/microsoft/BitBLAS
    - https://github.com/triton-lang/triton
    - https://github.com/vjeux/okc-2026
    - https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h
---

## What it does

A W4A16 kernel on Hopper or Ampere has to turn each 4-bit E2M1 weight into a BF16 (or FP16) operand before the tensor-core MMA, because those GPUs have no FP4 tensor cores and no FP4 convert instruction (ptxas 13.4 rejects the e2m1 and bf16-from-e4m3 `cvt` forms for sm_90a; only `cvt.rn.f16x2.e4m3x2` exists, and the one-instruction `cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2` is sm_100 only). In a MoE layer at small token counts each decoded weight feeds only one or a few token tiles, so the decode runs once per weight byte streamed from HBM. At H200 bandwidth the integer pipe then becomes the limit: the Muse team's budget was about 15.6 ALU warp-instructions per 16x16 tile at 4.3 TB/s, and profiles showed decode at 72-80% of issue.

The technique stores the codes in a lossless, offline-permuted bit layout so that a few shifts and masks of one 32-bit word put every E2M1 bit directly at its BF16 bit position. No lookup table is used. The result is the weight value times 2^-126, which the per-block scale multiply and the FP32 epilogue absorb, so no per-weight fixup remains. The best layouts reach about 8-9 integer operations plus 4 HMUL2 per 8 weights, against 15-31 for the public converters.

## How it works

### The bit-placement identity

An E2M1 code is (s, e1, e0, m). Place m at BF16 bit 6 (top mantissa bit), e0 and e1 at bits 7 and 8 (the two low exponent bits), and s at bit 15. The 16-bit pattern then reads as a BF16 whose exponent field is e (0..3) and whose value is exactly e2m1 x 2^-126:

- code 0b001 (0.5) becomes BF16 subnormal 0x0040 = 0.5 x 2^-126;
- code 0b010 (1.0) becomes exponent field 1, which is 2^-126;
- and so on up to 6.0 x 2^-126. Signed zero stays signed zero.

One 32-bit register holds two BF16 halves, so the mask covering both halves is **M = 0x81C081C0** (bits 15, 8, 7, 6 of each half). If the eight nibbles of a 32-bit weight word are permuted offline so that four shifted or rotated copies of the word, each ANDed with M, yield the four bf16x2 A-fragment registers of one lane's k16 step, the decode is four masks and three shifts.

### The decoder variants

| Variant | Ops per 32-bit word (8 weights) | Who |
|---|---|---|
| CUTLASS generic `NumericArrayConverter` (PRMT LUT) | 27 SASS + 4 HMUL2 (~31) | NVIDIA |
| TRT-LLM MXFP4 PRMT LUT | 29 | NVIDIA |
| Triton compiler `Fp4ToFp` | ~21-25 | triton-lang |
| Marlin NVFP4, triton_kernels Hopper value path | 19 | IST-DASLab / vLLM, triton-lang |
| QuACK `decode_e2m1x8_to_bf16x8` (2-PRMT hi/lo LUT on x & 0x77777777) | 15 + 4 | Dao-AILab |
| v11: `(q & M)`, `((q<<3) & M)`, `((q<<6) & M)`, one 3-shift term | 11 int + 4 HMUL2 = 15 | Muse Dev 4 |
| v15: masked rotations plus one IMAD by 0x1084 realizing the needed bit permutation | 8 int + 4 HMUL2 = 12 | Muse analyst4 + Dev 4 |
| lee101 8-op: `a0=q&M; a1=rotl(q,10)&M; a2=rotl(q,13)&M; a3=((q&0x001B001B)*0x1084)&M` | 7 ALU + 1 IMAD + 4 HMUL2 | lee101 |
| **DQ7**: `r0=q&M; r1=(q*16)&M; r2=rotl(q,10)&M; r3=((q*64)&0x80C080C0) \| (rotl(q,14)&0x01000100)` | 5 LOP3 + 2 SHF + 2 IMAD.SHL + 4 HMUL2 | vjeux, alygg77; hj default |
| GF(2) re-layout: `o0=(q<<2)&M; o1=(q^rotr4)&M; o2=(q^rotr6)&M; o3=((q<<2)^(q<<6))&M`, shifts written as `q*4u`, `q*64u` | 4 LOP3 + 1 SHF + 3 IMAD.SHL | bobrenjc93 |
| Sign-fold floor (search): `mag=(q<<k)&0x01C001C0`, signs XORed into a per-row (s,s) scale | 6 LOP3 + 1 SHR + 4 IMAD.SHL + 4 HMUL2 | Muse search, planned |

DQ7 as it compiles on sm_90a (from `research/fp4-decode-1101.md`):

```
LOP3.LUT  r0, q, 0x81c081c0, RZ, 0xc0      ; r0 = q & M            ALU
IMAD.SHL  t1, q, 0x10, RZ                   ; q << 4 as a multiply  FMA-heavy
LOP3.LUT  r1, t1, 0x81c081c0, RZ, 0xc0      ;                        ALU
SHF.L.W   t2, q, 0xa, q                     ; rotl(q, 10)            ALU
LOP3.LUT  r2, t2, 0x81c081c0, RZ, 0xc0      ;                        ALU
IMAD.SHL  t3, q, 0x40, RZ                   ; q << 6                 FMA-heavy
SHF.L.W   t4, q, 0xe, q                     ; rotl(q, 14)            ALU
LOP3.LUT  t5, t4, 0x1000100, RZ, 0xc0       ; the two e1 bits of r3  ALU
LOP3.LUT  r3, t5, 0x80c080c0, t3, 0xf8      ; r3 = t5 | (t3 & mask)  ALU
HMUL2.BF16_V2 a_i, r_i, sgp.H0_H0 / .H1_H1  ; x 4, block scale       FMA-heavy
per 4 words: PRMT sgp, sw, 0x4140/0x4342    ; two e4m3 scale bytes into two halves
per 4 words: IMAD sgp, sgp, k16c, 0x5c005c00; (byte<<4) + (184<<7) = bf16(scale x 2^64)
```

Per 8 weights that is 13.5 instructions: 7.25 on the ALU pipe (5 LOP3, 2 SHF, 0.25 PRMT) and 6.25 on the FMA-heavy pipe (2.25 IMAD, 4 HMUL2). An exhaustive layout search showed 5 LOP3 per word is the floor for this mask family, and DQ7 meets it.

### Scale decode and where the 2^126 goes

The E4M3 block scale is also converted with integer ops. Shifting the byte left by 4 puts its 4 exponent and 3 mantissa bits into the BF16 exponent and mantissa fields; adding a constant re-biases the exponent:

- `bf16 = byte*16 + 0x7780` gives bf16(scale x 2^119). Times e2m1 x 2^-126 the product is e2m1 x scale x 2^-7, and the epilogue alpha carries global_scale x 128 (Muse w4a16 Step D, moe_w4a16 v11/v15).
- `bf16 = (byte<<4) + 0x5c00` gives bf16(scale x 2^64). The product is e2m1 x scale x 2^-62, and the epilogue applies 2^62 times the per-expert global scale in FP32 (`gsc = p.gsA[ce] * TWO62`, hj DQ7).
- A PRMT places the two scale bytes of rows g and g+8 into the two halves first. The IMAD uses an opaque register holding 16 (`k16c`) so ptxas keeps it on the IMAD pipe instead of turning it into a shift.
- With a 5-bit scale-index codec, `(idx+base)*16 + 0x7780 = idx*16 + (0x7780 + 16*base)`: same IMAD, different constant.

One HMUL2 per bf16x2 pair then applies the scale and the exponent correction together. Marlin and triton_kernels pay 4 extra HMUL2 per 8 values for the 2^126 fixup instead, though Marlin removes it differently by re-encoding scales offline as S0E5M3 ([fp4-scale-reencode-exponent-fold](../quant-weights/fp4-scale-reencode-exponent-fold.md)).

### Pipe balance on sm_90

The integer ALU pipe (LOP3, PRMT, SHF) and the FMA-heavy pipe (IMAD, HMUL2, HFMA2) issue independently, so the trick of writing a shift as a multiply (`q*16`, `q*64`, emitted as IMAD.SHL) moves work off a saturated ALU pipe. The limit is that on sm_90 IMAD, HMUL2.BF16 and HFMA2.BF16 each take 2 cycles on the same 16-lane FMA-heavy pipe (IMAD.WIDE takes 4), the same width as the ALU. Measured H100 rates: LOP3/PRMT/SHF 2.18 clk/op, HFMA2/HMUL2 2.36, FFMA 1.12. ptxas also splits `mul.bf16x2` into HMUL2.BF16_V2 and `HFMA2.MMA.BF16_V2 -RZ` to balance two pipes. Moving a shift to IMAD helps only while the FMA-heavy pipe has slack; in DQ7 it was already 58% busy.

### FP16-domain and KV-cache variants

- **E2M1 to FP16 by placement (ScrashOff):** `s<<15 | e1e0m<<9` reads as value x 2^-14 (code 1 lands exactly on FP16 subnormal 2^-15), and the E4M3 scale multiply in FP16 is exact. The intermediate needs a per-expert power of two to stay in FP16 range.
- **E2M1 to FP16 by construction (q4x, NVFP4 KV cache):** `m = c & 7; mag = m > 1 ? 0x3800 + (m << 9) : m * 0x3800; bits = mag | ((c & 8) << 12)`, then `__hmul2` by the decoded FP8 block-16 scale, with each warp loading uint32 words of 8 nibbles coalesced. This replaced a constant-memory lookup ("ZERO constant-cache serialization" in the source comment).
- **E4M3 to FP16 on the integer pipes (lee101):** after a `__byte_perm` spread, `((t & 0x7F007F00) >> 1) | (t & 0x80008000)` lands E4M3 bits in FP16 position with a 2^8 exponent-bias offset, folded into the final scale.
- **pie's W4 MoE (`moe_w4.cuh`)** reportedly places nibble pairs with two bit ops and finishes with one `fma.rn.bf16x2` that applies scale and bias correction together. Unmeasured for us.

### Integration into QuACK (prefill)

Muse Dev D ported the encoding as a QuACK `DecodeFormat` subclass for the prefill layer: QuACK's repack plus the offline nibble permutation, scales left in QuACK's stock E4M3 strip and converted in-kernel by PRMT + IMAD (exact for positive normal E4M3), epilogue alpha 128, and `prepare()` falling back to stock NVFP4 if any scale is not positive-normal. The encoding keeps the exponent field at 3 or below, so it can never produce NaN or Inf.

## Why it fits the hardware and the model

The trick pays where three things hold: the GPU has no FP4 convert or FP4 MMA (sm_80/86/90), the kernel feeds BF16 or FP16 MMAs (so a conversion happens at all), and each decoded weight is used by few tokens (small-T MoE decode, verify), so decode cost per byte competes with HBM streaming. The Muse Spark model's 816B-A42B NVFP4 experts on an H200 are the extreme case.

It does not pay with native FP8 wgmma: Muse's attention path consumed FP8 directly, so integer FP8 decode had nothing to remove (0.680x). On Blackwell the block-scaled MMA or the sm_100 `cvt` replaces it ([native-fp4-block-scaled-mma](../quant-weights/native-fp4-block-scaled-mma.md)). At large token counts the decode amortizes over many N columns and stops mattering (v11 lifted 16K tokens but not T=753).

## Results

| Project / variant | Conditions | Result |
|---|---|---|
| Muse w4a16 Step D (v11, `permute_fragment_words`) | H200, grouped W13 GEMM, 32 experts | 16K tokens 450 -> 545 TF; T=753 unchanged (decode was not the per-tile cost; see wgmma pitfall below); error 1.66e-3 |
| Muse moe_w4a16 v15 (rotate/0x1084, commit [revision omitted]) | H200, MoE W4A16 board | 15 -> 12 instr per 8 weights; static loop 19.56 -> 16.56 instr/HMMA; full call +1.005% geomean (T16 +4.6%, T128 -0.75%, T256 -2.0%) |
| Muse prefill v32b (QuACK DecodeFormat) vs v28c | H200, prefill_layer turn 1 | sliding 589.1 -> 567.7 us, full 1002.6 -> 983.1 us, about +1.0% board; ncu W13 139.8 -> 123.8 us, W2 84.7 -> 75.0 us; instr per HGMMA-warp 39 -> 32.4 |
| Muse prefill v33 (Dev B's "8bdf" placement) | same | +1.2% / +0.7% more at turn 1 |
| hj DQ7 vs eight other bit-exact decoders | H200, MoE consumer replica, ncu | DQ7 fastest; both rotates as IMAD.WIDE -16%, one -14%; scale as HFMA2 -3%; PRMT register LUT -36%; FLUTE smem LUT -38% to -51% |
| hj scale encodings and LUTs (traps 9, 18) | H200, MoE board | expert scale encodings below six bits (adaptive and fixed five-bit WGS headers) .989-.997; a combined scale + FP4-pair LUT in the T16 reader 0.44 |
| hj DQ7 headroom | H200 | consumer loop alone 5.4 TB/s vs 3.3-3.4 TB/s in the real kernel; lowering SM clock 23% lengthens the kernel only 16-19%. Decode is worth at most +0.5-0.9% on the MoE board (trap 9) |
| lee101 8-op vs 11-op | H200, OKC MoE | -3 instr/word, board 1.876 -> 1.975 |
| ZhimaoL "DQ3" (8 ops vs 11) | H200, OKC | -5% to -8% time; expected well under 1% against Muse's 9-op layout, so kept low priority |
| bobrenjc93 GF(2) re-layout | H200, OKC decode_layer | +1.8% on the MoE board (integer pipe at 72% of issue in his profile); Muse's own 6 int + 2 FMA layout round-trips 2,000 random words bit-identically, expected <= +0.3% for Muse; an earlier lead lost on WGS (-0.3%/-0.6%) |
| IMAD.WIDE rotations (dqbench.cu) | H200 microbench | exact but 19% slower: 5.28 vs 6.54 words/SM/clk (invariant 11) |
| Integer FP8 decode (muse-attention) | H200, batch-1 full attention | 0.680x; Muse's path was FP8 wgmma, so no conversion existed to save. lee101's FP16 PV path did gain: removing the V convert saved 13 us at verify b16 |
| ScrashOff FP16 placement in a Triton grouped GEMM | H200 | correct and more accurate than Marlin, but the kernel was 4-10x slower |
| q4x NVFP4 KV decode (`e2m1_to_f16_bits`) | 2x RTX 3090, Qwen4-35B-A3B, 4K prefill | `qsa_attn_prefill_mma` 150.7 -> 36.0 ms, together with warp-coalesced uint32 loads in the same change |

**Decode-layer lesson (Nov 2-4, 2026): balance the pipes, not the op count.** On the H200 decode layer every decoder change was decided by how the work splits between the ALU and FMA pipes. The bytes lane's exact-cover search found a 31-op rank-128 BREV-XOR decoder (1 PRMT, 13 SHF/mask-XOR; M256 native 136 fewer instructions), and it lost 1.165% at M256 against the incumbent 28 ALU + 4 IMAD per four words. Repacking WGS words so two shifts go to IMAD (6 ALU + 3 IMAD instead of 7 + 1) cut the math-pipe throttle from 13.17% to 11.78% but raised instructions from 95.2M to 100.2M and lost .9967/.9943 at M128/M256. The kept versions move exactly two of eight operations to the FMA pipe.

## Tradeoffs and pitfalls

- **Subnormals must survive.** The 0.5 code decodes to a BF16 subnormal. BF16 HMUL2 does not flush subnormals, which is why the identity works; test every code against every normal E4M3 scale (hj tested all 16 codes x 8 fragment slots x every normal E4M3, including -0).
- **Zero and subnormal scales.** Rewrite an all-zero-scale block as +0 codes with the smallest normal scale (exact). Subnormal scales fall back to dequant + `grouped_mm`. The QuACK port checks every scale is positive-normal at `prepare()` and otherwise uses the stock path.
- **Scale strip layout.** Muse v32 with a BF16 scale strip produced NaN/Inf because the strip layout was misassumed; v32b kept QuACK's E4M3 strip and converted in-kernel.
- **ptxas may undo IMAD.SHL.** Check the SASS: a multiply by a literal power of two can become SHF again. Hold the multiplier in an opaque register when it must stay on IMAD.
- **Measure the integer-pipe share first.** Moving work to IMAD is worth it only if the ALU pipe is the binding one (bobrenjc93's rule of thumb: >= ~60% of issue). On sm_90 IMAD.WIDE costs 4 cycles, so rotates as IMAD.WIDE lost 14-19% everywhere.
- **Moving ALU ops onto IMAD can make the FMA pipe the bottleneck.** Dev B's ALU -> FMA rebalance on bundle3 (Oct 26)
  repacked the codes so pairs 1-2 became left shifts written as multiplies and pair 3 one low and one high multiply:
  ALU per tile 8.44 -> 6.56 (-22%, priced as the ALU pipe going from 52% to ~40% busy), FMA 5.94 -> 8.94, +1.1 total.
  It was slower at every load against bundle3 (fast-moe-3f4f45698643, 22/22 correct): bs1 x0.924, bs8 x0.905, bs16
  x0.912, bs32 x0.797, bs128 x0.764, bs256 x0.713. The FMA pipe already carries the 4 HMUL2 per tile, and IMAD
  (especially IMAD.HI) issues at a lower rate than the ALU ops it replaced, so the loss grew with tiles in flight per SM.
- **Applying the scale in FP32 costs more than the HMUL2s it removes.** It drops 4 HMUL2 per tile but adds 4 FFMA per
  8 tokens, because each lane covers two rows with different scales: +4 instructions per tile at N = 16 and +12 at
  N = 32, about 17 per tile for decode plus scale against a kill line of 9 (killed on paper, ledger 5679b3f).
- **Where the issue slots go at bs256.** ncu on bundle2's GEMM1 (same hot loop as bundle3): issue at 60% of peak with
  4.47 warps active and 1.31 eligible per scheduler; of the stall time, about 44% is pipe contention (not_selected,
  math-pipe throttle, dispatch; the ALU pipe at 52% of peak is the busiest), 15-20% consumers waiting at the full
  barrier, and about 26% dependency latency (about 10% of issue slots). A two-item K interleave attacks only that last
  share and would double nt4's 16 accumulator registers past the 112-register cap for 2 CTAs per SM, so it was killed
  on paper.
- **Instruction counts are not time.** v15 cut 15% of decoder instructions for about +1% wall time; the lab's rule became "require measured sensitivity before instruction-only forecasts". Integer ALU work does not overlap tensor-core work, and each added consumer instruction per tile cost about 3.3% ALU.
- **A hidden serializer can mask the gain.** At T=753 the v11 decode showed no gain because wgmma was serialized: never-taken device-assert calls (NDEBUG not defined) made ptxas emit warning C7510 and a full `WARPGROUP.DEPBAR` after every HGMMA. Build with `-DNDEBUG` before judging a decode change.
- **Lookup tables lose on Hopper.** PRMT register LUTs, shared-memory pair LUTs (bank conflicts), pre-expanded bf16x2 scale copies (+11%/+33% bytes) and applying the scale on the accumulator were all slower (lee101, chenwainuo, hj). See [smem-lut-fp4-decode](../quant-weights/smem-lut-fp4-decode.md).
- **Search limits.** No dq4 layout under 9 total ops exists in the rotate/shift + LOP3 family; bounded cross-word XOR decoder searches (48-50M updates) found no full-rank codec; brute-force tiling showed no permutation lets all four pairs be one shifted copy masked by M, which is why the floor needs signs folded into the scale.
- **Other surveyed converters (decode-floor survey, muse-transcripts-a#201).** Per 8 weights: vLLM Marlin `kFE2M1f` (`b0=q<<8`, `Out=(q&0x80008000)|((q&0x70007000)>>6)`, scales stored offline as S0E5M3) about 12-14 ALU; CUTLASS `_e2m1_to_bf16_x4` PRMT LUT about 26; FLUTE's 256-entry bf16x2 shared table 8-12 ALU + 4 LDS. Marlin's E2M1 -> E4M3 byte path plus `cvt.f16x2.e4m3x2` pays only with an FP16 MMA. After the decode floor, about 10 overhead ALU per 16x16 tile remain (address math, loop, predicates, scale unpack). The Marlin count here is lower than the 19 in the table above because the two sources counted different code paths.
- **No room to compress the experts instead.** Measured entropy is 4.000 bits for the E2M1 codes and 3.71 bits for the E4M3 scales (see [nvfp4-entropy-no-repack-lever](../quant-weights/nvfp4-entropy-no-repack-lever.md)).
- **Benchmark hygiene.** During the hj measurements two orphaned processes from another lane ran outside the GPU lock using 30-80% of the SMs; only ncu numbers (kernel run alone) were trusted.
- **Early kernels were not decode-bound.** A FAKEDQ test (decode removed) saved only 12-18% in early competitor kernels, so the decode matters only after the memory pipeline is good.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving](<https://arxiv.org/abs/2509.01229>)
- [Ten days of kernel optimization for the Muse Spark Open Kernel Challenge](<https://bobrenjc93.github.io/explanations/okc-kernels/>)
- [Dao-AILab/quack](<https://github.com/Dao-AILab/quack/blob/main/quack/blockscaled/nvfp4_utils.py>)
- [HanGuo97/flute](<https://github.com/HanGuo97/flute/blob/main/flute/csrc/packbits_utils.hpp>)
- [NVIDIA/cutlass](<https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/numeric_conversion.h>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang.git>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [bobrenjc93/explanations](<https://github.com/bobrenjc93/explanations/commit/e4850a46>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [microsoft/BitBLAS](<https://github.com/microsoft/BitBLAS>)
- [triton-lang/triton](<https://github.com/triton-lang/triton>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h>)

## Related techniques

- [Public FP4-to-BF16 converter instruction census (Marlin, CUTLASS, QuACK, TRT-LLM, FlashInfer)](<./fp4-bf16-converter-census.md>)
- [Re-encode E4M3 block scales to fold the BF16 exponent fixup (S0E5M3)](<./fp4-scale-reencode-exponent-fold.md>)
- [NVFP4 expert scale application tricks](<./nvfp4-expert-scale-handling.md>)
- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<./e2m1-to-e4m3-exact-upconvert.md>)
- [K-permuted NVFP4 layout so one scale load serves a whole wgmma stage](<./k-permuted-nvfp4-scale-layout-wgmma.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT](<../kv-cache/nvfp4-qat-matched-kv-cache.md>)
- [NVFP4 expert entropy bound: no lossless repack lever](<./nvfp4-entropy-no-repack-lever.md>)
- [Native NVFP4/MXFP4 block-scaled tensor-core execution](<./native-fp4-block-scaled-mma.md>)

<!-- END GENERATED REFERENCES -->
