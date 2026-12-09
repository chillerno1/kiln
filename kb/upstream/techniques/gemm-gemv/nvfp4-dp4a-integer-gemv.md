---
id: nvfp4-dp4a-integer-gemv
name: NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
  - numerics
summary: "For batch-1 decode, quantize activations to NVFP4 too and compute each 16-element block's
  dot product in integers: E2M1 values times 2 are exact signed int8, so one __byte_perm lookup plus
  SIMD sign handling turns 4 nibbles into an int8x4 word for __dp4a, and the two E4M3 block scales
  and the global scale are applied once per block."
hardware:
  - RTX 5090 (sm_120)
  - any GPU with dp4a
hardware_features:
  - __dp4a
  - __byte_perm (PRMT)
  - SIMD video instructions __vcmplts4 / __vsub4
  - FP4 tensor cores (cuBLASLt baseline)
model_features:
  - NVFP4 weights (E2M1 + E4M3 scale per 16 + FP32 global scale)
models:
  - Nanbeige4.3-33B (dense Llama-style, GQA; primitive-ai/Nanbeige4.3-33B-NVFP4)
bottleneck: memory bandwidth
related:
  - e2m1-to-e4m3-exact-upconvert
  - byte-permute-register-lut-decode
  - nvfp4-e2m1-bf16-shift-mask-decode
  - native-fp4-block-scaled-mma
  - packed-int8-sign-flip-xor-add
  - nvfp4-expert-scale-handling
  - dp4a-int8-expert-kernels
  - q8-0-planar-dp4a-gemv
projects:
  - project: other:nanbeige
    status: opt-in
    date: 2026-10-25
    result: first-layer check bit-identical to native cuBLASLt (relative RMS 0.0, max abs error 0.0);
      full model 54.37 tok/s serial coding on one RTX 5090
  - project: dsx
    status: experimental
    date: 2026-10-26
    result: "RTX 5090, NVFP4 with DP4A decode: coding 30 in + 256 out 54.37 tok/s serial, copy with
      prompt lookup 199.76 tok/s, cold 16K prefill 1,931.84 tok/s; WikiText-2 PPL 10.3605"
lineage:
  origin: "Original to this project, as far as our sources show: a Codex agent wrote it in the dsx
    Nanbeige port, and no outside kernel is cited in the code or the README."
  credit:
    - the project team and the Codex agent on the dsx Nanbeige port
  confidence: medium
  source_urls: []
---

## What it does

The dsx port of Nanbeige4.3-33B serves the NVFP4 checkpoint on one RTX 5090. For prefill, cuBLASLt's native FP4
block-scaled GEMMs are fine, but at batch 1 the M = 1 decode GEMV through cuBLASLt is not optimal, and a scalar
FP4-to-half SIMT decode (`--simt-decode`) was slower still (about 39 vs 45 tok/s native, per the harvest record).
This kernel quantizes the activation vector to NVFP4 as well and does the dot product entirely in integers with
`__dp4a`, applying float scales only once per 16-element block.

## How it works

**The exactness trick.** E2M1 has 3 magnitude bits encoding {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Times 2 these are
{0, 1, 2, 3, 4, 6, 8, 12}, all exact small integers, so a signed E2M1 value times 2 fits an int8 exactly. The
product of two such values times 4 is an exact integer, and a 16-element block's sum of products fits easily in
int32.

**Nibbles to int8x4** (`nb_fp4_i8x4`, 16 bits = 4 nibbles in, one int8x4 word out):

```cuda
unsigned mag  = __byte_perm(0x03020100u, 0x0c080604u, bits & 0x7777u); // 3-bit magnitude -> {0,1,2,3,4,6,8,12}
unsigned sign = ((bits & 0x8u) << 4) | ((bits & 0x80u) << 8)
              | ((bits & 0x800u) << 12) | ((bits & 0x8000u) << 16);    // sign bits to byte MSBs
unsigned mask = __vcmplts4(sign, 0u);                                   // 0xFF in negative bytes
return __vsub4(mag ^ mask, mask);                                       // per-byte two's-complement negate
```

`__byte_perm` treats the 8 bytes of `{y, x}` as a table indexed by each selector nibble, so the 3-bit magnitudes
select bytes 0, 1, 2, 3 from `x = 0x03020100` and 4, 6, 8, 12 from `y = 0x0c080604`. Masking the selector with
`0x7777` clears bit 3 of each nibble, which in PRMT would otherwise switch on sign-replicate mode.

**The GEMV** (`nb_gemv_dp4a`). One warp per output row, 4 rows per block. Lanes stride over 16-value groups. For
each group a lane loads 8 bytes of weights and 8 bytes of quantized activations as `uint64_t`, runs four
`nb_fp4_i8x4` + `__dp4a` pairs into an int32, then multiplies by the weight's E4M3 block scale times the
activation's E4M3 block scale (scales read through the swizzled `nb_sf` layout). A warp sum finishes the row, and
the result is scaled by `alpha * 0.25` (the inverse global scale, and 1/4 to undo the two factors of 2).

## Why it fits the hardware and the model

The NVFP4 format's per-16 E4M3 scales line up with 4 dp4a instructions of 4 bytes each, so the only float work is
one multiply-add per 16 weights. `__dp4a` and PRMT run on every NVIDIA GPU since Pascal, so the kernel does not need
the FP4 tensor cores at all, which suits M = 1 where tensor cores are mostly idle and the GEMV is weight-bandwidth and
latency bound. The cost is that activations must also be NVFP4, which is a precision choice rather than a free
lossless step.

## Results

All on one RTX 5090 (32 GiB), i7-13700, 128 GiB DDR5-5200, 262,144-token KV capacity, 3-bit KV, 4-bit runtime
head, CPU embedding lookup, INT8 prefill on (README.nanbeige.md, nanbeige branch at [revision omitted]):

| Workload | NVFP4 with DP4A decode | EXL3 2.5 bpw (for reference) |
|---|---|---|
| Coding, 30 input + 256 output tokens, serial | 54.37 tok/s | 60.78 tok/s |
| Same coding request, prompt lookup | 55.97 tok/s | 58.94 tok/s |
| Repeated copying, 628 in + 512 out, serial | 51.96 tok/s | 60.99 tok/s |
| Repeated copying with prompt lookup | 199.76 tok/s | 121.14 tok/s |
| Cold 16,384-token prompt, prefill | 1,931.84 tok/s | 920.93 tok/s |

The harvest record gives the earlier native-cuBLASLt NVFP4 coding run as 43.86 tok/s, so DP4A decode is roughly
43.86 -> 54.37 tok/s on the serial coding benchmark; that baseline comes from
`validation/nanbeige/final-api-coding-benchmark.json` (51 prompt tokens, 256 generated, `predicted_per_second`
43.86) and was not re-run here, so the two runs differ slightly in prompt length. WikiText-2 perplexity (4,096-token
prefix, last 128 scored) was 10.3605 for the NVFP4 stack with DP4A decode, against 10.2676 for the source checkpoint
in the ExLlamaV3 reference forward.

The first-layer check (`goal-dp4a-linear-check.json`) reports DP4A vs native relative RMS 0.0, batch vs single max
error 0.0, zero activation-quantization mismatches and max abs error 0.0 on the tested input.

## Tradeoffs and pitfalls

- **Activations become NVFP4.** The decode activation vector is quantized to E2M1 with E4M3 block scales, a lossy
  step that a W4A16-style decode would not take. The first-layer bit-identity is against the native cuBLASLt NVFP4
  block-scaled path, which quantizes activations the same way (the check reports zero activation-quantization
  mismatches).
- **Bit-identical on one layer is not bit-identical end to end.** The README notes that full-model sampling can
  differ because reductions and verification shapes differ.
- **PRMT selector bit 3.** Without the `0x7777` mask, the sign bit of each nibble would turn on PRMT's
  sign-replicate mode and corrupt the lookup.
- **Experimental status.** It stayed behind `DSX_NB_DP4A=1`; the 100 tok/s general generation target for this port
  was not reached.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<../quant-weights/e2m1-to-e4m3-exact-upconvert.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<../quant-weights/byte-permute-register-lut-decode.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Native NVFP4/MXFP4 block-scaled tensor-core execution](<../quant-weights/native-fp4-block-scaled-mma.md>)
- [Packed int8 sign application by XOR plus add-one](<../quant-weights/packed-int8-sign-flip-xor-add.md>)
- [NVFP4 expert scale application tricks](<../quant-weights/nvfp4-expert-scale-handling.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)

<!-- END GENERATED REFERENCES -->
