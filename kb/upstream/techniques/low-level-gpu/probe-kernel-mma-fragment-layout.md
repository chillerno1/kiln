---
id: probe-kernel-mma-fragment-layout
name: Probe kernel to discover undocumented mma fragment layouts
category: low-level-gpu
secondary_categories:
  - methodology
  - gemm-gemv
summary: Feed an mma instruction (here Volta's m8n8k4) operands tagged with the source lane id and
  read back each lane's accumulators, which reveals which lane and register hold each output element
  when the documentation is unclear.
hardware:
  - V100-SXM2-32GB (sm_70)
hardware_features:
  - mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (Volta quad-pair HMMA)
model_features: []
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - volta-m8n8k4-register-dequant-gemm
  - volta-mqa-sparse-attention-hmma
  - sm70-volta-port-without-cp-async
  - tensor-core-mma-microbenchmarks
  - tiled-gguf-mma-layout
  - warp-interleaved-weight-layout
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: mapped the m8n8k4 accumulator layout (lane L, register e -> row 8q + (L&1) + 2((e>>1)&1) +
      4h, token 2((L>>1)&1) + (e&1) + 4(e>>2)); enabled the raw-mma (no WMMA) expert GEMM epilogues
lineage:
  origin: original to the volta engine (project contributors, Volta Main session); probing a fragment
    layout with tagged inputs is a common microbenchmarking practice
  credit:
    - project contributors (Volta Main session)
  confidence: high
  source_urls: []
---

## What it does

Writing an epilogue for a raw `mma.sync` instruction needs the exact mapping from (lane, accumulator register) to
(row, column) of the output tile. For sm_80 `m16n8k16` that mapping is well documented and widely copied; for Volta's
`mma.m8n8k4` it is not, because on sm_70 the instruction runs as four "quad-pairs" (lanes 0-3 with 16-19, 4-7 with
20-23, and so on), each computing its own 8x8 tile. The volta engine wanted raw HMMA without WMMA, so it ran a tiny
probe kernel that makes every output element encode which A lane and which B lane produced it, then printed the
result.

## How it works

`bench/v100-m884-layout.cu` launches one warp. Each lane builds its A fragment as `{lane, 1, 0, 0}` and its B fragment
as `{1, lane * 32, 0, 0}` (fp16), then runs

```
mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {d0..d7}, {A0,A1}, {B0,B1}, {d0..d7};
```

With only k = 0 and k = 1 nonzero, every output is `D[r][c] = tagA(row r) * 1 + 1 * tagB(col c) = laneA + 32 * laneB`.
Lane L writes its 8 accumulators to `out[L*8 + e]`, and the host decodes each value as `A = v % 32`, `B = v / 32`,
printing for every (lane, register) which A lane (row source) and B lane (column source) fed it. Mapping lanes to
rows and columns from that table gives the layout. Small integers are exact in fp16 and in the f32 accumulators, so the
decode cannot be confused by rounding.

The result, recorded in `DESIGN.md`: lane L's accumulator `e` (0..7) holds

```
q = (L >> 2) & 3,  h = L >> 4
row   = 8q + (L & 1) + 2((e >> 1) & 1) + 4h
token = 2((L >> 1) & 1) + (e & 1) + 4(e >> 2)
```

where rows are weight rows (the M side, 32 rows across the four quad-pairs) and tokens are the N side.

## Why it fits the hardware and the model

On V100 the only tensor-core instruction is HMMA via `mma.m8n8k4` (or WMMA, which hides the layout behind opaque
fragments and forces stores through shared memory). The volta engine's expert GEMM dequantizes 4-bit and 2-bit weights
in registers and feeds them straight to HMMA, with activations from shared memory, so it needs to know exactly which
outputs each lane owns to write results and apply scales without a shared-memory round trip.

## Results

The probe has no speed result of its own; it is what made the raw-mma kernels possible. Those kernels are in
[volta-m8n8k4-register-dequant-gemm](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>).

## Tradeoffs and pitfalls

- Choose tags that stay exact through the datatypes: lane ids up to 31 and `lane * 32` up to 992 are exact in fp16, and
  their sums are exact in f32.
- Zero every k slot except the ones carrying tags, or other products pollute the decode.
- The probe tells you the layout for one operand order (`row.col` here) and accumulator type; other variants
  (`.f16` accumulators, other layouts) need their own run.
- The same method works for any undocumented or misremembered fragment layout (newer `mma` shapes, MFMA on AMD) and is
  cheaper than reading SASS.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<../attention-kernels/volta-mqa-sparse-attention-hmma.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<./sm70-volta-port-without-cp-async.md>)
- [mma.sync and wgmma throughput/latency microbenchmarks](<../methodology/tensor-core-mma-microbenchmarks.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<../quant-weights/tiled-gguf-mma-layout.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)

<!-- END GENERATED REFERENCES -->
