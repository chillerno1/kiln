---
id: load-cache-path-qualifiers
name: "Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first"
category: low-level-gpu
secondary_categories:
  - offload-memory
  - gemm-gemv
  - moe
  - kv-cache
summary: Route read-once weights through non-coherent read-only loads with streaming hints (L2
  evict_first policy, L1::no_allocate, 256 B L2 prefetch size) so re-read activations and
  intermediates stay L2-resident, and know the cases (peer-written data, policy on LDGSTS) where the
  qualifiers are undefined or crash.
hardware:
  - H200 (sm_90a)
  - H100/H800 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - ld.global.nc (LDG.E.CONSTANT)
  - L1::no_allocate
  - L2::256B / L2::128B prefetch-size qualifiers
  - createpolicy.fractional.L2::evict_first / evict_last
  - .L2::cache_hint 64-bit policy operand on ld / st / cp.async.bulk
  - cache operators .cs / .cg
  - 50-60 MB L2
model_features:
  - streamed-once MoE expert weights
  - 67 MB dense projection weights larger than L2
  - re-read activation rows and GEMM1 intermediates
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Qwen3.5-9B Q4_K_M GGUF (sass-lab qgemv)
bottleneck: memory bandwidth
related:
  - l2-weight-prefetch-into-idle-bubbles
  - littles-law-bytes-in-flight-weight-streaming
  - typed-rust-kernels-cuda-oxide
  - 32-bit-index-and-address-arithmetic
  - vector-width-global-accesses
  - async-pdl-race-bug-classes
  - l2-x-reread-model-skinny-gemm
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: decode_layer board +1.28% vs v41 (v43 alone +0.59%, so the hint ~+0.7%); evict_first on
      dense GEMM weights (v47a) no help; on KV copies L2PF neutral (1.003/0.999) and L2EF crashed
  - project: sass
    status: default
    date: 2026-10-13
    result: cuda-oxide qgemv restored LDG.E.CONSTANT and kept parity with the nvcc qgemv on RTX 5090
  - project: muse-serving
    status: planned
    date: 2026-11-18
    result: research only; DeepEP reports it correct on Hopper and faster than volatile loads, no number
  - project: muse-kernel
    status: experimental
    date: 2026-11-04
    result: scalar QKV evict_first/evict_last saves .144-.272 us, stack 1.002474 below the .30% floor;
      M16 activation gathers .ca +.0804% incremental, full +.3283/+.3135% then below floor fresh
lineage:
  origin: "Universal in public Hopper kernels: CUTLASS's cache-policy encoding (CacheHintSm90),
    DeepEP, DeepGEMM, FlashMLA, Marlin, SGLang hopper_bf16_gemv, TRT-LLM and GPU MODE NVFP4 GEMV
    leaders; the Muse MoE evict_first hint came from Dev B's MoE board work; the cuda-oxide .nc
    helpers are original to sass-lab"
  credit:
    - NVIDIA CUTLASS
    - DeepSeek (DeepEP, DeepGEMM, FlashMLA)
    - IST-DASLab (Marlin)
    - SGLang
    - GPU MODE NVFP4 GEMV leaders (gau.nernst and others)
    - AshishKumar4
    - pie authors
    - Humming
    - FlashInfer
    - Muse Dev B
    - project contributors (SASS Lab)
  confidence: high
  source_urls:
    - https://amandeepsp.github.io/blog/nvfp4-blackwell-gemv/
    - https://github.com/AshishKumar4/open-kernel-challenge/blob/103ca7b/kernels/decode_layer_src/src/moe.cu#L48-L60
    - https://github.com/IST-DASLab/marlin
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/deepseek-ai/DeepEP
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/flashinfer-ai/flashinfer/pull/6628
    - https://github.com/pie-project/pie/blob/main/crates/kernels-cuda/kernels/linear/moe_w4.cuh#L15-L23
    - https://github.com/vllm-project/humming/pull/151
    - https://huggingface.co/datasets/GPUMODE/kernelbot-data
    - https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

A decode step streams weights that are read exactly once (tens of MB, often larger than L2) next to small
tensors that are read several times within the step: activation rows, scales, a MoE GEMM1's intermediate rows
that GEMM2 reads back, the output `y` a finalize kernel reads, page tables. With default caching the weight stream
evicts those reusable lines and they come back from DRAM. PTX lets each load say how it should be cached:

| qualifier | effect | typical use |
|---|---|---|
| `ld.global.nc` | non-coherent read-only path (SASS `LDG.E.CONSTANT`, the `__ldg` path) | weights, lookup tables |
| `.L1::no_allocate` | do not keep the line in L1 | read-once streams |
| `.L2::evict_first` / `createpolicy.fractional.L2::evict_first` + `.L2::cache_hint` | mark the line first to go from L2 | weights, read-once KV |
| `.L2::evict_last` / policy evict_last | keep the line in L2 | activations, intermediates re-read in the step |
| `.L2::256B` / `.L2::128B` | ask L2 to fetch a larger block than the request (prefetch size) | partial-sector weight reads where the next loads hit the same row |
| `.cs` / `.cg` cache operators | streaming / cache-global-only | `__ldcs`, `__ldcg` |

The technique is to tag each stream by its reuse, so that read-once weights stream through and the small reusable
data stays resident.

## How it works

**Inline PTX forms.** A streamed weight load in a GEMV:

```
ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];
```

With an explicit policy, either created at runtime or as a constant:

```
createpolicy.fractional.L2::evict_first.b64 pol, 1.0;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [dst], [src], n, [bar], pol;
```

CUTLASS hard-codes the 64-bit policy values (its `CacheHintSm90` enum), and DeepEP, DeepGEMM, megakernels and
AshishKumar4's OKC MoE (`moe.cu:48-60`) pass them directly: `0x12F0000000000000` for evict_first on streamed
weights, `0x14F0000000000000` for evict_last on re-read intermediates. The encoding is not documented by PTX;
FlashMLA's comments say the hints raise its L2 hit rate.

**Muse MoE (v43e).** Every expert-weight `cp.async.bulk` in the decode layer's moe4 (T <= 128) and stream
(T = 256) MoE modules got the evict_first policy. Hinted bulk copies (SASS `desc[UR]` operand) went from 6 to 60
of 114 per module; ptxas reported identical registers, no spills, no C75xx warnings. Before v43e only the M = 1
prefetch path used the hint, because the layer MoE was its own lineage (v20_v22a_rb) separate from the board
source that had it.

**sass-lab cuda-oxide port.** cuda-oxide lowers raw-pointer kernel parameters to `.param .u64 .ptr .align 1` with
no `noalias`, so loads come out as plain `ld.global` and lose the `LDG.E.CONSTANT` path that nvcc emits for
`const __restrict__` pointers. The port routes weights and lookup tables through `ptx_asm!` helpers (`ld_u8`,
`ld_s8`, `ld_u16`, `ld_u32`, `ld_v2`, `ld_v4` with `.nc`), `ld_v4_g`, and `ld_v4_at`, which takes a base pointer
plus a 32-bit offset and does the add inside the asm so LLVM keeps no 64-bit induction pointers:

```
{ .reg .b64 t; cvt.u64.u32 t, %5; add.s64 t, %4, t; ld.global.nc.v4.u32 {%0,%1,%2,%3}, [t]; }
```

The FP4 kernel uses `ld.global.nc.L1::no_allocate.v4`. Activations use plain `ld.global`, as nvcc does in qgemv.
`&[T]` parameters would carry `noalias + readonly` and produce `.nc` loads, but they change the ABI to (ptr, len)
and add bounds checks.

**`L2::256B` on partial-row reads.** pie's sm_90 W4 MoE (`moe_w4.cuh:15-23`) uses `L2::256B` on weights where
each load touches 64 bytes of a row, so the following loads of that row hit L2.

## Why it fits the hardware and the model

H200's L2 is 50 MB usable (60 MB physical by some counts) while Muse's dense projection weights are ~67 MB per
layer step and MoE expert bytes are larger still, so a default-policy stream will cycle the whole L2. The hint
pays only where something reusable is under pressure. In Muse's MoE at bs128/256, GEMM1's intermediate rows, the
activation rows and `y` are re-read within the step, so evict_first on the expert stream helped. In decode
attention the L2 hit rate was 5.7% and non-KV data was tiny next to the 50 MB L2, so evict_first on KV copies had
nothing to protect.

## Results

| Project | Change | Conditions | Measured |
|---|---|---|---|
| muse-kernel | v43e: evict_first on every MoE expert-weight bulk load | H200, decode_layer board, fast-decode job c752431c7522, 74/74 shapes | layer +1.28% vs v41 (v43 alone +0.59%); prediction was +0..+0.5%, a positive miss. Gains at d16 sliding (-5.1 vs -3.5 us), verify 1 sliding (-1.7 vs 0), verify 16/32 sliding (-5.2/-3.7 vs -1.8/-0.2 us). Okc check 1.869x (judge +1.1% vs fast path +1.28%) |
| muse-kernel | same hint on the MoE board (Dev B, source 8bdf047b) | MoE board | +1.38% observed, no causal claim |
| muse-kernel | v47a: evict_first on dense GEMM weights | decode_layer | +0.89% vs v43be's +1.24%: no help |
| muse-kernel | prefill-side equivalent (v48) | prefill | null |
| muse-kernel | OKC_L2PF: `.L2::128B` prefetch size on 16-byte KV copies | decode attention, H200 | 1.003 / 0.999 (d32f / v32f); attempt 0950 board factors 1.0029 / 0.996 / 0.997, Quick 0.9919; B32 verify 0.9978: rejected |
| muse-kernel | OKC_L2EF: evict_first policy on every `cp_async16` | decode attention | compiles (LDGSTS gets a policy descriptor) but crashes at runtime: illegal instruction / CUDA 715, twice |
| muse-kernel | M1 entry-wide L1 sector prefetch | MoE | lost (.9918 / .9907) |
| muse-kernel | M128 post-gather norm hint | MoE | weak positive |
| sass | `.nc` helpers in cuda-oxide | RTX 5090 qgemv | parity with nvcc; restored `LDG.E.CONSTANT` |

Outside numbers: Humming PR [#151](<https://github.com/vllm-project/humming/pull/151>) (merged; #152 open) and FlashInfer PR [#6628](<https://github.com/flashinfer-ai/flashinfer/pull/6628>) (merged) put evict_first on weights read
exactly once (cp.async and TMA) and reported 7-15%: RTX 5090 NVFP4 M <= 128 -11% to -15% (1.60 -> 1.81 TB/s), A100 MoE
M8 -5% to -9%, B200 Kimi-K3 NVFP4 8/16-token rows -7.4% to -12.1% of the whole call. Nobody measured it on sm_90
(`[local path]` item 7). The bf16 projection brief noted that no isolated measurement of
weight streaming hints on H200 GEMVs was found publicly or by us, though the hints are present in essentially every
public GEMV it surveyed.

**Decode-layer cache-hint results (Muse hj, Nov 1-4, 2026).** Most hints were flat or negative in the full layer. evict_first on one-use pooler/router weight DMA: .9992. evict_last on reused activation TMA reads (policy 0x14f): .9988. Retaining hot M256 expert packets in L2 with evict_last: .994 for all readers and .9986 for first-reader-retain/final-reader-release, and HBM rose from 738.82 to 749.91 MB. `__ldcg` routing IDs after the PDL wait gave no gain. The positive ones were small: M16 activation gathers through .ca added +.08% on their own, and scalar-QKV evict_first weights plus evict_last input saved .144-.272 us but the stack reached only 1.002474. L1::no_allocate on scalar QKV weights won the component by 1.019-1.030 and still lost .24-.32 us in the layer, so a component cache win does not predict the layer.

## Tradeoffs and pitfalls

- **Only useful under L2 pressure on reusable data.** Check the L2 hit rate and what else lives in L2 before adding
  hints. Decode attention at a 5.7% hit rate gained nothing; dense GEMM weights (v47a) gained nothing; MoE at
  bs128/256 gained.
- **Policy operands on LDGSTS crashed.** `cp.async.cg ... .L2::cache_hint` with a `createpolicy.fractional`
  descriptor compiled and then raised illegal-instruction (CUDA 715) at runtime twice in the attention kernel; it was
  not debugged further. Require an isolated reproducer before shipping any policy on `cp.async` (the bulk-copy form
  in the MoE worked).
- **`.nc` on peer-written data is undefined behaviour.** DeepEP v1.2.1 (`csrc/kernels/utils.cuh:171-177`) reads
  buffers other GPUs write over NVLink with `ld.global.nc.L1::no_allocate.L2::256B`, which the PTX memory model does
  not allow; its README says it is correct on Hopper only with `L1::no_allocate`, "much better" than volatile loads
  (no number), and provides `DISABLE_AGGRESSIVE_PTX_INSTRS` to turn it off. That README section is in v1.2.1 and gone
  from the current one, and DeepEP V2 uses a `.nc` load with an evict_first policy instead. Use only with
  validation, on the same hardware.
- **Do not read the producer's output on the `.nc` path before a PDL wait.** FlashInfer and FlashMLA comments warn
  against reading the predecessor's output (or using `__ldg`) before `griddepcontrol.wait`; the read-only path can
  return stale data (see [async-pdl-race-bug-classes](<./async-pdl-race-bug-classes.md>)).
- **Front ends may drop the read-only path silently.** In cuda-oxide raw pointers carry no `noalias`; check SASS
  for `LDG.E.CONSTANT` rather than trusting the source.
- **Undocumented constants.** The `0x12F0...` / `0x14F0...` policy values come from CUTLASS, not the PTX ISA. They
  have held across Hopper toolchains in the projects that use them, but they are an implementation detail.
- **Prefetch-size hints can backfire on random rows.** For random 128 B KV rows the attention literature pass
  recommended evict_first and *no* `L2::256B` hint, since the extra bytes are not reused.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [amandeepsp.github.io/blog/nvfp4-blackwell-gemv](<https://amandeepsp.github.io/blog/nvfp4-blackwell-gemv/>)
- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge/blob/103ca7b/kernels/decode_layer_src/src/moe.cu#L48-L60>)
- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)
- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [deepseek-ai/DeepEP](<https://github.com/deepseek-ai/deepep>) — [Citation 1](<https://github.com/deepseek-ai/DeepEP>), [Citation 2](<https://raw.githubusercontent.com/deepseek-ai/DeepEP/v1.2.1/README.md>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [perf(cake_fused_moe): Kimi-K3 NVFP4 SiTU experts SM100 8- and 16-token rows with evict-first weight-stream loads](<https://github.com/flashinfer-ai/flashinfer/pull/6628>)
- [pie-project/pie](<https://github.com/pie-project/pie/blob/main/crates/kernels-cuda/kernels/linear/moe_w4.cuh#L15-L23>)
- [perf(sm120): add cache hint `evict_first` to weights load when grid_m=1](<https://github.com/vllm-project/humming/pull/151>)
- [GPUMODE/kernelbot-data](<https://huggingface.co/datasets/GPUMODE/kernelbot-data>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [L2 prefetch of upcoming weights during idle-DRAM bubbles](<./l2-weight-prefetch-into-idle-bubbles.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [32-bit index and address arithmetic with host-checked bounds](<./32-bit-index-and-address-arithmetic.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Async/PDL race bug classes that pass weak judges](<./async-pdl-race-bug-classes.md>)
- [L2 activation re-read model for m128/256 projection tiles](<../gemm-gemv/l2-x-reread-model-skinny-gemm.md>)

<!-- END GENERATED REFERENCES -->
