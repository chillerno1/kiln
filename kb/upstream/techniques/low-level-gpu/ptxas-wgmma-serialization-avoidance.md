---
id: ptxas-wgmma-serialization-avoidance
name: Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - attention-kernels
  - methodology
summary: "ptxas silently inserts a full wait after every wgmma when it cannot prove the async
  pipeline safe: a function call (often a never-taken device assert) inside it, accumulators touched
  by other code in flight, a runtime first-MMA scale-d, __float2bfloat16 on accumulators, zero-init
  sunk into the loop, groups in flight across a loop edge or a branch; treat every C751x warning as
  a bug, read ptxas -v and the SASS, and restructure."
hardware:
  - H200 (sm_90a)
  - H100 SXM (sm_90a)
  - H20 (sm_90)
hardware_features:
  - wgmma.mma_async async groups (wgmma.commit_group / wait_group)
  - WARPGROUP.ARRIVE / WARPGROUP.DEPBAR.LE gsb0
  - ptxas -v warnings C7507, C7510-C7515, C7520
  - wgmma scale-d predicate
  - cvt.rn.bf16x2.f32
  - setmaxnreg
model_features:
  - MoE W4A16 grouped expert GEMM
  - FP8 attention verify QK/PV wgmma
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: compute
related:
  - verify-emitted-code-before-inferring
  - sass-resource-build-gate
  - setmaxnreg-producer-consumer-register-split
  - mixed-input-rs-wgmma-mainloop
  - fp8-wgmma-attention-sm90
  - wgmma-rs-vs-ss-small-n
  - opaque-pins-and-warp-uniform-indices
  - template-trip-count-instead-of-predicated-mma
  - elect-sync-single-thread-issue
  - deepgemm-ffma-yield-reuse-interleave
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200 grouped W13 (32 experts x 8192 x 4096, 1/3 empty): T=753 ~785-793 us -> 395 us at
      128x128; T=16384 545 -> 717 TF at 128x256 (2,146 us), from -DNDEBUG alone"
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "PV halves issued as P is packed and waited at tile end, zero-init fenced before the loop:
      no C7515 serialization; QKZ=0 vf32 -0.4%; team re-measure of OZF=0 on the finished kernel
      1.0029 / 0.9963 (verify 16 / 32 full)"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: every runtime scale-D / shared first-steady body / peeled-bootstrap / cross-tile PV carry
      variant serialized all MMAs (256-576 HGMMA each followed by a wait0, some with 56-528 B
      spills); one timed variant lost 5.7%; PV carry 0.989-1.001
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: applied to every serving port; references the kernel-track 896 -> 395 us result
  - project: muse-serving
    status: rejected
    date: 2026-11-16
    result: "Deeper WGMMA queue (three fragment buffers, delayed stage release): both layouts rejected
      from emitted SASS, every BF16 MMA reached a zero-group wait before the next, with no ptxas
      warning. Register redistributions of the fixed budget: 24/240 added spills and local-memory
      work, 56/224 added spills and C7512. All closed without GPU runs."
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: each listed variant emitted per-MMA wait0 and was rejected before or after timing (e.g. 2-WG
      WGS core .816, paired halves .914)
lineage:
  origin: The -DNDEBUG / C7510 finding is the Muse team's own (Dev 5, 2026-10-23). The warning
    checklist (C7511-C7515, C7520, __float2bfloat16) was compiled from public OKC competitor repos
    (chenwainuo, lee101, alygg77, AshishKumar4); PVSPLIT/OZF are vjeux's; the
    warpgroup_wait-outside-if rule is in FlashMLA's dense decode kernel; the runtime-loop C7514 case
    is NVIDIA bug 5431330 from the NVIDIA developer forums
  credit:
    - Muse Dev 5 (NDEBUG)
    - hj Codex lanes (smallt, d16moe, rw, dattn, fuse)
    - vjeux
    - DeepSeek (FlashMLA)
    - chenwainuo
    - lee101
    - alygg77
    - AshishKumar4
    - NVIDIA developer forum posters and NVIDIA engineering
    - cudaforfun.substack.com author
  confidence: high
  source_urls:
    - https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog
    - https://forums.developer.nvidia.com/t/ptxas-mysterious-warning-for-wgmma-mma-async-instruction-serialization/340610
    - https://github.com/AshishKumar4/open-kernel-challenge
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md
    - https://github.com/cicuvc/nvidia-sass-document
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
---

## What it does

Hopper's `wgmma.mma_async` is asynchronous: a warpgroup issues several MMAs, commits them as a group and later waits
with `wgmma.wait_group N`, overlapping the tensor-core work with its own softmax, dequant or address math. While a
group is in flight its accumulator registers (and register A operands) belong to the tensor core. ptxas has to prove
that no other instruction touches those registers before the wait. When it cannot, it does not fail the build: it
inserts `WARPGROUP.DEPBAR.LE gsb0, 0x0` (a full wait, "wait0") after every wgmma, which serializes the whole pipeline,
and prints a warning in the C751x range only under `ptxas -v`. A kernel can lose half or more of its tensor-pipe time
this way with no sign in the source.

The technique is to treat every C751x warning as a build error, know which source shapes trigger which warning, and
restructure the code until the warning and the wait0s disappear.

## How it works

**Build hygiene.** Compile with `-Xptxas -v` and fail or flag the build on any C75xx warning. Compile device code with
`-DNDEBUG`. Count `WARPGROUP.DEPBAR` / `WARPGROUP.ARRIVE` per wgmma site in the SASS; a serialized kernel has one wait
per MMA. The hopper-corners research also proposed counting `BRA.U.ANY` waterfall loops around TMA issue in the same
build check.

**Checklist of triggers and fixes** (merged from the Muse team's own findings, public OKC repos and the NVIDIA forums):

| Warning / symptom | Trigger | Fix |
|---|---|---|
| C7510 "wgmma pipeline crossing function boundary at a function call" | A call inside the pipeline. Never-taken device `assert` paths compile to calls when `NDEBUG` is not defined; CUTLASS has many | `-DNDEBUG`; no non-inlined calls between issue and wait |
| C7510 (FlashMLA) | `warpgroup_wait<0>()` inside an `if` | Put the wait outside the branch (FlashMLA dense `splitkv_mla.cuh:940-943` comments this) |
| C7511 / C7512 | Not enough registers for ptxas to keep accumulators separate (e.g. more than 96 per thread at 18 warps); any register prefetch can tip it | Fewer live values, `setmaxnreg` to give consumers more |
| C7513 | A register operand or descriptor redefined while its group is in flight; releases inside the k16 sequence | Keep A fragments and descriptors constant until the wait |
| C7514 | Accumulators read or written by non-wgmma code within a pipeline stage; `__float2bfloat16` on accumulators; runtime-bounded loop with two double-buffered accumulators and `wait_group 1` (NVIDIA bug 5431330) | Inline `cvt.rn.bf16x2.f32` instead of `__float2bfloat16`; compile-time trip count with `#pragma unroll`; or `wait_group 0` (loses overlap) |
| C7515 | Zero-initialized accumulators reaching the loop (ptxas sinks the zero moves into the first wgmma's stage) | Use scale-d = 0 on the first MMA, or fence the zero init before the loop with an asm register fence (vjeux `OKC_OZF`) |
| C7520 | wgmma on a divergent path | Keep wgmma issue warp-uniform |
| C7507 (related) | `setmaxnreg` silently dropped when code reachable from both register budgets follows the donation | Keep the two roles' code paths disjoint; read `-v` |
| wait0 with no clear warning | Runtime first-MMA accumulate flag, a shared C++ body for the first (zero-init) and steady groups, a peeled first group, predicated scale-D, deeper pipelines at high register counts (232) | Separate `constexpr` bodies for the first and the later stages |
| wait0 in attention | Holding PV in flight across the loop edge into the next tile's QK | Issue each PV half as soon as its P is packed and wait at tile end, so nothing is in flight across the edge (vjeux `OKC_PVSPLIT=1`) |

vjeux's zero-init fence, from v298:

With `OKC_OZF` enabled, keep the initialization of all 32 output accumulator elements and four auxiliary accumulator elements before the loop. Apply a register fence to each element so the compiler cannot sink its initialization into the first QK multiplication's pipeline stage.


**Other Hopper codegen traps collected alongside** (from AshishKumar4's open-kernel-challenge `notes/ptxas-re.md`, via
the hopper-corners research): a wrong `.pragma "frequency n"` block hint made ptxas drop the `BRA.DIV` fast path for
`MATCH.ANY`/`__syncwarp` (+1.5-1.9 us; fixed form +0.17%); thread-dependent branches around TMA refills compile to
`ELECT` / four `R2UR` / `BRA.U.ANY` waterfall loops, removed with a `__shfl_sync` of the warp index, an opaque
`gridDim` read or an `elect.sync` producer (+0.28-0.77%); FP8 `mma.sync` m16n8k32 is emulated on sm_90a (12
`F2FP.UNPACK` + 2 `HMMA.16816`), so only wgmma is real FP8; ptxas deletes wgmmas whose results are never read, so a
"fake" timing run can look 3.7 us faster than it should; and `torch` 2.8 appends sm_90 (not sm_90a) gencode unless
`TORCH_CUDA_ARCH_LIST=9.0a`, so guard wgmma code with `__CUDA_ARCH_FEAT_SM90_ALL`. The same research note records
that post-compile FFMA-interleave / `.reuse` / yield SASS patching is no longer worth it: DeepGEMM's README says NVCC
12.9 does the FFMA interleaving itself (PR #112). If control codes are needed for sm_90, the references are
[cicuvc/nvidia-sass-document](<https://github.com/cicuvc/nvidia-sass-document>) and redplait's `denvdis` encoding tables; CuAssembler has no sm_90 support.

## Why it fits the hardware and the model

The Muse MoE runs the W4A16 grouped GEMM with few tokens per expert and register-sourced A fragments (dequantized
weights in registers), and its attention verify kernel overlaps softmax with QK and PV wgmmas. Both depend on keeping
several wgmma groups in flight while other code runs in the same warpgroup, which is exactly the situation ptxas's
conservative dependency analysis guards against. Without overlap the MMAs and the dequant or softmax add up instead of
overlapping. On kernels that issue one wgmma group and immediately wait, serialization costs nothing and the
warnings are harmless; the cost scales with how much overlap the design relied on.

## Results

| Change | Project | Conditions | Result |
|---|---|---|---|
| `-DNDEBUG` (C7510 from device asserts) | muse-kernel (Dev 5) | H200, grouped W13, 32 experts x 8192 x 4096, 1/3 empty, pod | T=753: about 785-793 us (fast decode, no NDEBUG, 128x256) -> 395 us (128x128) / 637 us (128x256); T=16384: 545 -> 717 TF at 128x256 (2,146 us; day-3 target 650 TF). LESSONS 6b records it as 896 -> 395 us |
| `-DNDEBUG` on serving ports | muse-serving | 8x H200 SGLang patch | applied to every JIT port ([revision omitted]); no separate number |
| `OKC_PVSPLIT=1`, `OKC_OZF=1` | muse-kernel (vjeux) | H200 attention verify | no C7515; team's `OZF=0` re-measure 1.0029 (v16 full) / 0.9963 (v32 full) |
| `OKC_QKZ` (write-only accumulators on the first QK wgmma) | muse-kernel (vjeux) | H200, verify 32 full | not needed for C7515; QKZ=0 vf32 -0.4% |
| `cvt.rn.bf16x2.f32` instead of `__float2bfloat16` on accumulators | external (chenwainuo) | H200, register-A pipeline | 50 -> 29 us on the affected pipeline |
| Runtime scale-D unification of first/later MoE bodies | muse-kernel (hj) | nvcc 13.0, 96 regs | NTT1..8: 528 B spills, 256 HGMMA / 256 fences; NTT<=4: 160 B spills, 384/384; not timed |
| Accumulator bootstrap + shared loop | muse-kernel (hj) | 96 and 112 regs | 288 MMAs / 288 fences, no spills; not timed |
| Seeded first-group unification | muse-kernel (hj) | 1101-120530 | 576 HGMMA / 576 fences; basic version 5.704% slower over 32 cases |
| Explicit accumulator/A buffers, PTX core | muse-kernel (hj) | 112 regs | 4 buffers / wait2 spill 56 B, 2 buffers / wait1 spill 64-72 B; whole kernel serialized |
| Cross-tile PV carry in attention (WS104 registers, inc06c00) | muse-kernel (hj) | 600 pairs | B32/B16 0.999/0.996 and 0.989/1.001; C7514 plus injected wait0s; epoch B32 spills 8 B |
| PV-to-next-QK overlap with combined PTX | muse-kernel (hj trap 29) | full16/32, 80 regs | ARRIVE/wait0 after every MMA; QGMMA static count 16 -> 32 |
| Deeper WGMMA queue: 3 fragment buffers + delayed stage release, two layouts | muse-serving (codex-b) | next5l grouped MoE, offline compile only | rejected: SASS showed a zero-group wait after every BF16 MMA, and ptxas printed no serialization warning |
| Producer/consumer register split 24/240 and 56/224 (same total) | muse-serving (codex-b) | next5l grouped MoE, offline compile only | rejected: 24/240 more spills and local memory; 56/224 more spills plus C7512 |
| External: single consumer at 128x256 | cudaforfun worklog | H100 bf16 GEMM | 123 TFLOPS because ptxas serialized wgmma under register pressure (two consumers at 168 regs reached 610) |

**Further serialization cases (Muse decode layer, Nov 2-4, 2026).** Three register banks for two outstanding WGS commit groups: all 512 HGMMA behind wait0. A compact paired loop: all 288 MMAs wait0. A single-CTA two-WG WGS core at 144 registers ran .816; two consumer WGs on paired halves .914 (34,504 vs 20,488 instructions). Peeling the init commit group cut 20,488 to 15,704 instructions but added 24 B stack and 128 wait0. Private WGMMA accumulators, or a fence-only form, serialized the 8 HGMMA, so one wgmma.fence after register init has to stay. A compact-segment PTX WGS loop had 592 B stack, 2468 LDL and 256 wait0. Binding P.V and next-tile QK in one PTX interface made native QGMMA wait0 on every MMA. Wide WGS GS2 without next-quad prefetch: 512 wait0 against the original 256 wait1 + 16 wait0.

## Tradeoffs and pitfalls

- Deleting source-level waits does not create overlap. Several hj variants removed `wait_group` calls or added
  lifetime hints and still got a wait0 after every MMA. Check the SASS for wait0 after each MMA before timing anything.
- Do not attribute wgmma time to the math until `ptxas -v` is clean. The W13 kernel's "slow conversion" was really
  serialization: the faster dequant moved T=16384 from 450 to 545 TF but did not move T=753 at all.
- Static falsifiers save GPU time: the hj lanes rejected most variants on HGMMA/fence counts and spills without a
  single timed run.
- Keep the first (zero-init) and steady accumulate stages as separate `constexpr` bodies; sharing one body through a
  runtime scale-D or a peeled bootstrap is the most common trigger the team hit.
- Some serialization is NVIDIA's analysis being too conservative (bug 5431330, still reproducing on CUDA 13.0); the
  workaround is a compile-time trip count with full unroll.
- Builds through torch extensions can silently target sm_90 instead of sm_90a; wgmma then does not compile or the
  guarded path is skipped.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Outperforming cuBLAS on H100: a Worklog](<https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog>)
- [PTXAS: mysterious warning for wgmma.mma_async instruction serialization](<https://forums.developer.nvidia.com/t/ptxas-mysterious-warning-for-wgmma-mma-async-instruction-serialization/340610>)
- [AshishKumar4/open-kernel-challenge](<https://github.com/AshishKumar4/open-kernel-challenge>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [github.com/chenwainuo/okc](<https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/proj_rsi/archive/fable-LOG-2026-10-25.md>)
- [cicuvc/nvidia-sass-document](<https://github.com/cicuvc/nvidia-sass-document>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/FlashMLA>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Verify emitted code identity before inferring mechanisms](<../methodology/verify-emitted-code-before-inferring.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<./setmaxnreg-producer-consumer-register-split.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<../gemm-gemv/mixed-input-rs-wgmma-mainloop.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<./wgmma-rs-vs-ss-small-n.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Template the per-item tile count instead of if(i<n) around MMA](<./template-trip-count-instead-of-predicated-mma.md>)
- [elect.sync instead of lane-0 guards for TMA / bulk-copy issue](<./elect-sync-single-thread-issue.md>)
- [DeepGEMM-style post-compile FFMA yield/reuse bit interleave](<./deepgemm-ffma-yield-reuse-interleave.md>)

<!-- END GENERATED REFERENCES -->
