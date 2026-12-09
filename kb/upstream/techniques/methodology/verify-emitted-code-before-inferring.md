---
id: verify-emitted-code-before-inferring
name: Verify emitted code identity before inferring mechanisms
category: methodology
secondary_categories:
  - low-level-gpu
summary: "Before timing a variant or explaining its result, prove the code that runs is the code you
  meant: hash or grep the SASS built with the deployment toolchain, with the real compile attributes
  and the production link mode, and trace which kernels the timed run executed, because flags,
  fallback tuners, audit compiles and relocatable linking silently change or cancel the change."
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
  - any CUDA GPU
hardware_features:
  - SASS (cuobjdump / nvdisasm)
  - ptxas -v register reports
  - __launch_bounds__ vs -maxrregcount
  - -rdc relocatable device code + nvlink
  - MEMBAR / WARPSYNC fences
  - generic vs async proxy ordering (fence.proxy.async)
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (decode_layer and MoE boards)
  - llama.cpp-style quantized GEMV/tile kernels (sass-lab oxide ports)
bottleneck: other
related:
  - sass-resource-build-gate
  - launch-bounds-register-cap-occupancy
  - ab-harness-build-isolation
  - box-vs-judge-hardware-parity
  - gemm-library-silent-algorithm-traps
  - release-atomic-instead-of-threadfence
  - cuda-toolkit-pin-and-arch-fallbacks-volta
  - hand-sass-headroom-gate
  - verifier-gated-agent-hill-climb-harness
  - dead-end-map-of-killed-levers
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: "cand58's fold never ran: the tuner picked Triton glue (+15 us, still correct); fence
      rewrites raised MEMBAR 7 -> 19; -maxrregcount and -Xptxas -O2 gave byte-identical SASS; an
      afternoon of SASS diffs from the wrong nvcc (13.4 vs the box's 13.0) discarded"
  - project: sass
    status: default
    date: 2026-10-13
    result: qtile_q6_k_8 159 registers standalone -> 240 linked through ptxas -c + nvlink; qgemv R=4 45
      us merged vs 82 us standalone from the same PTX
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: closed without GPU time when native words matched (e.g. specialization emitted
      byte-identical 3016-instruction SASS)
lineage:
  origin: "Original to the project's projects: the Muse invariants were written after specific
    misattributed A/B results (cand58, the MoE register-cap flags, fence rewrites) and the project's
    2026-10-29 correction about the local compiler; the -rdc rule came from sass-lab's cuda-oxide
    port timing. The Triton audit-attribute trap was read in the public infraax/okc-kernel-challenge
    repo."
  credit:
    - the project team and the Muse kernel team (MODEL.md, hj Codex lanes smallt, d16moe, rw, dattn,
      fuse)
    - infraax (OKC team, design/breakdown/ptx-audit.md)
    - the project team and the SASS Lab sessions
  confidence: high
  source_urls:
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/infraax/okc-kernel-challenge
    - https://rust-gpu.github.io/
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

An A/B result is evidence about a mechanism only if the A and B that ran differ in the way you think they do. In
practice they often don't. A compiler flag can be overridden by an attribute and produce the same binary. An
autotuner can route the "fast" variant onto a fallback path because it timed slower, and the run stays correct, so
nothing fails. A fence rewrite at the source level can come out of ptxas with more fences than before. A SASS dump
made with a different compiler version, without the real compile attributes, or with a different link mode
describes a binary that is not the one being timed.

The rule, as the project's Muse kernel team wrote it into its invariants: a variant must change the emitted code before it
is timed, and a result far from the prediction gets a trace of what actually executed before anyone explains it.
The checks are cheap (a hash, a grep, one traced run) and each of them, skipped, cost the team GPU time or a wrong
conclusion.

## How it works

Run these checks before timing, in this order:

1. **Build where the judge builds.** Compile, dump SASS (`cuobjdump -sass`, `nvdisasm`), run `ptxas -v` and every
   probe with the deployment toolchain on the target box. On Muse that was CUDA 13.0 on the H200 box, not the
   workstation's 13.4. Any SASS-based claim names its toolchain.
2. **Hash the SASS of every variant.** `s12/sass_stats.sh` on the box hashes the per-kernel SASS and prints register,
   instruction, MMA/TMA/barrier counts. Identical hash means the variant is a no-op and is not timed.
3. **For fence or sync edits, count the fences.** Grep `MEMBAR` and `WARPSYNC` (and `BAR`) counts in the new SASS
   against the old. If they did not go down, there is no saving to measure.
4. **Compile audits with the real attributes.** For Triton, an audit compile through `ASTSource(fn, signature,
   constexprs)` with no divisibility attributes treats every pointer and stride as unknown alignment. The real launch
   (`JITFunction.run`) adds `tt.divisibility = 16` to 16-byte-aligned pointers and ints divisible by 16. Audit with
   the attributes the judge's launch will use.
5. **Time images linked the way production links them.** Whole-program ptxas and `ptxas -c` + `nvlink` (the `-rdc`
   path) allocate registers differently. Hybrid images assembled through the merge path are not representative.
6. **After the run, confirm the path.** If the result is far outside the prediction, take a kernel trace of the timed
   run (`s12/trace58.sh`) and read the tuner's log (`s12/tunelog58.py`) to see which kernels ran. To time a fused
   kernel on its own, force the path (`FORCE_GLUEV2`) instead of letting the tuner choose.

## Why it fits the hardware and the model

The checks lean on things NVCC and the runtime do silently. `__launch_bounds__` takes precedence over
`-maxrregcount`, so the flag changes nothing when the kernel carries the attribute. `-Xptxas -O2` is close to the
default. ptxas is free to keep or add memory barriers when it lowers source-level release atomics, `__syncwarp` or
fence folds, and the generic-to-async proxy rules on Hopper (a TMA read of data written by plain stores needs a
`fence.proxy.async`) limit which fences can go at all. Prepare-time tuners that time several paths per token count
and keep the faster one, which is common in Triton/CUDA hybrid layers, turn a slower variant into a correct fallback
instead of a failure. None of this is model-specific; it matters most where gains are small (0.3% floors on Muse)
and a no-op variant reads as noise-level "evidence".

## Results

| Project | Case | What the check showed |
|---|---|---|
| muse-kernel | cand58 fold in the decoder layer (MODEL.md invariant 14) | `prepare()`'s tuner times the CUDA and Triton glue paths per T and keeps the faster, skipping one that throws. The fold made the CUDA path slower at T <= 8, so the layer ran Triton glue (+15 us, still correct) and the fold never executed in the A/B. The first explanation, 224 B of extra static shared memory against the MoE's 227 KB budget, was wrong: moving it into the ring changed nothing. |
| muse-kernel | MoE register-cap flags (invariant 13) | `-maxrregcount` (overridden by `__launch_bounds__`) and `-Xptxas -O2` produced byte-identical SASS. Seen with the local nvcc 13.4; the invariant itself says to redo it on the box. |
| muse-kernel | fence/sync rewrites (trap 16) | Per-job `red.release`, a returning-atomic fence fold and removing `__syncwarp` kept or raised MEMBAR and WARPSYNC counts; one rewrite went from 7 to 19 MEMBARs. Recorded across compose, attn and d16moe lanes. |
| muse-kernel | unfenced one-kernel layer (trap 22) | Plain global stores read by a later phase's TMA without a fence crashed; fence them. |
| muse-kernel | local vs box toolchain (memory note, 2026-10-29) | An afternoon of SASS diffs (flag probes, loop re-scheduling) came from the workstation's nvcc 13.4, not the box's 13.0, and had to be redone. the project team: "lol local nvcc??? You should do everything on the remote box". |
| infraax OKC repo (read by us) | Triton GEMV `_gemv_splitk` audit | Without `tt.divisibility=16`: 0 cp.async, 255 registers, spills. With the judge's real attributes: 72 cp.async, 128 registers. `tools/ptx_audit.py --align none` reproduces the false reading; `--align real` is what the judge compiles. |
| sass | cuda-oxide tile kernels on RTX 5090 | `qtile_q6_k_8` went from 159 registers standalone to 240 when linked through `merge.sh`'s `ptxas -c` + nvlink; nvcc's own `-rdc` build was similarly worse. `REF=rdc` hybrid timings were declared unrepresentative for the tile family. |
| sass | cuda-oxide quant GEMV on RTX 5090 | `qgemv` R=4: 45 us merged against 82 us standalone from the same PTX, before pipelining. The distortion runs in either direction (up to 1.8x here), so neither number stands for the production image. |

**Muse decode layer closures (Nov 2-3, 2026).** A specialization emitted byte-identical 3016-instruction SASS; relaxed vs default expect_tx both emitted SYNCS.ARRIVE.TRANS64; removing a blanket memory clobber on paired-MMA asm left SASS unchanged; predicated shared atomics written in PTX were lowered back to BRA/BSSY/BSYNC (276 BSSY unchanged). Each was closed without GPU time.

## Tradeoffs and pitfalls

- A SASS hash catches no-ops but not wrong-path execution: cand58's fold compiled to new code and still never ran.
  Both checks are needed.
- The emitted-code check must use the deployment compiler, attributes and link mode, or it produces confident
  wrong evidence. Each of the three was hit separately (13.4 vs 13.0, missing `tt.divisibility`, `-rdc` merge).
- Correct output proves nothing about which path ran. Tuners that silently skip a throwing or slower path are
  designed to keep results correct.
- Triton specifics from the same research pass over public OKC repos (infraax and Xuefeng-Zhu): the software pipeliner may hoist activation loads above
  `gdc_wait` (a data race; the claim was not measured by us), a Triton E4M3 `tl.dot` can lower to FP16 MMA (172
  registers), and ncu renames kernels by default (`--rename-kernels=1`), which breaks name-based trace matching.
- Removing a fence is rarely the saving it looks like. Twice-falsified on Muse: removing the small-MoE helper's exit
  fence/join removed 8 instructions, 2 BAR and 2 MEMBAR in SASS, yet measured 0.998751 (M1) and 0.998891 (full).
- Fixing a register count by a flag is only real if the SASS changed; check `ptxas -v` from the production build.
  The sibling gate on spills and stack frames is [sass-resource-build-gate](sass-resource-build-gate.md).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [Rust GPU](<https://rust-gpu.github.io/>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Zero-spill / register build gate before timing](<./sass-resource-build-gate.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Eval-box vs judge hardware parity study](<./box-vs-judge-hardware-parity.md>)
- [GEMM library traps that silently change algorithm or precision](<../gemm-gemv/gemm-library-silent-algorithm-traps.md>)
- [Minimize fences: CTA barrier plus one release atomic instead of __threadfence](<../low-level-gpu/release-atomic-instead-of-threadfence.md>)
- [Pin CUDA 12.9 for sm_70 and guard Ampere-only kernels with fallbacks](<../hardware-os/cuda-toolkit-pin-and-arch-fallbacks-volta.md>)
- [Headroom gate before hand-SASS work](<./hand-sass-headroom-gate.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
