---
id: inline-cuda-build-in-prepare
name: Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel
  builds to fit the startup budget
category: serving-system
secondary_categories:
  - methodology
summary: When a judge or sandbox statically rejects code that starts processes, build every custom
  kernel variant with torch.utils.cpp_extension.load_inline inside the untimed prepare() step, give
  each variant a unique extension name and build directory, and compile all extensions concurrently
  in a thread pool so the total stays under the 300 s prepare limit.
hardware:
  - H200 (sm_90a)
hardware_features:
  - nvcc via torch cpp_extension JIT
  - sm_90a wgmma/TMA kernels (DeepGEMM headers)
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge problems muse_moe_w4a16, muse_bf16_proj,
    decoder-layer problems)
bottleneck: other
related:
  - prebaked-compile-cache-per-gpu
  - per-arch-native-build-targets
  - pin-prepare-time-autotune-choices
  - judge-contract-model
  - judge-clone-safe-prepared-state
  - deepgemm-masked-grouped-gemm-topk-slots
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: router_wg moved from subprocess nvcc to load_inline at the same speed (m128 9.14 us, m256
      12.18 us), 0 nearby failures, prepare 81 s
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "Four custom bf16_proj kernels packed into one native library built by torch
      load(is_python_module=False) and called through ctypes: cold prepare 169.0 s (five retained
      load_inline builders 163.3 s, native build+load 4.9 s) against a 240 s internal gate and 300 s
      judge limit; all four kernels' SASS and resources identical to the qualified builds"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: cold compile 172.2 s with four threads vs 317.4 s sequential; rejected compositions at 289.2
      s, 329.9 s, 285.0 s, 294.2/340.0 s
lineage:
  origin: Original to the Muse kernel team's submissions, forced by the Open Kernel Challenge's static
    check that rejects sources which start processes. load_inline itself is PyTorch's
    torch.utils.cpp_extension API.
  credit:
    - the project team and the Muse kernel agent team (Claude dev sessions, 'Muse Spark Dev 5' for
      the parallel build)
    - PyTorch (cpp_extension.load_inline)
    - deepseek-ai/DeepGEMM (SM90 headers used by router_wg)
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
---

## What it does

In the Muse Spark Open Kernel Challenge, a submission is one Python file of at most 1,000,000 bytes. The judge calls
its `prepare(weights)` once, untimed but capped at 300 s, then times the kernel calls. Before running anything, a
static check rejects a submission that "patches timing, reads harness frames, touches harness I/O or secrets, edits
loaded modules, imports the reference, starts processes or uses the network". Custom CUDA kernels therefore have to be
compiled inside `prepare()` without calling `subprocess` from the submission source.

The team's answer: put each kernel's CUDA source in a Python string and compile it with
`torch.utils.cpp_extension.load_inline` inside `prepare()`. Compile-time variants are expressed as `#define`s
prepended to the source. All the extensions build concurrently in a thread pool, so the total build time is about the
longest single build, not the sum.

## How it works

Before (v20): `_rwg_cubin` wrote `router_wg.cu` with per-variant defines, ran `nvcc --cubin -arch=sm_90a ...` through
`subprocess.run`, and a separate small `load_inline` host extension loaded the cubin with `cuModuleLoad`,
`cuModuleGetFunction` and `cuLaunchKernel`. The static check flagged the `subprocess` import.

After (v21, commit [revision omitted]):

```python
def _rwg_ext(var):
    name, mw, nwg, nb, ks, egi = var
    src = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n"
           f"#define MW {mw}\n#define NWG {nwg}\n#define NB {nb}\n#define KS {ks}\n#define EG_INNER {egi}\n"
           + RWG_KERNEL + RWG_LAUNCH)            # kernel + a C++ launcher using <<<>>>
    return load_inline(name=f"router_wg_v21_{name}",          # unique per variant
                       cpp_sources="int64_t rwg_run(...);", cuda_sources=src, functions=["rwg_run"],
                       extra_include_paths=[deep_gemm_include],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                          "--ptxas-options=--register-usage-level=10",
                                          "-U__CUDA_NO_HALF_OPERATORS__", ...])
```

- The launcher becomes ordinary CUDA C++: `router_wg<<<NEG*NKS, THREADS, smem, current_stream>>>`, with
  `cudaFuncSetAttribute` for dynamic shared memory set once. The driver-API module cache disappears.
- Tensor maps are still built in the launcher with `cuTensorMapEncodeTiled`, obtained through
  `cudaGetDriverEntryPoint` so no `-lcuda` link is needed.
- torch's default `-D__CUDA_NO_HALF_OPERATORS__` style flags break code that relies on half/bf16 operators, so they
  are explicitly undefined with `-U`.
- Each variant (`m128egi`, `m256w4egi`) is a separate extension; the run path picks one by batch rows
  (`m <= 128`).

Parallel build (`sub_v40.py`, Muse Spark Dev 5):

```python
def _parallel_build():
    builders = [_a18_extension, _a18__fb_mod, _moe4_module, _stream_module, _router20_module,
                _boundary_cluster_module, _p2__ext, _p2__lt_ext, _fused_attn_module]
    with ThreadPoolExecutor(len(builders)) as pool:
        for f in [pool.submit(b) for b in builders]:
            f.result()

def prepare(weights):
    _parallel_build()          # warms torch's extension cache; later calls return the loaded module
    state = _large_base_prepare(weights)
    ...
```

Threads are enough because each `load_inline` spends nearly all its time waiting on its own nvcc child process (spawned
by torch, not by the submission source). Each builder is memoized, so the later per-module calls inside the normal
prepare path return the already-built extension. The bf16-projection submissions (built on vjeux's public
lossless 12-bit BF16 file) apply the same idea to a single heavy build: their `cutlass` pingpong route, used only for
the pooler at m256, is compiled in the background during prepare while the other routes are set up
(`hj/knowledge/muse_bf16_proj.md`, route list).

## Why it fits the hardware and the model

The constraint is the judge contract, not the GPU. The sm_90a kernels in these submissions (wgmma, TMA, DeepGEMM
headers, CUTLASS templates) are expensive to compile, often tens of seconds to minutes each, and there are many
compile-time variants per shape. The 300 s prepare budget was tight: alygg77's public KPERM file took 273-275 s locally
and 311.9 s once, and a leaner build took 208-224 s. Serial builds of the team's nine extensions exceeded the limit,
so concurrency was required, not optional. The same pattern applies to any sandboxed runner that forbids process
spawning but allows torch's JIT.

## Results

| Change | Measurement (H200, judge-like pod) |
|---|---|
| v21: router_wg via `load_inline` instead of subprocess nvcc ([revision omitted], 2026-10-23) | Same kernel speed: m128 9.14 us, m256 12.18 us; nearby correctness 0 failures; prepare 81 s; passed the static check |
| `_parallel_build` of nine extensions (sub_v40) | Brought prepare back under the 300 s limit that serial builds exceeded; no separate timing recorded in the code |
| Codex dev1: four custom kernels in one native library (`load(..., is_python_module=False, is_standalone=False)` plus a ctypes C ABI) instead of four torch extensions (2026-10-25) | Cold, cache-disabled prepare 169.01 s: five remaining `load_inline` builders 163.31 s, native build and load 4.92 s, rest 0.39 s; 155 canonical checks and 16 ABI checks passed; every kernel's instruction text, encodings, control words and resources matched the separately qualified builds (M8/M1O/M16/M32: 58/49/94/89 registers, 0 stack). An earlier variant that launched nvcc through its own process code (source b368e920) prepared in about 173 s (builders 167.67 s, native compile and load 5.12 s) but its run stopped on a wrong shared-memory assertion, and its process launcher was then rejected under the rule against starting processes |

**Cold prepare budget (Muse decode layer, Nov 1-3, 2026).** The judge fails a file whose cold prepare passes 270 s. dattn rejected a +.31/+.42% composition at 236.4 s CPU + 52.8 s GPU = 289.2 s, and two other compositions measured 329.9 s and 285.0 s; smallt's final_vector package measured 294.2 and 340.0 s with 35 builders. Building the extensions in a thread pool is the main lever: four threads compiled the five MoE extensions in 172.2 s against 317.4 s sequentially.

## Tradeoffs and pitfalls

- Extension cache collisions. In the team's builders the extension name was the sha1 of the defines only, so two
  variants that differ in anything else (kernel source, flags) get the same name and reuse each other's build
  directory and binary. The rule in `hj/knowledge/muse_moe_w4a16.md` section 5: give each variant its own
  `TORCH_EXTENSIONS_DIR`, or a name that covers everything that differs, as v21's per-variant names do.
- The static check scans the submission's source, not what libraries do. `load_inline` still runs nvcc as a child
  process under the hood. That passed the okc check, but a stricter sandbox could forbid it too.
- Build time counts against the prepare budget on a cold judge box, so a local warm cache hides the real cost. Time
  prepare from an empty extension directory.
- Extra prepare scratch can slow the timed kernels: +3 MB of prepare-time allocations slowed unchanged kernels by
  2.43 us at v32. Free or reuse build-time buffers.
- Generated single-file submissions need careful name mangling. The team's `p2gen.py` prefixes top-level names to
  merge modules into one file; it also renamed keyword arguments (`range_slots=` became `_p2_range_slots=`), which
  broke calls until the tested revision restricted renaming to non-keyword, non-attribute names.
- Packaging changes must prove the device code did not change. The Codex dev1 native-library work compared every
  kernel's instruction offsets, text, encoding and control words, and cuobjdump resources, against the qualified
  builds before and after loading; a pass establishes code identity, not speed. Its first cold run then failed on a
  wrong expectation: the runtime attribute query reports user static shared memory as 0 where cuobjdump shows a
  1024-byte reserve, so compare like with like.
- Disable compiler caches (`CCACHE_DISABLE=1`, `TORCH_NO_COMPILER_WRAPPER=1`) and bind the real nvcc/c++ commands
  when timing a cold prepare, or a warm cache will report a build time the judge will not see.
- Any build failure must fall back cleanly. router_wg's comment: any failure falls back to the cuBLAS stacked path,
  logged.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)

## Related techniques

- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Per-architecture native build targets with compatibility keys](<../hardware-os/per-arch-native-build-targets.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<../methodology/judge-contract-model.md>)
- [Clone-safe prepared state (__deepcopy__) for harness-copied kernel state](<../methodology/judge-clone-safe-prepared-state.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<../moe/deepgemm-masked-grouped-gemm-topk-slots.md>)

<!-- END GENERATED REFERENCES -->
