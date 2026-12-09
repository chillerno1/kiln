---
id: pdl-in-decode-attention
name: PDL in decode attention and the cost of splitting attention into more kernels
category: attention-kernels
secondary_categories:
  - launch-fusion
summary: "Inside a decode layer, launch the fused attention kernel with programmatic dependent
  launch so its prologue overlaps the qkv projection: griddepcontrol.wait only before the first qkv
  read, launch_dependents after the main loop, and any F2F/MUFU work such as RoPE angles placed
  before the trigger; every attempt to split attention itself into a PDL chain (query prep kernel,
  PDL finalize kernel, publication flags) lost 2-8% at batch 1 because each extra graph node costs
  about 1.1 us."
hardware:
  - H200 (sm_90a)
hardware_features:
  - PDL (griddepcontrol.wait / griddepcontrol.launch_dependents,
    cudaLaunchAttributeProgrammaticStreamSerialization)
  - CUDA graphs
  - MUFU
  - F2F.F64
model_features:
  - RoPE on query and new key
  - 16 Q heads / 2 KV heads per GPU, head dim 64
  - sliding window 2048 plus full layers
  - MTP/DFlash verify blocks of 8
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge attention_decode and decode_layer boards)
bottleneck: latency/launch
related:
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - pdl-chain-vs-megakernel
  - pdl-edge-selection-co-residency
  - pdl-library-kernel-coverage
  - attention-prologue-load-hoisting
  - cooperative-finalize-grid-barrier
  - avoid-slow-libm-and-fp64-in-hot-kernels
  - megakernel-launch-gap-headroom-bound
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: PDL is a no-op on the standalone attention board (no predecessor); in decode_layer the
      trigger after the main loop changed nothing because nothing PDL-launched followed attention
      yet
  - project: muse-kernel
    status: rejected
    date: 2026-10-28
    result: "K/V copies issued before griddepcontrol.wait on batch-1 full in-layer: +1.35% / +1.68%
      regressions on cases 1 / 7"
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: query prep in a separate PDL kernel 0.926x / 0.924x; single-launch publication 0.923x
      (-8.3%); per-request Q/newKV two-kernel variant -2.06% on case 11
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: "verify-only late-PDL finalize: worker 1.0273-1.0546 on v1 sliding but aggregate quick
      1.0022 / 0.9978, all-12 median 1.000917, below the 0.34% floor"
lineage:
  origin: PDL is NVIDIA's sm_90 feature (CUTLASS dependent-kernel-launch docs); FA3 uses it for
    prepare -> main, FlashMLA, FlashInfer and NVIDIA XQA for main -> combine. vjeux's okc-2026 v298
    carries the in-kernel placement (wait before qkv, trigger after the loop) that the Muse team
    adopted. ZhimaoL (Zhimao Liu) found the RoPE-before-trigger rule in the tested revision. The
    split-into-more-kernels experiments and the ~1.1 us per graph node measurement are the Muse
    team's own.
  credit:
    - NVIDIA (PDL, CUTLASS docs, XQA)
    - vjeux / Christopher Chedeau (okc-2026)
    - Zhimao Liu (ZhimaoL/sglang, PREEXIT RoPE hoist)
    - LMSYS / SGLang (low-latency mode)
    - Jonah Samost (PDL measurements)
    - Codex Muse agents and vjeux-base swarm agents (negative results)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cutlass/latest/media/docs/cpp/dependent_kernel_launch.html
    - https://github.com/ZhimaoL/sglang
    - https://github.com/vjeux/okc-2026
    - https://jonahsamost.bearblog.dev/pdl-and-tvm-ffi/
    - https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/
---

## What it does

At batch 1 to 8 a transformer layer is a serial chain of short kernels, and on H200 each boundary costs launch and
drain time that the kernels cannot hide. Programmatic dependent launch (PDL, sm_90+) lets the next kernel in a
stream become resident and run its prologue while the previous one is still finishing. For attention inside a
decode layer that means: start attention's CTAs while the qkv projection drains, do everything that does not need
qkv (page-table reads, sequence lengths, RoPE angle tables, shared-memory setup), and block on the dependency only
right before the first qkv read.

The second half of this page is the negative result that matters more. PDL makes it tempting to split attention
itself into more kernels (a query-preparation kernel, a PDL-launched finalize) to remove duplicated work or overlap
retirement. At batch 1 every such split lost, because a CUDA graph node costs about 1.1 us and the PDL overlap does
not buy that back.

## How it works

**Placement inside the kernel (vjeux v298, adopted).**

The consumer enters with a prologue that reads only sequence length, initial page indices, and rotary tables, and initializes its barriers. It then executes the PTX instruction `griddepcontrol.wait` before accessing Q, new K/V, or the gate. After the split-KV loop it issues `griddepcontrol.launch_dependents`, allowing the following kernel's independent prologue to begin while the current kernel merges and finalizes its output.


The host sets `cudaLaunchAttributeProgrammaticStreamSerialization` on the launch; v298 packs it as `PDL_BIT` (bit
16) in the kernel-mode bitfield next to the cooperative-finalize bit. Both device calls are no-ops for a plain
launch, so the same binary serves the standalone board. `OKC_PDLLATE` skips the early trigger entirely.

**RoPE angles above the trigger (ZhimaoL).** If `launch_dependents` is issued early and conversion-heavy code
follows it, ptxas serialized the `F2F.F64` / MUFU chain behind the trigger (`PREEXIT` in SASS), costing +0.6 us at
m = 32 in ZhimaoL's fused verify-prep kernel. Computing the RoPE angle block before the trigger removed it. The Muse
kernel uses a precomputed RoPE table and triggers at the end, so the rule did not apply there.

**What the splits looked like (all rejected).**

- *Query preparation reuse:* RMSNorm, RoPE and FP8 conversion of Q done once per request in a producer kernel and
  consumed by all split CTAs through a two-kernel programmatic graph, instead of every split recomputing it.
- *Single-launch query publication:* one resident CTA prepares Q and publishes it with flags; split CTAs poll.
- *PDL-split verify finalization:* the batch-1 verify call split into a split-KV kernel and a PDL-launched finalize
  (late trigger, entry-triggered gates at ~0.5 us, manual release/acquire generation flags, a one-warp-per-query-head
  successor grid, a multi-request sliding PDL finalize at B16).
- *`OKC_PDLKV`:* K/V copies issued before `griddepcontrol.wait` and q / new k,v loaded directly after it.

## Why it fits the hardware and the model

PDL pays when the dependent kernel has real prologue work that does not touch the predecessor's output. Paged
attention does: page indices and sequence lengths come from the scheduler, not from the qkv projection, and the KV
cache rows for old tokens are already in memory. The SGLang low-latency post measured the attention region on GB300
going 33.4 -> 18.3 us by releasing PDL dependencies earlier, gathering KV before q is ready and fusing RoPE into the q
load (combined changes, not Hopper). Jonah Samost measured small gains for an already well-fused chain (CuTe GEMM
chain 22.2 -> 21.6 us).

It does not pay when the board times one kernel with no predecessor (the standalone attention board: the L2 flush
precedes the graph, so PDL is a no-op), or when the extra kernel's node cost exceeds the overlap. At batch 1 the
Muse calls are 5-15 us (d1s 5.19, v1s 6.77, d1f 10.95, v1f 14.25 us), so one extra ~1.1 us node is 13% of an 8.5 us
call.

## Results

All on H200, Muse attention shapes, paired timing:

| experiment | measurement | verdict |
|---|---|---|
| PDL trigger after main loop in decode_layer | no change (nothing PDL-launched followed attention yet) | kept, neutral |
| `OKC_PDLKV=1`, batch-1 full in-layer | +1.35% / +1.68% slower on cases 1 / 7; standalone ~0.3% from code layout | rejected |
| Q prep in a separate PDL kernel (b1-query-preparation-reuse) | 0.925882x / 0.924224x | rejected (-8.0%) |
| single-launch Q publication | 0.923170x (-8.32%) | rejected |
| per-request Q/newKV two-kernel variant (request-preparation) | case 11: 246.18 vs 241.22 us, -2.06% (95% CI -2.22 to -1.83%) | rejected |
| verify-only late-PDL finalize (attempt233146) | v1s worker 1.0546 / 1.0501 / 1.0273, aggregate quick 1.0022 / 0.9978, all-12 median 1.000917 | rejected, below 0.34% floor |
| PDL successor publication flags | v1s 0.924171 vs late-PDL 1.068310; staging the generation in the first page-index group 1.042099, still below parent 1.061935 | rejected |
| entry-triggered PDL gates | gates start ~0.5 us and finish ~1 us, but late PDL already finishes gates before its wait; 1.0285 vs late 1.0346 / 1.0546 | rejected |
| wider PDL successor grid (one warp per query head) | ~0.9968 / 0.9946 parent-relative | rejected |
| B16 sliding decode PDL finalize (attempt030427) | private 1.026-1.028, worker 0.9745, quick 0.9535 | rejected |
| three-shape PDL / static-layout / static-prefix stack | local 1.003571 / 1.003841, independent worker Quick2 0.9981 / Quick3 0.9931 | rejected |

The serving track saw the same pattern: earlier PDL release plus prologue loads made the sliding chain 1.00 us
slower than plain launch, and chaining the verify graph with PDL was priced at +0.033 score and dropped. The later
work-size launch planner (speed3plan) turned PDL on for every per-request grid that fits one wave.

## Tradeoffs and pitfalls

- Each extra graph node costs ~1.1 us on these boards. Removing redundant per-split work (the Q prep every split
  repeats) is cheaper to keep than to share at batch 1, because sharing adds a node or a cross-CTA publication round
  trip.
- Code placed after `launch_dependents` can be scheduled worse: ptxas serialized `F2F.F64` / MUFU work behind the
  trigger. Put conversions and transcendental prologue work above it.
- Issuing K/V copies before the wait (PDLKV) competes with the predecessor's tail for memory and loses in-layer.
- Target-only wins do not qualify a package. Several PDL variants won on their own shape (v1s +2.7-5.5%) and lost in
  the aggregate; time the whole call set on an independent worker.
- PDL is a no-op on a standalone kernel board; a win there is not a PDL win.
- The batch-1 latency floor (a cold kernel waits ~1.3 us for its first bytes; a dependent HBM load costs ~350 ns idle,
  ~470 ns loaded) is what PDL overlaps. Once the prologue's loads already land before the wait, starting earlier
  changes nothing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dependent kernel launches — NVIDIA CUTLASS Documentation](<https://docs.nvidia.com/cutlass/latest/media/docs/cpp/dependent_kernel_launch.html>)
- [ZhimaoL/sglang](<https://github.com/ZhimaoL/sglang>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [PDL and TVM-FFI](<https://jonahsamost.bearblog.dev/pdl-and-tvm-ffi/>)
- [SGLang Low-Latency Mode: Kernels and Runtime](<https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/>)

## Related techniques

- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Which PDL edges pay: grid size, token count and co-residency](<../launch-fusion/pdl-edge-selection-co-residency.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<../launch-fusion/pdl-library-kernel-coverage.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<./cooperative-finalize-grid-barrier.md>)
- [Avoiding slow libm transcendentals and FP64 in hot kernels](<../numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md>)
- [Megakernel / launch-gap headroom bound before building one](<../methodology/megakernel-launch-gap-headroom-bound.md>)

<!-- END GENERATED REFERENCES -->
