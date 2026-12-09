---
id: rocm-side-stream-overlap-correctness
name: Run LoRA in stream order on ROCm because event-ordered side-stream overlap changed outputs
category: hardware-os
secondary_categories:
  - serving-system
  - launch-fusion
summary: On an MI325X under ROCm 7.14, running the LoRA shrink on a side stream that overlaps the
  layer's matmul, ordered only by fork/join events, changed greedy outputs (a zero adapter moved 144
  of 220 picks of Qwen3.5-9B), so pocket-engine's AMD build makes fork and join no-ops and runs side
  work on the main stream.
hardware:
  - MI325X (gfx942)
hardware_features:
  - HIP streams
  - hipEventRecord + hipStreamWaitEvent cross-stream ordering
  - HIP graphs
model_features:
  - LoRA adapters on every projection (shrink S = x A^T, expand y += S B^T)
models:
  - Qwen3.5 0.8B-9B (bug measured on Qwen3.5-9B)
  - Qwen3.8-27B
bottleneck: other
related:
  - batched-unmerged-multi-lora
  - amd-native-lora-decode-kernels
  - side-stream-graph-branches
  - single-source-cuda-on-hip
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "zero adapter on 9B bf16, MI325X: 144 of 220 argmax picks changed with side-stream overlap
      -> exact match with the base model in stream order; GPU suite 14/15 -> 15/15 for 9B bf16"
lineage:
  origin: Original to pocket-engine (the project team with Claude, Oct 14 2026). The bug was found by
    pocket-engine's own zero-adapter test on a rented MI325X; the commit and the session transcript
    cite no outside report. The side-stream LoRA shrink itself follows the usual Punica-style
    shrink/expand split used by multi-LoRA servers.
  credit:
    - the project team
    - Claude (pocket-engine ROCm sessions)
  confidence: high
  source_urls: []
---

## What it does

pocket-engine serves LoRA adapters unmerged: each projection computes the base matmul and, beside it, the adapter's
two small products, shrink (S = x A^T, rank r) and expand (y += S B^T). On NVIDIA the shrink runs on a second
("side") stream so it overlaps the layer's own matrix multiply, with two events ordering it: `fork` makes the side
stream wait for everything already on the main stream (so `x` is ready), and `join` makes the main stream wait for
the side stream before the expand reads `S`.

On an MI325X under ROCm 7.14 that exact arrangement produced wrong outputs. The AMD build therefore gives up the
overlap: `fork` and `join` return immediately and `launch_side` launches on the main stream, so the shrink simply
runs in stream order before the matmul. The rule for other engines is to treat cross-stream event ordering on ROCm
as unverified until a bit-exact test passes with it, and to fall back to a single stream when it does not.

## How it works

The change is three `cfg!(feature = "rocm")` branches in `src/gpu.rs`:

```rust
pub fn fork(&self) -> Result<()> {
    if cfg!(feature = "rocm") { return Ok(()); }   // side work runs on the main stream
    cuEventRecord(self.fork_ev, self.stream); cuStreamWaitEvent(self.side, self.fork_ev, 0)
}
pub fn join(&self) -> Result<()> {
    if cfg!(feature = "rocm") { return Ok(()); }
    cuEventRecord(self.join_ev, self.side); cuStreamWaitEvent(self.stream, self.join_ev, 0)
}
pub fn launch_side(&self, k, grid, block, smem, args) -> Result<()> {
    let stream = if cfg!(feature = "rocm") { self.stream } else { self.side };
    self.launch_in(stream, k, grid, block, smem, args)
}
```

On ROCm, `src/hip.rs` maps `cuEventRecord` and `cuStreamWaitEvent` straight onto `hipEventRecord` and
`hipStreamWaitEvent` (events made with `hipEventCreateWithFlags`, disable-timing flag), so the NVIDIA and AMD code
paths issued the same calls. Callers (`src/linear.rs`: `lora_shrink` calls `fork` then `launch_side`; the matmul
then runs on the main stream; `join` precedes `lora_expand`) did not change, which keeps the overlap on NVIDIA.

The test that caught it is worth copying. `lora_zero_adapter_matches_base` builds a synthetic rank-16 adapter with
B = 0, loads it, and scores the same fixture prompts with the base model and with the adapter, asserting that every
argmax and every top-k list is equal. Because B is zero, the expand adds exact zeros, so the adapter path must be
bit-identical to the base path no matter how the shrink rounds. Any difference means the adapter path corrupted
something: a NaN or Inf in S (0 times Inf is NaN), or a write to `y` or `x` racing the matmul. That makes it a
sharp detector of ordering hazards, much sharper than a tolerance test against a merged reference.

## Why it fits the hardware and the model

The overlap was worth having on NVIDIA because the shrink is a skinny kernel that leaves most of the GPU idle at
decode, and running it beside the base matmul hides its latency. On AMD the overlap was never measured as a win
before it was removed; the AMD build later recovered adapter speed differently, with decode-shaped FMA kernels
(see [amd-native-lora-decode-kernels](<../gemm-gemv/amd-native-lora-decode-kernels.md>), which took 9B with a rank-16 adapter from 149 to 178 tok/s at 1 request and
2,455 to 3,065 tok/s at 64 on the same MI325X, all in stream order).

## Results

| Project | Hardware | Condition | Before | After |
|---|---|---|---|---|
| pocket-engine | MI325X, ROCm 7.14 | Qwen3.5-9B bf16, zero adapter vs base, 220 teacher-forced picks | 144 of 220 argmax picks changed | identical to base |
| pocket-engine | MI325X, ROCm 7.14 | tests/gpu.rs on the merged ROCm build | 9B bf16 14 of 15 (zero-adapter test failing) | 9B bf16 and 9B Q4_K_M 15 of 15 |

Two facts from the same session narrow the cause. Base scoring was bitwise identical across runs in one process,
so the change was not ROCm run-to-run nondeterminism. And `lora_matches_merged_reference` (a nonzero adapter
compared with merged weights under a tolerance) passed while the zero test failed, so a tolerance test alone would
have shipped the bug. Before main's LoRA code was merged, 9B and 27B bf16 had passed all 8 tests of that earlier
suite on the MI325X, so the failure arrived with the merge. HIP graphs were separately checked: greedy 256-token generations of four prompts were
identical with and without graphs (recorded in `docs/receipts/mi325x.json`).

## Tradeoffs and pitfalls

- The AMD build loses whatever overlap the side stream gave. Nobody measured that cost on AMD; it was accepted
  because the bug was a correctness failure and the session had about 1.5 hours left before the rented MI325X was
  torn down.
- The root cause in HIP is still unknown. The session's handoff says so explicitly ("The underlying cause in HIP
  is still unknown"). Its first suspects were atomicAdd accumulation, the emulated mma.sync fragments and the side
  stream; reading `lora.cuh` showed the mma calls keep their 32-lane halves converged and the zero-B expand adds
  exact zeros, which left stream ordering, and moving the shrink to the main stream fixed it. Do not read this
  page as proof that `hipStreamWaitEvent` is broken in general; it shows that this fork/join pattern, as issued by
  pocket-engine on ROCm 7.14, changed outputs.
- Keep a zero-adapter, exact-equality test for any adapter path. It is cheap and catches ordering and
  uninitialized-memory bugs that tolerance tests miss.
- Prove determinism of the base path first (score the base model twice in one engine) before blaming the feature
  under test; otherwise vendor nondeterminism and a real bug look the same.
- When a shared Rust/HIP layer maps CUDA driver calls one to one, semantics can still differ. Gate backend-specific
  behavior with a compile-time feature (`cfg!(feature = "rocm")`) at the point of use, and leave a comment with the
  measured symptom, as `launch_side` does.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<../serving-system/batched-unmerged-multi-lora.md>)
- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<../gemm-gemv/amd-native-lora-decode-kernels.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<./single-source-cuda-on-hip.md>)

<!-- END GENERATED REFERENCES -->
