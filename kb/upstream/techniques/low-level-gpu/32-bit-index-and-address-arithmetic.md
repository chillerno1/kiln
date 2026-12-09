---
id: 32-bit-index-and-address-arithmetic
name: 32-bit index and address arithmetic with host-checked bounds
category: low-level-gpu
secondary_categories:
  - attention-kernels
  - linear-attention-ssm
  - moe
summary: Compute element offsets, divisions and shared-memory addresses in unsigned 32-bit integers
  when the host has proved every offset fits, so the compiler drops 64-bit IMAD.WIDE multiplies,
  sign extension, overflow checks and slow-path division branches; keep a 64-bit fallback for
  tensors that do not fit, and check SASS because narrowing sometimes adds instructions.
hardware:
  - H200 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - 32-bit IMAD vs 64-bit IMAD.WIDE
  - integer division sequences
  - ldmatrix with 32-bit shared addresses
  - cvta.to.shared
  - load batching by nvcc/LLVM
model_features:
  - paged KV cache with page size 1
  - Gated DeltaNet chunked scan
  - contexts up to 1,048,576 tokens in the board tests
models:
  - Muse Spark challenge model (Open Kernel Challenge attention and MoE boards)
  - Qwen3.5 9B/27B kernels (sass-lab cuda-oxide port)
bottleneck: latency/launch
related:
  - host-precomputed-magic-division
  - loop-invariant-address-hoisting
  - opaque-pins-and-warp-uniform-indices
  - branch-free-loads-before-branches
  - compile-time-shape-specialization
  - ring-stage-index-and-parity-bookkeeping
  - attention-prologue-load-hoisting
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: "Turning it off slows the kernel: -DOKC_OFF32=0 verify16 full 99.68 -> 103.04 us (x0.966),
      verify32 full 184.11 -> 190.74 us (x0.965); -DOKC_PFAST=0 99.68 -> 101.60 us (x0.984), 184.75
      -> 186.70 us (x0.988); H200, judge-style graph + L2 flush, 30 paired reps"
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "Unsigned row*128 cached-row addresses: cached producer 59 -> 46 instruction slots, full
      call 177.87 -> 176.90 us (-0.54%, 95% CI 0.15-0.85%), below the 1.44% required useful gain
      (twice the 0.72% frozen guard from an unchanged-control repeat), so booked as zero gain"
  - project: muse-kernel
    status: rejected
    date: 2026-11-03
    result: "size_t -> u32 scratch offsets with 45,152 bounds proofs raised instruction counts: M16 2353
      -> 2433, M32 4014 -> 4222, BSSY 28 -> 30 / 47 -> 56; failed the static gate before any GPU
      time"
  - project: sass
    status: default
    date: 2026-10-13
    result: "cuda-oxide Rust port vs nvcc on RTX 5090: attn_paged 1.1-2.2x slower -> parity
      (x0.82-1.06); gdn_norm x1.11 -> x0.99 (ncu, 27B)"
  - project: sass
    status: default
    date: 2026-10-13
    result: "gdn_scan1/2/4 vs nvcc -rdc build, 9B: x1.07/x1.05/x1.00 -> x1.03/x1.04/x1.00; 27B
      x1.06/x1.06/x1.00 -> x1.06/x1.00/x0.97; still bit-exact"
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: reader u32 offsets increased native instructions and were excluded; scalar projection
      offsets .9996
lineage:
  origin: Generic compiler-level practice. The host-checked 32-bit switch (OKC_OFF32 with
    _fits/INDEX_LIMIT) and branch-free shift-add page addressing (OKC_PFAST) are vjeux's, in his
    public okc-2026 kernels. The unsigned 32-bit division without a panic branch and 32-bit ldmatrix
    addresses were found by the project's SASS Lab agents while diffing cuda-oxide Rust output
    against nvcc. The unsigned-row-address screen and the rejected MoE narrowing are the Muse Codex
    team's own measurements.
  credit:
    - vjeux (Christopher Chedeau, okc-2026)
    - tivris (index-width audit hint on the Muse leader board)
    - the project's SASS Lab agents
    - the project's Muse Codex team agents
    - NVIDIA cuda-oxide team (toolchain under test)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2505.21487
    - https://github.com/NVIDIA/cuda-rust
    - https://github.com/vjeux/okc-2026
    - https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/
---

## What it does

Pointer arithmetic on GPUs defaults to 64 bits: a `size_t` or `int64` index times a stride compiles to `IMAD.WIDE`
pairs, signed values get sign-extended, and a division or modulo by a runtime value becomes a long sequence with a
slow path. In a short, latency-bound kernel (batch-1 decode attention, a norm, a GDN scan) these instructions sit on
the critical path between loads. Worse, a branch inside the index math (Rust's divide-by-zero panic, a 64-bit slow
path) splits a group of independent loads, and the compiler then issues them one at a time.

The technique is to do the index math in unsigned 32-bit when the offsets are known to fit, prove that on the host
before launch, and keep a 64-bit path for inputs that don't fit. It is cheap to try and usually bitwise-neutral, but
it is not automatically a win: in one MoE kernel the narrower types made ptxas emit more instructions.

## How it works

**Host-checked switch (vjeux, v298).** The Python launcher computes the largest offsets the kernel will form and
compares them with `INDEX_LIMIT = 1 << 31`:

The launcher determines whether the QKV tensor, page table, and calculated output element count (`batch × q_len × num_q_heads × head_dim`) are each below `2^31`. Only when all three checks pass does the 32-bit path become eligible; otherwise it must use wider offsets.


If `_fits` fails the call goes to a fallback path. Inside the CUDA kernel, `OKC_OFF32` makes the qkv, workspace and
cache offsets 32-bit. The KV caches themselves may be larger than 4 GB, so cache addresses use a 32-bit row index
times a row size added to a 64-bit base, never a 32-bit byte offset over the whole cache. `OKC_PFAST` (flat
producer) and `OKC_PFASTPR` (per-request kernels) add branch-free shift-add addressing for fully cached tiles when
the page size is 1 and the cache is under 4 GB: `(row_index << log2_row_bytes) + col`.

**Unsigned row addresses (Muse Codex team).** The cached-row address `row * 128` computed as `uint32` instead of a
signed product removed 13 of 59 instruction slots in the cached producer while keeping the same four index loads,
eight copies and K/V address results.

**Division without a panic branch (sass-lab, cuda-oxide port).** In Rust, `usize` division adds a 64-bit slow path
plus a divide-by-zero panic branch. The fix is a 32-bit helper that tells the compiler the divisor is positive:

```rust
pub fn div_block(p: i32, block_size: i32) -> (usize, usize) {
    unsafe { core::hint::assert_unchecked(block_size > 0) };
    let (p, b) = (p as u32, block_size as u32);
    ((p / b) as usize, (p % b) as usize)
}
```

With the branch gone, the four unrolled keys' loads are batched again, as nvcc does for the C++ original. In
`gdn_norm`, splitting a flat index `e` into `(t, h)` with signed `i64` `/` and `%` added an overflow check and a
second division; one unsigned division fixed it.

**32-bit shared addresses (sass-lab).** `ldmatrix` takes a 32-bit shared-window address. Passing a generic pointer
made the code re-derive the shared window (`cvta.to.shared`) inside the chunk loop of `gdn_scan`. Converting once with
`cvta_generic_to_shared_u32` and passing the 32-bit value removed that. The same commit replaced a scratch load loop on
64-bit indices with peeled remainders by two fixed passes.

## Why it fits the hardware and the model

The integer pipe and the FMA pipe both carry address math on Hopper and Blackwell, and 64-bit multiplies take two
issue slots. In a kernel that runs a few microseconds and waits on dependent HBM trips, every instruction between a
load's address and its issue adds latency. The Muse attention board's tests include a 1,048,576-token context, so a
32-bit assumption can be wrong for real inputs. That is why the host check, not a comment, has to gate it.

## Results

| project, change | conditions | result |
|---|---|---|
| muse-kernel, OKC_OFF32 off (ablation on v298) | H200, verify16 / verify32 full, 30 paired reps, judge-style graph + L2 flush | 99.68 -> 103.04 us (x0.966); 184.11 -> 190.74 us (x0.965), bit-identical |
| muse-kernel, OKC_PFAST off | same | 99.68 -> 101.60 us (x0.984); 184.75 -> 186.70 us (x0.988) |
| muse-kernel, unsigned cached-row address | H200, fixed-shape screen, 64 paired replays | 177.87 -> 176.90 us (-0.54%, CI 0.15-0.85%); below the 1.44% required gain set from the unchanged control's spread (0.72% guard); zero gain booked |
| muse-kernel, MoE scratch offsets size_t -> u32 | static SASS count, native M16/M32 | 2353 -> 2433 and 4014 -> 4222 instructions; BSSY 28 -> 30 and 47 -> 56: rejected before timing |
| sass, div_block | RTX 5090, attn_paged vs nvcc build | 1.1-2.2x slower -> parity (x0.82-1.06) |
| sass, gdn_norm unsigned division | RTX 5090, ncu 27B | x1.11 -> x0.99 |
| sass, gdn_scan 32-bit ldmatrix addresses | RTX 5090, vs nvcc -rdc | 9B x1.07/1.05/1.00 -> x1.03/1.04/1.00 |

The sass "x" values are cuda-oxide kernel time over nvcc kernel time, so 1.00 is parity with the C++ original.

**Muse decode layer (Nov 3-4, 2026).** u32 element offsets in the fixed reader scratch raised native instructions (M16 2353 -> 2433, M32 4014 -> 4222) and added BSSY, so they were excluded before timing. In the scalar projections they cut 1432 to 1416 instructions and were flat (.9996).

## Tradeoffs and pitfalls

- **Overflow is silent.** The MoE team traced a dense M=256 corruption to a `uint32` endpoint overflow
  (`total_A * 264 = 5,086,642,176`); the fix was a 64-bit repair. tivris, on the Muse leader board, flagged auditing
  index widths for 2^31 wrap on large-KV paths. Prove bounds on the host for every tensor the kernel indexes, and
  keep 64-bit offsets wherever the proof fails.
- **Narrowing can cost instructions.** In the MoE fixed reader, u32 offsets forced extra zero-extension and
  convergence (`BSSY`) sites. Count SASS before timing and drop the change if instructions go up.
- **Small savings hide in noise.** The unsigned-row-address screen removed 13 slots but measured 0.54%, inside the
  team's frozen guard. Fewer slots do not establish that address math was the bottleneck.
- **The 4 GB condition matters.** Shift-add addressing on fully cached tiles holds only for page size 1 and caches
  under 4 GB; other shapes take the general path.
- **In Rust, `as usize` before division is the trap.** Cast to `u32`, assert the divisor positive, divide, then widen.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Hardware-Efficient Attention for Fast Decoding](<https://arxiv.org/abs/2505.21487>)
- [NVIDIA/cuda-rust](<https://github.com/NVIDIA/cuda-rust>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Reddit](<https://www.reddit.com/r/rust/comments/1t7a5s7/nvidia_releases_cudaoxide_01_for_experimental/>)

## Related techniques

- [Host-precomputed magic multiplier for device integer division](<./host-precomputed-magic-division.md>)
- [SASS audit: hoist address math out of the hot loop's back-edge](<./loop-invariant-address-hoisting.md>)
- [SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices](<./opaque-pins-and-warp-uniform-indices.md>)
- [Issue loads before any branch; branch-free selects](<./branch-free-loads-before-branches.md>)
- [Compile-time specialization of launch shapes and kernel variants](<./compile-time-shape-specialization.md>)
- [Cheap ring-stage index, mbarrier parity and per-stage overhead bookkeeping](<./ring-stage-index-and-parity-bookkeeping.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<../attention-kernels/attention-prologue-load-hoisting.md>)

<!-- END GENERATED REFERENCES -->
