---
id: compressed-activation-exchange-over-pcie
name: Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)
category: multi-gpu
secondary_categories:
  - prefill-batching
  - numerics
  - moe
summary: When MoE experts are split across two GPUs and the second GPU sits on a PCIe 3.0 x4 link,
  send the hidden states out and the partial sums back in a compressed form (block-32 Q8_0 in q4x,
  f16 + per-row f32 scale in qfnx), and pipeline them by token window in prefill; halving the bytes
  pays in prefill, while decode exchanges are latency-bound and gained nothing.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 through the PCH, no NVLink or P2P (the
    test machine)"
  - i7-12700K + 128 GB DDR4-3200
  - RTX 5090 (sm_120) for the negative decode check
hardware_features:
  - PCIe 3.0 x4 (about 3.3-3.5 GB/s effective)
  - pinned mapped write-combined host memory
  - uint4 vector loads of mapped memory
  - warp-shuffle scale broadcast
  - __threadfence_system + inline flags
model_features:
  - MoE experts split across GPUs (GPU1 holds a share of experts)
  - per-layer exchange of hidden state and expert partial sums
  - top-8 / top-10 routing
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next (177B)
bottleneck: PCIe
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - write-combined-host-store-coalescing
  - moe-expert-split-across-gpus
  - dual-gpu-per-token-bubble-scheduling
  - slow-pcie-slot-second-gpu-options
  - layer-major-whole-prompt-moe-prefill
  - lossless-activation-compression-for-collectives
  - tensor-parallel-tp2-over-pcie
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: "4K-token prefill on 2x RTX 3090 (the test machine): GPU1 transfers 8.0 -> 4.25 MB per
      chunk, exchange time 409.7 -> 236.4 ms; part of 3,346-3,640 tok/s 2,048-token chunked prefill"
  - project: q4x
    status: default
    date: 2026-12-05
    result: Decode GPU0 -> GPU1 payload 32 KB -> 17 KB; with the inline flag store the route gap fell
      149 -> 3.8 us per step
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Prefill round 2 on the test machine: wait for GPU1 partials at 2,048 tokens 469 -> 27 ms;
      prefill 1,956-2,020 tok/s at 2,048 tokens; eval KL 0.0078258 unchanged"
  - project: qfnx
    status: rejected
    date: 2026-12-08
    result: "Decode on the test machine: GPU1 busy 9.17 vs 9.18 ms, wait_gpu1 3.25 -> 3.00 ms (neutral);
      RTX 5090 verify 6.4 -> 6.9 ms (slower); MoE sublayer error 2.9e-6 -> 3.0e-4; f32 kept"
lineage:
  origin: Original to the project's q-family engines. q4x (Qwen4 engine, Dec 2026) built the Q8_0
    exchange without citing an outside source; qfnx's f16 + row-scale transport came from its own
    research pass (NEO_ENGINES_RESEARCH_V2 item 2.4, halve the PCIe x4 payload) and extends the q4x
    idea. Q8_0 itself is llama.cpp's block format.
  credit:
    - the project team + q4x agent swarm
    - the project team + qfnx agent swarm (engine agent)
    - ggml / llama.cpp (Q8_0 block-32 format)
  confidence: medium
  source_urls: []
---

## What it does

On the project's the test machine box the two RTX 3090s are not equal: GPU0 has a PCIe 4.0 x16 slot, GPU1 hangs off the chipset on PCIe
3.0 x4 (about 3.3-3.5 GB/s effective) and there is no NVLink or P2P. The q4x (Qwen4-35B-A3B) and qfnx
(Qwen3.8-Flash-Next) engines put part of each layer's experts on GPU1, so every MoE layer sends the routed hidden
states to GPU1 and gets GPU1's partial sums back, through pinned mapped host memory. During prefill these are
megabytes per layer and the x4 link becomes the critical path. Sending them compressed halves the bytes; pipelining
them by token window keeps the link busy while GPU1 computes.

## How it works

### q4x: block-32 Q8_0 for prefill (and later for verify widths >= 2)

GPU0 already produces a Q8 copy of the normalized hidden state for its own int8 expert GEMMs. `router_topk8_publish_q8`
writes that Q8_0 block (int8 values plus one fp16 scale per 32 elements) and the expert ids and weights into the
mapped write-combined exchange buffer. On GPU1, `moe_unpack_x_q8` decodes it:

- each thread reads 16 consecutive int8 as one `uint4` (half a 32-element block), so a warp reads 512 B coalesced;
- even lanes load the block's fp16 scale once and `__shfl_sync` broadcasts it to the odd lane, so thousands of
  threads do not each make an uncached read of the same mapped address;
- block 0 copies the per-token expert ids and weights (`sel`, `wts`) into GPU1 VRAM once per layer, so the expert
  kernels never re-read host memory for them.

GPU1's `moe_trellis_down_reduce` has a Q8 return mode, and GPU0's `moe_combine_hc` dequantizes the returned Q8
partials inside the combine kernel. The rule in `model.rs` is `use_q8_xch = g1_y_bf16 && (sub >= 64 || (q8_dec &&
sub >= 2))`: prefill sub-batches of 64+ tokens always use Q8; since v0.1.4 (commit [revision omitted]) `Q4X_XCH_Q8` defaults on and
extends it to decode/verify widths >= 2. Single-token decode stays BF16.

For the BF16 return path, GPU1's down kernel writes its partial sums with coalesced 16 B stores straight into GPU0-
visible write-combined host memory; the last CTA does `__threadfence_system()` and sets an inline completion flag, and
GPU0's combine waits on the flag. There is no device-to-host-to-device memcpy chain.

### qfnx: f16 + per-row f32 scale, pipelined in windows

In qfnx's layer-major prefill (each layer's MoE runs once over a whole group of prompt tokens), GPU1's MoE input and
its partials cross the link as f16 with one f32 scale per row, half the f32 bytes. The scale keeps range: each row is
scaled into f16 range before conversion. Transfers go through pinned host staging in token windows: a short first
window (512) so GPU1 starts early, large middle windows (2,048) so each expert sees enough rows, and a short tail.
Input copies run on GPU1's side stream, GPU1 computes each window, and each partial is packed and copied back
immediately; GPU0's merge unpacks each window as it arrives. The host scheduler issues work to whichever GPU is ready,
and GPU0's first cached window is issued before waiting on the input copy. `QFNX_PREFILL_G1_F32=1` restores the f32
transport for KL A/B.

## Why it fits the hardware and the model

The payload at prefill is large and regular (thousands of rows of 2048-5120 values per layer), so halving bytes
halves the transfer time on a link that runs at its bandwidth limit. At decode, each exchange is a few tens of KB
(qfnx: 96 transfers of about 50 KB per step at T=5), and the cost is latency: flag waits, mapped-memory read latency
and launch order. Halving those bytes changes almost nothing, and the pack/unpack kernels add work. On a wide link
(RTX 5090 on x16) the extra kernels make it slower.

## Results

| Project | Conditions | Before -> after |
|---|---|---|
| q4x | 2x RTX 3090 the test machine, 4K-token prefill, Q8_0 exchange | GPU1 transfer 8.0 -> 4.25 MB per chunk; exchange 409.7 -> 236.4 ms (`moe_unpack_x_q8` 113.3 ms + `moe_trellis_down_reduce` 123.1 ms); cold prefill 3,346-3,640 tok/s |
| q4x | decode, Q8 at widths >= 2 | GPU0 -> GPU1 payload 32 KB -> 17 KB per step |
| q4x | vectorized unpack + sel/wts cached on GPU1 (7b5b120) | total GPU1 wait 0.09 ms across all 40 layers per verify step |
| q4x | BF16 WC return + lock-free handoff, M=8 verify | wait_gpu1 = 3.1 us (ARCHITECTURE.md) |
| qfnx | the test machine, 8K prefill before the change | GPU1 experts 1,610 ms + f32 partials over x4 1,224 ms left GPU0 waiting 1,902 ms |
| qfnx | the test machine, 8K prefill, first f16 pipelined transport + GPU0-first scheduling + triple upload buffers | wait partials 1,901.6 -> 431.2 ms; host dispatch 805.7 -> 132.2 ms |
| qfnx | the test machine, 2,048-token prefill, round 2 | wait for partials 469 -> 27 ms (the profile showed 1,901.55 ms / 36.2% of time before, 26.6 ms / 2.8% after); prefill 1,956-2,020 tok/s, 4.7x qfnx v2; KL 0.0078258 bit-identical to round 1 |
| qfnx (rejected) | decode exchange in f16 (`QFNX_XCHG_F16=1`) | the test machine: GPU1 busy 9.17 vs 9.18 ms, wait_gpu1 3.25 -> 3.00 ms; 5090: verify 6.4 -> 6.9 ms; MoE sublayer error 2.9e-6 -> 3.0e-4 |

## Tradeoffs and pitfalls

- Precision: Q8 adds a rounding to expert inputs and outputs. q4x's layer parity gates stayed within tolerance; qfnx
  reported eval KL unchanged at 0.0078258 with f16 + row scale. The f16 decode exchange raised the MoE sublayer error
  100x (2.9e-6 -> 3.0e-4) for no speed gain.
- Decode is latency-bound, not bandwidth-bound: only compress where the payload is large.
- Do not pre-quantize per (token, expert) row. qfnx priced sending int8 rows to GPU1: 2,640 B per row at 4.9 rows per
  token is 26% more bytes than sending each token's x once (10.2 KB f32). Send the token once and let GPU1 gather.
- Thousands of threads making uncached reads of the same mapped address serialize over PCIe. Load each scale once per
  block (or per lane pair) and broadcast.
- Host issue order matters: a fixed GPU1-first issue order in qfnx made host dispatch regress 130.8 -> 805.7 ms at 8K;
  issue to whichever GPU is ready.
- Check the link itself under load: qfnx measured GPU0's raw pinned H2D at 12.4 GB/s, dropping to 4.1-7.3 GB/s under
  CPU reader contention. Verify the link state (P-state, Gen4 x16) while the workload runs.
- Cache read-only metadata (`sel`, `wts`) in the remote GPU's VRAM once per layer instead of letting each expert kernel
  read it over PCIe.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Coalesced full-burst stores into write-combined host memory](<../low-level-gpu/write-combined-host-store-coalescing.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<./dual-gpu-per-token-bubble-scheduling.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [Layer-major whole-prompt MoE prefill](<../prefill-batching/layer-major-whole-prompt-moe-prefill.md>)
- [Lossless BF16 activation compression for NVLink collectives (rejected)](<./lossless-activation-compression-for-collectives.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)

<!-- END GENERATED REFERENCES -->
