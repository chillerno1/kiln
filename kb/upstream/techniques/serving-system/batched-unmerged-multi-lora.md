---
id: batched-unmerged-multi-lora
name: Batched unmerged multi-LoRA serving (Punica-style shrink/expand)
category: serving-system
secondary_categories:
  - gemm-gemv
  - prefill-batching
summary: Serve many LoRA adapters over one shared copy of the base model by computing base(x) +
  B(A(x)) per request instead of merging; pocket-engine batches requests for different adapters in
  one step with a split-K shrink kernel on a side stream and a per-part expand kernel over 16-token
  adapter tiles, while Switchyard batches same-adapter requests only and the vLLM measurement that
  motivated both showed 16 mixed adapters costing 13% against llama.cpp's 55% loss at 4.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - A10 (Modal)
  - i7-13700 CPU (llama.cpp baseline)
hardware_features:
  - mma.sync m16n8k16 BF16 tensor cores
  - CUDA streams + events
  - CUDA graphs
  - atomicAdd split-K
model_features:
  - fused qkv and gate/up projections
  - LoRA targets q/k/v/o/gate/up/down
models:
  - Qwen3-0.6B
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Bespoke-Nimble-9B
bottleneck: memory bandwidth
related:
  - amd-native-lora-decode-kernels
  - on-demand-adapter-loading
  - least-loaded-pool-routing-adapter-affinity
  - adapter-overlay-reference-parity
  - side-stream-graph-branches
  - runtime-low-rank-model-overlays
  - gpu-memory-snapshot-restore
projects:
  - project: other:pocketmodel-serving
    status: experimental
    date: 2026-10-04
    result: "RTX 5090, Qwen3-0.6B, 64 concurrent: vLLM 0.30 30K tok/s with 16 mixed adapters (-13% vs
      one adapter); llama.cpp -55% at 4 adapters"
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "RTX 5090, 9B Q4_K_M with an adapter: 174 -> 162 tok/s at 1 request (-7%), about 25% fewer
      at 16-64; 2B adapter 197/199 picks vs merged Transformers, median 0.0011"
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: "MI325X: side-stream overlap changed outputs (zero adapter moved 144/220 picks of 9B), so
      AMD runs LoRA in stream order; FMA decode kernels 16.4 -> 12.6 us per layer at 1 token, +6 to
      +8% for 9B with an adapter"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: correctness vs merged PEFT verified on real 0.8B and 2B rank-16 adapters (150 A/B pairs
      each); throughput unmeasured; same-adapter batching only
  - project: other:podtrain
    status: default
    date: 2026-10-06
    result: "One L40S, Qwen3.5-2B bf16, 32 concurrent: vLLM 0.30 2,247 tok/s on one adapter and 1,594
      over 4 adapters; llama.cpp b11312 746-791 on one adapter and 441 over 4 (it does not batch
      requests with different LoRA configurations)"
lineage:
  origin: Batched multi-adapter LoRA kernels come from Punica (SGMV shrink/expand; Lequn Chen, Zihao
    Ye, Yongji Wu, Danyang Zhuo, Luis Ceze, Arvind Krishnamurthy) and S-LoRA (Ying Sheng et al.), as
    productized in vLLM; LoRA itself is Hu et al. 2021; rsLoRA scale alpha/sqrt(r) is Kalajdzievski
    2023. The serving API is copied from vLLM. pocket-engine's kernels and tiling are its own.
  credit:
    - Punica authors (Lequn Chen et al.)
    - S-LoRA authors (Ying Sheng et al.)
    - vLLM project
    - Hugging Face PEFT
    - Edward Hu et al. (LoRA)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2310.18547
    - https://arxiv.org/abs/2311.03285
    - https://docs.vllm.ai/en/stable/features/lora/
    - https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py
---

## What it does

Pocket Model trains a LoRA adapter per user run, so the serving side has to answer requests for many adapters of the
same base. Merging each adapter into the weights would need a full model copy per adapter. Unmerged serving keeps one
base copy on the GPU and, for every targeted linear layer, adds a small low-rank update per request:

```
y = W x + scale * B (A x)        A: [r, K], B: [N, r], r typically 16
```

The batched form lets one decode step serve requests for different adapters (and the plain base) together: the base
matmul runs once over the whole batch, and two small kernels add each request's own update.

## How it works

### pocket-engine (batched across adapters)

**Preparation, once per adapter, on the host.** PEFT directories and llama.cpp GGUF adapters are converted to bf16,
the scale is folded into B, ranks are padded to a multiple of 16, and value heads are reordered for GGUF bases. A
prepared adapter is copied into one of `--max-loras` GPU slots when a request needs it. Requests whose adapter has no
free slot wait while later requests start. With `--lora-dir`, the first request naming an adapter loads it on a
separate thread (running requests do not pause) and least-recently-used idle adapters are dropped.

**Per step, a tile table.** The batch's tokens are grouped into tiles of up to 16 consecutive tokens that share an
adapter: `tiles = [count, (start, len, slot) x count]`. Per linear layer a table of `LoraDesc` by slot gives the
stacked A (all targeted parts of a fused projection, for example q/k/v, stacked by rows), each part's B, its rank,
its column offset in S and its output column offset.

**Shrink: `S = x A^T` for all parts at once.** Grid (max tiles, ceil(rank/32), ceil(K/256)), 128 threads. Each
block computes 32 columns of S for one tile over a 256-wide slice of K with `mma.sync` BF16 (m16n8k16: the tile's 16
rows are the M dimension), reduces its four warps through shared memory, and `atomicAdd`s into an FP32 S. Splitting K
this way spreads a decode step's handful of tokens over the whole GPU. The shrink runs on a second stream, ordered by
events, so it overlaps the layer's own base matmul.

**Expand: `Y[part] += S B^T`.** Grid (max tiles, ceil(max part rows/128), parts). Each warp adds 32 output columns of
one part for one tile, reading S rounded to bf16, and adds into the bf16 or FP32 output in place. S needs to be zero
before the next shrink accumulates: layers alternate between two S buffers, and while one layer's expand reads one,
it zeroes the step's rows of the other. A step runs an even number of layers, so both are clean for the next step.

**Graphs.** Switching adapters only changes the tile and descriptor tables the kernels read, so steps with adapters
replay their own CUDA graphs; steps without adapters pay nothing. Prefix-cache entries are keyed per adapter.

**Interface.** vLLM-compatible: `--lora NAME=PATH`, `"model": NAME` per request, `/v1/load_lora_adapter`,
`/v1/unload_lora_adapter`, adapters listed in `/v1/models`. Works over bf16, FP8 and GGUF bases.

### Switchyard (unmerged, same-adapter batches)

Switchyard's native engine computes `base(x) + scale * B(A(x))` for every targeted projection, with `scale = alpha/r`
or `alpha/sqrt(r)` for rsLoRA, keeping A and B in F32 on the device. With a BF16 base, the adapter branch and the
addition run in F32 before casting back, matching PEFT's unmerged Linear. Base tensor handles are shared across
adapter engines; loading never rereads the base checkpoint. One inference owner batches requests with the same
adapter identity only; different adapters run in separate batches. Fused multi-adapter kernels were left out of scope.

Around that: PEFT files arrive by local path, multipart upload streamed to private staging, or a signed object-store
URL (`adapter_url`, bounded direct download, redirects rejected, URL kept out of identities and telemetry). A revision
hashes canonical config JSON plus safetensors bytes. Requests hold a lease on the exact revision; unloading a leased
adapter or loading a duplicate name returns HTTP 409, and IDs increase on reload so an old numeric ID cannot unload a
newer adapter. Each adapted model gets its own state owner and prefix cache, so base or other-adapter attention and
recurrent state can never satisfy an adapted request. Limits are fixed in config: `max_loaded`, `max_rank`,
`max_upload_bytes`, `max_resident_bytes`, `transfer_timeout_s`; memory must budget `max_loaded x cache.max_bytes` for
per-adapter prefix caches.

## Why it fits the hardware and the model

At decode a linear layer is bound by reading W. A rank-16 update reads A and B, which are tiny next to W, so adding it
costs little bandwidth; the expense is extra launches and the per-tile expand. Overlapping the shrink with the base
matmul on a second stream hides most of the shrink. Small Qwen models (0.6B-9B) are the main case because that is
where Pocket Model trains adapters and where no provider offered per-token LoRA serving in October 2026.

## Results

| project | conditions | result |
|---|---|---|
| vLLM 0.30 (measured for Pocket Model) | RTX 5090, Qwen3-0.6B, 64 concurrent | 30K tok/s with 16 mixed adapters, -13% vs one adapter; adapter load 33 ms; wake from sleep 0.05 s; restart 20 s with compile cache (197 s cold); vLLM 4-5x llama.cpp at 32-64 concurrent |
| llama.cpp (same test) | RTX 5090, Qwen3-0.6B | -55% throughput at just 4 adapters |
| podtrain engine comparison (2026-10-06) | one RunPod L40S (EU-NL-1), Qwen3.5-2B bf16, 32 slots, 256 output tokens with ignore_eos, greedy, timed through RunPod's proxy | vLLM 0.30: 2,247 tok/s all on one adapter, 1,594 over 4 adapters (-29%); llama.cpp b11312: 746-791 on one adapter, 441 over 4 (about -42%). vLLM loads a new run into a serving node in about 1-3 s; llama-server loads adapters only at start (`--lora`), and `POST /lora-adapters` only changes their scales, so a new run means a restart |
| llama.cpp CPU-only baseline (2026-10-04) | i7-13700, Q8_0, 32 parallel, 384 tokens in / 128 out | mixed throughput Qwen3-0.6B 439 tok/s, Qwen3.5-0.8B 253, 2B 144, 4B 57; one stream 54 / 41 / 23 / ~10 tok/s; prompt reading does not scale with batch, so the CPU is the bottleneck |
| pocket-engine | RTX 5090, 9B Q4_K_M, one adapter | 1 request: 174 tok/s base -> 162 tok/s with the adapter (-7%, after moving the shrink to the side stream); 16-64 concurrent: 21-25% fewer tok/s |
| pocket-engine | RTX 5090, prompt-heavy step profile | `lora_expand` 17.5% of GPU time vs 3.7% for `lora_shrink` |
| pocket-engine | correctness vs Transformers with each adapter merged | 0.8B, 2B, 4B Pocket Model adapters and Bespoke-Nimble-9B agree as bf16 does (2B: 197/199 picks, median 0.0011); GGUF bases within their own quantization error; a llama.cpp-converted adapter matches its PEFT original |
| pocket-engine | MI325X (ROCm 7.14), 9B | side-stream shrink changed outputs (zero adapter moved 144 of 220 picks); in stream order it matches the base exactly |
| pocket-engine | MI325X, AMD FMA kernels | decode tile 16.4 -> 12.6 us per layer at 1 token; 16-token prompt tiles 21.8 -> 23.2 us (slower, so prompts keep the mma kernels); 9B with an adapter +6 to +8% |
| Switchyard | real trained 0.8B and 2B rank-16 adapters, local GPU | HTTP/SSE tests pass: file, multipart and URL loading, mixed lengths, repeated-prefix reuse, concurrent base/adapter requests, safe unload/reload, unchanged base outputs; throughput not measured |

The 174 and 162 tok/s figures come from the bring-up session (2026-10-14 05:04); the commit message gives only the
percentages.

## Tradeoffs and pitfalls

- Per-adapter cost grows with batch: each distinct adapter's tiles pay their own expand, which is why the 9B loss grows
  from 7% at 1 request to about 25% at 16-64.
- Making each expand block walk 8 consecutive tiles (so a B chunk stays in L1 instead of being re-read 64 times for a
  1,024-token prompt step) was tried in pocket-engine and reverted: decode then launched 8x fewer blocks and 16-request
  decode got slightly worse, so re-reading B was not the real bottleneck.
- On AMD the side-stream overlap changed outputs. pocket-engine makes fork and join no-ops on ROCm and runs LoRA on the
  main stream (6447e64). `mma.sync` is emulated with shuffles on AMD, hence the separate FMA kernels (62d9849, see
  [amd-native-lora-decode-kernels](<../gemm-gemv/amd-native-lora-decode-kernels.md>)).
- vLLM rejects LoRA targets on Qwen3.5's Gated DeltaNet projections; Switchyard accepts `in_proj_qkv`, `in_proj_z`,
  `in_proj_a`, `in_proj_b` and `out_proj`.
- Switchyard refuses LoRA on packed GGUF bases rather than expanding the base matrices, and fails explicitly on DoRA,
  aLoRA, bias updates, embedding/vision adapters and rank/alpha patterns.
- PEFT often records a temporary training path such as `/work/model` as the base name; accepting it needs an explicit
  configured alias, and a matching name plus shapes cannot prove the original base revision.
- Prefix caches must be keyed per adapter (both engines do); sharing them would let base KV answer adapted requests.
- A cancelled HTTP waiter must not release the load permit while its blocking parser still owns it (Switchyard).
- On llama-server, base requests sent to a server that has LoRAs loaded (`--lora-init-without-apply`, request
  `lora: []`) degenerated and echoed the prompt, and got worse with more adapters loaded: answers averaged 218
  characters with 1 adapter and 48 with 5 (podtrain engines.md, 2026-10-06). podtrain's llama.cpp base entries
  never load LoRAs, and this was one more reason not to run "one server per base, every run in it" on llama.cpp.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Punica: Multi-Tenant LoRA Serving](<https://arxiv.org/abs/2310.18547>)
- [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](<https://arxiv.org/abs/2311.03285>)
- [LoRA Adapters - vLLM](<https://docs.vllm.ai/en/stable/features/lora/>)
- [huggingface/peft](<https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py>)

## Related techniques

- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<../gemm-gemv/amd-native-lora-decode-kernels.md>)
- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<./runtime-low-rank-model-overlays.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)

<!-- END GENERATED REFERENCES -->
