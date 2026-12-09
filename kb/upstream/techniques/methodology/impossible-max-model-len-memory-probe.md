---
id: impossible-max-model-len-memory-probe
name: Read vLLM's memory model by asking for an impossible max_model_len (two-point fit in 90 s)
category: methodology
secondary_categories:
  - kv-cache
  - serving-system
summary: vLLM prints 'X GiB KV cache is needed ... available Y GiB ... estimated maximum model
  length is Z' and exits in about 90 s, before torch.compile and graph capture, when max_model_len
  cannot fit; two such boots give the slope and intercept of needed(context), the slope can be
  checked against arithmetic (65,536 B/token for Qwen3.8-27B bf16), and the intercept showed
  HyperQwen that the hybrid model's aligned recurrent-state pages scale with the verify block (k+2),
  not with the number of request slots.
hardware:
  - RTX 3090 (sm_86)
hardware_features: []
model_features:
  - hybrid Gated DeltaNet + attention with per-draft-token aligned recurrent-state pages
  - DFlash2 drafter
models:
  - Qwen3.8-27B
bottleneck: VRAM capacity
related:
  - fixed-kv-byte-budget-skip-profiling
  - hybrid-kv-group-sizing-vllm
  - vram-budget-planning-and-fit-checks
  - verify-block-length-at-tile-stairs
  - hybrid-prefix-cache-periodic-state-anchors
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: Slope 16 x 4 x 256 x 2 x 2 = 65,536 B/token at bf16 KV; fixed term 0.88 GiB at
      DFLASH_TOKENS=7 and 1.66 GiB at 15 (ratio 0.53 = 9/17 = (k+2) scaling), while MAX_SEQS 1 vs 8
      moved it by about 8 MiB in total
lineage:
  origin: HyperQwen (syv-ai) maintainers, using vLLM's own startup refusal message.
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM team
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Working out how much KV pool a vLLM configuration really needs per token, and how much it reserves per request, usually
means booting the server fully (torch.compile, graph capture, minutes) and reading logs. HyperQwen found a cheaper probe:
ask for a context that cannot fit. vLLM then prints the memory it needs, what it has, and the maximum length it could
serve, and exits in about 90 seconds, before compilation and long before graph capture. Two such boots at different
`max_model_len` values give the line `needed(context) = slope * context + intercept`.

## How it works

1. Boot twice with impossible `max_model_len` values (and everything else fixed). Read "X GiB KV cache is needed ...
   available Y GiB ... estimated maximum model length is Z".
2. Fit slope and intercept from the two (context, needed) points.
3. Check the slope against arithmetic, not trust: for Qwen3.8-27B at bf16 KV it came out exactly
   `16 attention layers x 4 KV heads x 256 dims x 2 (K and V) x 2 bytes = 65,536 B/token`.
4. Vary one knob at a time and see which term moves. HyperQwen's fixed term was 0.88 GiB at `DFLASH_TOKENS=7` and
   1.66 GiB at 15; the ratio 0.53 is exactly 9/17, i.e. it scales with `k + 2`, the aligned recurrent-state pages of the
   verify block. Changing `MAX_SEQS` from 1 to 8 moved it by about 8 MiB in total.

The pool size and a running request's share are two different questions. Live, at `CTX=fast` (`bench/conc_ladder.py`),
one resident DFlash2 request with an empty context occupied 15.8% of the 69,758-token pool, so six or seven fit and the
next is preempted; with 4K-token prompts 19.8% (five fit), with 16K prompts two. One MTP request took 8.2% of its 86,727,
so eight fit; both shares are the k+1 recurrent-state slots, hence the 8:5 ratio.

## Why it fits the hardware and the model

On a hybrid model each request holds recurrent-state pages besides its KV, and with speculative decoding those pages are
aligned per draft token, so the per-request reservation depends on the speculation settings, not on the slot count.
That is not visible from the attention arithmetic alone, and a 24 GB card has no room for guessing.

## Results

| Probe | Result |
|---|---|
| Slope at bf16 | 65,536 B/token, equal to the arithmetic |
| Intercept, `DFLASH_TOKENS` 7 vs 15 | 0.88 vs 1.66 GiB (ratio 9/17, k+2 scaling) |
| Intercept, `MAX_SEQS` 1 vs 8 | about 8 MiB apart in total |
| Live share of one resident request | DFlash2 15.8% of 69,758 tokens (6-7 fit); MTP 8.2% of 86,727 (8 fit) |

So dropping to one slot on a single-user server buys no context, and `MAX_SEQS=4` at a long block is about CUDA-graph
memory, not state pages.

## Tradeoffs and pitfalls

- `estimate_max_model_len` is a binary search over `max_memory_usage_bytes`, which rounds up to whole blocks, so the
  estimate is quantized by the block size; at an 864-token block the granularity is coarse and a two-point inversion
  at small lengths is unreliable. Use large, well-separated lengths.
- The pool is profiled per boot unless pinned in bytes, and moves about 1 GiB between a cold and a warm compile cache,
  so compare probes from boots in the same state (see [fixed-kv-byte-budget-skip-profiling](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Fixed KV byte budget instead of memory profiling at startup](<../serving-system/fixed-kv-byte-budget-skip-profiling.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<../kv-cache/hybrid-kv-group-sizing-vllm.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)
- [Pick the verify block length at the kernels' tile stairs (16 and 21 query tokens), and budget its graph memory](<../speculative/verify-block-length-at-tile-stairs.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)

<!-- END GENERATED REFERENCES -->
