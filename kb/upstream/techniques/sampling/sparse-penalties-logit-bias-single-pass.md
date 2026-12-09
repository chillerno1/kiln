---
id: sparse-penalties-logit-bias-single-pass
name: Penalties, logit_bias and grammar masks applied sparsely in one logits pass
category: sampling
secondary_categories:
  - serving-system
summary: Apply presence, frequency and repetition penalties and logit_bias by touching only the
  token ids that are seen or biased (a per-row CSR list of (token, add, rep) entries staged by the
  scheduler), in one in-place kernel that also applies grammar masks, instead of probing every
  vocabulary entry against a set or running one pass per adjustment.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - 2x RTX 3090 + i7-12700K host
hardware_features: []
model_features:
  - 248K vocab
  - model-card presence_penalty 1.5 for Qwen Instruct sampling
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - radix-select-topk-topp-threshold
  - structured-output-grammar-masks-llguidance
  - sort-free-small-k-topk-multiblock-softmax
  - host-sampler-candidate-truncation
  - screened-lm-head-exact-argmax
  - gpu-sampling-ids-only-readback
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: unmeasured for penalties; log-probabilities (added in ed3e328) cost 2-4% throughput on an
      RTX 5090 (9B Q4_K_M)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "Qwen3.8-Flash-Next, 2x RTX 3090 + 12700K, live Instruct sampling (T 0.7, top_p 0.80, top_k
      20, presence_penalty 1.5): 89.0 -> 170.4 tok/s"
lineage:
  origin: Penalty semantics follow vLLM and the OpenAI API (presence/frequency additive, repetition
    multiplicative as in CTRL/HF); the sparse CSR kernel (pocket-engine) and the scratch-copy host
    path (qfnx) are original to the project's projects.
  credit:
    - project contributors (pocket-engine sessions)
    - the project team (qfnx; Antigravity orchestrating Claude 'qfn-claude' and Codex 'qfn-codex')
    - vLLM (sampling semantics)
  confidence: high
  source_urls: []
---

## What it does

Every OpenAI-style penalty touches only tokens that already appeared (presence, frequency, repetition) or that the
client named (logit_bias). A naive implementation still walks the whole 248K-entry row, probing a set for each id,
once per adjustment. The sparse version stages, per row, the list of distinct affected tokens with their combined
additive and multiplicative adjustment, and applies them in one pass that does work proportional to the list. Grammar
masks for structured output are applied in the same kernel, so one launch prepares the logits for sampling.

## How it works

**Host staging (pocket-engine `push_seq`).** For each output row of a sequence that adjusts logits, build a map
token -> (add, rep):

- for each generated token t with count c: `add -= presence_penalty + frequency_penalty * c`;
- if repetition_penalty != 1: `rep = repetition_penalty` for every token in the prompt and the output;
- for each `(t, b)` in logit_bias: `add += b`.

The entries are written as CSR arrays: `pen_cu[r]..pen_cu[r+1]` index row r's entries in `pen_tok`, `pen_add`,
`pen_rep`. Each row's entries name distinct tokens, so threads never collide.

**Kernel (`penalize`, one block per row).** If the row has a grammar mask (`mask_idx[r] >= 0`), set every token whose
bit is clear in that bitmask to -inf, then `__syncthreads()`. Then each thread takes entries:
`l = row[t]; if (rep != 1) l = l > 0 ? l / rep : l * rep; row[t] = l + add`. Sampling (radix select + Gumbel-max) reads
the adjusted row.

**Log-probabilities.** A separate `logprobs` kernel runs after the step for rows that ask for them. It reads the
processed logits (after penalties, biases and masks, before temperature, matching vLLM's `processed_logprobs`),
computes the log-sum-exp, writes the picked token's log-probability and up to 20 top alternatives (found by radix
select, ties by lower id).

**Host path (qfnx `prepare_logits`).** If presence or repetition penalties are active and the seen list is non-empty,
copy the logits once into a scratch buffer (O(vocab) memcpy) and adjust only the seen ids (O(|seen|)): subtract the
presence penalty, then divide positive / multiply negative logits by the repetition penalty, skipping NaN. The
previous version probed a HashSet for every one of the 248K entries, twice per token. qfnx also wired min_p in the
same change. q4x does the device-side equivalent with `sampler_presence_penalty` (one thread per seen id).

## Why it fits the hardware and the model

The affected set is at most the context's distinct tokens plus the bias list, usually thousands against a 248K
vocabulary. A pass proportional to that set is negligible next to the lm_head; a full-vocabulary pass with hash probes
on one CPU core is not, especially when speculation multiplies the rows per step.

## Results

| Project | Hardware and conditions | Result |
|---|---|---|
| qfnx | Qwen3.8-Flash-Next on 2x RTX 3090 + 12700K, live, official Instruct sampling (T 0.7, top_p 0.80, top_k 20, presence_penalty 1.5) | 89.0 -> 170.4 tok/s (Thinking-mode sampling ran 137.6 tok/s in the same check) |
| pocket-engine | RTX 5090, Qwen3.5 9B Q4_K_M | log-probabilities cost 2-4% throughput; penalties unmeasured |

## Tradeoffs and pitfalls

- **Benchmark with the model card's sampling.** Greedy benchmarks hid qfnx's penalty cost entirely; Qwen's Instruct
  card prescribes presence_penalty 1.5. In q4x the same default (1.5 for reasoning-off requests) silently pushed
  requests off the fast screened lm_head path onto an 8 MB logits copy ([screened-lm-head-exact-argmax](<./screened-lm-head-exact-argmax.md>)).
- **Order of operations differs between engines.** pocket-engine applies repetition first, then the additive term;
  qfnx subtracts presence first, then applies repetition. The results differ for seen tokens; pick one and match the
  reference you are testing against.
- **Scope differs by penalty.** In pocket-engine repetition covers prompt and output tokens, presence and frequency
  only generated tokens (vLLM semantics). APIs disagree on this.
- **Capacity.** pocket-engine's entry buffer is sized for a full context plus a bias list and stops adding entries when
  full; a larger list would be silently truncated.
- Penalties break exactness assumptions elsewhere: rows with penalties may fall off GPU fast paths or out of
  speculation in engines that do not model them in the acceptance test.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<./radix-select-topk-topp-threshold.md>)
- [Structured output via llguidance masks computed per row on CPU cores and applied on GPU](<./structured-output-grammar-masks-llguidance.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step)](<./host-sampler-candidate-truncation.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)

<!-- END GENERATED REFERENCES -->
