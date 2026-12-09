---
id: higher-bpw-vs-faster-lowbpw-matched-comparison
name: "Matched comparison: higher-bpw quant beats faster low-bpw quant for agent quality"
category: methodology
secondary_categories:
  - quant-calibration
summary: Compare two quant widths with everything else held fixed (same binary, head, KV format,
  lookup drafting, context allocation, batch) and measure speed, VRAM and KL against saved source
  logits together; for Nanbeige4.3-33B on an RTX 5090, 4.0 bpw cost 17% short-context decode speed
  but cut KL about 3x versus 2.5 bpw, and became the default for agent use.
hardware:
  - RTX 5090 (sm_120)
hardware_features: []
model_features:
  - EXL3 trellis-quantized decoder weights
models:
  - Nanbeige4.3-33B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - golden-reference-kernel-parity-gates
  - exl3-qtip-trellis-quant
  - reasoning-length-overthinking-metric
  - head-to-head-baseline-engines
projects:
  - project: other:nanbeige
    status: default
    date: 2026-10-26
    result: 2.5 bpw 64.08 -> 4.0 bpw 52.95 tok/s (512-token coding decode); KL vs source 0.19287 ->
      0.06081; top-1 82.81% -> 89.06%; PPL 12.7023 -> 11.1146; free VRAM 7.02 -> 1.39 GB
lineage:
  origin: The 4.0 bpw weights are a third-party EXL3 quant by Luni on Hugging Face of Nanbeige's
    Nanbeige4.3-33B; the matched comparison method is original to the dsx-nanbeige runtime work
    (Codex agent for the project team)
  credit:
    - Luni (HF, EXL3 4.00bpw quant)
    - Nanbeige (model)
    - the project team
    - Codex agent (dsx-nanbeige)
  confidence: high
  source_urls:
    - https://huggingface.co/Luni/Nanbeige-4.3-33B-EXL3/tree/4.00bpw
    - https://huggingface.co/Nanbeige/Nanbeige4.3-33B
---

## What it does

Low-bit quants are attractive on a single consumer GPU because decode is memory-bound and fewer bytes per weight
mean more tokens per second. For agent work the faster number can be the wrong one: a model that is a few tokens per
second faster but loses accuracy may take more turns, loop, or fail the task. This page records a comparison built
to answer that question cleanly. Two decoders for Nanbeige4.3-33B (a local 2.5 bpw EXL3 build and Luni's public 4.0
bpw EXL3 build) were run with every other part of the runtime identical, and speed, prefill, VRAM headroom and
quality against saved source logits were reported side by side.

## How it works

Held fixed for both rows:

- the same pinned baseline binary, run sequentially with no other GPU work (the Pi agent was not competing);
- 262,144-token context allocation with Q3 KV;
- CPU embedding and the same runtime 4-bit lm_head;
- batch 4096 and lookup (prompt n-gram) draft length 3.

Only the decoder weights changed. The 4.0 bpw decoder is Luni's the tested revision,
with all five shard hashes verified after download; the base pack still supplies exact embedding and norm tensors.

Measured per row:

1. Teacher-forced PPL on 128 targets after 4,096 input tokens.
2. Mean source-to-runtime KL and top-1 agreement on the same 128 aligned targets, against saved full-precision
   source logits (shape 128 x 166,912) from the source's own reference runtime.
3. Prefill seconds for 4,096 input tokens.
4. Decode tokens per second on a 512-token short coding prompt.
5. Free GPU bytes after the full quality allocation.

## Why it fits the hardware and the model

On an RTX 5090 (32 GB), a 33B dense model at 2.5 bpw leaves about 7 GB free at 262K context, and at 4.0 bpw about
1.4 GB, so the larger quant still fits the full context. Decode streams the decoder weights each token, so 60% more
weight bytes cost decode speed (64.08 -> 52.95 tok/s), but less than proportionally because attention, the head and
fixed costs do not grow. Prefill is compute-bound, and there the 4.0 bpw build was slightly faster (2.1161 -> 1.9848
s for 4,096 tokens). The cause of that prefill difference was not investigated, so do not assume lower bpw is
faster for prefill.

## Results

| Decoder | PPL (128 targets after 4,096 tokens) | KL vs source | Top-1 vs source | Prefill 4,096 tokens | 512-token coding decode | Free GPU bytes |
|---|---:|---:|---:|---:|---:|---:|
| Local 2.5 bpw | 12.7023 | 0.19287 | 82.81% | 2.1161 s | 64.08 tok/s | 7,020,871,680 |
| Luni 4.0 bpw | 11.1146 | 0.06081 | 89.06% | 1.9848 s | 52.95 tok/s | 1,392,705,536 |

Decode speed fell 17.4% and KL fell from 0.19287 to 0.06081. Both short coding outputs contained an extractable
`is_prime` function. At the project's request the local service then switched to the 4.0 bpw decoder plus INT8 GQA decode
attention; that complete recipe measured combined PPL 11.1642 on the diagnostic sample (0.446% above the 4.0 bpw
decoder on the previous attention path) and still fit the full 262,144 capacity. A fresh Pi session in the
`nanbeige-doom` tmux session then built a rotating wireframe cube with it, but only as an assisted completion: it
needed repairs for termios flags, an undefined variable, a 3D/2D segment mismatch, row/column order, line endings and
perspective scale, with the parent supplying runtime feedback and relaunches. The README says this is not evidence
that the quant solves the task on its own.

## Tradeoffs and pitfalls

- **The quality sample is small.** 128 targets can rank two quants this far apart, but not prove a small
  improvement.
- **KL here includes runtime effects.** Both candidates share the 4-bit head and Q3 KV, which differ from the
  source's full-precision runtime, so the KL numbers are not decoder-only quantization loss. The difference between
  the rows is the decoder.
- **Coding throughput mixes in acceptance.** The two quants generate different code, so lookup-draft acceptance and
  output length differ, and the decode number is one prompt, not a task score.
- **Published quant metrics are not comparable.** Luni's and Nanbeige's published numbers use other corpora; only
  the matched local measurement counts.
- **VRAM headroom shrinks.** 1.39 GB free at 262K context leaves little room for longer prompts or extra buffers;
  filling all 262K positions with realistic history was not tested.
- **Before this run the 2.5 bpw server stayed the default** "while we investigate attention scaling"; the switch
  came from the project team after seeing the comparison.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Luni/Nanbeige-4.3-33B-EXL3](<https://huggingface.co/Luni/Nanbeige-4.3-33B-EXL3/tree/4.00bpw>)
- [Nanbeige/Nanbeige4.3-33B](<https://huggingface.co/Nanbeige/Nanbeige4.3-33B>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Reasoning length (overthinking) as a quant quality metric](<./reasoning-length-overthinking-metric.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)

<!-- END GENERATED REFERENCES -->
