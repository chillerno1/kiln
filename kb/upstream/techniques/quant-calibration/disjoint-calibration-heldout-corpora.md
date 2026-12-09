---
id: disjoint-calibration-heldout-corpora
name: Disjoint calibration and held-out corpora with contamination checks
category: quant-calibration
secondary_categories:
  - methodology
summary: Generate calibration and held-out evaluation text from disjoint module sets and topic
  groups, and verify disjointness with SHA-256 text hashes, source-group intersection and
  tokenized-sequence intersection before any Hessian or KL is computed, so quant quality is measured
  on text the quantizer never fitted.
hardware:
  - any
hardware_features: []
model_features:
  - MoE routing statistics
  - MTP draft vocabulary
  - teacher-KL fixture
models:
  - Qwen3.8-Flash-Next
bottleneck: quality
related:
  - held-out-calibration-transfer-diagnostics
  - agent-session-calibration-corpus
  - teacher-logit-kl-quality-gate
  - teacher-mass-masked-kl-buckets
  - per-expert-hessian-shrinkage-to-layer-hessian
  - layer-streamed-calibration-forward
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: calibration 74 records / 28,932 tokens, held-out 49 records / 21,164 tokens (1024-position
      cap), all three disjointness checks passed; the held-out set is the fixture behind qfn-best's
      KL@top-64 0.007826 / top-1 98.59% (no A/B of the corpus itself)
lineage:
  origin: Original to qfnx's quant side (built by a Codex agent in the qfnx session). It answers the
    lesson dsx learned in October 2026, that held-out rows drawn from the calibration pools give
    optimistic error estimates.
  credit:
    - Codex agent in qfnx
    - dsx (the held-out leakage lesson)
  confidence: high
  source_urls: []
---

## What it does

A quant pipeline uses its calibration text three times: Hessians for rounding, router counts for expert placement,
and token frequencies for the MTP draft vocabulary. It then needs a second text to judge the result (KL against the
BF16 teacher). If the two overlap, every quality number is optimistic. dsx found this the hard way: its "held-out"
rows came from the same pools as the fit rows, and its experts' error on general text was 1.2-1.7x what those rows
predicted.

qfnx builds both corpora from scratch with disjointness designed in: different source modules and topic groups per
split, deterministic generation, and three mechanical checks that fail the build on any overlap.

## How it works

`quant/prepare_corpora.py --out-dir DIR [--tokenizer-json tokenizer.json]` writes `calib.jsonl`, `heldout.jsonl` and
`corpus_stats.json`. Four categories, each split by construction:

| Category | Calibration source | Held-out source |
|---|---|---|
| code | functions/classes of 20-180 lines and 700-6,000 characters from Python stdlib `dataclasses`, `functools`, `statistics`, `fractions`, `heapq`, `bisect`, `collections`, `csv`, `textwrap`, `calendar`, `difflib`, `graphlib` (4 per module) | same rule over `decimal`, `argparse`, `configparser`, `copy`, `itertools`, `enum`, `string`, `pprint`, `queue`, `shlex`, `tomllib._parser`, `weakref` |
| prose | docstrings of 250-2,600 characters, 3 per record, from `json.decoder`, `inspect`, `typing`, `pathlib`, `contextlib`, `timeit` | `doctest`, `unittest.case`, `logging`, `numbers`, `operator`, `threading` |
| math | authored worked problems: LCM of machine cycles, drawing without replacement | cylinder volume and area, arithmetic vs harmonic mean |
| tool | fictional read-only tool transcripts: rooms, inventory, garden, library, recipe, transit, docs outline, music practice | museum, sports standings, school assignments, weather |

Each record is `{"name", "text", "category", "source"}`, with names of at most 16 UTF-8 bytes because held-out names
are stored in the `Q4XTEVAL v1` teacher fixture. Checks, in order:

1. No duplicate text within a split (SHA-256 of each record's text).
2. No shared text hash across splits.
3. No shared `source` label across splits (module or authored topic group).
4. With a pinned `tokenizer.json`: encode every record without special tokens and require that no tokenized sequence
   (first 1,024 tokens) appears in both splits.

The files are written to temp paths and renamed only after the checks pass. `corpus_stats.json` records per-split
record counts, categories, character and token totals, the file SHA-256s and the tokenizer's SHA-256.

## Why it fits the hardware and the model

Qwen3.8-Flash-Next has 512 routed experts per layer, top-10 routing, 48 layers. With ~29K calibration tokens a typical
expert sees only a few hundred tokens per layer, so its Hessian is close to rank-deficient and fits whatever text it
saw. That is exactly the regime where a leaky evaluation hides overfitting, and why qfnx pairs this corpus with heavy
regularization (`--sigma 2.0` LDLQ damping and `--shrink 8`, a ridge toward isotropic layer-mean input energy, with an
isotropic Hessian for experts that saw no tokens).

## Results

| Corpus | Records | Code / prose / math / tool | Raw tokens | After 1,024-position cap | Records over cap |
|---|---:|---|---:|---:|---:|
| `[local path]` | 74 | 35 / 15 / 16 / 8 | 29,653 | 28,932 | 4 |
| `[local path]` | 49 | 23 / 14 / 8 / 4 | 21,986 | 21,164 | 5 |

Token shares in the calibration set: code 19,883, prose 6,144, math 2,672, tool 954. Hash, source-group and
token-sequence intersection tests all passed. The held-out set is the evaluation behind qfn-best's numbers (49
sequences / 21,115 scored tokens: KL@top-64 0.007826, top-1 98.59%, PPL 1.419), but no experiment compared this
corpus against another one, so its effect on quality is unmeasured.

## Tradeoffs and pitfalls

- Disjoint is not out-of-domain. Both splits are Python stdlib code and docstrings plus authored math and tool
  templates, so the held-out set is from the same distribution family. dsx's lesson applies: same-pool held-out text
  under-predicts error on genuinely new text. A second, unrelated eval set is still needed.
- The token-sequence check only catches exact duplicate sequences. Near-duplicates (shared idioms, the same template
  with different numbers) pass; the math and tool templates in each split are deliberately different families for
  that reason. An n-gram overlap check would be stronger.
- The tool transcripts are plain text (`User: ...`, `Assistant tool call: {json}`, `Tool response: ...`), not the
  model's chat template, so the control tokens a served request carries never reach the Hessians.
- 28,932 tokens is small for a 177B MoE: it starves per-expert Hessians and makes the damping and shrinkage choices
  load-bearing. QUANT_STATUS calls it "an initial representative text-only sample, not a broad external evaluation
  corpus".
- Nine records exceed the calibration collector's default 1,024-position cap and are truncated; count tokens after
  the cap, as `corpus_stats.json` does.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Calibration corpus from real agent sessions and own code, rendered with the model's chat template](<./agent-session-calibration-corpus.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)

<!-- END GENERATED REFERENCES -->
