---
id: reanchor-drafts-from-rejected-rows
name: ReAnchor extra draft blocks from rejected verify rows
category: speculative
secondary_categories: []
summary: After a rejection, keep the drafter K/V that the verify step already projected for the
  rejected rows and run one or two extra block-drafter passes anchored at the target's argmax on
  those rows, splicing their continuations into the chain or offering them as tree candidates;
  training-free and lossless under greedy, planned for Muse serving at an estimated +0.25 to +0.7%
  geomean and never built.
hardware:
  - 8x H200 (sm_90a, NVLink)
hardware_features: []
model_features:
  - block drafter whose context K/V is injected from target hidden states for every verify row
    (DFlash2)
  - greedy verification
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Muse-Spark-Open-DFlash2
bottleneck: other
related:
  - dflash-block-diffusion-drafter
  - dflash-candidate-selector-markov-walk
  - token-tree-verification
  - drafter-only-changes-under-greedy-verify
  - confidence-early-stop-drafting
  - hybrid-lookup-plus-model-drafter
projects:
  - project: muse-serving
    status: planned
    date: 2026-11-15
    result: estimated +0.25 to +0.7% geomean on 8x H200; drafter cost 0.958 / 1.174 ms per cycle now,
      +0.05-0.15 ms guessed; blocked on a rules ruling
lineage:
  origin: ReAnchor (KAIST/SNU, arXiv 2610.26531), a training-free method that re-anchors block drafts
    at rejected positions. The Muse team's port design and the splice rule are theirs.
  credit:
    - ReAnchor authors (KAIST / SNU)
    - the project's Muse serving team (research push 2155)
  confidence: medium
  source_urls:
    - https://arxiv.org/html/2602.06036v2
    - https://arxiv.org/html/2610.26531
    - https://arxiv.org/html/2611.12356
---

## What it does

When the target rejects a draft at position r, a chain verifier throws away everything after r and the next cycle
starts from scratch. But the verify step already did useful work on the rejected rows: the target produced its
argmax there, and (with a DFlash-style drafter) each verify row's hidden state was already projected into the
drafter's context K/V. ReAnchor reuses both: it runs one or two extra drafter blocks anchored at r + d, using the
target's argmax at that row as the anchor token and the already-computed drafter K/V as context, and splices the
resulting continuations into the next chain (or offers them as tree candidates). It needs no training, and because
the verifier is unchanged, greedy output is unchanged.

## How it works

The Muse team's port plan against SGLang's DFlash v2 worker:

1. **Keep the rejected rows' drafter K/V (~1 KB of patch).** `dflash_worker_v2.py` line ~1929 already projects every
   verify row into drafter context, but `set_kv_buffer_prefix_valid` (~1976) marks only committed rows valid. Store
   all rows' K/V.
2. **Batch shifted blocks (4-6 KB).** Run the extra DFlash2 blocks in the same drafter launch with their own
   `seq_lens` and anchors (anchor = target argmax at the rejected row).
3. **Splice rule (2-3 KB).** Chain form: from the first baseline slot whose confidence is below a threshold, replace
   the tail with an attached block's continuation if that block's confidence is higher. Tree form: offer the
   attached blocks as branches.

## Why it fits the hardware and the model

At 1-4 users on 8x H200 a whole decode cycle measured 12.646 ms (1 user, 16 verify rows) and 16.063 ms (4 users,
24 verify rows) in the team's profiled cost table, of which the drafter was only 0.958 and 1.174 ms, so one or two
extra drafter blocks (guessed +0.05-0.15 ms) are cheap if they raise accepted tokens per verify. The model condition is a block drafter whose context comes from target hidden
states per row, which is why the K/V already exists.

## Results

Not built. The paper's numbers (Table 2, H100, batch 1): accepted length +15.2% and speed +13.4% on average over
Qwen3-4B / 8B, Gemma 4-12B and Llama-3.1-8B, and +11.8% on DSpark. The Muse estimate was much smaller, +0.25 to
+0.7% geomean over the competition's 1 / 4 / 16 / 32-user loads. The record does not break the gap down; the paper
measures batch 1 against a plain chain, while the Muse stack already verified 16 rows and gains little at the higher
loads, which the geomean includes.

## Tradeoffs and pitfalls

- **Rules.** The anchor is the target's argmax at a rejected row, and the contest's drafting rule limits what the
  drafter may use from target logits, so the team needed a ruling before building.
- **Slot lifetime.** SGLang spec v2 may free KV slots past the committed length before the next draft runs, which
  would drop the rejected rows' drafter K/V the method depends on.
- **Checked and dead alongside it:** best-path search over the 16 x 16 selector lattice (+0.19-0.28% at 1 user,
  parked; DCOCO found max-sum worse than the greedy walk); trained correctors (DCOCO, DFlow, Carryover, DStill and
  others); TEV, TargetRows, SpecFit; MINE entropy coding (NVFP4 weights already carry 3.97 of 4.0 bits);
  NVLinkOneSided; megakernel papers (the team's PDL chaining had already been killed, LINEAGE section 3.2).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DFlash: Block Diffusion for Flash Speculative Decoding](<https://arxiv.org/html/2602.06036v2>)
- [ReAnchor: Reusing Rejected Verifier States for Diffusion Drafting](<https://arxiv.org/html/2610.26531>)
- [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](<https://arxiv.org/html/2611.12356>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [Drafter-only changes are lossless under greedy verification](<../methodology/drafter-only-changes-under-greedy-verify.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)

<!-- END GENERATED REFERENCES -->
