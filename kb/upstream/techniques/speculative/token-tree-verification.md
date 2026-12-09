---
id: token-tree-verification
name: Token-tree verification over drafter top-k (DDTree)
category: speculative
secondary_categories:
  - attention-kernels
  - kv-cache
summary: Build a best-first tree of likely draft branches from a block drafter's per-position top-k
  candidates, verify every node in one target pass with an ancestor-only attention mask and per-row
  depth positions, accept the deepest root path that matches the target's greedy choice, and compact
  that path's K/V into sequential slots; in the Muse Spark serving challenge (8x H200) a 16-node
  tree for lone requests (Form A) raised the official score from next5l's 2.679x to 2.739x, while
  every attempt to extend trees to 2+ requests was killed.
hardware:
  - 8x H200 SXM (sm_90a), NVLink node
  - RTX 5090 (sm_120) for kernel microbenchmarks
hardware_features:
  - CUDA graphs (in-graph tree build)
  - fused verify attention with ancestor bit test
model_features:
  - DFlash2 block-diffusion drafter with per-position top-k (lattice)
  - greedy verification
  - two-pool KV layout (16 full-attention + 46 sliding-window layers)
  - drafter consumes target hidden-state taps
models:
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2 drafter
bottleneck: latency/launch
related:
  - dflash-block-diffusion-drafter
  - verify-window-by-batch-size
  - custom-paged-verify-attention-dflash
  - cuda-graphs-per-verify-width
  - draft-kv-in-target-swa-slots
  - exact-spec-batch-invariant-verify
  - reanchor-drafts-from-rejected-rows
  - vectorized-long-block-accept-kernel
  - drafter-only-changes-under-greedy-verify
projects:
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: official 2.7390x (2.8186 / 2.6827 / 2.7879 / 2.6699 per load) vs next5l 2.679x (+2.23%);
      local walls -12.30% / -2.44% / -1.22% / -0.51% at 1 / 4 / 16 / 32 users; judge 1-user check
      241.9 tok/s/user at acceptance 4.20; tree16 at 2-4 requests, Form A2, A1 tree8 and a fixed
      8-node tree all killed
lineage:
  origin: "Tree verification of speculative drafts is old (SpecInfer, Medusa, EAGLE trees in SGLang
    with topk>1). For block drafters like DFlash: DDTree (Liran Ringel et al., arXiv 2604.12989, MIT
    code), SGLang PR #36196 (DFlash tree, open) and closed PR #31069, facebookresearch/sgl-muse-mega
    (-DMK_DFLASH_TREE, top-4 lattice, 15 highest-path-probability rows), StargazerX0/SpecPilot
    (DDTree mode on FA3), DForkTree (training-free re-scoring). The Muse implementation (Form A) was
    built by claude-w1, claude-w3 and codex-a."
  credit:
    - Liran Ringel et al. (DDTree)
    - "SGLang contributors (EAGLE tree verify, PRs #36196 and #31069)"
    - Meta FAIR (sgl-muse-mega)
    - LMSYS (Muse Spark ultrafast post)
    - StargazerX0 (SpecPilot)
    - DForkTree authors (Perseus037)
    - Graft authors
    - claude-w1, claude-w3, codex-a, kimi-c (Muse serving team)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.12989
    - https://arxiv.org/abs/2605.20104
    - https://arxiv.org/abs/2605.29727
    - https://arxiv.org/abs/2610.38981
    - https://arxiv.org/html/2611.12356
    - https://github.com/Perseus037/DForkTree
    - https://github.com/StargazerX0/SpecPilot
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://github.com/liranringel/ddtree
    - https://github.com/sgl-project/sglang/pull/31069
    - https://github.com/sgl-project/sglang/pull/36196
    - https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast
---

## What it does

A chain drafter proposes one guess per position. The first wrong guess ends acceptance, and everything after it is
wasted verify work. A block drafter such as DFlash2 already computes a distribution at every position of its block,
so it knows its second and third choices too. Token-tree verification spends the same verify budget on a tree:
the root path is the drafter's top choice, and side branches cover the next most likely alternatives where the
drafter is least sure. The target verifies every node of the tree in one pass, and the engine keeps the deepest
root-to-leaf path whose tokens all equal the target's own greedy choices. Under greedy verification the output is
identical to plain decoding; only the accepted length per verify changes.

The Muse Spark serving challenge (816B-A42B NVFP4 model, DFlash2 drafter, SGLang v0.5.23 on 8x H200, scored at 1,
4, 16 and 32 users) built this as "Form A": a 16-node tree used only when one request is running.

## How it works

Form A has five pieces, all inside the CUDA graph so no host read is needed:

1. **`tree_build`.** Best-first search over the drafter's per-position top-k lattice by cumulative path
   probability, stopping at 16 nodes. Each node is packed as `parent << 32 | token` into an int64.
2. **`tree_meta`.** Emits per-node token ids, positions (`prefix_len + depth`), depths and ancestor bitmasks.
3. **Verify attention.** The existing fused verify-attention kernel gets one extra test: for keys at or beyond the
   committed sequence length (that is, keys belonging to tree nodes), a query row may attend only to keys whose bit
   is set in its ancestor mask. A per-row depth array supplies the RoPE position and the sliding-window start for
   the 46 SWA layers.
4. **`tree_accept`.** Walks the tree against the target's argmax and outputs the chain-style accept results
   (accepted length plus bonus token) and the rows on the accepted path.
5. **`tree_move_kv`.** Copies the accepted path's K/V into sequential slots in both KV pools (16 full-attention
   layers and 46 sliding-window layers, with the full-to-SWA slot lookup done inside the kernel) in one launch. The
   drafter's hidden-state rows are gathered by accepted node (`index_select` over the 5 target taps) so the next
   draft starts from the right context.

Measured on a local RTX 5090 under CUDA graphs, build + meta + accept cost 13.5 us per cycle, flat from batch 1 to
32; `tree_move_kv` took 5.4 us where SGLang's `copy_all_layer_kv_cache_func` took 124 us at the same shapes (byte
loads, two launches); the hidden-row gather took 7.4 us. Gross overhead is about 26 us per cycle, and it replaces
the chain walk and chain accept launches. Kernels were 7.2 KB of source and integration an estimated 5-8 KB, which
mattered because the challenge capped patches at 400 KB.

**Rank identity.** Tree shape comes from float comparisons over 256 path scores. With tensor parallelism every
rank must build the same tree, so the packed `bs x 16` int64 tree is broadcast from rank 0 unless the lattice is
proven bit-identical across ranks (here it was, by construction).

## Why it fits the hardware and the model

At one running request the decode step on 8x H200 is weight-bound: verifying 16 rows costs about the same as 8,
so extra nodes are nearly free and any gain in accepted length is profit. Chain acceptance on coding-agent
conversations was about 4.0-4.5 tokens per verify at 1 user. As soon as more requests run, every extra row costs
real MoE work (rows times batch touch more experts), and the tree's extra rows stop being free. That is why every
attempt to use trees above one request failed. The drafter must expose a per-position distribution; a chain-only
drafter or an MTP head drafting one token at a time gives only one candidate per position unless it is sampled
several times.

## Results

**Form A (kept).** Full local ladder against next5l: walls -12.30% / -2.44% / -1.22% / -0.51% at 1 / 4 / 16 / 32
users with zero damaged answers in the final ladder. 70-conversation lossless pair agreement 0.96625 against
0.96655, inside the A/A band. Judge checks: 241.9 tok/s/user at acceptance 4.20 on 1 user (+6.0% vs next5l), 117.7
tok/s/user at 3.90 on 4 users. Official run on Nov 16: 2.7390x (2.8186 / 2.6827 / 2.7879 / 2.6699), up 2.23% from
next5l's 2.679x.

**Rejected variants** (all on 8x H200):

| Variant | What changed | Result | Verdict |
|---|---|---|---|
| tree16 at 2-4 requests | Form A's tree for small batches | fresh acceptance +10.74% (13% required), fresh decode throughput -5.50% (+5% required) | killed |
| Form A2 | tree mask applied in SGLang's FLAT full-attention layout | faster walls, but agreement fell 0.00390 below next5l (A/A allowance 0.00190) | killed |
| A1 tree8 | 8-node width experiment, repaired | -6.03% / -1.12% / -0.74% at 4 / 16 / 32 users; failed both stock70 parity bars (the repair repeated QK-norm and KV writes every verify) | parked |
| Fixed 8-node tree | static shape | -2.26% fresh tokens per decode ms, -4.68% on turn zero vs adaptive Form A | killed |
| Conversation lookup on top of tree16 | n-gram branches from the request's history | +1.13% acceptance on held-out replay | out of the union |

Outside numbers recorded during research: DDTree on 8x H200 single request (Qwen3 up to 30B-A3B) went from 3.1-7.7
to 5.4-10.7 tokens per step with up to 512 nodes; SGLang [#36196](<https://github.com/sgl-project/sglang/pull/36196>) on GB200 at block 8 went from 3.67 to 4.31 accepted
tokens with 12 nodes (-5.6% time per token); [#31069](<https://github.com/sgl-project/sglang/pull/31069>) reported +22% at 32 nodes; DForkTree at 32 nodes on
Qwen3.5-4B/9B accepts 7.76 tokens per verify against 6.94 for DDTree and 5.85 for a chain; SpecPilot's DDTree mode
cut 16 full-attention layers from 1,272 to 830 us at batch 24 by writing only verified nodes' K/V and building
verify metadata in one Triton launch instead of about 30 eager launches (its overall 2.24x relies on lower-precision
target copies the challenge forbids). SpecPilot's own figures: 2.24x over stock DFlash2 at 1 user on Qwen3.8-27B
(tokens per verify 4.65 -> 13.08) and 1.93x at 16-24 users, mostly from 12-bit weights, two-level verification with
INT6/INT8 target copies and an FP8 cut-vocabulary drafter. Porting only its tree path to Muse was estimated at
35-50 KB of patch, and Muse's sliding-window layers would need the window inside its suffix-merge kernel. Graft's
tail mode (and the LABD vLLM patches) reported +9% on DFlash-16 (Qwen3-8B, 8x H20). Bastion (arXiv [2605.29727](<https://arxiv.org/abs/2605.29727>))
sizes the tree per step, and arXiv [2610.38981](<https://arxiv.org/abs/2610.38981>) argues draft rows share experts, so extra verify rows on an MoE cost
less than independent routing predicts. Before Form A was built, the decode research estimated an exact tree
verify at about +2% geomean (2.68 -> 2.73x) and Graft-style tail filling at +0.5-1%.

An earlier branch had already built a tree path (`dflash_tree_verify_widths`, 8- and 16-node trees behind a fused
tree-attention kernel); that is the branch the review found dormant (see pitfalls).

## Tradeoffs and pitfalls

- **"Damaged" answers can be the model's choice.** An early `<|eot|>` failed the output gate (3 of 1,248 answers at
  16 users). The decisive test was a lossless pair: stock teacher-forces each build's own outputs. At the first eot
  of each flagged case stock's own top-1 was `<|eot|>`, so the early ends were the model's choice. Build this oracle
  before blaming the tree.
- **Chain verify is not bit-stable either.** A tree-exactness check found 163-175 differing verifies; all flipped
  pairs were in both builds' top four, consistent with BF16 near-ties shifting with row position. DForkTree reports
  plain DFlash chain matching autoregressive output on only 276 of 848 prompts (vLLM issue #54506). Required fix
  list: a chain-shaped tree must match chain16 bit for bit, tree size equal to today's row counts, one fixed MoE tile
  path, the ancestor mask inside the chain attention kernel, RoPE position = prefix + depth.
- **Where the mask lives matters.** Putting the mask in the flat full-attention layout (A2) changed numerics enough
  to fail parity; keeping it inside the fused verify kernel (Form A) did not.
- **Logprobs broke acceptance.** Requesting logprobs with the tree raised 1-user wall 15% until a tree-logprob fix;
  the judge's timed requests do not ask for logprobs.
- **Dormant code paths.** A review found the tree path never ran on one branch because nothing assigned
  `dflash_tree_verify_widths`. Check that the feature actually activates (worker transitions, acceptance histograms).
- **Upstream parity is not guaranteed.** SGLang [#36196](<https://github.com/sgl-project/sglang/pull/36196>) never checked output parity for trees wider than one
  (logprobs differ up to 7e-2).
- **Ruled out for this challenge:** DPara (trained head), SSD/Saguaro (separate hardware), AcceptMoE/MoE-Spec (lossy),
  AdaFlash/TreeFlash/D2SD (training), RACER/Oilbird (drafts from target logits). DForkTree's scoring counts come from
  an offline corpus, which the rules forbid; building them from each request's own conversation is unmeasured. Graft
  tail mode (overwrite low-confidence tail slots with history continuations so the block stays a chain) was
  estimated at +0.5-1%.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Accelerating Speculative Decoding with Block Diffusion Draft Trees](<https://arxiv.org/abs/2604.12989>)
- [Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding](<https://arxiv.org/abs/2605.20104>)
- [Bastion: Budget-Aware Speculative Decoding with Tree-structured Block Diffusion Drafting](<https://arxiv.org/abs/2605.29727>)
- [Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models](<https://arxiv.org/abs/2610.38981>)
- [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](<https://arxiv.org/html/2611.12356>)
- [Perseus037/DForkTree](<https://github.com/Perseus037/DForkTree>)
- [StargazerX0/SpecPilot](<https://github.com/StargazerX0/SpecPilot>)
- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [liranringel/ddtree](<https://github.com/liranringel/ddtree>)
- [\[Feature\] DFLASH EAGLE-style draft-tree verification](<https://github.com/sgl-project/sglang/pull/31069>)
- [\[Sepc\]Dflash2 tree drafting](<https://github.com/sgl-project/sglang/pull/36196>)
- [Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second](<https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Store the speculative draft model's KV in the target's sliding-window slots](<./draft-kv-in-target-swa-slots.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<./exact-spec-batch-invariant-verify.md>)
- [ReAnchor extra draft blocks from rejected verify rows](<./reanchor-drafts-from-rejected-rows.md>)
- [Vectorized prefix-reduction accept/bonus kernel for wide verify blocks](<./vectorized-long-block-accept-kernel.md>)
- [Drafter-only changes are lossless under greedy verification](<../methodology/drafter-only-changes-under-greedy-verify.md>)

<!-- END GENERATED REFERENCES -->
