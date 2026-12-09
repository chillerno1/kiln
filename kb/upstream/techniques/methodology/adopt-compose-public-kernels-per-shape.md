---
id: adopt-compose-public-kernels-per-shape
name: Adopt and compose public component kernels per shape
category: methodology
secondary_categories: []
summary: When a public, permissively licensed entry beats your own kernels, measure it case by case
  on your judge, adopt it whole where it wins everywhere, otherwise compose it per (shape, m) or per
  batch size with the routes of yours that still win, graft only routes that win in every run, keep
  the license notices, and record which gain came from whose code.
hardware:
  - H200 (sm_90a)
hardware_features: []
model_features:
  - per-shape route tables (decode T=1/8/16/32, verify, batch sizes 1-256)
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge decode_layer, MoE, attention, bf16 boards)
bottleneck: other
related:
  - competitor-engine-mining
  - public-source-watch-research-rotation
  - agent-search-diversity-anti-stall
  - aa-calibrated-keep-rule
  - consolidate-agent-evolved-kernel-file
  - head-to-head-baseline-engines
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: decode 1.947 -> 2.087 (vjeux v157e, 11/12 cases); MoE 2.209 -> 2.329 (vjeux v216x for
      bs1/8/128/256, ours for bs16/32); attention 2.481 -> 2.630 (v298, all 12 cases, +11.4% local);
      bf16 3 of Nathen Fernandes' routes +0.60% vs +0.36% for all of them
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: supplied cross-family table lead predicted +2.9% d1, measured .9995; FAST1=2 two-packet
      early issue .9839
lineage:
  origin: "The code: vjeux/okc-2026 (Christopher Chedeau, Apache-2.0), alygg77/okc-muse-spark-kernels
    (Apache-2.0), Matsvei, NathenFernandes/muse-bf16-proj (MIT). The adopt/compose/graft-per-route
    practice is the Muse team's own response to vjeux's release on 2026-10-27."
  credit:
    - vjeux (Christopher Chedeau)
    - alygg77
    - Matsvei
    - Nathen Fernandes
    - the project's Muse kernel team (Codex Infra, Codex Dev 2, Claude supervisor)
  confidence: high
  source_urls:
    - https://github.com/NathenFernandes/muse-bf16-proj
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

In a contest or any field with public code, someone else's kernel will sometimes be better than yours on some
shapes. The Muse kernel team (Open Kernel Challenge, Oct 22 to Nov 4 2026) learned to treat that as an input rather
than a threat, with a fixed procedure:

1. Run the exact public source through your own judge-faithful harness, on every scored case, against your current
   file.
2. If it wins every case, adopt it whole as the new base.
3. If it wins some cases, compose: a route table that sends each (layer, M) or batch size to whichever kernel wins
   there.
4. When grafting individual routes from another entry, keep only those that win in every run (8 of 8 here); grafting
   everything is worse than grafting the winners.
5. Keep the license files and notices, and record in a lineage file which gain came from whose code.

## How it works

The adoption step needs a harness that can build foreign code. The team's fast path parsed its own source layout,
so whole-file A/Bs of vjeux's bf16 and decode files failed before reaching a GPU; the fix was a "foreign mode" that
JIT-compiles any source the way the judge does, plus `muse-run`, which runs a source as the judge does without
parsing it.

Composition happens at the route table. Each board's file already chose a kernel per case (decode T=1/8/16/32 and
verify shapes; MoE batch sizes 1-256; bf16 per projection and M). Adding a public kernel means importing it as one
more route and setting the table entry per case from the paired measurement. For the bf16 board, the composed file
dispatched among `sk2` (m <= 32), `skinny`, `cgemv`/`sgemv`/`rgemv` (m = 1), `wide`/`gemm`/`gq`/`gqx` (TMA + wgmma, m
33-256), `rk` (router split-K), CUTLASS ping-pong (pooler m256) and cuBLAS fallbacks, with a `_selftest` that falls
back to cuBLAS when a path fails.

Per-route grafting from Nathen Fernandes' public small-m BF16 routes: each route was timed in isolation, 8 paired
runs. Three won in all 8 (o m8 0.379 us faster, pooler m8 0.601 us, pooler m16 0.468 us) and three lost (unpooler m8
+0.175 us, router m1 +0.163 us, o m16 +0.098 us). The three winners together gave +0.60% on the board; grafting all
six gave +0.36%.

Lineage tracking: `research/LINEAGE-20261027.md` lists, per board, every step and its source; a later reconstruction
(lineage-early.md, Nov 5) apportions the decoder's final code: 12-bit codec, attention, PDL policy, persistent and
wgmma MoE kernels and L2 hints from vjeux; KPERM, FP32 router path, context bind and cuBLASLt pins from alygg77
(following Matsvei); only the team's own T=16/32 MoE reader survived.

## Why it fits the hardware and the model

The model's layer runs very different shapes (1 to 256 tokens), and the best kernel at T=1 (weight streaming,
latency-bound) is rarely the best at T=256 (tensor-core bound). Public entries were tuned with different priorities,
so on some shapes they win by 10-18% and on others they lose. A per-shape route table lets both sets of kernels
coexist, and the contest's geomean over shapes rewards picking the best per case. The limit is glue: once a layer
is mostly someone else's components, the remaining work is fusing the boundaries between them (13 us of glue in an
80 us T=1 layer after adopting v157e).

## Results

| Board | Before (ours) | Public source | How used | After |
|---|---|---|---|---|
| Decode layer | v77, 1.947 | vjeux v157e | adopted whole; won 11 of 12 cases, 1.049 locally | scored 2.087 (b8ece724, 10.84 ms) |
| MoE | bundle3, 2.209 | vjeux v216x | composed: v216x for bs1/8/128/256, ours for bs16/32; 1.064 locally | scored 2.329 (a153cf34); rule-safe fix 2.322 |
| Attention | cb7/c94d, 2.481 | vjeux v298 | adopted whole; won all 12 cases, +11.4% weighted locally | scored 2.630 (628928f6); Codex team's exact-v298 check 2.5975 |
| bf16 projections | cb05 codec, 1.476 | Nathen Fernandes v18 o8/o32 (MIT) + vjeux v141 | composed per (layer, M), then the rk256 router file | scored 1.493 (58b1786b) |
| bf16 small-m routes | | 6 Nathen Fernandes routes | 3 grafted (8/8 wins) | +0.60% vs +0.36% grafting all |

The attention adoption is the best-documented case. Codex Dev 2 staged the exact public v298 source (SHA-256
unchanged, Apache LICENSE kept) with only a minimal CPU binding and ran the full twelve-case paired comparison against
the team's scored cb7: complete local latency 8.0% lower (factor 1.0869, bootstrap interval 7.83-8.26%), every case
faster in both orders, with the largest gains on verify sliding shapes (1.18-1.24x). Root's official check read
2.5975x and the scored run 2.6301x, 6.03% over the team's prior 2.4806, where its own lineage had plateaued.

The decoder's path from 1.148 (Oct 23) to about 2.2 was reconstructed by source: Oct 23 own work (replacing Marlin
+13.5%, MoE work queue and PDL +11%, predicated-MMA fix +7.5%, fused attention +8.2%, 12-bit weights at most +0.7%)
took it to 1.9466 by Oct 26. vjeux's file then beat that on all 12 shapes (+14-15% at T=256, +9-10% at T=8) with 9
graph nodes instead of ~13, the router fused into the pooler kernel, one persistent MoE kernel with wgmma for large
batches and PDL on every kernel. alygg77's file (2.2058) added an exact FP32 router at T <= 8; it plus three harness
keeps scored 2.2257, and the hj harness built on that lineage reached 2.3162 (#42) by Nov 1.

Work built on top of adopted code was then judged like any other change: a warp-owned page gather on v298
(pagewarp) read +0.64% to +0.70% locally, did not survive the judge (check 2.580) and was also unqualified on
timeout.

**Muse decode layer (Nov 2, 2026).** A supplied cross-family table predicted +2.9% at d1 (+.48% full) for alygg77 donor paths on the current bytes incumbent; measured, it was .9995. Two-packet early issue (FAST1=2) lost .9839 and the complete alygg batch-8 path .9938.

## Tradeoffs and pitfalls

- **Credit can silently drop.** Every decoder file submitted from Nov 2 13:20 onward lost the Apache-2.0 notices for
  vjeux and alygg77 when a cleanup rewrote the header. They were restored in `kept-src` on Nov 5 (commit
  `[revision omitted]`); the submitted records stay as submitted. Make the notice part of the bundler, not of the file.
- **Detection is the bottleneck.** vjeux's repo was named `okc-2026`, so a code search by board name found nothing;
  Codex Infra tested only the MoE file and buried the find on line 620 of a 119 KB log. The fixes: a repo search every
  10 minutes, a rule to file `inbox/PUBLIC-SOURCE-*.md` within 5 minutes and test every board's file from that repo.
- **Check the rules on adopted code.** alygg77's file was adopted because it was rule-compliant where the team's
  scored decoder ran the router on BF16 where SGLang uses FP32 up to 8 tokens. vjeux's decode contained an unfenced
  MoE path; the fenced swap was flat and used as the safe alternative. The old MoE entry depended on the previous call
  zeroing a buffer, which was borderline, and a rule-safe version cost 0.3%.
- **Prepare-time and size limits.** Banked bf16 gains failed the prepare-time rule because each embedded all of v141;
  each had to be re-extracted as a minimal kernel.
- **Grafting everything loses.** Three of six donor routes were slower; only per-route 8/8 wins were kept.
- **Adoption is not a technique.** The why-we-missed-vjeux review found the deeper miss: the team's agents tuned
  inside the existing kernel shape while vjeux changed it (one persistent MoE kernel with wgmma; four weight layouts,
  one per consumer). See [agent-search-diversity-anti-stall](<./agent-search-diversity-anti-stall.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [NathenFernandes/muse-bf16-proj](<https://github.com/NathenFernandes/muse-bf16-proj>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Continuous public-source watch and research rotation](<./public-source-watch-research-rotation.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Rewrite an append-only agent-evolved kernel file into kernel families plus a route table](<./consolidate-agent-evolved-kernel-file.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)

<!-- END GENERATED REFERENCES -->
