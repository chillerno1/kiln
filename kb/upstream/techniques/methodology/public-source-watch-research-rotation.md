---
id: public-source-watch-research-rotation
name: Continuous public-source watch and research rotation
category: methodology
secondary_categories: []
summary: Poll GitHub repo search, upstream PRs, X and contest write-ups on a schedule, file any
  public source that beats a board within minutes and A/B it, and end every research pass with at
  least one costed hypothesis tied to a profile gap.
hardware:
  - any
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (Muse Spark challenge model)
bottleneck: other
related:
  - competitor-engine-mining
  - adopt-compose-public-kernels-per-shape
  - audit-stock-sglang-levers
  - reference-engine-numerics-and-byte-accounting
  - agent-search-diversity-anti-stall
  - contest-process-lessons
  - profile-on-real-hardware-first
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-27
    result: after vjeux/okc-2026 sat ~2 h unnoticed while beating all four scored boards (decode layer
      +7.1%, MoE +5.2%, attention +4.0%, bf16 +1.7%), gh repo search every 10 min plus a 5-minute
      filing rule
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: "found sgl-muse-mega token tree, LMSYS window-16 evidence, InferenceX flag recipes and
      upstream PR ports (#45015, #45895, #48144); 'watch-only' passes banned"
lineage:
  origin: "Original to the project's Muse teams: the watcher came from the Supervisor's post-mortem on
    missing vjeux's public kernels (2026-10-27); the research-pass rules are the project team
    directives of 2026-11-14 ('Research paths should almost always find something'; 'TensorRT, vLLM
    is all legacy code. You need to find new code.')."
  credit:
    - the project team
    - Muse Supervisor
    - Christopher Chedeau (vjeux) whose release triggered the rule
  confidence: high
  source_urls:
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4296
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://github.com/vjeux/okc-2026
    - https://x.com/Vjeux/status/2115117930233171981
---

## What it does

In a fast-moving field (a public kernel contest, a newly released model), someone else's public code can beat
yours on any morning. This method has two parts. A watcher polls public sources on a fixed schedule and raises an
alert on anything new, and a written rule says that whoever sees a public source that beats a board files it within
5 minutes and A/Bs it on every board it covers. Separately, each scheduled research pass works one structural
question tied to a current profile gap and must end with at least one hypothesis that has a mechanism, an estimated
gain, a kill test, an owner and a source.

## How it works

**Watcher.** `[local path]` runs under the Supervisor's Monitor and prints one line per event worth
reacting to. Its `new_repos()` runs `gh search repos <query> --updated >=<3 days ago>` for each of ten challenge
keywords (`okc kernel`, `okc muse`, `okc h200`, `kernel challenge`, `openkernelchallenge`, `muse spark kernel`,
`muse_moe`, `muse_bf16`, `muse_decode`, `muse_attention`), keeps public repos it has not seen (persisted in
`okc-xscan/repos-seen.txt`, skipping `the project team/*`), and reports name, license and description. Repo search is used
deliberately: code search indexes new repos hours late, and a repo's name need not contain the board's name.

**Filing rule.** Any agent that finds public source beating a board writes `inbox/PUBLIC-SOURCE-*.md` within 5
minutes and A/Bs every board in that repo, not only the one it was looking at.

**Research rotation.** Each research wakeup does a 2-minute watch check, then one structural question tied to the
current profile gaps. It searches papers, merged PRs across serving engines, vendor docs, X and Google, maps each
idea to a rule, and ends with at least one hypothesis: mechanism, estimated gain, kill test, owner, source. If an
angle comes up empty, the pass switches angles. Usage limits shrink a pass's scope but never turn it into a
watch-only pass. Findings land in `serve/research/live/INTEL.md` and per-topic files; upstream PRs are tracked in
`serve/research/upstream-levers.md` with what is upstream, what is not, and the port cost.

**Where to look.** the project's 2026-11-14 rule: favor recently created or pushed GitHub kernel repos, contest write-ups
(OKC, GPU MODE), ThunderKittens, Mirage and new FlashInfer/DeepGEMM work over mature engines such as TensorRT-LLM and
vLLM.

## Why it fits the hardware and the model

Nothing here depends on hardware. It pays off when many competent people work on the same model and hardware at
the same time (the Open Kernel Challenge on H200, the Muse serving track), so the best public result moves daily.

## Results

- **The trigger (2026-10-27).** vjeux published single-file entries for all five boards at 06:55 PT. On each of the
  four boards the team scored, vjeux's entry was ahead: decode layer 2.086 vs 1.947 (+7.1%), MoE 2.3245 vs 2.209
  (+5.2%), attention 2.581 vs 2.481 (+4.0%), bf16 1.501 vs 1.476 (+1.7%). Codex Infra found the repo within ~45
  minutes but mentioned it only on line 620 of a 119 KB log and tested only the MoE file. The Supervisor's own GitHub
  research used `gh search code` with board names such as `muse_moe_w4a16`; the repo was named `okc-2026`. The team
  saw it about two hours late. Later attention, decode-layer, MoE and bf16 bases were rebuilt on vjeux's files.
- **Finds after the rule (muse-serving):** vjeux's grouped MoE, the organizers' `sgl-muse-mega` token-tree
  reference, LMSYS window-16 evidence, InferenceX SGLang flag recipes, and ports of upstream PRs #45015 (pooler and
  unpooler column split), #45895 (DFlash draft `fc` split over TP) and vLLM #48144.
- **The pass rule (2026-11-14).** After three "watch pass, no change" results in a row, the project team: "This is unacceptable.
  Research paths should almost always find something." The Supervisor had cut research to change detection to save
  usage on 2026-11-13; change detection finds nothing by design.

## Tradeoffs and pitfalls

- **Finding is not escalating.** The 2026-10-27 miss was partly a find buried in a long log. The 5-minute inbox rule
  fixes escalation; the A/B-every-board rule fixes partial use.
- **Code search lags; repo search doesn't.** Search repos by contest keywords and sort by creation or push date.
- **Your harness must be able to build foreign code.** The Muse fast path parsed only the team's own source layout,
  so whole-file A/Bs of vjeux's bf16 and decode files failed before reaching a GPU.
- **Agents tune inside the existing shape** (LESSONS 66). vjeux won by changing the shape: a persistent one-kernel
  MoE with wgmma and several weight layouts, a decode layer composed from board winners, swap-AB wgmma replacing
  cuBLAS. One failed attempt does not close a structural idea, and when a component board improves, compose its
  winner into the layer the same day.
- **Licenses govern copying code, not ideas.** Research reads unlicensed repos, write-ups and papers; developers
  re-implement techniques in their own code and never copy line for line. An unlicensed find is never skipped for
  that reason.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Muse Spark AgentX: tune SGLang recipes / Muse Spark AgentX：调整 SGLang 配方](<https://github.com/SemiAnalysisAI/InferenceX/pull/4296>)
- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Post by @Vjeux](<https://x.com/Vjeux/status/2115117930233171981>)

## Related techniques

- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Adopt and compose public component kernels per shape](<./adopt-compose-public-kernels-per-shape.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<./audit-stock-sglang-levers.md>)
- [Study the model vendor's reference engine for exact numerics, KV formats and per-token byte/FLOP accounting](<./reference-engine-numerics-and-byte-accounting.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [Contest process lessons: deletion ceilings, random pads, many variants per session](<./contest-process-lessons.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)

<!-- END GENERATED REFERENCES -->
