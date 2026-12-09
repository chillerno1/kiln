---
id: ledger-audit-against-receipts
name: Audit the experiment ledger against primary result receipts
category: methodology
secondary_categories: []
summary: Before a lineage or experiment ledger replaces its archive or drives the next plan, have an
  independent agent check every number and every disposition word against the primary JSON receipts,
  judge records and git, and list kills that rest on predicted rather than GPU-measured numbers for
  re-test.
hardware:
  - n/a (process); results came from H200 serving runs
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (serving challenge)
bottleneck: other
related:
  - retro-prediction-ledger-assumption-citations
  - dead-end-map-of-killed-levers
  - predict-confirm-kill-lever-budget
  - independent-critics-before-code
  - aa-calibrated-keep-rule
  - local-judge-replica
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: ~640 numbers checked (~520 against judge, Lium run data, hashes and git), 24 corrections;
      official best was 2.6793 (next5l), not the stale 2.527
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: 42 kill or hold rows found to rest on predicted, not GPU-measured, numbers; listed as
      re-test leads
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: "14 items: 10 match, 2 partly verifiable, 2 mismatches (a 20,480-token chunk result recorded
      as Held where the primary verdict was KILL; a pairing entry marked Killed whose omitted arm
      cleared the 6% bar)"
lineage:
  origin: Original to the Muse serving Supervisor's practice (Nov 15-17 2026), run as independent
    audit subagents; no outside source.
  credit:
    - the project team
    - Muse serving Supervisor and its audit subagents
  confidence: high
  source_urls: []
---

## What it does

Long optimization campaigns keep a ledger: every lever tried, its number, and a disposition word (kept, killed,
parked, held). The ledger becomes the team's memory and decides what never gets tried again. It also drifts. Numbers
get copied from notes rather than receipts, statuses go stale as new runs land, and a "killed" can rest on a model's
prediction rather than a measurement. The audit checks the ledger line by line against primary evidence before it is
trusted, and separates kills that were measured on a GPU from kills that were only predicted.

## How it works

The Muse serving Supervisor ran three audits, each by an independent subagent that had not written the ledger.

1. **Rank the sources by authority.** The Nov 15 audit used, in order: the judge (`okc serve status` for all 18 jobs,
   with saved `checks/*.json` copies confirmed byte-identical in the fields used); the run records on the rented
   node (`runs/<run>/gauntlet/run.json` wall times, cycle p50, acceptance; `mem.json` peaks; recomputed
   damaged-answer counts by rerunning `final_check.py` on the same run directories); then the developers' notes,
   decision files, candidate diffs (sha256 and size recomputed) and git objects.
2. **Check every number.** About 640 numbers in `LINEAGE.md`, about 520 of them against judge results, run data,
   hashes and git, the rest text-verified against owners' notes. Each correction names the ledger line, the quoted
   text, the right value and the source file.
3. **Check every disposition word against its own evidence file.** "Killed" where the source says shelved, "Held"
   where the primary verdict was KILL, "Kept as cleanup" next to a 1-user wall up 45.28% without the note that
   explains it. Flag family-level verdicts ("expert TP ruled out") that rest on one implementation's kill, and
   entries that give different states for closely related work.
4. **Separate predicted kills from measured kills.** A second audit (Nov 16) extracted every kill or hold row whose
   number came from a model, simulation or oracle rather than a GPU run: 42 rows, written to a JSONL of re-test
   leads with the ledger's exact verdict word and a note on which part was predicted.
5. **Spot-check drafts before they replace the archive.** The Nov 17 audit sampled 14 claims in the new draft and
   compared each with its primary JSON.

## Why it fits the hardware and the model

This is process, not hardware. It pays most when scored runs are scarce (the serving challenge allowed about three
official checks and one scored run a day in the team's plan) and when many agents write to one ledger in parallel,
so each entry's provenance is far from the reader.

## Results

The Nov 15 audit found 24 corrections. The most important: the ledger's headline "official best 2.527x" was stale
twice over (speed3 had scored 2.5694 on Nov 14 and next5l 2.6793 on Nov 15, per-load 2.5883 / 2.7071 / 2.7500 /
2.6744); a row said a trim build was armed for Nov 14 when it was never submitted; section 2 had no rows for the two
officially scored builds; five 1-user judge figures were labeled raw ratios when they were at-stock-point values; a
memory peak was 131.27 GB, not 131.24 GB. Most of the ledger held up: 20 of 28 lineage rows, 33 of 40 serving-table
rows and all 27 sha/size pairs and git commits matched.

The Nov 16 audit listed 42 predicted kills. Examples: compact verify (from SGLang #46190: oracle +6%, realistic +2-3%
before costs, an FA3 fallback adding 2.4 ms/cycle at 32 users), an all-reduce fused into the norm-residual boundary
(TP4 exact test 0.26 us, 0 at 16/32 rows; TP8 predicted at most 0.06 ms/cycle), and later-turn rows mixed into
verify (+0.04, from a simulation that inflated the stall count).

The Nov 17 spot-check of `LINEAGE-draft-1117.md` found 2 mismatches in 14 items: a 20,480-token chunk result
recorded with the wrong sign ("Held" while the primary quick verdict was KILL and the stock70 audit failed), and a
two-stream pairing entry marked "Killed because both missed 6%" whose omitted arm (8.46% / 7.46%) cleared the 6%
bar. Verdict: the numbers were reliable against primaries, but both entries had to be fixed before the draft
replaced the archive.

## Tradeoffs and pitfalls

- Line-number citations into notes files rot when those files grow at the top. Measured shifts in this audit were
  +2,171 to +2,901 lines within days. Cite a section heading or a git commit instead.
- A kill is only as good as its number. Predicted kills should be labeled as such in the ledger so they can be
  re-tested when conditions change.
- Family verdicts need family evidence. One implementation's failure does not rule out a technique, especially when
  the organizer explicitly allowed it.
- Holds for a missing test (no low-load run yet) are legitimate but should say so, so they are not read as failures.
- Some figures can only be text-verified (rounded in a board message, raw JSON not re-read); mark them.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Independent critic review before implementation](<./independent-critics-before-code.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Private local judge replica](<./local-judge-replica.md>)

<!-- END GENERATED REFERENCES -->
