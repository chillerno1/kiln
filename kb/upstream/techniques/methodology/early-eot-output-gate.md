---
id: early-eot-output-gate
name: Per-request early-EOT output gate vs stock
category: methodology
secondary_categories: []
summary: Block a serving build that ends answers early (a run of 32 or more <|eot|> or other special
  tokens under ignore_eos) more often than stock on the same box at the same load, plus 2, or at all
  at 1 user, or whose mean usable answer length falls below 0.85x stock's; teacher-forced agreement
  cannot see these faults because it never runs the decode path.
hardware:
  - any (measurement practice); used on H200 TP8 nodes
hardware_features:
  - NVLink multicast (the exact path must be tested on TP8)
model_features:
  - special-token ids >= 200000
  - <|eot|> = 200008
  - ignore_eos load tests
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: quality
related:
  - teacher-forced-reference-accuracy
  - teacher-forced-ab-decode-timing
  - correctness-soak-failure-rate
  - golden-reference-kernel-parity-gates
  - drafter-only-changes-under-greedy-verify
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: caught FAR fused finalize (4 of 13 1-user requests damaged), W1 Form A (3/1248 16-user
      answers ending early), deferred greedy sync standalone (3/1248), speed3pack serving arm (1
      damaged 1-user answer), next5j coarse MoE (3/416 at 32 users)
lineage:
  origin: "Original to the Muse serving team: Dev C wrote output_gate.py on 2026-11-14 after speed2's
    1-user arm on lium-8x-seoul ended answers early while teacher-forced agreement passed; the
    Supervisor set the stock-relative thresholds the same afternoon."
  credit:
    - Muse serving Dev C
    - Muse serving Dev A (found the FAR fault)
    - Supervisor session
    - the project team
  confidence: high
  source_urls: []
---

## What it does

The Muse serving track's main correctness gate was teacher-forced (tf) agreement: push stock's transcript through the
candidate's prefill/extend path and compare token predictions. That never exercises the decode-only path a speculative
server uses for small batches. The output gate checks what the server actually generated, request by request, against
stock run on the same container at the same load. It looks for one specific failure: an answer that ended early.

## How it works

Load tests run with `ignore_eos`, so a model that finishes its answer keeps emitting `<|eot|>` (token 200008) until
`max_tokens`. A damaged request is one whose `output_token_ids` contain a run of 32 or more identical special tokens
(id >= 200000), `<|eot|>` included. The core of `output_gate.py`:

```python
SPECIAL_MIN, RUN_MIN, EOT, EOT_RUN = 200000, 32, 200008, 32
def request_stats(ids):            # (damaged, usable_len)
    run, prev = 0, None
    for i, t in enumerate(ids):
        run = run + 1 if (t == prev and t >= SPECIAL_MIN) else (1 if t >= SPECIAL_MIN else 0)
        prev = t
        if run >= RUN_MIN or (t == EOT and run >= EOT_RUN):
            return True, i - run + 1
    return False, len(ids)
```

Usable length is the number of tokens before the first damaged run, else the full output. At each load (1, 4, 16, 32
users) the gate FAILs when:

- damaged requests exceed the same container's stock count at that load + 2;
- any damaged request appears at 1 user;
- mean usable length is below 0.85x the same container's stock mean at that load (this catches early stops that end
  some other way).

It also validates each row (status ok, ids a list of non-negative ints, length equal to `output_tokens`) and runs
inside `final_check`, blocking VERDICT SWAP. A companion lesson requires a TP8 test of the exact path, NVLink multicast
included; a TP4 rig without multicast proves nothing about it.

## Why it fits the hardware and the model

Speculative servers switch kernels by batch size: Muse's FAR fused finalize ran only at 16 tokens or fewer on TP8,
which is every 1-user verify step. Any fault there is invisible to a prefill-path check and to aggregate speed
numbers. Comparing with stock on the same box matters because stock itself ends answers early at 16 and 32 users (runs
up to 163 tokens), but not at 1 and 4.

## Results

| build | what tf said | what the output gate found |
|---|---|---|
| speed2 / FAR fused finalize (Nov 14) | PASS | 4 of 13 1-user requests stopped early, runs of 136-165 `<|eot|>`; acceptance 1.20-1.34 on those requests |
| W1 Form A (Nov 16) | gate reader called PASS on walls, cycles, memory, acceptance | 3/1248 16-user answers ended early, 90-160 `<|eot|>` (limit 2; next5l 0/1248), after two judge checks were spent |
| deferred greedy sync, standalone | - | 3 of 1,248 answers damaged at 16 users; held (the combined next5l passed) |
| speed3pack serving arm (batched W4A16 packing, kept for startup) | - | one damaged 1-user answer; serving arm held |
| next5j coarse-only MoE + empty-work return | passed short timing and transition checks | 3 of 416 answers damaged at 32 users, above the allowance of 2; held |

Later the team checked whether flagged runs were the candidate's fault. A stock teacher-forced attribution of both AF
16-user transcripts (1,248 requests each) found stock's own top-1 predicts EOT at 18 of 18 long-run onsets under the
recorded prefixes, so some early EOTs were the model's own choice given that history (diagnostic only; the gate was not
changed).

## Tradeoffs and pitfalls

- Runs of exactly 3 `<|eot|>` are normal for stock and candidates alike (p50 run length 3 over 1,300+ requests), so
  the Supervisor's earlier run-of-3 count (`checks/eot-check.py`) was mostly noise. Long runs are the signal.
- Pairs of the formatting specials (200007, 200022, 200023) are normal and must not be flagged.
- tf is never again the only correctness gate on a decode path (LESSONS 98).
- A gate reader that reads speed must also print the output gate line, and the Supervisor must see it before PASS
  (LESSONS 113): "Ask 'output gate?' before any release, check or arming."
- An acceptance-collapse that the normalized speed prediction calls "luck" may be damage; check outputs first.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Correctness soak tests to estimate official failure rate](<./correctness-soak-failure-rate.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Drafter-only changes are lossless under greedy verification](<./drafter-only-changes-under-greedy-verify.md>)

<!-- END GENERATED REFERENCES -->
