---
id: audit-stock-sglang-levers
name: Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)
category: methodology
secondary_categories:
  - serving-system
  - prefill-batching
  - kv-cache
summary: Before writing serving patches, trace every non-fixed stock SGLang flag and every upstream
  PR since the base release to its consumption site, then A/B the plausible ones one flag per arm on
  the real workload; most turned out inert, inapplicable or slower, and the audit found the one
  stock flag that paid.
hardware:
  - 8x H200 SXM (sm_90a) NVSwitch node
  - RTX 4090 (RunPod pod)
hardware_features: []
model_features:
  - 46 sliding-window (2048) layers + 16 full-attention layers
  - DFlash block-diffusion drafter
  - MoE 256 experts top-8
  - hybrid Gated DeltaNet KV blocks of 528-544 tokens (Qwen3.5)
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - Qwen3.5-0.8B
  - Qwen3.8-27B
bottleneck: other
related:
  - swa-kv-pool-ratio-sizing
  - free-out-of-window-swa-slots
  - hicache-writeback-copy-batching
  - hicache-host-kv-pool-sizing
  - large-prefill-chunk-size
  - fa3-split-count-override
  - remove-scheduler-host-collectives
  - pdl-chain-vs-megakernel
  - marlin-moe-tuning
  - contest-rules-gray-area-review
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: Of the stock scheduler flags screened on 8xH200, only --swa-full-tokens-ratio 0.25 was kept
      (priced +1.8% at 32 users); mixed-chunk +0.9% then -0.1%, prefill-decode-interval 16 -5.9%,
      scheduler-recv-interval 4 -6.2%, min-free-slots-delay 1 -1.4%, max-prefill-tokens 8192 -1.2%
      lane score, all rejected
  - project: other:bullettrain
    status: rejected
    date: 2026-10-08
    result: --prefix-match-unit 16 cost 10-15% throughput at 8-32 concurrent on Qwen3.5-0.8B (RTX 4090)
      with no TTFT gain; --stream-interval 10 no gain (1,080 vs 1,247 tok/s at 8, 2,971 vs 3,604 at
      32)
lineage:
  origin: Original to the project's projects as a practice (the Muse serving team's static audit of
    SGLang v0.5.23 and its lane screens; Bullet Train's engine-flag measurements). The flags and PRs
    audited belong to the SGLang project; the outside reference recipes were SemiAnalysis InferenceX
    PRs and facebookresearch/sgl-muse-mega.
  credit:
    - the project team Muse serving team (Dev C, research teammates)
    - project contributors (Bullet Train)
    - SGLang project (sgl-project/sglang)
    - SemiAnalysis InferenceX
    - facebookresearch (sgl-muse-mega)
  confidence: high
  source_urls:
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4296
    - https://github.com/facebookresearch/sgl-muse-mega
    - https://github.com/sgl-project/sglang
    - https://github.com/sgl-project/sglang/pull/46818
    - https://github.com/sgl-project/sglang/pull/47010
    - https://github.com/sgl-project/sglang/pull/47985
---

## What it does

A serving engine such as SGLang ships dozens of scheduler and memory flags and merges speedup PRs every week. Before
writing kernels or patches, a cheap first pass is to find out which of those already-existing levers can move the
target workload. The technique has two halves. A static audit reads the engine source to trace each flag to the
place it is consumed, and each upstream PR to the code paths it touches, and sorts them into inert, inapplicable to
this model or GPU, unsafe for correctness, and plausible. Then each plausible flag runs as its own arm against
same-box stock on the real benchmark, one change per arm.

In the Muse Spark serving challenge (8x H200, SGLang v0.5.23, a 816B-A42B NVFP4 MoE with a DFlash2 drafter, scored at
1/4/16/32 users on ~75-95K-token multi-turn conversations), the audit found that almost every stock knob was dead or
lost under the judge's scoring, and found the one that paid (`--swa-full-tokens-ratio 0.25`). It also kept the team
from porting upstream PRs that were EAGLE-only, Blackwell-only, already covered by its own patch, or worth
microseconds at 32 requests. Bullet Train, the project's fine-tuning and serving product, ran the same kind of check on two
engine flags for small Qwen3.5 models and rejected both.

## How it works

**Static pass.** The Muse research teammate read `serve/kit/sglang` (v0.5.23, a shallow single-commit checkout, so
"is this in the base" was decided by reading code and GitHub's compare API rather than `git log`). For every flag the
rules leave open (`serve/kit/flags` lists the fixed ones), the audit records the definition file and line, where it
is read, and what that means for TP8/EP8 with 80K prompts at greedy decoding. Findings that only reading code could
produce:

- **Inert flags.** `--num-continuous-decode-steps` has no reader in v0.5.23 (only its definition and the field
  ordering mention it). `--speculative-num-steps` and `--speculative-eagle-topk` are forced to 1 for DFLASH.
  `--enable-dynamic-chunking` needs pipeline parallelism above 1.
- **Inapplicable on H200.** `--moe-runner-backend`: `auto` resolves to Marlin on SM80-90 and every other runner
  raises below SM100. `--enable-layernorm-sp` needs `flashinfer_trtllm` (Blackwell). `--enable-two-batch-overlap` is
  a DeepEP-only strategy and Muse has no DeepEP; EPLB rejects Marlin on Hopper. `--page-size` above 1 trips an FA3
  assert.
- **Unsafe.** `--enable-unified-memory` passes validation with DFLASH + FA3 + HiCache but bypasses Muse's fused KV
  store (`models/muse_spark.py:368-375`). `--enable-torch-compile` can change rounding in fused elementwise ops, which
  the judge's token-agreement check would see.
- **Plausible, with a mechanism.** `--min-free-slots-delay` (with DFLASH and max-running >= 8, SGLang auto-enables a
  rule that blocks new prefill while fewer than 4 requests are allocatable). `--swa-full-tokens-ratio` (the 46
  sliding-window layers take about 11.8 KB of ~16 KB per token per GPU at the 0.8 fallback, so 0.1-0.3 could raise
  full-pool capacity 1.6-2x, at the risk of SWA-pool admission stalls because the Muse hook sets
  `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`). `--mem-fraction-static` (+0.01 is ~1.4 GB/GPU, about 88K
  tokens, but it counts against the +2 GB cap). `--schedule-policy`, `--chunked-prefill-size`,
  `--prefill-decode-interval`, `--hicache-write-policy`, `--tokenizer-worker-num` (the whole 75K conversation is
  re-tokenized each turn in one HTTP worker). The audit also noted one structural fact: anything that changes only
  the drafter (its attention backend, block length) cannot change greedy outputs, so drafter-side flags are the
  safest class.

**Upstream PR pass.** A separate review of SGLang main since v0.5.23 classified PRs by applicability. Examples of
"checked and dead": `SGLANG_SPEC_TP_SYNC=init` (#48111) because the team's patch already skipped the greedy-accept
broadcast after its deferred argmax; one-kernel EPLB record (#46497) because the patch records only passes of 1,024+
tokens; generic spec fast paths (#47200) are EAGLE-only; custom all-reduce v2 (#49365) measured within +-0.8% noise;
low-M BF16 GEMM autotune (#49139/#43703) is SM100/103 only; #47178 saves 215 us/step only at 512 requests, about 13 us
at 32; GC was already frozen after warmup. Another sweep priced [#47985](<https://github.com/sgl-project/sglang/pull/47985>) (overlap pre-expert norm with routing) at 8
lines and no measured gain because the team's decode kernels already own the norm, and tool-schema validation caching
([#46818](<https://github.com/sgl-project/sglang/pull/46818>), [#47010](<https://github.com/sgl-project/sglang/pull/47010>)) at ~17 ms per schema per request, relevant only if the judge sends tools.

**Lane screens.** Plausible flags then ran as lane screens on 8x H200 through the team's gauntlet, one flag per arm
against same-box stock, reporting the lane score plus the decode-cycle change at 1 and 32 users. The cycle numbers
carry the explanation of each result (see Results).

## Why it fits the hardware and the model

The audit pays when the scoring rule is specific. The Muse judge read throughput at stock's per-user speed and
rejected TTFT above 2x stock, so a flag that delays or reshapes prefill (to protect decode) usually loses, and a flag
that only frees KV capacity can win at high concurrency. Muse's hybrid attention (46 sliding layers of window 2048 plus
16 full layers) is what made `--swa-full-tokens-ratio` matter: at the 0.8 default the SWA pool reserves far more than
the sliding layers ever hold, so shrinking it moves memory to the full-attention pool that 32 long conversations need.
On a model without sliding-window layers that flag is meaningless.

On small models the trade flips the other way. Bullet Train's Qwen3.5-0.8B prefills a shared ~400-token system prompt
in milliseconds, and its hybrid KV blocks (528-544 tokens) are longer than most prompts, so prefix-cache tuning has
nothing to win, while finer prefix matching adds scheduler work.

## Results

| Project | Lever | Conditions | Result | Verdict |
|---|---|---|---|---|
| muse-serving | `--swa-full-tokens-ratio 0.25` | 8x H200, 32 users | priced +1.8% at 32 users; 32 running / 0 queued vs stock <= 27 running; SWA usage <= 0.10; cache hit 0.9187 | kept |
| muse-serving | `--enable-mixed-chunk` | lane screen | +0.9% lane score, cycle +0.03 / +14.36 ms (1 / 32 users); on the later base -0.1% | rejected |
| muse-serving | `--prefill-decode-interval 16` / `1` | lane screen | -5.9% (32-user speed -5.5%) / -6.2% | rejected |
| muse-serving | `--scheduler-recv-interval 4` | lane screen | -6.2%; at 1 user the cycle was only 0.14 ms shorter (0.8 ms predicted if host-bound) | rejected: the GPU sets the cycle |
| muse-serving | `--min-free-slots-delay 1` | lane screen | -1.4%, cycle +0.03 / +0.20 ms | rejected |
| muse-serving | `--max-prefill-tokens 8192` | lane screen | -1.2% | rejected |
| muse-serving | shortest-prefill-first | lane screen | -2.7% | rejected |
| muse-serving | chunk sizes 8192 / 12288 / 20480 / 24576 / 32768 | lane screen | +2.0 / -2.0 / +2.4 / -0.5 / -10.4% | all rejected |
| muse-serving | HiCache `write_through_selective` / `write_back` on stack-bhs | lane screen | -64.0% / -3.8% | rejected |
| muse-serving | chunk 32K + max-prefill 32K + write_back | 16 / 32 users | 1.013 / 0.970; 32-user later-turn TTFT p90 6.86 vs 3.26 s | rejected (TTFT over 2x) |
| muse-serving | `--enable-two-batch-overlap`, sgl-muse-mega megakernel | H200 | unavailable (DeepEP-only); megakernel is SM103-only (1,109 vs 517 tok/s batch 1 on 8x GB300 per its authors), not buildable within the 400 KB patch cap | not applicable |
| bullettrain | `--prefix-match-unit 16` | Qwen3.5-0.8B, RTX 4090, 8-32 concurrent | -10-15% throughput, no shorter first token | rejected (kept for 27B, whose prefill is long) |
| bullettrain | `--stream-interval 10` | same | 1,080 vs 1,247 tok/s at 8, 2,971 vs 3,604 at 32 | no gain |

Two of the chunk-size arms show positive lane scores (8192 at +2.0%, 20480 at +2.4%) and are still listed as rejected
in `serve/LINEAGE.md`; the file does not record the reason next to them, so the bar for "kept" was evidently higher
than a single positive screen.

The HiCache write path is the counterexample worth noting: the stock policies lost, but the team's own coalesced
write-back (1x H200 201.8 -> 15.2 ms/chunk, bytes identical) was kept. The audit's job was to show that the stock
knob was the wrong form of a real lever.

## Tradeoffs and pitfalls

- A positive static estimate is a hypothesis. The flags scan predicted `--swa-full-tokens-ratio` 0.1-0.3 would raise
  capacity 1.6-2x; 0.25 was kept, while 0.1 was priced at +5% at 32 users and never run, because of the admission-stall
  risk from SWA slots that stay allocated during a 74K prefill.
- Several flags trade TTFT for decode. Under a rule that caps TTFT at 2x stock, every prefill-delaying flag needs its
  TTFT p90 checked, not just its throughput. Dev C's per-load model (Nov 12) caught it before a run: three queued flag
  sets carried `--prefill-decode-interval 64`, under which a later turn waits up to 64 verify steps (1.5 s at 4 users,
  2.9 s at 16) where stock answers in 0.34-0.63 s, and throughput was predicted 10-30% lower at 4-32 users. The fix
  was to drop the interval or bound it with `--prefill-decode-interval-min-bs 24`. The same model put every launch
  flag in v0.5.23's parser together at about 1.029 (1.058 with a faster tokenizer), none alone reaching 5%.
- Read the model class before queuing an expert-placement flag. Dev C found by reading the source that
  `--enable-eplb` would crash Muse at model-runner init (the model class lacks
  `get_model_config_for_expert_location`), while `--init-expert-location`, `--ep-num-redundant-experts` and
  `--ep-dispatch-algorithm` were silently ignored; a crash would have used a scored run.
- Mixed chunks look free but are not with speculative decoding: in a mixed step SGLang degrades running requests to a
  plain 1-token decode (comment at `validation_hook.py:228`), giving up one speculative step per mixed batch.
- A host-loop flag (`--scheduler-recv-interval`) that saves nothing at 1 user is a quick proof that the GPU, not the
  host, sets the cycle.
- Some apparent stock levers are correctness hazards. #46720 keeps retired collective-GEMM workspaces alive because
  captured CUDA graphs still point at them; the team treated that as a risk to check, not a speedup.
- Upstream fixes can already be in your own patch, or already in the stock baseline: the team found that a Triton
  post-expert norm it had credited ~2.2 ms/step at c=1 was already in stock v0.5.23's Marlin path, so the "gain" was in
  the baseline.
- A flag SGLang does not know crashes the server and costs a judge run; a fixed flag is refused without using a run.
- `serve/LINEAGE.md` separately lists "pre-expert norm ahead of the router join" as kept (bit-identical, priced -0.18 /
  -0.20 ms at 4 / 32 users), while the upstream [#47985](<https://github.com/sgl-project/sglang/pull/47985>) review found no measured gain for the PR as written; the records
  do not say whether these are the same change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Muse Spark AgentX: tune SGLang recipes / Muse Spark AgentX：调整 SGLang 配方](<https://github.com/SemiAnalysisAI/InferenceX/pull/4296>)
- [facebookresearch/sgl-muse-mega](<https://github.com/facebookresearch/sgl-muse-mega>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang>)
- [\[Perf\] Cache tool-schema meta-validation across requests](<https://github.com/sgl-project/sglang/pull/46818>)
- [\[Perf\] Cache schema type normalization and defer the template tool dump](<https://github.com/sgl-project/sglang/pull/47010>)
- [\[Perf\] muse-spark: Overlap non-NVFP4 pre-expert norm with routing](<https://github.com/sgl-project/sglang/pull/47985>)

## Related techniques

- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<../kv-cache/swa-kv-pool-ratio-sizing.md>)
- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<../kv-cache/free-out-of-window-swa-slots.md>)
- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<../kv-cache/hicache-writeback-copy-batching.md>)
- [Sizing the hierarchical host KV pool to host RAM](<../kv-cache/hicache-host-kv-pool-sizing.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<../attention-kernels/fa3-split-count-override.md>)
- [Take blocking per-step gloo collectives off the scheduler host loop](<../serving-system/remove-scheduler-host-collectives.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Marlin MoE block-size and residency tuning](<../moe/marlin-moe-tuning.md>)
- [Gray-area lever review and organizer rulings](<./contest-rules-gray-area-review.md>)

<!-- END GENERATED REFERENCES -->
