---
id: compressed-window-kv-speculative-rewind
name: In-place rewind of windowed/compressed attention state after verify
category: kv-cache
secondary_categories:
  - speculative
  - model-specific
summary: After a speculative verify pass, put every piece of attention-side state (sliding-window
  ring rows, compressor carry, compressed-KV and indexer row counts, Engram n-gram history, drafter
  rings, position) back to the accepted length without running another forward pass, and make sure
  rejected rows can never overwrite live context.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K AVX-VNNI + 128 GB DDR4-3200
  - NVIDIA/AMD consumer GPUs (Project Maya)
hardware_features: []
model_features:
  - 128-token sliding-window KV ring
  - ratio-2 / ratio-4 KV compressor with carry state
  - sparse-attention indexer rows
  - Engram n-gram history
  - MTP / DSpark drafter
  - DFlash2 drafter KV ring
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
bottleneck: other
related:
  - multi-token-step-kv-window-ring-sizing
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - ple-conv-history-rewind-by-recompute
  - dflash-block-diffusion-drafter
  - in-graph-verify-truncation-moe-masking
  - draft-kv-in-target-swa-slots
  - speculative-state-in-prefix-cache
  - exact-spec-batch-invariant-verify
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: Rollback check identical on 100/100 tokens; later 33/33 paired rejected-suffix comparisons
      bit-identical (widths 2/4/8, window wrap, compressor carry)
  - project: other:project-maya (studied by dsx)
    status: default
    date: 2026-10
    result: Enables DSpark verify; DSpark is gated behind a per-PC calibration (MIN_GAIN 0.05)
  - project: q4x
    status: default
    date: 2026-12-05
    result: 2.8K-3.5K agent context 111-251 -> 308-454 tok/s, acc=0 step rate 52.9% -> 19.3%, longest
      acc=0 streak 73 -> 2 (2x RTX 3090, together with a lookup-draft cap in the same commit)
lineage:
  origin: The dsx keep(k) rewind and the q4x ring guard slots are original to the project's projects
    (commit messages and session notes cite no outside source). Project Maya's rollback (ring backup
    during verify, compressor snapshot and replay) is mw00's, read by a dsx research subagent.
  credit:
    - project contributors (dsx sessions)
    - the project team + q4x agents
    - mw00 / @PeasantSmith (Project Maya)
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
    - https://x.com/peasantsmith/status/2113269229654769862
---

## What it does

Speculative decoding verifies a block of drafted tokens in one forward pass and then keeps only the first k that
the target accepts. With a plain paged KV cache, rejecting the rest is free: drop the tail positions. DeepSeek
V4.1 and other models with stateful attention do not allow that. V4.1 keeps a 128-token sliding-window ring, a
compressor that pools KV rows 2:1 (or 4:1) and carries a partial group between steps, a sparse indexer whose row
count grows with the compressed KV, and an Engram n-gram history. Drafters add their own rings. After a verify
pass every one of these has advanced by the full block width, and a rejected suffix has left real writes in them.

The technique is to rewind all of that state in place to "exactly what a scalar decode of k tokens would have
left", without a second forward pass. Three projects did it three ways: dsx with an explicit `keep(k)` over each
piece of state, Project Maya with backups taken only during verify windows plus replay, and q4x with guard slots
so a rejected row cannot land on a live ring slot at all.

## How it works

**dsx `verify_spec` / `keep(k)`** (DeepSeek V4.1, 2x RTX 3090 + CPU experts). `verify_spec` runs a block of
tokens and writes state tentatively. `keep(k)` then restores, per layer: the KV window ring slots that the
rejected positions overwrote, the compressed-KV and indexer row counts (rows past the kept length are simply
counted out and will be overwritten), the ratio-2 compressor's partial carry, the Engram n-gram history, and the
position. Two debug switches guard it: `DSX_SPEC_ROLLTEST` makes every step verify `[next, dummy]` and keep one
token, which must reproduce plain decode token for token; `DSX_SPEC_ORACLE` checks drafts against a known answer.

**Project Maya `rollback(p0, T, keep)`** (`ds4_model.cu:8172-8227`, read by a dsx subagent):

- Sliding-window ring rows are restored from `ring_bak`. The backup is written in `ext_to_ring` only during
  verify windows (not on normal decode), and the restore is one batched launch per device.
- For compressed layers the compressor state is restored from `c_snap`, a snapshot taken before each verify
  window, and `compress_win` is replayed on the kept rows so the carry matches.
- Compressed KV and index keys past the kept position are not undone at all. They are overwritten when those
  positions are decoded again, which is safe because nothing reads beyond the current row count.
- After rollback the drafter's rings are re-seeded from the m+1 kept target taps.

Maya drafts with argmax and treats q as a point mass by default, so acceptance is with probability p(d); true
speculative sampling is opt-in (`DS4_DSPARK_SAMPLE=1`). The same subagent notes DeepInfer does the equivalent with
an SWA ring of `window + nextn + 1` slots.

**q4x DFlash2 ring guard** (Qwen4-35B-A3B, 2x RTX 3090). The DFlash2 drafter keeps a 2,048-slot KV ring of target
context. `dflash2_ingest_context_body` wrote all 8 verify rows to `ring[(pos0 + r) % 2048]`. Once the context
passed 2,048 tokens the ring had wrapped, so rows the verify-length-1 (VL1) truncation had skipped, which held
uninitialised or NaN values, overwrote live prompt slots. The drafter then produced gibberish, VL1 cut harder, and
a self-sustaining "bow wave" of 28-73 consecutive one-token steps followed. The fix in `[revision omitted]`:

- guard `r >= active_t` in `df2_norm_rope` and `df2_store_v_ring`, so only accepted/active rows are written;
- reserve 8 guard slots, capping live context at `ring_cap - 8 = 2040`, so a full block of rejected rows always
  lands in dead slots.

## Why it fits the hardware and the model

On consumer GPUs a second forward pass to "re-decode the accepted prefix" would cost about as much as the verify
itself, wiping out the speculation gain. All three designs spend memory instead: dsx and Maya keep a little backup
state (ring rows, one compressor snapshot), and q4x spends 8 ring slots. The model property that forces this is
any state that is not a pure append-only per-token KV: sliding-window rings that wrap, compressors that pool across
tokens, n-gram histories and recurrent drafter state. For a plain dense-attention model with paged KV none of it is
needed.

## Results

| Project | Check / benchmark | Result |
|---|---|---|
| dsx (`[revision omitted]`, 2x RTX 3090) | `DSX_SPEC_ROLLTEST`: verify `[next, dummy]`, keep 1, two dummies | identical on 100/100 tokens |
| dsx (2026-10-25 speculation bench) | paired rejected-suffix comparisons, widths 2/4/8 plus a following scalar step, including window wrap and compressor carry | 33/33 bit-identical, no nonfinite logits |
| dsx (`[revision omitted]`) | context-lookup drafts on 2x RTX 3090 | 15-43% accepted, but 3-9% slower than plain decode: a 2-token verify cost 1.5 decode steps |
| q4x (`[revision omitted]`, 2x RTX 3090, 1M-context NVFP4 build) | 2.8K-3.5K agent context, T=0.0 / 0.7 | 111-251 -> 308-454 tok/s; acc=0 rate 52.9% -> 19.3%; max acc=0 streak 73 -> 2 |
| q4x (`[revision omitted]`) | short code_rust prompt, T=0 | 307.6 -> 345.9 tok/s |

The q4x numbers come from one commit that also capped prompt-lookup drafts at 7 (so M = draft + 1 <= 8 stays
inside the captured CUDA graphs instead of a 19.4 ms eager verify) and guarded `sel < 0` in the MoE helpers. The
ring guard is what removed the bow wave on long prompts; the short-prompt gain is mostly the graph cap.

## Tradeoffs and pitfalls

- dsx's README is explicit that the 33 paired checks are "useful evidence of rollback integrity for these tested
  histories; it is not exhaustive state verification." It also found that block verification itself does not
  reproduce the scalar target: width-8 verify changed the greedy top token on 5-6 of 64 forced positions, from
  batched arithmetic differences. Rollback being exact does not make verify exact.
- dsx's `spec-bench --lookup` refuses scalar-path differences unless `--allow-path-differences` is passed; keep a
  gate like that so a rewind bug cannot hide behind "speculation is lossless".
- Any ring indexed `pos % cap` needs either guard slots or a write mask for inactive rows once `pos >= cap`. The q4x
  bug was invisible below 2,048 tokens of context, which is why short benchmarks missed it.
- A rewind that forgets one state (drafter ring, MTP KV, PLE conv history) produces plausible but wrong drafts, so
  the symptom is low acceptance, not a crash. Measure acceptance-zero streaks, not only mean tok/s.
- Maya's "overwrite on re-decode" for compressed rows only works if every reader respects the row count; a kernel
  that scans to capacity would read stale rejected rows.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)

## Related techniques

- [Window ring with spare rows and whole-group compressor state for multi-token steps](<./multi-token-step-kv-window-ring-sizing.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [PLE conv history rewind by recompute for speculative rollback](<../speculative/ple-conv-history-rewind-by-recompute.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<../speculative/in-graph-verify-truncation-moe-masking.md>)
- [Store the speculative draft model's KV in the target's sliding-window slots](<../speculative/draft-kv-in-target-swa-slots.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)

<!-- END GENERATED REFERENCES -->
