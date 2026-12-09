---
id: draft-kv-in-target-swa-slots
name: Store the speculative draft model's KV in the target's sliding-window slots
category: speculative
secondary_categories:
  - kv-cache
summary: "When the drafter's layers are all sliding-window (DFlash2: 5 layers, window 2048), keep
  its KV in the target's SWA slot pool instead of a separate per-token pool sized like the
  full-attention pool, freeing 18.89 GB on GB300 TP4 at unchanged accept length (SGLang #48785)."
hardware:
  - 8x H200 SXM (sm_90a) (Muse serving target)
  - GB300 TP4 (PR's measurement)
hardware_features:
  - paged KV pools with a full -> SWA slot map
model_features:
  - all-sliding-window drafter (DFlash2, window 2048)
  - target with mixed sliding-window and full-attention layers (Muse Spark 46 sliding + 16 full)
models:
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2
bottleneck: VRAM capacity
related:
  - dflash-block-diffusion-drafter
  - compressed-window-kv-speculative-rewind
  - custom-paged-verify-attention-dflash
  - speculative-state-in-prefix-cache
projects:
  - project: muse-serving
    status: planned
    date: 2026-11-12
    result: unmeasured; stock TP8 log shows a 4.51 GB draft KV pool per GPU that this would free
lineage:
  origin: "SGLang PR #48785 (supersedes #46116), written for Muse-Spark-Open DFlash2; vLLM #64109 does
    the same for a sliding-window drafter's KV tail"
  credit:
    - "SGLang contributors (#48785, #46116)"
    - vLLM contributors (#64109)
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/pull/46116
    - https://github.com/sgl-project/sglang/pull/48785
    - https://github.com/sgl-project/sglang/pull/49664
    - https://github.com/vllm-project/vllm/pull/64109
---

## What it does

A separate drafter normally gets its own KV pool. In SGLang that pool is allocated per token like the target's
full-attention pool, so it scales with the total token budget even though DFlash2's five draft layers are all
sliding-window (window 2048) and never read more than 2048 positions back. SGLang [#48785](<https://github.com/sgl-project/sglang/pull/48785>) drops the separate pool and
stores the draft KV in the target's sliding-window (SWA) slots, which are already sized and recycled for
window-bounded layers. On GB300 TP4 it freed 18.89 GB of draft pool with GSM8K and accept length unchanged (5.143
vs 5.147). Muse serving listed it as an upstream lever and never ported it.

## How it works

From the PR as read by the Muse research agents (we have not run it):

- The target already keeps two KV pools: full-attention slots per token, and an SWA pool for its sliding-window
  layers, with a full -> SWA slot map that lets out-of-window slots be freed and reused.
- The drafter's layers are window-only, so their KV has the same lifetime rule as the target's SWA layers. The PR
  allocates the draft layers' K/V as extra layers inside the SWA sub-pool, indexed by the same slot map, instead of
  in a pool shaped like the full-attention one.
- HiCache (SGLang's hierarchical host cache) keeps a draft sidecar of the SWA host pool, so prefix caching still
  covers the draft KV. The feature turns on automatically at launch.
- The draft math and weights are unchanged, so the change is lossless; only placement changes.

The PR is about 748 added lines over 18 files and is built on SGLang main's SWA/unified sub-pool code, so a port to
the Muse serving stack's older base (v0.5.23) would have to re-derive the placement against `SWAKVPool`.

## Why it fits the hardware and the model

It only applies when every drafter layer is sliding-window and the target has an SWA pool to share. Muse Spark
has 46 sliding-window and 16 full-attention layers; at 16-32 users with ~95K-token contexts the KV budget is the
binding constraint, so freeing the draft pool (4.51 GB per GPU in Muse's own stock TP8 log) directly becomes more
target KV and fewer host evictions. It gives no throughput gain by itself; the PR reports memory only.

## Results

| Source | Conditions | Result |
|---|---|---|
| SGLang [#48785](<https://github.com/sgl-project/sglang/pull/48785>) | GB300 TP4, Muse-Spark-Open DFlash2 | draft pool 18.89 GB freed; GSM8K and accept length unchanged (5.143 vs 5.147) |
| Muse stock log | 8x H200 TP8 | "draft KV cache allocated ... KV size: 4.51 GB" per GPU, the pool this would free |

No in-project measurement.

## Tradeoffs and pitfalls

- At first read the PR was tested only with a `trtllm_mha` draft attention backend while the Muse judge used `fa4`;
  the later deep pass found that it supports the fa4 draft backend. Check the backend before relying on it.
- Memory is redistributed, not added: the SWA pool now holds draft layers too, so a low `--swa-full-tokens-ratio`
  could exhaust the SWA pool instead (the Muse hook also keeps out-of-window SWA slots).
- Porting to an older SGLang base is a re-derivation, not a cherry-pick.
- MLA drafters use a different mechanism (SGLang [#49664](<https://github.com/sgl-project/sglang/pull/49664>), draft KV ring for Kimi-K3.1).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Perf\] DFLASH: Keep an all-sliding-window draft's KV on the target's SWA slots (opt-in)](<https://github.com/sgl-project/sglang/pull/46116>)
- [\[Feat\] spec/dflash: keep an all-sliding-window DFLASH draft's KV on the target's SWA slots](<https://github.com/sgl-project/sglang/pull/48785>)
- [\[Perf\] dflash: Keep a sliding-window MLA draft's KV in a per-request ring](<https://github.com/sgl-project/sglang/pull/49664>)
- [\[Core\]\[Spec Decode\] Back only the tail of DFlash/DSpark sliding-window drafter KV](<https://github.com/vllm-project/vllm/pull/64109>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [In-place rewind of windowed/compressed attention state after verify](<../kv-cache/compressed-window-kv-speculative-rewind.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
