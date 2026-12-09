---
id: approximate-late-layer-state-long-prompts
name: "KVA: approximate late-layer state for long cold prompts"
category: model-specific
secondary_categories:
  - prefill-batching
  - linear-attention-ssm
summary: Strata's opt-in KVA reads a long cold prompt exactly through layers 0-35 of
  Qwen3.8-Flash-Next, then for layers 36-47 builds only what later tokens read (GDN recurrent and
  conv state, QSA K/V pages, indexer keys) while skipping attention output, out-projection and the
  whole MoE half, and reads the last 2,048 positions fully; prompt speed rises 11-28% at 14K-30K
  tokens at a measured quality cost.
hardware:
  - Tesla P100 16 GB (sm_60)
  - RTX 5070
  - Radeon AI PRO R9700 (gfx12)
  - consumer NVIDIA and AMD HIP GPUs
hardware_features: []
model_features:
  - hybrid Gated DeltaNet + QSA sparse attention
  - 48 layers
  - 512 routed experts
  - MoE expert streaming during prefill
  - 4-stream hyper-connection residual (hc * n_embd = 10,240 values)
  - MTP draft layer
models:
  - Qwen3.8-Flash-Next
bottleneck: PCIe
related:
  - prefill-dependency-cone-late-layers
  - dual-3090-hybrid-moe-deployment-recipe
  - native-mtp-chained-self-speculation
  - kv-streaming-resident-window
projects:
  - project: other:strata
    status: opt-in
    date: 2026-10-26
    result: "split 36 + 2,048-token tail: P100 IQ3_XXS prompt 323.8 -> 363.5 tok/s at 14K, 336.1 ->
      401.9 at 30K; R9700 IQ3_S 27K prompt 2411 -> 3086 tok/s but decode 94.7 -> 84.3 tok/s; split
      24 dropped facts and failed agent runs"
lineage:
  origin: Strata engine (Niko1221, MIT). Not built in the project's engines; the project team ran
    Strata on the test machine (2x RTX 3090) and kept its checkout as a reference for qfnx and dsx.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

On a hybrid MoE model, a long cold prompt is expensive mostly because every chunk has to push every layer's routed
experts through the GPU, and on consumer boxes those experts stream over PCIe from host RAM or SSD. For the prompt
positions before the last few thousand, the late layers' per-token outputs are never used directly: the only thing
later tokens read from those layers is their state (the Gated DeltaNet recurrence, the short-convolution history,
the attention K/V and the indexer keys). KVA ("approximate late-layer state") exploits that. It runs the early
layers exactly, then for the late layers computes only the state-producing parts and skips the attention output,
the output projection and the entire MoE half, including the expert transfers. The tail of the prompt is read
exactly so the first generated tokens see exact residuals, and decode then runs the normal full path on top of the
state KVA built.

It is an approximation, and Strata ships it off by default. With `STRATA_KVA=1` it uses split 36 (layers 36-47 of 48
approximated) and a 2,048-position exact tail, the configuration Strata's own 0.2.7 quality runs found cleanest.

## How it works

The chunk planner (`kva_approx` in `engine/src/prefill/prefill.cpp`) marks every prompt chunk that lies before the
exact tail. For those chunks:

- Layers below `STRATA_KVA_SPLIT` run fully.
- Layers at or above the split take a "state-only" exit. A GDN layer runs `gdn_recurrence_state_only()` (the same
  recurrence dispatch without the output normalization) and updates its conv history. A QSA layer writes its K/V
  pages and indexer keys. Attention output, out-proj, router, routed experts and shared expert are skipped, and the
  transfer plan skips those layers' expert uploads.
- The input to those late layers is not the real per-layer residual, since the earlier late layers did not produce
  output. In the default `identity` mode every approximated layer reuses the 10,240-value hyper-connection residual
  entering the first approximated layer (the doc text says "layer 24", written for the first split). No fitted
  weights, no extra work.

The last `STRATA_KVA_SUFFIX` positions (default 2048) are always read with the full path. The MTP draft layer builds
its K/V from final residuals; approximated chunks have none, so their draft cells are built from the rows the chunk
does have. Because the target verifies every token, this only changes acceptance (decode speed), never the answer.

KVA runs only when all of these hold, and logs a reason every time it declines (`KVA configured but NOT applied:
<reason>`): the model is Qwen3.8-Flash-Next on CUDA or HIP with exactly 48 layers and 512 experts (other shapes need
`STRATA_KVA_ANY_MODEL=1`); one GPU, no batch slots, no peer device, no DFlash2 drafter, no layer split; the read is
cold (starts at position 0) and has no images; and the prompt has at least `STRATA_KVA_MIN_PROMPT` (4096) tokens and
more than tail + 64. In server mode a prompt is read in parts (shared system-prompt checkpoint, up to the last turn
header, then the new turn); only parts that start at position 0 can be approximated, so turn 2 and later are always
exact on top of turn 1's cells, and nothing is approximated twice.

Other knobs, all research options: `STRATA_KVA_SKIP=moe` runs the whole attention half and skips only the MoE half
(slower, closer to the exact residual); `STRATA_KVA_ONLY=gdn|qsa` approximates one layer type;
`STRATA_KVA_CAPTURE=<dir>` writes every late layer's real input (`L24.bin ... L47.bin`, one `hc * n_embd` row per
position) and `STRATA_KVA_ORACLE=<dir>` replays it, which reproduces the exact answer and is the slot a fitted
projector would fill; `STRATA_KVA_DRAFT_FLOOR=1` keeps the draft layer off approximated cells.

## Why it fits the hardware and the model

The gain comes from not streaming late-layer experts for most of the prompt, so it pays most where expert transfer
dominates prefill: a slow host link or a small card (P100 16 GB, chunk 1024, expert cache 1500). The model has to be
hybrid in the right way: GDN layers carry a fixed-size recurrent state, and QSA layers only need their K/V and
indexer keys to serve later queries. Layer type matters more than layer count. Approximating only the 6 late QSA
layers gave a 0.153 residual error at 1.08x; approximating 18 GDN layers gave 0.339 at 1.18x. A gated recurrence
integrates its input over the whole prefix, so a wrong input keeps biasing the state, while a wrong K/V only
misplaces some attention keys.

It is a poor fit for multi-GPU layer splits (Strata refuses), for batched serving, for warm reads, and for fast GPUs
where decode speed matters more than prompt speed, because approximated context lowers MTP acceptance.

## Results

All numbers are Strata's own (docs/KVA.md on the test machine checkout); the project's projects did not re-measure KVA.

| Configuration | Hardware, model | Result |
|---|---|---|
| split 24, tail 2048 | Tesla P100, IQ3_XXS, chunk 1024 | prompt 203.3 -> 265.7 tok/s at 5,642 tokens (54% approximated), 202.5 -> 311.2 at 14,581 (85%), 199.7 -> 338.3 at 29,997 (92%); decode unchanged (24-28 tok/s) |
| split 24 | P100 | KL at the first generated token 0.018 nats at 5.6K (control floor 0.0013), 0.020 at 30K (floor 0.0032); same top-1, 9 of top 10 shared |
| split 24 | P100, 14K-30K extraction tasks | 4 of 6 tasks vs 6 of 6 exact, 249 of 270 facts; 3 of 8 records dropped at 14K, a 30K answer began with an invented row |
| split 24 | RTX 5070, `--agent-long` 22 tasks | agents 0 of 10 (exact: 4 and 7 of 10 in two runs), 556 extraction facts; an 8,192-token tail with split 24 found 574 |
| split 36, tail 2048 (shipped) | RTX 5070, same 22 tasks | agents 6 of 10, extraction 585 of 606 (exact 585); prompt +11% at 14K, +18% at 30K |
| split 36 | P100, IQ3_XXS | prompt 323.8 -> 363.5 tok/s at 14K, 336.1 -> 401.9 at 30K; draft acceptance within noise at 14K, decode 6% lower at 30K |
| split 36 | Radeon AI PRO R9700, IQ3_S, build d1a57dc9d, 27K needle | prompt 2411 -> 3086 tok/s; decode 94.7 -> 84.3 tok/s (tokens per verify round 4.08 -> 3.33); needle found both ways |
| split 24 | P100, IQ2_XS vs IQ3_XXS, 14.6K three-needle | 208.0 -> 328.7 vs 201.6 -> 320.7 tok/s, all needles found |

Needle retrieval, unanswerable questions, short summaries, code and JSON were unchanged in every variant. On the
R9700, chunks are 16,384 tokens, so nothing below 16K is approximated at all.

Rejected: a per-position linear projector from the boundary residual to each late layer's input. Fitted on 5,636
positions, a rank-256 map was worse than plain identity reuse for the first nine late layers and never got below
0.80 relative error; the residual moves with routing and attention decisions a linear map cannot follow.

## Tradeoffs and pitfalls

- Quality loss hides in long extraction and agent tasks, not in needle tests. The first version (split 24) passed
  every needle and summary check and still dropped records silently and broke agent loops. A KVA evaluation needs
  long multi-fact extraction and multi-step agent tasks, compared against a noise run of exact-vs-exact.
- The exact layers are what buy quality. Split 24 is about 1.3x faster at 14K and 1.5x at 30K on the P100 than
  split 36, and the shipped default gives most of that back.
- On fast GPUs decode gets slower after a long approximated prompt, because the MTP draft attends to approximated
  cells and is accepted less often.
- A skipped MoE half must still release its stream entries (`give_back()`); otherwise the expert issuer thread fills
  its ring and the next fully computed layer waits forever.
- The control run on the P100 box was not bit-reproducible (identical runs differed by ~0.85% in the last chunks), so
  residual errors are quoted against a measured floor, not bit equality.
- Checkpoints taken inside an approximated stretch are consistent, but restore-and-reread (`STRATA_CKPT_REREAD`)
  differs from a fresh read with KVA on, as any two reads on different paths would.
- Model-shape gate: the split and tail were measured on one shape; other models read exactly unless forced.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Prefill dependency cone: run late layers only on positions still attended to](<../prefill-batching/prefill-dependency-cone-late-layers.md>)
- [Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache, drafting, mmap PLE table)](<./dual-3090-hybrid-moe-deployment-recipe.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [KV streaming: full KV in host RAM with only the attended window resident in VRAM](<../offload-memory/kv-streaming-resident-window.md>)

<!-- END GENERATED REFERENCES -->
