---
id: submission-size-dead-code-pruning
name: Patch/submission size caps via proven dead-code pruning
category: methodology
secondary_categories:
  - serving-system
summary: Fit size-capped contest submissions (a 1,000,000-byte kernel file, a 400 KB serving patch)
  by proving which code runs under the production configuration - an execution tracer over full
  judge runs, server-log markers - and deleting only never-run branches, plus compile-identical
  comment slimming, minimal-context diffs, shared helpers and near-copies written as edits of one
  base.
hardware:
  - H200 (sm_90a)
  - 8x H200
hardware_features: []
model_features: []
models:
  - Muse Spark challenge model (decode_layer)
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2
bottleneck: other
related:
  - inline-cuda-build-in-prepare
  - consolidate-agent-evolved-kernel-file
  - judge-contract-model
  - contest-process-lessons
  - golden-reference-kernel-parity-gates
  - binary-image-parity-harness
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-25
    result: "v18 attention embedded: 1.16 MB -> 950 KB by comment slimming (same 654,832-byte object);
      v75 1,018,036 -> 979,115 B by dropping a dead stream module; v76 789,522 B after cutting
      never-used kinds; Nov 2 blob-free rewrite A.py 979,551 B at judge median 0.9993 vs original"
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: exact-AF baseline patch 384,358 B under the 400,000 B cap; -U1 saves ~7%; generated grouped
      kernel pruned 2,198 -> 1,436 lines at the same times; dead class A only ~2.7-3.8 KB of a
      353,337 B patch
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: cleanups -3.3% to -14.3% with live kernels word-identical and full12 median ~1.000; stopping
      4 unreachable dense families -6.54% cut cold prepare to 194.9 s
lineage:
  origin: Original to the project's Muse kernel and serving teams (Dev 5 / Dev A decode_layer lane, an
    hj clean-up subagent, serving Infra and Codex-b); no outside source cited
  credit:
    - the project team
    - Muse kernel team (Dev 5, Dev A, Dev B)
    - Muse serving team (Supervisor, Codex-b, Kimi-c, Dev B)
  confidence: high
  source_urls: []
---

## What it does

Both Muse challenge tracks had byte caps. The kernel judge rejected any submission file over 1,000,000 bytes before
running it, and after Nov 2 forbade compressed or obfuscated source; the serving judge capped the SGLang patch at
400 KB. Agent-evolved code accumulates fallbacks, old variants and near-duplicate CUDA strings, so working files
drift over the cap. The technique cuts bytes without changing behaviour by proving, with traces of real judge runs,
which code actually runs, and removing only what never does.

## How it works

**1. Compile-identical slimming.** Drop comment-only lines and indentation from embedded CUDA string literals and
check that the compiled object is identical: v18's attention module went from 1.16 MB to 950 KB with the same
654,832-byte object. `build_v36.py` asserts the size so a build that crosses the cap fails locally.

**1b. Embed only the namespaces the dispatch reaches.** Porting attention v22 into decode_layer would have taken v40
to about 1,019 KB (v22's slimmed module ~743 KB vs v18's ~678 KB). Compressing the embedded sources (zlib + base85)
would have brought v40 to 364 KB losslessly, but was not used even before the ban: the rules say a static check reads
each submission before running it and the organisers read the top entries by hand, and encoded source hides the code
from both. The Supervisor's adopted fit: v22's `_NATIVE_SOURCE` is ten independent namespaces (native_b32, native_b16,
verify32sliding, verify1sliding, decode32full_regidx, decode_family, verify16sliding_defer, verify1full_kh,
decode1sliding_rcp, decode32sliding_local), and the hybrid calls only the B16/B32 full verify, so embed the common
header + native_b32 + native_b16 + their host launchers (~165 KB of ~799 KB) and make the dispatch table reach nothing
else. This is what let attention v18, v22 and v23 ship inside decode_layer.

**2. Execution tracer to prove deadness (hj clean-up, Nov 2).** A one-line preamble loads `tools/hjtrace.py` into a
traced copy of the submission. It records:

- every executed Python line of the module, via `sys.monitoring`;
- every `load_inline` compile (torch and tvm_ffi), with the name, SHA-256 and length of each source, functions,
  flags and caller;
- every Triton kernel launch.

Run one full judge pass (13 tests, 12 scored shapes, plus prepare()'s timing sweeps) per router draw for the original
and the rewrite. Require the same compile calls with byte-identical sources, the same kernels launched, and only
removed `def` headers or always-false checks missing from the executed lines. An import-time snapshot hashes every
module-level string.

**3. Near-copies as edits of a base.** Near-duplicate CUDA sources become `_edited_source(BASE, [(old, new), ...])`,
where each `old` must occur exactly once; a check rebuilds every original literal from its base and edits. Examples:
`moe_helper0` from `MOE_CUDA_SRC` with 42 edits, `f8donor` from `moe_helper0` with 74 edits.

**4. Blob expansion.** Each zlib+base64/base85 expression became a raw string literal of its decoded text, with an AST
check that the new tree equals the old one with each blob replaced by its decoded constant.

**5. Dead-branch inventory by configuration.** Read the configuration the judge actually runs and delete branches it
cannot reach. Examples from A.py: gluev2 branches (the tuner only tries `v2 in (False,)` and `FORCE_GLUEV2` is None)
and the 7 Triton kernels used only there; an sl_cluster layer always shadowed by sl_tile with the same test; Marlin
(prepare sets `st["bank"] = None` on every path); `bfp_GEMM_DIAG` branches (one called an undefined function). In
decode_layer, v75 dropped a stream module that prepare built but nothing had called since v52x, and v76 cut kinds
5/6/8/10 (~240 KB).

**6. Serving patch: production markers and diff hygiene.** Under the next5l production flags (fa3 target, fp8_e4m3 KV,
page_size 1, marlin, TP8/EP8, layernorm-SP min 1024), confirm every hunk runs by its `server.log` marker ("fused
TARGET_VERIFY", "SP p2p reduce-scatter in use", "Muse expert helpers on for passes of >= 4096 tokens", each seen 8x)
and list never-launched branches by bytes: `moe_fused_persistent<0>` (the grouped kernel takes only > 3,072 tokens and
FINE turns on from 2,048), an unused HybridAttnBackend, an unreachable reduce_results_read_once arm. Generate the
patch with one line of context, `git diff -U1 297e54f HEAD` (same unified diff, applies the same way). Share PTX and
wgmma helper headers across kernels instead of repeating them; prune generated kernels.

**7. Parallel JIT build under the prepare() limit.** A related judge limit: prepare() must finish in 300 s with a cold
extension cache. decode_layer compiled about 9 JIT extensions sequentially and failed (v36, v36s, v36s2);
`_parallel_build()` compiles them concurrently in threads at the start of prepare(), and the unused old attention is
no longer built. Measure cold prepare() with an empty torch_extensions directory before spending scored checks.

## Why it fits the hardware and the model

None of this is hardware-specific; it is the contest's constraint. It matters because the H200 kernel files embed
hundreds of KB of CUDA source per variant, and the serving patch carries whole custom kernels (grouped MoE, verify
attention) inside SGLang.

## Results

| Change | Before | After | Behaviour check |
|---|---|---|---|
| v18 attention, comment slimming | 1.16 MB | 950 KB | same 654,832-byte object |
| v75, dead stream module | 1,018,036 B | 979,115 B | okc check + fast d16 screen |
| v76, never-used kinds 5/6/8/10 | 1,034,820 B | 789,522 B | |
| A.py, blob expansion + edits + dead code | 909,865 B (1,456,923 expanded) | 979,551 B | judge median 0.9993 (0.9987, 0.9993, 1.0009) vs original; cold prepare 223 s vs 229 |
| B.py, blob expansion + edits | 998,367 B (1,139,283 expanded) | 861,426 B | judge median 0.9986, within trunk A/A spread 0.16%; cold prepare 159 s |
| serving -U1 diffs | | about -7% bytes | same diff |
| grouped kernel prune | 2,198 lines | 1,436 lines | same times |
| serving exact-AF baseline | | 384,358 B (cap 400,000) | |
| serving stack-next-sp "patch diet" (comments, docstrings, tab-indented CUDA), Nov 13 | 368,604 B | 299,761 B | C++ tokens identical; Python ASTs and bytecode identical apart from line numbers (checker caught an injected one-token C++ change and an extra Python statement); three kernel modules give byte-identical cubins and SASS on one H200 in the judge image |
| serving stack-next2 trim (dead branches under submission flags), Nov 14 | 306.8 KB | 282.2 KB (308.2 KB from 332.9 for the mb2 variant) | all 13 functions present in both trees have identical SASS and resources (only the never-launched `moe_plan_kernel` removed); TP4 rig 24/24 requests per arm, logprob gaps within each arm's own pass-to-pass range; $11.11 |

The A.py row is the saved final file (979,551 B); the clean-up subagent's own version was 979,085 B (the tested revision). The tracer runs showed 40 identical compile calls and 11 Triton kernels before and after. The next5l dead-code audit
found only about 2.7-3.8 KB of dead class A in a 353,337-byte patch (about 1%); packing one-operand-per-line wgmma asm
saved about 0.8 KB with identical SASS. The Codex-b inventory of Nov 19 authorized zero executable deletions. Codex-b's Nov 15-16 work shows the shared-helper route: one WGMMA wrapper family for both
grouped-MoE kernels saved 2,196 bytes (candidate 351,141 B) with all six kernels' instruction words and resources
matching locally; ten independent CUDA refactor arms (shared WGMMA 2,202 B, shared PTX plus vector add 979 B as one
dependency group, and others), each applied to stock and checked against its recorded source tree, together recovered
5,095 B (370,948 -> 365,853 B on the stripped Form A + W2 base) while keeping the 160/192 WGMMA widths and tree
kernels. A scan for further comment and blank-line removals beyond W2's trim found nothing left.

The cheapest byte saving touched no code at all. When a patch's size, not its content, is capped, the unified diff's
own metadata counts. Claude W2 (Nov 16, 02:50 PT) stripped the optional function-context text after the second `@@`
on every hunk header with one `sed`, then checked line by line that every changed line was a hunk header and a prefix
of its original. That saved 8,187 B on both Nov 17 tree builds (tree4-on-shrink8 353,118 -> 344,931 B; tree3 ->
344,563 B). A second pass (strip2) also dropped the 59 file-header `index <sha>..<sha>` lines: 343,245 B and 342,877 B,
56,755 B and 57,123 B under the 400,000 B cap. The proof was that the stripped and original diffs, applied to fresh
exports of stock 297e54fd with both `git apply --whitespace=nowarn` (the rig's method) and `patch -p1`, gave
byte-identical trees (sha256 and mode of all 6,075 files, four trees each), and both passed gate stage 1.

**Muse decode layer (Nov 1-3, 2026).** The leader file reached 995,635 B against the 1,000,000-byte cap. Cleanups that froze live MoE compiler inputs and dropped unused kernels cut 974,811 -> 924,978 B (-5.11%), 615,890 -> 531,956 B (-13.6%, 12 kernels removed, 20 live kernels word-identical), 551,962 -> 487,105 B (-11.75%) and 527,655 B (-14.33%), each timing-neutral. Not compiling four unreachable dense families (-6.54%) also cut cold prepare to 194.9 s.

## Tradeoffs and pitfalls

- Comment slimming is not always safe: slimming the layer's `_FUSED_ATTN_SRC` alone reproduced a CUDA "invalid
  argument" at its first launch in v56b while the control passed. The cause was never found. Re-run the failing
  case after any slimming.
- Cutting the Triton/FA3 attention fallback changed behaviour outside the judge's inputs: that path now raises
  RuntimeError. Mark such cuts explicitly; they are only safe if the judge's inputs are the only inputs.
- Dead code is not free while it exists: in the MoE kernel, 2,392 dead instructions cost +7.4 / +8.6 us when they moved
  the hot loops 38.6 KB higher, so pruning can also be a speed change. Re-time after pruning.
- Compression was banned mid-contest (Nov 2, "no obfuscated code"); size work done with compression had to be redone.
- When features cannot all fit (the tested KV and AF changes could not fit together within 400,000 bytes), measure
  bytes per feature and per delta; the serving lineage reports patch size and signed byte change for every delta.
- Retain fallbacks without proof of deadness: the inventory's rule.
- **A branch can look dead under one model config and be live in the checkpoint.** Dev A's mergeability audit of
  stack-next2 estimated ~31 KB of deletable code but the trim landed at 24.7 KB: the BF16 branch of
  `_experts_are_rank_local` was marked dead because "our NVFP4 checkpoint always builds FP4 experts", but Muse mixes
  BF16 (layers 0 and 61) and NVFP4 expert layers, and without that branch the server failed at startup in the first
  rig run. The net cut also included ~10.6 KB of new short comments for reviewers. Prove deadness with a run, not by
  reading the flags.
- Keep the checks and markers that cost bytes but carry meaning: Dev A kept ~5 KB of shape checks and one-time log
  lines, the only sign in a server log that a fast path ran.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel builds to fit the startup budget](<../serving-system/inline-cuda-build-in-prepare.md>)
- [Rewrite an append-only agent-evolved kernel file into kernel families plus a route table](<./consolidate-agent-evolved-kernel-file.md>)
- [Model the judge's contract: what is timed, SOL formula, prepared-state cloning, canonical checks](<./judge-contract-model.md>)
- [Contest process lessons: deletion ceilings, random pads, many variants per session](<./contest-process-lessons.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)

<!-- END GENERATED REFERENCES -->
