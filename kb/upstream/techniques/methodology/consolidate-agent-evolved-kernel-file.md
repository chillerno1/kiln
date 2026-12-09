---
id: consolidate-agent-evolved-kernel-file
name: Rewrite an append-only agent-evolved kernel file into kernel families plus a route table
category: methodology
secondary_categories:
  - launch-fusion
  - serving-system
summary: When agent hill-climbing has grown a kernel submission by appending redefinitions and
  CUDA-text patchers, trace what each scored shape actually runs, then rebuild it as one source per
  kernel family with compile-time named specializations, one route table and one prepare(),
  migrating in steps that each stay a complete layer judged for structural, SASS and timing parity.
hardware:
  - H200 (sm_90a)
hardware_features:
  - PDL griddepcontrol.wait / launch_dependents
  - wgmma
  - TMA
  - cuBLASLt pinned algorithms
  - CUDA graphs
model_features:
  - MoE 32 local experts of 256 top-8 (TP8/EP8 slice)
  - sliding and full attention layers
  - 12 scored token counts T
models:
  - Muse Spark challenge model (muse_decode_layer)
bottleneck: other
related:
  - pin-prepare-time-autotune-choices
  - pdl-trigger-wait-placement
  - pdl-chain-vs-megakernel
  - verifier-gated-agent-hill-climb-harness
  - lossless-12bit-bf16-weight-codec
  - inline-cuda-build-in-prepare
  - aa-calibrated-keep-rule
  - contest-process-lessons
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-03
    result: "931 KB base -> 871 KB skeleton at parity (+0.12% overall, every shape within 0.5%, cold
      prepare 158 s vs ~230 s); 757 KB clean file scored 2.4274 officially (old line's best 2.4044);
      rw's 1:12 PM file 2.4708, #7 on the decoder board"
lineage:
  origin: Original to the Muse kernel team, on the project's request ('absolutely rewrite it into an
    accurate, readable, understandable code that's also performant'). The organizers' requirement
    for plain readable source and the 1 MB size cap set the constraints.
  credit:
    - the project team
    - Muse kernel team (design subagent; lanes rw, lean, dattn, d16moe, smallt; trunk)
  confidence: high
  source_urls: []
---

## What it does

The Muse decoder-layer submission was a single plain-text Python file with embedded CUDA, grown by many agent lanes
over weeks of hill-climbing. Each keep was appended rather than integrated, so by 2026-11-02 the leader (`base.py`,
931,141 bytes against a 1,000,000-byte cap, official 2.396x) was "an append-only history rather than a program": 402
Python functions; `_after_attention` defined 8 times plus 5 wrappers, 13 layers in all, each handling some shapes and
deferring the rest; 54 source-builder functions that patched CUDA text; 46 sources compiled into 40 extensions; five
dense-GEMM variants; and a prepare() with 37 stacked layers that timed alternatives at load. Nobody could say which
code a given shape ran, cold prepare took ~230 s, and the file was close to the size cap and far from the organizers'
"readable" bar.

The rewrite replaced it with modules (one CUDA source per kernel family, with named specializations), one route table
from scored shape to an explicit pipeline, one prepare() with no timing, and a bundler that joins the modules into the
single submission file. It moved over in steps, each a complete passing layer compared against the old file.

## How it works

**1. Trace first.** A design subagent ran nsys on all 12 scored shapes and wrote `research/rewrite/SPEC.md`: what the
layer computes, which kernel and extension serve each step of each shape, the graph structure and PDL edges, the
prepared state each shape reads, and prepare()'s timed choices. Tools in `trace/tools/` regenerate `plan.json` for any
candidate; `compare_plan.py BASE CAND` diffs node count, kernel symbol and template arguments, grid, block, cluster,
dynamic shared memory, registers and in-edge type per shape (exit 1 on any difference). Its A/A run (base.py captured
on both boxes) matched node for node except boundary warps prepare() times, while node timings moved up to 6.7 us
between boxes, so timing diffs only point where to look; speed is judged by paired judge runs on one box.

**2. Target structure** (SPEC section 3):

- One CUDA source per kernel family; each per-shape variant is a template parameter or `constexpr` member of a named
  config struct chosen in the route table. Python never edits CUDA text; old `-DOKC_*` flags become template
  parameters; `#if` only for architecture.
- Specializations must be compile-time. A runtime flag in a hot kernel is a regression: dead code cost 7.4-8.6 us for
  38.6 KB of instruction fetch, runtime-chosen MMA accumulators serialized every MMA, shared runtime-width bodies cost
  +83/+107 us (all from the team's traps list).
- One route table, `layer.ROUTES[(T, layer)] = Pipeline(...)`, an ordered list of steps (Qkv, Attention,
  OProjMoments, PoolRouter, Route, Moe, Unpool, Finish), each naming its kernel family, config and buffers, plus a
  `GENERIC` entry for untimed T. No function wraps another definition of itself.
- One prepare(): build extensions, pack weights for the layouts the routes use, build pinned cuBLASLt plans, allocate
  guarded workspaces, return a frozen State. No timing.
- Modules with interfaces: `header.py`, `common.cuh`, `dense.cu/.py`, `attention.cu/.py`, `moe_common.cuh`,
  `moe_small.cu`, `moe_reader.cu`, `moe_wgs.cu`, `moe.py`, `glue.cu/.py`, `layer.py`; estimated 490 KB total, with
  extensions dropping from 33 to 6 and each `.cu` instantiating only the configs the table names.

**3. Bundler.** `bundle.py src/ out/submission.py` concatenates modules in fixed order, embedding each `.cu`/`.cuh` as
`NAME_CU = r"""..."""`, drops lines between `# bundle: dev-only begin/end` markers, and checks the first-line problem
tag, that no embedded file contains `"""` or ends in a backslash, that the result parses, and that it is under
1,000,000 bytes. Headers reach `.cu` files by string concatenation, never `#include` of a path.

**4. Migration** (SPEC section 6), every step a complete layer passing all 13 tests and 12 shape checks on at least two
router draws, judged against base.py with a median of 3 paired runs requiring >= 0.99 per shape and >= 0.997 overall:

- Step 1: route-table skeleton over base.py's own kernels (base.py renamed `legacy.py`; each step class an adapter
  calling the same legacy extension with the same arguments). Identical `plan.json` required.
- Step 2: one prepare() building only the 20 extensions the scored shapes call plus 3 the tests call; delete the 10
  never-called builds and their patchers. Timing measured over at least 4 prepare placements, because state size and
  allocation order change.
- Steps 3a-3d, parallel lanes: glue, dense, attention, MoE (largest, last). Each replaces one family and deletes the
  legacy code it replaced in the same commit, gated by a per-kernel SASS gate (`sass_inventory.py`: registers, stack
  and spill bytes equal; instruction count within 1%; HGMMA/HMMA/QGMMA, UTMALDG/UBLKCP, SYNCS, BAR and ACQBULK counts
  equal) and zero structural diff.
- Step 4: delete legacy, bundle, final size / cold prepare / paired judge / three router draws.

## Why it fits the hardware and the model

At 2-20 us per kernel on H200, small structural changes cost measurable time: moving a PDL `griddepcontrol.wait` or
`launch_dependents` to "the start" or "the end" of a kernel loses microseconds per node, and a runtime branch in a
wgmma loop can serialize the MMAs. That is why the rewrite gates on SASS counts and graph structure, not only on
correctness and a timing ratio. The 12 scored token counts (T = 1, 8, 16, 32, 128, 256, sliding and full) each had a
different winning pipeline, which a route table makes explicit instead of burying it in wrapper chains.

## Results

From `hj/EVOLUTION_HISTORY.md`:

| Milestone | Result |
|---|---|
| Skeleton with one prepare() kept 2026-11-02 18:11 (commit [revision omitted]) | one route table; one prepare() building 23 extensions instead of the 37-layer stack, no timing; parity +0.12% overall, every shape within 0.5%; cold prepare 158 s (base ~230 s); 871 KB |
| Standalone module checks | glue passes SASS equivalence, as do the MoE 16/32-token reader and small-token families; attention 17 of 18 kernels |
| rw's 757 KB clean file (`research/rewrite/rw-0559.py`) | 2.4274 official, the team's best then (old 931 KB line's best 2.4044), about #13 |
| rw's 1:12 PM keep 2026-11-03 (+0.58% over 11:41) | 2.4708 official, #7 on the decoder board, the team's first top-10 |

After the clean file landed, every decoder lane switched to working on the modules, with trunk porting its own
post-base speed keeps into them.

## Tradeoffs and pitfalls

- **Judge keeps against your own incumbent, not the old base.** rw's keeps were judged against base.py, so the
  reported "+0.24 .. +0.60%" were distances from base, flat all day, not step gains; official scores of rw's files that
  day (2.4274, 2.4409, 2.4126, 2.4708, 2.4480, 2.4179) were noise around one level. The fix: rw compares with its own
  incumbent (layer >= 0.999, shapes >= 0.99), refactor-only keeps end, and merged lane wins report expected vs
  measured gain.
- **Pinning a choice prepare() used to make costs speed.** The first skeleton lost 2.3% on verify 16 because it pinned
  the 128-token route, while base.py's fresh prepares picked the fused policy there. Trace the choices across several
  fresh prepares before pinning ([pin-prepare-time-autotune-choices](<./pin-prepare-time-autotune-choices.md>)).
- **Wrapper chains encode decisions.** For example the T=1 O-with-moments pipeline was taken only when the O plan's
  `base4 & 127` (computed from the weights) was in 1..112; a judge weight seed with other exponents would take the
  other branch. Step 1 has to reproduce each such decision as a named route or prepare-time flag.
- **PDL placement is part of the kernel's contract.** Keep every wait and trigger at the same program point, mark it
  with a comment saying why, and count them in the SASS gate.
- **The organizers' checker reads text.** The bundle gate also refuses the string `requests.`, because the checker
  treats it as network use; a 03:44 file was rejected for three comments containing it.
- The rewrite costs days of lane time during a contest; the team kept the old file submittable as a fallback until
  the rewrite reached parity.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Lossless fixed-length 12-bit BF16 weight codec](<../quant-weights/lossless-12bit-bf16-weight-codec.md>)
- [Compile CUDA extensions in-process with torch load_inline inside prepare(), with parallel builds to fit the startup budget](<../serving-system/inline-cuda-build-in-prepare.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Contest process lessons: deletion ceilings, random pads, many variants per session](<./contest-process-lessons.md>)

<!-- END GENERATED REFERENCES -->
