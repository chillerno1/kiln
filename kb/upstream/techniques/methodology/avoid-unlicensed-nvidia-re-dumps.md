---
id: avoid-unlicensed-nvidia-re-dumps
name: Don't build on unlicensed NVIDIA machine-description dumps
category: methodology
secondary_categories:
  - low-level-gpu
summary: When building SASS tooling (assemblers, hazard checkers, latency tables), take encodings
  and latencies from appropriately licensed projects and from disassembling your own binaries, and
  do not vendor or build on unlicensed dumps of NVIDIA's machine descriptions or decompilations of
  ptxas.
hardware:
  - any NVIDIA GPU
  - RTX 5090 (sm_120a)
hardware_features:
  - nvdisasm
  - cuobjdump
  - SASS control codes and latency tables
model_features: []
models: []
bottleneck: other
related:
  - sm120-sass-control-code-hazard-model
  - sass-schedule-mutation-search
  - sass-listing-and-cubin-patching
  - binary-image-parity-harness
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: policy; no measured effect. cicuvc/nvidia-sass-document and mattmacy/sassas marked 'Do not
      vendor'; licensed sources (cubit MIT, Mesa NAK MIT, basalt Apache-2.0, F2Asm NCSA) used
      instead
lineage:
  origin: the project's policy for the sass-lab project, set on 2026-10-13 from a research agent's
    reading of the CUDA EULA v13.4 section 1.2 and its survey of public SASS projects.
  credit:
    - the project team
    - sass-lab research agent (Claude)
  confidence: high
  source_urls:
    - https://docs.nvidia.com/cuda/eula/index.html
    - https://github.com/cicuvc/nvidia-sass-document
    - https://github.com/kacper-daftcode/cubit
    - https://github.com/sunnypatell/basalt
    - https://github.com/tinygrad/tinygrad/pull/9521
---

## What it does

Hand-written or machine-edited SASS needs knowledge NVIDIA does not publish: instruction encodings, control-code
fields (stall counts, yield, scoreboards) and fixed latencies. Public projects supply it, but they got it in different
ways and under different licenses. This entry is the rule the project team set for the sass-lab project (a Rust-to-SASS compiler
effort targeting the RTX 5090, sm_120a) on what may be used as a source: properly licensed reverse-engineering
projects are fine, disassembling binaries on your own machine for private analysis is fine, and repositories that
redistribute NVIDIA's own machine-description dumps without any license, or that come from decompiling ptxas, are not
something to vendor or build tooling on.

## How it works

The rule has three parts, and the way it was set matters for applying it.

1. **Read the EULA clauses that apply.** The research agent quoted CUDA EULA v13.4 (updated 2026-01-26) section 1.2:
   Limitation 1, "You may not reverse engineer, decompile or disassemble ... any portion of the SDK"; Limitation 8,
   no reverse engineering of output generated using SDK elements "for the purpose of translating such output artifacts
   to target a non-NVIDIA platform"; Limitation 2, no derivative works of the SDK. Its reading (explicitly not legal
   advice): running nvdisasm on cubins you compiled is ordinary use of the tool; Limitation 8 is about targeting
   non-NVIDIA hardware, which does not apply; nothing forbids producing your own cubins; decompiling the ptxas binary
   itself would breach Limitation 1.
2. **Sort sources by license and provenance.** In `notes/RESEARCH.md` the survey ranked cubit + blackwell-isa (MIT,
   Rust, sm_120 assembler/scheduler with JSON ISA tables), Mesa NAK (MIT; its sm100 latency CSVs are labeled "provided
   by NVIDIA"), basalt (Apache-2.0, clean-room sm_120 hazard checker), F2Asm (NCSA) and CuAssembler (MIT) as usable.
   It marked `cicuvc/nvidia-sass-document` (no license; contains NVIDIA machine-description dumps: an encoding
   database, latencies and register notes for sm_70 through sm_120, with claimed sm_90 coverage of 197/207
   instructions) and `mattmacy/sassas` "Do not vendor", and flagged the gh.evko.io "PTXAS
   Reverse Engineering Reference" as built from decompiling ptxas.
3. **Use the licensed sources as cross-checks, not ground truth,** and confirm hazard claims on the GPU (see
   [binary-image-parity-harness](<./binary-image-parity-harness.md>)).

The first version of the rule in `BRIEF.md` was stricter than the final one: run nvdisasm/cuobjdump only on cubins we
compiled, never disassemble NVIDIA's own binaries (ptxas, the driver, cuBLAS), and don't build on projects that did.
At 2026-10-13 17:53 PT the project team relaxed it in the session: "you can use other projects that did reverse engineering on
binaries. There's no legal premise against using appropriately licensed projects. Feel free to obj dump binaries you
have on this machine." The agent's restatement, which became the working rule: build on properly licensed RE
projects, extract SASS from NVIDIA's shipped library binaries locally to expand the corpus, and keep that derived data
out of anything public.

## Why it fits the hardware and the model

There is no public SASS specification for sm_90, sm_100 or sm_120; NVIDIA documents opcode names and nothing below.
Any SASS-level tool for these targets therefore rests on reverse engineering, and on Blackwell it rests mostly on
young 2026 hobby projects. The provenance of the tables matters more here than for higher-level code, because the
tables end up embedded in the tool.

## Results

Policy only; nothing was measured. In practice sass-lab used cubit as a cross-check oracle and table source, basalt
as a differential hazard pre-filter, and its own corpus of disassembled cubins (including NVIDIA library binaries
after the project's clarification) for statistics, and kept the unlicensed repositories out of the tree.

## Tradeoffs and pitfalls

- The unlicensed dumps are technically the richest sources (sm_90 coverage claims of 197/207 instructions, latency
  tables), so the rule gives up information. The licensed projects cover less, especially for Hopper's async units.
- No license is not the same as permissive: without a license there is no grant to copy or redistribute.
- The rule distinguishes local, private analysis (allowed after the clarification) from published derived data (keep
  out). A tool that ships latency tables extracted from NVIDIA libraries would cross that line.
- Licensed projects still make unverified claims. basalt's README claims no interlock for fixed-latency ops; sass-lab
  treated that as something its own microbenchmarks had to confirm, and found basalt missed real hazards.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [1. License Agreement for NVIDIA Software Development Kits — EULA](<https://docs.nvidia.com/cuda/eula/index.html>)
- [cicuvc/nvidia-sass-document](<https://github.com/cicuvc/nvidia-sass-document>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)
- [SASS assembler \[wip\]](<https://github.com/tinygrad/tinygrad/pull/9521>)

## Related techniques

- [Volta+/sm_120 SASS control-code and hazard model](<../low-level-gpu/sm120-sass-control-code-hazard-model.md>)
- [Verified search over SASS schedules and control bits](<../low-level-gpu/sass-schedule-mutation-search.md>)
- [SASS control-field listing and in-place cubin patching](<../low-level-gpu/sass-listing-and-cubin-patching.md>)
- [Reference-vs-candidate kernel image parity harness (bit-exact GPU validation of SASS edits)](<./binary-image-parity-harness.md>)

<!-- END GENERATED REFERENCES -->
