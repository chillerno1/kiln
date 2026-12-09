---
id: sass-assembler-construction
name: "Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables"
category: low-level-gpu
secondary_categories:
  - methodology
summary: Learn each SASS instruction encoding as an affine map over GF(2) from (disassembly, 128-bit
  word) pairs that cover every operand and modifier form, and take the dependency, scoreboard and
  latency design from Mesa NAK as the template for a SASS compiler; in SASS Lab only the corpus was
  built, because the Phase 0 gate failed.
hardware:
  - RTX 5090 (sm_120a)
  - H100/H200 (sm_90a)
  - B200 (sm_100a)
  - Rubin (sm_107)
hardware_features:
  - SASS 128-bit instruction encodings
  - control fields
  - scoreboards
  - vendor latency tables
  - nvdisasm -raw/-json/-hex/-plr
model_features: []
models: []
bottleneck: other
related:
  - sass-listing-and-cubin-patching
  - sass-schedule-mutation-search
  - sm120-sass-control-code-hazard-model
  - hand-sass-headroom-gate
  - hand-written-sass-kernels
  - sm120-instructions-nvcc-does-not-emit
  - typed-rust-kernels-cuda-oxide
  - sass-scheduler-mined-from-vendor-schedules
projects:
  - project: sass
    status: experimental
    date: 2026-10-13
    result: corpus of 350 kernels / 384,984 instructions / 77 base opcodes / 215 opcode+modifier forms;
      generated snippets cover 207/215, plus local NVIDIA library SASS 215/215; GF(2) encoder and
      NAK-seeded latency model not built (SASS-vs-PTX gain 2.6-2.9%, below the 10% gate)
lineage:
  origin: "Encoder learning: F2Asm (Jiading Gai, arXiv 2608.20532) and CuAssembler's linear solve
    (cloudcores). Compiler template and latency tables: Mesa NAK, the open-source Rust NVIDIA shader
    compiler in Mesa (nouveau/NVK). The corpus-building approach was set by the project's SASS Lab
    brief."
  credit:
    - Jiading Gai
    - cloudcores (CuAssembler)
    - Mesa NAK / NVK developers (Collabora et al.)
    - the project team (brief)
    - sunnypatell (basalt, third-party results)
    - kacper-daftcode (cubit, third-party guards)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2608.20532
    - https://docs.mesa3d.org/drivers/nvk/external_hardware_docs.html
    - https://github.com/JiadingGai/f2asm
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/kacper-daftcode/cubit
    - https://github.com/sunnypatell/basalt
    - https://gitlab.freedesktop.org/mesa/mesa
    - https://www.collabora.com/news-and-blog/news-and-events/mesa-25.2-brings-new-hardware-support-for-nouveau-users.html
---

## What it does

NVIDIA publishes no SASS encoding spec for Hopper or Blackwell, and every route to the GPU (nvcc, Triton, Rust via
PTX) ends in ptxas, which owns register allocation, scheduling and control bits. the project's SASS Lab (Oct 2026) asked
whether owning that layer is worth it, with a Rust compiler that emits SASS directly as the long-term idea. Building
one needs three things: an encoder for every instruction form you emit, a cubin writer (see
[sass-listing-and-cubin-patching](<./sass-listing-and-cubin-patching.md>)), and a latency and hazard model to set stall counts and scoreboards.

This page covers the encoder and the latency model. The encoder is learned, not reverse-engineered by hand: collect
pairs of instruction text and 128-bit word that exercise every operand and modifier bit, then solve, per instruction
key, for which bits each field sets. The latency model starts from Mesa NAK's tables, the only openly licensed
latency data that came from NVIDIA.

## How it works

**1. Corpus (built, commit [revision omitted]).** The agent built pocket-engine's kernels from its committed HEAD for sm_120a
(350 kernels, 384,984 instructions), then wrote a snippet generator that varies operand sources across the forms
those kernels use: register, uniform register, immediate, negate/abs/not modifiers and `RZ`, across ALU,
conversion, memory, warp, control and MMA instructions. `nvdisasm -raw / -json / -hex / -plr` gives the pairs
(`sasspairs`); `shapes` classifies each instruction's operand shape; `coverage` compares form sets. Result: 77 base
opcodes and 215 opcode+modifier forms in our kernels; the snippets cover 207 of the 215, and SASS from the local
NVIDIA libraries covers the last 8.

**2. GF(2) encoder solve (planned, not built).** The F2Asm method treats each instruction key (opcode plus modifier
set) as an affine map over GF(2) from its field values to the 128-bit word: word = A·fields XOR b. With enough pairs
whose fields vary independently, Gaussian elimination recovers A and b; an input whose fields fall outside the
learned span is rejected instead of guessed. Per the F2Asm description our survey recorded, it was trained on 3,225
cubins for sm_90/90a, sm_100 and sm_107, reassembles text sections exactly, does not synthesize control fields, and
keeps capmerc sections unchanged; only the learning core and a Rubin (sm_107) encoder are released (NCSA license),
and it does not cover sm_120. CuAssembler (MIT, sm_60 to sm_86) uses the same linear-solve idea and is also a good
reference for ELF and EIATTR handling. The brief's tests for our encoder: re-encode the whole corpus bit-exact with
control bits, and generate new operand combinations that nvdisasm must decode back to the same text.

**3. Latency and hazard model (planned, seeded from NAK).** Mesa NAK (`src/nouveau/compiler/nak`, Rust, MIT) has
`sm70_encode.rs` (about 4.8k lines) covering Volta to Blackwell, including HMMA, IMMA and LDSM but not QMMA, HGMMA
/ WGMMA or TMA. Its `latencies/sm100/*.csv` files are RAW/WAR/WAW tables marked as provided by NVIDIA for B100 and
padded for RTX parts; there is no Hopper table, so Hopper falls back to a conservative path. The plan was to seed our
sm_120 table from those CSVs, compare with NAK's `sm120_instr_latencies.rs` and ptxas's own choices, and confirm
with microbenchmarks timed by `clock64` / `%globaltimer` (fixed latencies from dependent chains, scoreboard
behaviour of LDG/LDS/LDSM/MUFU/HMMA/QMMA/SHFL, smallest safe stall per producer/consumer pair).

## Why it fits the hardware and the model

The approach depends on two properties of NVIDIA SASS since Volta: fixed 128-bit words, and encodings that are
close to linear in their fields, which is what makes the GF(2) solve work. Control fields (stall, yield, scoreboards,
reuse) sit in fixed high bits, but on sm_120 they are not a free knob (see [sm120-sass-control-code-hazard-model](<./sm120-sass-control-code-hazard-model.md>)),
so the encoder alone does not give you a safe compiler.

## Results

Only step 1 ran. The corpus is complete (215/215 forms). The project stopped before the encoder because the
Phase 0 gate failed: the best direct-SASS edit beat the best PTX-level kernel by 2.6 to 2.9% on `qtile_q4_k_32`
(RTX 5090, Qwen3.5-9B Q4_K_M FFN up projection at 32 tokens) and added 0 to 0.4% end to end, against a required
~10%. SASS Lab's report concluded that the remaining headroom is in overlap and register budget, and moved kernel
work to typed Rust at the PTX level (cuda-oxide) instead.

**Third-party sm_120 assemblers that did get built (basalt and cubit, vendored in `[local path]`, not
run by us).** basalt (sunnypatell) learns its instruction database by differential probing of ptxas output rather
than a GF(2) solve, and reports: 12,395 of 12,400 corpus instructions reassembled bit-identical at -O3; 4,585,336 of
5,237,448 instructions (87.5%) from NVIDIA's shipped nvjpeg, curand and cusolverMg kernels assembled to the exact
bytes, the rest refused by name, 0 wrong; 845 of 866 register operand slots write-through-and-read-back correct; and
219,000 fuzzed operand mutations that all satisfied assemble(text) -> disassemble == text. Re-deriving the model from
a second toolchain (CUDA 13.0.3 vs 13.3.1) changed 195 of 343 exemplar words but 0 operand fields. cubit
(kacper-daftcode) is a Rust SM120 assembler/disassembler that round-trips cubins and can patch SASS into an nvcc
cubin's ELF; its docs record the class-default upper control bits each opcode needs to decode at all, and a guard
layer that refuses known-bad encodings.

## Tradeoffs and pitfalls

- Building an encoder, cubin writer and hazard model is a large project; SASS Lab's gate exists so it only starts
  when a measured >=10% win needs it (see [hand-sass-headroom-gate](<../methodology/hand-sass-headroom-gate.md>)).
- Learned encoders know only what the corpus exercised. Generate snippets that vary every operand source; our
  kernels alone missed 8 of 215 forms.
- NAK's latency data is for B100, padded for RTX; treat it as a seed and confirm on the part. It has no QMMA,
  HGMMA or TMA encodings.
- Encoding traps basalt hit (third-party): a branch target is `address + 16 + 4 x signed(bits[16:23] ++
  bits[34:81])`, split across the word, so a contiguous search finds nothing and a harvested BRA word jumps to the
  harvested kernel's label; a register's negate is a separate bit far from its field (`-R0` source 1 at bit 72,
  source 2 at bit 63) but a minus on a float literal is IEEE bit 31 inside the value; `|R0|` is a register with a
  modifier, not a literal, and confusing the two left a form with no encoding; `PLOP3.LUT`'s predicate slot packs a
  uniform flag, number and negate in five bits.
- Corpus rejections hide gaps. basalt's snippet generator counted ptxas rejections as "form not available" and so
  silently lost all 22 half-precision kernels (`ld.global.f16` is not PTX), bitwise atomics typed `.s32`, `div.f32`
  without a rounding mode and more; sort rejection reasons into PTX errors (a bug) and real negatives.
- Encoder guards worth copying from cubit (third-party): PRMT is encoded in hardware operand order `(d, a, sel, b)`,
  not PTX order; `IMAD.HI` is not encodable on sm_120 (silicon runs a harvested HI word as `IMAD.WIDE.U32`, clobbering
  `Rd+1`); predicate index 7 is `PT`, so a literal `P7` is an error; 4-operand `IMAD.WIDE` takes a 64-bit addend pair;
  and on sm_120 the upper 32 control bits carry per-class mode bits (bits 19:17 = 0b111) without which nvdisasm reports
  "Unrecognized operation for functional unit 'uC'" and the GPU raises illegal instruction.
- Don't vendor sources with unclear licences: the survey flagged cicuvc/nvidia-sass-document and mattmacy/sassas as
  unlicensed and containing NVIDIA machine-description dumps.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Learning Exact NVIDIA SASS Encoders with $\\mathbb{F}_2$ Linear Algebra](<https://arxiv.org/abs/2608.20532>)
- [External Hardware Documentation and Resources — The Mesa 3D Graphics Library latest documentation](<https://docs.mesa3d.org/drivers/nvk/external_hardware_docs.html>)
- [JiadingGai/f2asm](<https://github.com/JiadingGai/f2asm>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [sunnypatell/basalt](<https://github.com/sunnypatell/basalt>)
- [Mesa / mesa · GitLab](<https://gitlab.freedesktop.org/mesa/mesa>)
- [Mesa 25.2 brings new hardware support for Nouveau users](<https://www.collabora.com/news-and-blog/news-and-events/mesa-25.2-brings-new-hardware-support-for-nouveau-users.html>)

## Related techniques

- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [sm_120 instructions said to be reachable only from hand SASS (FP8 pack, REDUX, MUFU.TANH)](<./sm120-instructions-nvcc-does-not-emit.md>)
- [Typed Rust GPU kernels via cuda-oxide with an inline-PTX escape hatch](<./typed-rust-kernels-cuda-oxide.md>)
- [SASS control-bit scheduler with per-pairing requirements mined from ptxas output](<./sass-scheduler-mined-from-vendor-schedules.md>)

<!-- END GENERATED REFERENCES -->
