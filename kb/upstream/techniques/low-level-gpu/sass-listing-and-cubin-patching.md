---
id: sass-listing-and-cubin-patching
name: SASS control-field listing and in-place cubin patching
category: low-level-gpu
secondary_categories:
  - methodology
summary: Decode each 128-bit SASS word with its control fields (stall, yield, scoreboards, wait
  mask, reuse), and edit kernels either by same-size in-place .text patching or by a cubit
  frozen-text disassemble/reassemble round trip; on sm_120a the driver runs .text and ignores the
  Mercury capmerc sections, so neither path needs an ELF writer or a Mercury model.
hardware:
  - RTX 5090 (sm_120a)
hardware_features:
  - SASS 128-bit instruction encoding
  - "control word: stall, yield, 6 scoreboards, wait mask, reuse flags"
  - cubin ELF .text.<kernel> sections
  - .nv.info EIATTR offset lists and REGCOUNT
  - .nv.capmerc.* / .nv.merc.* (Mercury) sections
model_features: []
models: []
bottleneck: other
related:
  - sass-schedule-mutation-search
  - sass-assembler-construction
  - sm120-sass-control-code-hazard-model
  - fixed-clock-ncu-replay-timing
  - hand-sass-headroom-gate
  - sm120-instructions-nvcc-does-not-emit
  - hand-written-sass-kernels
projects:
  - project: sass
    status: default
    date: 2026-10-13
    result: every SASS Lab / sass-gemm variant built this way and validated bit-exact; cubit frozen
      round trip byte-identical for 347/350 pocket-engine kernels with local fixes (0/350 stock);
      randomizing all 350 capmerc sections (1.13 MB) left outputs and timings bit-identical
lineage:
  origin: Control-word layout first published for Volta/Turing by Jia et al. (Citadel
    microbenchmarking papers) and used by maxas, turingas and CuAssembler; our listing tool is
    original code. cubit (kacper-daftcode) is the sm_120 assembler used for the round trip. The
    no-ELF-writer constraint and the Mercury experiment were set by the project's briefs; the
    same-size patcher and the Mercury results are ours.
  credit:
    - Zhe Jia, Marco Maggioni et al. (Citadel)
    - Scott Gray (maxas)
    - cloudcores (CuAssembler)
    - kacper-daftcode (cubit)
    - the project team (briefs)
    - SASS Lab / sass-gemm agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1804.06826
    - https://arxiv.org/abs/1903.07486
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/kacper-daftcode/blackwell-isa
    - https://github.com/kacper-daftcode/cubit
    - https://github.com/kacper-daftcode/vLLM-Moet
    - https://www.thesoftwarefrontier.com/p/how-cuda-binaries-actually-work
---

## What it does

Before any SASS-level experiment (changing a stall count, moving a wait, swapping two instructions) you need two
tools: a listing that shows exactly what ptxas emitted, control bits included, and a way to put an edited kernel
back into a cubin the driver will run. SASS Lab and sass-gemm (the project's Oct 2026 RTX 5090 projects) built both without
writing a cubin ELF writer and without understanding NVIDIA's undocumented Blackwell "Mercury" (capmerc) sections:

- `sasslist.py` decodes every 128-bit word into its control fields.
- Same-size edits overwrite 16-byte words in place inside `.text.<kernel>`.
- Text-level edits go through cubit's frozen-text round trip, after fixing local bugs that otherwise undo edits
  silently.
- A set of Mercury experiments showed that on driver 615.71 the sm_120a loader executes `.text` and ignores capmerc
  contents, which is what makes the first two paths sufficient.

## How it works

**Control-field listing.** Since Volta every SASS instruction is 128 bits and the scheduling control lives in the
high bits. `sasslist.py` pairs `cuobjdump -sass` text with the raw words and decodes:

| Field | Bits | Meaning |
|---|---|---|
| stall | 105-108 | cycles to wait before issuing the next instruction |
| yield | 109 | 0 means yield (let the scheduler switch warps) |
| write barrier | 110-112 | scoreboard this instruction sets on completion (7 = none) |
| read barrier | 113-115 | scoreboard released when sources have been read (7 = none) |
| wait mask | 116-121 | one bit per scoreboard SB0-SB5 to wait on before issue |
| reuse | 122-125 | operand reuse-cache flag per source slot |

```python
def ctrl_of(w):
    return {"stall": (w >> 105) & 0xF, "yield": (w >> 109) & 1, "wbar": (w >> 110) & 7,
            "rbar": (w >> 113) & 7, "wait": (w >> 116) & 0x3F, "reuse": (w >> 122) & 0xF}
```

Each line prints as `offset [Bwait:Rrbar:Wwbar:Y:Sstall] r<reuse> instruction`. The module is importable
(`load(cubin, kernel) -> [{off, text, word, ctrl}]`) and is the base of the stall rewriter, the mutation search and
the region profilers.

**Same-size in-place patching (`cubin_text.py`, `sass_patch.py`, `set_stall.py`).** Read the ELF section headers
(`struct`-unpacked `e_shoff` / `e_shnum`), find `.text.<kernel>`, compute each instruction's file offset and splice
new 16-byte words: changed control bits, two adjacent instructions swapped, an instruction replaced by `NOP`.
Because the instruction count does not change, the `.nv.info` offset lists (`EXIT_INSTR_OFFSETS`,
`COOP_GROUP_INSTR_OFFSETS`, mbarrier offsets), relocations and branch targets all stay valid, so nothing else in
the file needs touching. SASS Lab used `readelf` for section offsets and the same byte-splice approach.

**cubit frozen-text round trip.** For edits that are easier in text (Python transforms on instruction lists), the
path is `cubit disassemble --frozen` -> edit -> `cubit asm --template <original.cubin>`. Frozen mode keeps each
instruction's exact encoding as a template and re-encodes only what changed. On the 350-kernel pocket-engine corpus:

| Check | Result |
|---|---|
| plain text round trip (re-encode cuobjdump text) | 371,371 of 384,984 instructions (96.5%); 12,588 encode errors (`I2F.U16` / `I2F.U8` not in cubit's table) |
| slots kept only as `__raw__` hex | 10,294 (2.7%), mostly `CS2R`, `LDG.E.NA.128.CONSTANT`, `IMAD.HI.U32`; their control bits stay editable |
| frozen round trip, `.text` byte-identical | 347 of 350 kernels (fails: `gdn_norm`, a mis-decoded `BRA.DIV` target; `attn_ws_g4/g6` Hopper stubs, `.param` size vs EIATTR) |
| whole cubin byte-identical | 347 of 350 with the local switches, 0 of 350 with stock cubit |

On sass-gemm's own GEMM kernels the plain text round trip covered 91.8% of instructions; `IMAD.HI`, which ptxas
emits and which runs correctly, was refused.

**Mercury experiments (`phase0/mercury/run_mercury.py`).**

1. Splice `FADD R7, R2, 1.5` -> `2.5` into `.text.addk`, leaving all 11 Mercury sections untouched: the GPU adds 2.5.
2. A build compiled with `2.5f` has a byte-identical capmerc section to the `1.5f` build, and the instruction words
   do not appear in capmerc (226 bytes for that kernel). Code is neither carried in nor regenerated from capmerc.
3. Zeroing or randomizing `.nv.capmerc.text.addk` still loads and runs correctly.
4. The full pocket-engine image with all 350 capmerc sections randomized (1.13 MB) gives bit-identical outputs and
   timings (`qtile`, `qmma`, `qgemv`, `bench-attn --check`, `bench-gdn --check`).
5. In sass-gemm, patching one `HMMA` to `NOP` changes 261,687 output elements, and zeroing all capmerc sections runs
   bit-exact (driver 615.71).
6. cubit's static-stub cubins and Mercury-free cubins (`CUBIT_NO_MERCURY=1`) load and run.

## Why it fits the hardware and the model

The fixed 128-bit word and fixed control-bit positions are what make a 20-line listing tool and a same-size patcher
possible. The Mercury result is specific to sm_120a on this driver; Hopper (sm_90) cubins have no Mercury sections
at all. The control-bit positions have been the same since Volta, so the listing tool should read other parts'
cubins too, but our projects only ran it on sm_120a.

## Results

This is tooling, not a speedup. Every SASS Lab and sass-gemm Phase 3 variant was built with these paths and gated
bit-exact against the PTX build before timing; the experiments it enabled are on [sass-schedule-mutation-search](<./sass-schedule-mutation-search.md>) and
[sm120-sass-control-code-hazard-model](<./sm120-sass-control-code-hazard-model.md>). The Mercury finding settled that a Blackwell consumer SASS toolchain does not
need to model capmerc, at least for cubins loaded on the same part.

## Tradeoffs and pitfalls

- Same-size patching cannot delete or insert instructions. Removing, for example, the `@!PT LDS` fill would need the
  `.nv.info` offset lists fixed and branches relabeled; cubit copies those lists verbatim, so deletions are not safe
  through it either.
- Stock cubit `asm --template` silently copies the template's control bits (bits 41-57 of the high 64-bit word, i.e. stall, yield, barriers and wait mask) onto
  any slot whose low word matches, undoing control-bit edits. Local fix: `CUBIT_KEEP_CTRL=1`.
- Stock cubit raises every `REGCOUNT` record in the global `.nv.info` to its own estimate (>=128), touching 296
  other kernels' occupancy metadata in the engine image; sass-gemm saw an unrelated kernel go 40 -> 128. Local fix:
  `CUBIT_NO_REGCOUNT_SWEEP=1`.
- Other stock cubit gaps: hard-coded `/usr/local/cuda` path; a parameter-size guard that reads only the low byte of
  the template's size; no 128-byte `CUtensorMap` parameters; refuses `IMAD.HI`; its own hazard warnings fire on
  ptxas output.
- These fixes are local (`phase0/cubit-local.patch`) and not upstreamed. Never trust a template-mode reassembly
  without diffing control bits and every other kernel's `.nv.info`.
- binutils `objcopy` cannot strip the Mercury sections: it does not know `EM_CUDA`.
- Untested: whether capmerc matters when the same cubin is JIT-finalized for a different sm_12x part, or on a later
  driver.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](<https://arxiv.org/abs/1804.06826>)
- [Dissecting the NVidia Turing T4 GPU via Microbenchmarking](<https://arxiv.org/abs/1903.07486>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [kacper-daftcode/blackwell-isa](<https://github.com/kacper-daftcode/blackwell-isa>)
- [kacper-daftcode/cubit](<https://github.com/kacper-daftcode/cubit>)
- [kacper-daftcode/vLLM-Moet](<https://github.com/kacper-daftcode/vLLM-Moet>)
- [How CUDA Binaries Actually Work](<https://www.thesoftwarefrontier.com/p/how-cuda-binaries-actually-work>)

## Related techniques

- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [sm_120 instructions said to be reachable only from hand SASS (FP8 pack, REDUX, MUFU.TANH)](<./sm120-instructions-nvcc-does-not-emit.md>)
- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)

<!-- END GENERATED REFERENCES -->
