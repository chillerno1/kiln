---
id: competitor-engine-mining
name: Competitor engine mining waves
category: methodology
secondary_categories:
  - speculative
  - prefill-batching
summary: Before each optimization round, survey the public engines and contest entries that target
  the same model or hardware (their recent commits, PRs, issues, per-stage time tables and
  cumulative ladders), map each trick to your own measured bottlenecks and topology, and port only
  what your profile says is expensive, measuring each step in isolation.
hardware:
  - 2x RTX 3090 (sm_86; GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4)
  - RTX 3090 (single)
  - H200 (sm_90a)
  - B200
  - MI300X
  - MI355X
hardware_features: []
model_features:
  - MoE experts held in VRAM/RAM tiers
  - MTP and DFlash2 drafters
  - Gated DeltaNet layers
  - hyper-connections
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Muse Spark challenge model
bottleneck: other
related:
  - gpu-clock-locking-during-decode
  - prefill-dependency-cone-late-layers
  - multi-session-prefix-cache-host-parking
  - dspark-builtin-block-draft-layers
  - predictive-expert-prefetch
  - prefill-cpu-share-few-token-experts
  - overlapped-expert-cache-swap-timing
  - hand-written-ptx-engine
  - adopt-compose-public-kernels-per-shape
  - bitwise-exact-switch-sets
  - contest-process-lessons
  - pin-prepare-time-autotune-choices
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "Project Maya v1.1.24 learning pass: dsx 36.8 tok/s decode on 2x3090 vs Maya 21.5 tok/s on
      2x4090 with drafting; ranked 6 ideas for the test machine, of which the exact long-prompt skip
      was already in dsx and GPU clock locking measured not applicable"
  - project: q4x
    status: default
    date: 2026-12-05
    result: "Wave 4: 14.95 -> 12.39-12.45 ms/step; Wave 5: 12.4 -> 10.1-11.4 ms/step (M=8 verify +
      DFlash2 draft + rollback, 2x RTX 3090, 1M NVFP4 KV); live code 282-297 -> 308-344 tok/s"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: pass 2 mined Dec 5-8 commits of Basalt, Project Maya, decodrs and Dangerous-Strata plus a
      qfnx hot-path audit into 6 candidates, to be ranked by measured profile ms; yielded delta
      owner-table updates, swap/draft overlap, short-read, CPU prefill share, lazy vision, CPU alloc
      removal
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "reference digests: winners of past GPU MODE/AMD contests sat 2.15-3.28x from the
      organizers' SOL; another team's per-stage judge table (T=1 step 70.8 us, T=8 111.5 us) as a
      per-stage target"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "reference cumulative ladder on one RTX 3090, Qwen3.8-27B: 370 -> 516 -> 707 -> 942 -> 1,042
      e2e tok/s at 64 concurrent (128 in / 512 out)"
lineage:
  origin: The practice of mining is the project's (repeated across dsx, q4x, qfnx and the Muse kernel
    work, usually on the project's request). The ideas mined belong to the engine and contest
    authors listed in credit.
  credit:
    - the project team
    - "@pompom1223V"
    - "@TheDavidTai (HINT8 rotation, per qfnx's research doc)"
    - mw00 / @PeasantSmith / @needmorevram (Project Maya)
    - "@servasyy_ai"
    - Niko1221 / @coldniko (Strata)
    - jesdga95 (Basalt)
    - Maxrio9 (Basalt fork)
    - lingster (decodrs)
    - persano (Dangerous-Strata)
    - syv-ai / mhenrichsen (HyperQwen)
    - antirez (DwarfStar / ds4)
    - alesha-pro / @superalesha (llm.asm)
    - sfumato-ai (seppia)
    - satellitedown (qwengine)
    - Alssndr0
    - Dankpaws (DankAttn)
    - Enntity (sparkmodelbench)
    - "@k375u"
    - "@cobrax91310"
    - "@tripnotix"
    - "@TeksEdge"
    - GPU MODE (KernelBot)
    - RadeonFlow
    - gau.nernst
    - lee101
    - VkaZas
    - nikebp
    - SatyamKluisz
  confidence: high
  source_urls:
    - https://github.com/Alssndr0/qwen4-35b-a3b-spark
    - https://github.com/Dankpaws/DankAttn
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/Niko1221/Strata
    - https://github.com/RadeonFlow/RadeonFlow_Kernels
    - https://github.com/alesha-pro/llm.asm
    - https://github.com/antirez/ds4
    - https://github.com/jesdga95/basalt
    - https://github.com/lee101/openkernels
    - https://github.com/lingster/decodrs
    - https://github.com/mw00/project-maya
    - https://github.com/mw00/project-maya/pull/318
    - https://github.com/mw00/project-maya/pull/343
    - https://github.com/mw00/project-maya/pull/356
    - https://github.com/persano/Dangerous-Strata
    - https://github.com/satellitedown/qwengine
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/datasets/GPUMODE/kernelbot-data
    - https://x.com/TeksEdge/status/2130316482756436119
    - https://x.com/TeksEdge/status/2130344304640176637
    - https://x.com/cobrax91310/status/2128819242002706695
    - https://x.com/k375u/status/2123778158914949446
    - https://x.com/servasyy_ai/status/2113450585198641208
    - https://x.com/tripnotix/status/2130350204486373596
---

## What it does

Several people were building engines for the same models and the same consumer hardware at the same time as the project's
projects: Strata and its forks, Basalt, Project Maya, decodrs, HyperQwen, seppia and others for the Qwen and DeepSeek
MoE models on RTX 3090s, and dozens of teams in the GPU kernel contests. Each published commits, PRs, issues, benchmark
tables and sometimes a cumulative "what each step buys" ladder. A mining wave reads that material systematically
before an optimization round, writes down each idea with its source and claimed gain, checks whether it applies to
your own topology and bottleneck profile, and ports only the candidates your profile says are expensive, one step and
one measurement at a time.

The point is not to copy an engine; it is to avoid spending a week on a trick someone already shipped (or already
showed does not work), and to calibrate how far from the frontier your own numbers are.

## How it works

The waves in the project's projects followed the same recipe:

1. **Collect sources.** Use public developer posts, engine repositories, recent commits and PRs, community discussions, public contest datasets, and published benchmark reports.
2. **Clone and read, read-only.** Agents cloned the repos into a scratch directory and read code with explicit
   instructions not to build or run anything (the dsx Maya pass: "Read-only research on a cloned third-party repo ...
   Do not run or build anything from it").
3. **Build a lineage table.** One row per idea: what it is, file/commit or PR, the author's measured number and
   conditions, and whether your engine already has it.
4. **Map each idea to your hardware and profile.** The dsx pass ranked six Maya ideas "by expected gain on the test machine" and
   labeled each MEASURE FIRST, PORT, or already present. qfnx's second pass paired the Dec 5-8 commits with a code
   audit of its own hot paths and planned to rank the six candidates by measured `--profile` milliseconds before
   implementing any.
5. **Implement in steps.** q4x's wave briefs set a step-time target, list the ideas with expected savings, and require
   a commit per step with A/B numbers and the full parity and KL gates after any numerics change.

For contests the same idea takes two extra forms:

- **Per-stage tables from teams on the same public code.** On the guild forum, VkaZas posted judge-profile stage times
  for the decoder layer on the public alygg77 lineage (T=1 step 70.8 us: MoE 22.4, pooler+router 20.0, qkv 9.0,
  o+boundary 6.5, attention 5.0, unpooler 3.5, route 2.6, final boundary 1.9 us; T=8 verify step 111.5 us with MoE
  57.8 us). Put your own stage table beside it: any stage slower than theirs at the same bytes is a direct target,
  since their file is public.
- **What separated past winners.** A digest of winning code in GPU MODE's NVFP4 B200 boards and the AMD MI300X/MI355X
  contests.

## Why it fits the hardware and the model

These engines target the same narrow configurations (2x RTX 3090 with an asymmetric PCIe slot, 24 GB cards with
experts in RAM, DGX Spark, Strix Halo), so their measured tricks are unusually transferable, and their failures are
equally informative. The mapping step matters because topology changes the answer: Maya's drafting pays only with all
experts in VRAM, and its PCIe "stream lane" loses to the CPU lane on its target boxes, while dsx's GPU0 on x16 could
move a 7.4 MB expert in ~0.3 ms.

## Results

**dsx, Project Maya v1.1.24 learning pass (2026-10-23, DSX Dev 4).** Bottom line: dsx was ahead on DeepSeek decode,
36.8 tok/s on 2x RTX 3090 without drafting against Maya's 21.5 tok/s on 2x RTX 4090 + 188 GB with its DSpark drafter
on (573 tok/s prefill at 8K, issue #393). Ideas and what happened to them:

| Maya idea | dsx verdict |
|---|---|
| GPU clocks idle on a layer split (issue #394: `nvidia-smi -lgc 1950,2100` took decode 23.2 -> 44.2 tok/s on 3090s) | measured: dsx GPU0 median 1,740 MHz during decode, not applicable ([gpu-clock-locking-during-decode](<../hardware-os/gpu-clock-locking-during-decode.md>)) |
| Next-layer expert prediction (apply layer L+1's router to L's FFN input; hit rate by rank 97/91/81/70/57/41%) | measure first; dsx's variant would stream predicted CPU-resident experts into GPU0 during attention |
| Exact long-prompt skip, PR [#318](<https://github.com/mw00/project-maya/pull/318>)/[#343](<https://github.com/mw00/project-maya/pull/343>) (layers 20-39 only need the last (40-20)x127+128 = 2,668 rows; KL 1.5e-4, same greedy tokens; 1.43x at 8K, 1.24x at 32K on 2 GPUs) | already in dsx, which recomputes only the last (40-L)x128 rows ([prefill-dependency-cone-late-layers](<../prefill-batching/prefill-dependency-cone-late-layers.md>)) |
| Conversation slots, PR [#356](<https://github.com/mw00/project-maya/pull/356>) (save/load whole state, ~65 MB at 70K tokens; a 12K-token turn 3.5 s instead of 21 s) | measure switch rate first: in #394's real agent traffic 170 of 176 long prompts reused nothing |
| DSpark drafting (chain of up to 5 drafts, verified as one window; "1.85x" only with every expert in VRAM; off unless a per-PC calibration shows >5%) | measure with dsx spec before porting |
| PR #359 "leave two cores free beside the CPU lane", 42 -> 68.5 tok/s | dsx already does it; the PR was not found in the cloned checkout, so the number is unverified |
| Layer split on 2 GPUs (TP cannot split n_ff 2304 into 256-value blocks), activations handed over through pinned host memory because peer copies take ~1.7 ms; CPU lane overlaps only the shared expert and the GPU's own gate/up | dsx's deferral already overlaps more than that |
| Startup 81 s | no faster than dsx's 70-90 s |

Maya's quality reference point in the same pass: Maya-S (GPTQ-style IQ2_XXS/IQ3_XXS experts, attention and shared
experts at Q8_0) at KL 0.195 and top-1 82.0% against dsx T16's 0.194 and 81.4%, measured in different engines. Maya
also reported ~50 tok/s on 4x RTX 3090 with clocks locked (#394).

**q4x waves 4-5 (Qwen4-35B-A3B, 2x RTX 3090, 1M-token NVFP4 KV, DFlash2).** The q4x waves surveyed seppia, Strata,
Basalt (the Maxrio9 fork), qwengine, Alssndr0's SGLang Spark patches, Atlas (Atlas-Inf/atlas PR #483) and DankAttn,
and the Wave 5 pass covered 19 Qwen4-35B-A3B runners listed on sparkmodelbench, building a lineage table (idea,
source, expected gain) before implementing. The wave 4 brief read seppia PRs #22-#24
(fused HC Q8 GEMV epilogues, adaptive DFlash2 shortlist with warp-bitonic top-16, persistent cp.async MoE, wave-aligned
gated_mix; and the warning to guard fork/join paths to `sms >= 100` because the 3090 has 82 SMs) beside q4x's own nsys
table. Wave 4 cut the speculative step (M=8 verify + DFlash2 draft + rollback) from 14.95 to 12.39-12.45 ms. Wave 5
(commit [revision omitted], v0.1.4) added the Q80P bit-split two-GPU LM head (713 -> 324 us), ReplaySSM zero-snapshot GDN
verify, the device-side adaptive VL1 verify length (an idea credited to Alssndr0's SGLang Spark patches), inline
cross-GPU flags and a fused 40K-vocab draft head, reaching 10.1-11.4 ms/step and 308-344 tok/s live code (from
282-297).

**qfnx neo-engine passes (Qwen3.8-Flash-Next, 2x RTX 3090, 2026-12-08).** Pass 1 compiled what each engine does and
claims (Strata 0.2.29's three-tier expert cache; Basalt's elastic KV borrowing expert-cache VRAM and
`--prefill-cpu-share 0.6`; Maya 1.2.8's `MAYA_Q4_GPU_MOE_WIDE` kernel, +25-35% on wider quants; decodrs' pure Rust +
hand-written sm_86 PTX at 104 tok/s raw on 2x3090 with a 2-bit pack; HyperQwen's patched vLLM; DwarfStar's
SSD-streamed n-gram table; llm.asm's live SASS hot-swapping). Pass 2 pulled the Dec 5-8 commits: Basalt e363fbb (plan
the next adaptive swap round while waiting on MTP drafts) and e14d0ea/6a097ab (send a swap round's few residency
changes in the table-put kernel's arguments instead of re-uploading the 49 x 512 owner table); Maya 8c9f567/9e676ef
(wide MoE decode) and df08288/7228cf8 (single-launch verify-window norm); decodrs a30110c (low-register batch-1 GEMV,
single-launch split-K) and 5ebbf6d (GDN conv + recurrence + norm in one launch); Dangerous-Strata 74da123
(`STRATA_ATTN_PF`), 06220df (`STRATA_HC_Q8_UP32`), 98bd8b9 (`STRATA_I8_MMA` INT8 tensor-core prefill experts). The
matching qfnx audit found, among others, MTP's 512 experts never placed on GPU1 (`has_g1 = false`), ~11,520
malloc/free per step from Vecs allocated inside CPU worker closures, FP32 activations/partials over the x4 link, and
`owner.refresh()` before every step and draft.

Pass 1 also wrote down each engine's claimed numbers, as reported in posts and READMEs (none re-measured by qfnx),
which is what the qfnx targets were set against:

| Engine (source) | Target | Claimed result |
|---|---|---|
| Strata 0.2.29 ([Niko1221/Strata](<https://github.com/niko1221/strata>)) | consumer NVIDIA/AMD/Mac + RAM/SSD | Qwen4-35B IQ2_S 403 tok/s (4090), 520 (5090), 133 (3060); Qwen3.8-Flash-Next ~43 tok/s on a 3060 + 64 GB; release warns a resident vision tower evicted hot experts on a 7900 XT (70 -> 23 tok/s) |
| Basalt ([jesdga95/basalt](<https://github.com/jesdga95/basalt>)) | sm_120 / sm_121 | about 2x Strata on Blackwell; Flash-Next IQ3_S up to 289 tok/s tuned (reported by @pompom1223V); native NVFP4 pack, `--spec 8` MTP plus `--suffix-draft 3`, pipelined multi-GPU `peer` mode |
| Project Maya v1.2.8 ([mw00/project-maya](<https://github.com/mw00/project-maya>)) | multi-GPU NVIDIA/AMD/Intel + RAM/NVMe | +40% (short) to +79% (153K context) over Strata on one RTX 3090 (122 / 85 tok/s on Inkling 2 Mini); start-up probing of SM count, cache and shared-memory capability; Q8_0 n-gram table |
| decodrs ([lingster/decodrs](<https://github.com/lingster/decodrs>)) | sm_86 | Flash-Next GSQ-RCO Q2_0 on 2x 3090: 104.2 / 102.5 / 102.8 tok/s raw (no draft), 3,239 tok/s prefill; Qwen4-35B on one 3090 155.7 raw, 257.8 with MTP/DFlash2 |
| HyperQwen ([syv-ai/HyperQwen](<https://github.com/syv-ai/hyperqwen>)) | one RTX 3090, patched vLLM | Qwen3.8-27B 127 tok/s solo, 1,035 at 64-batch; Qwen4-35B 230-657 solo, 2,820 at 96-batch; `HQ_MOE_MANAGED=1` CUDA managed paging for 1M context |
| Abyss, CIRU, halogen, gufo | AMD Strix Halo (128 GB unified) | Abyss (handwritten Rust + 23 HIP files) 43.9 tok/s on the 177B model at 250K context; @tripnotix's Qwen4-35B-A3B run after the Dec 7 MTP update: CIRU 162 (3.4K prefill), halogen 140, gufo 115, strix-llama.cpp 73, osmos 72, Strata 45 tok/s |
| DwarfStar ([antirez/ds4](<https://github.com/antirez/ds4>)) | Apple Silicon, Spark, Strix Halo | SSD-streamed n-gram table plus frequency-aware SSD expert retention; Flash-Next on a 64 GB Mac 50-70 tok/s decode, >1,400 tok/s prefill |
| nanoattention, Inco Splash | M3 Ultra / M5 Max | custom Metal attention plus DFlash2 with `HINT8` random Hadamard rotation (credited to @TheDavidTai): nanoattention 486.5 tok/s (M3 Ultra, Qwen4), Splash 232 tok/s (M5 Max) |

The mapping step turned these into qfnx choices: lazy, RAM-held vision (`vision-tower-host-streaming`), CPU prefill
share ([prefill-cpu-share-few-token-experts](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)), elastic KV (`elastic-kv-shared-with-expert-cache`), and keeping the
4.17 bpw T16 pack instead of chasing decodrs' 2-bit number. qfnx's own Strata baseline later turned out to be Strata
0.1.44.1, not the 0.2.29 release surveyed here (`docs/QUANT_STATUS.md`).

**Muse kernel, past contest winners (2026-10-26).** Distance from the organizers' speed-of-light on GPU MODE's NVFP4
B200 boards: #1 at 2.15x (GEMV), 3.28x (GEMM M=128), 2.69x (dual GEMM + SiLU), 2.51x (grouped GEMM); #10 at 2.59-3.59x;
#25 at 2.91-4.49x. Top-10 entrants submitted 4-15x as often as ranks 11-50 on three of four boards. Winning code
showed: kernels templated on K with per-shape rows-per-block tables; cache hints per operand by measured reuse
(`L1::no_allocate.L2::evict_first` for streamed weights, `evict_last` for vectors); GEMV capped at 32 registers with
inline-PTX `cvt.rn.f16x2.e2m1x2` decode and `fma.rn.f16x2`, no shared memory or cp.async; swap-AB for small M with
split-K only at long K; grouped/MoE as one persistent launch with an atomic tile queue and tile sizes chosen so the
last wave fills the GPU; elementwise work, gating, norms and permutes folded into matmul epilogues and output
indexing; compiler-visible details (reading `%laneid` instead of `threadIdx.x % 32` gave +77% in one
worklog). Mid-ranked entries skipped profiling, ignored fixed costs, used one config for every shape and stopped at
the vendor call. Several #1 slots were harness artifacts (all timed calls in one launch, a private HSA queue, zeros for
kv=8192).

**HyperQwen's ladder (one RTX 3090, Qwen3.8-27B W4A16 AutoRound, `vllm bench serve` 64 concurrent, 128 in / 512 out).**
A cumulative ladder is the most useful single artifact a competitor publishes, because it prices each step:

| Step | e2e output tok/s |
|---|---|
| W4A16 body + FP8 KV (as published) | 370 (48 concurrent, 256/256) |
| + int8 lm_head / embed_tokens | 516 |
| + fp16 recurrent state | 707 |
| + int8 activations, MLP | 942 |
| + int8 activations, all layers | 1,042 |

The same document prices the single-stream (C1, greedy, realistic prompts) path step by step: no speculation 46
tok/s; MTP-2 as shipped 66; MTP-4 with an int8 drafter, 40K draft head and fp16 state 78; probabilistic draft
sampling 90; sampler patch plus split-KV verify attention 93; draft vocab counted over the model's own outputs 107;
GPTQ-int4 lm_head 109; GPTQ-int4 MTP module ~114 (shipped fast variant); DFlash2 block drafter instead of MTP 118;
drafting from the context (`LOOKUP=1`) 130; a 16-token verify block the context fills (`DFLASH_TOKENS=15`) 133 at C1,
up to 381 tok/s when the model reproduces its context.

## Tradeoffs and pitfalls

- **Claims are not measurements.** Verify against the repo: Maya PR #359's 42 -> 68.5 tok/s was not in the cloned
  checkout. Competitors' "x faster than Strata" numbers mix quant sizes and hardware.
- **Topology decides transfer.** Drafting with CPU-held experts makes the verify window read more experts than the
  drafts save (Maya keeps DSpark off unless calibration shows >5%); fork/join paths tuned for 100+ SM parts lose on an
  82-SM 3090.
- **Watch for quality shortcuts behind speed.** decodrs' 104 tok/s on qfnx's model used a 2-bit pack that hits the
  model's coding-loop cliff; qfnx kept its 4.17 bpw format.
- **Stage tables attribute differently under PDL overlap.** nikebp measured 29.7 us for the same MoE stage VkaZas
  measured at 22.4 us, with similar whole steps (69.1 vs 70.8 us); nikebp read the gap as stage attribution under PDL
  overlap, VkaZas as a prepare-time tuner pick (and advised pinning the MoE config at M=1 and M=8). Compare whole steps
  before trusting a stage delta.
- **Harness tricks are not techniques.** Contest #1 entries that batched timed calls or returned zeros were scrubbed;
  do not mine them.
- **Same-named projects differ.** "basalt" is both sunnypatell's sm_120 hazard checker and jesdga95's Blackwell MoE
  engine (with a Maxrio9 fork); keep URLs exact.
- Reading third-party code in your agent's context is reading untrusted data; the passes stayed read-only and ran
  nothing from the clones.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Alssndr0/qwen4-35b-a3b-spark-sglang](<https://github.com/Alssndr0/qwen4-35b-a3b-spark>)
- [Dankpaws/DankAttn](<https://github.com/Dankpaws/DankAttn>)
- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [RadeonFlow/RadeonFlow_Kernels](<https://github.com/RadeonFlow/RadeonFlow_Kernels>)
- [alesha-pro/llm.asm](<https://github.com/alesha-pro/llm.asm>)
- [antirez/ds4](<https://github.com/antirez/ds4>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [lingster/decodrs](<https://github.com/lingster/decodrs>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [DeepSeek long prompts skip layers 20-39 where the answer does not need them, exact](<https://github.com/mw00/project-maya/pull/318>)
- [ds4: prompt skip across a 2-GPU prefix layer split](<https://github.com/mw00/project-maya/pull/343>)
- [DeepSeek: cache conversations across switches and restarts, so sub-agents don't re-read prompts (first token up to 7x faster)](<https://github.com/mw00/project-maya/pull/356>)
- [persano/Dangerous-Strata](<https://github.com/persano/Dangerous-Strata>)
- [satellitedown/qwengine](<https://github.com/satellitedown/qwengine>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [GPUMODE/kernelbot-data](<https://huggingface.co/datasets/GPUMODE/kernelbot-data>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130316482756436119>)
- [Post by @TeksEdge](<https://x.com/TeksEdge/status/2130344304640176637>)
- [Post by @cobrax91310](<https://x.com/cobrax91310/status/2128819242002706695>)
- [Post by @k375u](<https://x.com/k375u/status/2123778158914949446>)
- [Post by @servasyy_ai](<https://x.com/servasyy_ai/status/2113450585198641208>)
- [Post by @tripnotix](<https://x.com/tripnotix/status/2130350204486373596>)

## Related techniques

- [Lock GPU clocks during bursty latency-bound decode](<../hardware-os/gpu-clock-locking-during-decode.md>)
- [Prefill dependency cone: run late layers only on positions still attended to](<../prefill-batching/prefill-dependency-cone-late-layers.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [Prefill CPU share: CPU computes few-token experts while PCIe streams the rest](<../prefill-batching/prefill-cpu-share-few-token-experts.md>)
- [Overlapping expert-cache swaps with the decode step](<../moe/overlapped-expert-cache-swap-timing.md>)
- [Hand-written PTX inference engine with no CUDA runtime libraries](<../low-level-gpu/hand-written-ptx-engine.md>)
- [Adopt and compose public component kernels per shape](<./adopt-compose-public-kernels-per-shape.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)
- [Contest process lessons: deletion ceilings, random pads, many variants per session](<./contest-process-lessons.md>)
- [Pin load-time timing-picked route choices](<./pin-prepare-time-autotune-choices.md>)

<!-- END GENERATED REFERENCES -->
