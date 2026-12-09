---
id: contest-process-lessons
name: "Contest process lessons: deletion ceilings, random pads, many variants per session"
category: methodology
secondary_categories:
  - low-level-gpu
summary: "What top kernel-contest entrants did to make progress under +-1.5-2% judge noise: build on
  the best public base, bound each idea with a deletion (ceiling) test before building it, randomize
  memory placement before every timing run, use A/A noise floors and paired cold-L2 A/B/A, write a
  predicted number and a kill line before each judge run, run a beam of idea families instead of one
  incumbent, and build and time 10-40 variants inside the untimed prepare() per GPU session with
  same-codegen controls."
hardware:
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI300X (gfx942)
  - MI355X
hardware_features:
  - "%globaltimer"
  - "%smid"
  - TMA ring
  - PDL
model_features:
  - MoE W4A16 NVFP4 experts
  - decode and verify layers
models:
  - Muse Spark Open 816B-A42B NVFP4 (OKC boards)
  - B200 QR (GPU MODE)
  - Anthropic VLIW take-home
bottleneck: other
related:
  - aa-calibrated-keep-rule
  - memory-placement-timing-noise
  - interleaved-paired-ab-order-swap
  - predict-confirm-kill-lever-budget
  - agent-search-diversity-anti-stall
  - in-kernel-globaltimer-phase-stamps
  - pdl-chain-vs-megakernel
  - speed-of-light-ceiling-audit
  - adopt-compose-public-kernels-per-shape
  - competitor-engine-mining
  - verifier-gated-agent-hill-climb-harness
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-31
    result: "reference digest of 17 sources; no direct measurement by the project's team. Reported by
      others: adopting a better public base took trxphxle from ~1.08x to ~1.70x; measurement-only
      prepare() variants found a 1.13-1.16x tile win (attention 1.689 -> 1.770) for infraax"
lineage:
  origin: "Other contest entrants' public repos and write-ups: alygg77, vjeux, trxphxle, infraax,
    MadanChaollaPark, keell0renz (OKC); gau.nernst and Sankalp (GPU MODE B200 QR); Tristan Hume
    (Anthropic), Sambhav, Lorenzo Battistela (Anthropic take-home); msaroufim (OKC judge audit)."
  credit:
    - alygg77
    - vjeux
    - trxphxle
    - infraax
    - MadanChaollaPark
    - keell0renz
    - gau.nernst
    - Sankalp
    - Tristan Hume (Anthropic)
    - Sambhav
    - Lorenzo Battistela
    - msaroufim
    - RadeonFlow
    - averne
    - Amandeep (amandeepsp)
  confidence: high
  source_urls:
    - https://amandeepsp.github.io/blog/nvfp4-blackwell-gemv
    - https://averne.github.io/posts/260415_amd-contest/mm-contest.html
    - https://gau-nernst.github.io/amd-a2a/
    - https://gau-nernst.github.io/b200-qr/
    - https://github.com/MadanChaollaPark/open-kernel-experiments
    - https://github.com/RadeonFlow/RadeonFlow_Kernels
    - https://github.com/alygg77/okc-muse-spark-kernels
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md
    - https://github.com/msaroufim/openkernelchallenge-audit
    - https://github.com/trxphxle/okc-2026-muse-kernels
    - https://github.com/vjeux/okc-2026
    - https://lorenzobattistela.github.io/posts/beating-claude
    - https://sambhavg.github.io/blog/performance
    - https://sankalp.bearblog.dev/autoresearch/
    - https://www.anthropic.com/engineering/AI-resistant-technical-evaluations
---

## What it does

Kernel contests with a remote judge (the Muse Spark Open Kernel Challenge on one H200, GPU MODE boards on B200 and
MI300X/MI355X) share a problem: the remaining wins are a few percent, the judge's run-to-run noise is about the same
size, and each judge run is scarce. The entrants who climbed highest converged on a small set of process habits that
make progress measurable under those conditions. the project's X Digest research passes collected them for the Muse team from
the entrants' own repositories and write-ups. This page records the habits and the numbers the authors reported. The
team's own versions of several of them are separate entries ([aa-calibrated-keep-rule](<./aa-calibrated-keep-rule.md>), [memory-placement-timing-noise](<./memory-placement-timing-noise.md>),
[predict-confirm-kill-lever-budget](<./predict-confirm-kill-lever-budget.md>), [agent-search-diversity-anti-stall](<./agent-search-diversity-anti-stall.md>)).

## How it works

**Start from the best public base.** alygg77 (rank 40 of 1,612 on 2026-10-29) built every file on vjeux's public OKC
kernels and said "most of the speed on every board comes from that base"; their own additions were small measured
levers such as KPERM3, a lossless NVFP4 weight reordering that stopped register spills (+1.25% on the board). trxphxle
(#191 of 1,743) went SGLang 1.00x -> own tuning ~1.08x -> adopting vjeux's native attention and persistent experts
~1.70x -> 2.0356x -> alygg77's base 2.1756x. The big steps were adoptions.

**Bound each idea before building it (deletion or ceiling tests).** Delete or idealize one cost and time the result.
trxphxle found deleting the FP4 unpack gained only +0.5-0.9%, so the experts were transfer- and sync-bound and unpack
work was not worth doing.

**Measure the noise floor, and imitate the judge's memory layout.** alygg77 used a paired cold-L2 A/B/A kit, A/A runs,
and randomized a 0-32 MiB memory pad before each run to imitate the judge's allocation layout: "a single-layout result
smaller than ~1.5 us at v32 is not a result." One unchanged file of theirs scored 1.526x, 1.541x, 1.544x and 1.550x in
four runs; the two judge clusters differed by 0.4-1%. Their measured read ceiling was 4.60 TB/s, falling to 3.6-3.8
TB/s at 66 MiB, and they kept a 30 KB `NEGATIVE_RESULTS.md` with every dropped idea and its numbers.

**Schedule effort, predict, and kill.** infraax ran a director agent, two builder agents in isolated git worktrees, a
theory-only design reviewer and red-team reviewers. Work went where weight x ln(ours/floor) was largest. Every judge
run needed a predicted number and a kill line written in advance; a two-strikes rule parked an idea that failed twice;
a promote gate submitted only when the CI lower bound beat the current board. Model-written first-principles
predictions were off by 1.5-2x, while predictions anchored on measured medians were within ~1%.

**Many variants per GPU session, inside the untimed prepare().** The judge does not time `prepare()`, so a
measurement-only submission can compile 10-40 variants there and time them back to back on the judge's own hardware.
infraax found a 1.13-1.16x tile win this way (attention 1.689 -> 1.770); keell0renz's LESSONS.md reports the same
trick.

**See per-SM timelines.** keell0renz stamped each CTA with `%globaltimer` and `%smid` and plotted one row per SM to
see idle edges and tails (see [in-kernel-globaltimer-phase-stamps](<./in-kernel-globaltimer-phase-stamps.md>)).

**Use same-codegen controls.** nvcc output in hot loops shifted about 5% from unrelated edits, so a fair A/B compares
against a control built from the same code generation, not the previous binary.

**Explore with a beam, exploit with agents at the end.** Sankalp (12th of 183 on GPU MODE's B200 QR, about 1,500
submissions in 14 days) got stuck between 3,000 and 1,800 us with "endless parameter tuning" until switching to a
beam of 3-5 idea families in four roles (exploit, near-miss, structural/high-risk, cleanup); his verdict was that a
single-incumbent hill-climb was the mistake. gau.nernst (2nd, geomean 1,239 us vs 1,175 us for 1st) hand-chose panel
schedules during the contest and had an agent run the exhaustive autotune at the end. Tristan Hume's account of
Anthropic's take-home: Opus 4.5 stalled believing it had hit a memory-bandwidth limit, and giving it a target cycle
count got it to find a structural trick.

**Specialize per shape; profile before tuning.** The AMD and NVFP4 contests point the same way. RadeonFlow (AMD
Developer Challenge 2025 grand prize, MI300X) replaced a general GEMM with a fixed BM=256, BN=128, BK=128 kernel that
handles only the benchmark shapes, brute-forced every hipBLASLt algorithm for MoE and hard-coded the best indices, and
found MLA launch overhead (~170 us) dwarfing ~5 us of compute. In the distributed round gau.nernst's all-to-all went
93,540 -> 292 us mostly through design changes (P2P transfers, per-token locks, fusion). averne's account of the AMD x
GPU MODE 2026 MI355X contest says the winners routed each input shape to its own kernel and cached host-side buffers
to dodge ~4 us of Python overhead per measurement. Amandeep's NVFP4 B200 GEMV write-up ended 2.6-3.8x off
speed-of-light; his regret was not running Nsight Compute after attempt 7, which would have shown the kernel was
memory-bound before five failed compute-side attempts.

## Why it fits the hardware and the model

The Muse boards were 2-20 us layer pieces on H200 where fixed costs, memory placement across L2 slices, and
compiler scheduling move results by single percents. keell0renz's measured facts show the scale: the TMA ring topped
out at 4.2-4.45 TB/s with 132 CTAs x 4 slots x 36 KB; the first 36 KB landed ~4 us after launch; a 132-CTA flag hop
cost 1.4 us idle and 6.3 us under a 4.3 TB/s stream; the SM clock dropped to ~1.81 GHz under dequant plus MMA. At that
scale, a process that cannot resolve 1.5 us cannot tell a win from a different allocation.

## Results

None measured by the project's team for this entry; it is a reference digest. Numbers reported by the authors:

| Source | Reported |
|---|---|
| trxphxle | own tuning ~1.08x; adopting public designs ~1.70x; router GEMM fused with top-k -4.2% (lost inter-kernel overlap); from-scratch small-M expert kernel (7 variants) 1.5-2x slower; hand TMA/WGMMA dense GEMMs 0.45-0.89x of existing; noise +-1.5-2% run to run plus ~1% between clusters |
| infraax | measurement-only prepare() variants: 1.13-1.16x tile win, attention 1.689 -> 1.770; incremental tuning ~0.5-1%/day; about 20 experiments/day without a local H200 |
| alygg77 | KPERM3 +1.25%; d1s 73.5 us vs a 44.6 us byte floor |
| keell0renz (negative results) | megakernels lost to chain + PDL; fused-slice MoE 5-13% slower; dual-lane wgmma and per-unit barriers 8-20% slower; L2 prefetch x0.99-1.00; 96-CTA qkv split across 4-CTA clusters x0.87; approximate attention and dropped routes failed the checks; "hundreds of tweaks to one kernel lineage gained low single-digit percent", while the large gains came from weight re-encoding, per-size builds and stream-K MoE |
| MadanChaollaPark | 627 candidate snapshots, 115 benchmark records, 1.10-1.48x; "correctness alone did not imply speed" |
| Sankalp | 232x over torch.geqrf (about 419,000 -> 1,805 us) |
| gau.nernst (B200 QR) | 2nd, geomean 1,239 us vs 1,175 us for 1st |
| RadeonFlow (MI300X) | claims >= 8x over the PyTorch reference; sample GEMM 92.03 us geomean, 360.59 TFLOPS |
| gau.nernst (AMD all-to-all) | 93,540 -> 292 us; `grid_size=304` cut combine-send time ~3x |
| Amandeep (NVFP4 GEMV, B200) | 2.6-3.8x off speed-of-light, top 3 at about 2x |

## Tradeoffs and pitfalls

- Numbers here are the authors' own claims; the research pass marked what it could not check against a primary
  source.
- Hill-climbing one lineage plateaus. Every source that broke through did it with a structural change (a new base, a
  re-encoded weight format, a different expert-kernel design), not more configs.
- Model-derived performance predictions on new hardware are off by 1.5-2x; anchor predictions on measured medians.
- A result smaller than the memory-placement spread is not a result; randomize placement or report the spread.
- Fusing kernels can lose the overlap that PDL or concurrent streams were already giving (trxphxle's router + top-k
  fusion, keell0renz's megakernel).
- Some leaderboard tops were harness tricks, not techniques; the measurement-only prepare() trick is legitimate only
  because it submits nothing that games the timed path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [amandeepsp.github.io/blog/nvfp4-blackwell-gemv](<https://amandeepsp.github.io/blog/nvfp4-blackwell-gemv>)
- [Fused mxfp4 quantization & matmul kernel on the AMD MI355X](<https://averne.github.io/posts/260415_amd-contest/mm-contest.html>)
- [My first Multi-GPU kernel: Writing All-to-all for AMD MI300X](<https://gau-nernst.github.io/amd-a2a/>)
- [World's fastest (panel) QR factorization on B200](<https://gau-nernst.github.io/b200-qr/>)
- [MadanChaollaPark/open-kernel-experiments](<https://github.com/MadanChaollaPark/open-kernel-experiments>)
- [RadeonFlow/RadeonFlow_Kernels](<https://github.com/RadeonFlow/RadeonFlow_Kernels>)
- [alygg77/okc-muse-spark-kernels](<https://github.com/alygg77/okc-muse-spark-kernels>)
- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [keell0renz/muse-open-kernel-challenge](<https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/LESSONS.md>)
- [msaroufim/openkernelchallenge-audit](<https://github.com/msaroufim/openkernelchallenge-audit>)
- [trxphxle/okc-2026-muse-kernels](<https://github.com/trxphxle/okc-2026-muse-kernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Beating Claude at the Kernel Optimization Challenge | Lorenzo Battistela](<https://lorenzobattistela.github.io/posts/beating-claude>)
- [I tried Anthropic's Performance Takehome](<https://sambhavg.github.io/blog/performance>)
- [Auto-research with codex: How I achieved a 232x Faster Kernel over baseline with Codex in GPU Mode's qr_v2 problem](<https://sankalp.bearblog.dev/autoresearch/>)
- [Designing AI resistant technical evaluations](<https://www.anthropic.com/engineering/AI-resistant-technical-evaluations>)

## Related techniques

- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [In-kernel %globaltimer / clock64 phase stamps per CTA](<./in-kernel-globaltimer-phase-stamps.md>)
- [PDL-chained kernels in a graph instead of a persistent megakernel](<../launch-fusion/pdl-chain-vs-megakernel.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Adopt and compose public component kernels per shape](<./adopt-compose-public-kernels-per-shape.md>)
- [Competitor engine mining waves](<./competitor-engine-mining.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)

<!-- END GENERATED REFERENCES -->
