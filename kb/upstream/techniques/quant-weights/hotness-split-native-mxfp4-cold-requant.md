---
id: hotness-split-native-mxfp4-cold-requant
name: "Hotness split: native MXFP4 for hot experts, requantized codebook for cold"
category: quant-weights
secondary_categories:
  - moe
  - quant-calibration
  - offload-memory
  - serving-system
summary: When a QAT checkpoint's native MXFP4 experts do not fit the GPU, rank every (layer, expert)
  by measured routing frequency, keep the hottest bit-exact in the trained MXFP4, and requantize
  only the coldest to a fitted 3-bit (then 2-bit) codebook until the expert set fits the byte
  budget; dsx used it to run all of DeepSeek-V4.1-Flash-1017 from one MI325X's HBM, and volta reused
  the rule on 8x V100.
hardware:
  - AMD Instinct MI325X (gfx942 CDNA3; 304 CUs; 256 GiB HBM3E; 6.0 TB/s peak)
  - V100-SXM2-32GB (sm_70) x8
hardware_features:
  - 256 GiB HBM capacity
  - HBM3E 5.45 TB/s measured streaming read
  - FP8 FNUZ bytes for codebook values
  - no FP4 MFMA on gfx942
  - HIP graphs
  - NVMe + page cache for Engram tables
model_features:
  - MoE 384 routed experts + 1 shared per layer top-6 over 40 layers (15360 routed experts)
  - experts trained and shipped as MXFP4 (QAT)
  - skewed routing frequency
  - dense weights FP8 with E8M0 32x32 scales
  - native MTP / DSpark draft layers
  - Engram n-gram tables (196B params)
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - lloyd-fitted-scalar-codebook-experts
  - on-gpu-codebook-requant-at-load-scale-search
  - multi-precision-expert-pool-manifest
  - tiered-expert-placement-vram-ram-nvme
  - multi-gpu-tiered-expert-placement
  - cross-layer-expert-tier-allocation-error-per-byte
  - runtime-cost-aware-bit-allocation
  - offline-expert-placement-estimate-test
  - teacher-logit-kl-quality-gate
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - byte-permute-register-lut-decode
  - volta-m8n8k4-register-dequant-gemm
  - nvme-expert-tier-batched-reads-prefetch
projects:
  - project: dsx
    status: default
    date: 2026-10-18
    result: "8,992 MXFP4 + 6,368 3-bit experts (271.6 GB in HBM): KL 0.049, top-1 90.6%, ppl 8.71 vs FP8
      8.56 (Lucebox 1017 eval); decode 114.1 / 111.5 / 110.4 tok/s at 4K / 128K / 256K; prefill
      1,640 tok/s (4K, 16K), 1,160 (128K) on one MI325X"
  - project: volta
    status: default
    date: 2026-10-21
    result: "27.5 GB/GPU budget on 8x V100: 0 MXFP4, 15,172 cb3, 188 cb2 -> KL 0.127, top-1 84.1%, ppl
      8.88 (README; DESIGN.md: 0.130 / 84.6% / 8.97)"
lineage:
  origin: Original to dsx (the DSX AMD session designed it from AMD-BRIEF.md on 2026-10-18), extending
    dsx's own hotness-ranked VRAM placement on the 3090 engine to precision. Comparison points were
    ryanzhou's V4-Flash-0731 stack on one MI300X and vLLM PR 60731; Lucebox's published 1017 eval
    set is the quality gate; the ROCmFP block formats it compares against came from antirez's ds4fa
    via Lucebox.
  credit:
    - the project team + DSX AMD session (dsx-amd)
    - Lucebox (1017 eval set and ROCMFP baselines)
    - DeepSeek (MXFP4 QAT checkpoint)
    - volta (port of the tier rule)
  confidence: high
  source_urls:
    - https://github.com/antirez/ds4
    - https://github.com/ryanzhou/deepseek-v4-flash-mi300x
    - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF
---

## What it does

DeepSeek-V4.1-Flash-1017 was trained with its routed experts in MXFP4 (16 levels plus a shared scale per 32
weights, 4.25 bits per weight). Those MXFP4 experts are the model: keeping them unchanged costs zero quantization
error. At 289 GB they do not fit one 256 GiB MI325X (274.9 GB usable) next to the dense weights, draft layers, KV
cache and activations; the expert budget works out to about 250 GB, an average of 3.6-3.7 bits per weight.

Rather than requantize every expert to a lower format, dsx ranks all 15,360 (layer, expert) pairs by how often the
router picks them on calibration text, keeps the hottest in their original MXFP4, and requantizes only the coldest
to a 3-bit codebook until the set fits. Routing is skewed, so the 41% of experts that lose precision carry a much
smaller share of the routed tokens. The published build keeps 8,992 experts native and moves 6,368 to 3-bit, and the
whole model except the Engram tables runs from HBM with exact routing.

## How it works

**Budget.** From FINDINGS-AMD.md section 2: routed experts 544B parameters (289 GB MXFP4); dense weights about 7.5
GB (attention, shared experts, routers, hyper-connections, embeddings, head, Engram projections), kept FP8/BF16 as in
the checkpoint; DSpark draft layers about 6 GB; KV and indexer keys at 256K about 0.5-1 GB. The Engram tables (196B
parameters, 203 GB) fit neither HBM nor the box's 157 GiB of RAM; they stay on NVMe behind the page cache. Their rows
depend only on token ids, so a token's 48 reads of 264 bytes start as soon as it is sampled, and layer 1 (the first
Engram layer) runs about 0.1 ms later.

**Ranking.** A rank file lists (layer, expert) pairs hottest first, from routing counts measured on agentic
calibration text (`DSX_RANK=expert-rank.json`). Unlisted experts go to the cold end.

**Placement (`Placement::plan` in `amd/src/decode.rs`).** Start with every expert in MXFP4. Walk the ranking from
the cold end, demoting MXFP4 to 3-bit (`E_CB3`) until total expert bytes fit the budget; if 3-bit everywhere is not
enough, run a second pass demoting the coldest 3-bit experts to 2-bit (`E_CB2`). A `force_fp4` list pins experts that
must stay exact (for example those a reference run routed to). Per expert (3 matrices of 2304 x 5120):
`FP4_BYTES = 3 * (I*D/2 + I*D/32)`, `CB3_BYTES = 3 * (I*D*3/8 + I*D/32)`, `CB2_BYTES = 3 * (I*D*2/8 + I*D/32)`, so the
tiers are 4.25, 3.25 and 2.25 bits per weight.

**The codebooks.** One global 8-level codebook for 3-bit, `CB3 = [-8, -4.5, -2.5, -0.625, 1.25, 2.75, 4.5, 8]`, and a
4-level one for 2-bit, `CB2 = [-8, -1.875, 2.75, 8]`, fitted by Lloyd iterations on a sample of experts. The levels
are stored as FNUZ FP8 bytes packed into u32 lookup words (`table_of(&CB3[..4])`, `table_of(&CB3[4..])`), so a kernel
decodes a code by a byte select. Each 32 weights carry one e4m3 scale, plus a multiplier per matrix. Requantization
starts from the MXFP4 values (not from a BF16 master), rounds to nearest, and searches the per-group scale.

**Load-time re-planning (88b626e).** The same six GGUF shards serve several profiles. `DSXA_RESERVE_GB` reserves
extra HBM, and loading DSpark draft layers (`DSXA_DSPARK=3`, 6.5 GB) also needs room; the loader then requantizes
more cold MXFP4 experts to 3-bit by rank until it fits, with no new export. If even all-3-bit would not fit, the
coldest MXFP4 experts go straight to 2-bit first. DSpark pushed 1,613 more experts to 3-bit; the coding profile
(native MTP + prompt lookup + up to eight sessions) runs 3,378 MXFP4 / 11,982 3-bit, about 235.8 GB.

**Kernels.** The Rust + HIP runner has MFMA/GEMV kernels for FP8, MXFP4, the 3- and 2-bit codebooks and BF16. Dense
FP8 E4M3 is converted exactly to the MI325X's E4M3FNUZ. Decode runs as one HIP graph at 8.8-9.1 ms per token.

**volta (8x V100).** `plan_tiers` in `engine/src/volta.rs` applies the same rule with routing counts from dsx
(`plans/rank.json`, `[layer, expert, picks]`) and a per-GPU byte budget `VOLTA_EXPERT_GB` (default 25; the published
pack 27.5). Each GPU holds 1/8 of every expert, and the cb3/cb2 codes are decoded by one shared-memory lookup per two
weights into fp16 for Volta's `mma.m8n8k4`. At that budget no expert stays MXFP4.

## Why it fits the hardware and the model

It needs a QAT checkpoint: when the native low-bit format is what the model was trained in, the hot experts are free
of error and every byte spent on them buys exactness, not just a smaller error. It needs skewed routing: if experts
were picked uniformly, the cold 41% would carry 41% of the routed tokens and the split would be no better than a
uniform 3.6-bit format. And it needs one big memory: on MI325X, 256 GiB of HBM at 5.45 TB/s measured holds the whole
expert set, so there is no PCIe traffic and decode stays flat from 4K to 256K context. gfx942 has no FP4 MFMA, so both
MXFP4 and the codebooks are decoded in software; the codebook kernels must be no slower in weights per second than
MXFP4 or the split loses speed.

## Results

| Build, one MI325X | Experts MXFP4 / 3-bit / 2-bit | KL vs FP8 | Top-1 | PPL (FP8 8.56) | Size |
|---|---|---:|---:|---:|---:|
| Published dsx-mxfp4 | 8,992 / 6,368 / 0 | 0.049 (0.047 on another run) | 90.6% | 8.71 | 270 GB shards, 271.6 GB in HBM |
| Earlier load (8,804 MXFP4) | 8,804 / 6,556 / 0 | 0.051 | 90.6-90.8% across runs | 8.64-8.71 across runs | |
| With DSpark drafts loaded (1,613 more 3-bit) | 7,379 / 7,981 / 0 (derived) | 0.056 | | | |
| Coding profile | 3,378 / 11,982 / 0 | 0.076-0.083 (earlier eval, same placement) | ~88.3% | | ~235.8 GB experts |

Comparison builds on the same Lucebox eval (8 x 1024 tokens vs FP8 top-256 log-probs): Lucebox ROCMFP23S (179 GiB)
KL 0.194, ROCMFP 2.5 bpw (158 GiB) 0.253 on the model card (FINDINGS-AMD.md lists it as ROCMFP2S at 0.265), Unsloth
UD-Q2_K_XL (~224 GB) 0.114 / top-1 85.7%, Unsloth UD-IQ1_S 0.361, dsx 2-bit (148 GB) 0.373 on the card (0.395 for the
earlier 2-bit build in FINDINGS-AMD.md).

Speed of the published build, greedy, exact routing: decode 114.1 tok/s at 4K, 111.5 at 128K, 110.4 at 256K (an
earlier run 110.7 / 109.0 / 107.9); prefill 1,840 tok/s at 4K in one run and 1,640 at 4K and 16K on the published
card, 1,160 at 128K. At $3.80/h that is $9.3 per million generated tokens single-stream and $0.64 per million prompt
tokens. The whole rental thread took 8.8 h on the MI325X droplet, about $33.50. The box measured 5.45 TB/s HBM
streaming read and 1.53 us for an empty kernel inside a HIP graph. The coding profile measured 102-108 tok/s per session in four-session code replays, 246 tok/s single-session
with MTP and prompt lookup, and about 61 per session with eight sessions (486 total).

On overthinking at temperature 1.0, the published build's median reasoning length on prompt S02 was 17.9K tokens
against 29.8K for Unsloth's 1-bit build and 10.7K for the hosted model (S01: 8.0K vs 13.1K vs 9.4K).

volta on 8x V100-SXM2-32GB: 27.5 GB/GPU gives 15,172 cb3 + 188 cb2, KL 0.127, top-1 84.1%, ppl 8.88 (README; DESIGN.md
reports 0.130 / 84.6% / 8.97); 25 GB/GPU gives 10,342 cb3 + 5,018 cb2, KL 0.175 (harvest record, not re-checked).

**Planned, not built (dsx-amd research report, 2026-10-23).** At batch 1 quantization is not the MI325X lever (8.8
ms per token, about 2.3 ms of it bytes). At batch 8-16, expert decode becomes ALU-bound and the report proposed per-128
or per-row scales with online Hadamard rotation (estimated -0.6 ops per weight, -0.19 bpw), then a permute-friendly
2-bit tier for the coldest 30-50% of experts (estimated ~2.75 bpw average, ~34 GB saved, KL ~0.10-0.12 vs 0.083). At
batch 128-256, distinct experts touched per layer approach all 384 (`384 * (1 - (1 - 1/64)^B)`: about 46 / 85 at
B = 8 / 16, 333 / 380 at B = 128 / 256), bytes dominate, and REAP-saliency expert pruning (12.5-25%) with a 2.0/3.0-bit
mix near 2.5 bpw was proposed. Kill criteria: any tier slower in weights per second than the 3-bit kernel; judge by
Lucebox KL, not calibration error.

## Tradeoffs and pitfalls

- Every other HBM consumer is paid for in exact experts: draft layers, extra KV for concurrent sessions and reserve
  all demote experts. Choose the split from the budget including KV at maximum context.
- Cold experts can be disproportionately damaging when they are hit: in the research runs, quantizing 10% of experts
  at round-to-nearest cost +0.031 KL. Rank on text like the serving workload (agentic text here).
- Outputs are not bit-identical run to run: GPU float atomics sum in varying order, which flips near-tied routing
  choices (KL 0.047-0.049 between runs). KL drift at later positions traced to router near-ties landing on 3-bit
  experts.
- The model card first reported the split of a different load (8,804 / 6,556) instead of the published one (8,992 /
  6,368). Report the split from the artifact that was published.
- The tier plan depends on the routing-count corpus; volta's DESIGN proposed adding measured kernel time per format
  to the allocator (not done).
- Footprint is 270 GB, about 2x Unsloth's 1-bit build; it needs a 256 GiB-class GPU or a multi-GPU split like volta's.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [antirez/ds4](<https://github.com/antirez/ds4>)
- [ryanzhou/deepseek-v4-flash-mi300x](<https://github.com/ryanzhou/deepseek-v4-flash-mi300x>)
- [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](<https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>)

## Related techniques

- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<./lloyd-fitted-scalar-codebook-experts.md>)
- [On-GPU codebook re-quantization at load with group-scale search](<./on-gpu-codebook-requant-at-load-scale-search.md>)
- [Multi-precision expert pool with a per-deployment manifest](<../quant-calibration/multi-precision-expert-pool-manifest.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Asymmetric multi-GPU tiered expert placement](<../moe/multi-gpu-tiered-expert-placement.md>)
- [Cross-layer per-expert tier allocation by held-out error per byte](<../quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md>)
- [Placement- and kernel-time-aware bit allocation](<../quant-calibration/runtime-cost-aware-bit-allocation.md>)
- [Offline expert placement estimate test from real routing ranks](<../methodology/offline-expert-placement-estimate-test.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)
- [NVMe/file-side expert tier with batched reads and prefetch](<../offload-memory/nvme-expert-tier-batched-reads-prefetch.md>)

<!-- END GENERATED REFERENCES -->
