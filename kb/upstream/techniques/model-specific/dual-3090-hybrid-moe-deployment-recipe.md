---
id: dual-3090-hybrid-moe-deployment-recipe
name: Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache,
  drafting, mmap PLE table)
category: model-specific
secondary_categories:
  - serving-system
  - moe
  - multi-gpu
summary: "How the project team ran the third-party Strata engine for Qwen3.8-Flash-Next derivatives
  on the test machine (2x RTX 3090, one card on PCIe 3.0 x4): auto layer split priced by a PCIe
  probe, int8 KV with a 32K-cell resident window in VRAM and the rest in pinned RAM, a
  profile-ranked expert cache filling the remaining VRAM, MTP spec 4 (later DFlash2), the 32.78 GiB
  PLE table read through mmap, at 128K context."
hardware:
  - 2x RTX 3090 (sm_86)
  - GPU0 PCIe 4.0 x16
  - GPU1 PCIe 3.0 x4 via chipset
  - x86 host with DDR4
hardware_features:
  - PCIe layer split
  - pinned host RAM
  - page-cache mmap
model_features:
  - 48 layers x 512 routed experts (24,576 expert slots)
  - per-layer n-gram embedding (PLE) table
  - 4-stream hyper-connections
  - QSA sparse attention
  - MTP head
  - vision tower
models:
  - Qwen3.8-Flash-Next IQ3_S
  - OrcaRouter Qwen3.8-Flash-Next Uncensored IQ3_XXS (huihui refusal vector)
  - BigFreakyGoon-9000 Q4_K_M
bottleneck: VRAM capacity
related:
  - pipeline-parallel-layer-split
  - adaptive-gpu-expert-cache
  - kv-streaming-resident-window
  - background-page-cache-prewarm-mmapped-tables
  - runtime-control-vector-steering
  - dflash-block-diffusion-drafter
  - native-mtp-chained-self-speculation
  - approximate-late-layer-state-long-prompts
projects:
  - project: other:strata
    status: default
    date: 2026-11-24
    result: OrcaRouter IQ3_XXS decode 110.2 tok/s weighted (vector off) / 115.8 (vector on), 4/4 exact
      checks; BFG9000 Q4_K_M 1,817-token prompt at 731.8 tok/s, 124,986-token recall prompt at
      1,789.8 tok/s
lineage:
  origin: Strata engine by Niko1221 (MIT); the configuration choices here are the project's runs of it
    on the test machine, mostly Strata's own auto settings.
  credit:
    - Niko1221 (@coldniko)
    - Strata contributors
    - alesha-pro (refusal-direction vector repo)
    - huihui (abliteration direction)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
---

## What it does

This page records a working configuration, not a single kernel: what it took to serve a 48-layer, 512-expert hybrid
MoE (Qwen3.8-Flash-Next and fine-tunes of it) at 128K context on two consumer 24 GB cards with very unequal host
links. Each setting answers one constraint. The experts (75 GiB at Q4_K_M) do not fit in 48 GB of VRAM, the PLE
table (32.78 GiB) does not fit at all, 128K of KV for every QSA layer is too much VRAM, and GPU1 sits on a 3.3 GB/s
link. The engine is Strata; the project's choices were the profile flags and which model packs to run.

## How it works

The 2026-11-24 BigFreakyGoon-9000 Q4_K_M profile (`strata-bfg9000-q4km-128k.json`, engine 0.1.67, source
`[revision omitted]`) passes:

```
--pack <q4_k_m pack> --native BigFreakyGoon-9000-Q4_K_M.gguf --ple-gguf <same gguf>
--expert-profile terminal/data/expert-profile.bin --expert-cache auto --prefill auto
--spec 4 --spec-min-p 0.5 --mtp Strata-data/mtp/rt
--max-context 131072 --kv int8 --kv-resident 32768 --ple-io mmap
--vision --vram-reserve-mib 700 --prompt-cache-spread      (gpu [0,1], layer_split auto)
```

What each part did, from the engine log:

- Layer split auto. Strata probes each card's host link (CUDA0 13.7 GB/s, CUDA1 3.3 GB/s, so a GPU1 expert miss
  costs 4.12x), estimates per-layer compute (0.51 and 0.49 ms), and searches 46 placements. It picked K=36: CUDA0
  runs layers 0-35, CUDA1 layers 36-47, predicted 29.2 ms per decode window, with the caches holding 12,145 of
  24,576 profiled (layer, expert) pairs, about 97.4% of the routed mass. It flagged K=33 as a near tie (29.6 ms) and
  warned that the model prices decode, not the prompt.
- Profile-ranked expert cache. `--expert-profile` ranks experts by measured routing frequency; `--expert-cache auto`
  fills what is left after a 700 MiB reserve: 5,825 slots (17.60 GiB) on CUDA0 and 6,144 slots (19.34 GiB) on CUDA1,
  so CUDA1's 12 layers hold every profiled pair it owns. Resident experts are computed on the GPU ("R4 hit path");
  misses are read over PCIe. The server's adaptive cache then retunes for mid-coverage (48.7% of slots): swaps
  96 -> 192, decay 0.70 -> 0.92.
- int8 KV with a resident window. `--kv int8 --kv-resident 32768` keeps 32,768 of 131,072 cells per QSA layer in
  VRAM and the K/V in 1.16 GiB of pinned RAM; on the logged requests 92-98% of block reads hit VRAM.
- PLE through mmap. The table (320,001,536 rows) is read straight from the GGUF with `--ple-io mmap`, since host
  RAM held it; the 124,986-token run left at least 33.0 GiB of RAM free.
- Drafting. The profile asks for the MTP head with `--spec 4 --spec-min-p 0.5`. The effective launch plan for the
  BFG9000 run (`launch-plan.json`) instead loaded the DFlash2 drafter (`--draft dflash2 --spec 6 --draft-conf 0.35`,
  Q4_0, 625 MiB, on CUDA1 as the last pipeline stage, `--draft-fallback none`), with verify windows up to 8 tokens.
- Pack conversion. Strata's pack keeps expert and PLE bytes unchanged and converts 460 small tensors to its own form:
  96 exact, 364 small hyper-connection projections rounded from Q4_K/Q5_0 to BF16 (1.27 GiB, max abs error
  0.0156). Engine ready after 946 s.

The earlier runs used the same skeleton. 2026-10-03: `setup.sh --model IQ3_S --context 131072 --kv int8 --vision
yes --gpus 0,1 --layer-split auto`, which filled a 9,560-expert cache (17.21 GiB). 2026-10-06 (engine 0.1.40):
OrcaRouter IQ3_XXS with `--prefill 512 --spec 4 --spec-min-p 0.5 --kv int8 --kv-resident 32768`, plus an
experimental per-layer refusal-direction vector (huihui direction from alesha-pro's repo, layers 1-47, strength 1.0,
mode project) transferred from the original Qwen model.

## Why it fits the hardware and the model

The asymmetric link decides the split. With GPU1 on PCIe 3.0 x4, every expert miss on GPU1 is four times as
expensive, so the search gives GPU1 only 12 layers and enough cache to hold all of their profiled experts, while
GPU0, on the fast link, absorbs the misses of 36 layers. MoE routing is skewed, so a ranked cache holding half of
the expert slots covers about 97% of routed mass. The PLE table is read sparsely (a few rows per token), which is why
page-cache mmap is enough. KV for QSA layers is only partly hot, which is what the resident window exploits.

## Results

| Run | Conditions | Result |
|---|---|---|
| IQ3_S, 2026-10-03 | setup.sh defaults above | first replies 103.6 tok/s (206 tokens, expert cache 97.2% hit); a 7,410-token reply at 85.5 tok/s (99.3% hit) |
| OrcaRouter IQ3_XXS huihui, engine 0.1.40, 2026-10-06 | 8 runs per arm, 4 long generations | decode 110.2 tok/s weighted without the vector, 115.8 with it; 4/4 exact checks in both arms |
| BFG9000 Q4_K_M, engine 0.1.67, 2026-11-24 | 1,817-token prompt, cold | prompt 731.8 tok/s (2,482.9 ms); 3 tokens at 29.8 tok/s |
| BFG9000 Q4_K_M | 124,986-token long-context recall | recall passed in 71.5 s, 1,789.8 tok/s prompt |
| BFG9000 Q4_K_M | short chat turns in engine.log | 33.5-68.7 tok/s decode, decode expert-cache hit 51-65%, 2.5-3.7% of routed experts read over PCIe |

Functional checks for the Q4 profile passed: chat, completion, tool calls, vision OCR, browser streaming over LAN and
Tailscale, and a tokenizer and chat template identical to the IQ3 pack.

## Tradeoffs and pitfalls

- The near-tie warning matters: the split search prices decode only, so a split chosen for decode can be wrong for
  long prompts. Strata prints the runner-up (`--layer-split 33`) to try.
- A config file is not the effective configuration. The BFG9000 profile says MTP spec 4, but the launcher's plan
  ran DFlash2 at spec 6. Record `launch-plan.json` (or the engine log) with every benchmark.
- The vector on/off comparison changes model behaviour, not only speed; 115.8 vs 110.2 tok/s should not be read as a
  speed feature.
- Startup is slow (946 s) for the Q4 pack, mostly pack conversion and cache fill.
- The run note itself warns that the long-context recall smoke test does not establish general factual quality.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [KV streaming: full KV in host RAM with only the attended window resident in VRAM](<../offload-memory/kv-streaming-resident-window.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Runtime activation steering: control vectors and neuron directions applied to the residual stream](<./runtime-control-vector-steering.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [KVA: approximate late-layer state for long cold prompts](<./approximate-late-layer-state-long-prompts.md>)

<!-- END GENERATED REFERENCES -->
