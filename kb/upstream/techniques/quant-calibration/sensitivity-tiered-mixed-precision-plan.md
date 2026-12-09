---
id: sensitivity-tiered-mixed-precision-plan
name: "Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts"
category: quant-calibration
secondary_categories:
  - quant-weights
summary: Keep tiny sensitive tensors (hyper-connections, routers, indexers, norms, GDN in_proj_a/b)
  in BF16, put dense per-token GEMV weights in Q8_0, and quantize only routed experts aggressively,
  checking each tier by per-tensor ablation against teacher logits.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no P2P)
hardware_features:
  - ~800 GB/s effective GDDR6X GEMV bandwidth
  - dp4a / IMMA INT8 for Q8_0 GEMV
model_features:
  - hyper-connections (4 streams)
  - MoE router
  - QSA sparse attention indexer
  - Gated DeltaNet in_proj_a/in_proj_b gates
  - shared expert
  - untied lm_head
  - PLE n-gram embedding table
  - MTP head
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - hyper-connection-q8-weight-only
  - depth-and-down-proj-weighted-expert-bit-layout
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - q8-0-planar-dp4a-gemv
  - teacher-logit-kl-quality-gate
  - teacher-mass-masked-kl-buckets
  - lm-head-embedding-requant
  - dense-projection-sub-q8-quant
  - store-weights-in-narrowest-exact-format
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: "qwen4-best.q4x 24.51 GB (0.91 BF16 + 2.03 Q8_0 + 21.56 trellis): Prose+Long KL 0.01941 /
      top-1 95.91% vs Unsloth UD-Q6_K_XL 30.45 GB at 0.0247 / 94.52%"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "qfn-best.qfnx 64.453 GiB: 58.916 GiB T16 experts (4.1667 bpw), 4.170 GiB Q8_0, 1.367 GiB BF16"
  - project: dsx
    status: default
    date: 2026-10-18
    result: Dense attention and shared expert Q8_0 (rel. error 5e-3), routed experts 1.5-3.4 bpw
lineage:
  origin: The tensor list mirrors the official Qwen/Qwen4-35B-A3B-FP8 and RadixArk/Qwen4-35B-A3B-NVFP4
    checkpoints, whose modules_to_not_convert leave everything but routed experts unquantized;
    cross-checked with Unsloth Dynamic 3.1 GGUF headers and mlx-community oQ4e. The three-tier split
    with Q8_0 dense and the per-tier ablations are q4x's; Q8_0 is the ggml/llama.cpp format; the
    routed-experts-only idea was already dsx's practice.
  credit:
    - Qwen team (Alibaba)
    - RadixArk
    - Unsloth (Daniel Han)
    - mlx-community
    - ggml/llama.cpp (Q8_0)
    - the project team + q4x/qfnx agent sessions
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/Qwen/Qwen4-35B-A3B
    - https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
    - https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
    - https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md
    - https://unsloth.ai/docs/models/qwen4.md
---

## What it does

A modern MoE checkpoint is mostly routed experts by parameter count, but a decode step reads every dense weight on
every token and only a few experts. The tensors also differ in how much damage quantization does: a router or a
sparse-attention indexer makes discrete choices (which experts, which tokens), so a small weight error can flip a
selection, and some gate projections are a few megabytes but sit on paths that amplify error.

The plan sorts every tensor into three tiers by these two properties:

- **Tier 0, lossless BF16:** small tensors with outsized quality impact (hyper-connection matrices, MoE routers and
  `shared_expert_gate`, the QSA indexer, PLE projections, Gated DeltaNet `in_proj_a`/`in_proj_b`, norms, `conv1d`,
  `A_log`, `dt_bias`, MTP dense weights). Integer tensors (I64 hash constants) stay as they are.
- **Tier 1, Q8_0:** large dense matrices read on every token (Gated DeltaNet and attention projections, the shared
  expert, `lm_head`). Q8_0 halves their bytes for a KL cost too small to measure reliably.
- **Tier 2, low-bit:** routed experts, quantized with a Hessian-aware trellis code (EXL3 `mul1` in q4x, T16 in qfnx
  and dsx) at a bit width chosen by the VRAM budget.

Each move between tiers is checked by swapping one tensor family and measuring KL against the BF16 teacher.

## How it works

**Tier lists in q4x (Qwen4-35B-A3B, 40 layers, 256 routed experts top-8).**

| Tier | Tensors | Format | Size |
|---|---|---|---|
| 0 | `hyper_connection*` (0.686 GB), `mlp.gate` routers, `shared_expert_gate`, QSA `indexer.*`, layer-1 `ple.{key_proj,value_proj,conv1d}`, GDN `in_proj_a`/`in_proj_b` (3.9 MB), norms, `A_log`/`dt_bias`/`conv1d`, MTP dense | BF16 on GPU0 | 0.913 GB VRAM |
| 0 (host) | PLE n-gram table (20.48B params, 40.96 GB), `embed_tokens` (1.02 GB), lazy `vision_tower` (0.89 GB) | BF16 in host RAM | 42.9 GB RAM |
| 1 | GDN `in_proj_qkv`, `in_proj_z`, `out_proj`; QSA `q/k/v/o_proj`; `shared_expert`; `lm_head` | repacked Q8_0 | 2.033 GB VRAM |
| 2 | routed experts (32.2B params) | EXL3 `mul1` trellis, Hadamard-128, 5.0 bpw gate_up, 5.0 / 6.0 bpw down (front / back half) | 21.560 GB VRAM |

**Rule-based version in qfnx (Qwen3.8-Flash-Next, 48 layers).** `quant/quantize_qfnx.py::plan(name, shape,
source_dtype)` assigns formats by name:

```python
if ".mlp.experts." in name:          # routed experts -> T16 trellis
    k2 = 10 if layer >= 24 and name.endswith("down_proj") else 8      # 5.0 / 4.0 bpw
    return "TRELLIS", dict(k2=k2, codebook="t16", layout="dsx_stored", tile_order="col_major", had_k=128, had_n=128)
if source_dtype == "I64": return "I64"
sensitive = any(s in name for s in ("hyper_connection", "mlp.gate.weight", "shared_expert_gate", "indexer",
                                    "norm", "conv1d", "A_log", "dt_bias", "in_proj_a", "in_proj_b"))
if len(shape) == 2 and shape[-1] % 32 == 0 and not sensitive: return "Q8_0"
return "BF16"
```

Anything 2-D whose last axis is a multiple of 32 and is not on the sensitive list becomes Q8_0, which also covers
embeddings, `lm_head` and the PLE key/value projections. Q8_0 here is the ggml layout: each contiguous group of 32
along the last axis stores an fp16 scale `d = fp16(max|x| / 127)` followed by 32 int8 values
`round_half_even(clamp(x / d, -127, 127))`, 34 bytes per block (a 160-element PLE row is 170 bytes). MTP pre-norm
gammas are stored as F32 `1 + raw` from the BF16 weight.

**dsx (DeepSeek-V4.1-Flash).** dsx applied the same split before the Qwen projects: its v41 quant pass keeps dense
weights (attention, shared expert) at the source FP8 while fitting experts, and the GGUF stores them as Q8_0 at
relative error 5e-3. Only routed experts get the 1.5-3.4 bpw tiers.

**Validation.** q4x's `quant/ablate.py` builds each configuration in a PyTorch reference and scores it against
`teacher_eval.bin`, the BF16 teacher's top-256 log-probs on 6 sequences (7,418 scored positions: `code_rust`,
`agentic_tools`, `math_proof`, `factual_recall`, `code_python`, `long_qsa_2304`). Dense ablations keep experts in
BF16 so only the dense change is visible: `dense_q8_all` (Tier-1 tensors Q8_0), `dense_q8_bf16_head` (same but
`lm_head` BF16), `dense_q8_with_hc` (also hyper-connections Q8_0) and `dense_q8_with_ab` (also `in_proj_a/b` Q8_0).

## Why it fits the hardware and the model

On Qwen4-35B-A3B at M=1 decode, the dense tensors are about 60% of the bytes read per token, because each token
touches all of them and only 8 of 256 experts. q4x's blueprint projected that moving GDN, QSA, shared expert and
`lm_head` from BF16 (3.84 GB) to Q8_0 (2.04 GB), read with dp4a/IMMA at about 800 GB/s on a 3090, would raise raw M=1
decode from about 149 to about 204 tok/s. The same roofline showed that lowering the experts from 5.0 to 4.0 bpw would
buy only 3.4% at M=1 and 7% with the DFlash2 drafter, while roughly doubling KL. With 48 GB across two 3090s, VRAM was
not the binding constraint, so the plan spends bits on experts (about 5 bpw) and takes the speed from the dense tier.

The Tier-0 tensors are cheap to keep exact: 0.913 GB in total, of which the hyper-connection matrices are 0.686 GB.
They are also the ones where architectures like Qwen4 make discrete or amplifying decisions. On a model where the
dense part is small relative to the experts read per token (large top-k, small hidden size) the Q8_0 dense tier buys
less speed, and on a VRAM-starved machine the BF16 hyper-connections may be worth quantizing (q4x later did, see
below).

## Results

Dense ablations, all with BF16 experts (q4x `quant/PARETO_REPORT.md`, the test machine, 2x RTX 3090, 6-sequence teacher eval):

| Config | All-6 KL | All-6 top-1 | Prose+Long KL | Prose+Long top-1 |
|---|---:|---:|---:|---:|
| `bf16_sanity` | 0.00000 | 100.00% | 0.00000 | 100.00% |
| `dense_q8_all` (Tier 1 Q8_0) | 0.13143 | 92.05% | 0.01606 | 96.48% |
| `dense_q8_bf16_head` (`lm_head` back to BF16) | 0.13144 | 92.01% | 0.01607 | 96.39% |
| `dense_q8_with_hc` (hyper-connections Q8_0 too) | 0.13403 | 91.88% | 0.01764 | 96.24% |
| `dense_q8_with_ab` (`in_proj_a/b` Q8_0 too) | 0.13546 | 91.99% | 0.01488 | 96.27% |

`lm_head` in Q8_0 changes All-6 KL by 0.00001 while halving the head's bandwidth, so it moved to Tier 1. Quantizing
hyper-connections raised Prose+Long KL from 0.01606 to 0.01764 and All-6 KL from 0.13143 to 0.13403, so they stayed
BF16 in this plan. The report's sensitivity summary puts the same choice on the full `profile_a_q8` pack as keeping
`hyper_connection*` in BF16 (+0.32 GB) saving 0.0026 All-6 KL and 0.51% top-1. Keeping `in_proj_a/b` in BF16 saves 0.004 All-6 KL (0.13546 -> 0.13143) for 3.9 MB. Note that the
same change lowers Prose+Long KL (0.01488 with Q8_0 vs 0.01606 with BF16), so the decision rests on the noisier
All-6 metric; see the pitfalls. As a floor check, quantizing only layer 39 to Q8_0 (`q8_only_L39`) scored KL
0.00033 / top-1 99.58%. All dense-only rows above take about 69 GB (`dense_q8_all` 68.99 GB, BF16 sanity 70.78 GB)
because the experts stay BF16.

Full packs on the same eval:

| Pack | Expert bpw | VRAM | Prose+Long KL / top-1 | All-6 KL / top-1 |
|---|---:|---:|---:|---:|
| `profile_a_bf16dense_q8exp` (BF16 dense, Q8_0 experts; ~571K FP8 KV context) | 8.50 | 39.83 GB | 0.01405 / 96.57% | 0.14077 / 91.87% |
| `qwen4-q8.q4x` (Profile A: Q8_0 dense, Q8_0 experts; ~727K FP8 KV context) | 8.50 | 38.03 GB | 0.01637 / 96.66% | 0.13258 / 92.42% |
| `qwen4-best.q4x` (`trellis_backhalf_int5.2`) | 5.20 | 24.51 GB | 0.01941 / 95.91% | 0.14785 / 91.56% |
| same, live in the `q4x-cuda` engine with INT8 KV | 5.20 | 24.51 GB | 0.02049 / 95.88% | 0.14987 / 91.13% |
| Unsloth `UD-Q6_K_XL` (external reference, non-PLE size) | ~6.6 | 30.45 GB | 0.0247 / 94.52% | n/a |
| Unsloth `UD-Q4_K_XL` (external reference) | ~4.8 | 24.72 GB | 0.0375 / 93.20% | n/a |

`qwen4-best.q4x` leaves 21.89 GB of the two cards free, enough for a 1M-token FP8 KV context. The measured speed gain
of the Q8_0 dense tier over BF16 was not isolated in a separate benchmark; the 149 -> 204 tok/s figure is the
blueprint's projection.

qfnx's pack for Qwen3.8-Flash-Next (`qfn-best.qfnx`) is 64.453 GiB: 58.916 GiB of T16 routed experts at 4.1667 bpw,
4.170 GiB Q8_0 and 1.367 GiB BF16 dense. Its Q8_0 writer matched every byte of q4x's PyTorch packer on 103 BF16 rows
of 160 values (17,510 bytes), and the MTP projections in Q8_0 measured relative L2 error 0.005555 (embedding) and
0.011771 (hidden) against BF16.

## Tradeoffs and pitfalls

- **All-6 KL is noisy at the 0.004-0.008 level.** Four of the six eval sequences start with chat-template system and
  user tokens whose post-training loss was masked; there the teacher's top-256 mass drops to 0.655 and layer 1's
  `sqrt(|gate|)` PLE gate amplifies small perturbations (a 1e-4 Gaussian perturbation of layer 0 `down_proj` alone
  gives `agentic_tools` KL 0.313). The same noise shows in the full packs: BF16 dense with Q8_0 experts scored All-6
  KL 0.14077 against 0.13258 for Q8_0 dense with Q8_0 experts, yet better Prose+Long KL (0.01405 vs 0.01637). Decide
  tier moves on the high-mass positions ([teacher-mass-masked-kl-buckets](<../methodology/teacher-mass-masked-kl-buckets.md>)) and treat small All-6 differences as noise.
- **External recipes disagree on hyper-connections.** Unsloth's GGUFs and mlx-community's oQ4e quantize HC to Q8_0,
  while the official FP8 and RadixArk NVFP4 checkpoints keep it BF16. q4x kept it BF16 first, measured it, and later
  moved HC to weight-only Q8_0 at load time with FP16 activations for bandwidth ([hyper-connection-q8-weight-only](<../quant-weights/hyper-connection-q8-weight-only.md>)).
  In qfnx, BF16 HC weights are read every token and HC was 40% of decode time, so the BF16 choice has a real speed cost.
- **The dense tier costs VRAM.** Q8_0 dense takes about 1.8 GB more than a 4-bit dense tier would. That was affordable
  at 48 GB; see [dense-projection-sub-q8-quant](<../quant-weights/dense-projection-sub-q8-quant.md>) for the cheaper dense formats tried and why they lost.
- **Name-based rules need a check against the tensor list.** qfnx's substring rules (`"norm"`, `"indexer"`) are short
  enough to catch unintended names, and any tensor whose last axis is not a multiple of 32 falls to BF16 silently.
  Print the per-format byte totals after planning and compare with the expected tier sizes.
- The ablation numbers come from the PyTorch reference; the live engine adds its own error (INT8 KV: Prose+Long
  0.01941 -> 0.02049).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [Qwen/Qwen4-35B-A3B](<https://huggingface.co/Qwen/Qwen4-35B-A3B>)
- [Qwen/Qwen4-35B-A3B-FP8](<https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>)
- [RadixArk/Qwen4-35B-A3B-NVFP4](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>)
- [unsloth/Qwen4-35B-A3B-GGUF](<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>)
- [Qwen/Qwen4-35B-A3B — vLLM serving recipe](<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md>)
- [Qwen4 35B-A3B: How to Run Locally](<https://unsloth.ai/docs/models/qwen4.md>)

## Related techniques

- [Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA](<../quant-weights/hyper-connection-q8-weight-only.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)
- [Output head and embedding requantization at load](<../quant-weights/lm-head-embedding-requant.md>)
- [Dense attention projections below Q8 (6-bit planes, Q6, planned 3-4.5 bpw)](<../quant-weights/dense-projection-sub-q8-quant.md>)
- [Storing weights in the narrowest exact format (bf16 router gate)](<../quant-weights/store-weights-in-narrowest-exact-format.md>)

<!-- END GENERATED REFERENCES -->
