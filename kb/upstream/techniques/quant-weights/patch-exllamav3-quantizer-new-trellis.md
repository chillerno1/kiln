---
id: patch-exllamav3-quantizer-new-trellis
name: Patch exllamav3's quantizer to emit a new trellis format
category: quant-weights
secondary_categories:
  - quant-calibration
  - methodology
summary: Get a production Viterbi + LDLQ + Hadamard trellis quantizer for a new codebook by patching
  exllamav3 v1.6.4's mul1 codebook constants and tile position order with a script, then use golden
  files produced by the patched build as bit-exact fixtures for the engine's own decoder.
hardware:
  - RTX 3090 (sm_86)
  - RTX PRO 6000 (rented pods)
hardware_features:
  - CUDA MPS for several quant workers per GPU
model_features:
  - 384 routed experts x 40 layers
  - per-expert Hessians
  - mixed K (bits per weight) per layer and projection
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: quality
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - fast-fractional-k-trellis-viterbi-kernel
  - trellis-tile-position-order-for-gemv
  - multi-pod-layer-block-quantization
  - per-expert-hessians-from-stored-activations
  - codebook-screening-gaussian-rd-bound
  - ik-llama-kt-trellis-types
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "per expert (gate+up+down, 2304x5120 each, Hessians on GPU): 16.3 s at K=1.5/1.5/2 on an RTX
      3090 at 250 W, 7.5 s at 2/2/2.5; full 40x384 experts ~50 GPU-hours (~25 h on two 3090s);
      produced the T16 v1 quant (KL 0.196)"
lineage:
  origin: turboderp's exllamav3 (EXL3, derived from Cornell RelaxML's QTIP) supplies the Viterbi
    trellis quantizer, LDLQ and Hadamard processing; the patch script, the T16 codebook constants
    and the golden-file test harness are dsx's own.
  credit:
    - turboderp (exllamav3)
    - Cornell RelaxML (QTIP)
    - project contributors (dsx)
  confidence: high
  source_urls:
    - https://github.com/Cornell-RelaxML/qtip.git
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/codebook.cuh
---

## What it does

dsx wanted a trellis-coded quant like EXL3, but with a codebook that decodes cheaply on its own GPU and CPU kernels: T16, where a 16-bit state maps to a weight by one 16-bit multiply and a two-byte sum ([t16-trellis-codebook](../quant-weights/t16-trellis-codebook.md)). The quality of a trellis quant comes from the quantizer: a Viterbi search over the bit stream of each 16x16 tile, LDLQ error feedback against the layer Hessian, and Hadamard incoherence processing. Building and validating that from scratch is weeks of work.

Instead, dsx copies an exllamav3 v1.6.4 checkout and rewrites a handful of constants and one permutation with a shell script. exllamav3's own quantizer then emits T16 trellises: same Viterbi, same LDLQ, same Hadamard processing, different codebook. The patched build is also run on fixed Gaussian inputs to produce golden files, and dsx's Rust decoder must reproduce them bit for bit.

## How it works

### The codebook swap

EXL3's "mul1" codebook decodes a trellis state s as `p = s * 0x83DCD12D mod 2^32; w = (bytesum4(p) - 510) / 147.7`. T16 decodes it as `p = s * 0x3A2F mod 2^16; w = ((p & 0xFF) + (p >> 8) - 255) / 104.51`. `quant/t16/make_mul16_exllamav3.sh SRC DST` turns the first into the second:

1. **Multiplier.** `sed` replaces `0x83DCD12D` with `0x3A2F` in every `.cu` and `.cuh` under `exllamav3_ext/quant`, including the Viterbi step constants.
2. **Byte sum.** In `codebook.cuh` the three `__dp4a(x, 0x01010101u, acc)` byte sums get a 16-bit mask first: `__dp4a(x & 0xFFFFu, ...)`.
3. **Normalization.** The fp16 constants `0x1eee` and `0xc931` become `k_inv = 0x20e6` (0.009567 = 1/104.511) and `k_bias = 0xca1e` ((-1024 - 255) * k_inv). Each replacement is asserted to hit the expected number of sites.
4. **Python marker.** `codebook_mul1_mult = 0x3A2F` in `quantize.py`. The file markers and inference kernels still say "mul1"; only the quantize and reconstruct paths of the patched tree are meant to be used.
5. **Tile position order.** exllamav3's `tensor_core_perm` places trellis position t at a tensor-core fragment slot. dsx's T16 kernels read positions column-major (t -> row t % 16, column t // 16), so the patch returns that permutation unless `EXL3_T16_ORDER=tc`. A test on every 8th expert of layers 5 and 20 showed column-major tiles cost no quality.
6. **H stays on the GPU.** exllamav3 moves the Hessian to the CPU after finalize for the proxy error and scale refit; under a pod's cgroup CPU cap (2 threads per worker) that ran about 20x slower, so the patch keeps it on the GPU.
7. **Faster fractional-K kernel.** `patch_qtf_opt.py` installs a dense fractional-K Viterbi kernel (`qt_frac_opt.cuh`) that returns the same indices as exllamav3's generic one about 5x faster; `EXL3_QTF_OPT=0` restores the stock kernel ([fast-fractional-k-trellis-viterbi-kernel](../quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md)).

Two trees are built from the same checkout: stock (EXL3 mul1) and patched (T16), and the same quantization script runs against either, which makes EXL3-vs-T16 comparisons controlled.

### The production pipeline

- `t16_qworker.py` claims experts by atomic rename from a dump directory where the calibration forward chain writes each routed expert's weights and Hessian, quantizes gate, up and down with `quantize_exl3` (layers 0-19 at K = 1.5/1.5/2, layers 20-39 at 2/2/2.5; LDLQ damping sigma_reg = 2; experts without a Hessian use H = I), and writes `PACKDIR/LNN/eNNN.safetensors` with keys `L{LL}.e{EEE}.{gate,up,down}.{trellis,suh,svh,mul1}` plus per-matrix stats (proxy error, relative weight error, gain) in metadata. A restart skips finished experts and takes back its own claims.
- `t16_gguf.py` converts to dsx's GGUF: tiles reordered by column, u32 words byte-swapped (exllamav3 reads u16 arrays as u32 MSB first), each expert stored as `trellis | suh | svh` in tensor types T16K15 / T16K2 / T16K25. Layers missing from PACKDIR keep the base build's experts, so one T16 layer can be tested inside a working model.
- On rented pods several workers share each GPU under CUDA MPS; `t16_pod_resume.sh` restarts MPS, the calibration chain from the first layer with neither an upload nor a DONE marker, and the workers after a GPU fault.

### Golden files as fixtures

`t16_golden.py` runs on the patched build: for K = 1.5, 2, 2.5 and both tile orders, it quantizes a 512 x 256 Gaussian W against a random SPD Hessian (sigma_reg 2, as in the full run) and writes `trellis`, `suh`, `svh`, `mul1`, the reconstructed inner weight from exllamav3's own reconstruct kernel, the effective weight after Hadamards and scales, an input x and the output y. `core/tests/t16_golden.rs` checks that dsx's decoder gives a bit-identical `W_inner` and matching y. The decoder is thus tested against the quantizer's own idea of the format, not a reimplementation of it.

## Why it fits the hardware and the model

A trellis quantizer's cost is in the Viterbi search, which exllamav3 already runs as CUDA kernels; reusing it means the quant runs at GPU speed on consumer 3090s and rented RTX PRO 6000s. DeepSeek-V4.1-Flash has 15,360 routed experts, each with its own Hessian, so quantizer throughput matters: at 7.5-16.3 s per expert the full model is about 50 GPU-hours. The patch works because exllamav3 isolates the codebook in a few constants and one decode function, and because LDLQ only constrains that a tile's 256 weights lie within one 16-row band, so any position order inside the band is allowed.

## Results

| Measurement | Conditions | Result |
|---|---|---|
| Quant time per expert (gate + up + down, 2304 x 5120 each, Hessians on GPU) | RTX 3090 at 250 W, K = 1.5/1.5/2 | 16.3 s |
| same | K = 2/2/2.5 | 7.5 s (6.7 s on the other 3090 at 280 W) |
| Whole model, 40 x 384 experts, planned mix | two RTX 3090s | ~50 GPU-hours, ~25 h, before Hessian collection and I/O |
| Fractional-K Viterbi, one matrix of 46,080 Gaussian tiles | exllamav3 stock, 250 W | 1.4 s at K = 2, 2.5 s at K = 2.5, 5.0 s at K = 1.5 |
| Codebook quality, Viterbi on i.i.d. Gaussian tiles at 2 bpw (MSE / variance) | `bench/cbq.c` | rate-distortion bound 0.0625, EXL3 mul1 0.0640, T16 0.0665 |
| Published T16 v1 quality | dsx eval, prefill path | KL 0.196, top-1 80.9%, perplexity 9.54 |

At K = 1.5 the fractional kernel was about two-thirds of each expert's time, and K = 1.5 layers about 70% of a full quant, which is why the faster fractional kernel was the next patch.

## Tradeoffs and pitfalls

- **Pinned to exllamav3 internals.** The script targets v1.6.4 (the tested revision); its `assert`s on replacement counts fail loudly if a new release moves the code, which is the intended behaviour.
- **The patched build is half-working on purpose.** Its inference kernels and file markers still say mul1; using it for inference gives wrong outputs. Keep it only for quantize and reconstruct.
- **`quantize_exl3` modifies its inputs in place.** The workers and the golden script pass `H.clone()`; reusing a Hessian after a call gives a silently different result.
- **CPU-side steps under cgroup caps.** Moving H to the CPU for the proxy error and refit was ~20x slower on a pod limited to 2 CPU threads per worker; keep it on the GPU.
- **Never kill an MPS client mid-kernel.** On 2026-10-22 stopping one corrupted the MPS server and every client faulted; the resume script restarts MPS, the chain and the workers instead.
- **The golden test skips silently without fixtures.** `t16_golden.rs` prints "no golden files" and returns if `core/tests/data/t16` is missing, so CI without the data passes without testing anything.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip.git>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/codebook.cuh>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [Fast dense fractional-K Viterbi kernel for trellis quantization](<../quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md>)
- [Column-major position order inside 16x16 trellis tiles](<./trellis-tile-position-order-for-gemv.md>)
- [Multi-pod full-model quantization by layer blocks](<../quant-calibration/multi-pod-layer-block-quantization.md>)
- [Exact per-expert Hessians built on demand from stored activations](<../quant-calibration/per-expert-hessians-from-stored-activations.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)

<!-- END GENERATED REFERENCES -->
