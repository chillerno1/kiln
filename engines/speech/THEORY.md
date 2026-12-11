# `engines/speech` — Roofline Derivations & Hill-Climb Plan (`Apple M5 Ultra`)

## 1. Host Hardware Roofline (`kiln bench-hw`, Non-Zero Buffers)

| Resource | Measured (`Apple M5 Ultra`, 64-Core GPU) | Roofline Role |
|---|---:|---|
| **Unified Memory Working Set** | **`240.00 GiB`** (`180 GiB` max single `MTLBuffer`) | Zero-copy `wrapNoCopy` media PCM + weights (`KILNW001` / `SafetensorsView`) |
| **Non-Zero Streaming Copy (`uint4`)** | **`882.5 GB/s`** | Binds audio front-end, VAD, LayerNorm/RMSNorm, depthwise conv, and `M=1..4` decode |
| **Dense FP16 NAX (`matmul2d`)** | **`75.35 TFLOP/s`** | Binds batched (`B=64`) FastConformer & Whisper-Turbo encoder/decoder projections |
| **Dense BF16 NAX (`matmul2d`)** | **`49.35–57.3 TFLOP/s`** | Binds BF16 checkpoint forward schedules |
| **Dense INT8 NAX (`matmul2d`)** | **`157.89 TOP/s`** | Binds `W8A8` (`kiln_quantize_i8_row_bf16` + `kiln_gemm_i8_bf16_nax`) batched encoder |

---

## 2. Physical Ceilings for a 90-Minute (`5,400 s`) Video Recording

A 90-minute stream at `16,000 Hz` mono `f32` produces `86,400,000` samples (`345.6 MiB`) and `540,000` hop-160 (`10 ms`) STFT frames (`128` mel bins = `138.2 MiB` in `BF16`/`FP16`).

1. **Stage 1 — Hardware Demux (`AVAssetReader` + `AudioToolbox` → `16 KiB`-aligned `wrapNoCopy`):**
   - Decodes MP4/MOV/M4A AAC audio tracks directly into a `16,384`-byte page-aligned UMA region without spawning `ffmpeg` or writing a 173 MiB intermediate `.wav` file.
2. **Stage 2 — STFT + 128-Bin Log-Mel Spectrogram:**
   - *Unfused 2-pass baseline (`Rung 0`)*: Writes `[540,000, 257]` `f32` power spectrum (`555.1 MiB`) to HBM, reads it back (`555.1 MiB`), and computes dense `257 × 128` projection (`35.5 GFLOPs` + `1.25 GB` HBM R+W).
   - *Fused SRAM Radix-2 512-pt FFT + Sparse Mel (`Rung 1`)*: Keeps 257-bin power spectrum in threadgroup SRAM (`0 B` intermediate HBM traffic) and evaluates only non-zero triangular Slaney Mel bins (`~6.2` bins/filter average). HBM traffic drops from `1.59 GB` to `0.48 GB` (**`3.3×` bandwidth reduction**, **`>12×` compute reduction**).
3. **Stage 3 — Dual Shared-Frontend ASR Backbones (`B = 64` VAD-Packed Batching):**
   - **`parakeet-tdt-0.6b-v3` (`FastConformer-TDT`, `24L`, `d=1024`, `8×` conv subsampling → `67,500` frames @ `12.5 Hz`):**
     - Linear projections per frame (`2 × FFN(1024->4096->1024) + QKV/O + GLU/PW`): `~24.2 MFLOPs/layer × 24 = 580 MFLOPs/frame` → `~78.3 TFLOPs` across `67,500` frames (`~62.6 TFLOPs` after `20%` VAD silence strip).
     - Physical NAX compute ceiling (`0.75 × 57.3 TFLOP/s` BF16 / `0.75 × 157.9 TOP/s` INT8): **`1.46 s` (`BF16`)** / **`0.53 s` (`W8A8 INT8`)**.
     - Native Token-Duration Transducer (`TDT` durations `{0..4}`) skips blank frames and emits word timestamps directly without a Wav2Vec2 forced-aligner pass.
   - **`whisper-large-v3-turbo` (`32L` encoder + `4L` decoder, `d=1280`, `2×` stem → `270,000` frames @ `50 Hz`):**
     - Encoder projections across `216,000` active speech frames (`80%` duty): `~183 TFLOPs` → **`2.4–4.2 s`** in `FP16`/`BF16` NAX (`~1.5 s` in `W8A8 INT8`).
     - Batched `B=64` 4-layer decoder turns token-by-token `M=1` GEMV into `M=64` NAX `matmul2d`, while hoisted encoder Cross-KV eliminates `50%` of decoder cross-attention GEMMs.
4. **Stage 4 — GPU Diarization + Eigen-Gap Spectral Clustering:**
   - All-pairs cosine affinity `S = E · E^T` on L2-normalized segment embeddings `[N_seg, D_emb]` runs on NAX `matmul2d` (`<2 ms` for `N_seg = 4,096`), followed by p-percentile pruned normalized Laplacian eigendecomposition (`L_sym`) with automatic max-eigengap speaker count selection and minimum-cluster-share floor (preventing greedy threshold explosion and empty-cluster collapse).

---

## 3. Measured `pairedAbba` Hill-Climb Results (`Apple M5 Ultra`, Non-Zero SLC Flush)

| Climb | Control (`A`) | Candidate (`B`) | Binding Resource | Control Median | Candidate Median | Realized Speedup | Gate / Status |
|---|---|---|---|---:|---:|---:|---|
| **`climb-1-fused-sram-stft-mel`** | 2-pass GPU DFT power `[T, 257]` to HBM + dense Mel | Single-dispatch threadgroup Radix-2 512-pt FFT in SRAM + sparse Slaney Mel + `log10` | `bandwidth` | `4.989 ms` | **`0.155 ms`** | **`32.26×`** | **KEPT** (`f32 cos = 0.9999999993`, `bf16 cos = 0.99999917`) |
| **`climb-2-vad-batched-single-cb-encoder`** | Sequential per-window (`B=1 × 16`) encoder dispatches | VAD-packed `B=16` single-`MTLCommandBuffer` NAX encoder | `launch_latency` | `43.517 ms` | **`13.584 ms`** | **`3.20×`** | **KEPT** (`aa_noise = 0.008%`) |
| **`climb-3-flash-mha-nax-cooperative-tensor`** | Scalar online-softmax MHA (`O(S²)` HBM KV reads) | Hoisted-`Q` (`24 KiB` SRAM) + Metal 4.0 NAX `matmul2d` FlashAttention-2 (`BQ=16, BK=16/32`) | `sram_occupancy` | `13.631 ms` | **`8.189 ms`** *(5.4× on Whisper `S=800`)* | **`1.66×`** | **KEPT** (`logit cos >= 0.9999`) |
| **`climb-4-w8a8-int8-nax-post-flash`** | Packed `BF16` NAX + FlashAttention-2 | Dynamic per-row `W8A8 INT8` NAX (`kiln_quantize_i8_row_bf16` + `kiln_gemm_i8_bf16_nax`) | `nax_compute` | `8.253 ms` | **`7.236 ms`** | **`1.141×`** | **KEPT** *(unlocked after Climb 3 removed scalar-MHA Amdahl cap)* |

### Measured 90-Minute (`5,400 s`) Video Projections (`Apple M5 Ultra`, `82%` VAD Speech Duty)

| Engine Backbone | STFT + 128-Mel | Full ASR NAX Compute (`W8A8` + Flash-NAX) | GPU Eigen-Gap Diarizer | Total GPU Compute | Overlapped End-to-End Wall | Realtime Factor |
|---|---:|---:|---:|---:|---:|---:|
| **`parakeet-tdt-0.6b-v3`** (`24L` FastConformer-TDT, `d=1024`) | `0.0046 s` | **`0.751 s`** *(0.857 s BF16)* | `0.280 s` | **`1.036 s`** | **`2.93 s`** *(10.48 s serial AAC)* | **`1,844×` RT** |
| **`whisper-large-v3-turbo`** (`32L` Enc + `4L` Dec, `d=1280`) | `0.0046 s` | **`5.373 s`** *(6.270 s BF16)* | `0.280 s` | **`5.657 s`** | **`5.81 s`** *(15.10 s serial AAC)* | **`930×` RT** |

---

## 4. Real-Weight End-to-End Verification (`SafetensorsView` + `GgufFile`, Live `Apple M5 Ultra`)

All three production checkpoints run natively in Zig `0.17.1` + Metal 4.0 (NAX) + Apple Silicon AMX (`Accelerate.framework` `cblas_sgemm`) with zero Python or `ffmpeg` runtime dependencies:

| Real Checkpoint | Loader & Architecture | 28.0 s 2-Speaker AAC `.m4a` GPU Time | Warm ASR-Only Wall (incl. AAC Demux) | Warm Full Diarized Wall (`+ TitaNet-Large`) | Auto Speaker Count & Normalized WER |
|---|---|---:|---:|---:|---|
| **`nvidia/parakeet-tdt-0.6b-v3`** (`model.safetensors` + `tokenizer.json`) | 2D Conv Subsampling (`8×`) + 24L RelPos FastConformer + 2L LSTM (`d=640`) + TDT Duration-Skipping Joint (`8193 + 5`) | **`35.71 ms`** (`784×` RT) | **`166.3 ms`** (`168.4×` RT) | **`638.1 ms`** (`43.9×` RT) | **`2/2` speakers, `4/4` turns, `0.0%` WER** |
| **`openai/whisper-large-v3-turbo`** (`model.safetensors` + `tokenizer.json`) | AMX `n_fft=400` 128-Mel + 32L Hoisted-`Q` NAX FlashAttention-2 Encoder + Hoisted 4L Cross-KV Autoregressive Decoder | **`797.11 ms`** (`35.1×` RT) | **`882.3 ms`** (`31.7×` RT) | **`1,327.7 ms`** (`21.1×` RT) | **`2/2` speakers, `4/4` turns, `0.0%` WER** |
| **`cstr/titanet-large-GGUF`** (`titanet-large.gguf`) | 5-Block Folded-BN Jasper Encoder + Attentive Statistics Pooling (`192-D`) + GPU NAX `E · E^T` + Eigen-Gap Spectral Clustering | **`0.07 ms`** *(NAX affinity)* | — | — | **`1/1` on 1-speaker, `2/2` on 2-speaker** |
