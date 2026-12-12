# ACE-Music V1 Flash performance notes

The M5 Ultra probe measured 440.33 GB/s for a streaming copy, 38.21 TFLOP/s for BF16 NAX, 76.06 TFLOP/s for FP16 NAX and 161.57 TOP/s for INT8 NAX. The recommended working set was 240 GiB. The copy probe counts both reads and writes. Its rate varies with system load.

The depth-two target visits 32 layers. Summing the tensor sizes once per visit gives 3.662 GB of layer weights per token. The loop projection and restricted tied head bring that to 3.805 GB for music and 4.687 GB for planning. At the measured copy rate these correspond to 8.64 and 10.64 ms. This is a bandwidth estimate for streaming copies. Read-only GEMV can exceed that rate. For large prefill batches the corresponding compute estimate is about 0.128 ms per token at 75% of measured BF16 throughput, excluding attention, recurrence and the output head.

## Measurement

Use the same caption, seed, duration and CoT setting in both arms. Run fresh processes for cold measurements. For resident measurements warm each server once, then require zero tower load on subsequent jobs. Cold process runs can still use the OS file cache. With mapped weights, first access can fall in the score and encode timers. Compare wall times as well as load times.

Use order-swapped paired trials with a 256 MiB nonzero cache flush. Compare the output WAVs byte for byte. For a single window at default settings there are 16 velocity evaluations. Subtract text encoding and window preparation from the resident sample timer before dividing by 16. Music throughput includes prefix processing, and decoder throughput includes chunk overlap.

## Implementation constraints

- Keep the file mappings alive until Metal releases the corresponding buffers. Use the tensor offsets in the validated header. Fuse only adjacent pairs for a single input row. Other shapes and layouts use independent projections.
- The window repetition penalty only decreases logits. A group of finite logits below the current heap minimum cannot enter the top k. Keep equal scores eligible for the token ID tie break.
- Parallel loop initialization preserves both halves of the original Threefry counter space and both BF16 rounding steps.
- Each GDN SIMD group owns two independent value rows. Their FP32 dot products retain the same reduction order.
- `model.proj_out.weight` comes from a 1×1 `ConvTranspose1d` (`[in, out, 1]`), so it is transposed once into `[out, in]` at DiT load time before NAX `B^T` GEMM dispatch.
- The decoder rounds the convolution output to FP16 before applying Snake or adding the shortcut. Grouped transposed convolutions write disjoint output phases directly.

## Measured results

On the M5 Ultra, the paired median wall time for five seconds of audio in a fresh process fell from 6.149 s to 3.869 s. For a resident 30-second request it fell from 8.077 s to 7.543 s. Both trials used seed 42, CoT off, default steps and the prompt “Warm city-pop synth groove with crisp drums and bright electric piano, 112 BPM”. The WAVs matched byte for byte.

The direct mapping saves the cold copy but shifts some page faults into the first forward passes. The sampled DSpark protocol uses additional random draws and a rejection distribution, so distributional equivalence alone would not establish seeded waveform parity. The single-token sampler remains the reference. An offline BF16 probe splitting the DiT input into dynamic and static projections changed 14,830 of 32,768 values before the backbone. The native path retains the full projection.
