---
id: overlapped-download-h2d-weight-streaming
name: Stream weights to final GPU tensors as bytes land
category: serving-system
secondary_categories:
  - offload-memory
  - hardware-os
summary: Copy each tensor (pt_stream) or each 4 MiB chunk (Switchyard bounded streaming) to its
  final GPU parameter slot as soon as its bytes have downloaded, through a small pinned ring
  recycled on CUDA-event completion, so network, disk and H2D overlap and host memory stays bounded
  instead of holding the whole model.
hardware:
  - RunPod RTX 5090, RTX 4090, L4
  - local RTX 5090
hardware_features:
  - pinned host memory
  - async H2D DMA (cudaMemcpyAsync on a side stream)
  - CUDA events
  - mmap of page cache
model_features:
  - safetensors checkpoints with dense unquantized tensors
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - overlap-engine-start-with-download
  - odirect-disk-overflow-hydration-buffer
  - parallel-hedged-range-download-hydration
  - stream-ordered-pinned-ring-uploads
  - direct-io-parallel-pread-pinned-staging-loader
  - fastsafetensors-gated-by-memory-headroom
  - cache-postprocessed-weights-across-loads
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-04
    result: "RunPod RTX 5090 EU-RO-1, Qwen3.5-4B warm: weights finished landing at 22.6 s, engine init +
      weights into GPU done at 29.6 s (3.0 s)"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "synthetic GPU harness: event-measured DMA 22.00 GiB/s, peak container memory 358,400,000
      bytes, zero temporary GPU bytes"
lineage:
  origin: "Original to the project's serving projects: podtrain's pt_stream (Claude Code for the
    project team, 2026-10-04) first, then Switchyard's bounded final-tensor streaming (Codex agents,
    2026-10-11). Both use vLLM's custom model-loader registry; neither cites an outside design.
    Switchyard's docs/parallel-weight-loading.md explicitly says it does not implement GPUDirect,
    cuFile or direct HTTPS-to-VRAM."
  credit:
    - Claude Code for the project team (podtrain)
    - Codex agents (Switchyard)
    - vLLM (loader plugin interface)
  confidence: high
  source_urls:
    - https://docs.pytorch.org/docs/stable/notes/cuda
    - https://docs.vllm.ai/en/stable/api/vllm/model_executor/model_loader/
---

## What it does

The normal load path downloads every file, then reads each tensor into CPU memory, then copies it to the GPU.
That reads the weights twice, needs RAM or disk for the whole model, and serializes network and PCIe. Streaming
loaders instead hand the engine each tensor, or each fixed-size chunk, the moment its bytes exist on the host, and
copy it straight into the parameter's final GPU allocation. The download and the H2D copies overlap, and the copy
finishes a moment after the last byte lands.

## How it works

**pt_stream (podtrain, per tensor).** A vLLM loader registered as `pt_stream` through the `vllm.general_plugins`
entry point, so every vLLM process has it. The pod agent writes each safetensors file front to back. The loader
receives the expected file sizes in `PT_STREAM_FILES`, polls each file's size, parses the header once its 8-byte
length and JSON are present, sorts tensors by offset, and yields a tensor as soon as the file has grown past its
end offset. Tensors are `mmap`ed (copy-on-write, aligned to the allocation granularity) rather than read, so the GPU
copy reads straight from the page cache. It takes from whichever file has the next tensor ready. If no new byte
arrives in any unfinished file for 180 s (`STALL_S`) it fails the load instead of hanging. `download_model` is a
no-op because the agent downloads.

**Switchyard bounded final-tensor streaming (per chunk).**

1. At bake, the engine's final parameter representation is exported and a `switchyard-tensor-destinations-v1`
   index is written into the artifact: for every tensor, its final name, dtype, shape, strides, layout and a list
   of ranges (artifact file, source offset, destination offset within the parameter, length). The only supported
   layout is `dense_c`; ranges must cover each tensor exactly without overlap.
2. The receiver runs 16 concurrent downloads of 4 MiB chunks into a 64 MiB RAM tier with up to 4 GiB of O_DIRECT
   disk overflow (see [odirect-disk-overflow-hydration-buffer](<./odirect-disk-overflow-hydration-buffer.md>)).
3. The Python consumer resolves the final CUDA parameter views (checking name, dtype, shape, strides, device and
   contiguity before any copy), reads a ready chunk into one of four aligned pinned slots (20 MiB total), and
   issues `cudaMemcpyAsync` copies from slices of that slot into slices of the parameter's byte view on a side
   stream.
4. A CUDA event is recorded per slot. The consumer polls it, acknowledges the chunk over a private Unix socket only
   after the event completes, and reuses the slot. No device-wide synchronization per chunk.
5. On cancellation, outstanding events settle before pinned buffers are released.

Final serving bypasses HF name mapping, fusion and the post-load transformations the bake already completed, so the
bytes go directly into the tensors vLLM will run.

## Why it fits the hardware and the model

PCIe H2D (22 GiB/s measured here) is far faster than the 100-1,000 MB/s a rented host gets from object storage, so
copies can always keep up with arrivals and the GPU is never the bottleneck. A small pinned ring is enough because
each slot turns over in microseconds. The approach suits dense checkpoints whose final GPU layout equals the file
layout. Quantized, packed or tensor-parallel layouts need a destination index that describes the transformation, or
they fall back to the normal loader.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| podtrain pt_stream | RunPod RTX 5090 EU-RO-1, Qwen3.5-4B, warm compile cache | weights finished landing 22.6 s from create; engine init + weights into GPU ended at 29.6 s (3.0 s) |
| podtrain (before) | 2026-10-04 step table, warm | "Weights into GPU memory" 6 s (0.6B, 0.8B), 9 s (4B) after the download finished |
| Switchyard | synthetic harness, 64 MiB tensor, 1 MiB RAM + 2 MiB disk, 256 KiB chunks, 4 slots | DMA 22.00 GiB/s by CUDA events; peak container memory 358,400,000 bytes; 0 temporary GPU bytes; all backing reclaimed |
| Switchyard CRIU fixture | local RTX 5090, Qwen3.5-0.8B, 1,504,786,720 B in 364 chunks | summed staging 0.482 s, summed GPU DMA 0.058 s inside a 1.230 s load operation |

The 20.57 MiB/s reception rate in the synthetic receipt includes deliberate delays and is not a network figure.

## Tradeoffs and pitfalls

- pt_stream uses file size as its progress signal, which is only correct when the writer fills each file front to
  back (one tar stream per archive shard). With parallel range writers into pre-sized files, size says nothing about
  which bytes exist; Switchyard therefore requires an explicit completion contract per interval.
- Switchyard's path supports dense, unquantized, rank-zero TP=1/PP=1 state only. Noncontiguous layouts are rejected
  explicitly, never flattened silently.
- Artifacts without a final destination index cannot use the path, and the index is bound to the runtime, vLLM
  version and model class; any change means a rebake.
- The mmap view in pt_stream is ordinary host memory backed by page cache; on cgroup-limited pods that page cache
  can count against the limit.
- Correctness is checked in the harness by reading final GPU slices back; production startup performs no extra
  correctness inference, so a destination-index bug would be silent at serve time.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Redirecting…](<https://docs.pytorch.org/docs/stable/notes/cuda>)
- [model_loader - vLLM](<https://docs.vllm.ai/en/stable/api/vllm/model_executor/model_loader/>)

## Related techniques

- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<./odirect-disk-overflow-hydration-buffer.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<../offload-memory/stream-ordered-pinned-ring-uploads.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [Use fastsafetensors only with 2.7x memory headroom](<./fastsafetensors-gated-by-memory-headroom.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)

<!-- END GENERATED REFERENCES -->
