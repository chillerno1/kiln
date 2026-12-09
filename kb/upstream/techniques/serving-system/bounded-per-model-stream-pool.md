---
id: bounded-per-model-stream-pool
name: Bounded per-model stream pool for single-stream inference libraries
category: serving-system
secondary_categories: []
summary: "When an inference library allows only one active stream per loaded model (transcribe.cpp
  rejects a second with 'model busy: a stream is already active on this model'), a shared model
  instance silently starves every other session; the iq-hub transcription sidecar fixed this by
  giving each active WebSocket its own model instance; the planned pool cap was not built, so the
  instance count is bounded only by how many sessions connect."
hardware:
  - RTX 5090 (the project team workstation)
hardware_features: []
model_features:
  - streaming ASR session state held per model instance
models:
  - nemotron-speech-streaming-en-0.6b (Q8_0 GGUF)
  - later Parakeet streaming
bottleneck: other
related:
  - engine-thread-clean-shutdown
  - cuda-context-thread-affinity
  - fixed-batch-window-bounded-queue
projects:
  - project: other:asr (iq-hub SDR live transcription)
    status: default
    date: 2026-07-30
    result: two simultaneous CUDA transcription streams verified live; a second browser tab no longer
      gets MODEL_BUSY; no latency or memory numbers recorded
lineage:
  origin: The one-stream-per-model rule is a deliberate limit of transcribe.cpp by handy-computer
    (ggml ASR runtime with a streaming Rust API), found via Hacker News item 48963879. The
    per-session instance fix is original to the iq-hub Codex session.
  credit:
    - handy-computer (transcribe.cpp)
    - the project team
    - Codex iq-hub session
  confidence: high
  source_urls:
    - https://github.com/handy-computer/transcribe.cpp
    - https://huggingface.co/handy-computer/nemotron-speech-streaming-en-0.6b-gguf
    - https://news.ycombinator.com/item
---

## What it does

Some inference libraries keep streaming state inside the loaded model object, so a model can serve exactly one live
stream. transcribe.cpp is one: a second `session()` on a model that already has an active stream fails with
`model busy: a stream is already active on this model`. A server that loads one model and shares it across clients
turns multi-user use into a lottery: whichever tab connected first owns the stream, and the others get nothing, often
without a visible error.

The fix is to make the number of model instances match the number of concurrent streams, and to decide explicitly
what bounds that number (a pool cap with rejection, or a limit enforced elsewhere).

## How it works

In iq-hub's transcription sidecar (an SDR receiver that transcribes a selected VFO's audio in the browser), the
original `AppState` held one `Model` loaded on CUDA at startup, and each WebSocket called `state.model.session()`.
Commit [revision omitted] changed `AppState` to hold the model path. At startup the sidecar still loads the model once to
validate it and read its name and backend, then drops it. Each WebSocket's worker (`run_model_stream`) loads its own
instance:

```rust
// transcribe.cpp permits only one active stream per Model. Give every
// WebSocket its own model instance so an idle browser tab cannot make
// another listener's selected VFO fail with MODEL_BUSY.
let model = Model::load_with(state.model_path.as_ref(),
    &ModelOptions { backend: Backend::Cuda, gpu_device: 0 })?;
let mut session = model.session()?;
```

The instance lives as long as the socket. A companion commit (33eb32f) made the browser reconnect automatically after
a sidecar or WebSocket interruption while its transcription toggle stays on.

The session's stated plan was "a small bounded pool of independent model streams". What shipped has no count limit in
the sidecar: in practice the number of instances is bounded by the number of browser sessions with transcription on,
and right after the fix the project team asked for a UI where each browser transcribes only one selected VFO at a time (whether
that change landed was not checked for this page). A deployment with many users would need the explicit cap (a semaphore over instances, rejecting or
queueing the next session with a clear error).

## Why it fits the hardware and the model

A 0.6B streaming ASR model in Q8_0 is small enough that a few copies fit easily on a 32 GB RTX 5090, so duplicating
weights per stream is cheaper than serializing streams. For a large model the same constraint would call for a
library with batched multi-stream sessions instead, since one copy per stream would not fit.

## Results

Live verification on 2026-07-30: two simultaneous transcription sockets both acquired CUDA models, and an enabled
browser session returned to "Awaiting speech" automatically after the sidecar was killed and restarted. No per-stream
latency, load time or VRAM per instance was recorded.

## Tradeoffs and pitfalls

- Each stream pays a model load on connect and its own VRAM for weights. Reusing idle instances from a pool would
  remove the per-connect load.
- Without a cap, a burst of connections loads a model per connection until VRAM runs out; the sidecar relies on few
  concurrent listeners.
- The failure mode was silent at the product level: audio kept flowing and the second tab simply never showed text.
  Surface `MODEL_BUSY` (or a pool-full error) to the client.
- An idle tab that keeps its socket open still holds an instance; close sessions when transcription is toggled off.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [handy-computer/transcribe.cpp](<https://github.com/handy-computer/transcribe.cpp>)
- [handy-computer/nemotron-speech-streaming-en-0.6b-gguf](<https://huggingface.co/handy-computer/nemotron-speech-streaming-en-0.6b-gguf>)
- [news.ycombinator.com/item](<https://news.ycombinator.com/item>)

## Related techniques

- [Stop and join the engine thread before main returns](<./engine-thread-clean-shutdown.md>)
- [CUDA context thread affinity: bind per thread or funnel all engine calls through one thread](<./cuda-context-thread-affinity.md>)
- [Fixed short batch window with bounded queue and batch bounds](<../prefill-batching/fixed-batch-window-bounded-queue.md>)

<!-- END GENERATED REFERENCES -->
