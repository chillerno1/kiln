---
id: live-streaming-asr-decoding
name: "Live streaming ASR decoding: cache-aware RNN-T vs throttled re-decode vs rolling Whisper windows"
category: model-specific
secondary_categories:
  - serving-system
summary: For live transcription, a cache-aware streaming RNN-T (multitalker Parakeet streaming 0.6B
  at right context 13) that commits text incrementally gave first text in about 1.15 s with 498 MiB
  VRAM; models that re-decode a growing hypothesis need a throttled cadence, and rolling Whisper
  windows need timestamp-based reconciliation and still showed text only after about 10 s.
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - CUDA via ggml (transcribe.cpp)
model_features:
  - cache-aware streaming encoder with configurable right context
  - RNN-T incremental commits
  - Moonshine full re-decode of the partial hypothesis
  - Whisper 30 s windows with segment timestamps
models:
  - multitalker-parakeet-streaming-0.6b-v1 Q8_0
  - nemotron-speech-streaming-en-0.6b Q8_0
  - moonshine-streaming-medium Q8_0
  - whisper-large-v3-turbo Q8_0
bottleneck: latency/launch
related:
  - asr-input-from-post-dsp-stream
  - cuda-graph-streaming-audio-codec
projects:
  - project: other:asr (iq-hub SDR live transcription)
    status: default
    date: 2026-07-30
    result: "Parakeet streaming: 238x real time offline (297 ms for 70.6 s), first text ~1.15 s vs ~10 s
      for rolling Whisper, 498 MiB vs ~1.6 GiB VRAM; Whisper and hybrid paths reverted as too
      complex"
  - project: other:asr (iq-hub SDR live transcription)
    status: superseded
    date: 2026-07-30
    result: Moonshine streaming medium Q8_0 at 960 ms cadence stayed real time (at 240 ms it overflowed
      a 2.56 s queue at 32.4 s); ~104 words vs Nemotron's 45 on the 70.6 s sample, but stalled near
      the end; replaced by Parakeet streaming
  - project: other:asr (iq-hub SDR live transcription)
    status: reverted
    date: 2026-07-30
    result: "rolling Whisper large-v3-turbo Q8_0 and the Parakeet + Whisper hybrid: best weak-speech
      recall, ~1.3 GiB VRAM, ~10 s first text; the project team reverted both as 'too complex'"
lineage:
  origin: transcribe.cpp by handy-computer (CJ Pais), a ggml speech-to-text runtime with a native
    streaming Rust API, plus NVIDIA's cache-aware streaming models; the rolling-window and hybrid
    reconcilers were written for iq-hub in a Codex session.
  credit:
    - handy-computer / CJ Pais (transcribe.cpp and the GGUF conversions)
    - NVIDIA (Parakeet and Nemotron streaming models)
    - OpenAI (Whisper)
    - Codex session for the project team (iq-hub integration)
  confidence: high
  source_urls:
    - https://github.com/handy-computer/transcribe.cpp
    - https://huggingface.co/handy-computer/moonshine-streaming-medium-gguf
    - https://huggingface.co/handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf
    - https://huggingface.co/handy-computer/nemotron-speech-streaming-en-0.6b-gguf
    - https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf
    - https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
    - https://news.ycombinator.com/item
---

## What it does

iq-hub is the project's SDR receiver app; its transcription sidecar turns demodulated radio audio into live text in the
browser. Speech models differ in how they produce text over a growing stream, and that choice decides latency,
GPU cost and how much reconciliation code the server needs. Four designs were tried on the same RTX 5090 and the
same recorded radio samples:

| design | model | how text grows | outcome |
|---|---|---|---|
| cache-aware streaming RNN-T | multitalker Parakeet streaming 0.6B Q8_0, right context 13 | encoder caches state; each 20 ms frame can commit new tokens | default since [revision omitted] |
| cache-aware streaming, lower lookahead | Nemotron Speech Streaming EN 0.6B Q8_0, right context 6 then 13 | same | replaced: stopped emitting text mid-stream on radio audio |
| re-decode growing hypothesis | Moonshine streaming medium Q8_0 | every partial re-decodes the transcript from BOS | needs throttling ([revision omitted]); stalled near the end |
| rolling batch windows | Whisper large-v3-turbo Q8_0 | 30 s window decoded every 5 s, timestamps reconcile | best weak-speech recall, ~10 s first text; reverted |
| hybrid | Parakeet previews + Whisper authority | Whisper replaces the stable prefix, Parakeet supplies the live tail | reverted by the project team: "too complex" |

## How it works

**Cache-aware streaming (the default).** The sidecar (one model loaded per sidecar process, listening on 127.0.0.1:8791; the equivalent offline test is `transcribe-cli --stream-chunk-ms 20 --stream-att-right 13`) feeds 16 kHz PCM in 20 ms frames into transcribe.cpp's
Parakeet stream extension (`ParakeetStreamOptions { att_context_right }`). The encoder attends to a fixed amount of
future audio (right context) and caches its past, so each frame costs a fixed small amount of work and the RNN-T
decoder emits committed tokens incrementally. No window bookkeeping is needed. Right context is the
latency/accuracy knob: the server accepts 0, 1, 6 or 13 and defaults to 13 (1.12 s lookahead, the
maximum-accuracy setting). For Nemotron, NVIDIA's card gives average WER 7.07% at R = 6 (the 560 ms operating
point: 480 ms right lookahead with a 560 ms first-chunk delay) and 6.93% at R = 13. Noisy, band-limited radio
speech was the reason to take the slower, more accurate setting.

**Throttled re-decode (Moonshine).** Moonshine's streaming mode re-decodes the whole growing transcript from BOS
for every partial update, so its cost per update grows with stream length. At its default 240 ms cadence it fell
behind real time and overflowed the sidecar's input queue (`AUDIO_QUEUE_FRAMES = 128` frames of 20 ms = 2.56 s)
after 32.4 s. Commit [revision omitted] sets `min_decode_interval_ms = 960`, the cadence transcribe.cpp's docs recommend; the
final decode is unchanged.

**Rolling Whisper windows.** `whisper_rolling.rs` keeps up to 30 s of audio (`MODEL_CONTEXT_MS`), decodes the
first time at 10 s (`FIRST_DECODE_MS`) and then every 5 s (`HOP_MS`) with segment timestamps,
`condition_on_prev_tokens` and temperature 0. Segment times are shifted to stream time. Once 30 s of input exists,
a segment is committed only if it ends before `now - 5 s` (`AUTHORITATIVE_HOLDBACK_MS`), ends after the committed
boundary, and starts within 500 ms (`SEGMENT_BOUNDARY_TOLERANCE_MS`) of that boundary; a revised segment that
straddles already-committed audio is not committed again, which stops duplicated words. Uncommitted segments
become tentative text, with a seam guard (`without_repeated_prefix`) that drops the longest normalized word
overlap of 2 to 80 words between the committed tail and the tentative head.

**Hybrid.** `hybrid.rs` shows Parakeet's text as tentative until Whisper's hypothesis is mature, then lets Whisper
own history up to its horizon and appends only the Parakeet tokens ending after `horizon - 250 ms`
(`SEAM_LOOKBACK_MS`), again with seam de-duplication. the tested revision delayed Whisper's authority until a full 30 s
context existed, because immature short-window Whisper text was worse than Parakeet's.

## Why it fits the hardware and the model

All four models are small (0.6B class) and run far faster than real time on an RTX 5090, so raw throughput never
decided anything: Parakeet ran a 70.6 s file offline in 297 ms and Whisper in 0.56 s. What decides live behaviour is
the model's streaming contract. A cache-aware encoder does constant work per frame and gives low, stable latency. A
re-decode model does work that grows with the transcript and needs a cadence cap. A batch model like Whisper only
sees fixed windows, so the server must decide what is final, and its first text waits for the first window.

## Results

All on the test RTX 5090 workstation, recorded radio samples (70.6 s and 97 s files), 2026-07-30.

| measurement | Parakeet streaming 0.6B | Whisper large-v3-turbo | others |
|---|---|---|---|
| offline speed, 70.6 s file | 238x real time (297 ms) | 218x | |
| offline speed, 97 s file | 183x | 161x | |
| first text, live replay | ~1.15 s (R = 13) | ~10 s (first window) | |
| VRAM per sidecar | 498 MiB | ~1.6 GiB (single model), ~1.3 GiB (rolling runtime) | Moonshine Q8 ~169 MB loaded, 282 MB file |
| weak speech | dropped a clear sentence Whisper kept; offline run stopped around 49 s on one weak sample | kept weak speech the streaming models dropped | Nemotron: no text after ~19 s of the 70.6 s file in a continuous stream |
| words on the 70.6 s sample | | | Moonshine at 960 ms: ~104 words vs Nemotron's 45 |

Moonshine Q8_0 has the same published WER as F16 (2.16%).

## Tradeoffs and pitfalls

- Re-decode streaming models need a cadence cap sized to the longest stream, not to the first seconds: Moonshine
  at 240 ms ran fine for 30 s and then overflowed a 2.56 s queue at 32.4 s.
- Moonshine at 960 ms still logged "generation budget reached" repeatedly and its hypothesis stopped growing near
  the end of the sample.
- Streaming models can go silent mid-stream on noisy audio (Nemotron after ~19 s). Before blaming the model, check
  the audio path: the same session traced "swallowed" speech to the radio's post-DSP gate and the commit policy as
  candidate causes, and raised right context from 6 to 13.
- Rolling windows duplicate words at seams unless commits use segment timestamps with a tolerance and the
  tentative text drops overlap with the committed tail.
- Whisper reconciliation is accurate on weak speech but its first text waits for the first decode (10 s), and the
  two-model hybrid doubled VRAM and code paths; the project team reverted to Parakeet alone in [revision omitted].

<!-- BEGIN GENERATED REFERENCES -->

## References

- [handy-computer/transcribe.cpp](<https://github.com/handy-computer/transcribe.cpp>)
- [handy-computer/moonshine-streaming-medium-gguf](<https://huggingface.co/handy-computer/moonshine-streaming-medium-gguf>)
- [handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf](<https://huggingface.co/handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf>)
- [handy-computer/nemotron-speech-streaming-en-0.6b-gguf](<https://huggingface.co/handy-computer/nemotron-speech-streaming-en-0.6b-gguf>)
- [handy-computer/whisper-large-v3-turbo-gguf](<https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf>)
- [nvidia/nemotron-speech-streaming-en-0.6b](<https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b>)
- [news.ycombinator.com/item](<https://news.ycombinator.com/item>)

## Related techniques

- [Feed ASR the exact post-DSP playback stream](<./asr-input-from-post-dsp-stream.md>)
- [Streaming audio codec as Triton kernels replayed from CUDA graphs](<./cuda-graph-streaming-audio-codec.md>)

<!-- END GENERATED REFERENCES -->
