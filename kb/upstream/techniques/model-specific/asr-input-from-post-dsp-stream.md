---
id: asr-input-from-post-dsp-stream
name: Feed ASR the exact post-DSP playback stream
category: model-specific
secondary_categories:
  - serving-system
summary: In iq-hub's live SDR transcription, a separate 'clean' ASR tap (passband-filtered audio
  levelled by its own AGC, ahead of noise reduction and squelch) transcribed noisy HF speech worse
  than the processed playback audio; feeding Nemotron the same post-filter, post-NR, post-squelch,
  post-AGC samples that enter Opus recovered whole passages the live transcript had dropped.
hardware:
  - RTX 5090 (sm_120)
hardware_features: []
model_features:
  - cache-aware streaming RNN-T ASR with its own feature normalization
  - 16 kHz mono input
models:
  - nemotron-speech-streaming-en-0.6b (Q8_0 GGUF via transcribe.cpp)
bottleneck: quality
related:
  - live-streaming-asr-decoding
projects:
  - project: other:iq-hub
    status: default
    date: 2026-07-30
    result: "96.992 s post-DSP recording replayed as 20 ms 16 kHz frames: 75 revisions, essentially the
      full recording committed, including passages the live (pre-NR tap) transcript omitted"
lineage:
  origin: "Original to the project's iq-hub project: found by the project team and a Codex session
    from a recorded A/B on 2026-07-30, not taken from an outside source."
  credit:
    - the project team
    - Codex (iq-hub session)
  confidence: high
  source_urls: []
---

## What it does

iq-hub is the project's SDR web app: a Rust backend demodulates up to 12 receivers (VFOs) from an SDRplay IQ stream, runs
each through a DSP chain, and sends 48 kHz audio to the browser as Opus. One selected VFO can be transcribed live by
a local sidecar running NVIDIA's `nemotron-speech-streaming-en-0.6b` (Q8_0) on CUDA through transcribe.cpp.

The first design gave the ASR its own tap: the passband-filtered signal before noise reduction, squelch and the
playback AGC, levelled by a second AGC to a fixed RMS target (0.20), quantized to int16 and sent to the model. The
reasoning, written in the code comment, was that smart noise reduction trades weak-speech detail for listening
comfort, so ASR input should not make that trade. The measurement said the opposite for noisy HF SSB speech. The fix
is to feed the ASR exactly the samples the listener hears, taken immediately before Opus encoding.

## How it works

`ReceiverProcessor::process` now returns only `playback`: demodulation, DC blocker, audio filter, spectral noise
reducer (when enabled), squelch, AGC and receiver gain, all as configured for that VFO. `AudioFrame::new` builds
both outputs from the same `samples` slice. The Opus packet comes from those samples, and the ASR PCM is the same
samples decimated 48 kHz to 16 kHz by averaging each group of three, clamped and converted to int16:

```rust
// The ASR tap uses the same post-filter, post-NR, post-squelch,
// post-AGC playback samples that enter Opus.
for window in samples.chunks_exact(3) {
    let sample = (window[0] + window[1] + window[2]) / 3.0;
    let pcm = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
    ...
}
```

The commit deleted `TRANSCRIPTION_TARGET_RMS`, the `transcription_agc` instance, the `transcription_pending`
queue and `level_transcription_sample` (13 insertions, 74 deletions in `src/audio.rs`). Browser master volume and
mute stay out of the path, since the tap is server-side.

## Why it fits the hardware and the model

Two things made the separate tap worse. The model's own front end already normalizes features, so a second stateful
AGC, an int16 round trip and a conversion back to float added nothing but artifacts. And on noisy HF radio, the DSP
chain the operator tunes (NR strength, squelch, filter) is what makes speech intelligible; the unsuppressed signal
gives a streaming ASR more noise to commit to. The lesson is specific to this regime. For clean audio, or a DSP chain
tuned purely for listening comfort at the cost of intelligibility, the earlier reasoning could still hold, so the
choice should be decided by replaying the same recording through both taps.

## Results

| Test | Conditions | Result |
|---|---|---|
| Live transcript (old tap) | VFO 8 on 7.204 MHz, 2026-07-30, live Nemotron stream | missed the opening exchange and the field-strength passage, with gaps through the end |
| Same recording through Whisper | 96.992 s post-DSP, post-Opus WAV, YapYap `large-v3-turbo-q8_0` | 0.84 s GPU inference, 1.11 s end to end; recovered the opening and the field-strength passage and got "MFJ" right (the live stream said "MFK"), but turned "not the greatest" into "not degraded" |
| Same recording through Nemotron | resampled to 16 kHz, fed as 20 ms frames to the live CUDA sidecar | 75 revisions, no errors, essentially the full recording committed, including "MFJ is not the greatest" that Whisper misheard; still dropped "I got it at a ham swap for" and a few words |

Codex's conclusion at the time: the improvement came from the playback DSP before Opus, not from Opus itself, so the
clean implementation taps the samples just before encoding rather than round-tripping through the browser.

## Tradeoffs and pitfalls

- The intuitive choice was wrong. Earlier the same day the agent had moved the ASR tap ahead of all suppression on
  the theory that NR "can absolutely erase weak radio speech". Only the recorded replay showed the processed stream
  was better. Decide ASR input conditioning by replaying one recording through both paths, not by argument.
- Transcription quality now depends on the operator's DSP settings for that VFO. An aggressive squelch or NR setting
  that erases syllables for the listener also erases them for the ASR.
- Before blaming the model for "swallowed" words, rule out the transport: in this session the SDR had dropped zero IQ
  blocks and neither bridge nor sidecar logged skipped frames, which pointed the search at the audio conditioning.
- Other levers still open after this change: Nemotron ran at the balanced right-context `R=6` rather than its
  max-accuracy `R=13`.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Live streaming ASR decoding: cache-aware RNN-T vs throttled re-decode vs rolling Whisper windows](<./live-streaming-asr-decoding.md>)

<!-- END GENERATED REFERENCES -->
