---
id: duplex-voice-jitter-cushion
name: Duplex voice client adaptive playback cushion and loop breaking
category: serving-system
secondary_categories:
  - sampling
summary: For streamed full-duplex voice output that arrives in 1 s chunks with a few hundred ms of
  jitter, the browser client schedules playback behind a 0.5 s cushion that grows 0.15 s (capped at
  1.2 s) after each mid-reply underrun, and breaks one-word repetition loops by sending force_listen
  for 2 chunks when the last 10 caption words contain at most 2 distinct words.
hardware:
  - RTX 5090 (about 21.5 GB used by MiniCPM-o 4.5)
  - phone browser client (Web Audio)
hardware_features:
  - Web Audio scheduled AudioBufferSourceNode playback
model_features:
  - full-duplex speech model streaming text captions and 24 kHz audio deltas
  - MiniCPM-o internal TTS buffer of 1,000 steps shared by reference clip and reply
models:
  - MiniCPM-o 4.5
bottleneck: latency/launch
related:
  - full-duplex-speech-lm-summed-streams
  - duplex-speech-resumable-engine-request
  - external-llm-tokens-into-duplex-speech-model
  - webrtc-empty-ice-on-tailnet
  - agent-tool-loop-repetition-mitigations
projects:
  - project: other:haru
    status: experimental
    date: 2026-11-14
    result: Choppy playback from 1 s chunks with jitter fixed by the growing cushion; one-word loops
      ('no no no' -> TTS gibberish) broken client-side instead of raising text_repetition_penalty,
      which at 1.12 produced endless run-ons and at 1.2 broke grammar
lineage:
  origin: Independent browser-client buffering and turn-taking experiments with MiniCPM-o.
  credit:
    - OpenBMB (MiniCPM-o, MiniCPM-o-Demo)
    - the project team
    - Claude
  confidence: medium
  source_urls:
    - https://github.com/OpenBMB/MiniCPM-o-Demo
---

## What it does

the browser client for MiniCPM-o 4.5 talks to the model over a WebSocket (`/v1/realtime?mode=audio`): it sends 1 s
chunks of 16 kHz float32 microphone audio up and receives text caption deltas and 24 kHz audio deltas down. Two
client-side problems showed up on a real phone. The audio chunks arrive about 1 s apart with a few hundred ms of
jitter, so playing each chunk as soon as it arrives leaves gaps and the voice sounds choppy. And the model sometimes
gets stuck repeating one word ("no, no, no, ...") until its synthesized voice degrades into gibberish.

The page handles both without touching the server: a small playback cushion that grows only when it proves too
small, and a loop guard that watches the captions and forces the model back into listening.

## How it works

**Playback cushion.** Each received audio delta becomes an `AudioBufferSourceNode` scheduled at a running
`playhead` on the output `AudioContext`. When a chunk arrives and the playhead has fallen behind the clock
(`playhead < now + 0.02`), the queue has run dry. The page then restarts the playhead at `now + cushion`. If the
underrun happened in the middle of a reply (the page was already speaking), the cushion first grows by 0.15 s, up
to 1.2 s:

```js
if (c.playhead < now + 0.02) {
  if (c.playhead > 0 && c.speaking) c.cushion = Math.min(1.2, c.cushion + 0.15);
  c.playhead = now + c.cushion;        // cushion starts at 0.5 s
}
s.start(c.playhead); c.playhead += buf.duration;
```

A first chunk of a new reply after silence pays the cushion once but does not grow it. The cushion is per call, so
a bad network makes the rest of that call smoother at the cost of a little more latency. A `speaking` flag clears
600 ms after the scheduled audio ends.

**Loop guard.** Every text delta is lowercased, split into words with `/[a-z']+/g`, and appended to a 10-word
window. When the window is full and holds at most 2 distinct words, the page sets `forceListen = 2` and clears the
window. The next 2 uplink chunks (2 s) are sent with `force_listen: true`, which the MiniCPM-o duplex server
honours by making the model listen instead of speak, so the loop is cut before the TTS goes bad.

## Why it fits the hardware and the model

The cushion fits any chunked streaming speech output where the chunk period is close to real time: a 1 s chunk
produced in about 1 s leaves no slack, so jitter shows up directly as gaps. Growing on demand keeps the first reply
low-latency on a good link. The loop guard depends on the duplex model exposing a listen/speak control per input
chunk and on captions arriving alongside audio.

## Results

No numeric measurement was recorded; the effect was judged by listening on a phone over Tailscale HTTPS. The
server-side alternatives tried first were worse: raising `text_repetition_penalty` from the default 1.05 to 1.12
stopped loops but penalized periods and common words over a 512-token window, so replies became endless run-ons;
1.2 broke grammar. The page keeps model defaults (it sends `length_penalty: 1.05`) and handles loops itself.

## Tradeoffs and pitfalls

- The cushion adds 0.5-1.2 s of playback latency once it has grown; it never shrinks within a call.
- Repetition penalties are a blunt fix for loops in a speech model: they also suppress punctuation, which is what
  ends sentences.
- MiniCPM-o's TTS buffer is 1,000 steps shared by the reference voice clip and the reply. Reference clips longer
  than about 16-17 s crash long replies ("expanded size of the tensor (1000)"); the app uses a 15 s clip.
- The demo gateway caches presets: restart it (and re-register the worker) after editing a preset.
- The model needs about 21.5 GB on the 5090, so the Haru server must be stopped first.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [OpenBMB/MiniCPM-o-Demo](<https://github.com/OpenBMB/MiniCPM-o-Demo>)

## Related techniques

- [Full-duplex speech LM with summed input streams per frame and a one-step MeanFlow audio-latent head](<../model-specific/full-duplex-speech-lm-summed-streams.md>)
- [Full-duplex speech as one resumable engine request growing one position per frame](<../model-specific/duplex-speech-resumable-engine-request.md>)
- [External LLM token substitution into a duplex speech model's text stream](<../model-specific/external-llm-tokens-into-duplex-speech-model.md>)
- [Empty ICE server list for WebRTC over a tailnet](<./webrtc-empty-ice-on-tailnet.md>)
- [Breaking agent tool-call repetition loops (flat edit schema, repeat reminder, sampling temperature)](<./agent-tool-loop-repetition-mitigations.md>)

<!-- END GENERATED REFERENCES -->
