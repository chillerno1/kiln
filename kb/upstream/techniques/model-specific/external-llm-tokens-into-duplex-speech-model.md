---
id: external-llm-tokens-into-duplex-speech-model
name: External LLM token substitution into a duplex speech model's text stream
category: model-specific
secondary_categories:
  - speculative
  - sampling
summary: "A 'brain' tandem for Haru-4B: VAD + Whisper transcribe the caller, an external chat model
  (local Qwen3.8-27B AWQ via vLLM, or Claude) writes a short reply, and its tokens replace Haru's
  sampled word tokens while Haru's own PAD/EOP timing tokens stay, so Haru keeps its pacing and
  voice; without fine-tuning Haru's audio followed the injected text poorly (text/audio agreement
  ~0.8 vs 0.91-0.96, ~50-70% of injected words spoken), so it was made opt-in."
hardware:
  - RTX 5090 (Haru)
  - 2x RTX 3090 on the test machine (Qwen3.8-27B AWQ over an SSH tunnel)
hardware_features: []
model_features:
  - text stream drives the audio stream (inner monologue)
  - PAD and end-of-padding (EOP) turn-taking tokens
  - shared tokenizer with the Qwen3.5 backbone
  - Gated DeltaNet recurrent state
models:
  - Haru-4B (Qwen3.5-4B backbone)
  - Qwen3.8-27B AWQ (twin-turbo-709-awq)
  - Claude via Anthropic SDK
  - Gemma 4 E4B (local fallback)
bottleneck: quality
related:
  - full-duplex-speech-lm-summed-streams
  - duplex-speech-resumable-engine-request
  - duplex-voice-jitter-cushion
  - live-streaming-asr-decoding
projects:
  - project: other:haru
    status: rejected
    date: 2026-11-14
    result: text/audio agreement 0.91-0.96 for Haru alone vs ~0.8 with injected text; about half of the
      chat model's words spoken; kept only as opt-in (?brain=1)
lineage:
  origin: Independent token-substitution prototype based on the oracle-injection idea published in
    Sakana AI's KAME, with Moshi and Haru as related designs.
  credit:
    - Sakana AI (KAME)
    - Kyutai (Moshi, Unmute)
    - project contributors (Haru brain prototype)
    - higurashi-ai (Haru-4B)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2510.02327
    - https://arxiv.org/abs/2605.20755
    - https://arxiv.org/abs/2606.07547
    - https://arxiv.org/abs/2609.19334
    - https://github.com/SakanaAI/kame
    - https://github.com/SakanaAI/kame_finetune
    - https://github.com/hyzhang24/DuplexSLA
    - https://kyutai.org/2025/05/22/unmute.html
    - https://sakana.ai/kame-icassp-2026/
---

## What it does

Haru-4B is a full-duplex speech model with a natural sense of timing but a 4B base model's knowledge: it is terse
and weak at facts. Its architecture suggested a cheap way to borrow a bigger model's words. Each 133 ms frame Haru
samples one text token (a word piece, PAD for "no new text", or EOP on the frame before it starts speaking), and its
audio head voices the text it has written. If the word tokens Haru samples are swapped for tokens from an external
LLM's reply, while PAD and EOP stay Haru's own, Haru should speak the external words with its own timing, pauses,
backchannels and voice reference. The prototype did run end to end, but Haru's audio did not reliably follow text it
had not written itself, so the feature stayed opt-in.

## How it works

Per conversation (`brain.py`):

1. Listening. Every user frame goes through an energy VAD (`vad_threshold` RMS 0.012). After `endpoint_seconds`
   (0.45 s) of silence the caller's turn is transcribed with `openai/whisper-large-v3-turbo`.
2. Asking. The transcript and history go to an OpenAI-compatible chat endpoint (vLLM serving Qwen3.8-27B AWQ on
   the test machine's 127.0.0.1:18020, tunnelled to 127.0.0.1:18021 on the workstation), or to Claude through the Anthropic SDK
   (`--brain-provider anthropic`, effort low). The system instruction asks for one to three short, casual spoken
   sentences, at most about 40 words, with no lists, markdown, emoji, stage directions or quotes. `max_tokens` 120.
3. Queueing. The reply streams in, is tokenized word by word with Haru's own tokenizer, and is pushed into a queue.
4. Substituting (`BrainController`, called from `DuplexSession._emit` on the model thread). In the original "firm"
   style, `before_sample` holds Haru silent (all logits except PAD set to -inf) for up to `hold_seconds` (3.0 s)
   while waiting for the first words, and during a `drain_seconds` (3.0 s) window after the reply; `after_sample`
   replaces any sampled non-silent token with the next queued token, keeps Haru's EOP, and forces an EOP if Haru
   has written PADs for `3 + 1.5 * chunk_words` frames with words still queued. In the default "gentle" style
   (from `[revision omitted]`), it never forces silence or speech: it swaps words only in text chunks that Haru starts by
   itself while a reply is queued.
5. Barge-in. Caller speech over Haru for `barge_in_seconds` (0.8 s) drops the queue and cancels the chat stream.
   While Haru speaks, caller audio counts only if louder than `echo_ratio` (0.4x) of Haru's output level.

## Why it fits the hardware and the model

Haru's text stream is a real channel of the model: its hidden state at frame t predicts the next text token and the
next audio latent, and the sampled token is fed back at frame t+1. So substitution needs no change to weights or
kernels, only a hook between sampling and the next frame's embedding. The chat model runs on a separate machine
(Qwen 27B on the test machine) or an API, so Haru keeps its 5090 budget. The approach breaks because Haru was never trained to
voice text it did not choose: the audio head is conditioned on the hidden state, and an injected token the model
found unlikely leaves the audio drifting toward what the model itself would have said.

## Results

Measured by Claude on recorded test calls (stereo WAV, caller left and Haru right, plus a JSON log of per-frame
text, brain mode, transcripts and replies; scoring: ASR on Haru's channel compared with the reply words by difflib):

| Setup | Result |
|---|---|
| Haru alone | text/audio agreement 0.91-0.96 |
| Haru + brain ("firm") | agreement about 0.8; about 50-70% of injected words actually spoken |
| Haru + brain ("gentle") | helps a little; audio still garbled in places ("Testa maya models") |

A test showed a substantial mismatch between the supplied text and speech output. The experiment remained opt-in.

## Tradeoffs and pitfalls

- Latency: Haru starts answering before the chat model replies (0.5-1.5 s for the first tokens), so the firm style
  had to hold it silent and the gentle style lets Haru's own words leak before the swap.
- The card cannot be patched mid-call with retrieved facts: Haru's Gated DeltaNet state cannot be edited in place,
  so changing the system card requires re-prefilling card, voice reference and the conversation so far.
- History poisoning: the first version stored what Haru actually said in the chat history; those fragments taught
  the chat model to answer in ever shorter fragments ("You", "And"). Store the chat model's replies as written,
  marked "(interrupted)" when cut off (`ab9fed9`).
- Speakerphone echo: Haru's own voice picked up by the caller's mic counted as barge-in and dropped replies. Gate
  caller speech by a ratio to Haru's output level and require 0.8 s of it.
- Parentheticals such as "(laughs)" were voiced literally; strip them, and give Haru its voice back at once on an
  empty reply.
- Forcing silence or speech ("firm") hurt naturalness more than it helped coverage.
- The working version of this idea needs training: Sakana's KAME fine-tunes Moshi on an oracle text stream
  (synthesized-speech MT-Bench 2.05 -> 6.43 with GPT-4.1 at Moshi's latency). Haru has no released training code,
  and KAME itself keeps Moshi's fixed voice and uses cloud ASR and LLM by default, so it was not adopted either.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [KAME: Tandem Architecture for Enhancing Knowledge in Real-Time Speech-to-Speech Conversational AI](<https://arxiv.org/abs/2510.02327>)
- [DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action](<https://arxiv.org/abs/2605.20755>)
- [Liberating LLM Capabilities in Full-Duplex Speech Models](<https://arxiv.org/abs/2606.07547>)
- [A frontend-backend architecture for tool calls in full-duplex speech models](<https://arxiv.org/abs/2609.19334>)
- [SakanaAI/kame](<https://github.com/SakanaAI/kame>)
- [SakanaAI/kame_finetune](<https://github.com/SakanaAI/kame_finetune>)
- [hyzhang24/DuplexSLA](<https://github.com/hyzhang24/DuplexSLA>)
- [kyutai.org/2025/05/22/unmute.html](<https://kyutai.org/2025/05/22/unmute.html>)
- [Sakana AI](<https://sakana.ai/kame-icassp-2026/>)

## Related techniques

- [Full-duplex speech LM with summed input streams per frame and a one-step MeanFlow audio-latent head](<./full-duplex-speech-lm-summed-streams.md>)
- [Full-duplex speech as one resumable engine request growing one position per frame](<./duplex-speech-resumable-engine-request.md>)
- [Duplex voice client adaptive playback cushion and loop breaking](<../serving-system/duplex-voice-jitter-cushion.md>)
- [Live streaming ASR decoding: cache-aware RNN-T vs throttled re-decode vs rolling Whisper windows](<./live-streaming-asr-decoding.md>)

<!-- END GENERATED REFERENCES -->
