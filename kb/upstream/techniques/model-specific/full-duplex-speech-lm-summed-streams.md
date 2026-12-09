---
id: full-duplex-speech-lm-summed-streams
name: Full-duplex speech LM with summed input streams per frame and a one-step MeanFlow audio-latent head
category: model-specific
secondary_categories:
  - sampling
summary: Haru-4B runs full duplex at 7.5 Hz by summing three embeddings into one LM position per 133
  ms frame (the user's speech latent, the model's previous text token and its previous speech
  latent); the hidden state predicts the next text token through the tied LM head and the next
  64-dim continuous audio latent through a small MLP with one-step MeanFlow sampling, so there is no
  depth or audio transformer and no discrete audio tokens.
hardware:
  - RTX 5090 (sm_120, about 12 GB used)
  - NVIDIA GPUs
  - Apple silicon (MLX)
hardware_features: []
model_features:
  - one LM position per audio frame
  - continuous audio latents (VibeVoice causal codec, 3,200 samples per latent at 24 kHz)
  - text stream with PAD and end-of-padding (EOP) tokens
  - Gated DeltaNet hybrid backbone (Qwen3.5-4B)
  - tied embeddings
  - guidance scale as a network input
models:
  - Haru-4B (Qwen3.5-4B backbone)
bottleneck: latency/launch
related:
  - duplex-speech-resumable-engine-request
  - cuda-graph-streaming-audio-codec
  - external-llm-tokens-into-duplex-speech-model
  - duplex-voice-jitter-cushion
  - webrtc-empty-ice-on-tailnet
projects:
  - project: other:haru
    status: default
    date: 2026-11-13
    result: "Local RTX 5090: about 20 ms of compute per 133 ms frame, approximately 12 GB VRAM."
lineage:
  origin: higurashi-ai's Haru-4B. Haru credits VibeVoice (Microsoft) for the causal acoustic tokenizer
    and next-latent generation at 7.5 Hz, Moshi (Kyutai) as the pioneering full-duplex model, and
    Improved MeanFlow for the one-step head.
  credit:
    - higurashi-ai (fushigu and contributors)
    - Microsoft VibeVoice
    - Kyutai Moshi
    - Improved MeanFlow authors (Lyy-iiis/imeanflow)
    - Qwen team
  confidence: high
  source_urls:
    - https://blog.higurashi.ai/melte/haru4b/
    - https://github.com/Lyy-iiis/imeanflow
    - https://github.com/higurashi-ai/Haru
    - https://github.com/kyutai-labs/moshi
    - https://github.com/microsoft/VibeVoice
    - https://huggingface.co/higurashi-ai/Haru-4B
---

## What it does

Cascaded voice agents (ASR, then LLM, then TTS) take turns: the model cannot listen while it speaks, and every turn
waits for endpointing. Moshi-style duplex models instead run one model at a fixed frame rate that consumes the
user's audio and produces its own audio and text every frame. Haru-4B is a compact design of that kind: one frame is
133 ms (7.5 Hz), and each frame is exactly one position of a Qwen3.5-4B language model. Three streams enter that
position as a sum of embeddings, and two outputs leave it: the next text token and the next audio latent. Listening
and speaking never wait for each other, and per-frame compute is one LM position plus a small MLP.

## How it works

Input per position (`HaruModel.embed_streams`): `x = embed(prev_text_token) + model_audio_proj(scale(prev_model_latent))
+ user_audio_proj(scale(user_latent))`. The audio projectors are small MLPs (Linear 64 -> 2560, RMSNorm, Linear) from
the 64-dim codec latent to the LM's 2,560-dim hidden size; latents are normalized by learned scale and bias. Masks
zero a stream where it does not exist (for example no audio on the card positions).

Outputs from the hidden state at frame t, predicting frame t + 1:

- Text: logits from the tied embedding matrix (`hidden @ embed_tokens.weight.T`). The text stream carries the
  model's words in chunks; frames without text hold PAD, and an EOP token marks the frame before the model starts to
  speak. PAD/EOP decisions are recomputed in fp32 (`logits_fp32`) because they are often closer than bf16 resolves.
  Sampling uses top-k 25, temperature 0.7 and a DRY repetition penalty on the text stream by default.
- Audio: `MeanFlowHead`, a 4-layer MLP (ffn ratio 3) conditioned on the hidden state. It predicts the mean velocity
  `u(z, t, h | c, w)` of the flow from noise (t = 0) to data (t = 1) over an interval h, and sampling is
  `z += h * u` with `num_steps = 1`. The guidance scale `w` (default 1.5, useful range 1-2) is an input of the
  network, so a single forward pass gives a guided latent without a second unconditional pass.

Codec: the causal VibeVoice acoustic tokenizer maps 24 kHz audio to one latent per 3,200 samples and back,
streaming with per-layer left-context state. The model is one frame ahead of the user: `start()` returns model
frame 0, and each `step(user_frame_k)` returns model frame k + 1 (3,200 samples in, 3,200 out).

Prompt (`build_prompt`): the character card as a system turn (text tokens, no audio), then the voice reference as
audio latents on the model's stream (3 s to 3 min of one speaker) with PAD/EOP tokens, then for `speak_first` an
opening grid of PAD, EOP. Positions after the reference carry the speaker's room tone on the model stream and
encoded silence on the user stream.

## Why it fits the hardware and the model

A single LM position per frame makes each frame a decode step of a 4B model, which is memory-bandwidth bound and
cheap on one GPU (about 20 ms on the 5090 including codec work in PyTorch, inside the 133 ms budget). Continuous
latents with a one-step head avoid both a depth transformer over codebooks (Moshi's approach) and multi-step
diffusion per frame. The Gated DeltaNet backbone keeps per-call state fixed-size for linear-attention layers, so a
long call costs little extra memory. The same design runs on Apple silicon through MLX with Metal kernels for the
GDN recurrence and the codec's depthwise convolutions.

## Results

The model card publishes no benchmarks. In a local RTX 5090 test, the PyTorch server used about 12 GB of VRAM and about 20 ms per frame.

## Tradeoffs and pitfalls

- Haru-4B is a pretrained base model: it holds a natural conversation but is weak at facts and does not follow
  instructions like an assistant. Injecting another model's words into its text stream without fine-tuning garbles
  the audio (see [external-llm-tokens-into-duplex-speech-model](<./external-llm-tokens-into-duplex-speech-model.md>)).
- The character card cannot be changed mid-call without re-prefilling card, voice and history, because the
  recurrent state cannot be patched.
- Bluetooth audio adds 100 ms or more; wired headphones and microphone are recommended for latency.
- Browsers only grant microphone access on localhost or HTTPS, hence `tailscale serve --https`.
- Local setup gotchas from the project's run: `run.sh` must `cd` out of `[local path]`, because the `./haru` folder shadows the
  installed package (card_templates.json not found); an empty ICE server list cut WebRTC connect time on the tailnet
  from ~9 s to under 1 s.
- Bf16 is not enough for the PAD-versus-EOP logits; compute those two in fp32.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Haru-4B: A Low-Latency and Multilingual Full-Duplex Continuous Spoken Dialogue Foundation Model](<https://blog.higurashi.ai/melte/haru4b/>)
- [Lyy-iiis/imeanflow](<https://github.com/Lyy-iiis/imeanflow>)
- [higurashi-ai/Haru](<https://github.com/higurashi-ai/Haru>)
- [kyutai-labs/moshi](<https://github.com/kyutai-labs/moshi>)
- [microsoft/VibeVoice](<https://github.com/microsoft/VibeVoice>)
- [higurashi-ai/Haru-4B](<https://huggingface.co/higurashi-ai/Haru-4B>)

## Related techniques

- [Full-duplex speech as one resumable engine request growing one position per frame](<./duplex-speech-resumable-engine-request.md>)
- [Streaming audio codec as Triton kernels replayed from CUDA graphs](<./cuda-graph-streaming-audio-codec.md>)
- [External LLM token substitution into a duplex speech model's text stream](<./external-llm-tokens-into-duplex-speech-model.md>)
- [Duplex voice client adaptive playback cushion and loop breaking](<../serving-system/duplex-voice-jitter-cushion.md>)
- [Empty ICE server list for WebRTC over a tailnet](<../serving-system/webrtc-empty-ice-on-tailnet.md>)

<!-- END GENERATED REFERENCES -->
