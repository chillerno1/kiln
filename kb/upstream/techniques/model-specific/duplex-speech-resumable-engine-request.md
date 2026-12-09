---
id: duplex-speech-resumable-engine-request
name: Full-duplex speech as one resumable engine request growing one position per frame
category: model-specific
secondary_categories:
  - serving-system
  - prefill-batching
summary: "Haru's vLLM-Omni plugin serves each full-duplex conversation as a single long-lived engine
  request whose prompt grows by one position per 133 ms frame, so the language model gets vLLM's
  paged KV, Gated DeltaNet state and CUDA graphs for free, while the audio work runs in model-runner
  hooks of the same step: the user frame is encoded before the forward pass and the MeanFlow head
  plus codec decoder run right after sampling."
hardware:
  - NVIDIA GPUs under vLLM 0.32/0.33
hardware_features:
  - CUDA graphs
  - paged attention KV cache
model_features:
  - one LM position per audio frame
  - summed input embeddings instead of token ids
  - Gated DeltaNet recurrent state
  - PAD/EOP text-stream tokens
  - tied embeddings
models:
  - Haru-4B (Qwen3.5-4B backbone)
bottleneck: latency/launch
related:
  - full-duplex-speech-lm-summed-streams
  - cuda-graph-streaming-audio-codec
  - external-llm-tokens-into-duplex-speech-model
  - duplex-voice-jitter-cushion
projects:
  - project: other:haru
    status: opt-in
    date: 2026-11-13
    result: unmeasured locally; upstream tested 2 concurrent conversations x 16 frames on an RTX 4090
      (vLLM 0.32.0 / vLLM-Omni 0.32.0)
lineage:
  origin: higurashi-ai's haru_vllm plugin, built on vLLM-Omni's realtime full-duplex framework and
    model-runner hooks.
  credit:
    - higurashi-ai
    - vLLM-Omni contributors
    - vLLM project
  confidence: high
  source_urls:
    - https://github.com/higurashi-ai/Haru
    - https://github.com/vllm-project/vllm
    - https://github.com/vllm-project/vllm-omni
---

## What it does

A full-duplex speech model runs forever at a fixed cadence: every 133 ms it consumes one frame of user audio and
emits one frame of its own audio and text. Serving many such calls on one GPU with a general LLM engine is awkward,
because engines think in prompts and completions, and each frame needs audio encoding before the LM step and audio
decoding after it. haru_vllm maps the whole call onto one engine request. The prompt (character card plus voice
reference) is prefilled once, and each new frame is one more prompt position scheduled to the same request. The LM
step for all live calls is one batched vLLM forward with paged KV, GDN state and CUDA graphs, and the audio stages
run inside that same step through vLLM-Omni's model-runner hooks, so a frame's audio leaves in the step that made it.

## How it works

Request shape. `session.update` opens a conversation with the card (`instructions`) and the voice (`ref_audio`).
The first `input_audio_buffer.append` starts the request: the prompt runs and model frame 0 comes back (its audio is
discarded; the client sends silence). Each later appended frame `k` (3,200 f32 samples at 24 kHz) is answered by
model frame `k + 1`: one `response.output_audio.delta` (PCM16, 3,200 samples) and, when the frame has text, a
transcript delta. Session options (`guidance_scale` 1.5, `top_k` 25, `temperature` 0.7, `eop_bias`, `speak_first`,
`dry`, `seed`) are fixed at creation.

Hooks (`model.py`, `HaruForConditionalGeneration(Qwen3_5ForCausalLM)`; state in `runtime.py`, `HaruRuntime`):

- `preprocess_batch` starts a step; `preprocess` calls `add_row` for each scheduled request. Prompt ids are
  placeholders (`skip_tokenizer_init: true`); the real input is embeddings. During the prompt, `add_row` returns
  the precomputed prompt embeddings slice `[computed, computed + span)`. For a live frame (span must be exactly 1)
  it base64-decodes the frame, runs the conversation's codec encoder, samples the user latent, and returns
  `embed_streams(previous text token, previous model latent, user latent)`: the token embedding plus two projected,
  scaled latents, summed.
- `compute_logits` -> `adjust_logits` keeps the step's hidden states and applies each conversation's text rules: the
  DRY repetition penalty, an optional EOP bias, a "force text" ban on PAD/EOP/EOS for `speak_first`, and a recompute
  of the PAD and EOP logits in fp32 from `hidden @ lm_head[stream_ids].T`, because the PAD-versus-EOP decision is
  often closer than bf16 resolves.
- `consume_sampled_token_ids_cpu_override` records the sampled tokens.
- `post_sample_multimodal_outputs` -> `finish_step` batches the MeanFlow head over all active rows (per-conversation
  noise from each conversation's own generator and per-conversation guidance), then runs each conversation's codec
  decoder on its latent, stores the new token and latent for the next frame's embedding, and returns the PCM chunks.
- `on_requests_finished` releases a conversation's codec stream and state.

Scheduler settings in `deploy/haru.yaml`: `max_num_seqs: 2` and `duplex_session.max_sessions: 2` by default,
`max_model_len: 32768` (60 minutes at 7.5 frames per second plus the prompt), 8 GiB of KV cache,
`enable_prefix_caching: false`, `async_scheduling: false` so all waiting frames land in the same step,
`max_num_batched_tokens: 2048`, `max_tokens: 1`, and 8 silent warm-up frames before clients are admitted.
`HaruRuntime.warm_up` runs every audio code path once so the first call has no compile delay.

## Why it fits the hardware and the model

Each frame is exactly one LM position, which is the same shape as a decode step, so a duplex call is
indistinguishable from a long decode to the scheduler and batches with other calls naturally. Haru's backbone is a
Gated DeltaNet hybrid, whose recurrent state vLLM already manages per request. The audio stages are per-conversation
and small; running them in the step hooks avoids a second process or queue between LM and codec, and the codec
itself runs as graph-replayed Triton kernels.

## Results

No numbers were recorded on the project's machines; the local app uses the PyTorch `haru.server` on the RTX 5090 (about
20 ms per 133 ms frame, ~12 GB). Upstream reports (the tested revision) that vLLM 0.32.0 / vLLM-Omni 0.32.0 served
2 conversations x 16 frames on an RTX 4090 with both the Triton and PyTorch codec backends. The README also lists
vLLM 0.33.0 with vLLM-Omni main at `04e03a4` as working.

## Tradeoffs and pitfalls

- A conversation cannot be recomputed. If vLLM preempts and reschedules a request, its codec state and generator are
  gone; `add_row` raises "lost its state; it cannot be recomputed" or "rescheduled out of order". Size
  `max_num_seqs` and the KV cache so preemption never happens.
- Prefix caching must stay off: prompt ids are placeholders, so identical ids do not mean identical inputs.
- Async scheduling is off on purpose; with it, frames from different calls could straddle steps and add a frame of
  latency.
- The PAD/EOP logits need fp32. bf16 logits flip the speak/stay-silent decision on close calls.
- The plugin depends on vLLM-Omni model-runner hooks that may change between versions; nothing in vLLM-Omni is
  patched, so a version bump can break it silently.
- A frame must be exactly 3,200 samples; anything else is rejected.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [higurashi-ai/Haru](<https://github.com/higurashi-ai/Haru>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm>)
- [vllm-project/vllm-omni](<https://github.com/vllm-project/vllm-omni>)

## Related techniques

- [Full-duplex speech LM with summed input streams per frame and a one-step MeanFlow audio-latent head](<./full-duplex-speech-lm-summed-streams.md>)
- [Streaming audio codec as Triton kernels replayed from CUDA graphs](<./cuda-graph-streaming-audio-codec.md>)
- [External LLM token substitution into a duplex speech model's text stream](<./external-llm-tokens-into-duplex-speech-model.md>)
- [Duplex voice client adaptive playback cushion and loop breaking](<../serving-system/duplex-voice-jitter-cushion.md>)

<!-- END GENERATED REFERENCES -->
