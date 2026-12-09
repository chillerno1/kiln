---
id: tokenizer-build-concurrent-with-load
name: Build tokenizer and grammar tables concurrently with weight loading
category: serving-system
secondary_categories: []
summary: Parse tokenizer.json and build the structured-output token tables on a separate thread at
  process start, while the engine initializes the GPU and loads weights, then join before the HTTP
  listener opens; this removes about one second of serial CPU work from startup.
hardware:
  - any (measured on AMD MI325X and RTX 5090)
hardware_features:
  - spare host CPU cores during weight load
model_features:
  - 248k-token vocabulary (Qwen3.5 / Qwen3.8)
models:
  - Qwen3.8-27B
  - Qwen3.5-9B
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
bottleneck: latency/launch
related:
  - chat-prompt-token-cache
  - direct-io-parallel-pread-pinned-staging-loader
  - overlap-engine-start-with-download
  - fast-readiness-signaling
  - segment-aware-chat-template-tokenization
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "Qwen3.8-27B on an MI325X: launch to listening 4.1-4.4 s -> 2.9 s"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "Qwen3.5-0.8B, RTX 5090, mixed-length 16-request workload: launch to first streamed token
      1.700 s -> 0.909 s (together with removing per-request tokenizer copies)"
lineage:
  origin: "original to these projects; both engines arrived at it independently from their own startup
    timelines (pocket-engine: Claude in the AMD fork session; switchyard: Codex startup profiling)"
  credit:
    - project contributors (pocket-engine AMD fork session, 2026-10-14)
    - Codex (switchyard native engine, 2026-10-11)
    - guidance-ai llguidance / toktrie (the grammar library whose table build is being moved)
  confidence: high
  source_urls:
    - https://github.com/guidance-ai/llguidance
---

## What it does

An inference server needs three things before it can answer: the weights on the GPU, the tokenizer, and (if it
supports structured output) the grammar engine's tables over the vocabulary. The obvious code loads them one after the
other. The weight load is GPU and I/O work; the tokenizer and grammar tables are pure CPU work that depends only on
`tokenizer.json`, the EOS ids and the vocabulary size. Running the CPU part on another thread during the weight load
hides it completely, as long as it finishes first.

For Qwen's 248k-token vocabulary the CPU part is about one second, which is a large share of a 3-4 second warm start.

## How it works

pocket-engine (`src/main.rs`, serve command) spawns a plain OS thread before starting the engine:

```rust
let prep = {
    let model = args.model.clone();
    std::thread::spawn(move || -> Result<_> {
        let tok = ChatTokenizer::load(&model)?;
        let grammars = server::grammars(&tok, &Config::for_model(&model)?)?;
        Ok((tok, grammars))
    })
};
let (tx, info, health, adapters) = engine::spawn(cfg)?;   // GPU init + weight load
let (tok, grammars) = prep.join().expect("tokenizer thread")?;
```

The key change is in `server::grammars`: it used to take the engine's `Info` (only available after the engine was up)
and now takes the model `Config` read straight from disk, because all it needs is `eos` and `vocab`. Inside, it builds
a `toktrie_hf_tokenizers::ByteTokenizer` from the tokenizer JSON, sets EOS tokens, converts to a token environment with
the configured vocab size, and builds an `llguidance::ParserFactory`. The finished factory is passed into `serve()`
instead of being built there.

switchyard's native engine (`crates/switchyard-engine/src/main.rs`) does the same for the tokenizer only: when the
command is `serve`, it spawns a thread that runs `Tokenizer::load` and emits a `tokenizer_loaded` telemetry event, and
joins it before serving. The resulting tokenizer is wrapped once in `Arc` and shared by the HTTP handlers and the
inference owner thread, so request admission no longer copies the vocabulary per request.

## Why it fits the hardware and the model

It needs one idle CPU core during weight load, which every GPU host has. It pays off in proportion to vocabulary size
and grammar machinery: a 248k vocabulary makes the byte-level trie and parser factory expensive (pocket-engine
measured tokenizer 0.2 s, byte tokenizer 0.35 s, parser factory 0.34 s, about 1.06 s in all). It also pays off more
the faster the weight load is. On a 27B that loads in under 3 s from page cache, one serial second is a third of
startup; on a cold download of tens of GB it would be noise.

## Results

| Project | Conditions | Before | After |
|---|---|---|---|
| pocket-engine | Qwen3.8-27B, AMD MI325X, weights in page cache, clean GPU | listening after 4.1-4.4 s | listening after 2.9 s |
| switchyard | Qwen3.5-0.8B BF16, RTX 5090, 16 mixed-length requests, context 128, batch 8, existing driver cache | launch to first streamed token 1.700 s (preliminary) | 0.909 s; final checked binary 0.924 s |

The switchyard number combines two changes (overlapping tokenizer preparation and removing per-request tokenizer
copies), and the doc says the samples are single runs, not a latency distribution. In switchyard's phase telemetry the
tokenizer finished 0.28 s after process entry, overlapping 0.07 s of CUDA init and 0.43 s of weight read.

## Tradeoffs and pitfalls

- The prep thread's error must surface as a startup failure (`join()?`), not a panic hidden in a detached thread.
- The grammar builder cannot depend on anything the engine computes at load (pocket-engine had to change `grammars`
  to take `Config` instead of `Info`). Any value both read must come from the same file, or a GGUF model and a
  directory model may disagree on vocab size.
- When measuring startup, restart on a clean GPU. On the MI325X a server started right after the previous one exited
  waited about 5 s in GPU init while the driver freed the previous process's ~250 GB, against 0.2-0.3 s normally. That
  is outside the engine and swamps the one second this saves.
- Tests that call `serve()` directly must now build the grammar factory themselves (pocket-engine updated three GPU
  tests in `tests/gpu.rs`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [guidance-ai/llguidance](<https://github.com/guidance-ai/llguidance>)

## Related techniques

- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)

<!-- END GENERATED REFERENCES -->
