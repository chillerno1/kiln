---
id: tcp-nodelay-streaming
name: TCP_NODELAY on streaming HTTP connections
category: serving-system
secondary_categories: []
summary: Set TCP_NODELAY on every accepted connection so the small SSE writes of a token stream go
  out at once instead of waiting behind Nagle's algorithm and the client's delayed ACK.
hardware:
  - any (measured on a local RTX 5090)
hardware_features:
  - TCP stack (Nagle's algorithm, delayed ACK)
model_features: []
models:
  - Qwen3.5-9B (measured)
  - Qwen3.5 0.8B-9B and Qwen3.8-27B (served by the same listener)
bottleneck: latency/launch
related:
  - incremental-tool-call-streaming
  - router-upstream-keepalive
  - fast-readiness-signaling
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: "single short request on Qwen3.5-9B: first token 43 ms -> 27.8 ms (vLLM 22 ms on the same
      prompt)"
lineage:
  origin: "Standard networking practice: Nagle's algorithm (RFC 896) interacting with delayed ACKs
    (RFC 1122) stalls small writes; interactive servers disable it with TCP_NODELAY. Applied in
    pocket-engine after profiling showed the GPU was idle while the first token waited."
  credit:
    - John Nagle (RFC 896)
    - project contributors (pocket-engine session, 2026-10-13)
  confidence: medium
  source_urls:
    - https://www.rfc-editor.org/rfc/rfc896
---

## What it does

A streaming chat completion sends each token as its own small SSE write: a role chunk first, then one `data:` event
per token, each a few dozen bytes. With Nagle's algorithm on (the default for a TCP socket), the kernel holds a small
segment back while an earlier small segment is still unacknowledged. The client's TCP stack, in turn, delays its ACK
(commonly tens of milliseconds) hoping to piggyback it on a reply. The two together hold the second small write, often
the first real token, until the delayed ACK fires. Setting `TCP_NODELAY` on the socket turns Nagle off, so every write
is sent at once.

In pocket-engine this was worth about 15 ms of time to first token on a short request, a large share of a 43 ms total.

## How it works

The fix is one socket option per accepted connection. axum's `serve` (0.8) does not set it, and the listener it takes
is a plain `tokio::net::TcpListener`. pocket-engine wraps the listener with axum's `ListenerExt::tap_io`, which runs a
callback on every accepted stream:

```rust
let listener =
    axum::serve::ListenerExt::tap_io(tokio::net::TcpListener::bind(bind).await?, |tcp| {
        let _ = tcp.set_nodelay(true);
    });
axum::serve(listener, router)
```

Any server stack has an equivalent: `setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, 1)` on the accepted fd. Python's
asyncio sets it by default on TCP transports (since 3.6), which is likely why the uvicorn-based vLLM server did not
show the stall; Rust and C servers usually have to ask for it. A reverse proxy in front of the engine needs the same
setting on both its client and upstream sockets, or it reintroduces the stall.

## Why it fits the hardware and the model

Nothing here depends on the GPU. It pays off whenever writes are small and latency matters more than packet count,
which describes token streaming exactly. It matters most for short prompts on fast models, where prefill is a few
milliseconds and a 15-40 ms network stall dominates time to first token. For large batched responses or non-streaming
JSON bodies the effect is negligible.

## Results

| Project | Conditions | Before | After |
|---|---|---|---|
| pocket-engine | Qwen3.5-9B, local RTX 5090, single short chat request, client on localhost, 30 fresh requests per run | first token 43 ms | 27.8 ms (vLLM: 22 ms on the same prompt) |

How the cause was found matters as much as the fix. The client-side timeline of one request showed the role-only
chunk at 35.6 ms and the first word ("Hello") at 53.8 ms, then a steady 11 ms between tokens. An nsys trace showed
14-19 ms of GPU work per step with under 1 ms idle. The GPU was done long before the client saw the token, which
pointed at delivery rather than compute. After the fix, response headers arrived in 1.1 ms and the first token at
about 28 ms, so the remaining ~6 ms gap to vLLM was real engine work (prompt-step kernels), which the session then
profiled separately.

## Tradeoffs and pitfalls

- Cost is a few more small packets on the wire. For a token stream this is the point; there is no reason to keep
  Nagle on for an inference API.
- The first A/B said "no change, so it's not Nagle". It was wrong: a leftover server from an earlier run still held
  port 8797, so the test hit the old binary. The session then wrote a launcher that refuses to start when the port
  answers `/health` and redid the measurement. Check that the process you are timing is the one you just built.
- Measure with a client that timestamps individual SSE events (role chunk, first content token, later tokens), not
  only total latency; a delivery stall shows up as a gap between GPU step completion and client receipt.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Congestion Control in IP/TCP Internetworks](<https://www.rfc-editor.org/rfc/rfc896>)

## Related techniques

- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<./incremental-tool-call-streaming.md>)
- [Long keep-alive on router upstream connections](<./router-upstream-keepalive.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)

<!-- END GENERATED REFERENCES -->
