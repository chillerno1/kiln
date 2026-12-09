---
id: router-upstream-keepalive
name: Long keep-alive on router upstream connections
category: serving-system
secondary_categories: []
summary: Keep the router's pooled HTTP connections to inference nodes alive for 120 s instead of
  httpx's 5 s default, so a call that arrives after a short pause reuses a TCP+TLS connection
  instead of paying about 135 ms to reconnect.
hardware:
  - Modal GPU apps
  - RunPod pods
hardware_features: []
model_features: []
models: []
bottleneck: latency/launch
related:
  - tcp-nodelay-streaming
  - bounded-per-model-stream-pool
  - least-loaded-pool-routing-adapter-affinity
  - idle-tail-from-request-spacing
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-12
    result: Removes the ~135 ms (66 + 70 ms TCP and TLS, measured on the server) added to every call
      more than 5 s after the previous one to a Modal app
lineage:
  origin: Original to Bullet Train serving (Claude Code sessions for the project team), from a latency
    regression seen in the v19 low-load run on 2026-10-12.
  credit:
    - Claude Code for the project team (Bullet Train)
  confidence: high
  source_urls: []
---

## What it does

Bullet Train's API (`bullet/api.py`) is a router: it proxies every inference call to a node, usually a Modal app or a
RunPod pod, over HTTPS. It uses one shared `httpx.AsyncClient`. httpx closes idle pooled connections after 5 s by
default (`keepalive_expiry=5`). At low load, calls often arrive more than 5 s apart, so nearly every call opened a new
TCP connection and a new TLS session to the node.

The fix sets `keepalive_expiry=120` and an explicit `max_keepalive_connections=256` on the client's pool.

## How it works

```python
app.state.http = httpx.AsyncClient(
    timeout=httpx.Timeout(30.0, read=None),
    limits=httpx.Limits(max_connections=1000,
                        max_keepalive_connections=256,
                        keepalive_expiry=120))
```

A reconnect to a Modal app cost 66 ms for TCP plus 70 ms for TLS, measured on the server: about 135 ms per call. With a
120 s expiry, any call within two minutes of the previous one to the same node reuses a warm connection.

## Why it fits the hardware and the model

The cost is network round trips between the router host and a remote GPU provider's edge, which is independent of the
model. It shows up exactly where users notice latency: low-load, interactive calls with think time between them. Under
load the pool stays warm anyway.

## Results

Bullet Train v19, 2026-10-12, low load, base and tuned models alike: every call more than 5 s after the previous one
paid +135 ms (66 ms TCP + 70 ms TLS, measured on the server) before the change. The commit records no after-change
measurement or end-to-end latency distribution; the saving is inferred from removing the reconnect.

## Tradeoffs and pitfalls

- Library defaults are tuned for clients, not for a router in front of a few long-lived upstreams. Check
  `keepalive_expiry` on every pooled HTTP client in a serving path.
- Idle connections hold file descriptors and upstream slots; cap them (`max_keepalive_connections`).
- The upstream (or a provider's edge proxy) can close idle connections sooner than 120 s, in which case the reconnect
  cost comes back; measure first-call latency after long gaps rather than assuming the client setting wins.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [TCP_NODELAY on streaming HTTP connections](<./tcp-nodelay-streaming.md>)
- [Bounded per-model stream pool for single-stream inference libraries](<./bounded-per-model-stream-pool.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)

<!-- END GENERATED REFERENCES -->
