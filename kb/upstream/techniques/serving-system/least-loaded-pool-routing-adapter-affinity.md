---
id: least-loaded-pool-routing-adapter-affinity
name: Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a
  priority router queue, 429 Retry-After and queue-depth scale-out
category: serving-system
secondary_categories:
  - prefill-batching
summary: Route each request to the ready node of its base model's pool with the lowest in-flight/cap
  ratio, preferring nodes that recently served its LoRA adapter, cap every node at its engine's
  batch size, queue the overflow in the router with priorities, answer 429 with Retry-After past a
  depth limit, and start more pods when the queue stays non-empty.
hardware:
  - RunPod pods (A40, RTX 4090, A6000)
  - Modal H100/L4/A10 containers
hardware_features: []
model_features:
  - many LoRA adapters sharing one base model
  - loaded on demand
models:
  - Qwen3.8-27B
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - gemma-4 family
bottleneck: other
related:
  - idle-tail-from-request-spacing
  - prefix-affinity-replica-routing
  - on-demand-adapter-loading
  - batched-unmerged-multi-lora
  - drain-forecast-elastic-scaling
  - cross-provider-bridge-serving
  - announced-load-prewarm
  - router-upstream-keepalive
  - shared-gpu-host-multi-endpoint
  - gpu-memory-snapshot-restore
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-08
    result: "Qwen3.8-27B, 96 concurrent batch requests for 7 min: p50 132 s (dogfood v12, one A40) ->
      2.0 s on the capped Modal app, 5.0 s on router-started A40 pods; 11,918 answers, no 429"
  - project: other:bullettrain
    status: default
    date: 2026-10-08
    result: Stopped an uncapped Modal app from running a 96-request burst on 7 H100s ($4.15/h each)
      while pods never scaled
  - project: other:bullettrain
    status: default
    date: 2026-10-05
    result: Per-node cap raised from 8 to 32 sequences after a think=high eval on qwen3.5-4b ran only
      3-4 answers at a time
  - project: other:bullettrain
    status: default
    date: 2026-10-10
    result: "qwen3.5-4b receipt-photo eval, 64 calls 32 in flight: A10 x32 call p50 13.9 s -> H100 x8
      3.97 s (127 tok/s per stream)"
lineage:
  origin: Production LLM gateways route per request across replicas on their own in-flight counts,
    behind an admission queue with priorities and 429/Retry-After, and scale on queue depth;
    docs/serving-concurrency.md names llm-d's endpoint picker, Ray Serve LLM, the SGLang gateway,
    NVIDIA Dynamo and AIBrix. Bullet Train's version (score = in-flight/cap with adapter warmth,
    Modal app as one capped node) is its own.
  credit:
    - llm-d
    - Ray Serve LLM
    - SGLang router/gateway
    - NVIDIA Dynamo
    - AIBrix
    - Claude Code sessions for the project team (design and implementation)
    - the project team
  confidence: medium
  source_urls:
    - https://github.com/ai-dynamo/dynamo
    - https://github.com/llm-d/llm-d
    - https://github.com/vllm-project/aibrix
---

## What it does

Bullet Train serves many customers' LoRA adapters on shared base-model nodes: RunPod pods and one Modal app per base.
Until October 2026 each endpoint was bound to one node. In dogfood v12 that put up to 96 requests on a single RunPod
A40 (p50 132 s, p90 297 s) and 74 on a 4090, while other capacity sat cold or idle. The engine was not slow. Pinned
benchmarks matched published vLLM numbers. The problem was where requests went.

The fix copies what production LLM gateways do. Every request is routed independently across its base model's pool.
Each node has an in-flight cap. Overflow waits in a router-side queue with priorities, a client that would wait too
long gets `429` with `Retry-After`, and a queue that stays non-empty starts more pods.

## How it works

1. **Pools.** A pool is one base model's nodes with one set of engine options: its pods plus its Modal app. Every
   node can serve every adapter, loaded on demand.
2. **Scoring.** A request takes a slot on the ready node with the most room, `score = in_flight / cap`. Ties prefer
   the node that recently served the request's adapter (already loaded), then the endpoint's home node, then spill.
   Pinned nodes take only pinned endpoints. Once a pod is up for a `serve.steady: pod` model, its Modal app leaves
   routing.
3. **Caps.** `serve.max_inflight` per model, defaulting to the engine's `--max-num-seqs`. vLLM nodes run 32 sequences
   (commit [revision omitted]). For the 27B, 64 sequences were capped at 32 in flight, giving half the latency for 10% less
   throughput. A Modal app counts as one node whose cap is its per-container concurrency times
   `modal.max_containers`, since Modal spreads within the app.
4. **Router queue.** When every node is full, the request waits in the pool's FIFO, with `X-Bullet-Priority: batch`
   behind interactive, until a slot frees or a node becomes ready, up to the endpoint's `wait_s`. Past
   `serve.queue.max_per_slot x capacity` the router answers 429 at once with `Retry-After` (the estimated drain time)
   and `X-Bullet-Queue` (position and pool capacity), so clients pace themselves instead of holding hundreds of
   sockets.
5. **Scale-out.** The API publishes per-node in-flight and per-pool queue depth. The keeper starts pods for a pool
   whose queue stayed non-empty for `serve.scale.after_s`, `ceil(queued / pod cap)` of them at once minus those already
   starting, up to `serve.scale.max_nodes` (commit [revision omitted]). Nodes stay up while requests were routed to them within
   their idle tail, so the pool shrinks as the queue drains.
6. **Modal cap.** `modal.max_containers` (27B: 2 at first) is applied live through the app's autoscaler, and the
   router's capacity for the app is concurrency times that, so a burst beyond it queues where pods can absorb it.

Per-request telemetry added at the same time: `usage.wait_s` and `usage.ttft_s`.

## Why it fits the hardware and the model

The routing score uses the router's own in-flight counts, not scraped vLLM metrics, because scraped queue metrics lag
a bursty client. Adapter affinity matters because loading an adapter on demand costs seconds. A node that already
holds it serves the next request immediately, and LoRA throughput on vLLM was 69-90% of base. The per-node cap
should equal the engine's batch size. Above it, requests queue inside vLLM where the router cannot see or move them.
Below it, the GPU idles.

Per-model container shape is the other lever (commit [revision omitted]). An A10's memory bandwidth caps a 4B stream near
60 tok/s however few requests share it, so small vision models moved to H100 at 8 requests per container, which the commit title records as making a
v16-shaped eval 3.5x faster.

## Results

Engine baseline, pinned benchmarks (`tools/bench_throughput.py`, 500-token prompts, 200-token answers, streamed):

| Model | GPU | 1 in flight | 8 | 32 |
|---|---|---|---|---|
| qwen3.5-0.8b | RTX 4090 | 357 tok/s per stream, TTFT 0.43 s | 273, 0.48 s | 171 (3,373 total), 0.71 s |
| qwen3.5-2b | RTX 4090 | | 161, 0.59 s | 110 (2,449 total), 0.70 s |
| qwen3.8-27b FP8 | RTX A6000 | 23.6, 1.35 s | 20.6, 3.3 s | 12.7 (284 total), 8.2 s |

After the change, live, qwen3.8-27b, 96 concurrent batch requests for 7 minutes after 8 concurrent for 4: 11,918
answers, all HTTP 200, no 429. The Modal app, capped at 2 H100s (64 in flight), answered at p50 2.0 s (first token
1.0 s) while the rest queued in the router. The queue started one pod, then another while it was still 29 deep. The
bridge moved steady traffic to them, and the two A40 pods answered at p50 5.0 s (first token 2.4 s). Before: v12's
single A40 at p50 132 s.

Vision container shape ([revision omitted], qwen3.5-4b, 64 receipt-photo calls 32 in flight, about 1,360 tokens in and 380 out,
warm):

| Config | Call p50 | Per-stream decode | Wall |
|---|---|---|---|
| A10, 32 per container | 13.9 s | 34.7 tok/s | 30.4 s |
| A10, 8 per container | 11.2 s | 40.7 tok/s | 25.8 s |
| H100, 8 per container | 3.97 s | 127 tok/s | 9.2 s |

The switchyard evidence file records 3,591 output tok/s for Qwen3.5-2B on a rebuilt H100 app (64 of 64 calls). That
is fleet throughput (7.2 s wall, call p50 3.29 s): the harness did not record how many containers served the burst, so it is not a per-GPU number.

Engine flags tested alongside and rejected (qwen3.5-0.8b, RTX 4090): `--prefix-match-unit 16` cost 10-15% throughput
at 8-32 in flight with no shorter first token. `--stream-interval 10` gave no gain on one node (1,080 vs 1,247 tok/s
at 8, 2,971 vs 3,604 at 32).

## Tradeoffs and pitfalls

- An uncapped Modal app absorbs a burst by scaling out on its own, here to 7 H100s at $4.15/h each, while the pod
  pool never sees queue depth and never scales. Cap the app and make the router queue the excess.
- Scale-out must start several pods at once for a deep queue. One at a time took 6.5 minutes for the bridge pod in the
  same test, after three provisioning attempts failed for capacity.
- About 0.4 s of every short request's first token was spent before the node answered. The router was not the cause
  (0.39-0.40 s through it vs 0.42-0.44 s straight to the pod). RunPod's HTTP proxy was: the node's `/health` took 0.23 s
  through it. Exposing pod TCP ports with your own TLS would remove that.
- Prefix caching on hybrid Qwen3.5 did nothing for these prompts. Their KV blocks (528-544 tokens) were longer than
  the prompts, so `--prefix-match-unit` was tested and dropped for small models. The 27B keeps it because its prefill
  is long.
- The 27B's two-container Modal cap was a price cap. Commit [revision omitted] later moved it to 16 per container on up to 4 H100s,
  under the project's rule of fastest first and GPU cost second.
- Not every model can take the H100 shape: gemma-4-31b stayed on RTX PRO 6000 at 8 per container because it does not
  fit an H100 with LoRA slots (commit [revision omitted]).
- The first version of the router ([revision omitted]) left the Modal app uncapped on the theory that Modal spreads and scales
  within it. The live 96-concurrent test disproved that the same day, and [revision omitted] added the cap.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ai-dynamo/dynamo](<https://github.com/ai-dynamo/dynamo>)
- [llm-d/llm-d](<https://github.com/llm-d/llm-d>)
- [vllm-project/aibrix](<https://github.com/vllm-project/aibrix>)

## Related techniques

- [Short serving idle tail lengthened by observed request spacing](<./idle-tail-from-request-spacing.md>)
- [Data-parallel replicas with prefix-affinity routing](<./prefix-affinity-replica-routing.md>)
- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [Batched unmerged multi-LoRA serving (Punica-style shrink/expand)](<./batched-unmerged-multi-lora.md>)
- [Elastic scaling from drain forecasts and learned output length/capacity](<./drain-forecast-elastic-scaling.md>)
- [Bridge serving: fast-start provider answers first, sustained traffic moves to a cheaper node](<./cross-provider-bridge-serving.md>)
- [Pre-warm capacity from expected-load announcements and queue growth](<./announced-load-prewarm.md>)
- [Long keep-alive on router upstream connections](<./router-upstream-keepalive.md>)
- [Several model endpoints and replicas resident on one GPU allocation](<./shared-gpu-host-multi-endpoint.md>)
- [GPU memory snapshots of a warmed, sleeping vLLM (Modal) with priming and shared per-base apps](<./gpu-memory-snapshot-restore.md>)

<!-- END GENERATED REFERENCES -->
