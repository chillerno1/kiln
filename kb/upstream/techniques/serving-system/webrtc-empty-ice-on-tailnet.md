---
id: webrtc-empty-ice-on-tailnet
name: Empty ICE server list for WebRTC over a tailnet
category: serving-system
secondary_categories:
  - hardware-os
summary: When the browser and the voice server already reach each other directly over Tailscale,
  configure WebRTC with no STUN or TURN servers, so non-trickle ICE gathering finishes from host
  candidates at once instead of waiting on STUN queries; call connect time fell from 9.4 s to under
  1 s.
hardware:
  - phone browser + workstation (RTX 5090) on one Tailscale network
hardware_features:
  - WebRTC ICE candidate gathering (aiortc server, browser client)
model_features:
  - full-duplex speech model streamed over WebRTC
models:
  - Haru-4B (Qwen3.5-4B backbone)
bottleneck: latency/launch
related:
  - duplex-voice-jitter-cushion
  - fast-readiness-signaling
projects:
  - project: other:haru
    status: default
    date: 2026-11-13
    result: "headless Chrome end-to-end call over the tailnet: live after 9.4 s -> 0.8 s (0.3 s on a
      repeat)"
lineage:
  origin: Independent WebRTC connection-latency measurements with Haru; the underlying direct-routing
    technique applies to peers with a shared routable network.
  credit:
    - project contributors (Haru mobile app session)
    - higurashi-ai (Haru server and --ice-servers option)
    - aiortc (Python WebRTC stack)
  confidence: high
  source_urls:
    - https://github.com/higurashi-ai/Haru
---

## What it does

WebRTC peers find a path to each other with ICE: each side gathers candidate addresses (host addresses on its own
interfaces, server-reflexive addresses learned from STUN servers, relayed addresses from TURN) and exchanges them in
the SDP. Haru's server and the browser client both do non-trickle ICE: the browser waits for gathering to finish (or
3 s) before posting its offer, and the aiortc server gathers before it answers. With public STUN servers configured,
gathering waits on STUN round trips and their timeouts. On a Tailscale network that work is wasted: both ends already
have a directly routable tailnet address, which is a host candidate. An empty ICE server list makes gathering return
host candidates only, immediately, and the call connects on the tailnet address.

## How it works

Haru's server takes `--ice-servers FILE`, a JSON list in the browser's `RTCIceServer` form. Without the flag it uses
`PUBLIC_STUN_SERVERS = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun.cloudflare.com:3478"]}]`, or generated
Cloudflare TURN credentials when the TURN key is in the environment. The server hands the same list to the browser
through its config API, so both peers gather the same way. the project's setup:

```sh
echo '[]' > [local path]
# run.sh
python -m haru.server --hf-repo higurashi-ai/Haru-4B --host 127.0.0.1 --port 18998 \
  --static "$ROOT/app" --webrtc on --ice-servers "$ROOT/ice-tailnet.json" ...
```

The page is served through `tailscale serve --https=<port>` (phone browsers require HTTPS for microphone access), and the
client's wait loop is:

```js
await pc.setLocalDescription(await pc.createOffer());
await new Promise(res => {
  if (pc.iceGatheringState === "complete") return res();
  pc.addEventListener("icegatheringstatechange", () => pc.iceGatheringState === "complete" && res());
  setTimeout(res, 3000);
});
```

## Why it fits the hardware and the model

It applies only when every peer that will ever call is on the same tailnet (or LAN) and can reach the server's
host address directly. A full-duplex voice model makes connect time matter: the user taps "call" and waits through
the whole gathering phase before audio starts. Off the tailnet (a friend on mobile data without Tailscale), an empty
list leaves no reflexive or relay candidates and the call fails; that case needs STUN plus TURN, which Haru supports
through Cloudflare TURN credentials.

## Results

| Conditions | Default public STUN | Empty ICE list |
|---|---|---|
| Headless Chrome with a fake-mic WAV, same workstation, Haru-4B on the RTX 5090, "live" = `session.ready` on the data channel | 9.4 s | 0.8 s, then 0.3 s on a later run |

The exact split of the 9 s between browser and server gathering was not profiled; the likely cause is STUN queries
(aiortc gathers on every interface and waits for STUN responses or timeouts), plus the browser's own 3 s cap.

## Tradeoffs and pitfalls

- Callers outside the tailnet cannot connect with an empty list. Keep a separate config (STUN plus TURN) for public
  links, or confirm every caller is on Tailscale.
- The headless test measures a call from the same machine, so it is a best case for host-candidate connectivity; a
  phone on the tailnet goes through Tailscale's own path (direct or DERP relay) underneath WebRTC.
- Haru's `--webrtc` defaults to `auto`, which offers WebRTC only when a TURN relay is configured
  (`IceServers.has_turn`). An empty list has no relay, so it needs `--webrtc on` explicitly ("browser and server must
  reach each other over UDP", per the flag's help); otherwise WebRTC offers get a 404 "WebRTC is not enabled on this server".
- The empty file only takes effect when no Cloudflare TURN key is in the environment: `IceServers.get` returns
  generated TURN credentials whenever `CLOUDFLARE_TURN_KEY_ID` and `CLOUDFLARE_TURN_KEY_API_TOKEN` are set, and
  `run.sh` sources `[local path]`, so a key placed there silently brings gathering back.
- A client may bring its own ICE list in the offer, but the server accepts only Cloudflare TURN credentials there; an
  empty client list is rejected, so the tailnet setting lives on the server side.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [higurashi-ai/Haru](<https://github.com/higurashi-ai/Haru>)

## Related techniques

- [Duplex voice client adaptive playback cushion and loop breaking](<./duplex-voice-jitter-cushion.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)

<!-- END GENERATED REFERENCES -->
