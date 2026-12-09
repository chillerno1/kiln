---
id: header-only-manifest-byte-range
name: Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges
category: serving-system
secondary_categories:
  - methodology
  - quant-calibration
summary: Read each remote safetensors shard's 8-byte header length and JSON header with HTTP Range
  requests, so the full tensor manifest (names, shapes, dtypes, offsets) is known, and individual
  tensors can be fetched, without downloading a multi-hundred-GB checkpoint.
hardware:
  - any
hardware_features:
  - HTTP Range requests against Hugging Face resolve URLs
model_features:
  - sharded safetensors checkpoints
  - MTP head stored as separate mtp.* tensors
  - small overlay tensors (lm_head, rank-k writer edits)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - retrained-mtp-head-override
  - runtime-low-rank-model-overlays
  - q4x-aligned-json-header-container
  - object-store-shard-splitting
  - parallel-hedged-range-download-hydration
  - sidecar-gguf-and-fp4-to-mxfp4-repack
projects:
  - project: q4x
    status: default
    date: 2026-12-07
    result: Pulled only the 31 mtp.* tensors (~1.63 GiB BF16) of the Dec-7 MTP update from
      Qwen/Qwen4-35B-A3B@e45bb9529f instead of the 113 GiB backbone, then packed a standalone .q4x
      MTP override
  - project: qfnx
    status: default
    date: 2026-12-08
    result: All 1,658 tensors from 131 shard headers at pinned the tested revision; pack dry runs
      computed all four pack sizes with no weights on disk; mid-download audit verified 101 of 131
      shards
lineage:
  origin: The trick rests on the public safetensors layout (u64 little-endian header length, then a
    JSON header with dtype, shape and data_offsets) and on Hugging Face serving files with HTTP
    Range support. The scripts are original to q4x and qfnx; neither cites an outside source.
  credit:
    - Hugging Face (safetensors format)
    - the project team
    - q4x agents (Antigravity)
    - qfnx quant-side Codex agent
  confidence: medium
  source_urls:
    - https://github.com/huggingface/safetensors
---

## What it does

A safetensors shard begins with a small self-describing header. Reading that header costs one or two tiny HTTP
requests, and it tells you every tensor's name, dtype, shape and byte span inside the shard. Two of the project's projects use
this to avoid downloading checkpoints they only partly need.

q4x (the Qwen4-35B-A3B engine on 2x RTX 3090) used it to pull just the `mtp.*` tensors of an updated MTP head, and
small overlay tensors from fine-tuned variants, out of 113 GiB checkpoints. qfnx (the Qwen3.8-Flash-Next 177B hybrid
engine) used it to build and freeze the exact 1,658-tensor manifest of a roughly 350 GB checkpoint, write the format
spec against it, and compute pack sizes before the weights had finished downloading.

## How it works

The safetensors layout is: 8 bytes of little-endian `u64` header length `N`, then `N` bytes of JSON, then the raw
tensor payload. Each JSON entry has `dtype`, `shape` and `data_offsets: [start, end]`, relative to the first byte after
the header (absolute offset `8 + N + start`). A `__metadata__` key may also be present and is skipped.

Manifest build (qfnx `fetch_manifest.py`):

1. Fetch `config.json` and `model.safetensors.index.json` from a pinned revision URL
   (`https://huggingface.co/<repo>/resolve/<sha>/...`). The index's `weight_map` lists the shards.
2. For each shard, in an 8-worker thread pool: `Range: bytes=0-7` to get `N`, then `Range: bytes=8-(7+N)` for the
   JSON. Keep name, shard, dtype and shape.
3. Cross-check: every tensor must appear once, in the shard the index says, and the set of names must equal the
   index's set exactly. Any mismatch raises.
4. Write `qfn_config.json` and `qfn_tensor_manifest.json` atomically.

Selective extraction (q4x `extract_mtp.py`): filter the index for `mtp.` keys, group them by shard, read each shard's
header the same way, then issue one Range request per tensor for `[8+N+start, 8+N+end-1]`. The script asserts the
dtype is BF16 and that the returned length equals `end - start`, then quantizes (Q8_0 dense, INT4 group-128 experts)
and writes a `.q4x` override file. `extract_overlays.py` uses the same reader to take only `lm_head.weight` out of
`Gryphe/Qwen4-35B-A3B-StyleTune` (about 540 MB as Q8_0), and to fetch a single BF16 base tensor
(`blk.1.ple_value.weight`) that it diffs against a fine-tune and compresses with SVD into a rank-3 edit.

Local verification (qfnx `verify_manifest_local.py`): for a partially downloaded snapshot, open each shard that exists,
parse its header from disk, compare names, shapes and dtypes to the frozen manifest, and check that the file length
equals `8 + N + max(end)`. `--require-complete` makes a missing shard an error. This is a header and extent audit, not
a payload hash.

## Why it fits the hardware and the model

Nothing GPU-specific is involved. The payoff comes from how large modern checkpoints are relative to what a custom
engine needs from them. An MTP head update or an `lm_head` swap touches well under 2% of the bytes. Planning a
quantized layout (bits per tensor class, pack sizes, which tensors are I64 constants) needs only metadata. For a
350 GB checkpoint on a home connection, having the manifest hours early lets spec work and pack code proceed while the
download runs.

## Results

| Project | What was fetched | Measured or recorded outcome |
|---|---|---|
| q4x ([revision omitted], 2026-12-07) | 31 `mtp.*` tensors of Qwen/Qwen4-35B-A3B at the tested revision ("Update MTP weights (1207)") | About 1.63 GiB downloaded instead of the 113 GiB backbone; packed as a standalone MTP override. The harvest record gives the resulting MTP-1207 pack as 463 MiB; that figure does not appear in the q4x repo files. |
| q4x (481a9ea, 8e03dfa) | StyleTune `lm_head.weight`; one base BF16 tensor for the OrcaRouter rank-3 edit | Overlay assets of about 540 MB and 3.0 MB with no full-model download |
| qfnx ([revision omitted], 2026-12-08) | Headers of all 131 shards of Qwen/Qwen3.8-Flash-Next at 812d96e1 | 1,658-tensor manifest; a second independent header-only fetch reproduced config and manifest exactly; the three I64 PLE constant arrays were verified through bounded byte ranges; pack dry runs produced all four pack sizes with no weights |
| qfnx | Local audit mid-download | 101 of 131 shards (1,291 tensors) matched header names, shapes, dtypes and file extents; 30 shards were still downloading |

## Tradeoffs and pitfalls

- Refuse a full download when the server ignores the Range header. qfnx's `byte_range` checks for HTTP 206 and raises
  otherwise. q4x's `http_get_bytes` has no such check: if a server or proxy answered 200, the script would download the
  entire shard and only then fail the length assertion.
- Sanity-bound the header length before fetching it. qfnx rejects `N > 1 MiB`, which catches a non-safetensors file or
  a misaligned read before it turns into a huge request.
- Pin the revision by commit SHA, not a branch name. Both scripts do, so the manifest, the spec and later downloads
  agree byte for byte. q4x pins `e45bb9529f` because the MTP update was a separate commit on the same repo.
- Gated repos need the token on every Range request. q4x reads `HF_TOKEN` or the cached token file and sends it as a
  bearer header.
- A header or extent match is not integrity. qfnx's audit says so explicitly. Payload hashing is a separate step.
- Range-fetching a large tensor goes through a single connection here. That is fine for heads and overlays. Bulk
  hydration needs the parallel hedged range downloader instead.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [safetensors/safetensors](<https://github.com/huggingface/safetensors>)

## Related techniques

- [Override the native MTP head with retrained multi-step-rollout weights](<../speculative/retrained-mtp-head-override.md>)
- [Runtime model-variant overlays: low-rank writer projections or lm_head-only swaps](<./runtime-low-rank-model-overlays.md>)
- [Single-file Q4X container: magic + JSON header + 64-byte-aligned mmap tensor sections](<./q4x-aligned-json-header-container.md>)
- [Split giant checkpoint shards into ~5 GB parts for object-store downloads](<./object-store-shard-splitting.md>)
- [Parallel hedged byte-range downloads for weight hydration from object storage](<./parallel-hedged-range-download-hydration.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)

<!-- END GENERATED REFERENCES -->
