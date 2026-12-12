# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Architecture & Bounds Guarantees

- **Zero External Runtime Dependencies:** `kiln` links only Apple system frameworks (`Metal`, `Foundation`, `Accelerate`, `AVFoundation`, `CoreMedia`, `AudioToolbox`) and standard POSIX `libc` / `libc++`.
- **Untrusted Checkpoint & Container Parsing:** All `.kiln` (`KILNW001`), `.safetensors`, `.gguf`, and `.npz` loaders enforce header size caps, integer-overflow-checked tensor extents (`std.math.mul`), 16 KiB page alignment checks prior to `newBufferWithBytesNoCopy`, and `BufferSlice` bounds validation before encoding GPU dispatches.
- **Local-First Binding:** All HTTP server commands (`kiln serve`, `kiln <engine> serve`) bind to `127.0.0.1` by default unless `--host` is explicitly overridden.
- **Zero Local Path Leakage:** Release binaries build with `.strip = true` by default so local filesystem paths and debug symbol tables are omitted from distributed artifacts.

## Reporting a Vulnerability

Please report suspected memory-safety, parser bounds, or HTTP handling vulnerabilities privately via GitHub Security Advisories on this repository rather than opening a public issue. Include minimal reproduction steps or a synthetic malformed fixture where applicable.
