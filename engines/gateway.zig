//! Unified Multi-Model Cutover Gateway (`kiln serve`).
//! Hosts all configured model families behind a single HTTP/1.1 + SSE port:
//!   - `Qwen4-35B-A3B` (`engines/qwen4/`: continuous batching, Host-PLE, MTP/DFlash2, PrefixStateCache, SSE reasoning + tools)
//!   - `inkling-2-mini` (`engines/inkling/`: 1M context, Q4/Q8/BF16 KV, DSpark, SSE reasoning + tools, `/tokenize`)
//!   - `Muse-Glimmer-1.5-30B` (`engines/glimmer/`: full-precision BF16 52L SWA+NoPE, lossless DFlash-2, lazy ViT-G/14 vision, SSE reasoning + tools)
//!   - `stable-audio-3-medium`, `stable-audio-3-sm-music`, `yue2-rs-ftw-4.6b`, `ace-music-v1-flash` (`engines/audio/`: LoRA/DoRA, async/sync WAV jobs)
//!   - `jevos-v4` (`engines/jev/`: single-pass zero-generation `POST /v1/systemone` typed decisions + `PromptTree` + state snapshots)
//!   - `clef-flash` (`engines/clef/`: single-pass 32L Qwen3_5 GDN+FullAttn + `JointSchemaHead` `POST /v1/systemone` joint decisions)
//!   - `parakeet-tdt-0.6b-v3`, `whisper-large-v3-turbo` (`engines/speech/`: `AVAssetReader` + Metal 4.0 ASR & `TitaNet-Large` diarization)
const std = @import("std");
const qwen4 = @import("qwen4/src/main.zig");
const ink_engine = @import("inkling/src/engine.zig");
const ink_server = @import("inkling/src/server.zig");
const ink_tok = @import("inkling/src/tokenizer.zig");
const ink_specs = @import("inkling/src/specs.zig");
const ink_st = @import("inkling/src/safetensors.zig");
const ink_weights = @import("inkling/src/weights.zig");
const audio_registry = @import("audio/src/registry.zig");
const audio_jobs = @import("audio/src/job_runner.zig");
const audio_server = @import("audio/src/server.zig");
const audio_api = @import("audio/src/backend.zig");
const audio_same_l = @import("audio/src/same_l.zig");
const audio_yue2 = @import("audio/src/yue2_backend.zig");
const jev_engine = @import("jev/src/engine.zig");
const jev_server = @import("jev/src/server.zig");
const clef_engine = @import("clef/src/engine.zig");
const clef_server = @import("clef/src/server.zig");
const speech_mod = @import("speech/src/main.zig");
const glimmer = @import("glimmer/src/main.zig");
const core_metal = @import("../core/metal/metal.zig");

pub const UnifiedServeConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8090,
    memory_cap_mib: ?u64 = null,

    // Qwen4-35B-A3B options
    qwen4_model_dir: ?[]const u8 = null,
    qwen4_draft_dir: ?[]const u8 = null,
    qwen4_ctx: u32 = 262144,
    qwen4_max_batch: u16 = 8,
    qwen4_kv: qwen4.specs.KvCacheMode = .q8,
    qwen4_spec: qwen4.spec.SpecMode = .off,
    qwen4_prefill_mode: qwen4.specs.PrefillMode = .int8,
    qwen4_prefill_chunk: u32 = 4096,
    qwen4_prefix_cache: usize = 16,
    qwen4_temperature: f32 = 1.0,
    qwen4_top_p: f32 = 0.95,
    qwen4_top_k: u32 = 20,
    qwen4_presence_penalty: f32 = 0.0,
    qwen4_effort: qwen4.tokenizer.ReasoningEffort = .low,
    /// Vision tower for `image_url` content: null/`off` (text-only), `auto` (the Qwen4 checkpoint), or a directory.
    qwen4_vision_model: ?[]const u8 = null,
    qwen4_max_image_tokens: u32 = qwen4.vision_preproc.default_max_tokens,

    // Inkling 2 Mini options
    inkling_model_dir: ?[]const u8 = null,
    inkling_model_id: ?[]const u8 = null,
    inkling_ctx: u32 = 1_048_576,
    inkling_ctx_explicit: bool = false,
    inkling_kv: ink_specs.KvCacheMode = .q4,
    inkling_draft_depth: ?u32 = null,
    inkling_prefix_cache: usize = 16,

    // Muse Glimmer 1.5 30B (full-precision BF16) options
    glimmer_model_dir: ?[]const u8 = null,
    glimmer_draft_dir: ?[]const u8 = null,
    glimmer_model_name: []const u8 = glimmer.specs.Arch.default_model_id,
    glimmer_ctx: u32 = 131_072,
    glimmer_kv: glimmer.specs.KvCacheMode = .bf16,
    glimmer_spec: glimmer.specs.SpecMode = .dflash2,
    glimmer_prefill_chunk: u32 = 1024,
    glimmer_prefix_cache: usize = 8,
    glimmer_temperature: f32 = 1.0,
    glimmer_top_p: f32 = 0.95,
    glimmer_top_k: u32 = 64,
    glimmer_effort: glimmer.tokenizer.ReasoningEffort = .xhigh,
    glimmer_enable_vision: bool = true,
    glimmer_max_image_tokens: u32 = glimmer.specs.VisionArch.default_max_image_tokens,

    // Audio (SA3 Medium, SA3 Small-Music, YuE2-RS-FTW-4.6B, ACE-Music-V1-Flash) options
    audio_models_dir: []const u8 = "",
    yue2_dir: []const u8 = "",
    acemusic_dir: []const u8 = "",
    loras_dir: []const u8 = "",
    codec_precision: audio_same_l.Precision = .mlx_gpu_fixture,
    yue2_quant: audio_yue2.Quant = .auto,

    // Jevos (`jevos-v4` / `jev-*` `/v1/systemone` decision model) options
    jev_model_path: ?[]const u8 = null,
    jev_ctx: u32 = 8192,
    jev_state_cache: usize = 16,
    jev_state_cache_tokens: usize = 8192,

    // Cloudflare Clef (`clef-flash` / `Cloudflare/clef-flash` `/v1/systemone` joint-schema decision model) options
    clef_model_dir: ?[]const u8 = null,
    clef_ctx: u32 = 8192,

    // Speech ASR & Diarization (`parakeet-tdt-0.6b-v3`, `whisper-large-v3-turbo`, `/v1/speech/jobs`, `/v1/audio/transcriptions`)
    speech_enabled: bool = false,
    speech_models_dir: []const u8 = "",
    parakeet_dir: []const u8 = "",
    whisper_dir: []const u8 = "",
};

const Qwen4Bundle = struct {
    tok: qwen4.tokenizer.Tokenizer,
    eng: qwen4.engine.Engine,
    vision: ?qwen4.vision.Tower,
    srv: qwen4.server.Server,
    worker: std.Thread,
};

const InklingBundle = struct {
    tok: ink_tok.Tokenizer,
    eng: ink_engine.Engine,
    prefix_cache: ink_engine.PrefixStateCache,
    bridge: ink_engine.ServerEngineContext,
    srv: ink_server.Server,
};

const AudioBundle = struct {
    registry: audio_registry.ModelRegistry,
    bundles: audio_registry.Bundles = .{},
    runner: audio_jobs.JobRunner,
};

const JevBundle = struct {
    eng: jev_engine.Engine,
    srv: jev_server.Server,
};

const ClefBundle = struct {
    eng: clef_engine.Engine,
    srv: clef_server.Server,
};

const SpeechBundle = struct {
    metal_ctx: core_metal.MetalCtx,
    pipe: *speech_mod.pipeline.SpeechPipeline,
    srv: speech_mod.server.SpeechServer,
};

const GlimmerBundle = struct {
    tok: glimmer.tokenizer.Tokenizer,
    eng: glimmer.engine.Engine,
    srv: glimmer.server.Server,
};

pub fn hasAnyConfiguredModels(cfg: UnifiedServeConfig) bool {
    return cfg.qwen4_model_dir != null or
        cfg.inkling_model_dir != null or
        cfg.glimmer_model_dir != null or
        cfg.audio_models_dir.len > 0 or
        cfg.yue2_dir.len > 0 or
        cfg.acemusic_dir.len > 0 or
        cfg.jev_model_path != null or
        cfg.clef_model_dir != null or
        cfg.speech_enabled or
        cfg.speech_models_dir.len > 0 or
        cfg.parakeet_dir.len > 0 or
        cfg.whisper_dir.len > 0;
}

pub fn serveUnified(
    allocator: std.mem.Allocator,
    io: std.Io,
    exe_dir: []const u8,
    cfg: UnifiedServeConfig,
) !void {
    // Heap-allocate heavy engine bundles so interior self-pointers remain at stable addresses.
    var q4_opt: ?*Qwen4Bundle = null;
    defer if (q4_opt) |q| {
        q.srv.stopWorker(q.worker);
        q.srv.deinit();
        if (q.vision) |*t| t.deinit();
        q.eng.deinit();
        q.tok.deinit();
        allocator.destroy(q);
    };

    if (cfg.qwen4_model_dir) |m_dir| {
        const q = try allocator.create(Qwen4Bundle);
        errdefer allocator.destroy(q);

        var lib_buf: [4096]u8 = undefined;
        const lib_path = try qwen4.resolveMetallibPath(&lib_buf);
        q.tok = try qwen4.tokenizer.Tokenizer.loadFromModelDir(allocator, m_dir);
        errdefer q.tok.deinit();

        const vision_dir = try qwen4.vision.resolveDir(allocator, cfg.qwen4_vision_model, m_dir);
        const max_image_tokens = @max(cfg.qwen4_max_image_tokens, 64);

        const blk_sz: u32 = @intCast(qwen4.scheduler.kv_block_tokens);
        const blks_per_seq: u32 = (cfg.qwen4_ctx + blk_sz - 1) / blk_sz;
        q.eng = try qwen4.engine.Engine.init(allocator, lib_path, m_dir, .{
            .max_slots = cfg.qwen4_max_batch,
            .max_seq_len = cfg.qwen4_ctx,
            .total_kv_blocks = @as(u32, cfg.qwen4_max_batch) * blks_per_seq,
            .prefill_chunk = cfg.qwen4_prefill_chunk,
            .kv_mode = cfg.qwen4_kv,
            .exec_mode = .flash,
            .prefill_mode = cfg.qwen4_prefill_mode,
            .force_rebuild_cache = false,
            .auto_cap_kv_blocks = true,
            .reserve_dflash2 = (cfg.qwen4_spec == .dflash2),
            .reserve_mtp_kv = (cfg.qwen4_spec == .mtp),
            .prefix_cache_entries = cfg.qwen4_prefix_cache,
            .memory_cap_bytes = if (cfg.memory_cap_mib) |mib| mib << 20 else null,
            .reserve_vision_bytes = if (vision_dir != null) qwen4.vision.reserveBytes(max_image_tokens) else 0,
        });
        errdefer q.eng.deinit();

        q.vision = if (vision_dir) |d| try qwen4.vision.Tower.init(allocator, q.eng.ctx, d) else null;
        errdefer if (q.vision) |*t| t.deinit();

        if (cfg.qwen4_spec == .dflash2) {
            var draft_buf: [4096]u8 = undefined;
            const d_dir = try qwen4.resolveDraftModelDir(&draft_buf, cfg.qwen4_draft_dir, m_dir);
            try q.eng.attachDFlash2(d_dir);
        } else if (cfg.qwen4_spec == .mtp) {
            try q.eng.attachMtp(m_dir);
        }

        q.srv = qwen4.server.Server.init(allocator, .{
            .host = cfg.host,
            .port = cfg.port,
            .model_name = "Qwen4-35B-A3B",
            .max_batch = cfg.qwen4_max_batch,
            .spec_mode = cfg.qwen4_spec,
            .prefix_cache_entries = cfg.qwen4_prefix_cache,
            .default_temperature = cfg.qwen4_temperature,
            .default_top_p = cfg.qwen4_top_p,
            .default_top_k = cfg.qwen4_top_k,
            .default_presence_penalty = cfg.qwen4_presence_penalty,
            .default_effort = cfg.qwen4_effort,
            .vision = if (q.vision) |*t| t else null,
            .max_image_tokens = max_image_tokens,
        }, &q.eng, &q.tok);
        errdefer q.srv.deinit();

        q.worker = try q.srv.startWorker();
        q4_opt = q;
    }

    var ink_opt: ?*InklingBundle = null;
    defer if (ink_opt) |ink| {
        ink.srv.deinit();
        ink.prefix_cache.deinit();
        ink.eng.deinit();
        ink.tok.deinit();
        allocator.destroy(ink);
    };

    if (cfg.inkling_model_dir) |m_dir| {
        const ink = try allocator.create(InklingBundle);
        errdefer allocator.destroy(ink);

        const ink_meta = ink_weights.detectModelMeta(allocator, m_dir);
        const eff_ink_ctx: u32 = if (cfg.inkling_ctx_explicit) cfg.inkling_ctx else ink_meta.model_max_length;
        const eff_ink_id: []const u8 = cfg.inkling_model_id orelse ink_meta.default_model_id;

        const tok_path = try ink_st.joinPathZ(allocator, m_dir, "tokenizer.json");
        defer allocator.free(tok_path);
        ink.tok = try ink_tok.Tokenizer.initFromFile(allocator, tok_path);
        errdefer ink.tok.deinit();

        ink.eng = try ink_engine.Engine.init(allocator, m_dir, .{
            .max_context = eff_ink_ctx,
            .kv_mode = cfg.inkling_kv,
            .load_dspark = (cfg.inkling_draft_depth == null or cfg.inkling_draft_depth.? > 0),
            .fixed_draft_depth = cfg.inkling_draft_depth,
        });
        errdefer ink.eng.deinit();

        ink.prefix_cache = ink_engine.PrefixStateCache.init(allocator, cfg.inkling_prefix_cache);
        errdefer ink.prefix_cache.deinit();

        ink.bridge = .{
            .engine = &ink.eng,
            .tok = &ink.tok,
            .prefix_cache = if (cfg.inkling_prefix_cache > 0) &ink.prefix_cache else null,
        };
        ink.srv = ink_server.Server.init(
            allocator,
            .{ .host = cfg.host, .port = cfg.port, .model_id = eff_ink_id },
            &ink.bridge,
            ink_engine.ServerEngineContext.generateCallback,
            &ink.tok,
        );
        ink.srv.setPrefixEntriesGauge(&ink.prefix_cache.entries_gauge);
        ink_opt = ink;
    }

    var audio_opt: ?*AudioBundle = null;
    var audio_metallib_z: ?[:0]u8 = null;
    defer {
        if (audio_opt) |ab| {
            ab.runner.deinit();
            allocator.destroy(ab);
        }
        if (audio_metallib_z) |p| allocator.free(p);
    }

    if (cfg.audio_models_dir.len > 0 or cfg.yue2_dir.len > 0 or cfg.acemusic_dir.len > 0) {
        const mlib = try std.fs.path.joinZ(allocator, &.{ exe_dir, "kiln_audio.metallib" });
        audio_metallib_z = mlib;

        const ab = try allocator.create(AudioBundle);
        errdefer allocator.destroy(ab);
        ab.registry = .{ .loras_dir = cfg.loras_dir };
        ab.bundles = .{};
        try ab.bundles.discover(&ab.registry, allocator, io, .{
            .models_dir = cfg.audio_models_dir,
            .yue2_dir = cfg.yue2_dir,
            .acemusic_dir = cfg.acemusic_dir,
            .yue2_quant = cfg.yue2_quant,
            .precision = cfg.codec_precision,
        });
        ab.runner = .{
            .allocator = allocator,
            .io = io,
            .registry = &ab.registry,
            .metallib = mlib,
            .config = .{
                .memory_cap = if (cfg.memory_cap_mib) |mib| mib << 20 else null,
            },
        };
        try ab.runner.start();
        audio_opt = ab;
    }

    var jev_opt: ?*JevBundle = null;
    var jev_metallib_z: ?[:0]u8 = null;
    defer {
        if (jev_opt) |jb| {
            jb.eng.deinit();
            allocator.destroy(jb);
        }
        if (jev_metallib_z) |p| allocator.free(p);
    }

    if (cfg.jev_model_path) |j_path| {
        const mlib = try std.fs.path.joinZ(allocator, &.{ exe_dir, "kiln_jev.metallib" });
        jev_metallib_z = mlib;

        const jb = try allocator.create(JevBundle);
        errdefer allocator.destroy(jb);
        jb.eng = try jev_engine.Engine.init(allocator, mlib, j_path, .{
            .max_ctx = cfg.jev_ctx,
            .state_cache_entries = cfg.jev_state_cache,
            .state_cache_tokens = cfg.jev_state_cache_tokens,
        });
        errdefer jb.eng.deinit();
        const api_key = if (std.c.getenv("JEV_API_KEY")) |raw| std.mem.span(raw) else "";
        jb.srv = jev_server.Server.init(allocator, .{
            .host = cfg.host,
            .port = cfg.port,
            .max_ctx = cfg.jev_ctx,
            .api_key = api_key,
        }, &jb.eng);
        jev_opt = jb;
    }

    var clef_opt: ?*ClefBundle = null;
    var clef_metallib_z: ?[:0]u8 = null;
    defer {
        if (clef_opt) |cb| {
            cb.eng.deinit();
            allocator.destroy(cb);
        }
        if (clef_metallib_z) |p| allocator.free(p);
    }

    if (cfg.clef_model_dir) |c_dir| {
        const mlib = try std.fs.path.joinZ(allocator, &.{ exe_dir, "kiln_clef.metallib" });
        clef_metallib_z = mlib;

        const cb = try allocator.create(ClefBundle);
        errdefer allocator.destroy(cb);
        cb.eng = try clef_engine.Engine.init(allocator, mlib, c_dir, .{
            .max_ctx = cfg.clef_ctx,
        });
        errdefer cb.eng.deinit();
        const api_key = if (std.c.getenv("CLEF_API_KEY")) |raw|
            std.mem.span(raw)
        else if (std.c.getenv("JEV_API_KEY")) |raw|
            std.mem.span(raw)
        else
            "";
        cb.srv = clef_server.Server.init(allocator, .{
            .host = cfg.host,
            .port = cfg.port,
            .max_ctx = cfg.clef_ctx,
            .api_key = api_key,
        }, &cb.eng);
        clef_opt = cb;
    }

    var speech_opt: ?*SpeechBundle = null;
    var speech_metallib_z: ?[:0]u8 = null;
    defer {
        if (speech_opt) |sb| {
            sb.srv.deinit();
            sb.pipe.deinit();
            sb.metal_ctx.deinit();
            allocator.destroy(sb);
        }
        if (speech_metallib_z) |p| allocator.free(p);
    }

    if (cfg.speech_enabled or cfg.speech_models_dir.len > 0 or cfg.parakeet_dir.len > 0 or cfg.whisper_dir.len > 0) {
        const mlib = try std.fs.path.joinZ(allocator, &.{ exe_dir, "kiln_speech.metallib" });
        speech_metallib_z = mlib;

        const sb = try allocator.create(SpeechBundle);
        errdefer allocator.destroy(sb);
        sb.metal_ctx = try core_metal.MetalCtx.init(mlib);
        errdefer sb.metal_ctx.deinit();
        sb.pipe = try speech_mod.pipeline.SpeechPipeline.init(allocator, io, sb.metal_ctx, .{
            .models_dir = cfg.speech_models_dir,
            .parakeet_dir = cfg.parakeet_dir,
            .whisper_dir = cfg.whisper_dir,
            .titanet_gguf = if (std.c.getenv("KILN_TITANET_GGUF")) |raw| std.mem.span(raw) else "",
        });
        errdefer sb.pipe.deinit();
        sb.srv = speech_mod.server.SpeechServer.init(allocator, io, sb.pipe);
        speech_opt = sb;
    }

    var glimmer_opt: ?*GlimmerBundle = null;
    defer if (glimmer_opt) |gb| {
        gb.srv.deinit();
        gb.eng.deinit();
        gb.tok.deinit();
        allocator.destroy(gb);
    };

    if (cfg.glimmer_model_dir) |g_dir| {
        const gb = try allocator.create(GlimmerBundle);
        errdefer allocator.destroy(gb);

        var lib_buf: [4096]u8 = undefined;
        const lib_path = try glimmer.resolveMetallibPath(&lib_buf);
        gb.tok = try glimmer.tokenizer.Tokenizer.loadFromModelDir(allocator, g_dir);
        errdefer gb.tok.deinit();

        gb.eng = try glimmer.engine.Engine.init(allocator, lib_path, g_dir, .{
            .max_ctx = cfg.glimmer_ctx,
            .prefill_chunk = cfg.glimmer_prefill_chunk,
            .kv_mode = cfg.glimmer_kv,
            .spec_mode = cfg.glimmer_spec,
            .draft_model_dir = cfg.glimmer_draft_dir,
            .enable_vision = cfg.glimmer_enable_vision,
            .prefix_cache_entries = cfg.glimmer_prefix_cache,
        });
        errdefer gb.eng.deinit();

        gb.srv = glimmer.server.Server.init(allocator, .{
            .host = cfg.host,
            .port = cfg.port,
            .model_name = cfg.glimmer_model_name,
            .spec_mode = cfg.glimmer_spec,
            .default_temperature = cfg.glimmer_temperature,
            .default_top_p = cfg.glimmer_top_p,
            .default_top_k = cfg.glimmer_top_k,
            .default_effort = cfg.glimmer_effort,
            .max_image_tokens = cfg.glimmer_max_image_tokens,
        }, &gb.eng, &gb.tok);
        errdefer gb.srv.deinit();

        glimmer_opt = gb;
    }

    const address = try std.Io.net.IpAddress.parse(cfg.host, cfg.port);
    var listener = try address.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    std.debug.print(
        "kiln unified gateway listening on {f} (qwen4={any}, inkling={any}, glimmer={any}, audio={any}, jev={any}, clef={any}, speech={any})\n",
        .{ listener.socket.address, q4_opt != null, ink_opt != null, glimmer_opt != null, audio_opt != null, jev_opt != null, clef_opt != null, speech_opt != null },
    );

    const RouterCtx = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        q4: ?*Qwen4Bundle,
        ink: ?*InklingBundle,
        glim: ?*GlimmerBundle,
        audio: ?*AudioBundle,
        jev: ?*JevBundle,
        clef: ?*ClefBundle,
        speech: ?*SpeechBundle,
    };
    var rctx: RouterCtx = .{
        .allocator = allocator,
        .io = io,
        .q4 = q4_opt,
        .ink = ink_opt,
        .glim = glimmer_opt,
        .audio = audio_opt,
        .jev = jev_opt,
        .clef = clef_opt,
        .speech = speech_opt,
    };

    while (true) {
        const stream = listener.accept(io) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            else => return err,
        };
        const t = std.Thread.spawn(.{}, handleGatewayStream, .{ &rctx, stream }) catch {
            stream.close(io);
            continue;
        };
        t.detach();
    }
}

fn handleGatewayStream(rctx: anytype, stream: std.Io.net.Stream) void {
    defer stream.close(rctx.io);
    const fd = stream.socket.handle;

    var arena = std.heap.ArenaAllocator.init(rctx.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Read full HTTP/1.1 request (head + Content-Length body)
    var raw: std.ArrayList(u8) = .empty;
    var tmp: [16384]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;

    while (true) {
        const n = std.c.recv(fd, &tmp, tmp.len, 0);
        if (n <= 0) return;
        raw.appendSlice(alloc, tmp[0..@intCast(n)]) catch return;
        if (header_end == null) {
            if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |pos| {
                header_end = pos + 4;
                content_len = parseContentLength(raw.items[0..pos]);

                // Route speech endpoints early before enforcing the 96 MiB RAM buffer limit so multi-GB `.mp4`
                // video uploads stream straight to disk via `SpeechServer.handleSocket`!
                const l_end = std.mem.indexOf(u8, raw.items[0..pos], "\r\n") orelse pos;
                var h_parts = std.mem.tokenizeScalar(u8, raw.items[0..l_end], ' ');
                _ = h_parts.next();
                if (h_parts.next()) |tgt| {
                    const p_only = if (std.mem.indexOfScalar(u8, tgt, '?')) |q| tgt[0..q] else tgt;
                    if (std.mem.eql(u8, p_only, "/v1/audio/transcriptions") or std.mem.startsWith(u8, p_only, "/v1/speech/")) {
                        const sb = rctx.speech orelse {
                            writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"SpeechEngineNotConfigured\"}\n");
                            return;
                        };
                        sb.srv.handleSocket(fd, raw.items);
                        return;
                    }
                }
            }
        }
        if (raw.items.len > (96 << 20)) return;
        if (header_end) |he| {
            if (raw.items.len >= he + content_len) break;
        }
    }

    const he = header_end orelse return;
    const head = raw.items[0 .. he - 4];
    const body = raw.items[he .. he + content_len];

    const line_end = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
    var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
    const method = parts.next() orelse return;
    const full_target = parts.next() orelse return;
    const path = if (std.mem.indexOfScalar(u8, full_target, '?')) |q| full_target[0..q] else full_target;

    // 1. Unified `/health`, `/v1/status`, `/v1/models`
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        writeSimpleJson(fd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"kiln\",\"version\":\"0.1.0\"}\n");
        return;
    }

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        var out: std.Io.Writer.Allocating = .init(alloc);
        writeUnifiedModels(rctx, &out.writer) catch return;
        writeJsonBytes(fd, alloc, 200, "OK", out.written());
        return;
    }

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/status")) {
        var out: std.Io.Writer.Allocating = .init(alloc);
        std.json.Stringify.value(.{
            .engine = "kiln",
            .qwen4_loaded = rctx.q4 != null,
            .inkling_loaded = rctx.ink != null,
            .glimmer_loaded = rctx.glim != null,
            .audio_loaded = rctx.audio != null,
            .jev_loaded = rctx.jev != null,
            .clef_loaded = rctx.clef != null,
            .speech_loaded = rctx.speech != null,
        }, .{}, &out.writer) catch return;
        out.writer.writeByte('\n') catch return;
        writeJsonBytes(fd, alloc, 200, "OK", out.written());
        return;
    }

    // 2. Typed decision endpoint (`/v1/systemone` -> routes between `jevos-v4` and `clef-flash` by `"model"`)
    if (std.mem.eql(u8, path, "/v1/systemone")) {
        const sys_model = extractModelField(alloc, body);
        const served_clef = if (rctx.clef) |cb| cb.eng.served_name else "clef-flash";
        const wants_clef = if (sys_model) |m| clef_server.isClefModelName(served_clef, m) else false;
        const wants_jev = if (sys_model) |m|
            (std.ascii.eqlIgnoreCase(m, "jevos-v4") or
                (m.len >= 4 and std.ascii.eqlIgnoreCase(m[0..4], "jev-")) or
                (if (rctx.jev) |jb| std.ascii.eqlIgnoreCase(m, jb.eng.served_name) else false))
        else
            false;

        if (wants_clef) {
            const cb = rctx.clef orelse {
                writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"ClefEngineNotConfigured\"}\n");
                return;
            };
            cb.srv.dispatchPreRead(fd, method, path, head, body);
            return;
        }
        if (wants_jev) {
            const jb = rctx.jev orelse {
                writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"JevEngineNotConfigured\"}\n");
                return;
            };
            jb.srv.dispatchPreRead(fd, method, path, head, body);
            return;
        }
        if (rctx.jev) |jb| {
            jb.srv.dispatchPreRead(fd, method, path, head, body);
            return;
        }
        if (rctx.clef) |cb| {
            cb.srv.dispatchPreRead(fd, method, path, head, body);
            return;
        }
        writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"DecisionEngineNotConfigured\"}\n");
        return;
    }

    // 3. Audio endpoints (`/v1/loras`, `/v1/audio/*`, `/v1/jobs`)
    if (std.mem.eql(u8, path, "/v1/loras") or
        std.mem.startsWith(u8, path, "/v1/audio/") or
        std.mem.eql(u8, path, "/v1/jobs"))
    {
        const ab = rctx.audio orelse {
            writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"AudioEngineNotConfigured\"}\n");
            return;
        };
        var fixed_in = std.Io.Reader.fixed(raw.items[0 .. he + content_len]);
        var out_buf: [4096]u8 = undefined;
        var sock_out = stream.writer(rctx.io, &out_buf);
        var http = std.http.Server.init(&fixed_in, &sock_out.interface);
        var req = http.receiveHead() catch return;
        audio_server.route(&ab.runner, &req) catch {};
        return;
    }

    // 3. OpenAI LLM & Tokenizer endpoints (`/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/v1/token/encode`)
    const kb_mod = @import("../core/harness/kb.zig");
    const model_hint = extractModelField(alloc, body);
    const wants_glimmer = if (model_hint) |m|
        (kb_mod.containsIgnoreCase(m, "glimmer") or kb_mod.containsIgnoreCase(m, "muse"))
    else
        (rctx.q4 == null and rctx.ink == null and rctx.glim != null);
    const wants_inkling = if (model_hint) |m|
        kb_mod.containsIgnoreCase(m, "inkling")
    else
        (rctx.q4 == null and rctx.ink != null);

    if (std.mem.eql(u8, path, "/tokenize") or std.mem.eql(u8, path, "/v1/token/encode")) {
        if (wants_glimmer) {
            if (rctx.glim) |gb| {
                gb.srv.dispatchPreRead(fd, method, full_target, body) catch {};
                return;
            }
        }
        if (rctx.ink) |ink| {
            ink.srv.dispatchPreRead(fd, method, full_target, body) catch {};
            return;
        }
        if (rctx.glim) |gb| {
            gb.srv.dispatchPreRead(fd, method, full_target, body) catch {};
            return;
        }
    }

    if (wants_glimmer) {
        if (rctx.glim) |gb| {
            gb.srv.dispatchPreRead(fd, method, full_target, body) catch {};
            return;
        }
    }

    if (wants_inkling) {
        if (rctx.ink) |ink| {
            ink.srv.dispatchPreRead(fd, method, full_target, body) catch {};
            return;
        }
    }

    if (rctx.q4) |q4| {
        q4.srv.dispatchPreRead(fd, method, path, body) catch {};
        return;
    }
    if (rctx.ink) |ink| {
        ink.srv.dispatchPreRead(fd, method, full_target, body) catch {};
        return;
    }
    if (rctx.glim) |gb| {
        gb.srv.dispatchPreRead(fd, method, full_target, body) catch {};
        return;
    }

    writeSimpleJson(fd, 404, "Not Found", "{\"error\":\"UnknownRouteOrUnconfiguredModel\"}\n");
}

fn writeUnifiedModels(rctx: anytype, w: *std.Io.Writer) !void {
    const ModelItem = struct {
        id: []const u8,
        name: []const u8,
        object: []const u8 = "model",
        modality: []const u8,
        available: bool = true,
    };
    var items: [32]ModelItem = undefined;
    var n: usize = 0;

    if (rctx.q4 != null) {
        items[n] = .{ .id = "Qwen4-35B-A3B", .name = "Qwen4-35B-A3B", .modality = "text" };
        n += 1;
    }
    if (rctx.ink) |ink| {
        items[n] = .{ .id = ink.srv.config.model_id, .name = ink.srv.config.model_id, .modality = "text" };
        n += 1;
    }
    if (rctx.glim) |gb| {
        items[n] = .{ .id = gb.srv.config.model_name, .name = gb.srv.config.model_name, .modality = "text" };
        n += 1;
    }
    if (rctx.jev) |jb| {
        items[n] = .{ .id = jb.eng.served_name, .name = jb.eng.served_name, .modality = "decision" };
        n += 1;
        items[n] = .{ .id = "jev-latest", .name = "jev-latest", .modality = "decision" };
        n += 1;
    }
    if (rctx.clef != null) {
        items[n] = .{ .id = "clef-flash", .name = "clef-flash", .modality = "decision" };
        n += 1;
        items[n] = .{ .id = "Cloudflare/clef-flash", .name = "Cloudflare/clef-flash", .modality = "decision" };
        n += 1;
    }
    if (rctx.audio) |ab| {
        var descs: [audio_registry.max_models]audio_api.ModelDescriptor = undefined;
        for (ab.runner.describeModels(&descs)) |d| {
            items[n] = .{
                .id = d.id,
                .name = d.id,
                .modality = @tagName(d.family),
                .available = d.available,
            };
            n += 1;
        }
    }
    if (rctx.speech) |sb| {
        const sp_kinds = [_]speech_mod.models.ModelKind{
            .parakeet_tdt_0_6b_v3,
            .whisper_large_v3_turbo,
            .kiln_speech_probe,
        };
        for (sp_kinds) |k| {
            items[n] = .{
                .id = k.id(),
                .name = k.id(),
                .modality = "speech_asr",
                .available = sb.pipe.isModelAvailable(k),
            };
            n += 1;
        }
    }
    try std.json.Stringify.value(.{
        .object = "list",
        .data = items[0..n],
        .models = items[0..n],
    }, .{}, w);
    try w.writeByte('\n');
}

fn extractModelField(alloc: std.mem.Allocator, body: []const u8) ?[]const u8 {
    if (body.len == 0) return null;
    const Probe = struct { model: ?[]const u8 = null };
    const p = std.json.parseFromSliceLeaky(Probe, alloc, body, .{ .ignore_unknown_fields = true }) catch return null;
    return p.model;
}

fn parseContentLength(headers: []const u8) usize {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "Content-Length")) {
            const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn writeSimpleJson(fd: std.c.fd_t, code: u16, status_text: []const u8, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ code, status_text, body.len },
    ) catch return;
    _ = std.c.write(fd, hdr.ptr, hdr.len);
    _ = std.c.write(fd, body.ptr, body.len);
}

fn writeJsonBytes(fd: std.c.fd_t, _: std.mem.Allocator, code: u16, status_text: []const u8, body: []const u8) void {
    writeSimpleJson(fd, code, status_text, body);
}
