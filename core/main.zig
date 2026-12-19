const std = @import("std");
const kiln = @import("root.zig");
const engines = @import("../engines/registry.zig");
const gateway = @import("../engines/gateway.zig");
const qwen4_cli = @import("../engines/qwen4/src/main.zig");
const inkling_cli = @import("../engines/inkling/src/main.zig");
const audio_cli = @import("../engines/audio/src/main.zig");
const jev_cli = @import("../engines/jev/src/main.zig");
const clef_cli = @import("../engines/clef/src/main.zig");
const speech_cli = @import("../engines/speech/src/main.zig");
const glimmer_cli = @import("../engines/glimmer/src/main.zig");

const privacy_cli = @import("privacy_cli.zig");
const docs_cli = @import("docs_cli.zig");

const Command = enum {
    info,
    @"bench-hw",
    kb,
    @"check-privacy",
    @"check-docs",
    serve,
    qwen4,
    inkling,
    audio,
    jev,
    clef,
    speech,
    glimmer,
};

const help_text =
    \\Usage: kiln <command> [options]
    \\
    \\Core & Unified Commands:
    \\  info           Inspect Metal 4.0 device, UMA working-set budget, PSO gates, and supported model families
    \\  bench-hw       Run live Metal 4.0 hardware roofline probes (copy GB/s, BF16/FP16 NAX TFLOP/s, INT8 NAX TOP/s)
    \\                 [--runs 5]
    \\  kb             Search the embedded optimization knowledge base (Metal 4.0 NAX + UMA-filtered upstream cards)
    \\                 <query...> [--all] [--limit 10] [--kb-dir ./kb]
    \\  check-privacy  Scan tracked files and git commit history for local paths, hostnames, secrets, and non-noreply authors
    \\                 [--range A..B] [--no-tree] [--no-commits] [--repo DIR]
    \\  check-docs     Verify markdown links, engine/model doc parity, and CLI command/flag accuracy
    \\                 [--repo DIR]
    \\  serve          Start the unified multi-modal HTTP/1.1 + SSE server hosting all configured models on one port
    \\             [--host 127.0.0.1] [--port 8090] [--memory-cap-mib N]
    \\             [--qwen4-model DIR] [--qwen4-draft-model DIR] [--qwen4-spec off|mtp|dflash2] [--qwen4-kv bf16|q8|q4]
    \\             [--qwen4-ctx 262144] [--qwen4-max-batch 8] [--qwen4-prefix-cache 16]
    \\             [--qwen4-prefill-mode int8|bf16] [--qwen4-prefill-chunk 4096]
    \\             [--qwen4-temperature 1.0] [--qwen4-top-p 0.95] [--qwen4-top-k 20]
    \\             [--qwen4-presence-penalty 0.0] [--qwen4-effort off|low|medium|high]
    \\             [--qwen4-vision-model off|auto|DIR] [--qwen4-max-image-tokens 2048]
    \\             [--inkling-model DIR] [--inkling-model-id ID] [--inkling-kv q4|q8|bf16] [--inkling-ctx 1048576] [--inkling-prefix-cache 16]
    \\             [--glimmer-model DIR] [--glimmer-draft-model DIR] [--glimmer-model-name ID] [--glimmer-spec dflash2|off]
    \\             [--glimmer-kv bf16|q8] [--glimmer-ctx 131072] [--glimmer-prefill-chunk 1024] [--glimmer-prefix-cache 8]
    \\             [--glimmer-temperature 1.0] [--glimmer-top-p 0.95] [--glimmer-top-k 64] [--glimmer-effort low|medium|high|xhigh]
    \\             [--glimmer-vision-model auto|off] [--glimmer-max-image-tokens 4096]
    \\             [--audio-models-dir DIR] [--yue2-dir DIR] [--acemusic-dir DIR] [--loras-dir DIR]
    \\             [--codec-precision fast|fp32] [--yue2-quant auto|bf16|q8_0]
    \\             [--jev-model PATH_OR_DIR] [--jev-ctx 8192] [--jev-state-cache 16] [--jev-state-cache-tokens 8192]
    \\             [--clef-model DIR] [--clef-ctx 8192]
    \\             [--speech on|off] [--speech-models-dir DIR] [--parakeet-dir DIR] [--whisper-dir DIR]
    \\
    \\Dedicated Engine Subcommands (1:1 CLI & Dedicated-Port Server Cutover):
    \\  qwen4      <serve|generate|inspect|profile|bench-batch|bench-hw> [options]
    \\             Serves Qwen4-35B-A3B (GDN + QSA + HC + Host-PLE + MTP/DFlash2 + PrefixStateCache)
    \\  inkling    <serve|run|verify|profile|bench> [options]
    \\             Serves Inkling 2 Mini (1M-context looped hybrid SWA + strip convs + DSpark)
    \\  audio      <serve|generate|info|verify|bench> [options]
    \\             Serves Stable Audio 3 Medium/Small-Music (LoRA/DoRA), YuE2-RS-FTW-4.6B, and ACE-Music-V1-Flash
    \\  jev        <serve|decide|bench> [options]
    \\             Serves Jevos (jevos-v4 / jev-*) zero-generation POST /v1/systemone typed decision model
    \\  clef       <serve|decide|bench> [options]
    \\             Serves Cloudflare Clef (clef-flash / Cloudflare/clef-flash) joint-schema POST /v1/systemone decision model
    \\  speech     <info|transcribe|verify|bench|serve> [options]
    \\             Serves Parakeet-TDT-0.6B-v3 & Whisper-large-v3-turbo ASR + GPU Eigen-Gap Diarization
    \\  glimmer    <serve|generate|verify|bench|tokenize|info> [options]
    \\             Serves Muse-Glimmer-1.5-30B (full BF16 52L SWA+NoPE + DFlash-2 + lazy ViT-G/14 vision)
    \\
;

pub fn main(init: std.process.Init) void {
    run(init) catch |err| {
        std.debug.print("kiln: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn run(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);

    var stdout_buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout.interface;

    if (args.len < 2 or isHelp(args[1])) {
        try out.writeAll(help_text);
        return out.flush();
    }

    const cmd = std.meta.stringToEnum(Command, args[1]) orelse return error.UnknownCommand;
    switch (cmd) {
        .qwen4 => return qwen4_cli.runWithArgs(allocator, args[1..]),
        .inkling => return inkling_cli.runWithArgs(allocator, args[1..]),
        .audio => return audio_cli.runWithArgs(init, args[1..]),
        .jev => return jev_cli.runWithArgs(init, args[1..]),
        .clef => return clef_cli.runWithArgs(init, args[1..]),
        .speech => return speech_cli.runWithArgs(init, args[1..]),
        .glimmer => return glimmer_cli.runWithArgs(allocator, args[1..]),
        .kb => return runKb(arena, io, args[2..], out),
        .@"check-privacy" => {
            const ok = try privacy_cli.runCli(arena, io, args[2..], out);
            try out.flush();
            if (!ok) return error.PrivacyViolationFound;
            return;
        },
        .@"check-docs" => {
            const ok = try docs_cli.runCli(arena, io, args[2..], out);
            try out.flush();
            if (!ok) return error.DocsCheckFailed;
            return;
        },
        else => {},
    }

    const exe_dir = try std.process.executableDirPathAlloc(io, arena);
    const metallib_path = try std.fs.path.joinZ(arena, &.{ exe_dir, "kiln.metallib" });
    const metal_ctx = try kiln.metal.MetalCtx.init(metallib_path);
    defer metal_ctx.deinit();

    var residency: kiln.residency.ResidencyManager = .{};
    var catalog: engines.BuiltinCatalog = .{};
    try catalog.registerAll(&residency);
    defer residency.unloadAll();

    switch (cmd) {
        .info => {
            residency.configureBudget(metal_ctx.workingSetSize(), null);
            const k_bf16 = try kiln.gemm.Kernel.load(metal_ctx, .kiln_gemm_bf16_nax);
            const pso = try metal_ctx.pipelineInfo(k_bf16.id);

            const families = [_][]const u8{
                "Qwen4-35B-A3B (qwen4)",
                "inkling-2-mini (inkling)",
                "Muse-Glimmer-1.5-30B (glimmer)",
                "stable-audio-3-medium (audio)",
                "stable-audio-3-sm-music (audio)",
                "yue2-rs-ftw-4.6b (audio)",
                "ace-music-v1-flash (audio)",
                "jevos-v4 (jev)",
                "clef-flash (clef)",
                "parakeet-tdt-0.6b-v3 (speech)",
                "whisper-large-v3-turbo (speech)",
            };

            try std.json.Stringify.value(.{
                .engine = "kiln",
                .version = "0.1.0",
                .device = metal_ctx.deviceName(),
                .metal_family = "MTLGPUFamilyMetal4",
                .working_set_gib = @as(f64, @floatFromInt(metal_ctx.workingSetSize())) / (1 << 30),
                .max_buffer_gib = @as(f64, @floatFromInt(metal_ctx.maxBufferLen())) / (1 << 30),
                .nax_bf16_pso = .{
                    .max_threads_per_tg = pso.max_threads_per_threadgroup,
                    .simd_width = pso.thread_execution_width,
                    .static_sram_bytes = pso.static_threadgroup_memory_len,
                },
                .supported_production_models = families,
            }, .{ .whitespace = .indent_2 }, out);
            try out.writeByte('\n');
            return out.flush();
        },
        .@"bench-hw" => {
            var runs: usize = 5;
            var i: usize = 2;
            while (i < args.len) : (i += 2) {
                if (i + 1 >= args.len) return error.MissingFlagValue;
                if (std.mem.eql(u8, args[i], "--runs")) {
                    runs = try std.fmt.parseInt(usize, args[i + 1], 10);
                } else return error.UnknownFlag;
            }
            const report = try kiln.bench.benchHw(metal_ctx, runs);
            try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
            try out.writeByte('\n');
            return out.flush();
        },
        .serve => {
            var ucfg: gateway.UnifiedServeConfig = .{
                .qwen4_model_dir = envOpt("KILN_QWEN4_MODEL_DIR"),
                .qwen4_draft_dir = envOpt("KILN_QWEN4_DRAFT_DIR"),
                .inkling_model_dir = envOpt("KILN_INKLING_MODEL_DIR"),
                .glimmer_model_dir = envOpt("KILN_GLIMMER_MODEL_DIR"),
                .glimmer_draft_dir = envOpt("KILN_GLIMMER_DRAFT_DIR"),
                .audio_models_dir = envOpt("KILN_AUDIO_MODELS_DIR") orelse "",
                .yue2_dir = envOpt("KILN_YUE2_DIR") orelse "",
                .acemusic_dir = envOpt("KILN_ACEMUSIC_DIR") orelse "",
                .loras_dir = envOpt("KILN_LORAS_DIR") orelse "",
                .jev_model_path = envOpt("KILN_JEV_MODEL"),
                .clef_model_dir = envOpt("KILN_CLEF_MODEL"),
                .speech_models_dir = envOpt("KILN_SPEECH_MODELS_DIR") orelse "",
                .parakeet_dir = envOpt("KILN_PARAKEET_DIR") orelse "",
                .whisper_dir = envOpt("KILN_WHISPER_DIR") orelse "",
            };

            var i: usize = 2;
            while (i < args.len) : (i += 2) {
                if (i + 1 >= args.len) return error.MissingFlagValue;
                const flag = args[i];
                const val = args[i + 1];
                if (std.mem.eql(u8, flag, "--host")) {
                    ucfg.host = val;
                } else if (std.mem.eql(u8, flag, "--port")) {
                    ucfg.port = try std.fmt.parseInt(u16, val, 10);
                } else if (std.mem.eql(u8, flag, "--memory-cap-mib")) {
                    ucfg.memory_cap_mib = try std.fmt.parseInt(u64, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-model")) {
                    ucfg.qwen4_model_dir = val;
                } else if (std.mem.eql(u8, flag, "--qwen4-draft-model")) {
                    ucfg.qwen4_draft_dir = val;
                } else if (std.mem.eql(u8, flag, "--qwen4-ctx")) {
                    ucfg.qwen4_ctx = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-max-batch")) {
                    ucfg.qwen4_max_batch = try std.fmt.parseInt(u16, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-prefix-cache")) {
                    ucfg.qwen4_prefix_cache = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-kv")) {
                    ucfg.qwen4_kv = std.meta.stringToEnum(qwen4_cli.specs.KvCacheMode, val) orelse return error.InvalidKvMode;
                } else if (std.mem.eql(u8, flag, "--qwen4-spec")) {
                    ucfg.qwen4_spec = std.meta.stringToEnum(qwen4_cli.spec.SpecMode, val) orelse return error.InvalidSpecMode;
                } else if (std.mem.eql(u8, flag, "--qwen4-prefill-mode")) {
                    ucfg.qwen4_prefill_mode = qwen4_cli.specs.PrefillMode.fromString(val) orelse return error.InvalidPrefillMode;
                } else if (std.mem.eql(u8, flag, "--qwen4-prefill-chunk")) {
                    ucfg.qwen4_prefill_chunk = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-temperature")) {
                    ucfg.qwen4_temperature = try std.fmt.parseFloat(f32, val);
                } else if (std.mem.eql(u8, flag, "--qwen4-top-p")) {
                    ucfg.qwen4_top_p = try std.fmt.parseFloat(f32, val);
                } else if (std.mem.eql(u8, flag, "--qwen4-top-k")) {
                    ucfg.qwen4_top_k = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--qwen4-presence-penalty")) {
                    ucfg.qwen4_presence_penalty = try std.fmt.parseFloat(f32, val);
                } else if (std.mem.eql(u8, flag, "--qwen4-effort")) {
                    ucfg.qwen4_effort = qwen4_cli.tokenizer.ReasoningEffort.fromString(val) orelse return error.InvalidReasoningEffort;
                } else if (std.mem.eql(u8, flag, "--qwen4-vision-model")) {
                    ucfg.qwen4_vision_model = val;
                } else if (std.mem.eql(u8, flag, "--qwen4-max-image-tokens")) {
                    ucfg.qwen4_max_image_tokens = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--inkling-model")) {
                    ucfg.inkling_model_dir = val;
                } else if (std.mem.eql(u8, flag, "--inkling-model-id")) {
                    ucfg.inkling_model_id = val;
                } else if (std.mem.eql(u8, flag, "--inkling-ctx")) {
                    ucfg.inkling_ctx = try std.fmt.parseInt(u32, val, 10);
                    ucfg.inkling_ctx_explicit = true;
                } else if (std.mem.eql(u8, flag, "--inkling-kv")) {
                    if (std.ascii.eqlIgnoreCase(val, "bf16")) ucfg.inkling_kv = .bf16 else if (std.ascii.eqlIgnoreCase(val, "q8")) ucfg.inkling_kv = .q8 else if (std.ascii.eqlIgnoreCase(val, "q4")) ucfg.inkling_kv = .q4 else return error.InvalidKvMode;
                } else if (std.mem.eql(u8, flag, "--inkling-prefix-cache")) {
                    ucfg.inkling_prefix_cache = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, flag, "--glimmer-model")) {
                    ucfg.glimmer_model_dir = val;
                } else if (std.mem.eql(u8, flag, "--glimmer-draft-model")) {
                    ucfg.glimmer_draft_dir = val;
                } else if (std.mem.eql(u8, flag, "--glimmer-model-name")) {
                    ucfg.glimmer_model_name = val;
                } else if (std.mem.eql(u8, flag, "--glimmer-ctx")) {
                    ucfg.glimmer_ctx = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--glimmer-kv")) {
                    ucfg.glimmer_kv = glimmer_cli.specs.KvCacheMode.fromString(val) orelse return error.InvalidKvMode;
                } else if (std.mem.eql(u8, flag, "--glimmer-spec")) {
                    ucfg.glimmer_spec = glimmer_cli.specs.SpecMode.fromString(val) orelse return error.InvalidSpecMode;
                } else if (std.mem.eql(u8, flag, "--glimmer-prefill-chunk")) {
                    ucfg.glimmer_prefill_chunk = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--glimmer-prefix-cache")) {
                    ucfg.glimmer_prefix_cache = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, flag, "--glimmer-temperature")) {
                    ucfg.glimmer_temperature = try std.fmt.parseFloat(f32, val);
                } else if (std.mem.eql(u8, flag, "--glimmer-top-p")) {
                    ucfg.glimmer_top_p = try std.fmt.parseFloat(f32, val);
                } else if (std.mem.eql(u8, flag, "--glimmer-top-k")) {
                    ucfg.glimmer_top_k = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--glimmer-effort")) {
                    ucfg.glimmer_effort = glimmer_cli.tokenizer.ReasoningEffort.fromString(val) orelse return error.InvalidReasoningEffort;
                } else if (std.mem.eql(u8, flag, "--glimmer-vision-model")) {
                    ucfg.glimmer_enable_vision = !(std.ascii.eqlIgnoreCase(val, "off") or std.ascii.eqlIgnoreCase(val, "none"));
                } else if (std.mem.eql(u8, flag, "--glimmer-max-image-tokens")) {
                    ucfg.glimmer_max_image_tokens = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--audio-models-dir")) {
                    ucfg.audio_models_dir = val;
                } else if (std.mem.eql(u8, flag, "--yue2-dir")) {
                    ucfg.yue2_dir = val;
                } else if (std.mem.eql(u8, flag, "--acemusic-dir")) {
                    ucfg.acemusic_dir = val;
                } else if (std.mem.eql(u8, flag, "--loras-dir")) {
                    ucfg.loras_dir = val;
                } else if (std.mem.eql(u8, flag, "--codec-precision")) {
                    if (std.mem.eql(u8, val, "fp32")) ucfg.codec_precision = .fp32 else if (std.mem.eql(u8, val, "fast")) ucfg.codec_precision = .mlx_gpu_fixture else return error.InvalidCodecPrecision;
                } else if (std.mem.eql(u8, flag, "--yue2-quant")) {
                    ucfg.yue2_quant = std.meta.stringToEnum(@import("../engines/audio/src/yue2_backend.zig").Quant, val) orelse return error.InvalidYue2Quant;
                } else if (std.mem.eql(u8, flag, "--jev-model")) {
                    ucfg.jev_model_path = val;
                } else if (std.mem.eql(u8, flag, "--jev-ctx")) {
                    ucfg.jev_ctx = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--jev-state-cache")) {
                    ucfg.jev_state_cache = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, flag, "--jev-state-cache-tokens")) {
                    ucfg.jev_state_cache_tokens = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, flag, "--clef-model")) {
                    ucfg.clef_model_dir = val;
                } else if (std.mem.eql(u8, flag, "--clef-ctx")) {
                    ucfg.clef_ctx = try std.fmt.parseInt(u32, val, 10);
                } else if (std.mem.eql(u8, flag, "--speech")) {
                    ucfg.speech_enabled = std.ascii.eqlIgnoreCase(val, "on") or std.ascii.eqlIgnoreCase(val, "true") or std.mem.eql(u8, val, "1");
                } else if (std.mem.eql(u8, flag, "--speech-models-dir")) {
                    ucfg.speech_models_dir = val;
                    ucfg.speech_enabled = true;
                } else if (std.mem.eql(u8, flag, "--parakeet-dir")) {
                    ucfg.parakeet_dir = val;
                    ucfg.speech_enabled = true;
                } else if (std.mem.eql(u8, flag, "--whisper-dir")) {
                    ucfg.whisper_dir = val;
                    ucfg.speech_enabled = true;
                } else return error.UnknownFlag;
            }

            if (gateway.hasAnyConfiguredModels(ucfg)) {
                return gateway.serveUnified(allocator, io, exe_dir, ucfg);
            }

            // Fallback diagnostic mode when launched with zero model paths (CI / probe verification)
            const cap_bytes = if (ucfg.memory_cap_mib) |mib| try std.math.mul(u64, mib, 1 << 20) else null;
            residency.configureBudget(metal_ctx.workingSetSize(), cap_bytes);
            var daemon: kiln.server.Daemon = .{
                .allocator = allocator,
                .io = io,
                .metal = metal_ctx,
                .residency = &residency,
            };
            const addr = try std.Io.net.IpAddress.parse(ucfg.host, ucfg.port);
            return daemon.serve(addr);
        },
        else => unreachable,
    }
}

fn envOpt(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn runKb(arena: std.mem.Allocator, io: std.Io, tail: []const [:0]const u8, out: *std.Io.Writer) !void {
    var include_all = false;
    var limit: usize = 10;
    var kb_dir: []const u8 = "kb";
    var query_parts: std.ArrayList([]const u8) = .empty;

    var i: usize = 0;
    while (i < tail.len) : (i += 1) {
        const arg = tail[i];
        if (isHelp(arg)) {
            try out.writeAll(help_text);
            return out.flush();
        } else if (std.mem.eql(u8, arg, "--all")) {
            include_all = true;
        } else if (std.mem.eql(u8, arg, "--limit")) {
            i += 1;
            if (i >= tail.len) return error.MissingFlagValue;
            limit = try std.fmt.parseInt(usize, tail[i], 10);
        } else if (std.mem.eql(u8, arg, "--kb-dir")) {
            i += 1;
            if (i >= tail.len) return error.MissingFlagValue;
            kb_dir = tail[i];
        } else {
            try query_parts.append(arena, arg);
        }
    }

    const query = try std.mem.join(arena, " ", query_parts.items);
    const hits = try kiln.kb.searchKb(arena, io, kb_dir, query, include_all, limit);
    try out.print("kiln kb: {d} result(s) for \"{s}\" (tier-c cuda excluded={any})\n", .{
        hits.len,
        query,
        !include_all,
    });
    for (hits, 0..) |h, idx| {
        const neg_badge = if (h.has_negative_result) " [NEGATIVE/REJECTED]" else "";
        try out.print(
            "{d}. [{s}]{s} {s}/{s} — {s}\n   path: {s}\n",
            .{ idx + 1, h.tier.label(), neg_badge, h.category, h.id, h.name, h.path },
        );
        if (h.summary.len > 0) {
            try out.print("   summary: {s}\n", .{h.summary});
        }
    }
    return out.flush();
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}
