//! CLI entry point and live Metal 4.0 test suite for `kiln glimmer` (Muse Glimmer 1.5 30B).
const std = @import("std");
const Allocator = std.mem.Allocator;
const c = std.c;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const mmap = @import("../../../core/weights/mmap.zig");
const abi = @import("glimmer_abi");

pub const specs = @import("specs.zig");
pub const weights = @import("weights.zig");
pub const sampler = @import("sampler.zig");
pub const dflash2 = @import("dflash2.zig");
pub const vision_preproc = @import("vision_preproc.zig");
pub const vision = @import("vision.zig");
pub const prefix_cache = @import("prefix_cache.zig");
pub const engine = @import("engine.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const server = @import("server.zig");

const Arch = specs.Arch;
const print = std.debug.print;

fn bufPrintZ(buf: *[4096]u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn fileExistsZ(path: [:0]const u8) bool {
    var st: c.Stat = undefined;
    return c.stat(path.ptr, &st) == 0;
}

pub fn resolveMetallibPath(buf: *[4096]u8) ![:0]const u8 {
    var exe_buf: [4096]u8 = undefined;
    var sz: u32 = @intCast(exe_buf.len);
    if (c._NSGetExecutablePath(&exe_buf, &sz) == 0) {
        const exe_slice = std.mem.sliceTo(&exe_buf, 0);
        if (std.mem.lastIndexOfScalar(u8, exe_slice, '/')) |slash| {
            const dir = exe_slice[0..slash];
            const cand = try bufPrintZ(buf, "{s}/kiln_glimmer.metallib", .{dir});
            if (fileExistsZ(cand)) return cand;
        }
    }
    const local = try bufPrintZ(buf, "zig-out/bin/kiln_glimmer.metallib", .{});
    if (fileExistsZ(local)) return local;
    return try bufPrintZ(buf, "kiln_glimmer.metallib", .{});
}

pub fn resolveModelDir(cli_model: ?[]const u8) ![]const u8 {
    if (cli_model) |m| return m;
    if (c.getenv("KILN_GLIMMER_MODEL_DIR")) |p| return std.mem.span(p);
    print("error: specify --model <dir> or set KILN_GLIMMER_MODEL_DIR\n", .{});
    return error.MissingModelPath;
}

pub fn resolveDraftDir(cli_draft: ?[]const u8) ?[]const u8 {
    if (cli_draft) |d| return d;
    if (c.getenv("KILN_GLIMMER_DRAFT_DIR")) |p| return std.mem.span(p);
    return null;
}

fn printHelp() void {
    print(
        \\kiln glimmer — Native Metal 4.0 (NAX) Full-BF16 Muse Glimmer 1.5 30B Engine
        \\
        \\Usage: kiln glimmer <subcommand> [options]
        \\
        \\Subcommands:
        \\  serve      Start OpenAI-compatible HTTP/1.1 + SSE server
        \\  generate   Generate a completion from the CLI (supports --verify-spec and --image)
        \\  verify     Run forward pass & check golden FP32 logit parity
        \\  bench      Benchmark prefill & decode throughput (plain BF16 and DFlash-2)
        \\  tokenize   Print exact o200k_base token IDs for raw text or chat prompt
        \\  info       Inspect GPU device and optional Muse Glimmer checkpoint
        \\
        \\Common options:
        \\  --model <dir>              Path to Muse-Glimmer-1.5-30B BF16 checkpoint (env: KILN_GLIMMER_MODEL_DIR)
        \\  --draft-model <dir>        Path to Muse-Glimmer-1.5-30B-assistant (default: auto <model>-assistant)
        \\  --model-name <name>        Served OpenAI model ID (default: Muse-Glimmer-1.5-30B)
        \\  --host <addr>              Bind address (default: 127.0.0.1)
        \\  --port <port>              Listen port (default: 8080)
        \\  --ctx <tokens>             Max context length up to 1048576 (default: 131072)
        \\  --kv <bf16|q8>             KV cache precision (default: bf16 — lossless full precision)
        \\  --spec <dflash2|off>       Speculative decoding mode (default: dflash2)
        \\  --prefill-chunk <n>        Prefill chunk size (default: 1024)
        \\  --prefix-cache <n>         Max cached prefix snapshots (default: 8)
        \\  --vision-model <auto|off>  Enable/disable lazy ViT-G/14 perception encoder (default: auto)
        \\  --max-image-tokens <n>     Per-image merged token cap (default: 4096)
        \\  --temperature <f>          Default sampling temperature (default: 1.0; 0 for greedy)
        \\  --top-p <f>                Default nucleus top_p (default: 0.95)
        \\  --top-k <n>                Default top_k (default: 64)
        \\  --effort <low|medium|high|xhigh>  Default reasoning effort (default: xhigh)
        \\
    , .{});
}

pub fn runWithArgs(allocator: Allocator, args_in: []const [:0]const u8) !void {
    const args = if (args_in.len > 0 and std.mem.eql(u8, args_in[0], "glimmer")) args_in[1..] else args_in;
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h") or std.mem.eql(u8, args[0], "help")) {
        printHelp();
        return;
    }

    const sub = args[0];
    const rest = args[1..];

    if (std.mem.eql(u8, sub, "serve")) {
        try runServe(allocator, rest);
    } else if (std.mem.eql(u8, sub, "generate")) {
        try runGenerate(allocator, rest);
    } else if (std.mem.eql(u8, sub, "verify")) {
        try runVerify(allocator, rest);
    } else if (std.mem.eql(u8, sub, "bench")) {
        try runBench(allocator, rest);
    } else if (std.mem.eql(u8, sub, "tokenize")) {
        try runTokenize(allocator, rest);
    } else if (std.mem.eql(u8, sub, "info")) {
        try runInfo(allocator, rest);
    } else {
        print("unknown glimmer subcommand: {s}\n", .{sub});
        printHelp();
        return error.UnknownSubcommand;
    }
}

const CommonOpts = struct {
    model_dir: ?[]const u8 = null,
    draft_dir: ?[]const u8 = null,
    model_name: []const u8 = Arch.default_model_id,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    ctx: u32 = 131_072,
    kv_mode: specs.KvCacheMode = .bf16,
    spec_mode: specs.SpecMode = .dflash2,
    prefill_chunk: u32 = 1024,
    prefix_cache: usize = 8,
    enable_vision: bool = true,
    max_image_tokens: u32 = specs.VisionArch.default_max_image_tokens,
    temperature: f32 = 1.0,
    top_p: f32 = 0.95,
    top_k: u32 = 64,
    effort: tokenizer.ReasoningEffort = .xhigh,
    // CLI-specific
    prompt: []const u8 = "Explain why 1 + 1 = 2 in one concise sentence.",
    system: ?[]const u8 = null,
    image_path: ?[]const u8 = null,
    max_tokens: u32 = 256,
    raw: bool = false,
    verify_spec: bool = false,
    tokens_csv: ?[]const u8 = null,
    golden_path: ?[]const u8 = null,
    dump_logits_path: ?[]const u8 = null,
    runs: u32 = 3,
    prompt_len: u32 = 512,
    seed: u64 = 42,
    chat: bool = false,
};

fn parseOpts(args: []const [:0]const u8) !CommonOpts {
    var o: CommonOpts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            printHelp();
            std.process.exit(0);
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            o.model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--draft-model") and i + 1 < args.len) {
            i += 1;
            o.draft_dir = args[i];
        } else if (std.mem.eql(u8, a, "--model-name") and i + 1 < args.len) {
            i += 1;
            o.model_name = args[i];
        } else if (std.mem.eql(u8, a, "--host") and i + 1 < args.len) {
            i += 1;
            o.host = args[i];
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) {
            i += 1;
            o.port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--ctx") and i + 1 < args.len) {
            i += 1;
            o.ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--kv") and i + 1 < args.len) {
            i += 1;
            o.kv_mode = specs.KvCacheMode.fromString(args[i]) orelse return error.InvalidKvMode;
        } else if (std.mem.eql(u8, a, "--spec") and i + 1 < args.len) {
            i += 1;
            o.spec_mode = specs.SpecMode.fromString(args[i]) orelse return error.InvalidSpecMode;
        } else if (std.mem.eql(u8, a, "--prefill-chunk") and i + 1 < args.len) {
            i += 1;
            o.prefill_chunk = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--prefix-cache") and i + 1 < args.len) {
            i += 1;
            o.prefix_cache = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--vision-model") and i + 1 < args.len) {
            i += 1;
            o.enable_vision = !(std.ascii.eqlIgnoreCase(args[i], "off") or std.ascii.eqlIgnoreCase(args[i], "none"));
        } else if (std.mem.eql(u8, a, "--max-image-tokens") and i + 1 < args.len) {
            i += 1;
            o.max_image_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--temperature") and i + 1 < args.len) {
            i += 1;
            o.temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < args.len) {
            i += 1;
            o.top_p = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--top-k") and i + 1 < args.len) {
            i += 1;
            o.top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--effort") and i + 1 < args.len) {
            i += 1;
            o.effort = tokenizer.ReasoningEffort.fromString(args[i]) orelse return error.InvalidEffort;
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            o.prompt = args[i];
        } else if (std.mem.eql(u8, a, "--system") and i + 1 < args.len) {
            i += 1;
            o.system = args[i];
        } else if (std.mem.eql(u8, a, "--image") and i + 1 < args.len) {
            i += 1;
            o.image_path = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            o.max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--raw")) {
            o.raw = true;
        } else if (std.mem.eql(u8, a, "--chat")) {
            o.chat = true;
        } else if (std.mem.eql(u8, a, "--verify-spec")) {
            o.verify_spec = true;
        } else if (std.mem.eql(u8, a, "--tokens") and i + 1 < args.len) {
            i += 1;
            o.tokens_csv = args[i];
        } else if (std.mem.eql(u8, a, "--golden") and i + 1 < args.len) {
            i += 1;
            o.golden_path = args[i];
        } else if (std.mem.eql(u8, a, "--dump-logits") and i + 1 < args.len) {
            i += 1;
            o.dump_logits_path = args[i];
        } else if (std.mem.eql(u8, a, "--runs") and i + 1 < args.len) {
            i += 1;
            o.runs = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--prompt-len") and i + 1 < args.len) {
            i += 1;
            o.prompt_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
            i += 1;
            o.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else {
            print("warning: ignoring unrecognized flag '{s}'\n", .{a});
        }
    }
    return o;
}

fn runServe(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    const model_dir = try resolveModelDir(o.model_dir);

    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    print("Loading Muse Glimmer tokenizer from {s}...\n", .{model_dir});
    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    print("Loading Muse Glimmer 1.5 30B BF16 engine (kv={s}, ctx={d}, spec={s})...\n", .{
        o.kv_mode.label(),
        o.ctx,
        @tagName(o.spec_mode),
    });
    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_ctx = o.ctx,
        .prefill_chunk = o.prefill_chunk,
        .kv_mode = o.kv_mode,
        .spec_mode = o.spec_mode,
        .draft_model_dir = resolveDraftDir(o.draft_dir),
        .enable_vision = o.enable_vision,
        .prefix_cache_entries = o.prefix_cache,
    });
    defer eng.deinit();

    var srv = server.Server.init(allocator, .{
        .host = o.host,
        .port = o.port,
        .model_name = o.model_name,
        .spec_mode = o.spec_mode,
        .default_temperature = o.temperature,
        .default_top_p = o.top_p,
        .default_top_k = o.top_k,
        .default_effort = o.effort,
        .max_image_tokens = o.max_image_tokens,
    }, &eng, &tok);
    defer srv.deinit();

    try srv.listenAndServe();
}

fn loadImageFromFile(
    allocator: Allocator,
    path: []const u8,
    max_tokens: u32,
    use_ij: bool,
) !vision_preproc.PreparedImage {
    const reg = try mmap.MmapRegion.openReadOnly(path, .sequential);
    defer reg.deinit();
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(reg.bytes, &digest, .{});
    var dec = try vision_preproc.decodeRgb8(reg.bytes);
    defer dec.deinit();
    return vision_preproc.prepareRgb8(allocator, dec.rgb(), dec.raw.height, dec.raw.width, digest, max_tokens, use_ij);
}

fn runGenerate(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    const model_dir = try resolveModelDir(o.model_dir);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_ctx = o.ctx,
        .prefill_chunk = o.prefill_chunk,
        .kv_mode = o.kv_mode,
        .spec_mode = if (o.verify_spec) .dflash2 else o.spec_mode,
        .draft_model_dir = resolveDraftDir(o.draft_dir),
        .enable_vision = o.enable_vision,
        .prefix_cache_entries = if (o.verify_spec) 0 else o.prefix_cache,
    });
    defer eng.deinit();

    var images: std.ArrayList(vision_preproc.PreparedImage) = .empty;
    defer {
        for (images.items) |*im| im.deinit(allocator);
        images.deinit(allocator);
    }
    if (o.image_path) |ip| {
        const prep = try loadImageFromFile(allocator, ip, o.max_image_tokens, eng.parsed_cfg.use_ij_pos_encoding);
        try images.append(allocator, prep);
        print("Prepared image {s}: {d}x{d} -> grid {d}x{d} ({d} visual tokens)\n", .{
            ip,
            prep.width,
            prep.height,
            prep.grid.grid_h,
            prep.grid.grid_w,
            prep.grid.nTokens(),
        });
    }

    var formatted_opt: ?tokenizer.FormattedPrompt = null;
    defer if (formatted_opt) |*fp| fp.deinit(allocator);
    var raw_toks_opt: ?[]u32 = null;
    defer if (raw_toks_opt) |rt| allocator.free(rt);

    var prompt_toks: []const u32 = &.{};
    var cache_keys: ?[]const u32 = null;
    var placements: []const engine.ImagePlacement = &.{};

    if (o.raw) {
        const rt = try tok.encode(allocator, o.prompt, true);
        raw_toks_opt = rt;
        prompt_toks = rt;
    } else {
        var msgs_buf: [2]tokenizer.ChatMessage = undefined;
        var n_msgs: usize = 0;
        if (o.system) |sys| {
            msgs_buf[n_msgs] = .{ .role = "system", .content = sys };
            n_msgs += 1;
        }
        var parts_buf: [2]tokenizer.ContentPart = undefined;
        if (images.items.len > 0) {
            parts_buf[0] = .{ .image = .{
                .index = 0,
                .n_tokens = images.items[0].grid.nTokens(),
                .digest = images.items[0].digest,
            } };
            parts_buf[1] = .{ .text = o.prompt };
            msgs_buf[n_msgs] = .{ .role = "user", .parts = parts_buf[0..2] };
        } else {
            msgs_buf[n_msgs] = .{ .role = "user", .content = o.prompt };
        }
        n_msgs += 1;

        const fp = try tok.formatChatPrompt(allocator, msgs_buf[0..n_msgs], .{
            .reasoning_effort = o.effort,
            .add_generation_prompt = true,
        });
        formatted_opt = fp;
        prompt_toks = fp.tokens;
        cache_keys = fp.cache_keys;
        placements = fp.image_placements;
    }

    if (o.verify_spec) {
        if (eng.dflash == null) {
            print("error: --verify-spec requires a DFlash-2 assistant checkpoint (--draft-model or <model>-assistant)\n", .{});
            return error.MissingDraftModel;
        }
        const greedy = sampler.SamplingParams{ .temperature = 0.0, .seed = o.seed };
        const Rec = struct {
            alloc: Allocator,
            ids: std.ArrayList(u32) = .empty,
            fn onTok(ptr: *anyopaque, id: u32) !bool {
                const self: *@This() = @ptrCast(@alignCast(ptr));
                try self.ids.append(self.alloc, id);
                return true;
            }
        };

        var base_rec = Rec{ .alloc = allocator };
        defer base_rec.ids.deinit(allocator);
        print("Running greedy baseline (--spec off, max_tokens={d})...\n", .{o.max_tokens});
        const base_stats = try eng.generate(prompt_toks, cache_keys, images.items, placements, o.max_tokens, greedy, false, .{
            .ctx = &base_rec,
            .on_token_fn = Rec.onTok,
        });

        var spec_rec = Rec{ .alloc = allocator };
        defer spec_rec.ids.deinit(allocator);
        print("Running greedy DFlash-2 (--spec dflash2, max_tokens={d})...\n", .{o.max_tokens});
        const spec_stats = try eng.generate(prompt_toks, cache_keys, images.items, placements, o.max_tokens, greedy, true, .{
            .ctx = &spec_rec,
            .on_token_fn = Rec.onTok,
        });

        const min_len = @min(base_rec.ids.items.len, spec_rec.ids.items.len);
        var matches: usize = 0;
        var first_diff: ?usize = null;
        for (0..min_len) |idx| {
            if (base_rec.ids.items[idx] == spec_rec.ids.items[idx]) {
                matches += 1;
            } else if (first_diff == null) {
                first_diff = idx;
            }
        }
        const exact = (base_rec.ids.items.len == spec_rec.ids.items.len and matches == base_rec.ids.items.len);
        print("\n=== Speculative Equivalence Check ===\n", .{});
        print("  Baseline: {d} toks @ {d:.2} tok/s (prefill {d:.2} tok/s)\n", .{
            base_rec.ids.items.len,
            base_stats.decodeTps(),
            base_stats.prefillTps(),
        });
        print("  DFlash-2: {d} toks @ {d:.2} tok/s (accept={d:.1}%, {d:.2} tok/step)\n", .{
            spec_rec.ids.items.len,
            spec_stats.decodeTps(),
            spec_stats.acceptRate() * 100.0,
            spec_stats.meanTokensPerStep(),
        });
        print("  Exact match: {d}/{d} ({s})\n", .{
            matches,
            @max(base_rec.ids.items.len, spec_rec.ids.items.len),
            if (exact) "PASS — 100% BIT-EXACT LOSSLESS" else "FAIL",
        });
        if (first_diff) |fd_idx| {
            print("  First mismatch at token #{d}: base={d} ({s}) vs spec={d} ({s})\n", .{
                fd_idx,
                base_rec.ids.items[fd_idx],
                tok.decodeTokenBytes(base_rec.ids.items[fd_idx]),
                spec_rec.ids.items[fd_idx],
                tok.decodeTokenBytes(spec_rec.ids.items[fd_idx]),
            });
            return error.SpecMismatch;
        }
        if (!exact) return error.SpecLengthMismatch;
        return;
    }

    const CliSink = struct {
        tok: *const tokenizer.Tokenizer,
        raw: bool,
        parser: server.RecipientStreamParser = undefined,
        in_reasoning: bool = false,

        fn onText(ptr: *anyopaque, kind: server.DeltaKind, text: []const u8) !void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (kind == .reasoning and !self.in_reasoning) {
                print("\n[thinking]\n", .{});
                self.in_reasoning = true;
            } else if (kind == .content and self.in_reasoning) {
                print("\n[/thinking]\n", .{});
                self.in_reasoning = false;
            }
            print("{s}", .{text});
        }

        fn onTool(_: *anyopaque, name: []const u8, args_json: []const u8) !void {
            print("\n[tool_call: {s}({s})]\n", .{ name, args_json });
        }

        fn onTok(ptr: *anyopaque, id: u32) !bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.raw) {
                if (!self.tok.isSpecialToken(id)) {
                    print("{s}", .{self.tok.decodeTokenBytes(id)});
                }
                return true;
            }
            return self.parser.feedToken(self.tok, id);
        }
    };

    var sink = CliSink{ .tok = &tok, .raw = o.raw };
    sink.parser = server.RecipientStreamParser.init(allocator, &sink, CliSink.onText, CliSink.onTool);
    defer sink.parser.deinit();

    const sampling = sampler.SamplingParams{
        .temperature = o.temperature,
        .top_p = o.top_p,
        .top_k = o.top_k,
        .seed = o.seed,
    };
    const stats = try eng.generate(
        prompt_toks,
        cache_keys,
        images.items,
        placements,
        o.max_tokens,
        sampling,
        o.spec_mode == .dflash2,
        .{ .ctx = &sink, .on_token_fn = CliSink.onTok },
    );
    try sink.parser.finish();
    print("\n\n--- stats: prompt={d} (cached={d}) @ {d:.1} tok/s | gen={d} @ {d:.2} tok/s | ttft={d:.1} ms", .{
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.prefillTps(),
        stats.completion_tokens,
        stats.decodeTps(),
        stats.ttft_ms,
    });
    if (stats.draft_steps > 0) {
        print(" | dflash2 accept={d:.1}% ({d:.2} tok/step)", .{
            stats.acceptRate() * 100.0,
            stats.meanTokensPerStep(),
        });
    }
    if (stats.images > 0) {
        print(" | vision={d:.1} ms ({d} tok)", .{ stats.vision_encode_ms, stats.image_tokens });
    }
    print(" ---\n", .{});
}

fn runVerify(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    const model_dir = try resolveModelDir(o.model_dir);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_ctx = @min(o.ctx, 8192),
        .prefill_chunk = o.prefill_chunk,
        .kv_mode = o.kv_mode,
        .spec_mode = .off,
        .enable_vision = false,
        .prefix_cache_entries = 0,
    });
    defer eng.deinit();

    var toks_list: std.ArrayList(u32) = .empty;
    defer toks_list.deinit(allocator);
    if (o.tokens_csv) |csv| {
        var it = std.mem.tokenizeScalar(u8, csv, ',');
        while (it.next()) |part| {
            try toks_list.append(allocator, try std.fmt.parseInt(u32, std.mem.trim(u8, part, " \t"), 10));
        }
    } else {
        const enc = try tok.encode(allocator, o.prompt, true);
        defer allocator.free(enc);
        try toks_list.appendSlice(allocator, enc);
    }

    const logits = try allocator.alloc(f32, Arch.vocab_size);
    defer allocator.free(logits);
    const gpu_ms = try eng.forwardFinalLogits(toks_list.items, logits);

    // Top-5 logits
    var top_idx = [5]u32{ 0, 0, 0, 0, 0 };
    var top_val = [5]f32{ -1e30, -1e30, -1e30, -1e30, -1e30 };
    for (logits, 0..) |v, idx| {
        if (v > top_val[4]) {
            var pos: usize = 4;
            while (pos > 0 and v > top_val[pos - 1]) : (pos -= 1) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
            }
            top_val[pos] = v;
            top_idx[pos] = @intCast(idx);
        }
    }

    print("Muse Glimmer 1.5 verify ({d} prompt tokens, {d:.2} ms GPU):\n", .{ toks_list.items.len, gpu_ms });
    for (0..5) |r| {
        print("  top-{d}: id={d} logit={d:.5} text=\"{s}\"\n", .{
            r + 1,
            top_idx[r],
            top_val[r],
            tok.decodeTokenBytes(top_idx[r]),
        });
    }

    if (o.dump_logits_path) |dp| {
        var pbuf: [4096]u8 = undefined;
        const pz = try bufPrintZ(&pbuf, "{s}", .{dp});
        const fd = c.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = c.close(fd);
        const bytes = std.mem.sliceAsBytes(logits);
        var off: usize = 0;
        while (off < bytes.len) {
            const n = c.write(fd, bytes.ptr + off, bytes.len - off);
            if (n <= 0) return error.WriteFailed;
            off += @intCast(n);
        }
        print("Dumped {d} FP32 logits to {s}\n", .{ logits.len, dp });
    }

    if (o.golden_path) |gp| {
        const reg = try mmap.MmapRegion.openReadOnly(gp, .sequential);
        defer reg.deinit();
        if (reg.bytes.len != Arch.vocab_size * @sizeOf(f32)) {
            print("error: golden file size {d} != expected {d}\n", .{ reg.bytes.len, Arch.vocab_size * @sizeOf(f32) });
            return error.InvalidGoldenSize;
        }
        const ref: [*]const f32 = @ptrCast(@alignCast(reg.bytes.ptr));
        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        var max_diff: f64 = 0.0;
        var ref_top: u32 = 0;
        var ref_top_v: f32 = -1e30;
        for (0..Arch.vocab_size) |i| {
            const a: f64 = logits[i];
            const b: f64 = ref[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            const d = @abs(a - b);
            if (d > max_diff) max_diff = d;
            if (ref[i] > ref_top_v) {
                ref_top_v = ref[i];
                ref_top = @intCast(i);
            }
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb));
        print("Golden parity vs {s}:\n", .{gp});
        print("  cosine_similarity = {d:.7}\n", .{cos});
        print("  max_abs_diff      = {d:.5}\n", .{max_diff});
        print("  top1_match        = {any} (kiln={d}, ref={d})\n", .{ top_idx[0] == ref_top, top_idx[0], ref_top });
        if (cos < 0.9995 or top_idx[0] != ref_top) return error.GoldenParityFailed;
    }
}

fn runBench(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    const model_dir = try resolveModelDir(o.model_dir);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_ctx = o.ctx,
        .prefill_chunk = o.prefill_chunk,
        .kv_mode = o.kv_mode,
        .spec_mode = o.spec_mode,
        .draft_model_dir = resolveDraftDir(o.draft_dir),
        .enable_vision = false,
        .prefix_cache_entries = 0,
    });
    defer eng.deinit();

    // Build deterministic synthetic prompt of length `o.prompt_len`
    const seed_text = "Write a clear technical explanation of how Metal 4.0 matrix multiplication and sliding-window attention work on Apple Silicon unified memory architectures. ";
    var prompt_toks: std.ArrayList(u32) = .empty;
    defer prompt_toks.deinit(allocator);
    try prompt_toks.append(allocator, Arch.bos_token_id);
    const unit = try tok.encode(allocator, seed_text, false);
    defer allocator.free(unit);
    while (prompt_toks.items.len < o.prompt_len) {
        const take = @min(unit.len, o.prompt_len - prompt_toks.items.len);
        try prompt_toks.appendSlice(allocator, unit[0..take]);
    }

    const Noop = struct {
        fn onTok(_: *anyopaque, _: u32) !bool {
            return true;
        }
    };
    var dummy: u8 = 0;
    const greedy = sampler.SamplingParams{ .temperature = 0.0, .seed = 1 };

    print("Benchmarking Muse-Glimmer-1.5-30B (BF16 weights, kv={s}, prompt={d} tok, gen={d} tok, runs={d})\n", .{
        o.kv_mode.label(),
        prompt_toks.items.len,
        o.max_tokens,
        o.runs,
    });

    // Plain BF16 decode
    var best_prefill: f64 = 0.0;
    var best_plain_dec: f64 = 0.0;
    for (0..o.runs) |r| {
        const st = try eng.generate(prompt_toks.items, null, &.{}, &.{}, o.max_tokens, greedy, false, .{
            .ctx = &dummy,
            .on_token_fn = Noop.onTok,
        });
        print("  [plain run {d}] prefill={d:.1} tok/s ({d:.1} ms) | decode={d:.2} tok/s ({d} tok)\n", .{
            r + 1,
            st.prefillTps(),
            st.prefill_ms,
            st.decodeTps(),
            st.completion_tokens,
        });
        if (st.prefillTps() > best_prefill) best_prefill = st.prefillTps();
        if (st.decodeTps() > best_plain_dec) best_plain_dec = st.decodeTps();
    }

    if (eng.dflash != null and o.spec_mode == .dflash2) {
        var best_spec_dec: f64 = 0.0;
        var best_accept: f64 = 0.0;
        var best_tps_step: f64 = 0.0;
        for (0..o.runs) |r| {
            const st = try eng.generate(prompt_toks.items, null, &.{}, &.{}, o.max_tokens, greedy, true, .{
                .ctx = &dummy,
                .on_token_fn = Noop.onTok,
            });
            print("  [dflash2 run {d}] prefill={d:.1} tok/s | decode={d:.2} tok/s | accept={d:.1}% ({d:.2} tok/step)\n", .{
                r + 1,
                st.prefillTps(),
                st.decodeTps(),
                st.acceptRate() * 100.0,
                st.meanTokensPerStep(),
            });
            if (st.decodeTps() > best_spec_dec) {
                best_spec_dec = st.decodeTps();
                best_accept = st.acceptRate();
                best_tps_step = st.meanTokensPerStep();
            }
        }
        print("Summary: prefill={d:.1} tok/s | plain_decode={d:.2} tok/s | dflash2_decode={d:.2} tok/s (accept={d:.1}%, {d:.2} tok/step, {d:.2}x)\n", .{
            best_prefill,
            best_plain_dec,
            best_spec_dec,
            best_accept * 100.0,
            best_tps_step,
            if (best_plain_dec > 0.0) best_spec_dec / best_plain_dec else 0.0,
        });
    } else {
        print("Summary: prefill={d:.1} tok/s | plain_decode={d:.2} tok/s\n", .{ best_prefill, best_plain_dec });
    }
}

fn runTokenize(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    const model_dir = try resolveModelDir(o.model_dir);
    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    if (o.chat) {
        var msgs_buf: [2]tokenizer.ChatMessage = undefined;
        var n_msgs: usize = 0;
        if (o.system) |sys| {
            msgs_buf[n_msgs] = .{ .role = "system", .content = sys };
            n_msgs += 1;
        }
        msgs_buf[n_msgs] = .{ .role = "user", .content = o.prompt };
        n_msgs += 1;
        var fp = try tok.formatChatPrompt(allocator, msgs_buf[0..n_msgs], .{
            .reasoning_effort = o.effort,
            .add_generation_prompt = true,
        });
        defer fp.deinit(allocator);
        print("[", .{});
        for (fp.tokens, 0..) |id, i| {
            if (i > 0) print(",", .{});
            print("{d}", .{id});
        }
        print("]\n", .{});
    } else {
        const ids = try tok.encode(allocator, o.prompt, false);
        defer allocator.free(ids);
        print("[", .{});
        for (ids, 0..) |id, i| {
            if (i > 0) print(",", .{});
            print("{d}", .{id});
        }
        print("]\n", .{});
    }
}

fn runInfo(allocator: Allocator, args: []const [:0]const u8) !void {
    const o = try parseOpts(args);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);
    const ctx = try metal.MetalCtx.init(lib_path);
    defer ctx.deinit();

    const gib = 1024.0 * 1024.0 * 1024.0;
    print("kiln glimmer — Muse Glimmer 1.5 30B (Full-Precision BF16 + NAX)\n", .{});
    print("  Device:      {s}\n", .{ctx.deviceName()});
    print("  Working set: {d:.1} GiB\n", .{@as(f64, @floatFromInt(ctx.workingSetSize())) / gib});
    print("  Architecture: 52L (39 local SWA=2048 RoPE + 13 global NoPE), H=6656, I=19968, 32Q/2KV (d=128), V=202048\n", .{});

    if (o.model_dir) |mdir| {
        var reg = try weights.ShardRegistry.openModelDir(allocator, ctx, mdir, false);
        defer reg.deinit();
        var text_bytes: u64 = 0;
        var vis_bytes: u64 = 0;
        var text_count: usize = 0;
        var vis_count: usize = 0;
        for (reg.views) |*v| {
            var it = v.tensors.iterator();
            while (it.next()) |entry| {
                const name = entry.key_ptr.*;
                const blen: u64 = entry.value_ptr.data.len;
                if (std.mem.startsWith(u8, name, "model.vision_tower.") or
                    std.mem.startsWith(u8, name, "model.vision_adapter.") or
                    std.mem.startsWith(u8, name, "model.vision_projection."))
                {
                    vis_bytes += blen;
                    vis_count += 1;
                } else {
                    text_bytes += blen;
                    text_count += 1;
                }
            }
        }
        print("  Checkpoint:  {s}\n", .{mdir});
        print("  Shards:      {d}\n", .{reg.shards.len});
        print("  Text trunk:  {d} tensors ({d:.2} GiB BF16)\n", .{ text_count, @as(f64, @floatFromInt(text_bytes)) / gib });
        print("  Vision:      {d} tensors ({d:.2} GiB BF16)\n", .{ vis_count, @as(f64, @floatFromInt(vis_bytes)) / gib });
    }
}

// ============================================================================
// Unit & Live Metal 4.0 GPU Tests (`zig build test-glimmer`)
// ============================================================================

test {
    _ = specs;
    _ = sampler;
    _ = vision_preproc;
    _ = tokenizer;
    _ = prefix_cache;
    _ = server;
}

test "Metal 4.0 glimmer kernels: RMSNorm (centered vs plain), Softcap, M=16 NAX GEMM" {
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);
    if (!fileExistsZ(lib_path)) return error.SkipZigTest;

    const ctx = try metal.MetalCtx.init(lib_path);
    defer ctx.deinit();

    // 1. Centered (1+w) vs Plain (w) RMSNorm parity vs FP64 CPU
    {
        const k_norm = try ctx.getKernel("glimmer_rmsnorm_bf16");
        const H: u32 = 256;
        const rows: u32 = 2;
        var x_buf = try ctx.allocShared(rows * H * 2);
        defer x_buf.deinit();
        var w_buf = try ctx.allocShared(H * 2);
        defer w_buf.deinit();
        var y_buf = try ctx.allocShared(rows * H * 2);
        defer y_buf.deinit();

        const x_s = x_buf.asSlice(u16);
        const w_s = w_buf.asSlice(u16);
        for (0..rows * H) |i| {
            const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 1.7;
            x_s[i] = gemm.f32ToBf16(v);
        }
        for (0..H) |i| {
            const v: f32 = @cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.25;
            w_s[i] = gemm.f32ToBf16(v);
        }

        for ([_]u32{ 1, 0 }) |centered| {
            const p = abi.GlimmerRmsNormParams{
                .rows = rows,
                .dim = H,
                .eps = 1e-5,
                .centered = centered,
            };
            try ctx.begin(false);
            ctx.setBuf(&x_buf, 0, 0);
            ctx.setBuf(&w_buf, 0, 1);
            ctx.setBuf(&y_buf, 0, 2);
            ctx.setParams(abi.GlimmerRmsNormParams, &p, 3);
            ctx.dispatchThreadgroups(k_norm, .{ rows, 1, 1 }, .{ 256, 1, 1 });
            _ = try ctx.commitWait();

            const y_s = y_buf.asSlice(u16);
            for (0..rows) |r| {
                var ss: f64 = 0.0;
                for (0..H) |j| {
                    const xf: f64 = gemm.bf16ToF32(x_s[r * H + j]);
                    ss += xf * xf;
                }
                const inv = 1.0 / @sqrt(ss / @as(f64, H) + 1e-5);
                for (0..H) |j| {
                    const xf: f64 = gemm.bf16ToF32(x_s[r * H + j]);
                    const wf: f64 = gemm.bf16ToF32(w_s[j]);
                    const scale = if (centered != 0) 1.0 + wf else wf;
                    const ref = xf * inv * scale;
                    const got: f64 = gemm.bf16ToF32(y_s[r * H + j]);
                    try std.testing.expect(@abs(got - ref) < 0.03);
                }
            }
        }
    }

    // 2. Output multiplier + tanh softcap kernel parity
    {
        const k_sc = try ctx.getKernel("glimmer_softcap_f32");
        const V: u32 = 512;
        var l_buf = try ctx.allocShared(V * 4);
        defer l_buf.deinit();
        const l_s = l_buf.asSlice(f32);
        var orig: [V]f32 = undefined;
        for (0..V) |i| {
            orig[i] = (@as(f32, @floatFromInt(i)) - 256.0) * 0.45;
            l_s[i] = orig[i];
        }
        const p = abi.GlimmerSoftcapParams{
            .rows = 1,
            .vocab_size = V,
            .output_multiplier = Arch.output_multiplier,
            .final_logit_softcap = Arch.final_logit_softcapping,
        };
        try ctx.begin(false);
        ctx.setBuf(&l_buf, 0, 0);
        ctx.setParams(abi.GlimmerSoftcapParams, &p, 1);
        ctx.dispatchThreadgroups(k_sc, .{ (V + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();

        for (0..V) |i| {
            const ref = 20.0 * std.math.tanh(@as(f64, orig[i]) * @as(f64, Arch.output_multiplier) / 20.0);
            try std.testing.expect(@abs(@as(f64, l_s[i]) - ref) < 1e-4);
        }
    }

    // 3. Zero-barrier 4-SG K-split NAX M=16 GEMM (`glimmer_gemm_bf16_m16_nax`) vs FP64 CPU
    {
        const k_m16 = try ctx.getKernel("glimmer_gemm_bf16_m16_nax");
        const M: u32 = 16;
        const N: u32 = 128;
        const K: u32 = 256;
        var a_buf = try ctx.allocShared(M * K * 2);
        defer a_buf.deinit();
        var b_buf = try ctx.allocShared(N * K * 2);
        defer b_buf.deinit();
        var c_buf = try ctx.allocShared(M * N * 2);
        defer c_buf.deinit();

        const a_s = a_buf.asSlice(u16);
        const b_s = b_buf.asSlice(u16);
        for (0..M * K) |i| a_s[i] = gemm.f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.5);
        for (0..N * K) |i| b_s[i] = gemm.f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.5);

        const p = abi.GlimmerGemmParams{ .M = M, .N = N, .K = K };
        try ctx.begin(false);
        ctx.setBuf(&a_buf, 0, 0);
        ctx.setBuf(&b_buf, 0, 1);
        ctx.setBuf(&c_buf, 0, 2);
        ctx.setParams(abi.GlimmerGemmParams, &p, 3);
        ctx.dispatchThreadgroups(k_m16, .{ (N + 15) / 16, 1, 1 }, .{ 128, 1, 1 });
        _ = try ctx.commitWait();

        const c_s = c_buf.asSlice(u16);
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k_idx| {
                    acc += @as(f64, gemm.bf16ToF32(a_s[m * K + k_idx])) * @as(f64, gemm.bf16ToF32(b_s[n * K + k_idx]));
                }
                const got: f64 = gemm.bf16ToF32(c_s[m * N + n]);
                const err = @abs(got - acc);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 0.08);
    }
}
