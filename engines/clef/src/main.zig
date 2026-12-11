//! Cloudflare Clef Decision Engine CLI & Test Entry Point (`kiln clef <serve|decide|bench>`).
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;

pub const tokenizer = @import("tokenizer.zig");
pub const schema = @import("schema.zig");
pub const joint_head = @import("joint_head.zig");
pub const engine = @import("engine.zig");
pub const server = @import("server.zig");

const help_text =
    \\Usage: kiln clef <subcommand> [options]
    \\
    \\Subcommands:
    \\  serve      Start HTTP/1.1 Clef decision server exposing POST /v1/systemone, GET /v1/models, GET /health
    \\             --model <DIR>  [--host 127.0.0.1] [--port 8018] [--ctx 8192] [--name clef-flash]
    \\  decide     Evaluate a JSON /v1/systemone request file and write response JSON (create-only --output)
    \\             <REQUEST.json> --model <DIR> [--output FILE] [--ctx 8192] [--name clef-flash]
    \\  bench      Benchmark joint multi-question (`noul` + `choice` + `score`) Metal 4.0 NAX + AMX latency
    \\             --model <DIR> [--runs 10] [--ctx 8192]
    \\
;

pub fn resolveMetallibPath(io: std.Io, arena: Allocator) ![:0]u8 {
    const exe_dir = try std.process.executableDirPathAlloc(io, arena);
    const beside_exe = try std.fs.path.joinZ(arena, &.{ exe_dir, "kiln_clef.metallib" });
    var st: c.Stat = undefined;
    if (c.stat(beside_exe.ptr, &st) == 0) return beside_exe;
    return arena.dupeSentinel(u8, "zig-out/bin/kiln_clef.metallib", 0);
}

pub fn runWithArgs(init: std.process.Init, args: []const [:0]const u8) !void {
    const io = init.io;
    const allocator = init.gpa;
    const arena = init.arena.allocator();

    var stdout_buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout.interface;

    if (args.len < 2 or isHelp(args[1])) {
        try out.writeAll(help_text);
        return out.flush();
    }

    const sub = args[1];
    const metallib = try resolveMetallibPath(io, arena);

    if (std.mem.eql(u8, sub, "serve")) {
        var model_dir: ?[]const u8 = envOpt("KILN_CLEF_MODEL") orelse envOpt("CLEF_MODEL_DIR");
        var host: []const u8 = "127.0.0.1";
        var port: u16 = 8018;
        var ctx_len: u32 = 8192;
        var name_override: ?[]const u8 = null;

        var i: usize = 2;
        while (i < args.len) : (i += 2) {
            if (isHelp(args[i])) {
                try out.writeAll(help_text);
                return out.flush();
            }
            if (i + 1 >= args.len) return error.MissingFlagValue;
            const flag = args[i];
            const val = args[i + 1];
            if (std.mem.eql(u8, flag, "--model") or std.mem.eql(u8, flag, "--model-dir")) {
                model_dir = val;
            } else if (std.mem.eql(u8, flag, "--host")) {
                host = val;
            } else if (std.mem.eql(u8, flag, "--port")) {
                port = try std.fmt.parseInt(u16, val, 10);
            } else if (std.mem.eql(u8, flag, "--ctx")) {
                ctx_len = try std.fmt.parseInt(u32, val, 10);
            } else if (std.mem.eql(u8, flag, "--name")) {
                name_override = val;
            } else return error.UnknownFlag;
        }

        const mdir = model_dir orelse return error.MissingModelPath;
        var eng = try engine.Engine.init(allocator, metallib, mdir, .{
            .max_ctx = ctx_len,
            .model_name_override = name_override,
        });
        defer eng.deinit();

        var srv = server.Server.init(allocator, .{
            .host = host,
            .port = port,
            .max_ctx = ctx_len,
            .api_key = envOpt("CLEF_API_KEY") orelse envOpt("JEV_API_KEY") orelse "",
        }, &eng);
        return srv.serve(io);
    }

    if (std.mem.eql(u8, sub, "decide")) {
        var req_path: ?[]const u8 = null;
        var out_path: ?[]const u8 = null;
        var model_dir: ?[]const u8 = envOpt("KILN_CLEF_MODEL") orelse envOpt("CLEF_MODEL_DIR");
        var ctx_len: u32 = 8192;
        var name_override: ?[]const u8 = null;

        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (isHelp(arg)) {
                try out.writeAll(help_text);
                return out.flush();
            }
            if (std.mem.eql(u8, arg, "--model") or std.mem.eql(u8, arg, "--model-dir")) {
                i += 1;
                if (i >= args.len) return error.MissingFlagValue;
                model_dir = args[i];
            } else if (std.mem.eql(u8, arg, "--output")) {
                i += 1;
                if (i >= args.len) return error.MissingFlagValue;
                out_path = args[i];
            } else if (std.mem.eql(u8, arg, "--ctx")) {
                i += 1;
                if (i >= args.len) return error.MissingFlagValue;
                ctx_len = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, arg, "--name")) {
                i += 1;
                if (i >= args.len) return error.MissingFlagValue;
                name_override = args[i];
            } else if (!std.mem.startsWith(u8, arg, "--") and req_path == null) {
                req_path = arg;
            } else return error.UnknownFlag;
        }

        const rpath = req_path orelse return error.MissingRequestFile;
        const mdir = model_dir orelse return error.MissingModelPath;
        const raw_req = try readFileAll(allocator, rpath);
        defer allocator.free(raw_req);

        var eng = try engine.Engine.init(allocator, metallib, mdir, .{
            .max_ctx = ctx_len,
            .model_name_override = name_override,
        });
        defer eng.deinit();

        var res = try server.evaluateSystemOneBytes(allocator, &eng, raw_req, ctx_len);
        defer res.deinit(allocator);
        if (res.status != 200) {
            std.debug.print("kiln clef: {s}\n", .{res.json_body});
            return error.InvalidSystemOneRequest;
        }

        if (out_path) |op| {
            const trimmed = std.mem.trimEnd(u8, res.json_body, "\r\n");
            try writeFileExclusive(allocator, op, trimmed);
            return;
        }
        try out.writeAll(res.json_body);
        return out.flush();
    }

    if (std.mem.eql(u8, sub, "bench")) {
        var model_dir: ?[]const u8 = envOpt("KILN_CLEF_MODEL") orelse envOpt("CLEF_MODEL_DIR");
        var runs: usize = 10;
        var ctx_len: u32 = 8192;

        var i: usize = 2;
        while (i < args.len) : (i += 2) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            const flag = args[i];
            const val = args[i + 1];
            if (std.mem.eql(u8, flag, "--model") or std.mem.eql(u8, flag, "--model-dir")) {
                model_dir = val;
            } else if (std.mem.eql(u8, flag, "--runs")) {
                runs = try std.fmt.parseInt(usize, val, 10);
            } else if (std.mem.eql(u8, flag, "--ctx")) {
                ctx_len = try std.fmt.parseInt(u32, val, 10);
            } else return error.UnknownFlag;
        }

        const mdir = model_dir orelse return error.MissingModelPath;
        var eng = try engine.Engine.init(allocator, metallib, mdir, .{
            .max_ctx = ctx_len,
        });
        defer eng.deinit();

        const sample_req =
            \\{"model":"clef-flash","state":{"message":"Our checkout started returning 502 errors and customer orders are blocked.","invoice":{"vendor":"Acme","total":1250.0,"currency":"USD","status":"overdue"}},"questions":{"department":{"type":"choice","instructions":"Which team should handle the message?","criteria":{"billing":"Payments or invoices","technical":"Bugs or outages"}},"urgency":{"type":"score","criteria":["Can wait","This week","Today"]},"outage":{"type":"noul","instructions":"Is a service down?"}}}
        ;

        {
            var w = try server.evaluateSystemOneBytes(allocator, &eng, sample_req, ctx_len);
            w.deinit(allocator);
        }

        var total_ms: f64 = 0.0;
        var gpu_ms: f64 = 0.0;
        var head_ms: f64 = 0.0;
        var min_ms: f64 = std.math.inf(f64);
        var last_json: []u8 = &.{};
        defer if (last_json.len > 0) allocator.free(last_json);

        for (0..runs) |r| {
            var res = try server.evaluateSystemOneBytes(allocator, &eng, sample_req, ctx_len);
            total_ms += res.timing.total_ms;
            gpu_ms += res.timing.gpu_ms;
            head_ms += res.timing.head_ms;
            min_ms = @min(min_ms, res.timing.total_ms);
            if (r + 1 == runs) {
                last_json = try allocator.dupe(u8, res.json_body);
            }
            res.deinit(allocator);
        }

        const denom = @as(f64, @floatFromInt(@max(runs, 1)));
        try std.json.Stringify.value(.{
            .model = eng.served_name,
            .device = eng.ctx.deviceName(),
            .runs = runs,
            .mean_total_ms = total_ms / denom,
            .mean_gpu_ms = gpu_ms / denom,
            .mean_head_ms = head_ms / denom,
            .min_total_ms = min_ms,
        }, .{ .whitespace = .indent_2 }, out);
        try out.writeByte('\n');
        if (last_json.len > 0) {
            try out.print("sample_response: {s}", .{last_json});
        }
        return out.flush();
    }

    return error.UnknownSubcommand;
}

fn readFileAll(allocator: Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.FileOpenFailed;
    defer _ = c.close(fd);
    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0 or st.size < 0) return error.FileStatFailed;
    const len: usize = @intCast(st.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < len) {
        const n = c.read(fd, buf[off..].ptr, len - off);
        if (n <= 0) return error.FileReadFailed;
        off += @intCast(n);
    }
    return buf;
}

fn writeFileExclusive(allocator: Allocator, path: []const u8, content: []const u8) !void {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(c.mode_t, 0o644));
    if (fd < 0) return error.OutputFileAlreadyExists;
    defer _ = c.close(fd);
    var off: usize = 0;
    while (off < content.len) {
        const n = c.write(fd, content[off..].ptr, content.len - off);
        if (n <= 0) return error.FileWriteFailed;
        off += @intCast(n);
    }
    const nl = "\n";
    _ = c.write(fd, nl.ptr, 1);
}

fn envOpt(name: [*:0]const u8) ?[]const u8 {
    const raw = c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

test {
    _ = tokenizer;
    _ = schema;
    _ = joint_head;
    _ = engine;
    _ = server;
}

test "clef: optional live Metal 4.0 model parity when KILN_TEST_CLEF_MODEL is set" {
    const mdir = envOpt("KILN_TEST_CLEF_MODEL") orelse return error.SkipZigTest;
    const opts = @import("test_options");
    const metallib_z = try std.testing.allocator.dupeSentinel(u8, opts.metallib, 0);
    defer std.testing.allocator.free(metallib_z);

    var eng = try engine.Engine.init(std.testing.allocator, metallib_z, mdir, .{ .max_ctx = 4096 });
    defer eng.deinit();

    const req =
        \\{"model":"Cloudflare/clef-flash","state":{"message":"Our checkout started returning 502 errors and customer orders are blocked.","invoice":{"vendor":"Acme","total":1250.0,"currency":"USD","status":"overdue"}},"questions":{"department":{"type":"choice","instructions":"Which team should handle the message?","criteria":{"billing":"Payments or invoices","technical":"Bugs or outages"}},"outage":{"type":"noul","instructions":"Is a service down?"},"large_invoice":{"type":"noul","instructions":"Is the invoice total above 1000 USD?"}}}
    ;
    var res = try server.evaluateSystemOneBytes(std.testing.allocator, &eng, req, 4096);
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(u16, 200), res.status);
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, res.json_body, .{});
    defer parsed.deinit();

    const answers = parsed.value.object.get("answers").?.object;
    const dept = answers.get("department").?.object.get("choice").?.string;
    const outage_p = answers.get("outage").?.object.get("noul").?.float;
    const large_p = answers.get("large_invoice").?.object.get("noul").?.float;

    try std.testing.expectEqualStrings("technical", dept);
    try std.testing.expect(outage_p > 0.80);
    try std.testing.expect(large_p > 0.80);
}
