//! HTTP/1.1 Server & `/v1/systemone` Wire Protocol for Cloudflare Clef (`engines/clef/`).
//! Implements full Jev / SystemOne / `Cloudflare/clef-flash` wire compatibility:
//!   - `POST /v1/systemone` (`noul`, `choice`, `score`, `"clef-flash"`, `"Cloudflare/clef-flash"`, `"clef-*"` aliases, `Server-Timing`)
//!   - `GET  /v1/models`
//!   - `GET  /health` (with Metal 4.0 NAX + AMX `JointSchemaHead` telemetry)
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;
const engine_mod = @import("engine.zig");
const schema = @import("schema.zig");

pub const max_request_bytes: usize = 8 << 20;

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8018,
    max_ctx: ?u32 = null,
    api_key: []const u8 = "",
};

pub const Timing = struct {
    parse_ms: f64 = 0.0,
    encode_ms: f64 = 0.0,
    gpu_ms: f64 = 0.0,
    head_ms: f64 = 0.0,
    respond_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
};

pub const EvalOutput = struct {
    status: u16,
    json_body: []u8,
    timing: Timing = .{},

    pub fn deinit(self: *EvalOutput, allocator: Allocator) void {
        allocator.free(self.json_body);
        self.* = undefined;
    }
};

fn nowMs() f64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1.0e6;
}

pub fn isClefModelName(served_name: []const u8, candidate: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(candidate, served_name)) return true;
    if (std.ascii.eqlIgnoreCase(candidate, "clef-flash")) return true;
    if (std.ascii.eqlIgnoreCase(candidate, "Cloudflare/clef-flash")) return true;
    if (std.ascii.eqlIgnoreCase(candidate, "clef")) return true;
    if (std.ascii.eqlIgnoreCase(candidate, "Cloudflare/clef")) return true;
    if (candidate.len >= 5 and std.ascii.eqlIgnoreCase(candidate[0..5], "clef-")) return true;
    if (candidate.len >= 16 and std.ascii.eqlIgnoreCase(candidate[0..16], "cloudflare/clef-")) return true;
    return false;
}

fn makeErrorJson(
    allocator: Allocator,
    err_type: []const u8,
    loc: []const []const u8,
    msg: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"detail\":[{\"type\":");
    try schema.writeJsonQuoted(&out, allocator, err_type);
    try out.appendSlice(allocator, ",\"loc\":[");
    for (loc, 0..) |part, i| {
        if (i > 0) try out.append(allocator, ',');
        try schema.writeJsonQuoted(&out, allocator, part);
    }
    try out.appendSlice(allocator, "],\"msg\":");
    try schema.writeJsonQuoted(&out, allocator, msg);
    try out.appendSlice(allocator, "}]}\n");
    return out.toOwnedSlice(allocator);
}

pub fn evaluateSystemOneBytes(
    allocator: Allocator,
    eng: *engine_mod.Engine,
    raw_body: []const u8,
    max_ctx_override: ?u32,
) !EvalOutput {
    const t0 = nowMs();
    var timing: Timing = .{};

    var arena_inst = std.heap.ArenaAllocator.init(allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, arena, raw_body, .{}) catch {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "json_invalid", &.{"body"}, "Invalid JSON request body"),
            .timing = timing,
        };
    };
    defer parsed.deinit();
    const t1 = nowMs();
    timing.parse_ms = t1 - t0;

    if (parsed.value != .object) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "model_attributes_type", &.{"body"}, "Input should be a valid JSON object"),
            .timing = timing,
        };
    }

    const req_obj = parsed.value.object;
    const model_v = req_obj.get("model") orelse {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "model" }, "Field required"),
            .timing = timing,
        };
    };
    if (model_v != .string or model_v.string.len == 0) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "string_type", &.{ "body", "model" }, "Input should be a non-empty string"),
            .timing = timing,
        };
    }
    if (!isClefModelName(eng.served_name, model_v.string)) {
        return .{
            .status = 404,
            .json_body = try makeErrorJson(allocator, "model_not_found", &.{ "body", "model" }, "Unknown Clef model identifier"),
            .timing = timing,
        };
    }

    const max_len: usize = @min(max_ctx_override orelse eng.max_ctx, eng.max_ctx);
    var rec = schema.encodeSystemOneObject(arena, &eng.tok, req_obj, max_len, null) catch |err| {
        const msg = switch (err) {
            error.MissingState => "state is required",
            error.MissingQuestions, error.EmptyQuestions => "at least one question is required",
            error.MissingQuestionType, error.InvalidQuestionType, error.UnknownQuestionType => "question type must be noul, choice, or score",
            error.MissingCriteria, error.InvalidChoiceCriteria, error.InvalidScoreCriteria, error.InvalidNoulCriteria => "invalid or empty question criteria",
            error.SchemaExceedsMaxLength => "schema exceeds configured context length",
            error.MediaInputsNotSupportedYet => "images/videos require vision encoder pipeline; text/JSON state supported",
            else => "invalid systemone request schema",
        };
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, msg),
            .timing = timing,
        };
    };
    const t2 = nowMs();
    timing.encode_ms = t2 - t1;

    const eval_res = try eng.evaluateRecord(arena, &rec);
    timing.gpu_ms = eval_res.gpu_ms;
    timing.head_ms = eval_res.head_ms;

    const t3 = nowMs();
    const body = try schema.formatSystemOneResponse(allocator, &rec, eval_res.logits);
    const t4 = nowMs();
    timing.respond_ms = t4 - t3;
    timing.total_ms = t4 - t0;

    return .{
        .status = 200,
        .json_body = body,
        .timing = timing,
    };
}

pub const Server = struct {
    allocator: Allocator,
    cfg: ServerConfig,
    eng: *engine_mod.Engine,

    pub fn init(allocator: Allocator, cfg: ServerConfig, eng: *engine_mod.Engine) Server {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .eng = eng,
        };
    }

    pub fn serve(self: *Server, io: std.Io) !void {
        const address = try std.Io.net.IpAddress.parse(self.cfg.host, self.cfg.port);
        var listener = try address.listen(io, .{ .reuse_address = true });
        defer listener.deinit(io);

        std.debug.print(
            "kiln clef listening on {f} (model={s}, layers={d}, d_model={d}, head_width={d}, max_ctx={d})\n",
            .{
                listener.socket.address,
                self.eng.served_name,
                self.eng.arch.n_layers,
                self.eng.arch.d_model,
                self.eng.head.cfg.width,
                self.eng.max_ctx,
            },
        );

        const ConnCtx = struct {
            srv: *Server,
            io: std.Io,
        };
        var cctx: ConnCtx = .{ .srv = self, .io = io };

        while (true) {
            const stream = listener.accept(io) catch |err| switch (err) {
                error.ConnectionAborted => continue,
                else => return err,
            };
            const t = std.Thread.spawn(.{}, handleStream, .{ &cctx, stream }) catch {
                stream.close(io);
                continue;
            };
            t.detach();
        }
    }

    fn handleStream(cctx: anytype, stream: std.Io.net.Stream) void {
        defer stream.close(cctx.io);
        const fd = stream.socket.handle;

        var arena = std.heap.ArenaAllocator.init(cctx.srv.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        var raw: std.ArrayList(u8) = .empty;
        var tmp: [16384]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = c.recv(fd, &tmp, tmp.len, 0);
            if (n <= 0) return;
            raw.appendSlice(alloc, tmp[0..@intCast(n)]) catch return;
            if (raw.items.len > max_request_bytes) {
                writeHttpJson(fd, 413, "Payload Too Large", null, "{\"error\":\"PayloadTooLarge\"}\n");
                return;
            }
            if (header_end == null) {
                if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(raw.items[0..pos]);
                }
            }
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
        const target = parts.next() orelse return;
        const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;

        cctx.srv.dispatchPreRead(fd, method, path, head, body);
    }

    pub fn dispatchPreRead(
        self: *Server,
        fd: c.fd_t,
        method: []const u8,
        path: []const u8,
        raw_headers: []const u8,
        body: []const u8,
    ) void {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const alloc = arena_state.allocator();

        if (std.mem.eql(u8, path, "/health")) {
            if (!std.mem.eql(u8, method, "GET")) {
                writeMethodNotAllowed(fd, "GET");
                return;
            }
            var out: std.Io.Writer.Allocating = .init(alloc);
            std.json.Stringify.value(.{
                .status = "ready",
                .model = self.eng.served_name,
                .engine = .{
                    .runtime = "kiln-metal4-nax-clef",
                    .device = self.eng.ctx.deviceName(),
                    .layers = self.eng.arch.n_layers,
                    .d_model = self.eng.arch.d_model,
                    .head_width = self.eng.head.cfg.width,
                    .total_requests = self.eng.total_requests,
                    .last_gpu_ms = self.eng.last_gpu_ms,
                    .last_head_ms = self.eng.last_head_ms,
                },
            }, .{}, &out.writer) catch return;
            out.writer.writeByte('\n') catch return;
            writeHttpJson(fd, 200, "OK", null, out.written());
            return;
        }

        if (std.mem.eql(u8, path, "/v1/models")) {
            if (!std.mem.eql(u8, method, "GET")) {
                writeMethodNotAllowed(fd, "GET");
                return;
            }
            if (!self.checkAuthorized(raw_headers, fd)) return;
            var out: std.Io.Writer.Allocating = .init(alloc);
            const ModelEntry = struct {
                name: []const u8,
                id: []const u8,
                object: []const u8 = "model",
                modality: []const u8 = "decision",
                description: []const u8,
            };
            const list = [_]ModelEntry{
                .{
                    .name = "clef-flash",
                    .id = "clef-flash",
                    .description = "Cloudflare Clef-Flash 9B joint-schema typed decision model (zero text generation).",
                },
                .{
                    .name = "Cloudflare/clef-flash",
                    .id = "Cloudflare/clef-flash",
                    .description = "HuggingFace canonical alias for clef-flash on this server.",
                },
            };
            std.json.Stringify.value(.{
                .object = "list",
                .models = list,
                .data = list,
            }, .{}, &out.writer) catch return;
            out.writer.writeByte('\n') catch return;
            writeHttpJson(fd, 200, "OK", null, out.written());
            return;
        }

        if (std.mem.eql(u8, path, "/v1/systemone")) {
            if (!std.mem.eql(u8, method, "POST")) {
                writeMethodNotAllowed(fd, "POST");
                return;
            }
            if (body.len > 0 and !hasJsonContentType(raw_headers)) {
                if (!self.checkAuthorized(raw_headers, fd)) return;
                const err_body = makeErrorJson(alloc, "model_attributes_type", &.{"body"}, "Content-Type must be application/json") catch return;
                writeHttpJson(fd, 422, "Unprocessable Entity", null, err_body);
                return;
            }
            if (!self.checkAuthorized(raw_headers, fd)) return;

            var res = evaluateSystemOneBytes(self.allocator, self.eng, body, self.cfg.max_ctx) catch {
                writeHttpJson(fd, 500, "Internal Server Error", null, "{\"error\":\"InferenceFailed\"}\n");
                return;
            };
            defer res.deinit(self.allocator);

            var st_buf: [256]u8 = undefined;
            const st_hdr = std.fmt.bufPrint(
                &st_buf,
                "parse;dur={d:.3}, encode;dur={d:.3}, gpu;dur={d:.3}, head;dur={d:.3}, respond;dur={d:.3}, total;dur={d:.3}",
                .{
                    res.timing.parse_ms,
                    res.timing.encode_ms,
                    res.timing.gpu_ms,
                    res.timing.head_ms,
                    res.timing.respond_ms,
                    res.timing.total_ms,
                },
            ) catch null;

            const status_text = switch (res.status) {
                200 => "OK",
                404 => "Not Found",
                422 => "Unprocessable Entity",
                else => "Error",
            };
            writeHttpJson(fd, res.status, status_text, st_hdr, res.json_body);
            return;
        }

        writeHttpJson(fd, 404, "Not Found", null, "{\"error\":\"NotFound\"}\n");
    }

    fn checkAuthorized(self: *const Server, headers: []const u8, fd: c.fd_t) bool {
        if (self.cfg.api_key.len == 0) return true;
        var lines = std.mem.splitSequence(u8, headers, "\r\n");
        _ = lines.next();
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const name = std.mem.trim(u8, line[0..colon], " \t");
            if (std.ascii.eqlIgnoreCase(name, "Authorization")) {
                const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
                if (val.len > 7 and std.ascii.eqlIgnoreCase(val[0..7], "Bearer ")) {
                    const tok = std.mem.trim(u8, val[7..], " \t");
                    if (std.mem.eql(u8, tok, self.cfg.api_key)) return true;
                }
            }
        }
        writeHttpJson(fd, 401, "Unauthorized", null, "{\"error\":\"Unauthorized\"}\n");
        return false;
    }
};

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

fn hasJsonContentType(headers: []const u8) bool {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "Content-Type")) {
            const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            return schema.containsAsciiIgnoreCase(val, "application/json");
        }
    }
    return true;
}

fn writeMethodNotAllowed(fd: c.fd_t, allow: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const body = "{\"error\":\"MethodNotAllowed\"}\n";
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 405 Method Not Allowed\r\nAllow: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ allow, body.len },
    ) catch return;
    _ = c.write(fd, hdr.ptr, hdr.len);
    _ = c.write(fd, body.ptr, body.len);
}

fn writeHttpJson(fd: c.fd_t, status: u16, status_text: []const u8, server_timing: ?[]const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = if (server_timing) |st|
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nServer-Timing: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, status_text, st, body.len },
        ) catch return
    else
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, status_text, body.len },
        ) catch return;
    _ = c.write(fd, hdr.ptr, hdr.len);
    _ = c.write(fd, body.ptr, body.len);
}

test "Clef model alias matcher accepts clef-flash and Cloudflare/clef-flash" {
    try std.testing.expect(isClefModelName("clef-flash", "clef-flash"));
    try std.testing.expect(isClefModelName("clef-flash", "Cloudflare/clef-flash"));
    try std.testing.expect(isClefModelName("clef-flash", "clef-latest"));
    try std.testing.expect(!isClefModelName("clef-flash", "jev-latest"));
    try std.testing.expect(!isClefModelName("clef-flash", "jevos-v4"));
}
