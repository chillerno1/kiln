//! OpenAI-Compatible Concurrent HTTP/1.1 + SSE Server for Muse Glimmer 1.5 30B.
//!
//! Supports:
//!   - `GET  /health`
//!   - `GET  /v1/status`
//!   - `GET  /v1/models`
//!   - `POST /v1/chat/completions` (streaming SSE & non-streaming, reasoning `to=self`,
//!     commentary/user content, `<atem:function_calls>` tool calls, multimodal `image_url`,
//!     JSON schema `response_format`, `reasoning_effort`, mid-prefill disconnect cancellation)
//!   - `POST /v1/completions` (raw text or token-ID completion, streaming & non-streaming)
//!   - `POST /tokenize` and `POST /v1/token/encode`
//!   - `dispatchPreRead(...)` for `kiln serve` unified multi-model gateway (`engines/gateway.zig`)
const std = @import("std");
const Allocator = std.mem.Allocator;
const specs = @import("specs.zig");
const tokenizer = @import("tokenizer.zig");
const sampler_mod = @import("sampler.zig");
const engine_mod = @import("engine.zig");
const vp = @import("vision_preproc.zig");

const Arch = specs.Arch;

const c = struct {
    pub const AF_INET: c_int = 2;
    pub const SOCK_STREAM: c_int = 1;
    pub const IPPROTO_TCP: c_int = 6;
    pub const TCP_NODELAY: c_int = 0x01;
    pub const SOL_SOCKET: c_int = 0xffff;
    pub const SO_REUSEADDR: c_int = 0x0004;
    pub const SO_SNDTIMEO: c_int = 0x1005;
    pub const SO_NOSIGPIPE: c_int = 0x1022;
    pub const EINTR: c_int = 4;
    pub const socklen_t = u32;

    pub const Timeval = extern struct {
        tv_sec: isize = 0,
        tv_usec: i32 = 0,
    };

    pub const InAddr = extern struct {
        s_addr: u32 = 0,
    };

    pub const struct_sockaddr_in = extern struct {
        sin_len: u8 = @sizeOf(struct_sockaddr_in),
        sin_family: u8 = 2,
        sin_port: u16 = 0,
        sin_addr: InAddr = .{},
        sin_zero: [8]u8 = @splat(0),
    };

    pub extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
    pub extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: socklen_t) c_int;
    pub extern "c" fn bind(fd: c_int, addr: *const anyopaque, addrlen: socklen_t) c_int;
    pub extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
    pub extern "c" fn accept(fd: c_int, addr: ?*anyopaque, addrlen: ?*socklen_t) c_int;
    pub extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
    pub extern "c" fn read(fd: c_int, buf: [*]u8, nbyte: usize) isize;
    pub extern "c" fn write(fd: c_int, buf: [*]const u8, nbyte: usize) isize;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn time(tloc: ?*i64) i64;
    pub extern "c" fn __error() *c_int;
};

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_name: []const u8 = Arch.default_model_id,
    spec_mode: specs.SpecMode = .dflash2,
    default_temperature: f32 = 1.0,
    default_top_p: f32 = 0.95,
    default_top_k: u32 = 64,
    default_repetition_penalty: f32 = 1.0,
    default_presence_penalty: f32 = 0.0,
    default_effort: tokenizer.ReasoningEffort = .xhigh,
    max_image_tokens: u32 = specs.VisionArch.default_max_image_tokens,
};

pub const DeltaKind = enum {
    reasoning,
    content,
};

pub const EmittedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *EmittedToolCall, allocator: Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

// ============================================================================
// Muse Glimmer 1.5 Streaming Recipient Protocol Parser
// ============================================================================
//
// After `<|start|>assistant`, the model emits messages in the protocol:
//   ` to=self<|message|>...reasoning...<|eom|>`
//   `<|start|>assistant to=commentary<|message|>...update...<|eom|>`
//   `<|start|>assistant to=<func><|message|><atem:function_calls>...</atem:function_calls><|eom|>`
//   `<|start|>assistant to=user<|message|>...final answer...<|eot|>`
//
// This parser routes `to=self` -> `.reasoning`, `to=commentary`/`to=user` -> `.content`,
// and any tool recipient -> buffered `<atem:function_calls>` parsed into OpenAI `tool_calls`.
// Incomplete multi-byte UTF-8 sequences split across BPE tokens are buffered so every emitted
// SSE chunk is guaranteed valid UTF-8.

pub const RecipientStreamParser = struct {
    pub const EmitTextFn = *const fn (ctx: *anyopaque, kind: DeltaKind, utf8_text: []const u8) anyerror!void;
    pub const EmitToolFn = *const fn (ctx: *anyopaque, name: []const u8, arguments_json: []const u8) anyerror!void;

    pub const State = enum {
        header,
        reasoning,
        content,
        tool_body,
        between,
        done,
    };

    allocator: Allocator,
    state: State = .header,
    emit_ctx: *anyopaque,
    emit_text_fn: EmitTextFn,
    emit_tool_fn: EmitToolFn,

    header_buf: [128]u8 = undefined,
    header_len: usize = 0,
    tool_recipient: [128]u8 = undefined,
    tool_recipient_len: usize = 0,
    tool_buf: std.ArrayList(u8) = .empty,

    utf8_tail: [4]u8 = undefined,
    utf8_tail_len: usize = 0,

    pub fn init(
        allocator: Allocator,
        emit_ctx: *anyopaque,
        emit_text_fn: EmitTextFn,
        emit_tool_fn: EmitToolFn,
    ) RecipientStreamParser {
        return .{
            .allocator = allocator,
            .emit_ctx = emit_ctx,
            .emit_text_fn = emit_text_fn,
            .emit_tool_fn = emit_tool_fn,
        };
    }

    pub fn deinit(self: *RecipientStreamParser) void {
        self.tool_buf.deinit(self.allocator);
    }

    /// Feed a single generated token ID. Returns `false` when `<|eot|>` / `<|end_of_text|>` ends the turn.
    pub fn feedToken(self: *RecipientStreamParser, tok: *const tokenizer.Tokenizer, id: u32) !bool {
        if (self.state == .done) return false;
        switch (id) {
            Arch.eos_token_id, Arch.eot_token_id => {
                try self.finish();
                return false;
            },
            Arch.eom_token_id => {
                try self.flushActiveBlock();
                self.header_len = 0;
                self.state = .between;
                return true;
            },
            Arch.start_token_id => {
                try self.flushActiveBlock();
                self.header_len = 0;
                self.state = .header;
                return true;
            },
            Arch.message_token_id => {
                if (self.state == .header or self.state == .between) {
                    self.resolveHeaderAndEnterBody();
                } else {
                    try self.flushActiveBlock();
                    self.header_len = 0;
                    self.state = .content;
                }
                return true;
            },
            else => {
                if (tok.isSpecialToken(id)) return true;
                const piece = tok.decodeTokenBytes(id);
                if (piece.len == 0) return true;
                try self.feedRawBytes(piece);
                return true;
            },
        }
    }

    /// Feed decoded non-special bytes directly (also used in unit tests).
    pub fn feedRawBytes(self: *RecipientStreamParser, bytes: []const u8) !void {
        if (bytes.len == 0 or self.state == .done) return;
        switch (self.state) {
            .between => {
                // Model started writing header without emitting `<|start|>` again
                self.header_len = 0;
                self.state = .header;
                try self.appendHeaderBytes(bytes);
            },
            .header => try self.appendHeaderBytes(bytes),
            .reasoning => try self.emitUtf8Safe(.reasoning, bytes),
            .content => try self.emitUtf8Safe(.content, bytes),
            .tool_body => try self.tool_buf.appendSlice(self.allocator, bytes),
            .done => {},
        }
    }

    pub fn finish(self: *RecipientStreamParser) !void {
        if (self.state == .done) return;
        try self.flushActiveBlock();
        if (self.state == .header and self.header_len > 0) {
            // If truncated before `<|message|>`, do not leak ` to=self` syntax; only emit if it does not look like a header.
            const hdr = std.mem.trim(u8, self.header_buf[0..self.header_len], " \t\r\n");
            if (hdr.len > 0 and !std.mem.startsWith(u8, hdr, "to=") and !std.mem.startsWith(u8, hdr, "assistant")) {
                try self.emitUtf8Safe(.content, self.header_buf[0..self.header_len]);
                try self.flushUtf8Tail(.content);
            }
            self.header_len = 0;
        }
        self.state = .done;
    }

    fn appendHeaderBytes(self: *RecipientStreamParser, bytes: []const u8) !void {
        if (self.header_len + bytes.len <= self.header_buf.len) {
            @memcpy(self.header_buf[self.header_len .. self.header_len + bytes.len], bytes);
            self.header_len += bytes.len;
        } else {
            // Fallback: unexpected non-header text without `<|message|>` -> stream directly as content!
            const prev = self.header_buf[0..self.header_len];
            self.header_len = 0;
            self.state = .content;
            if (prev.len > 0) try self.emitUtf8Safe(.content, prev);
            try self.emitUtf8Safe(.content, bytes);
        }
    }

    fn resolveHeaderAndEnterBody(self: *RecipientStreamParser) void {
        const raw = std.mem.trim(u8, self.header_buf[0..self.header_len], " \t\r\n");
        self.header_len = 0;

        var recipient: []const u8 = "";
        if (std.mem.indexOf(u8, raw, "to=")) |idx| {
            recipient = std.mem.trim(u8, raw[idx + 3 ..], " \t\r\n");
        } else if (std.mem.eql(u8, raw, "self")) {
            recipient = "self";
        } else if (std.mem.eql(u8, raw, "user") or std.mem.eql(u8, raw, "commentary") or std.mem.eql(u8, raw, "assistant") or raw.len == 0) {
            recipient = "user";
        } else {
            recipient = raw;
        }

        if (std.mem.eql(u8, recipient, "self")) {
            self.state = .reasoning;
        } else if (recipient.len == 0 or std.mem.eql(u8, recipient, "user") or std.mem.eql(u8, recipient, "commentary")) {
            self.state = .content;
        } else {
            const copy_len = @min(recipient.len, self.tool_recipient.len);
            @memcpy(self.tool_recipient[0..copy_len], recipient[0..copy_len]);
            self.tool_recipient_len = copy_len;
            self.tool_buf.clearRetainingCapacity();
            self.state = .tool_body;
        }
    }

    fn flushActiveBlock(self: *RecipientStreamParser) !void {
        switch (self.state) {
            .reasoning => try self.flushUtf8Tail(.reasoning),
            .content => try self.flushUtf8Tail(.content),
            .tool_body => {
                const body = std.mem.trim(u8, self.tool_buf.items, " \t\r\n");
                if (body.len > 0) {
                    const fallback = self.tool_recipient[0..self.tool_recipient_len];
                    var parsed = try tokenizer.parseAtemCall(self.allocator, body, fallback);
                    defer parsed.deinit(self.allocator);
                    try self.emit_tool_fn(self.emit_ctx, parsed.name, parsed.arguments_json);
                }
                self.tool_buf.clearRetainingCapacity();
                self.tool_recipient_len = 0;
            },
            else => {},
        }
    }

    fn emitUtf8Safe(self: *RecipientStreamParser, kind: DeltaKind, incoming: []const u8) !void {
        var combined_stack: [512]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |hb| self.allocator.free(hb);

        const data: []const u8 = if (self.utf8_tail_len == 0)
            incoming
        else blk: {
            const total = self.utf8_tail_len + incoming.len;
            if (total <= combined_stack.len) {
                @memcpy(combined_stack[0..self.utf8_tail_len], self.utf8_tail[0..self.utf8_tail_len]);
                @memcpy(combined_stack[self.utf8_tail_len..total], incoming);
                self.utf8_tail_len = 0;
                break :blk combined_stack[0..total];
            } else {
                const hb = try self.allocator.alloc(u8, total);
                heap_buf = hb;
                @memcpy(hb[0..self.utf8_tail_len], self.utf8_tail[0..self.utf8_tail_len]);
                @memcpy(hb[self.utf8_tail_len..total], incoming);
                self.utf8_tail_len = 0;
                break :blk hb;
            }
        };

        const valid_end = utf8ValidPrefixLen(data);
        if (valid_end > 0) {
            try self.emit_text_fn(self.emit_ctx, kind, data[0..valid_end]);
        }
        const rem = data.len - valid_end;
        if (rem > 0) {
            const keep = @min(rem, self.utf8_tail.len);
            @memcpy(self.utf8_tail[0..keep], data[valid_end .. valid_end + keep]);
            self.utf8_tail_len = keep;
        }
    }

    fn flushUtf8Tail(self: *RecipientStreamParser, kind: DeltaKind) !void {
        if (self.utf8_tail_len > 0) {
            // Emit replacement U+FFFD if trailing bytes are genuinely invalid UTF-8
            const slice = self.utf8_tail[0..self.utf8_tail_len];
            self.utf8_tail_len = 0;
            if (std.unicode.utf8ValidateSlice(slice)) {
                try self.emit_text_fn(self.emit_ctx, kind, slice);
            } else {
                try self.emit_text_fn(self.emit_ctx, kind, "\xEF\xBF\xBD");
            }
        }
    }
};

fn utf8ValidPrefixLen(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    // Check last 1..3 bytes for an incomplete trailing multi-byte UTF-8 sequence.
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const idx = bytes.len - back;
        const b = bytes[idx];
        if ((b & 0xC0) == 0x80) continue; // continuation byte, keep scanning backwards
        const expected: usize = if (b < 0x80)
            1
        else if ((b & 0xE0) == 0xC0)
            2
        else if ((b & 0xF0) == 0xE0)
            3
        else if ((b & 0xF8) == 0xF0)
            4
        else
            1;
        if (back < expected) return idx;
        return bytes.len;
    }
    return bytes.len;
}

// ============================================================================
// Socket Helpers (Non-Blocking Disconnect Detection + Complete Writes)
// ============================================================================

pub fn isSocketClosed(fd: c_int) bool {
    if (fd < 0) return true;
    var pfd = [1]std.c.pollfd{.{
        .fd = fd,
        .events = std.c.POLL.IN,
        .revents = 0,
    }};
    const rc = std.c.poll(&pfd, 1, 0);
    if (rc < 0) {
        const err = std.c._errno().*;
        return err != @backingInt(std.c.E.INTR);
    }
    if (rc == 0) return false;
    if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.NVAL)) != 0) return true;
    if ((pfd[0].revents & (std.c.POLL.IN | std.c.POLL.HUP)) != 0) {
        var peek_byte: [1]u8 = undefined;
        const n = std.c.recv(fd, &peek_byte, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
        if (n == 0) return true;
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.AGAIN) or err == @backingInt(std.c.E.INTR)) {
                return (pfd[0].revents & std.c.POLL.HUP) != 0;
            }
            return true;
        }
        return false;
    }
    return false;
}

fn writeAll(fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) {
            if (n < 0 and c.__error().* == c.EINTR) continue;
            return false;
        }
        off += @intCast(n);
    }
    return true;
}

fn appendJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var b: [6]u8 = undefined;
                    const hex = try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch});
                    try out.appendSlice(allocator, hex);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn appendCompactJsonValue(allocator: Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var b: [32]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&b, "{d}", .{n}));
        },
        .float => |f| {
            var b: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&b, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendCompactJsonValue(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |e| {
                if (!first) try out.append(allocator, ',');
                first = false;
                try appendJsonString(allocator, out, e.key_ptr.*);
                try out.append(allocator, ':');
                try appendCompactJsonValue(allocator, out, e.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}

fn jsonToF32(v: std.json.Value, default_val: f32) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f32, s) catch default_val,
        else => default_val,
    };
}

fn jsonToU32(v: std.json.Value, default_val: u32) u32 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default_val,
        .float => |f| if (f >= 0.0) @intFromFloat(f) else default_val,
        .number_string => |s| std.fmt.parseInt(u32, s, 10) catch default_val,
        else => default_val,
    };
}

fn jsonToU64(v: std.json.Value, default_val: u64) u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default_val,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch default_val,
        else => default_val,
    };
}

// ============================================================================
// HTTP Server
// ============================================================================

pub const Server = struct {
    allocator: Allocator,
    config: ServerConfig,
    engine: *engine_mod.Engine,
    tok: *const tokenizer.Tokenizer,
    req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    active_requests: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn init(
        allocator: Allocator,
        config: ServerConfig,
        engine: *engine_mod.Engine,
        tok: *const tokenizer.Tokenizer,
    ) Server {
        return .{
            .allocator = allocator,
            .config = config,
            .engine = engine,
            .tok = tok,
        };
    }

    pub fn deinit(self: *Server) void {
        _ = self;
    }

    /// Standalone HTTP/1.1 + SSE accept loop (`kiln glimmer serve`).
    pub fn listenAndServe(self: *Server) !void {
        const srv_fd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
        if (srv_fd < 0) return error.SocketCreateFailed;
        defer _ = c.close(srv_fd);

        var reuse: c_int = 1;
        _ = c.setsockopt(srv_fd, c.SOL_SOCKET, c.SO_REUSEADDR, &reuse, @sizeOf(c_int));

        var addr: c.struct_sockaddr_in = .{
            .sin_port = std.mem.nativeToBig(u16, self.config.port),
        };
        var host_z: [128]u8 = undefined;
        if (self.config.host.len >= host_z.len) return error.InvalidHost;
        @memcpy(host_z[0..self.config.host.len], self.config.host);
        host_z[self.config.host.len] = 0;
        if (c.inet_pton(c.AF_INET, @ptrCast(&host_z), &addr.sin_addr) != 1) {
            return error.InvalidBindAddress;
        }
        if (c.bind(srv_fd, &addr, @sizeOf(c.struct_sockaddr_in)) != 0) return error.BindFailed;
        if (c.listen(srv_fd, 64) != 0) return error.ListenFailed;

        std.debug.print(
            "kiln glimmer listening on http://{s}:{d} (model={s}, kv={s}, ctx={d}, dflash2={any}, vision={any})\n",
            .{
                self.config.host,
                self.config.port,
                self.config.model_name,
                self.engine.cfg.kv_mode.label(),
                self.engine.cfg.max_ctx,
                self.engine.dflash != null and self.config.spec_mode == .dflash2,
                self.engine.vision != null,
            },
        );

        while (true) {
            const client_fd = c.accept(srv_fd, null, null);
            if (client_fd < 0) {
                if (c.__error().* == c.EINTR) continue;
                continue;
            }
            var one: c_int = 1;
            _ = c.setsockopt(client_fd, c.IPPROTO_TCP, c.TCP_NODELAY, &one, @sizeOf(c_int));
            _ = c.setsockopt(client_fd, c.SOL_SOCKET, c.SO_NOSIGPIPE, &one, @sizeOf(c_int));
            const tv = c.Timeval{ .tv_sec = 120, .tv_usec = 0 };
            _ = c.setsockopt(client_fd, c.SOL_SOCKET, c.SO_SNDTIMEO, &tv, @sizeOf(c.Timeval));

            const t = std.Thread.spawn(.{}, handleClientThread, .{ self, client_fd }) catch {
                _ = c.close(client_fd);
                continue;
            };
            t.detach();
        }
    }

    fn handleClientThread(self: *Server, fd: c_int) void {
        defer _ = c.close(fd);
        self.handleClient(fd);
    }

    fn handleClient(self: *Server, fd: c_int) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        var raw: std.ArrayList(u8) = .empty;
        var tmp: [16384]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) return;
            raw.appendSlice(alloc, tmp[0..@intCast(n)]) catch return;
            if (header_end == null) {
                if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(raw.items[0..pos]);
                }
            }
            if (raw.items.len > (96 << 20)) {
                sendJsonError(fd, 413, "Payload Too Large", "Request body exceeds 96 MiB limit");
                return;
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
        const full_target = parts.next() orelse return;

        self.dispatchPreRead(fd, method, full_target, body) catch {};
    }

    /// Unified gateway entry point (`engines/gateway.zig`) & standalone request dispatcher.
    pub fn dispatchPreRead(
        self: *Server,
        fd: c_int,
        method: []const u8,
        full_target: []const u8,
        body: []const u8,
    ) !void {
        var one: c_int = 1;
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_NOSIGPIPE, &one, @sizeOf(c_int));

        const path = if (std.mem.indexOfScalar(u8, full_target, '?')) |q| full_target[0..q] else full_target;

        if (std.mem.eql(u8, method, "OPTIONS")) {
            _ = writeAll(
                fd,
                "HTTP/1.1 204 No Content\r\n" ++
                    "Access-Control-Allow-Origin: *\r\n" ++
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                    "Connection: close\r\n\r\n",
            );
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            sendHttpJson(fd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"kiln-glimmer\"}\n");
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/status")) {
            var buf: [512]u8 = undefined;
            const json = std.fmt.bufPrint(
                &buf,
                "{{\"status\":\"ok\",\"engine\":\"glimmer\",\"model\":\"{s}\",\"kv_mode\":\"{s}\",\"max_ctx\":{d},\"dflash2\":{any},\"vision\":{any},\"prefix_cache_entries\":{d},\"active_requests\":{d}}}\n",
                .{
                    self.config.model_name,
                    self.engine.cfg.kv_mode.label(),
                    self.engine.cfg.max_ctx,
                    self.engine.dflash != null and self.config.spec_mode == .dflash2,
                    self.engine.vision != null,
                    self.engine.prefix_cache.entries_gauge.load(.acquire),
                    self.active_requests.load(.acquire),
                },
            ) catch "{\"status\":\"ok\"}\n";
            sendHttpJson(fd, 200, "OK", json);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const alloc = arena.allocator();
            var out: std.ArrayList(u8) = .empty;
            const now = c.time(null);
            try out.appendSlice(alloc, "{\"object\":\"list\",\"data\":[{\"id\":");
            try appendJsonString(alloc, &out, self.config.model_name);
            try out.appendSlice(alloc, ",\"object\":\"model\",\"created\":");
            var tbuf: [32]u8 = undefined;
            try out.appendSlice(alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{now}));
            try out.appendSlice(alloc, ",\"owned_by\":\"meta\",\"max_model_len\":");
            try out.appendSlice(alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{self.engine.cfg.max_ctx}));
            try out.appendSlice(alloc, "}]}");
            try out.append(alloc, '\n');
            sendHttpJson(fd, 200, "OK", out.items);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/tokenize") or std.mem.eql(u8, path, "/v1/token/encode"))) {
            self.handleTokenize(fd, body);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
            self.handleChatCompletions(fd, body);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) {
            self.handleRawCompletions(fd, body);
            return;
        }

        sendJsonError(fd, 404, "Not Found", "Unknown endpoint");
    }

    fn handleTokenize(self: *Server, fd: c_int, body: []const u8) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
            sendJsonError(fd, 400, "Bad Request", "Invalid JSON body");
            return;
        };
        if (parsed.value != .object) {
            sendJsonError(fd, 400, "Bad Request", "JSON body must be an object");
            return;
        }
        const obj = parsed.value.object;
        const text_val = obj.get("prompt") orelse obj.get("content") orelse obj.get("text") orelse {
            sendJsonError(fd, 400, "Bad Request", "Missing 'prompt' / 'content' / 'text' field");
            return;
        };
        if (text_val != .string) {
            sendJsonError(fd, 400, "Bad Request", "Text field must be a string");
            return;
        }
        const add_bos = if (obj.get("add_special_tokens")) |v| (if (v == .bool) v.bool else false) else false;
        const ids = self.tok.encode(alloc, text_val.string, add_bos) catch {
            sendJsonError(fd, 500, "Internal Server Error", "Tokenization failed");
            return;
        };

        var out: std.ArrayList(u8) = .empty;
        out.appendSlice(alloc, "{\"tokens\":[") catch return;
        for (ids, 0..) |id, i| {
            if (i > 0) out.append(alloc, ',') catch return;
            var nbuf: [16]u8 = undefined;
            const ns = std.fmt.bufPrint(&nbuf, "{d}", .{id}) catch return;
            out.appendSlice(alloc, ns) catch return;
        }
        var cbuf: [64]u8 = undefined;
        const tail = std.fmt.bufPrint(&cbuf, "],\"count\":{d}}}\n", .{ids.len}) catch return;
        out.appendSlice(alloc, tail) catch return;
        sendHttpJson(fd, 200, "OK", out.items);
    }

    fn handleChatCompletions(self: *Server, fd: c_int, body: []const u8) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
            sendJsonError(fd, 400, "Bad Request", "Invalid JSON body");
            return;
        };
        if (parsed.value != .object) {
            sendJsonError(fd, 400, "Bad Request", "Request body must be a JSON object");
            return;
        }
        const obj = parsed.value.object;

        const req_model = if (obj.get("model")) |v| (if (v == .string and v.string.len > 0) v.string else self.config.model_name) else self.config.model_name;
        const stream = if (obj.get("stream")) |v| (if (v == .bool) v.bool else false) else false;
        var stream_include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) {
                if (so.object.get("include_usage")) |iu| {
                    if (iu == .bool) stream_include_usage = iu.bool;
                }
            }
        }

        const max_tokens: u32 = if (obj.get("max_completion_tokens")) |v|
            (if (v != .null) jsonToU32(v, 0) else 0)
        else if (obj.get("max_tokens")) |v|
            (if (v != .null) jsonToU32(v, 0) else 0)
        else
            0;

        var sampling = sampler_mod.SamplingParams{
            .temperature = self.config.default_temperature,
            .top_p = self.config.default_top_p,
            .top_k = self.config.default_top_k,
            .repetition_penalty = self.config.default_repetition_penalty,
            .presence_penalty = self.config.default_presence_penalty,
            .seed = @bitCast(c.time(null)),
        };
        if (obj.get("temperature")) |v| sampling.temperature = jsonToF32(v, sampling.temperature);
        if (obj.get("top_p")) |v| sampling.top_p = jsonToF32(v, sampling.top_p);
        if (obj.get("top_k")) |v| sampling.top_k = jsonToU32(v, sampling.top_k);
        if (obj.get("repetition_penalty")) |v| sampling.repetition_penalty = jsonToF32(v, sampling.repetition_penalty);
        if (obj.get("presence_penalty")) |v| sampling.presence_penalty = jsonToF32(v, sampling.presence_penalty);
        if (obj.get("seed")) |v| sampling.seed = jsonToU64(v, sampling.seed);

        var effort = self.config.default_effort;
        if (obj.get("reasoning_effort")) |v| {
            if (v == .string) if (tokenizer.ReasoningEffort.fromString(v.string)) |e| {
                effort = e;
            };
        } else if (obj.get("reasoning")) |rv| {
            if (rv == .object) {
                if (rv.object.get("effort")) |ev| {
                    if (ev == .string) if (tokenizer.ReasoningEffort.fromString(ev.string)) |e| {
                        effort = e;
                    };
                }
            } else if (rv == .string) {
                if (tokenizer.ReasoningEffort.fromString(rv.string)) |e| effort = e;
            }
        }
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) {
                if (ctk.object.get("reasoning_effort")) |ev| {
                    if (ev == .string) if (tokenizer.ReasoningEffort.fromString(ev.string)) |e| {
                        effort = e;
                    };
                }
                if (ctk.object.get("enable_thinking")) |et| {
                    if (et == .bool and !et.bool) effort = .low;
                }
            }
        }
        if (obj.get("enable_thinking")) |et| {
            if (et == .bool and !et.bool) effort = .low;
        }

        // Optional `tools` array serialized back to compact JSON for `formatChatPrompt`
        var tools_json: ?[]const u8 = null;
        if (obj.get("tools")) |tv| {
            if (tv == .array and tv.array.items.len > 0) {
                var tbuf: std.ArrayList(u8) = .empty;
                appendCompactJsonValue(alloc, &tbuf, tv) catch {
                    sendJsonError(fd, 500, "Internal Server Error", "Failed to serialize tools");
                    return;
                };
                tools_json = tbuf.items;
            }
        }

        // Optional `response_format` JSON schema
        var response_schema_json: ?[]const u8 = null;
        if (obj.get("response_format")) |rf| {
            if (rf == .object) {
                if (rf.object.get("json_schema")) |js| {
                    if (js == .object) {
                        if (js.object.get("schema")) |sc| {
                            var sbuf: std.ArrayList(u8) = .empty;
                            appendCompactJsonValue(alloc, &sbuf, sc) catch {};
                            if (sbuf.items.len > 0) response_schema_json = sbuf.items;
                        }
                    }
                }
            }
        }

        // Parse optional `stop` strings
        var stop_seqs: std.ArrayList([]const u8) = .empty;
        if (obj.get("stop")) |sv| {
            if (sv == .string and sv.string.len > 0) {
                stop_seqs.append(alloc, sv.string) catch {};
            } else if (sv == .array) {
                for (sv.array.items) |item| {
                    if (item == .string and item.string.len > 0) stop_seqs.append(alloc, item.string) catch {};
                }
            }
        }

        // Parse `messages` (including multimodal `image_url` data URLs!)
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, 400, "Bad Request", "Missing 'messages' array");
            return;
        };
        if (msgs_val != .array or msgs_val.array.items.len == 0) {
            sendJsonError(fd, 400, "Bad Request", "'messages' must be a non-empty array");
            return;
        }

        var images: std.ArrayList(vp.PreparedImage) = .empty;
        defer {
            for (images.items) |*im| im.deinit(self.allocator);
            images.deinit(self.allocator);
        }

        const msgs = alloc.alloc(tokenizer.ChatMessage, msgs_val.array.items.len) catch {
            sendJsonError(fd, 500, "Internal Server Error", "OOM");
            return;
        };

        for (msgs_val.array.items, 0..) |item, idx| {
            if (item != .object) {
                sendJsonError(fd, 400, "Bad Request", "Each message must be an object");
                return;
            }
            const mobj = item.object;
            const role_v = mobj.get("role") orelse {
                sendJsonError(fd, 400, "Bad Request", "Message missing 'role'");
                return;
            };
            if (role_v != .string) {
                sendJsonError(fd, 400, "Bad Request", "Message 'role' must be string");
                return;
            }

            var content_str: []const u8 = "";
            var parts_opt: ?[]const tokenizer.ContentPart = null;

            if (mobj.get("content")) |cv| {
                switch (cv) {
                    .string => |s| content_str = s,
                    .null => content_str = "",
                    .array => |arr| {
                        var parts_list: std.ArrayList(tokenizer.ContentPart) = .empty;
                        var has_image = false;
                        var joined_text: std.ArrayList(u8) = .empty;
                        for (arr.items) |p| {
                            if (p == .string) {
                                parts_list.append(alloc, .{ .text = p.string }) catch return;
                                joined_text.appendSlice(alloc, p.string) catch return;
                            } else if (p == .object) {
                                const pobj = p.object;
                                const ptype = if (pobj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                                if (std.mem.eql(u8, ptype, "image_url")) {
                                    if (self.engine.vision == null) {
                                        sendJsonError(fd, 400, "Bad Request", "Vision is disabled on this server");
                                        return;
                                    }
                                    if (images.items.len >= vp.max_images) {
                                        sendJsonError(fd, 400, "Bad Request", "Too many images in request");
                                        return;
                                    }
                                    var url_str: ?[]const u8 = null;
                                    if (pobj.get("image_url")) |iu| {
                                        if (iu == .string) {
                                            url_str = iu.string;
                                        } else if (iu == .object) {
                                            if (iu.object.get("url")) |uv| {
                                                if (uv == .string) url_str = uv.string;
                                            }
                                        }
                                    }
                                    const u = url_str orelse {
                                        sendJsonError(fd, 400, "Bad Request", "image_url part missing 'url'");
                                        return;
                                    };
                                    const prep = vp.prepareFromDataUrl(
                                        self.allocator,
                                        u,
                                        self.config.max_image_tokens,
                                        self.engine.parsed_cfg.use_ij_pos_encoding,
                                    ) catch |err| {
                                        const msg = switch (err) {
                                            error.UnsupportedImageUrl => "Only base64 data:image/... URLs are supported",
                                            error.UnsupportedImageType => "Unsupported image MIME type (use png, jpeg, or webp)",
                                            error.InvalidDataUrl, error.InvalidBase64 => "Invalid base64 image data URL",
                                            else => "Failed to decode image",
                                        };
                                        sendJsonError(fd, 400, "Bad Request", msg);
                                        return;
                                    };
                                    const img_idx: u32 = @intCast(images.items.len);
                                    const n_toks = prep.grid.nTokens();
                                    const digest = prep.digest;
                                    images.append(self.allocator, prep) catch {
                                        var p_mut = prep;
                                        p_mut.deinit(self.allocator);
                                        sendJsonError(fd, 500, "Internal Server Error", "OOM");
                                        return;
                                    };
                                    has_image = true;
                                    parts_list.append(alloc, .{ .image = .{
                                        .index = img_idx,
                                        .n_tokens = n_toks,
                                        .digest = digest,
                                    } }) catch return;
                                } else if (pobj.get("text")) |tv| {
                                    if (tv == .string) {
                                        parts_list.append(alloc, .{ .text = tv.string }) catch return;
                                        joined_text.appendSlice(alloc, tv.string) catch return;
                                    }
                                }
                            }
                        }
                        if (has_image) {
                            parts_opt = parts_list.items;
                        } else {
                            content_str = joined_text.items;
                        }
                    },
                    else => {
                        sendJsonError(fd, 400, "Bad Request", "Invalid message 'content' type");
                        return;
                    },
                }
            }

            const reasoning_str: ?[]const u8 = if (mobj.get("reasoning_content")) |rv|
                (if (rv == .string) rv.string else null)
            else if (mobj.get("reasoning")) |rv2|
                (if (rv2 == .string) rv2.string else null)
            else
                null;

            const name_str: ?[]const u8 = if (mobj.get("name")) |nv| (if (nv == .string) nv.string else null) else null;
            const tc_id: ?[]const u8 = if (mobj.get("tool_call_id")) |tv| (if (tv == .string) tv.string else null) else null;

            var parsed_tcs: []const tokenizer.ToolCall = &.{};
            if (mobj.get("tool_calls")) |tcv| {
                if (tcv == .array and tcv.array.items.len > 0) {
                    const tcs = alloc.alloc(tokenizer.ToolCall, tcv.array.items.len) catch return;
                    for (tcv.array.items, 0..) |tc_item, k| {
                        if (tc_item != .object) {
                            sendJsonError(fd, 400, "Bad Request", "Invalid tool_call entry");
                            return;
                        }
                        const tc_obj = tc_item.object;
                        const call_id = if (tc_obj.get("id")) |iv| (if (iv == .string) iv.string else "call_0") else "call_0";
                        const fn_obj = if (tc_obj.get("function")) |fv|
                            (if (fv == .object) fv.object else tc_obj)
                        else
                            tc_obj;
                        const fn_name = if (fn_obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                        var args_str: []const u8 = "{}";
                        if (fn_obj.get("arguments") orelse fn_obj.get("args")) |av| {
                            switch (av) {
                                .string => |s| args_str = s,
                                .object => {
                                    var abuf: std.ArrayList(u8) = .empty;
                                    appendCompactJsonValue(alloc, &abuf, av) catch {};
                                    args_str = abuf.items;
                                },
                                else => {},
                            }
                        }
                        tcs[k] = .{ .id = call_id, .name = fn_name, .arguments_json = args_str };
                    }
                    parsed_tcs = tcs;
                }
            }

            msgs[idx] = .{
                .role = role_v.string,
                .content = content_str,
                .reasoning_content = reasoning_str,
                .name = name_str,
                .tool_call_id = tc_id,
                .tool_calls = parsed_tcs,
                .parts = parts_opt,
            };
        }

        // Format prompt using exact Muse Glimmer 1.5 `chat_template.jinja`
        var formatted = self.tok.formatChatPrompt(alloc, msgs, .{
            .reasoning_effort = effort,
            .tools_json = tools_json,
            .response_schema_json = response_schema_json,
            .add_generation_prompt = true,
        }) catch {
            sendJsonError(fd, 500, "Internal Server Error", "Prompt formatting failed");
            return;
        };
        defer formatted.deinit(alloc);

        if (formatted.tokens.len >= self.engine.cfg.max_ctx) {
            sendJsonError(fd, 400, "Bad Request", "Prompt exceeds server max_ctx");
            return;
        }

        const req_id_num = self.req_counter.fetchAdd(1, .monotonic);
        const created_ts = c.time(null);
        var id_buf: [64]u8 = undefined;
        const chat_id = std.fmt.bufPrint(&id_buf, "chatcmpl-glimmer-{d}", .{req_id_num}) catch "chatcmpl-glimmer";

        const ChatSink = struct {
            alloc: Allocator,
            fd: c_int,
            tok: *const tokenizer.Tokenizer,
            stream: bool,
            chat_id: []const u8,
            model: []const u8,
            created: i64,
            req_id_num: u64,
            stop_seqs: []const []const u8,
            parser: RecipientStreamParser = undefined,
            reasoning_acc: std.ArrayList(u8) = .empty,
            content_acc: std.ArrayList(u8) = .empty,
            tool_calls: std.ArrayList(EmittedToolCall) = .empty,
            sent_role: bool = false,
            write_failed: bool = false,
            hit_stop_seq: bool = false,

            fn onText(ctx_ptr: *anyopaque, kind: DeltaKind, text: []const u8) !void {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (text.len == 0 or s.write_failed) return;
                switch (kind) {
                    .reasoning => try s.reasoning_acc.appendSlice(s.alloc, text),
                    .content => try s.content_acc.appendSlice(s.alloc, text),
                }
                if (s.stream) {
                    try s.sendSseTextDelta(kind, text);
                }
                if (kind == .content and s.stop_seqs.len > 0) {
                    for (s.stop_seqs) |seq| {
                        if (std.mem.endsWith(u8, s.content_acc.items, seq)) {
                            s.hit_stop_seq = true;
                            break;
                        }
                    }
                }
            }

            fn onTool(ctx_ptr: *anyopaque, name: []const u8, args_json: []const u8) !void {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (s.write_failed) return;
                const tc_idx = s.tool_calls.items.len;
                const call_id = try std.fmt.allocPrint(s.alloc, "call_{d}_{d}", .{ s.req_id_num, tc_idx });
                try s.tool_calls.append(s.alloc, .{
                    .id = call_id,
                    .name = try s.alloc.dupe(u8, name),
                    .arguments_json = try s.alloc.dupe(u8, args_json),
                });
                if (s.stream) {
                    try s.sendSseToolDelta(tc_idx, call_id, name, args_json);
                }
            }

            fn sendSseTextDelta(s: *@This(), kind: DeltaKind, text: []const u8) !void {
                var chunk: std.ArrayList(u8) = .empty;
                defer chunk.deinit(s.alloc);
                try chunk.appendSlice(s.alloc, "data: {\"id\":");
                try appendJsonString(s.alloc, &chunk, s.chat_id);
                try chunk.appendSlice(s.alloc, ",\"object\":\"chat.completion.chunk\",\"created\":");
                var tbuf: [32]u8 = undefined;
                try chunk.appendSlice(s.alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{s.created}));
                try chunk.appendSlice(s.alloc, ",\"model\":");
                try appendJsonString(s.alloc, &chunk, s.model);
                try chunk.appendSlice(s.alloc, ",\"choices\":[{\"index\":0,\"delta\":{");
                if (!s.sent_role) {
                    try chunk.appendSlice(s.alloc, "\"role\":\"assistant\",");
                    s.sent_role = true;
                }
                if (kind == .reasoning) {
                    try chunk.appendSlice(s.alloc, "\"reasoning_content\":");
                } else {
                    try chunk.appendSlice(s.alloc, "\"content\":");
                }
                try appendJsonString(s.alloc, &chunk, text);
                try chunk.appendSlice(s.alloc, "},\"finish_reason\":null}]}\n\n");
                if (!writeAll(s.fd, chunk.items)) s.write_failed = true;
            }

            fn sendSseToolDelta(s: *@This(), idx: usize, id: []const u8, name: []const u8, args_json: []const u8) !void {
                var chunk: std.ArrayList(u8) = .empty;
                defer chunk.deinit(s.alloc);
                try chunk.appendSlice(s.alloc, "data: {\"id\":");
                try appendJsonString(s.alloc, &chunk, s.chat_id);
                try chunk.appendSlice(s.alloc, ",\"object\":\"chat.completion.chunk\",\"created\":");
                var tbuf: [32]u8 = undefined;
                try chunk.appendSlice(s.alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{s.created}));
                try chunk.appendSlice(s.alloc, ",\"model\":");
                try appendJsonString(s.alloc, &chunk, s.model);
                try chunk.appendSlice(s.alloc, ",\"choices\":[{\"index\":0,\"delta\":{");
                if (!s.sent_role) {
                    try chunk.appendSlice(s.alloc, "\"role\":\"assistant\",");
                    s.sent_role = true;
                }
                try chunk.appendSlice(s.alloc, "\"tool_calls\":[{\"index\":");
                try chunk.appendSlice(s.alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{idx}));
                try chunk.appendSlice(s.alloc, ",\"id\":");
                try appendJsonString(s.alloc, &chunk, id);
                try chunk.appendSlice(s.alloc, ",\"type\":\"function\",\"function\":{\"name\":");
                try appendJsonString(s.alloc, &chunk, name);
                try chunk.appendSlice(s.alloc, ",\"arguments\":");
                try appendJsonString(s.alloc, &chunk, args_json);
                try chunk.appendSlice(s.alloc, "}}]},\"finish_reason\":null}]}\n\n");
                if (!writeAll(s.fd, chunk.items)) s.write_failed = true;
            }

            fn onToken(ctx_ptr: *anyopaque, token_id: u32) !bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (s.write_failed or s.hit_stop_seq) return false;
                const keep = try s.parser.feedToken(s.tok, token_id);
                return keep and !s.write_failed and !s.hit_stop_seq;
            }

            fn isCancelled(ctx_ptr: *anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                return s.write_failed or isSocketClosed(s.fd);
            }

            fn heartbeat(ctx_ptr: *anyopaque) !void {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (s.stream and !s.write_failed) {
                    if (!writeAll(s.fd, ": keepalive\n\n")) s.write_failed = true;
                }
            }
        };

        var sink = ChatSink{
            .alloc = alloc,
            .fd = fd,
            .tok = self.tok,
            .stream = stream,
            .chat_id = chat_id,
            .model = req_model,
            .created = created_ts,
            .req_id_num = req_id_num,
            .stop_seqs = stop_seqs.items,
        };
        sink.parser = RecipientStreamParser.init(alloc, &sink, ChatSink.onText, ChatSink.onTool);
        defer sink.parser.deinit();

        if (stream) {
            if (!writeAll(
                fd,
                "HTTP/1.1 200 OK\r\n" ++
                    "Content-Type: text/event-stream\r\n" ++
                    "Cache-Control: no-cache\r\n" ++
                    "Connection: close\r\n" ++
                    "Access-Control-Allow-Origin: *\r\n\r\n",
            )) return;
        }

        _ = self.active_requests.fetchAdd(1, .acq_rel);
        defer _ = self.active_requests.fetchSub(1, .acq_rel);

        const use_spec = (self.config.spec_mode == .dflash2 and self.engine.dflash != null);
        const stats = self.engine.generate(
            formatted.tokens,
            formatted.cache_keys,
            images.items,
            formatted.image_placements,
            max_tokens,
            sampling,
            use_spec,
            .{
                .ctx = &sink,
                .on_token_fn = ChatSink.onToken,
                .is_cancelled_fn = ChatSink.isCancelled,
                .heartbeat_fn = ChatSink.heartbeat,
            },
        ) catch |err| {
            if (!stream) {
                var ebuf: [128]u8 = undefined;
                const emsg = std.fmt.bufPrint(&ebuf, "Generation error: {}", .{err}) catch "Generation error";
                sendJsonError(fd, 500, "Internal Server Error", emsg);
            }
            return;
        };

        sink.parser.finish() catch {};
        if (stats.cancelled or sink.write_failed) return;

        const finish_reason: []const u8 = if (sink.tool_calls.items.len > 0)
            "tool_calls"
        else if (stats.stopped_by_eos or sink.hit_stop_seq)
            "stop"
        else
            "length";

        if (stream) {
            // Final stop chunk
            var chunk: std.ArrayList(u8) = .empty;
            chunk.appendSlice(alloc, "data: {\"id\":") catch return;
            appendJsonString(alloc, &chunk, chat_id) catch return;
            chunk.appendSlice(alloc, ",\"object\":\"chat.completion.chunk\",\"created\":") catch return;
            var tbuf: [32]u8 = undefined;
            chunk.appendSlice(alloc, std.fmt.bufPrint(&tbuf, "{d}", .{created_ts}) catch return) catch return;
            chunk.appendSlice(alloc, ",\"model\":") catch return;
            appendJsonString(alloc, &chunk, req_model) catch return;
            chunk.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":") catch return;
            appendJsonString(alloc, &chunk, finish_reason) catch return;
            chunk.appendSlice(alloc, "}]") catch return;
            if (stream_include_usage) {
                appendUsageAndTimings(alloc, &chunk, stats) catch return;
            }
            chunk.appendSlice(alloc, "}\n\ndata: [DONE]\n\n") catch return;
            _ = writeAll(fd, chunk.items);
        } else {
            // Non-streaming JSON response
            var out: std.ArrayList(u8) = .empty;
            out.appendSlice(alloc, "{\"id\":") catch return;
            appendJsonString(alloc, &out, chat_id) catch return;
            out.appendSlice(alloc, ",\"object\":\"chat.completion\",\"created\":") catch return;
            var tbuf: [32]u8 = undefined;
            out.appendSlice(alloc, std.fmt.bufPrint(&tbuf, "{d}", .{created_ts}) catch return) catch return;
            out.appendSlice(alloc, ",\"model\":") catch return;
            appendJsonString(alloc, &out, req_model) catch return;
            out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            if (sink.content_acc.items.len > 0 or sink.tool_calls.items.len == 0) {
                appendJsonString(alloc, &out, sink.content_acc.items) catch return;
            } else {
                out.appendSlice(alloc, "null") catch return;
            }
            if (sink.reasoning_acc.items.len > 0) {
                out.appendSlice(alloc, ",\"reasoning_content\":") catch return;
                appendJsonString(alloc, &out, sink.reasoning_acc.items) catch return;
            }
            if (sink.tool_calls.items.len > 0) {
                out.appendSlice(alloc, ",\"tool_calls\":[") catch return;
                for (sink.tool_calls.items, 0..) |tc, i| {
                    if (i > 0) out.append(alloc, ',') catch return;
                    out.appendSlice(alloc, "{\"id\":") catch return;
                    appendJsonString(alloc, &out, tc.id) catch return;
                    out.appendSlice(alloc, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
                    appendJsonString(alloc, &out, tc.name) catch return;
                    out.appendSlice(alloc, ",\"arguments\":") catch return;
                    appendJsonString(alloc, &out, tc.arguments_json) catch return;
                    out.appendSlice(alloc, "}}") catch return;
                }
                out.append(alloc, ']') catch return;
            }
            out.appendSlice(alloc, "},\"finish_reason\":") catch return;
            appendJsonString(alloc, &out, finish_reason) catch return;
            out.appendSlice(alloc, "}]") catch return;
            appendUsageAndTimings(alloc, &out, stats) catch return;
            out.appendSlice(alloc, "}\n") catch return;
            sendHttpJson(fd, 200, "OK", out.items);
        }
    }

    fn handleRawCompletions(self: *Server, fd: c_int, body: []const u8) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
            sendJsonError(fd, 400, "Bad Request", "Invalid JSON body");
            return;
        };
        if (parsed.value != .object) {
            sendJsonError(fd, 400, "Bad Request", "Body must be JSON object");
            return;
        }
        const obj = parsed.value.object;
        const req_model = if (obj.get("model")) |v| (if (v == .string and v.string.len > 0) v.string else self.config.model_name) else self.config.model_name;
        const stream = if (obj.get("stream")) |v| (if (v == .bool) v.bool else false) else false;
        const echo = if (obj.get("echo")) |v| (if (v == .bool) v.bool else false) else false;
        const max_tokens: u32 = if (obj.get("max_tokens")) |v| (if (v != .null) jsonToU32(v, 256) else 256) else 256;

        var sampling = sampler_mod.SamplingParams{
            .temperature = self.config.default_temperature,
            .top_p = self.config.default_top_p,
            .top_k = self.config.default_top_k,
            .repetition_penalty = self.config.default_repetition_penalty,
            .presence_penalty = self.config.default_presence_penalty,
            .seed = @bitCast(c.time(null)),
        };
        if (obj.get("temperature")) |v| sampling.temperature = jsonToF32(v, sampling.temperature);
        if (obj.get("top_p")) |v| sampling.top_p = jsonToF32(v, sampling.top_p);
        if (obj.get("top_k")) |v| sampling.top_k = jsonToU32(v, sampling.top_k);
        if (obj.get("seed")) |v| sampling.seed = jsonToU64(v, sampling.seed);

        const prompt_val = obj.get("prompt") orelse {
            sendJsonError(fd, 400, "Bad Request", "Missing 'prompt'");
            return;
        };
        var prompt_str: []const u8 = "";
        var prompt_toks: []u32 = undefined;
        switch (prompt_val) {
            .string => |s| {
                prompt_str = s;
                prompt_toks = self.tok.encode(alloc, s, true) catch {
                    sendJsonError(fd, 500, "Internal Server Error", "Tokenize failed");
                    return;
                };
            },
            .array => |arr| {
                prompt_toks = alloc.alloc(u32, arr.items.len) catch return;
                for (arr.items, 0..) |it, i| {
                    if (it != .integer or it.integer < 0) {
                        sendJsonError(fd, 400, "Bad Request", "Token IDs must be non-negative integers");
                        return;
                    }
                    prompt_toks[i] = @intCast(it.integer);
                }
            },
            else => {
                sendJsonError(fd, 400, "Bad Request", "'prompt' must be string or int array");
                return;
            },
        }
        if (prompt_toks.len == 0 or prompt_toks.len >= self.engine.cfg.max_ctx) {
            sendJsonError(fd, 400, "Bad Request", "Prompt length out of bounds");
            return;
        }

        const req_id_num = self.req_counter.fetchAdd(1, .monotonic);
        const created_ts = c.time(null);
        var id_buf: [64]u8 = undefined;
        const cmpl_id = std.fmt.bufPrint(&id_buf, "cmpl-glimmer-{d}", .{req_id_num}) catch "cmpl-glimmer";

        const RawSink = struct {
            alloc: Allocator,
            fd: c_int,
            tok: *const tokenizer.Tokenizer,
            stream: bool,
            cmpl_id: []const u8,
            model: []const u8,
            created: i64,
            acc: std.ArrayList(u8) = .empty,
            utf8_tail: [4]u8 = undefined,
            utf8_tail_len: usize = 0,
            write_failed: bool = false,

            fn onToken(ctx_ptr: *anyopaque, id: u32) !bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (s.write_failed) return false;
                if (s.tok.isSpecialToken(id)) return true;
                const piece = s.tok.decodeTokenBytes(id);
                if (piece.len == 0) return true;
                try s.acc.appendSlice(s.alloc, piece);
                if (s.stream) {
                    var stack: [512]u8 = undefined;
                    const total = s.utf8_tail_len + piece.len;
                    const slice = if (total <= stack.len) blk: {
                        @memcpy(stack[0..s.utf8_tail_len], s.utf8_tail[0..s.utf8_tail_len]);
                        @memcpy(stack[s.utf8_tail_len..total], piece);
                        s.utf8_tail_len = 0;
                        break :blk stack[0..total];
                    } else piece;
                    const valid = utf8ValidPrefixLen(slice);
                    if (valid > 0) {
                        var chunk: std.ArrayList(u8) = .empty;
                        defer chunk.deinit(s.alloc);
                        try chunk.appendSlice(s.alloc, "data: {\"id\":");
                        try appendJsonString(s.alloc, &chunk, s.cmpl_id);
                        try chunk.appendSlice(s.alloc, ",\"object\":\"text_completion\",\"created\":");
                        var tbuf: [32]u8 = undefined;
                        try chunk.appendSlice(s.alloc, try std.fmt.bufPrint(&tbuf, "{d}", .{s.created}));
                        try chunk.appendSlice(s.alloc, ",\"model\":");
                        try appendJsonString(s.alloc, &chunk, s.model);
                        try chunk.appendSlice(s.alloc, ",\"choices\":[{\"index\":0,\"text\":");
                        try appendJsonString(s.alloc, &chunk, slice[0..valid]);
                        try chunk.appendSlice(s.alloc, ",\"finish_reason\":null}]}\n\n");
                        if (!writeAll(s.fd, chunk.items)) s.write_failed = true;
                    }
                    const rem = slice.len - valid;
                    if (rem > 0) {
                        const keep = @min(rem, s.utf8_tail.len);
                        @memcpy(s.utf8_tail[0..keep], slice[valid .. valid + keep]);
                        s.utf8_tail_len = keep;
                    }
                }
                return !s.write_failed;
            }

            fn isCancelled(ctx_ptr: *anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx_ptr));
                return s.write_failed or isSocketClosed(s.fd);
            }
        };

        var sink = RawSink{
            .alloc = alloc,
            .fd = fd,
            .tok = self.tok,
            .stream = stream,
            .cmpl_id = cmpl_id,
            .model = req_model,
            .created = created_ts,
        };
        if (echo and prompt_str.len > 0) {
            sink.acc.appendSlice(alloc, prompt_str) catch {};
        }
        if (stream) {
            if (!writeAll(
                fd,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
            )) return;
        }

        _ = self.active_requests.fetchAdd(1, .acq_rel);
        defer _ = self.active_requests.fetchSub(1, .acq_rel);

        const use_spec = (self.config.spec_mode == .dflash2 and self.engine.dflash != null);
        const stats = self.engine.generate(
            prompt_toks,
            null,
            &.{},
            &.{},
            max_tokens,
            sampling,
            use_spec,
            .{
                .ctx = &sink,
                .on_token_fn = RawSink.onToken,
                .is_cancelled_fn = RawSink.isCancelled,
            },
        ) catch {
            if (!stream) sendJsonError(fd, 500, "Internal Server Error", "Generation failed");
            return;
        };

        if (stats.cancelled or sink.write_failed) return;
        const finish_reason: []const u8 = if (stats.stopped_by_eos) "stop" else "length";

        if (stream) {
            var chunk: std.ArrayList(u8) = .empty;
            chunk.appendSlice(alloc, "data: {\"id\":") catch return;
            appendJsonString(alloc, &chunk, cmpl_id) catch return;
            chunk.appendSlice(alloc, ",\"object\":\"text_completion\",\"created\":") catch return;
            var tbuf: [32]u8 = undefined;
            chunk.appendSlice(alloc, std.fmt.bufPrint(&tbuf, "{d}", .{created_ts}) catch return) catch return;
            chunk.appendSlice(alloc, ",\"model\":") catch return;
            appendJsonString(alloc, &chunk, req_model) catch return;
            chunk.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":") catch return;
            appendJsonString(alloc, &chunk, finish_reason) catch return;
            chunk.appendSlice(alloc, "}]") catch return;
            appendUsageAndTimings(alloc, &chunk, stats) catch return;
            chunk.appendSlice(alloc, "}\n\ndata: [DONE]\n\n") catch return;
            _ = writeAll(fd, chunk.items);
        } else {
            var out: std.ArrayList(u8) = .empty;
            out.appendSlice(alloc, "{\"id\":") catch return;
            appendJsonString(alloc, &out, cmpl_id) catch return;
            out.appendSlice(alloc, ",\"object\":\"text_completion\",\"created\":") catch return;
            var tbuf: [32]u8 = undefined;
            out.appendSlice(alloc, std.fmt.bufPrint(&tbuf, "{d}", .{created_ts}) catch return) catch return;
            out.appendSlice(alloc, ",\"model\":") catch return;
            appendJsonString(alloc, &out, req_model) catch return;
            out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"text\":") catch return;
            appendJsonString(alloc, &out, sink.acc.items) catch return;
            out.appendSlice(alloc, ",\"finish_reason\":") catch return;
            appendJsonString(alloc, &out, finish_reason) catch return;
            out.appendSlice(alloc, "}]") catch return;
            appendUsageAndTimings(alloc, &out, stats) catch return;
            out.appendSlice(alloc, "}\n") catch return;
            sendHttpJson(fd, 200, "OK", out.items);
        }
    }
};

fn appendUsageAndTimings(alloc: Allocator, out: *std.ArrayList(u8), stats: engine_mod.GenerateStats) !void {
    var buf: [640]u8 = undefined;
    const s = try std.fmt.bufPrint(
        &buf,
        ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}" ++
            ",\"timings\":{{\"prompt_per_second\":{d:.2},\"predicted_per_second\":{d:.2},\"decode_tok_s\":{d:.2},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"ttft_ms\":{d:.2},\"spec_accept_rate\":{d:.4},\"mean_tokens_per_step\":{d:.2},\"images\":{d},\"image_tokens\":{d},\"vision_encode_ms\":{d:.2}}}",
        .{
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.cached_tokens,
            stats.prefillTps(),
            stats.decodeTps(),
            stats.decodeTps(),
            stats.prefill_ms,
            stats.decode_ms,
            stats.ttft_ms,
            stats.acceptRate(),
            stats.meanTokensPerStep(),
            stats.images,
            stats.image_tokens,
            stats.vision_encode_ms,
        },
    );
    try out.appendSlice(alloc, s);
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

fn sendHttpJson(fd: c_int, status: u16, reason: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: application/json\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status, reason, body.len },
    ) catch return;
    _ = writeAll(fd, hdr);
    _ = writeAll(fd, body);
}

fn sendJsonError(fd: c_int, status: u16, reason: []const u8, message: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}\n",
        .{message},
    ) catch "{\"error\":{\"message\":\"error\"}}\n";
    sendHttpJson(fd, status, reason, body);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "RecipientStreamParser routes self, commentary, tool call, user, and split UTF-8" {
    const alloc = std.testing.allocator;
    const Sink = struct {
        alloc: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        tool_name: std.ArrayList(u8) = .empty,
        tool_args: std.ArrayList(u8) = .empty,

        fn onText(ptr: *anyopaque, kind: DeltaKind, txt: []const u8) !void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            try std.testing.expect(std.unicode.utf8ValidateSlice(txt));
            switch (kind) {
                .reasoning => try s.reasoning.appendSlice(s.alloc, txt),
                .content => try s.content.appendSlice(s.alloc, txt),
            }
        }
        fn onTool(ptr: *anyopaque, name: []const u8, args: []const u8) !void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            try s.tool_name.appendSlice(s.alloc, name);
            try s.tool_args.appendSlice(s.alloc, args);
        }
    };
    var sink = Sink{ .alloc = alloc };
    defer sink.reasoning.deinit(alloc);
    defer sink.content.deinit(alloc);
    defer sink.tool_name.deinit(alloc);
    defer sink.tool_args.deinit(alloc);

    var p = RecipientStreamParser.init(alloc, &sink, Sink.onText, Sink.onTool);
    defer p.deinit();

    // 1. Reasoning (`to=self`) with split 4-byte emoji (🚀 = F0 9F 9A 80)
    try p.feedRawBytes(" to=self");
    p.resolveHeaderAndEnterBody();
    try p.feedRawBytes("Plan ");
    try p.feedRawBytes("\xF0\x9F");
    try p.feedRawBytes("\x9A\x80");
    try p.flushActiveBlock();
    p.header_len = 0;
    p.state = .header;

    // 2. Tool call (`to=get_weather`)
    try p.feedRawBytes("assistant to=get_weather");
    p.resolveHeaderAndEnterBody();
    try p.feedRawBytes("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Sydney</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    try p.flushActiveBlock();
    p.header_len = 0;
    p.state = .header;

    // 3. Final answer (`to=user`)
    try p.feedRawBytes("assistant to=user");
    p.resolveHeaderAndEnterBody();
    try p.feedRawBytes("Done!");
    try p.finish();

    try std.testing.expectEqualStrings("Plan \xF0\x9F\x9A\x80", sink.reasoning.items);
    try std.testing.expectEqualStrings("get_weather", sink.tool_name.items);
    try std.testing.expectEqualStrings("{\"city\":\"Sydney\"}", sink.tool_args.items);
    try std.testing.expectEqualStrings("Done!", sink.content.items);
}
