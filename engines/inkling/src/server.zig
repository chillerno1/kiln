const std = @import("std");
const Allocator = std.mem.Allocator;
pub const tokenizer = @import("tokenizer.zig");
pub const ChatMessage = tokenizer.ChatMessage;
pub const SpecialTokens = tokenizer.SpecialTokens;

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
    pub extern "c" fn connect(fd: c_int, addr: *const anyopaque, addrlen: socklen_t) c_int;
    pub extern "c" fn getsockname(fd: c_int, addr: *anyopaque, addrlen: *socklen_t) c_int;
    pub extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
    pub extern "c" fn read(fd: c_int, buf: [*]u8, nbyte: usize) isize;
    pub extern "c" fn write(fd: c_int, buf: [*]const u8, nbyte: usize) isize;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn time(tloc: ?*i64) i64;
    pub extern "c" fn __error() *c_int;
};

// ============================================================================
// Generic Callback Interface for `engine.zig`
// ============================================================================

pub const ChatRequest = struct {
    model: []const u8 = "inkling-2-mini",
    messages: []const ChatMessage,
    /// 0 = uncapped (runs to natural EOS up to remaining context capacity).
    max_tokens: u32 = 0,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    stream: bool = false,
    stream_include_usage: bool = true,
    reasoning_effort: []const u8 = "high",
    enable_thinking: bool = true,
    prefill_assistant_text: bool = false,
    tools_declare_json: ?[]const u8 = null,
    /// Raw text completion fields (`POST /v1/completions` — bypasses chat template & control-tag parser).
    raw_prompt: ?[]const u8 = null,
    raw_prompt_tokens: ?[]const u32 = null,
    stop_sequences: []const []const u8 = &.{},
    echo: bool = false,
};

pub const GenerationStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    prefill_tps: f64 = 0.0,
    decode_tps: f64 = 0.0,
    accept_rate: f64 = 0.0,
    ttft_ms: f64 = 0.0,
    stopped_by_eos: bool = true,
};

pub const TokenSink = struct {
    ctx: *anyopaque,
    on_bytes_fn: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!bool,
    on_token_id_fn: ?*const fn (ctx: *anyopaque, id: u32) anyerror!bool = null,
    is_cancelled_fn: ?*const fn (ctx: *anyopaque) bool = null,
    heartbeat_fn: ?*const fn (ctx: *anyopaque) anyerror!void = null,

    /// Push decoded bytes or control-token strings (`<|...|>`).
    /// Returns `false` when `<|content_model_end_sampling|>` / EOS is reached or client closed.
    pub fn emitBytes(self: TokenSink, bytes: []const u8) !bool {
        return self.on_bytes_fn(self.ctx, bytes);
    }

    /// Push a token ID directly using a `Tokenizer` (zero heap allocation).
    pub fn emitToken(self: TokenSink, tok: *const tokenizer.Tokenizer, id: u32) !bool {
        if (self.on_token_id_fn) |f| return f(self.ctx, id);
        var buf: [256]u8 = undefined;
        return self.on_bytes_fn(self.ctx, tok.decodeTokenBytes(id, &buf));
    }

    /// Non-blocking check for client socket disconnect / write failure (safe to call between prefill chunks).
    pub fn isCancelled(self: TokenSink) bool {
        if (self.is_cancelled_fn) |f| return f(self.ctx);
        return false;
    }

    /// Optional periodic SSE keep-alive heartbeat during long cold prefills.
    pub fn heartbeat(self: TokenSink) !void {
        if (self.heartbeat_fn) |f| return f(self.ctx);
    }
};

/// Non-blocking TCP peer disconnect detector (preserves any pipelined unread bytes via `MSG_PEEK`).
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
        return err != @intFromEnum(std.c.E.INTR);
    }
    if (rc == 0) return false;
    if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.HUP | std.c.POLL.NVAL)) != 0) {
        // On macOS, POLLHUP can arrive alongside unread buffered bytes on a half-closed socket;
        // if POLLERR/POLLNVAL is set, the socket is definitely dead.
        if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.NVAL)) != 0) return true;
    }
    if ((pfd[0].revents & (std.c.POLL.IN | std.c.POLL.HUP)) != 0) {
        var peek_byte: [1]u8 = undefined;
        const n = std.c.recv(fd, &peek_byte, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
        if (n == 0) return true; // Peer sent FIN (EOF)
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @intFromEnum(std.c.E.AGAIN) or err == @intFromEnum(std.c.E.INTR)) {
                return (pfd[0].revents & std.c.POLL.HUP) != 0;
            }
            return true;
        }
        // n > 0: peer sent pipelined bytes; if POLLHUP is also set, wait until write fails or EOF.
        return false;
    }
    return false;
}

pub const GenerateFn = *const fn (
    engine_ctx: ?*anyopaque,
    allocator: Allocator,
    req: *const ChatRequest,
    sink: TokenSink,
) anyerror!GenerationStats;

// ============================================================================
// Inkling 2 Control-Token Streaming State Machine
// ============================================================================

pub const DeltaKind = enum {
    reasoning_content,
    content,
    tool_json_delta,
    tool_json_end,
};

/// Zero-allocation streaming parser that strips Inkling 2 `<|...|>` control tokens on the fly,
/// routes thinking tokens to `.reasoning_content` and answer tokens to `.content`, and holds
/// incomplete multi-byte UTF-8 tails across BPE token boundaries so SSE JSON is always valid UTF-8.
pub const ControlStreamParser = struct {
    pub const EmitFn = *const fn (ctx: *anyopaque, kind: DeltaKind, utf8_text: []const u8) anyerror!void;

    pub const State = enum {
        /// Initial state before any `<|...|>` tag. If raw text arrives first (prefilled assistant prompt),
        /// it routes directly to `.content`.
        start,
        /// Saw `<|message_model|>`; ignoring optional assistant/tool header name until `<|content_*|>`.
        model_header,
        /// Inside `<|content_thinking|> ... <|end_message|>`.
        thinking,
        /// Inside `<|content_text|> ... <|end_message|>`.
        text,
        /// Inside `<|content_invoke_tool_json|> ... <|end_message|>` (suppressed from plain text).
        tool_json,
        /// Saw `<|end_message|>`; waiting for next `<|message_model|>` or `<|content_model_end_sampling|>`.
        between_messages,
        /// Saw `<|content_model_end_sampling|>` or `<|endoftext|>`.
        done,
    };

    state: State = .start,
    emit_ctx: *anyopaque,
    emit_fn: EmitFn,

    // Partial `<|...|>` control-token buffer for raw byte chunk streaming
    tag_buf: [64]u8 = undefined,
    tag_len: usize = 0,

    // Incomplete multi-byte UTF-8 sequence tail across BPE tokens
    utf8_tail: [4]u8 = undefined,
    utf8_tail_len: usize = 0,
    truncated_in_tool_json: bool = false,

    pub fn init(emit_ctx: *anyopaque, emit_fn: EmitFn) ControlStreamParser {
        return .{
            .emit_ctx = emit_ctx,
            .emit_fn = emit_fn,
        };
    }

    pub fn isDone(self: *const ControlStreamParser) bool {
        return self.state == .done;
    }

    /// Fast-path when feeding token IDs directly from `engine.zig`.
    /// Returns `false` once EOS (`<|content_model_end_sampling|>` / `<|endoftext|>`) is reached.
    pub fn feedToken(self: *ControlStreamParser, tok: *const tokenizer.Tokenizer, id: u32) !bool {
        if (self.state == .done) return false;
        if (tok.isSpecialToken(id)) {
            try self.flushPendingTagAsText();
            switch (id) {
                SpecialTokens.message_model => {
                    try self.transitionTo(.model_header);
                },
                SpecialTokens.content_thinking => {
                    try self.transitionTo(.thinking);
                },
                SpecialTokens.content_text,
                SpecialTokens.content_tool_error,
                SpecialTokens.content_invoke_tool_text,
                => {
                    try self.transitionTo(.text);
                },
                SpecialTokens.content_invoke_tool_json => {
                    try self.transitionTo(.tool_json);
                },
                SpecialTokens.end_message => {
                    try self.transitionTo(.between_messages);
                },
                SpecialTokens.content_model_end_sampling,
                SpecialTokens.endoftext,
                => {
                    try self.transitionTo(.done);
                    return false;
                },
                else => {},
            }
            return true;
        }

        var buf: [256]u8 = undefined;
        const raw = tok.decodeTokenBytes(id, &buf);
        try self.emitPayloadBytes(raw);
        return self.state != .done;
    }

    /// Incremental byte/string feeder that detects `<|...|>` control tags even when split across chunks.
    /// Returns `false` once EOS (`<|content_model_end_sampling|>` / `<|endoftext|>`) is reached.
    pub fn feedBytes(self: *ControlStreamParser, input: []const u8) !bool {
        if (self.state == .done) return false;

        var i: usize = 0;
        while (i < input.len and self.state != .done) {
            if (self.tag_len > 0) {
                const ch = input[i];
                // Wait for second char '|' right after '<'
                if (self.tag_len == 1 and ch != '|') {
                    try self.flushPendingTagAsText();
                    continue;
                }
                if (ch == '<') {
                    // Unclosed '<|...' followed by another '<': flush previous as literal text
                    try self.flushPendingTagAsText();
                    continue;
                }
                if (self.tag_len >= self.tag_buf.len) {
                    try self.flushPendingTagAsText();
                    continue;
                }
                self.tag_buf[self.tag_len] = ch;
                self.tag_len += 1;
                i += 1;

                if (self.tag_len >= 4 and self.tag_buf[self.tag_len - 2] == '|' and self.tag_buf[self.tag_len - 1] == '>') {
                    const tag = self.tag_buf[0..self.tag_len];
                    self.tag_len = 0;
                    if (!(try self.handleControlTag(tag))) {
                        // Not a known control tag: emit literally if in thinking/text
                        try self.emitPayloadBytes(tag);
                    }
                }
                continue;
            }

            const rel_lt = std.mem.indexOfScalar(u8, input[i..], '<') orelse {
                try self.emitPayloadBytes(input[i..]);
                break;
            };
            if (rel_lt > 0) {
                try self.emitPayloadBytes(input[i .. i + rel_lt]);
            }
            i += rel_lt;
            self.tag_buf[0] = '<';
            self.tag_len = 1;
            i += 1;
        }

        return self.state != .done;
    }

    pub fn finish(self: *ControlStreamParser) !void {
        if (self.state != .done) {
            try self.flushPendingTagAsText();
        } else {
            self.tag_len = 0;
        }
        try self.flushUtf8Tail();
        if (self.state == .tool_json) {
            // Generation stopped mid-tool-call (e.g. `max_tokens` cutoff before `<|end_message|>`):
            // never finalize an incomplete tool invocation as an executable call.
            self.truncated_in_tool_json = true;
        }
    }

    fn transitionTo(self: *ControlStreamParser, next: State) !void {
        try self.flushUtf8Tail();
        if (self.state == .tool_json) {
            try self.emit_fn(self.emit_ctx, .tool_json_end, "");
        }
        if (next == .tool_json) {
            self.truncated_in_tool_json = false;
        }
        self.state = next;
    }

    fn handleControlTag(self: *ControlStreamParser, tag: []const u8) !bool {
        if (std.mem.eql(u8, tag, "<|message_model|>")) {
            try self.transitionTo(.model_header);
            return true;
        }
        if (std.mem.eql(u8, tag, "<|content_thinking|>")) {
            try self.transitionTo(.thinking);
            return true;
        }
        if (std.mem.eql(u8, tag, "<|content_text|>") or
            std.mem.eql(u8, tag, "<|content_tool_error|>") or
            std.mem.eql(u8, tag, "<|content_invoke_tool_text|>"))
        {
            try self.transitionTo(.text);
            return true;
        }
        if (std.mem.eql(u8, tag, "<|content_invoke_tool_json|>")) {
            try self.transitionTo(.tool_json);
            return true;
        }
        if (std.mem.eql(u8, tag, "<|end_message|>")) {
            try self.transitionTo(.between_messages);
            return true;
        }
        if (std.mem.eql(u8, tag, "<|content_model_end_sampling|>") or
            std.mem.eql(u8, tag, "<|endoftext|>"))
        {
            try self.transitionTo(.done);
            return true;
        }
        // Suppress any other Inkling `<|message_*|>`, `<|content_*|>`, `<|unused*|>`, `<|begin_of_text|>` tags
        if (std.mem.startsWith(u8, tag, "<|message_") or
            std.mem.startsWith(u8, tag, "<|content_") or
            std.mem.startsWith(u8, tag, "<|unused") or
            std.mem.eql(u8, tag, "<|begin_of_text|>"))
        {
            try self.flushUtf8Tail();
            if (self.state == .tool_json) {
                try self.emit_fn(self.emit_ctx, .tool_json_end, "");
                self.state = .between_messages;
            }
            return true;
        }
        return false;
    }

    fn flushPendingTagAsText(self: *ControlStreamParser) !void {
        if (self.tag_len == 0) return;
        var tmp: [64]u8 = undefined;
        const n = self.tag_len;
        @memcpy(tmp[0..n], self.tag_buf[0..n]);
        self.tag_len = 0;
        try self.emitPayloadBytes(tmp[0..n]);
    }

    fn currentKind(self: *ControlStreamParser) ?DeltaKind {
        return switch (self.state) {
            .start => blk: {
                self.state = .text;
                break :blk .content;
            },
            .thinking => .reasoning_content,
            .text => .content,
            .tool_json => .tool_json_delta,
            .model_header, .between_messages, .done => null,
        };
    }

    fn emitPayloadBytes(self: *ControlStreamParser, raw: []const u8) !void {
        if (raw.len == 0) return;
        const kind = self.currentKind() orelse return;

        // Fast path: no buffered UTF-8 tail and `raw` ends on a complete UTF-8 boundary
        if (self.utf8_tail_len == 0) {
            const split = findCompleteUtf8Prefix(raw);
            if (split > 0) {
                try self.emit_fn(self.emit_ctx, kind, raw[0..split]);
            }
            const rem = raw[split..];
            if (rem.len > 0) {
                @memcpy(self.utf8_tail[0..rem.len], rem);
                self.utf8_tail_len = rem.len;
            }
            return;
        }

        // Stitch `utf8_tail` with `raw`
        var combined_stack: [320]u8 = undefined;
        if (self.utf8_tail_len + raw.len <= combined_stack.len) {
            const total = self.utf8_tail_len + raw.len;
            @memcpy(combined_stack[0..self.utf8_tail_len], self.utf8_tail[0..self.utf8_tail_len]);
            @memcpy(combined_stack[self.utf8_tail_len..total], raw);
            self.utf8_tail_len = 0;

            const split = findCompleteUtf8Prefix(combined_stack[0..total]);
            if (split > 0) {
                try self.emit_fn(self.emit_ctx, kind, combined_stack[0..split]);
            }
            const rem = combined_stack[split..total];
            if (rem.len > 0) {
                @memcpy(self.utf8_tail[0..rem.len], rem);
                self.utf8_tail_len = rem.len;
            }
            return;
        }

        try self.flushUtf8Tail();
        const split = findCompleteUtf8Prefix(raw);
        if (split > 0) {
            try self.emit_fn(self.emit_ctx, kind, raw[0..split]);
        }
        const rem = raw[split..];
        if (rem.len > 0) {
            @memcpy(self.utf8_tail[0..rem.len], rem);
            self.utf8_tail_len = rem.len;
        }
    }

    fn flushUtf8Tail(self: *ControlStreamParser) !void {
        if (self.utf8_tail_len == 0) return;
        const kind: DeltaKind = switch (self.state) {
            .thinking => .reasoning_content,
            .tool_json => .tool_json_delta,
            else => .content,
        };
        const len = self.utf8_tail_len;
        self.utf8_tail_len = 0;
        if (std.unicode.utf8ValidateSlice(self.utf8_tail[0..len])) {
            try self.emit_fn(self.emit_ctx, kind, self.utf8_tail[0..len]);
        } else {
            try self.emit_fn(self.emit_ctx, kind, "\xEF\xBF\xBD");
        }
    }
};

fn findCompleteUtf8Prefix(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    // Inspect up to the last 3 bytes for an unfinished multi-byte UTF-8 sequence
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const idx = bytes.len - back;
        const b = bytes[idx];
        if ((b & 0x80) == 0) {
            return bytes.len;
        }
        if ((b & 0xC0) == 0xC0) {
            const expected_len: usize = if ((b & 0xE0) == 0xC0)
                2
            else if ((b & 0xF0) == 0xE0)
                3
            else if ((b & 0xF8) == 0xF0)
                4
            else
                return bytes.len;
            if (back < expected_len) {
                return idx;
            }
            return bytes.len;
        }
    }
    return bytes.len;
}

// ============================================================================
// OpenAI JSON Request Parsing & JSON Escaping Helpers
// ============================================================================

pub fn parseChatRequest(allocator: Allocator, body: []const u8) !ChatRequest {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    // Note: caller typically passes a per-request ArenaAllocator so strings remain valid for request lifetime.
    if (parsed.value != .object) return error.InvalidRequestJson;
    const obj = parsed.value.object;

    var req = ChatRequest{
        .model = "",
        .messages = &.{},
    };

    if (obj.get("model")) |v| {
        if (v == .string) req.model = v.string;
    }
    if (obj.get("max_completion_tokens")) |v| {
        if (v != .null) req.max_tokens = try jsonToU32(v);
    } else if (obj.get("max_tokens")) |v| {
        if (v != .null) req.max_tokens = try jsonToU32(v);
    }
    if (obj.get("temperature")) |v| {
        req.temperature = try jsonToF32(v);
    }
    if (obj.get("top_p")) |v| {
        req.top_p = try jsonToF32(v);
    }
    if (obj.get("stream")) |v| {
        if (v == .bool) req.stream = v.bool;
    }
    if (obj.get("stream_options")) |v| {
        if (v == .object) {
            if (v.object.get("include_usage")) |iu| {
                if (iu == .bool) req.stream_include_usage = iu.bool;
            }
        }
    }
    if (obj.get("prefill_assistant_text")) |v| {
        if (v == .bool) req.prefill_assistant_text = v.bool;
    }

    var explicit_effort = false;
    if (obj.get("reasoning_effort")) |v| {
        switch (v) {
            .string => |s| {
                req.reasoning_effort = s;
                explicit_effort = true;
            },
            .float => |f| {
                req.reasoning_effort = try std.fmt.allocPrint(allocator, "{d}", .{f});
                explicit_effort = true;
            },
            .integer => |i| {
                req.reasoning_effort = try std.fmt.allocPrint(allocator, "{d}", .{i});
                explicit_effort = true;
            },
            .null => {},
            else => return error.InvalidReasoningEffort,
        }
    }

    var explicit_thinking: ?bool = null;
    if (obj.get("enable_thinking")) |v| {
        if (v == .bool) explicit_thinking = v.bool;
    } else if (obj.get("chat_template_kwargs")) |v| {
        if (v == .object) {
            if (v.object.get("enable_thinking")) |et| {
                if (et == .bool) explicit_thinking = et.bool;
            }
        }
    }

    if (explicit_thinking) |et| {
        req.enable_thinking = et;
        if (!et and !explicit_effort) {
            req.reasoning_effort = "none";
        } else if (et and !explicit_effort) {
            req.reasoning_effort = "high";
        }
    } else if (explicit_effort) {
        const trimmed = std.mem.trim(u8, req.reasoning_effort, " \t\r\n");
        req.enable_thinking = !(std.mem.eql(u8, trimmed, "none") or std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "0.0"));
    }

    if (obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            var td_buf: std.ArrayList(u8) = .empty;
            try td_buf.append(allocator, '[');
            for (tv.array.items, 0..) |tool_item, tidx| {
                if (tool_item != .object) return error.InvalidTools;
                if (tidx > 0) try td_buf.append(allocator, ',');
                const tool_obj = tool_item.object;
                const fn_obj = if (tool_obj.get("function")) |fv|
                    (if (fv == .object) fv.object else return error.InvalidTools)
                else
                    tool_obj;
                const fn_name = if (fn_obj.get("name")) |nv|
                    (if (nv == .string) nv.string else return error.InvalidTools)
                else
                    return error.InvalidTools;
                const fn_desc = if (fn_obj.get("description")) |dv|
                    (if (dv == .string) dv.string else "")
                else
                    "";
                const tool_type = if (tool_obj.get("type")) |ttv|
                    (if (ttv == .string and ttv.string.len > 0) ttv.string else "function")
                else
                    "function";

                try td_buf.appendSlice(allocator, "{\"description\":");
                try appendJsonString(allocator, &td_buf, fn_desc);
                try td_buf.appendSlice(allocator, ",\"name\":");
                try appendJsonString(allocator, &td_buf, fn_name);
                try td_buf.appendSlice(allocator, ",\"parameters\":");
                if (fn_obj.get("parameters")) |pv| {
                    if (pv == .object) {
                        try appendCanonicalJsonValue(allocator, &td_buf, pv);
                    } else {
                        try td_buf.appendSlice(allocator, "{}");
                    }
                } else {
                    try td_buf.appendSlice(allocator, "{}");
                }
                try td_buf.appendSlice(allocator, ",\"type\":");
                try appendJsonString(allocator, &td_buf, tool_type);
                try td_buf.append(allocator, '}');
            }
            try td_buf.append(allocator, ']');
            req.tools_declare_json = try td_buf.toOwnedSlice(allocator);
        }
    }

    const msgs_val = obj.get("messages") orelse return error.MissingMessages;
    if (msgs_val != .array or msgs_val.array.items.len == 0) return error.MissingMessages;

    const msgs = try allocator.alloc(ChatMessage, msgs_val.array.items.len);
    for (msgs_val.array.items, 0..) |item, idx| {
        if (item != .object) return error.InvalidMessage;
        const mobj = item.object;
        const role_v = mobj.get("role") orelse return error.InvalidMessage;
        if (role_v != .string) return error.InvalidMessage;

        var content_str: []const u8 = "";
        if (mobj.get("content")) |cv| {
            switch (cv) {
                .string => |s| content_str = s,
                .null => content_str = "",
                .array => |arr| {
                    var joined: std.ArrayList(u8) = .empty;
                    for (arr.items) |part| {
                        if (part == .string) {
                            try joined.appendSlice(allocator, part.string);
                        } else if (part == .object) {
                            const pobj = part.object;
                            if (pobj.get("text")) |tv| {
                                if (tv == .string) try joined.appendSlice(allocator, tv.string);
                            }
                        }
                    }
                    content_str = try joined.toOwnedSlice(allocator);
                },
                else => return error.InvalidMessage,
            }
        }

        const reasoning_str: ?[]const u8 = if (mobj.get("reasoning_content")) |rv|
            (if (rv == .string) rv.string else null)
        else if (mobj.get("reasoning")) |rv2|
            (if (rv2 == .string) rv2.string else null)
        else
            null;

        const name_str: ?[]const u8 = if (mobj.get("name")) |nv|
            (if (nv == .string) nv.string else null)
        else
            null;

        const tc_id: ?[]const u8 = if (mobj.get("tool_call_id")) |tv|
            (if (tv == .string) tv.string else null)
        else
            null;

        var parsed_tcs: []const tokenizer.ToolCall = &.{};
        if (mobj.get("tool_calls")) |tcv| {
            if (tcv == .array and tcv.array.items.len > 0) {
                const tcs = try allocator.alloc(tokenizer.ToolCall, tcv.array.items.len);
                for (tcv.array.items, 0..) |tc_item, k| {
                    if (tc_item != .object) return error.InvalidToolCall;
                    const tc_obj = tc_item.object;
                    const call_id = if (tc_obj.get("id")) |iv|
                        (if (iv == .string and iv.string.len > 0) iv.string else "call_0")
                    else
                        "call_0";
                    const fn_obj = if (tc_obj.get("function")) |fv|
                        (if (fv == .object) fv.object else return error.InvalidToolCall)
                    else
                        tc_obj;
                    const fn_name = if (fn_obj.get("name")) |nv|
                        (if (nv == .string) nv.string else return error.InvalidToolCall)
                    else
                        return error.InvalidToolCall;

                    var args_json: []const u8 = "{}";
                    if (fn_obj.get("arguments") orelse fn_obj.get("args")) |av| {
                        switch (av) {
                            .string => |as| {
                                const trimmed_args = std.mem.trim(u8, as, " \t\r\n");
                                if (trimmed_args.len > 0) {
                                    const sub = std.json.parseFromSlice(std.json.Value, allocator, trimmed_args, .{}) catch return error.InvalidToolCall;
                                    if (sub.value != .object) return error.InvalidToolCall;
                                    var abuf: std.ArrayList(u8) = .empty;
                                    try appendCanonicalJsonValue(allocator, &abuf, sub.value);
                                    args_json = try abuf.toOwnedSlice(allocator);
                                }
                            },
                            .object => {
                                var abuf: std.ArrayList(u8) = .empty;
                                try appendCanonicalJsonValue(allocator, &abuf, av);
                                args_json = try abuf.toOwnedSlice(allocator);
                            },
                            .null => {},
                            else => return error.InvalidToolCall,
                        }
                    }

                    tcs[k] = .{
                        .id = call_id,
                        .name = fn_name,
                        .arguments_json = args_json,
                    };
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
        };
    }
    req.messages = msgs;
    return req;
}

/// Parses an OpenAI `POST /v1/completions` request body (`prompt` as string or token-ID array,
/// optional `stop` string/array, `echo`, `max_tokens`, `stream`, and `stream_options.include_usage`).
pub fn parseCompletionRequest(allocator: Allocator, body: []const u8) !ChatRequest {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    if (parsed.value != .object) return error.InvalidRequestJson;
    const obj = parsed.value.object;

    var req = ChatRequest{
        .model = "",
        .messages = &.{},
        .enable_thinking = false,
        .reasoning_effort = "none",
    };

    if (obj.get("model")) |v| {
        if (v == .string) req.model = v.string;
    }
    if (obj.get("max_completion_tokens")) |v| {
        if (v != .null) req.max_tokens = try jsonToU32(v);
    } else if (obj.get("max_tokens")) |v| {
        if (v != .null) req.max_tokens = try jsonToU32(v);
    }
    if (obj.get("temperature")) |v| {
        req.temperature = try jsonToF32(v);
    }
    if (obj.get("top_p")) |v| {
        req.top_p = try jsonToF32(v);
    }
    if (obj.get("stream")) |v| {
        if (v == .bool) req.stream = v.bool;
    }
    if (obj.get("stream_options")) |v| {
        if (v == .object) {
            if (v.object.get("include_usage")) |iu| {
                if (iu == .bool) req.stream_include_usage = iu.bool;
            }
        }
    }
    if (obj.get("echo")) |v| {
        if (v == .bool) req.echo = v.bool;
    }

    const prompt_val = obj.get("prompt") orelse return error.MissingPrompt;
    switch (prompt_val) {
        .string => |s| req.raw_prompt = s,
        .array => |arr| {
            if (arr.items.len == 0) {
                req.raw_prompt = "";
            } else if (arr.items[0] == .string) {
                req.raw_prompt = arr.items[0].string;
            } else {
                const ids = try allocator.alloc(u32, arr.items.len);
                for (arr.items, 0..) |item, idx| {
                    if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                        return error.InvalidPromptTokens;
                    }
                    ids[idx] = @intCast(item.integer);
                }
                req.raw_prompt_tokens = ids;
            }
        },
        else => return error.InvalidPrompt,
    }

    if (obj.get("stop")) |sv| {
        switch (sv) {
            .null => {},
            .string => |s| {
                if (s.len > 0) {
                    const stops = try allocator.alloc([]const u8, 1);
                    stops[0] = s;
                    req.stop_sequences = stops;
                }
            },
            .array => |arr| {
                var stops: std.ArrayList([]const u8) = .empty;
                for (arr.items) |item| {
                    if (item != .string) return error.InvalidStopSequence;
                    if (item.string.len > 0) try stops.append(allocator, item.string);
                }
                req.stop_sequences = try stops.toOwnedSlice(allocator);
            },
            else => return error.InvalidStopSequence,
        }
    }

    return req;
}

/// Raw UTF-8 completion stream processor for `POST /v1/completions` (and raw base-model CLI runs).
/// Suppresses EOS markers (`<|endoftext|>` / `<|content_model_end_sampling|>`), holds back
/// partial UTF-8 codepoints and potential `stop` sequence prefixes across token boundaries,
/// and halts generation immediately when a `stop` string matches.
pub const RawCompletionStreamer = struct {
    pub const EmitFn = *const fn (ctx: *anyopaque, utf8_text: []const u8) anyerror!void;

    alloc: Allocator,
    stops: []const []const u8,
    max_stop_len: usize,
    emit_ctx: *anyopaque,
    emit_fn: EmitFn,
    pending: std.ArrayList(u8) = .empty,
    done: bool = false,
    stopped_by_stop_seq: bool = false,

    pub fn init(
        alloc: Allocator,
        stops: []const []const u8,
        emit_ctx: *anyopaque,
        emit_fn: EmitFn,
    ) RawCompletionStreamer {
        var max_len: usize = 0;
        for (stops) |s| {
            if (s.len > max_len) max_len = s.len;
        }
        return .{
            .alloc = alloc,
            .stops = stops,
            .max_stop_len = max_len,
            .emit_ctx = emit_ctx,
            .emit_fn = emit_fn,
        };
    }

    pub fn feedToken(self: *RawCompletionStreamer, tok: *const tokenizer.Tokenizer, id: u32) !bool {
        if (self.done) return false;
        if (id == SpecialTokens.endoftext or id == SpecialTokens.content_model_end_sampling) {
            self.done = true;
            return false;
        }
        var buf: [256]u8 = undefined;
        const decoded = tok.decodeTokenBytes(id, &buf);
        return self.feedBytes(decoded);
    }

    pub fn feedBytes(self: *RawCompletionStreamer, raw: []const u8) !bool {
        if (self.done) return false;
        if (std.mem.eql(u8, raw, "<|endoftext|>") or std.mem.eql(u8, raw, "<|content_model_end_sampling|>")) {
            self.done = true;
            return false;
        }
        if (raw.len == 0) return true;

        try self.pending.appendSlice(self.alloc, raw);

        // Check for earliest stop-sequence match in `pending`
        var earliest_pos: ?usize = null;
        for (self.stops) |stop| {
            if (stop.len == 0) continue;
            if (std.mem.indexOf(u8, self.pending.items, stop)) |pos| {
                if (earliest_pos == null or pos < earliest_pos.?) {
                    earliest_pos = pos;
                }
            }
        }
        if (earliest_pos) |pos| {
            self.pending.items.len = pos;
            self.done = true;
            self.stopped_by_stop_seq = true;
            try self.flushAll();
            return false;
        }

        // Hold back at most `max_stop_len - 1` bytes so multi-token stop sequences never leak partially
        const holdback: usize = if (self.max_stop_len > 1) self.max_stop_len - 1 else 0;
        if (self.pending.items.len <= holdback) return true;

        const safe_end = self.pending.items.len - holdback;
        const utf8_end = findCompleteUtf8Prefix(self.pending.items[0..safe_end]);
        if (utf8_end > 0) {
            try self.emit_fn(self.emit_ctx, self.pending.items[0..utf8_end]);
            const rem = self.pending.items.len - utf8_end;
            if (rem > 0) {
                std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[utf8_end..]);
            }
            self.pending.items.len = rem;
        }
        return true;
    }

    pub fn finish(self: *RawCompletionStreamer) !void {
        try self.flushAll();
    }

    fn flushAll(self: *RawCompletionStreamer) !void {
        if (self.pending.items.len > 0) {
            const items = self.pending.items;
            if (std.unicode.utf8ValidateSlice(items)) {
                try self.emit_fn(self.emit_ctx, items);
            } else {
                const valid_prefix = findCompleteUtf8Prefix(items);
                if (valid_prefix > 0 and std.unicode.utf8ValidateSlice(items[0..valid_prefix])) {
                    try self.emit_fn(self.emit_ctx, items[0..valid_prefix]);
                }
                try self.emit_fn(self.emit_ctx, "\xEF\xBF\xBD");
            }
            self.pending.clearRetainingCapacity();
        }
    }
};

pub fn appendCanonicalJsonValue(allocator: Allocator, out: *std.ArrayList(u8), val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| try appendFmt(allocator, out, "{d}", .{i}),
        .float => |f| try appendFmt(allocator, out, "{d}", .{f}),
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .string => |s| try appendJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |elem, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendCanonicalJsonValue(allocator, out, elem);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            const keys = try allocator.alloc([]const u8, obj.count());
            defer allocator.free(keys);
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) {
                keys[idx] = entry.key_ptr.*;
            }
            std.mem.sort([]const u8, keys, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            try out.append(allocator, '{');
            for (keys, 0..) |k, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendJsonString(allocator, out, k);
                try out.append(allocator, ':');
                try appendCanonicalJsonValue(allocator, out, obj.get(k).?);
            }
            try out.append(allocator, '}');
        },
    }
}

fn parseInvokedToolJson(alloc: Allocator, raw_json: []const u8, call_idx: usize) !?tokenizer.ToolCall {
    const trimmed = std.mem.trim(u8, raw_json, " \t\r\n");
    if (trimmed.len == 0) return null;
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, trimmed, .{}) catch return null;
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const name_v = obj.get("name") orelse return null;
    if (name_v != .string or name_v.string.len == 0) return null;

    var args_json: []const u8 = "{}";
    if (obj.get("args") orelse obj.get("arguments")) |av| {
        switch (av) {
            .string => |s| args_json = if (s.len > 0) s else "{}",
            .null => args_json = "{}",
            else => {
                var abuf: std.ArrayList(u8) = .empty;
                try appendCanonicalJsonValue(alloc, &abuf, av);
                args_json = try abuf.toOwnedSlice(alloc);
            },
        }
    }

    const cid = try std.fmt.allocPrint(alloc, "call_{d}", .{call_idx});
    return .{
        .id = cid,
        .name = name_v.string,
        .arguments_json = args_json,
    };
}

pub const IncompleteToolCall = struct {
    index: usize,
    id: []const u8,
    name: []const u8,
};

pub const ToolDeltaEvent = union(enum) {
    header: struct {
        id: []const u8,
        name: []const u8,
    },
    args_piece: []const u8,
};

const InklingTopLevelScan = struct {
    name_json_slice: ?[]const u8 = null,
    args_obj_start: ?usize = null,
    args_obj_limit: usize = 0,
    args_obj_complete: bool = false,
    args_non_object: bool = false,
};

fn skipJsonWs(s: []const u8, idx: usize) usize {
    var i = idx;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    return i;
}

/// Scans a JSON string starting at `s[start] == '"'`. Returns index right after closing `"` when complete.
fn scanJsonStringEnd(s: []const u8, start: usize) ?usize {
    if (start >= s.len or s[start] != '"') return null;
    var i: usize = start + 1;
    var esc = false;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (esc) {
            esc = false;
            continue;
        }
        if (ch == '\\') {
            esc = true;
            continue;
        }
        if (ch == '"') return i + 1;
    }
    return null;
}

/// Scans any complete JSON value starting at `s[start]`, returning index right after it when complete.
fn scanCompleteJsonValue(s: []const u8, start: usize) ?usize {
    if (start >= s.len) return null;
    switch (s[start]) {
        '"' => return scanJsonStringEnd(s, start),
        '{', '[' => {
            const open_ch = s[start];
            const close_ch: u8 = if (open_ch == '{') '}' else ']';
            var depth: usize = 1;
            var i: usize = start + 1;
            var in_str = false;
            var esc = false;
            while (i < s.len) : (i += 1) {
                const ch = s[i];
                if (in_str) {
                    if (esc) {
                        esc = false;
                    } else if (ch == '\\') {
                        esc = true;
                    } else if (ch == '"') {
                        in_str = false;
                    }
                    continue;
                }
                if (ch == '"') {
                    in_str = true;
                } else if (ch == open_ch) {
                    depth += 1;
                } else if (ch == close_ch) {
                    depth -= 1;
                    if (depth == 0) return i + 1;
                }
            }
            return null;
        },
        else => {
            var i = start;
            while (i < s.len) : (i += 1) {
                const ch = s[i];
                if (ch == ',' or ch == '}' or ch == ']' or ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') {
                    return if (i > start) i else null;
                }
            }
            return null;
        },
    }
}

fn scanInklingToolJsonTopLevel(raw: []const u8) InklingTopLevelScan {
    var out: InklingTopLevelScan = .{};
    var i = skipJsonWs(raw, 0);
    if (i >= raw.len or raw[i] != '{') return out;
    i += 1;

    while (i < raw.len) {
        i = skipJsonWs(raw, i);
        if (i >= raw.len or raw[i] == '}') break;
        if (raw[i] == ',') {
            i = skipJsonWs(raw, i + 1);
            if (i >= raw.len) break;
        }
        if (raw[i] != '"') break;
        const key_end = scanJsonStringEnd(raw, i) orelse break;
        const key_inner = raw[i + 1 .. key_end - 1];
        i = skipJsonWs(raw, key_end);
        if (i >= raw.len or raw[i] != ':') break;
        i = skipJsonWs(raw, i + 1);
        if (i >= raw.len) break;

        if (std.mem.eql(u8, key_inner, "name")) {
            const val_end = scanJsonStringEnd(raw, i) orelse break;
            if (val_end > i + 2) {
                out.name_json_slice = raw[i..val_end];
            }
            i = val_end;
            continue;
        }

        if (std.mem.eql(u8, key_inner, "args") or std.mem.eql(u8, key_inner, "arguments")) {
            if (raw[i] == '{') {
                out.args_obj_start = i;
                var depth: usize = 1;
                var j: usize = i + 1;
                var in_str = false;
                var esc = false;
                while (j < raw.len) : (j += 1) {
                    const ch = raw[j];
                    if (in_str) {
                        if (esc) {
                            esc = false;
                        } else if (ch == '\\') {
                            esc = true;
                        } else if (ch == '"') {
                            in_str = false;
                        }
                        continue;
                    }
                    if (ch == '"') {
                        in_str = true;
                    } else if (ch == '{') {
                        depth += 1;
                    } else if (ch == '}') {
                        depth -= 1;
                        if (depth == 0) {
                            out.args_obj_limit = j + 1;
                            out.args_obj_complete = true;
                            i = j + 1;
                            break;
                        }
                    }
                }
                if (!out.args_obj_complete) {
                    out.args_obj_limit = raw.len;
                    break;
                }
                continue;
            } else {
                out.args_non_object = true;
                i = scanCompleteJsonValue(raw, i) orelse break;
                continue;
            }
        }

        i = scanCompleteJsonValue(raw, i) orelse break;
    }
    return out;
}

/// Incremental streamer for Inkling `<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`.
/// Emits `function.name` immediately once `"name"` finishes, streams JSON-object `"args"` pieces live as tokens arrive,
/// and leaves `max_tokens`-truncated calls unclosed.
pub const InklingToolDeltaStreamer = struct {
    in_call: bool = false,
    tc_idx: usize = 0,
    buf: std.ArrayList(u8) = .empty,
    header_sent: bool = false,
    call_id: []const u8 = "",
    fn_name: []const u8 = "",
    args_started: bool = false,
    args_streamed_off: usize = 0,
    args_complete: bool = false,

    pub fn resetCall(self: *InklingToolDeltaStreamer) void {
        self.in_call = false;
        self.buf.clearRetainingCapacity();
        self.header_sent = false;
        self.call_id = "";
        self.fn_name = "";
        self.args_started = false;
        self.args_streamed_off = 0;
        self.args_complete = false;
    }

    pub fn incompleteInfo(self: *const InklingToolDeltaStreamer, alloc: Allocator, next_idx: usize) !?IncompleteToolCall {
        if (!self.in_call) return null;
        const cid = if (self.call_id.len > 0) self.call_id else try std.fmt.allocPrint(alloc, "call_{d}", .{next_idx});
        return .{
            .index = if (self.header_sent) self.tc_idx else next_idx,
            .id = cid,
            .name = self.fn_name,
        };
    }

    pub fn feed(
        self: *InklingToolDeltaStreamer,
        alloc: Allocator,
        tc_idx: usize,
        utf8_chunk: []const u8,
        events: *std.ArrayList(ToolDeltaEvent),
    ) !void {
        if (utf8_chunk.len == 0) return;
        if (!self.in_call) {
            self.resetCall();
            self.in_call = true;
            self.tc_idx = tc_idx;
        }
        try self.buf.appendSlice(alloc, utf8_chunk);
        const scan = scanInklingToolJsonTopLevel(self.buf.items);

        if (!self.header_sent) {
            if (scan.name_json_slice) |ns| {
                if (std.json.parseFromSlice([]const u8, alloc, ns, .{})) |parsed_name| {
                    if (parsed_name.value.len > 0) {
                        self.fn_name = parsed_name.value;
                        self.call_id = try std.fmt.allocPrint(alloc, "call_{d}", .{self.tc_idx});
                        self.header_sent = true;
                        try events.append(alloc, .{ .header = .{ .id = self.call_id, .name = self.fn_name } });
                    }
                } else |_| {}
            }
        }

        if (self.header_sent and !self.args_complete and !scan.args_non_object) {
            if (scan.args_obj_start) |a_start| {
                if (!self.args_started) {
                    self.args_started = true;
                    self.args_streamed_off = a_start;
                }
                if (scan.args_obj_limit > self.args_streamed_off) {
                    const window = self.buf.items[self.args_streamed_off..scan.args_obj_limit];
                    const valid_n = findCompleteUtf8Prefix(window);
                    if (valid_n > 0) {
                        const piece = try alloc.dupe(u8, window[0..valid_n]);
                        try events.append(alloc, .{ .args_piece = piece });
                        self.args_streamed_off += valid_n;
                    }
                }
                if (scan.args_obj_complete and self.args_streamed_off == scan.args_obj_limit) {
                    self.args_complete = true;
                }
            }
        }
    }

    pub fn endCall(
        self: *InklingToolDeltaStreamer,
        alloc: Allocator,
        tc_idx: usize,
        events: *std.ArrayList(ToolDeltaEvent),
    ) !bool {
        defer self.resetCall();
        if (!self.in_call and self.buf.items.len == 0) return false;

        if (self.header_sent and self.args_complete) {
            return true;
        }

        const tc = (try parseInvokedToolJson(alloc, self.buf.items, tc_idx)) orelse return false;
        if (!self.header_sent) {
            try events.append(alloc, .{ .header = .{ .id = tc.id, .name = tc.name } });
            try events.append(alloc, .{ .args_piece = tc.arguments_json });
            return true;
        }
        if (!self.args_started) {
            try events.append(alloc, .{ .args_piece = tc.arguments_json });
            return true;
        }
        // Flush any remaining tail of an object value that finished on `.tool_json_end`
        const scan = scanInklingToolJsonTopLevel(self.buf.items);
        if (scan.args_obj_complete and scan.args_obj_limit > self.args_streamed_off) {
            const piece = try alloc.dupe(u8, self.buf.items[self.args_streamed_off..scan.args_obj_limit]);
            try events.append(alloc, .{ .args_piece = piece });
            return true;
        }
        return false;
    }
};

fn jsonToU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else error.InvalidNumber,
        .float => |f| if (f >= 0.0 and f <= @as(f64, std.math.maxInt(u32))) @intFromFloat(f) else error.InvalidNumber,
        else => error.InvalidNumber,
    };
}

fn jsonToF32(v: std.json.Value) !f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => error.InvalidNumber,
    };
}

pub fn appendJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
            0x00...0x07, 0x0B, 0x0E...0x1F => {
                var esc_buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&esc_buf, "\\u{X:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(allocator, esc);
            },
            else => try out.append(allocator, ch),
        }
    }
    try out.append(allocator, '"');
}

fn appendFmt(allocator: Allocator, out: *std.ArrayList(u8), comptime fmt_str: []const u8, args: anytype) !void {
    var stack_buf: [256]u8 = undefined;
    const s = std.fmt.bufPrint(&stack_buf, fmt_str, args) catch {
        const heap_s = try std.fmt.allocPrint(allocator, fmt_str, args);
        defer allocator.free(heap_s);
        try out.appendSlice(allocator, heap_s);
        return;
    };
    try out.appendSlice(allocator, s);
}

// ============================================================================
// Pure POSIX HTTP/1.1 + SSE Server
// ============================================================================

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_id: []const u8 = "inkling-2-mini",
    max_body_bytes: usize = 32 * 1024 * 1024,
    backlog: c_int = 128,
};

pub const Server = struct {
    const WaitNode = struct {
        prev: ?*WaitNode = null,
        next: ?*WaitNode = null,
        in_queue: bool = false,
    };

    allocator: Allocator,
    config: ServerConfig,
    engine_ctx: ?*anyopaque,
    generate_fn: GenerateFn,
    tok: ?*const tokenizer.Tokenizer = null,
    listen_fd: c_int = -1,
    bound_port: u16 = 0,
    req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    active_requests: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    queued_requests: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    live_conn_threads: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stopping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    prefix_entries_gauge: ?*const std.atomic.Value(u32) = null,

    turnstile_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    turnstile_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    engine_busy: bool = false,
    wait_head: ?*WaitNode = null,
    wait_tail: ?*WaitNode = null,

    pub fn init(
        allocator: Allocator,
        config: ServerConfig,
        engine_ctx: ?*anyopaque,
        generate_fn: GenerateFn,
        tok: ?*const tokenizer.Tokenizer,
    ) Server {
        return .{
            .allocator = allocator,
            .config = config,
            .engine_ctx = engine_ctx,
            .generate_fn = generate_fn,
            .tok = tok,
        };
    }

    pub fn setPrefixEntriesGauge(self: *Server, gauge: *const std.atomic.Value(u32)) void {
        self.prefix_entries_gauge = gauge;
    }

    fn pushWaitNodeLocked(self: *Server, node: *WaitNode) void {
        node.prev = self.wait_tail;
        node.next = null;
        node.in_queue = true;
        if (self.wait_tail) |tail| {
            tail.next = node;
        } else {
            self.wait_head = node;
        }
        self.wait_tail = node;
    }

    fn removeWaitNodeLocked(self: *Server, node: *WaitNode) void {
        if (!node.in_queue) return;
        if (node.prev) |p| {
            p.next = node.next;
        } else {
            self.wait_head = node.next;
        }
        if (node.next) |n| {
            n.prev = node.prev;
        } else {
            self.wait_tail = node.prev;
        }
        node.prev = null;
        node.next = null;
        node.in_queue = false;
    }

    /// FIFO inference turnstile that periodically checks `isSocketClosed(fd)` while queued,
    /// immediately removing disconnected clients without wasting GPU time or stalling later requests.
    fn acquireInferenceSlot(self: *Server, fd: c_int) bool {
        var node = WaitNode{};
        _ = std.c.pthread_mutex_lock(&self.turnstile_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.turnstile_mu);

        if (self.stopping.load(.acquire) or isSocketClosed(fd)) return false;

        self.pushWaitNodeLocked(&node);
        _ = self.queued_requests.fetchAdd(1, .monotonic);

        while (self.engine_busy or self.wait_head != &node) {
            if (self.stopping.load(.acquire) or isSocketClosed(fd)) {
                self.removeWaitNodeLocked(&node);
                _ = self.queued_requests.fetchSub(1, .monotonic);
                _ = std.c.pthread_cond_broadcast(&self.turnstile_cv);
                return false;
            }
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 0 };
            _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
            ts.nsec += 100_000_000; // 100 ms poll interval for client disconnect while queued
            if (ts.nsec >= 1_000_000_000) {
                ts.sec += 1;
                ts.nsec -= 1_000_000_000;
            }
            _ = std.c.pthread_cond_timedwait(&self.turnstile_cv, &self.turnstile_mu, &ts);
        }

        self.removeWaitNodeLocked(&node);
        _ = self.queued_requests.fetchSub(1, .monotonic);

        if (self.stopping.load(.acquire) or isSocketClosed(fd)) {
            _ = std.c.pthread_cond_broadcast(&self.turnstile_cv);
            return false;
        }

        self.engine_busy = true;
        _ = self.active_requests.fetchAdd(1, .monotonic);
        return true;
    }

    fn releaseInferenceSlot(self: *Server) void {
        _ = std.c.pthread_mutex_lock(&self.turnstile_mu);
        self.engine_busy = false;
        _ = self.active_requests.fetchSub(1, .monotonic);
        _ = std.c.pthread_cond_broadcast(&self.turnstile_cv);
        _ = std.c.pthread_mutex_unlock(&self.turnstile_mu);
    }

    pub fn bindAndListen(self: *Server) !u16 {
        const fd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
        if (fd < 0) return error.SocketCreateFailed;
        errdefer _ = c.close(fd);

        var one: c_int = 1;
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
        if (@hasDecl(c, "SO_NOSIGPIPE")) {
            _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_NOSIGPIPE, &one, @sizeOf(c_int));
        }

        var addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
        addr.sin_len = @sizeOf(c.struct_sockaddr_in);
        addr.sin_family = @intCast(c.AF_INET);
        addr.sin_port = std.mem.nativeToBig(u16, self.config.port);

        if (std.mem.eql(u8, self.config.host, "0.0.0.0") or self.config.host.len == 0) {
            addr.sin_addr.s_addr = 0;
        } else {
            var host_z: [64]u8 = undefined;
            if (self.config.host.len >= host_z.len) return error.InvalidAddress;
            @memcpy(host_z[0..self.config.host.len], self.config.host);
            host_z[self.config.host.len] = 0;
            if (c.inet_pton(c.AF_INET, @ptrCast(&host_z), &addr.sin_addr) != 1) {
                return error.InvalidAddress;
            }
        }

        if (c.bind(fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) < 0) {
            return error.BindFailed;
        }
        if (c.listen(fd, self.config.backlog) < 0) {
            return error.ListenFailed;
        }

        var actual_addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
        var addr_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
        if (c.getsockname(fd, @ptrCast(&actual_addr), &addr_len) == 0) {
            self.bound_port = std.mem.bigToNative(u16, actual_addr.sin_port);
        } else {
            self.bound_port = self.config.port;
        }

        self.listen_fd = fd;
        return self.bound_port;
    }

    pub fn stop(self: *Server) void {
        self.stopping.store(true, .release);
        if (self.listen_fd >= 0) {
            _ = std.c.shutdown(self.listen_fd, std.c.SHUT.RDWR);
            _ = c.close(self.listen_fd);
            self.listen_fd = -1;
        }
        _ = std.c.pthread_mutex_lock(&self.turnstile_mu);
        _ = std.c.pthread_cond_broadcast(&self.turnstile_cv);
        _ = std.c.pthread_mutex_unlock(&self.turnstile_mu);
    }

    pub fn deinit(self: *Server) void {
        self.stop();
        // Wait for any detached per-connection worker threads to exit before destroying sync primitives.
        while (self.live_conn_threads.load(.acquire) > 0) {
            var req: std.c.timespec = .{ .sec = 0, .nsec = 2_000_000 };
            _ = std.c.nanosleep(&req, null);
        }
        _ = std.c.pthread_cond_destroy(&self.turnstile_cv);
        _ = std.c.pthread_mutex_destroy(&self.turnstile_mu);
    }

    pub fn dispatchPreRead(self: *Server, client_fd: c_int, method: []const u8, full_path: []const u8, body: []const u8) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const clean_path = if (std.mem.indexOfScalar(u8, full_path, '?')) |q| full_path[0..q] else full_path;
        _ = try self.dispatchRequest(client_fd, arena.allocator(), .{
            .method = method,
            .path = clean_path,
            .body = body,
            .keep_alive = false,
            .consumed_bytes = 0,
        });
    }

    fn configureClientSocket(client_fd: c_int) void {
        var one: c_int = 1;
        var snd_tv: c.Timeval = .{ .tv_sec = 300, .tv_usec = 0 };
        _ = c.setsockopt(client_fd, c.IPPROTO_TCP, c.TCP_NODELAY, &one, @sizeOf(c_int));
        _ = c.setsockopt(client_fd, c.SOL_SOCKET, c.SO_SNDTIMEO, &snd_tv, @sizeOf(c.Timeval));
        if (@hasDecl(c, "SO_NOSIGPIPE")) {
            _ = c.setsockopt(client_fd, c.SOL_SOCKET, c.SO_NOSIGPIPE, &one, @sizeOf(c_int));
        }
    }

    fn handleClientThread(self: *Server, client_fd: c_int) void {
        defer _ = self.live_conn_threads.fetchSub(1, .release);
        defer _ = c.close(client_fd);
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        self.handleConnection(client_fd, &arena);
    }

    /// Concurrent accept loop: spawns a thread per connection so `/health`, `/v1/models`, and
    /// `/tokenize` answer lock-free (<1 ms) while GPU inference runs through the FIFO turnstile.
    pub fn serveForever(self: *Server) !void {
        if (self.listen_fd < 0) {
            _ = try self.bindAndListen();
        }
        while (!self.stopping.load(.acquire)) {
            const lfd = self.listen_fd;
            if (lfd < 0) break;

            var client_addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            var client_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
            const client_fd = c.accept(lfd, @ptrCast(&client_addr), &client_len);
            if (client_fd < 0) {
                if (self.stopping.load(.acquire)) break;
                if (c.__error().* == c.EINTR) continue;
                break;
            }
            configureClientSocket(client_fd);

            _ = self.live_conn_threads.fetchAdd(1, .acq_rel);
            const th = std.Thread.spawn(.{}, handleClientThread, .{ self, client_fd }) catch {
                _ = self.live_conn_threads.fetchSub(1, .release);
                _ = c.close(client_fd);
                continue;
            };
            th.detach();
        }
    }

    /// Accepts and handles a single client connection inline (supporting HTTP/1.1 keep-alive).
    pub fn acceptOne(self: *Server, arena: *std.heap.ArenaAllocator) !bool {
        if (self.listen_fd < 0) return error.ServerClosed;
        var client_addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
        var client_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);

        const client_fd = c.accept(self.listen_fd, @ptrCast(&client_addr), &client_len);
        if (client_fd < 0) {
            if (c.__error().* == c.EINTR) return true;
            return error.ServerClosed;
        }
        defer _ = c.close(client_fd);

        configureClientSocket(client_fd);
        self.handleConnection(client_fd, arena);
        return true;
    }

    pub fn handleConnection(self: *Server, client_fd: c_int, arena: *std.heap.ArenaAllocator) void {
        var read_buf: std.ArrayList(u8) = .empty;
        defer read_buf.deinit(self.allocator);

        while (true) {
            _ = arena.reset(.retain_capacity);
            const req_alloc = arena.allocator();

            const http_req = self.readHttpRequest(client_fd, &read_buf) catch return;
            const keep_alive = http_req.keep_alive;

            const keep_open = self.dispatchRequest(client_fd, req_alloc, http_req) catch false;

            // Consume processed request bytes from `read_buf` while preserving pipelined bytes
            const remaining = read_buf.items.len - http_req.consumed_bytes;
            if (remaining > 0) {
                std.mem.copyForwards(u8, read_buf.items[0..remaining], read_buf.items[http_req.consumed_bytes..]);
            }
            read_buf.items.len = remaining;

            if (!keep_alive or !keep_open) break;
        }
    }

    const ParsedHttpRequest = struct {
        method: []const u8,
        path: []const u8,
        body: []const u8,
        keep_alive: bool,
        consumed_bytes: usize,
    };

    fn readHttpRequest(self: *Server, fd: c_int, buf: *std.ArrayList(u8)) !ParsedHttpRequest {
        var tmp: [16384]u8 = undefined;
        var header_end_opt: ?usize = std.mem.indexOf(u8, buf.items, "\r\n\r\n");

        while (header_end_opt == null) {
            if (buf.items.len > 65536) return error.HeadersTooLarge;
            const n = readOnce(fd, &tmp) orelse return error.ConnectionClosed;
            try buf.appendSlice(self.allocator, tmp[0..n]);
            header_end_opt = std.mem.indexOf(u8, buf.items, "\r\n\r\n");
        }

        const header_end = header_end_opt.?;
        const body_start = header_end + 4;
        const header_bytes = buf.items[0..header_end];

        var lines = std.mem.splitSequence(u8, header_bytes, "\r\n");
        const req_line = lines.next() orelse return error.BadHttpRequest;
        var parts = std.mem.tokenizeScalar(u8, req_line, ' ');
        _ = parts.next() orelse return error.BadHttpRequest;
        _ = parts.next() orelse return error.BadHttpRequest;
        const version = parts.next() orelse "HTTP/1.1";

        var content_length: usize = 0;
        var keep_alive = std.mem.eql(u8, version, "HTTP/1.1");
        var expect_continue = false;

        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const h_name = std.mem.trim(u8, line[0..colon], " \t");
            const h_val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(h_name, "Content-Length")) {
                content_length = std.fmt.parseInt(usize, h_val, 10) catch return error.BadHttpRequest;
                if (content_length > self.config.max_body_bytes) return error.PayloadTooLarge;
            } else if (std.ascii.eqlIgnoreCase(h_name, "Connection")) {
                if (containsAsciiIgnoreCase(h_val, "close")) keep_alive = false;
                if (containsAsciiIgnoreCase(h_val, "keep-alive")) keep_alive = true;
            } else if (std.ascii.eqlIgnoreCase(h_name, "Expect")) {
                if (containsAsciiIgnoreCase(h_val, "100-continue")) expect_continue = true;
            }
        }

        if (expect_continue and buf.items.len < body_start + content_length) {
            try writeAll(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        }

        const total_needed = body_start + content_length;
        try buf.ensureTotalCapacity(self.allocator, total_needed);
        while (buf.items.len < total_needed) {
            const n = readOnce(fd, &tmp) orelse return error.ConnectionClosed;
            try buf.appendSlice(self.allocator, tmp[0..n]);
        }

        // Re-slice from `buf.items` after all reallocations are complete!
        const final_hdr = buf.items[0..header_end];
        const first_crlf = std.mem.indexOf(u8, final_hdr, "\r\n") orelse final_hdr.len;
        var final_parts = std.mem.tokenizeScalar(u8, final_hdr[0..first_crlf], ' ');
        const final_method = final_parts.next().?;
        const final_target = final_parts.next().?;
        const final_path = if (std.mem.indexOfScalar(u8, final_target, '?')) |q| final_target[0..q] else final_target;

        return .{
            .method = final_method,
            .path = final_path,
            .body = buf.items[body_start..total_needed],
            .keep_alive = keep_alive,
            .consumed_bytes = total_needed,
        };
    }

    fn dispatchRequest(self: *Server, fd: c_int, req_alloc: Allocator, http_req: ParsedHttpRequest) !bool {
        if (std.mem.eql(u8, http_req.method, "OPTIONS")) {
            try writeAll(
                fd,
                "HTTP/1.1 204 No Content\r\n" ++
                    "Access-Control-Allow-Origin: *\r\n" ++
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                    "Content-Length: 0\r\n\r\n",
            );
            return true;
        }

        if (std.mem.eql(u8, http_req.method, "GET") and std.mem.eql(u8, http_req.path, "/health")) {
            const active = self.active_requests.load(.acquire);
            const queued = self.queued_requests.load(.acquire);
            const cached_entries: u32 = if (self.prefix_entries_gauge) |g| g.load(.acquire) else 0;
            var body: std.ArrayList(u8) = .empty;
            try body.appendSlice(req_alloc, "{\"status\":\"ok\",\"version\":\"0.1.0\",\"model\":");
            try appendJsonString(req_alloc, &body, self.config.model_id);
            try appendFmt(
                req_alloc,
                &body,
                ",\"active_requests\":{d},\"queued_requests\":{d},\"prefix_cache_entries\":{d}}}",
                .{ active, queued, cached_entries },
            );
            try sendJsonResponse(fd, req_alloc, "200 OK", body.items);
            return true;
        }

        if (std.mem.eql(u8, http_req.method, "GET") and
            (std.mem.eql(u8, http_req.path, "/v1/models") or std.mem.eql(u8, http_req.path, "/models")))
        {
            var body: std.ArrayList(u8) = .empty;
            try body.appendSlice(req_alloc, "{\"object\":\"list\",\"data\":[{\"id\":");
            try appendJsonString(req_alloc, &body, self.config.model_id);
            try body.appendSlice(req_alloc, ",\"object\":\"model\",\"created\":0,\"owned_by\":\"inkmax\"}]}");
            try sendJsonResponse(fd, req_alloc, "200 OK", body.items);
            return true;
        }

        if (std.mem.eql(u8, http_req.method, "POST") and
            (std.mem.eql(u8, http_req.path, "/v1/token/encode") or
                std.mem.eql(u8, http_req.path, "/tokenize") or
                std.mem.eql(u8, http_req.path, "/v1/tokenize")))
        {
            const tok = self.tok orelse {
                try sendJsonResponse(
                    fd,
                    req_alloc,
                    "501 Not Implemented",
                    "{\"error\":{\"message\":\"Tokenizer unavailable\",\"type\":\"server_error\"}}",
                );
                return true;
            };

            const raw_body = if (http_req.body.len > 0) http_req.body else "{}";
            const parsed = std.json.parseFromSlice(std.json.Value, req_alloc, raw_body, .{}) catch {
                try sendJsonResponse(
                    fd,
                    req_alloc,
                    "400 Bad Request",
                    "{\"error\":{\"message\":\"Invalid JSON\",\"type\":\"invalid_request_error\"}}",
                );
                return true;
            };
            if (parsed.value != .object) {
                try sendJsonResponse(
                    fd,
                    req_alloc,
                    "400 Bad Request",
                    "{\"error\":{\"message\":\"Expected JSON object\",\"type\":\"invalid_request_error\"}}",
                );
                return true;
            }
            const pobj = parsed.value.object;
            const text: []const u8 = if (pobj.get("text")) |v|
                (if (v == .string) v.string else "")
            else if (pobj.get("prompt")) |v|
                (if (v == .string) v.string else "")
            else if (pobj.get("content")) |v|
                (if (v == .string) v.string else "")
            else
                "";

            const ids = try tok.encodeOrdinary(req_alloc, text);
            var body: std.ArrayList(u8) = .empty;
            try body.ensureTotalCapacity(req_alloc, ids.len * 7 + 48);
            try body.appendSlice(req_alloc, "{\"tokens\":[");
            for (ids, 0..) |id, i| {
                if (i > 0) try body.append(req_alloc, ',');
                try appendFmt(req_alloc, &body, "{d}", .{id});
            }
            try appendFmt(req_alloc, &body, "],\"length\":{d},\"count\":{d}}}", .{ ids.len, ids.len });
            try sendJsonResponse(fd, req_alloc, "200 OK", body.items);
            return true;
        }

        if (std.mem.eql(u8, http_req.method, "POST") and
            (std.mem.eql(u8, http_req.path, "/v1/chat/completions") or std.mem.eql(u8, http_req.path, "/chat/completions")))
        {
            const chat_req = parseChatRequest(req_alloc, http_req.body) catch |err| {
                var err_body: std.ArrayList(u8) = .empty;
                try err_body.appendSlice(req_alloc, "{\"error\":{\"message\":");
                try appendJsonString(req_alloc, &err_body, @errorName(err));
                try err_body.appendSlice(req_alloc, ",\"type\":\"invalid_request_error\"}}");
                try sendJsonResponse(fd, req_alloc, "400 Bad Request", err_body.items);
                return true;
            };

            const req_id = self.req_counter.fetchAdd(1, .monotonic) + 1;
            const created: i64 = @intCast(c.time(null));
            const model_name = if (chat_req.model.len > 0) chat_req.model else self.config.model_id;

            if (!self.acquireInferenceSlot(fd)) return false;
            defer self.releaseInferenceSlot();

            if (chat_req.stream) {
                return try self.handleStreamingCompletion(fd, req_alloc, &chat_req, req_id, created, model_name);
            } else {
                return try self.handleNonStreamingCompletion(fd, req_alloc, &chat_req, req_id, created, model_name);
            }
        }

        if (std.mem.eql(u8, http_req.method, "POST") and
            (std.mem.eql(u8, http_req.path, "/v1/completions") or std.mem.eql(u8, http_req.path, "/completions")))
        {
            const comp_req = parseCompletionRequest(req_alloc, http_req.body) catch |err| {
                var err_body: std.ArrayList(u8) = .empty;
                try err_body.appendSlice(req_alloc, "{\"error\":{\"message\":");
                try appendJsonString(req_alloc, &err_body, @errorName(err));
                try err_body.appendSlice(req_alloc, ",\"type\":\"invalid_request_error\"}}");
                try sendJsonResponse(fd, req_alloc, "400 Bad Request", err_body.items);
                return true;
            };

            const req_id = self.req_counter.fetchAdd(1, .monotonic) + 1;
            const created: i64 = @intCast(c.time(null));
            const model_name = if (comp_req.model.len > 0) comp_req.model else self.config.model_id;

            if (!self.acquireInferenceSlot(fd)) return false;
            defer self.releaseInferenceSlot();

            if (comp_req.stream) {
                return try self.handleStreamingTextCompletion(fd, req_alloc, &comp_req, req_id, created, model_name);
            } else {
                return try self.handleNonStreamingTextCompletion(fd, req_alloc, &comp_req, req_id, created, model_name);
            }
        }

        try sendJsonResponse(
            fd,
            req_alloc,
            "404 Not Found",
            "{\"error\":{\"message\":\"Not Found\",\"type\":\"invalid_request_error\"}}",
        );
        return true;
    }

    const SseStreamBridge = struct {
        fd: c_int,
        alloc: Allocator,
        req_id: u64,
        created: i64,
        model_name: []const u8,
        tok: ?*const tokenizer.Tokenizer,
        parser: ControlStreamParser = undefined,
        scratch: std.ArrayList(u8) = .empty,
        tool_streamer: InklingToolDeltaStreamer = .{},
        tool_events: std.ArrayList(ToolDeltaEvent) = .empty,
        tool_call_count: usize = 0,
        last_write_sec: i64 = 0,
        write_failed: bool = false,

        fn emitToolDeltaEvent(self: *SseStreamBridge, tc_idx: usize, ev: ToolDeltaEvent) !void {
            self.scratch.clearRetainingCapacity();
            try self.scratch.appendSlice(self.alloc, "data: {\"id\":\"chatcmpl-");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.req_id});
            try self.scratch.appendSlice(self.alloc, "\",\"object\":\"chat.completion.chunk\",\"created\":");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.created});
            try self.scratch.appendSlice(self.alloc, ",\"model\":");
            try appendJsonString(self.alloc, &self.scratch, self.model_name);
            try self.scratch.appendSlice(self.alloc, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{tc_idx});
            switch (ev) {
                .header => |h| {
                    try self.scratch.appendSlice(self.alloc, ",\"id\":");
                    try appendJsonString(self.alloc, &self.scratch, h.id);
                    try self.scratch.appendSlice(self.alloc, ",\"type\":\"function\",\"function\":{\"name\":");
                    try appendJsonString(self.alloc, &self.scratch, h.name);
                    try self.scratch.appendSlice(self.alloc, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
                },
                .args_piece => |piece| {
                    try self.scratch.appendSlice(self.alloc, ",\"function\":{\"arguments\":");
                    try appendJsonString(self.alloc, &self.scratch, piece);
                    try self.scratch.appendSlice(self.alloc, "}}]},\"finish_reason\":null}]}\n\n");
                },
            }
            writeAll(self.fd, self.scratch.items) catch |err| {
                self.write_failed = true;
                return err;
            };
            self.last_write_sec = c.time(null);
        }

        fn maybeSendKeepAlive(self: *SseStreamBridge) !void {
            const now = c.time(null);
            if (self.last_write_sec > 0 and now - self.last_write_sec >= 15) {
                writeAll(self.fd, ": keep-alive\n\n") catch |err| {
                    self.write_failed = true;
                    return err;
                };
                self.last_write_sec = now;
            }
        }

        fn onDelta(ctx_ptr: *anyopaque, kind: DeltaKind, utf8_text: []const u8) !void {
            const self: *SseStreamBridge = @ptrCast(@alignCast(ctx_ptr));
            switch (kind) {
                .tool_json_delta => {
                    self.tool_events.clearRetainingCapacity();
                    const tc_idx = self.tool_call_count;
                    try self.tool_streamer.feed(self.alloc, tc_idx, utf8_text, &self.tool_events);
                    for (self.tool_events.items) |ev| {
                        try self.emitToolDeltaEvent(tc_idx, ev);
                    }
                    if (self.tool_events.items.len == 0) try self.maybeSendKeepAlive();
                    return;
                },
                .tool_json_end => {
                    self.tool_events.clearRetainingCapacity();
                    const tc_idx = self.tool_call_count;
                    const completed = try self.tool_streamer.endCall(self.alloc, tc_idx, &self.tool_events);
                    for (self.tool_events.items) |ev| {
                        try self.emitToolDeltaEvent(tc_idx, ev);
                    }
                    if (completed) self.tool_call_count += 1;
                    return;
                },
                .reasoning_content, .content => {},
            }

            if (utf8_text.len == 0) return;
            self.scratch.clearRetainingCapacity();

            try self.scratch.appendSlice(self.alloc, "data: {\"id\":\"chatcmpl-");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.req_id});
            try self.scratch.appendSlice(self.alloc, "\",\"object\":\"chat.completion.chunk\",\"created\":");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.created});
            try self.scratch.appendSlice(self.alloc, ",\"model\":");
            try appendJsonString(self.alloc, &self.scratch, self.model_name);
            try self.scratch.appendSlice(self.alloc, ",\"choices\":[{\"index\":0,\"delta\":{\"");
            try self.scratch.appendSlice(self.alloc, switch (kind) {
                .reasoning_content => "reasoning_content",
                .content => "content",
                .tool_json_delta, .tool_json_end => unreachable,
            });
            try self.scratch.appendSlice(self.alloc, "\":");
            try appendJsonString(self.alloc, &self.scratch, utf8_text);
            try self.scratch.appendSlice(self.alloc, "},\"finish_reason\":null}]}\n\n");

            writeAll(self.fd, self.scratch.items) catch |err| {
                self.write_failed = true;
                return err;
            };
            self.last_write_sec = c.time(null);
        }

        fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
            const self: *SseStreamBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return false;
            try self.maybeSendKeepAlive();
            return self.parser.feedBytes(bytes);
        }

        fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
            const self: *SseStreamBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return false;
            try self.maybeSendKeepAlive();
            if (self.tok) |t| return self.parser.feedToken(t, id);
            return false;
        }

        fn isCancelled(ctx_ptr: *anyopaque) bool {
            const self: *SseStreamBridge = @ptrCast(@alignCast(ctx_ptr));
            return self.write_failed or isSocketClosed(self.fd);
        }

        fn heartbeat(ctx_ptr: *anyopaque) !void {
            const self: *SseStreamBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return error.SocketWriteFailed;
            try self.maybeSendKeepAlive();
        }
    };

    fn handleStreamingCompletion(
        self: *Server,
        fd: c_int,
        req_alloc: Allocator,
        chat_req: *const ChatRequest,
        req_id: u64,
        created: i64,
        model_name: []const u8,
    ) !bool {
        try writeAll(
            fd,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/event-stream; charset=utf-8\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Connection: keep-alive\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "X-Accel-Buffering: no\r\n\r\n",
        );

        var bridge = SseStreamBridge{
            .fd = fd,
            .alloc = req_alloc,
            .req_id = req_id,
            .created = created,
            .model_name = model_name,
            .tok = self.tok,
            .last_write_sec = c.time(null),
        };
        bridge.parser = ControlStreamParser.init(&bridge, SseStreamBridge.onDelta);

        // Initial OpenAI assistant role chunk
        bridge.scratch.clearRetainingCapacity();
        try bridge.scratch.appendSlice(req_alloc, "data: {\"id\":\"chatcmpl-");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{req_id});
        try bridge.scratch.appendSlice(req_alloc, "\",\"object\":\"chat.completion.chunk\",\"created\":");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{created});
        try bridge.scratch.appendSlice(req_alloc, ",\"model\":");
        try appendJsonString(req_alloc, &bridge.scratch, model_name);
        try bridge.scratch.appendSlice(req_alloc, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
        try writeAll(fd, bridge.scratch.items);
        bridge.last_write_sec = c.time(null);

        const sink = TokenSink{
            .ctx = &bridge,
            .on_bytes_fn = SseStreamBridge.onBytes,
            .on_token_id_fn = if (self.tok != null) SseStreamBridge.onTokenId else null,
            .is_cancelled_fn = SseStreamBridge.isCancelled,
            .heartbeat_fn = SseStreamBridge.heartbeat,
        };

        const stats = self.generate_fn(self.engine_ctx, req_alloc, chat_req, sink) catch |err| {
            if (bridge.write_failed or err == error.ClientDisconnected) return false;
            return err;
        };
        if (bridge.write_failed) return false;

        try bridge.parser.finish();

        const hit_len_cap = (!bridge.parser.isDone() and !stats.stopped_by_eos and chat_req.max_tokens > 0 and stats.completion_tokens >= chat_req.max_tokens);
        const incomplete_tc = if (bridge.parser.truncated_in_tool_json)
            try bridge.tool_streamer.incompleteInfo(req_alloc, bridge.tool_call_count)
        else
            null;
        const finish_reason = if (hit_len_cap or incomplete_tc != null)
            "length"
        else if (bridge.tool_call_count > 0)
            "tool_calls"
        else
            "stop";

        // Finish reason chunk
        bridge.scratch.clearRetainingCapacity();
        try bridge.scratch.appendSlice(req_alloc, "data: {\"id\":\"chatcmpl-");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{req_id});
        try bridge.scratch.appendSlice(req_alloc, "\",\"object\":\"chat.completion.chunk\",\"created\":");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{created});
        try bridge.scratch.appendSlice(req_alloc, ",\"model\":");
        try appendJsonString(req_alloc, &bridge.scratch, model_name);
        try bridge.scratch.appendSlice(req_alloc, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
        try bridge.scratch.appendSlice(req_alloc, finish_reason);
        try bridge.scratch.append(req_alloc, '"');
        if (incomplete_tc) |inc| {
            try appendIncompleteToolCallJson(req_alloc, &bridge.scratch, inc, finish_reason);
        }
        try bridge.scratch.appendSlice(req_alloc, "}]}\n\n");
        try writeAll(fd, bridge.scratch.items);

        // Final usage + x_inkmax telemetry chunk
        if (chat_req.stream_include_usage) {
            bridge.scratch.clearRetainingCapacity();
            try bridge.scratch.appendSlice(req_alloc, "data: {\"id\":\"chatcmpl-");
            try appendFmt(req_alloc, &bridge.scratch, "{d}", .{req_id});
            try bridge.scratch.appendSlice(req_alloc, "\",\"object\":\"chat.completion.chunk\",\"created\":");
            try appendFmt(req_alloc, &bridge.scratch, "{d}", .{created});
            try bridge.scratch.appendSlice(req_alloc, ",\"model\":");
            try appendJsonString(req_alloc, &bridge.scratch, model_name);
            try bridge.scratch.appendSlice(req_alloc, ",\"choices\":[],");
            try appendUsageAndStats(req_alloc, &bridge.scratch, stats);
            try bridge.scratch.appendSlice(req_alloc, "}\n\n");
            try writeAll(fd, bridge.scratch.items);
        }

        try writeAll(fd, "data: [DONE]\n\n");
        return true;
    }

    const NonStreamCollector = struct {
        fd: c_int,
        alloc: Allocator,
        tok: ?*const tokenizer.Tokenizer,
        parser: ControlStreamParser = undefined,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        cur_tool_json: std.ArrayList(u8) = .empty,
        tool_calls: std.ArrayList(tokenizer.ToolCall) = .empty,

        fn onDelta(ctx_ptr: *anyopaque, kind: DeltaKind, utf8_text: []const u8) !void {
            const self: *NonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            switch (kind) {
                .reasoning_content => try self.reasoning.appendSlice(self.alloc, utf8_text),
                .content => try self.content.appendSlice(self.alloc, utf8_text),
                .tool_json_delta => try self.cur_tool_json.appendSlice(self.alloc, utf8_text),
                .tool_json_end => {
                    defer self.cur_tool_json.clearRetainingCapacity();
                    if (try parseInvokedToolJson(self.alloc, self.cur_tool_json.items, self.tool_calls.items.len)) |tc| {
                        try self.tool_calls.append(self.alloc, tc);
                    }
                },
            }
        }

        fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
            const self: *NonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            return self.parser.feedBytes(bytes);
        }

        fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
            const self: *NonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            if (self.tok) |t| return self.parser.feedToken(t, id);
            return false;
        }

        fn isCancelled(ctx_ptr: *anyopaque) bool {
            const self: *NonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            return isSocketClosed(self.fd);
        }
    };

    fn handleNonStreamingCompletion(
        self: *Server,
        fd: c_int,
        req_alloc: Allocator,
        chat_req: *const ChatRequest,
        req_id: u64,
        created: i64,
        model_name: []const u8,
    ) !bool {
        var collector = NonStreamCollector{
            .fd = fd,
            .alloc = req_alloc,
            .tok = self.tok,
        };
        collector.parser = ControlStreamParser.init(&collector, NonStreamCollector.onDelta);

        const sink = TokenSink{
            .ctx = &collector,
            .on_bytes_fn = NonStreamCollector.onBytes,
            .on_token_id_fn = if (self.tok != null) NonStreamCollector.onTokenId else null,
            .is_cancelled_fn = NonStreamCollector.isCancelled,
        };

        const stats = self.generate_fn(self.engine_ctx, req_alloc, chat_req, sink) catch |err| {
            if (err == error.ClientDisconnected) return false;
            var err_body: std.ArrayList(u8) = .empty;
            try err_body.appendSlice(req_alloc, "{\"error\":{\"message\":");
            try appendJsonString(req_alloc, &err_body, @errorName(err));
            try err_body.appendSlice(req_alloc, ",\"type\":\"server_error\"}}");
            try sendJsonResponse(fd, req_alloc, "500 Internal Server Error", err_body.items);
            return true;
        };

        try collector.parser.finish();

        const has_tools = collector.tool_calls.items.len > 0;
        const hit_len_cap = (!collector.parser.isDone() and !stats.stopped_by_eos and chat_req.max_tokens > 0 and stats.completion_tokens >= chat_req.max_tokens);
        var incomplete_ns: ?IncompleteToolCall = null;
        if (collector.parser.truncated_in_tool_json) {
            const scan = scanInklingToolJsonTopLevel(collector.cur_tool_json.items);
            var partial_name: []const u8 = "";
            if (scan.name_json_slice) |ns| {
                if (std.json.parseFromSlice([]const u8, req_alloc, ns, .{})) |pn| {
                    partial_name = pn.value;
                } else |_| {}
            }
            const tc_idx = collector.tool_calls.items.len;
            incomplete_ns = .{
                .index = tc_idx,
                .id = try std.fmt.allocPrint(req_alloc, "call_{d}", .{tc_idx}),
                .name = partial_name,
            };
        }
        const finish_reason = if (hit_len_cap or incomplete_ns != null)
            "length"
        else if (has_tools)
            "tool_calls"
        else
            "stop";

        var body: std.ArrayList(u8) = .empty;
        try body.appendSlice(req_alloc, "{\"id\":\"chatcmpl-");
        try appendFmt(req_alloc, &body, "{d}", .{req_id});
        try body.appendSlice(req_alloc, "\",\"object\":\"chat.completion\",\"created\":");
        try appendFmt(req_alloc, &body, "{d}", .{created});
        try body.appendSlice(req_alloc, ",\"model\":");
        try appendJsonString(req_alloc, &body, model_name);
        try body.appendSlice(req_alloc, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"reasoning_content\":");
        if (collector.reasoning.items.len > 0) {
            try appendJsonString(req_alloc, &body, collector.reasoning.items);
        } else {
            try body.appendSlice(req_alloc, "null");
        }
        try body.appendSlice(req_alloc, ",\"content\":");
        if (has_tools and collector.content.items.len == 0) {
            try body.appendSlice(req_alloc, "null");
        } else {
            try appendJsonString(req_alloc, &body, collector.content.items);
        }
        if (has_tools) {
            try body.appendSlice(req_alloc, ",\"tool_calls\":[");
            for (collector.tool_calls.items, 0..) |tc, i| {
                if (i > 0) try body.append(req_alloc, ',');
                try body.appendSlice(req_alloc, "{\"id\":");
                try appendJsonString(req_alloc, &body, tc.id);
                try body.appendSlice(req_alloc, ",\"type\":\"function\",\"function\":{\"name\":");
                try appendJsonString(req_alloc, &body, tc.name);
                try body.appendSlice(req_alloc, ",\"arguments\":");
                try appendJsonString(req_alloc, &body, tc.arguments_json);
                try body.appendSlice(req_alloc, "}}");
            }
            try body.append(req_alloc, ']');
        }
        try body.appendSlice(req_alloc, "},\"finish_reason\":\"");
        try body.appendSlice(req_alloc, finish_reason);
        try body.append(req_alloc, '"');
        if (incomplete_ns) |inc| {
            try appendIncompleteToolCallJson(req_alloc, &body, inc, finish_reason);
        }
        try body.appendSlice(req_alloc, "}],");
        try appendUsageAndStats(req_alloc, &body, stats);
        try body.appendSlice(req_alloc, "}");

        try sendJsonResponse(fd, req_alloc, "200 OK", body.items);
        return true;
    }

    const RawSseBridge = struct {
        fd: c_int,
        alloc: Allocator,
        req_id: u64,
        created: i64,
        model_name: []const u8,
        tok: ?*const tokenizer.Tokenizer,
        streamer: RawCompletionStreamer = undefined,
        scratch: std.ArrayList(u8) = .empty,
        last_write_sec: i64 = 0,
        write_failed: bool = false,

        fn maybeSendKeepAlive(self: *RawSseBridge) !void {
            const now = c.time(null);
            if (self.last_write_sec > 0 and now - self.last_write_sec >= 15) {
                writeAll(self.fd, ": keep-alive\n\n") catch |err| {
                    self.write_failed = true;
                    return err;
                };
                self.last_write_sec = now;
            }
        }

        fn onText(ctx_ptr: *anyopaque, utf8_text: []const u8) !void {
            const self: *RawSseBridge = @ptrCast(@alignCast(ctx_ptr));
            if (utf8_text.len == 0) return;

            self.scratch.clearRetainingCapacity();
            try self.scratch.appendSlice(self.alloc, "data: {\"id\":\"cmpl-");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.req_id});
            try self.scratch.appendSlice(self.alloc, "\",\"object\":\"text_completion\",\"created\":");
            try appendFmt(self.alloc, &self.scratch, "{d}", .{self.created});
            try self.scratch.appendSlice(self.alloc, ",\"model\":");
            try appendJsonString(self.alloc, &self.scratch, self.model_name);
            try self.scratch.appendSlice(self.alloc, ",\"choices\":[{\"index\":0,\"text\":");
            try appendJsonString(self.alloc, &self.scratch, utf8_text);
            try self.scratch.appendSlice(self.alloc, ",\"logprobs\":null,\"finish_reason\":null}]}\n\n");

            writeAll(self.fd, self.scratch.items) catch |err| {
                self.write_failed = true;
                return err;
            };
            self.last_write_sec = c.time(null);
        }

        fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
            const self: *RawSseBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return false;
            try self.maybeSendKeepAlive();
            return self.streamer.feedBytes(bytes);
        }

        fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
            const self: *RawSseBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return false;
            try self.maybeSendKeepAlive();
            if (self.tok) |t| return self.streamer.feedToken(t, id);
            return false;
        }

        fn isCancelled(ctx_ptr: *anyopaque) bool {
            const self: *RawSseBridge = @ptrCast(@alignCast(ctx_ptr));
            return self.write_failed or isSocketClosed(self.fd);
        }

        fn heartbeat(ctx_ptr: *anyopaque) !void {
            const self: *RawSseBridge = @ptrCast(@alignCast(ctx_ptr));
            if (self.write_failed) return error.SocketWriteFailed;
            try self.maybeSendKeepAlive();
        }
    };

    fn resolveEchoPrefix(self: *const Server, req_alloc: Allocator, comp_req: *const ChatRequest) ![]const u8 {
        if (!comp_req.echo) return "";
        if (comp_req.raw_prompt) |rp| return rp;
        if (comp_req.raw_prompt_tokens) |ids| {
            if (self.tok) |t| return try t.decode(req_alloc, ids, false);
        }
        return "";
    }

    fn handleStreamingTextCompletion(
        self: *Server,
        fd: c_int,
        req_alloc: Allocator,
        comp_req: *const ChatRequest,
        req_id: u64,
        created: i64,
        model_name: []const u8,
    ) !bool {
        try writeAll(
            fd,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/event-stream; charset=utf-8\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Connection: keep-alive\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "X-Accel-Buffering: no\r\n\r\n",
        );

        var bridge = RawSseBridge{
            .fd = fd,
            .alloc = req_alloc,
            .req_id = req_id,
            .created = created,
            .model_name = model_name,
            .tok = self.tok,
            .last_write_sec = c.time(null),
        };
        bridge.streamer = RawCompletionStreamer.init(req_alloc, comp_req.stop_sequences, &bridge, RawSseBridge.onText);

        const echo_prefix = try self.resolveEchoPrefix(req_alloc, comp_req);
        if (echo_prefix.len > 0) {
            RawSseBridge.onText(&bridge, echo_prefix) catch {
                return false;
            };
        }

        const sink = TokenSink{
            .ctx = &bridge,
            .on_bytes_fn = RawSseBridge.onBytes,
            .on_token_id_fn = if (self.tok != null) RawSseBridge.onTokenId else null,
            .is_cancelled_fn = RawSseBridge.isCancelled,
            .heartbeat_fn = RawSseBridge.heartbeat,
        };

        const stats = self.generate_fn(self.engine_ctx, req_alloc, comp_req, sink) catch |err| {
            if (bridge.write_failed or err == error.ClientDisconnected) return false;
            return err;
        };
        if (bridge.write_failed) return false;

        try bridge.streamer.finish();

        const stopped = stats.stopped_by_eos or bridge.streamer.done or bridge.streamer.stopped_by_stop_seq;
        const hit_len_cap = (!stopped and comp_req.max_tokens > 0 and stats.completion_tokens >= comp_req.max_tokens);
        const finish_reason = if (hit_len_cap) "length" else "stop";

        bridge.scratch.clearRetainingCapacity();
        try bridge.scratch.appendSlice(req_alloc, "data: {\"id\":\"cmpl-");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{req_id});
        try bridge.scratch.appendSlice(req_alloc, "\",\"object\":\"text_completion\",\"created\":");
        try appendFmt(req_alloc, &bridge.scratch, "{d}", .{created});
        try bridge.scratch.appendSlice(req_alloc, ",\"model\":");
        try appendJsonString(req_alloc, &bridge.scratch, model_name);
        try bridge.scratch.appendSlice(req_alloc, ",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"");
        try bridge.scratch.appendSlice(req_alloc, finish_reason);
        try bridge.scratch.appendSlice(req_alloc, "\"}]");
        if (comp_req.stream_include_usage) {
            try bridge.scratch.append(req_alloc, ',');
            try appendUsageAndStats(req_alloc, &bridge.scratch, stats);
        }
        try bridge.scratch.appendSlice(req_alloc, "}\n\n");
        try writeAll(fd, bridge.scratch.items);

        try writeAll(fd, "data: [DONE]\n\n");
        return true;
    }

    const RawNonStreamCollector = struct {
        fd: c_int,
        alloc: Allocator,
        tok: ?*const tokenizer.Tokenizer,
        streamer: RawCompletionStreamer = undefined,
        text: std.ArrayList(u8) = .empty,

        fn onText(ctx_ptr: *anyopaque, utf8_text: []const u8) !void {
            const self: *RawNonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            try self.text.appendSlice(self.alloc, utf8_text);
        }

        fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
            const self: *RawNonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            return self.streamer.feedBytes(bytes);
        }

        fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
            const self: *RawNonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            if (self.tok) |t| return self.streamer.feedToken(t, id);
            return false;
        }

        fn isCancelled(ctx_ptr: *anyopaque) bool {
            const self: *RawNonStreamCollector = @ptrCast(@alignCast(ctx_ptr));
            return isSocketClosed(self.fd);
        }
    };

    fn handleNonStreamingTextCompletion(
        self: *Server,
        fd: c_int,
        req_alloc: Allocator,
        comp_req: *const ChatRequest,
        req_id: u64,
        created: i64,
        model_name: []const u8,
    ) !bool {
        var collector = RawNonStreamCollector{
            .fd = fd,
            .alloc = req_alloc,
            .tok = self.tok,
        };
        collector.streamer = RawCompletionStreamer.init(
            req_alloc,
            comp_req.stop_sequences,
            &collector,
            RawNonStreamCollector.onText,
        );

        const echo_prefix = try self.resolveEchoPrefix(req_alloc, comp_req);
        if (echo_prefix.len > 0) {
            try collector.text.appendSlice(req_alloc, echo_prefix);
        }

        const sink = TokenSink{
            .ctx = &collector,
            .on_bytes_fn = RawNonStreamCollector.onBytes,
            .on_token_id_fn = if (self.tok != null) RawNonStreamCollector.onTokenId else null,
            .is_cancelled_fn = RawNonStreamCollector.isCancelled,
        };

        const stats = self.generate_fn(self.engine_ctx, req_alloc, comp_req, sink) catch |err| {
            if (err == error.ClientDisconnected) return false;
            var err_body: std.ArrayList(u8) = .empty;
            try err_body.appendSlice(req_alloc, "{\"error\":{\"message\":");
            try appendJsonString(req_alloc, &err_body, @errorName(err));
            try err_body.appendSlice(req_alloc, ",\"type\":\"server_error\"}}");
            try sendJsonResponse(fd, req_alloc, "500 Internal Server Error", err_body.items);
            return true;
        };

        try collector.streamer.finish();

        const stopped = stats.stopped_by_eos or collector.streamer.done or collector.streamer.stopped_by_stop_seq;
        const hit_len_cap = (!stopped and comp_req.max_tokens > 0 and stats.completion_tokens >= comp_req.max_tokens);
        const finish_reason = if (hit_len_cap) "length" else "stop";

        var body: std.ArrayList(u8) = .empty;
        try body.appendSlice(req_alloc, "{\"id\":\"cmpl-");
        try appendFmt(req_alloc, &body, "{d}", .{req_id});
        try body.appendSlice(req_alloc, "\",\"object\":\"text_completion\",\"created\":");
        try appendFmt(req_alloc, &body, "{d}", .{created});
        try body.appendSlice(req_alloc, ",\"model\":");
        try appendJsonString(req_alloc, &body, model_name);
        try body.appendSlice(req_alloc, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonString(req_alloc, &body, collector.text.items);
        try body.appendSlice(req_alloc, ",\"logprobs\":null,\"finish_reason\":\"");
        try body.appendSlice(req_alloc, finish_reason);
        try body.appendSlice(req_alloc, "\"}],");
        try appendUsageAndStats(req_alloc, &body, stats);
        try body.appendSlice(req_alloc, "}");

        try sendJsonResponse(fd, req_alloc, "200 OK", body.items);
        return true;
    }
};

fn appendIncompleteToolCallJson(
    alloc: Allocator,
    out: *std.ArrayList(u8),
    inc: IncompleteToolCall,
    fin_str: []const u8,
) !void {
    try out.appendSlice(alloc, ",\"incomplete_tool_call\":{\"index\":");
    try appendFmt(alloc, out, "{d}", .{inc.index});
    try out.appendSlice(alloc, ",\"id\":");
    try appendJsonString(alloc, out, inc.id);
    try out.appendSlice(alloc, ",\"name\":");
    try appendJsonString(alloc, out, inc.name);
    try out.appendSlice(alloc, ",\"finish_reason\":");
    try appendJsonString(alloc, out, fin_str);
    try out.append(alloc, '}');
}

fn appendUsageAndStats(alloc: Allocator, out: *std.ArrayList(u8), stats: GenerationStats) !void {
    const total = stats.prompt_tokens + stats.completion_tokens;
    try appendFmt(
        alloc,
        out,
        "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"x_inkmax\":{{\"prefill_tps\":{d:.2},\"decode_tps\":{d:.2},\"accept_rate\":{d:.4},\"ttft_ms\":{d:.2}}}",
        .{
            stats.prompt_tokens,
            stats.completion_tokens,
            total,
            stats.cached_tokens,
            stats.prefill_tps,
            stats.decode_tps,
            stats.accept_rate,
            stats.ttft_ms,
        },
    );
}

fn sendJsonResponse(fd: c_int, alloc: Allocator, status: []const u8, json_body: []const u8) !void {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.appendSlice(alloc, "HTTP/1.1 ");
    try hdr.appendSlice(alloc, status);
    try hdr.appendSlice(alloc, "\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nConnection: keep-alive\r\nContent-Length: ");
    try appendFmt(alloc, &hdr, "{d}", .{json_body.len});
    try hdr.appendSlice(alloc, "\r\n\r\n");
    try hdr.appendSlice(alloc, json_body);
    try writeAll(fd, hdr.items);
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn readOnce(fd: c_int, buf: []u8) ?usize {
    while (true) {
        const rc = c.read(fd, buf.ptr, buf.len);
        if (rc > 0) return @intCast(rc);
        if (rc == 0) return null;
        if (c.__error().* == c.EINTR) continue;
        return null;
    }
}

pub fn writeAll(fd: c_int, data: []const u8) !void {
    var written: usize = 0;
    while (written < data.len) {
        const rc = c.write(fd, data[written..].ptr, data.len - written);
        if (rc > 0) {
            written += @intCast(rc);
            continue;
        }
        if (rc < 0 and c.__error().* == c.EINTR) continue;
        return error.SocketWriteFailed;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseChatRequest defaults, reasoning_effort, enable_thinking, tools, and array content" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. Minimal request -> uncapped max_tokens (0) and default thinking on ("high", matching chat_template.jinja)
    const req1 = try parseChatRequest(alloc,
        \\{"messages":[{"role":"user","content":"Hello"}]}
    );
    try std.testing.expectEqual(@as(usize, 1), req1.messages.len);
    try std.testing.expectEqualStrings("user", req1.messages[0].role);
    try std.testing.expectEqualStrings("Hello", req1.messages[0].content);
    try std.testing.expectEqual(@as(u32, 0), req1.max_tokens);
    try std.testing.expectEqual(@as(f32, 0.0), req1.temperature);
    try std.testing.expect(!req1.stream);
    try std.testing.expectEqualStrings("high", req1.reasoning_effort);
    try std.testing.expect(req1.enable_thinking);

    // 1b. Explicit reasoning_effort="none" turns thinking off
    const req_off = try parseChatRequest(alloc,
        \\{"messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"none"}
    );
    try std.testing.expectEqualStrings("none", req_off.reasoning_effort);
    try std.testing.expect(!req_off.enable_thinking);

    // 2. Full OpenAI request with array content parts + reasoning_effort
    const req2 = try parseChatRequest(alloc,
        \\{
        \\  "model": "inkling-2-mini",
        \\  "max_completion_tokens": 512,
        \\  "temperature": 0.6,
        \\  "top_p": 0.95,
        \\  "stream": true,
        \\  "reasoning_effort": "high",
        \\  "messages": [
        \\    {"role": "system", "content": "Think carefully."},
        \\    {"role": "user", "content": [{"type": "text", "text": "Compute "}, {"type": "text", "text": "17*23"}]}
        \\  ]
        \\}
    );
    try std.testing.expectEqual(@as(u32, 512), req2.max_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), req2.temperature, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), req2.top_p, 1e-5);
    try std.testing.expect(req2.stream);
    try std.testing.expectEqualStrings("high", req2.reasoning_effort);
    try std.testing.expect(req2.enable_thinking);
    try std.testing.expectEqualStrings("Compute 17*23", req2.messages[1].content);

    // 3. 2-turn OpenAI tools + tool_calls + tool response matches chat_template.jinja byte-for-byte
    const req_tools = try parseChatRequest(alloc,
        \\{
        \\  "messages": [
        \\    {"role": "user", "content": "Weather in Paris?"},
        \\    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        \\    {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp_c\":17}"}
        \\  ],
        \\  "tools": [{
        \\    "type": "function",
        \\    "function": {
        \\      "name": "get_weather",
        \\      "description": "Current weather for a city",
        \\      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        \\    }
        \\  }]
        \\}
    );
    const rendered_tools = try tokenizer.renderChatPrompt(alloc, req_tools.messages, .{
        .reasoning_effort = req_tools.reasoning_effort,
        .enable_thinking = req_tools.enable_thinking,
        .tools_declare_json = req_tools.tools_declare_json,
    });
    try std.testing.expectEqualStrings(
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Current weather for a city\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>" ++
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" ++
            "<|message_user|><|content_text|>Weather in Paris?<|end_message|>" ++
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|>" ++
            "<|message_tool|>get_weather<|content_text|>{\"temp_c\":17}<|end_message|>",
        rendered_tools,
    );
}

test "ControlStreamParser separates reasoning_content, content, and tool_calls and never leaks control tags" {
    const TestAcc = struct {
        alloc: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        cur_tool: std.ArrayList(u8) = .empty,
        tools: std.ArrayList(tokenizer.ToolCall) = .empty,

        fn emit(ctx: *anyopaque, kind: DeltaKind, text: []const u8) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try std.testing.expect(std.unicode.utf8ValidateSlice(text));
            try std.testing.expect(std.mem.indexOf(u8, text, "<|") == null);
            switch (kind) {
                .reasoning_content => try self.reasoning.appendSlice(self.alloc, text),
                .content => try self.content.appendSlice(self.alloc, text),
                .tool_json_delta => try self.cur_tool.appendSlice(self.alloc, text),
                .tool_json_end => {
                    defer self.cur_tool.clearRetainingCapacity();
                    if (try parseInvokedToolJson(self.alloc, self.cur_tool.items, self.tools.items.len)) |tc| {
                        try self.tools.append(self.alloc, tc);
                    }
                },
            }
        }
    };

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var acc = TestAcc{ .alloc = alloc };

    var parser = ControlStreamParser.init(&acc, TestAcc.emit);

    // Deliberately split `<|...|>` control tags, a tool call, AND a 4-byte emoji (🎉 = F0 9F 8E 89) across chunks!
    const chunks = [_][]const u8{
        "<|message_",
        "model|><|content_thin",
        "king|>17 * 20 = 340, ",
        "17 * 3 = 51.<|end_",
        "message|><|message_model|>get_weather<|content_invoke_tool_",
        "json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|message_model|><|content_",
        "text|>391 \xF0\x9F",
        "\x8E\x89!<|end_message|><|content_model_",
        "end_sampling|>trailing_ignored",
    };

    var cont = true;
    for (chunks) |ch| {
        if (cont) cont = try parser.feedBytes(ch);
    }
    try parser.finish();

    try std.testing.expect(!cont);
    try std.testing.expect(parser.isDone());
    try std.testing.expectEqualStrings("17 * 20 = 340, 17 * 3 = 51.", acc.reasoning.items);
    try std.testing.expectEqualStrings("391 🎉!", acc.content.items);
    try std.testing.expectEqual(@as(usize, 1), acc.tools.items.len);
    try std.testing.expectEqualStrings("get_weather", acc.tools.items[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", acc.tools.items[0].arguments_json);
}

test "Live loopback HTTP/1.1 + SSE server end-to-end" {
    const MockEngine = struct {
        fn generate(
            _: ?*anyopaque,
            _: Allocator,
            req: *const ChatRequest,
            sink: TokenSink,
        ) !GenerationStats {
            if (req.enable_thinking) {
                _ = try sink.emitBytes("<|message_model|><|content_thinking|>Let's multiply 17 * 23.<|end_message|>");
            }
            _ = try sink.emitBytes("<|message_model|><|content_text|>391<|end_message|>");
            const keep_going = try sink.emitBytes("<|content_model_end_sampling|>");
            try std.testing.expect(!keep_going);

            return .{
                .prompt_tokens = 29,
                .completion_tokens = 12,
                .prefill_tps = 4150.25,
                .decode_tps = 238.50,
                .accept_rate = 0.8571,
                .ttft_ms = 7.85,
            };
        }
    };

    const alloc = std.testing.allocator;
    var srv = Server.init(
        alloc,
        .{ .host = "127.0.0.1", .port = 0, .model_id = "inkling-2-mini" },
        null,
        MockEngine.generate,
        null,
    );
    defer srv.deinit();
    const port = try srv.bindAndListen();
    try std.testing.expect(port > 0);

    const th = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            _ = s.acceptOne(&arena) catch {};
        }
    }.run, .{&srv});

    // Connect a single keep-alive client testing GET /health, GET /v1/models, POST stream=false, POST stream=true!
    const cfd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try std.testing.expect(cfd >= 0);
    defer _ = c.close(cfd);

    var addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    addr.sin_len = @sizeOf(c.struct_sockaddr_in);
    addr.sin_family = @intCast(c.AF_INET);
    addr.sin_port = std.mem.nativeToBig(u16, port);
    _ = c.inet_pton(c.AF_INET, "127.0.0.1", &addr.sin_addr);
    try std.testing.expectEqual(@as(c_int, 0), c.connect(cfd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)));

    // 1. GET /health & GET /v1/models
    try writeAll(cfd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    var rbuf: [8192]u8 = undefined;
    const n1 = readOnce(cfd, &rbuf).?;
    try std.testing.expect(std.mem.indexOf(u8, rbuf[0..n1], "\"status\":\"ok\"") != null);

    try writeAll(cfd, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const nm = readOnce(cfd, &rbuf).?;
    try std.testing.expect(std.mem.indexOf(u8, rbuf[0..nm], "\"id\":\"inkling-2-mini\"") != null);

    // 2. POST /v1/chat/completions (non-streaming)
    const body_ns = "{\"messages\":[{\"role\":\"user\",\"content\":\"17*23?\"}],\"reasoning_effort\":\"medium\",\"stream\":false}";
    var req_ns: [512]u8 = undefined;
    const req_ns_s = try std.fmt.bufPrint(
        &req_ns,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ body_ns.len, body_ns },
    );
    try writeAll(cfd, req_ns_s);
    const n2 = readOnce(cfd, &rbuf).?;
    const resp_ns = rbuf[0..n2];
    try std.testing.expect(std.mem.indexOf(u8, resp_ns, "\"reasoning_content\":\"Let's multiply 17 * 23.\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp_ns, "\"content\":\"391\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp_ns, "\"x_inkmax\":") != null);

    // 3. POST /v1/chat/completions (SSE streaming, Connection: close)
    const body_st = "{\"messages\":[{\"role\":\"user\",\"content\":\"17*23?\"}],\"reasoning_effort\":\"medium\",\"stream\":true}";
    var req_st: [512]u8 = undefined;
    const req_st_s = try std.fmt.bufPrint(
        &req_st,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ body_st.len, body_st },
    );
    try writeAll(cfd, req_st_s);

    var sse_all: std.ArrayList(u8) = .empty;
    defer sse_all.deinit(alloc);
    while (readOnce(cfd, &rbuf)) |n| {
        try sse_all.appendSlice(alloc, rbuf[0..n]);
    }
    th.join();

    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "text/event-stream") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "\"reasoning_content\":\"Let's multiply 17 * 23.\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "\"content\":\"391\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "\"decode_tps\":238.50") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "data: [DONE]\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_all.items, "<|") == null);
}

test "InklingToolDeltaStreamer incremental tool_calls streaming & max_tokens truncation safety" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const raw_json = "{\"name\":\"write_file\",\"args\":{\"path\":\"src/main.zig\",\"content\":\"const x = \\\"hello \xF0\x9F\x8E\x89\\\";\\n\"}}";
    const ref_tc = (try parseInvokedToolJson(alloc, raw_json, 0)).?;

    var streamer: InklingToolDeltaStreamer = .{};
    var events: std.ArrayList(ToolDeltaEvent) = .empty;
    var joined_args: std.ArrayList(u8) = .empty;
    var got_header = false;
    var piece_count: usize = 0;

    var pos: usize = 0;
    while (pos < raw_json.len) {
        const end = @min(pos + 3, raw_json.len);
        events.clearRetainingCapacity();
        try streamer.feed(alloc, 0, raw_json[pos..end], &events);
        for (events.items) |ev| {
            switch (ev) {
                .header => |h| {
                    try std.testing.expect(!got_header);
                    try std.testing.expectEqual(@as(usize, 0), joined_args.items.len);
                    try std.testing.expectEqualStrings(ref_tc.id, h.id);
                    try std.testing.expectEqualStrings(ref_tc.name, h.name);
                    got_header = true;
                },
                .args_piece => |p| {
                    try std.testing.expect(got_header);
                    try std.testing.expect(std.unicode.utf8ValidateSlice(p));
                    try joined_args.appendSlice(alloc, p);
                    piece_count += 1;
                },
            }
        }
        pos = end;
    }
    try std.testing.expect(got_header);
    try std.testing.expect(piece_count >= 5);

    events.clearRetainingCapacity();
    const ok = try streamer.endCall(alloc, 0, &events);
    try std.testing.expect(ok);
    for (events.items) |ev| {
        if (ev == .args_piece) try joined_args.appendSlice(alloc, ev.args_piece);
    }
    try std.testing.expectEqualStrings("{\"path\":\"src/main.zig\",\"content\":\"const x = \\\"hello \xF0\x9F\x8E\x89\\\";\\n\"}", joined_args.items);
    const parsed_stream = try std.json.parseFromSlice(std.json.Value, alloc, joined_args.items, .{});
    const parsed_ref = try std.json.parseFromSlice(std.json.Value, alloc, ref_tc.arguments_json, .{});
    try std.testing.expectEqualStrings(parsed_ref.value.object.get("path").?.string, parsed_stream.value.object.get("path").?.string);
    try std.testing.expectEqualStrings(parsed_ref.value.object.get("content").?.string, parsed_stream.value.object.get("content").?.string);

    // Truncated `<|content_invoke_tool_json|>` without `<|end_message|>` sets `truncated_in_tool_json = true`
    const Dummy = struct {
        saw_tool_end: bool = false,
        fn emit(ctx: *anyopaque, kind: DeltaKind, _: []const u8) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (kind == .tool_json_end) self.saw_tool_end = true;
        }
    };
    var d = Dummy{};
    var p = ControlStreamParser.init(&d, Dummy.emit);
    _ = try p.feedBytes("<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"path\":\"cut");
    try p.finish();
    try std.testing.expect(!d.saw_tool_end);
    try std.testing.expect(p.truncated_in_tool_json);
}

test "parseCompletionRequest and RawCompletionStreamer stop-sequence & UTF-8 boundary handling" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const r1 = try parseCompletionRequest(
        alloc,
        "{\"model\":\"inkling-2-mini-base\",\"prompt\":\"Once upon a time\",\"max_tokens\":32,\"stop\":[\"\\n\\n\",\"###\"],\"echo\":true}",
    );
    try std.testing.expectEqualStrings("inkling-2-mini-base", r1.model);
    try std.testing.expectEqualStrings("Once upon a time", r1.raw_prompt.?);
    try std.testing.expectEqual(@as(u32, 32), r1.max_tokens);
    try std.testing.expectEqual(@as(usize, 2), r1.stop_sequences.len);
    try std.testing.expectEqualStrings("\n\n", r1.stop_sequences[0]);
    try std.testing.expectEqualStrings("###", r1.stop_sequences[1]);
    try std.testing.expect(r1.echo);

    const r2 = try parseCompletionRequest(
        alloc,
        "{\"prompt\":[10,20,30],\"stop\":\"END\",\"stream\":true}",
    );
    try std.testing.expect(r2.raw_prompt == null);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, r2.raw_prompt_tokens.?);
    try std.testing.expectEqual(@as(usize, 1), r2.stop_sequences.len);
    try std.testing.expectEqualStrings("END", r2.stop_sequences[0]);
    try std.testing.expect(r2.stream);

    const Collector = struct {
        buf: std.ArrayList(u8) = .empty,
        alloc: Allocator,
        fn onText(ctx: *anyopaque, s: []const u8) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.buf.appendSlice(self.alloc, s);
        }
    };
    var col = Collector{ .alloc = alloc };
    var streamer = RawCompletionStreamer.init(alloc, &.{ "\n\n", "###" }, &col, Collector.onText);

    // Split a 4-byte emoji `\xF0\x9F\x8E\x89` across chunks, followed by a split `###` stop sequence
    try std.testing.expect(try streamer.feedBytes("Hello \xF0\x9F"));
    try std.testing.expect(try streamer.feedBytes("\x8E\x89 world #"));
    try std.testing.expect(!(try streamer.feedBytes("## trailing ignored")));
    try streamer.finish();
    try std.testing.expect(streamer.stopped_by_stop_seq);
    try std.testing.expectEqualStrings("Hello \xF0\x9F\x8E\x89 world ", col.buf.items);
}

test "Concurrent serveForever: lock-free /health during inference, queued client disconnect, and mid-request cancel" {
    const BlockingMock = struct {
        started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        release: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        call_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        cancelled_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        fn generate(
            ctx: ?*anyopaque,
            _: Allocator,
            _: *const ChatRequest,
            sink: TokenSink,
        ) !GenerationStats {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const n = self.call_count.fetchAdd(1, .acq_rel) + 1;
            if (n == 1) {
                self.started.store(true, .release);
                while (!self.release.load(.acquire)) {
                    if (sink.isCancelled()) {
                        _ = self.cancelled_count.fetchAdd(1, .acq_rel);
                        return error.ClientDisconnected;
                    }
                    var ts: std.c.timespec = .{ .sec = 0, .nsec = 5_000_000 };
                    _ = std.c.nanosleep(&ts, null);
                }
            }
            _ = try sink.emitBytes("<|message_model|><|content_text|>ok<|end_message|><|content_model_end_sampling|>");
            return .{
                .prompt_tokens = 100,
                .cached_tokens = 80,
                .completion_tokens = 2,
                .prefill_tps = 2000.0,
                .decode_tps = 150.0,
                .ttft_ms = 10.0,
            };
        }
    };

    const alloc = std.testing.allocator;
    var mock = BlockingMock{};
    var prefix_gauge = std.atomic.Value(u32).init(3);
    var srv = Server.init(
        alloc,
        .{ .host = "127.0.0.1", .port = 0, .model_id = "inkling-2-mini" },
        &mock,
        BlockingMock.generate,
        null,
    );
    srv.setPrefixEntriesGauge(&prefix_gauge);
    const port = try srv.bindAndListen();

    const srv_th = try std.Thread.spawn(.{}, struct {
        fn run(s: *Server) void {
            s.serveForever() catch {};
        }
    }.run, .{&srv});
    defer {
        srv.stop();
        srv_th.join();
        srv.deinit();
    }

    const dial = struct {
        fn open(p: u16) !c_int {
            const fd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            try std.testing.expect(fd >= 0);
            var addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            addr.sin_len = @sizeOf(c.struct_sockaddr_in);
            addr.sin_family = @intCast(c.AF_INET);
            addr.sin_port = std.mem.nativeToBig(u16, p);
            _ = c.inet_pton(c.AF_INET, "127.0.0.1", &addr.sin_addr);
            try std.testing.expectEqual(@as(c_int, 0), c.connect(fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)));
            return fd;
        }
    }.open;

    const req_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
    var post_buf: [512]u8 = undefined;
    const post_req = try std.fmt.bufPrint(
        &post_buf,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ req_body.len, req_body },
    );

    // 1. Start Request 1 (blocks inside generate_fn until client disconnects)
    const fd1 = try dial(port);
    try writeAll(fd1, post_req);
    while (!mock.started.load(.acquire)) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 2_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }

    // 2. Start Request 2 (queues behind Request 1)
    const fd2 = try dial(port);
    try writeAll(fd2, post_req);
    while (srv.queued_requests.load(.acquire) < 1) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 2_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }

    // 3. GET /health MUST answer immediately lock-free with active=1, queued=1, prefix_cache_entries=3!
    const hfd = try dial(port);
    defer _ = c.close(hfd);
    try writeAll(hfd, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    var rbuf: [4096]u8 = undefined;
    const hn = readOnce(hfd, &rbuf).?;
    const hresp = rbuf[0..hn];
    try std.testing.expect(std.mem.indexOf(u8, hresp, "\"status\":\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hresp, "\"active_requests\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, hresp, "\"queued_requests\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, hresp, "\"prefix_cache_entries\":3") != null);

    // 4. Close queued Request 2 -> must drop out of queue while Request 1 is still active!
    _ = c.close(fd2);
    var wait_iters: usize = 0;
    while (srv.queued_requests.load(.acquire) != 0 and wait_iters < 200) : (wait_iters += 1) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 5_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    try std.testing.expectEqual(@as(u32, 0), srv.queued_requests.load(.acquire));

    // 5. Queue Request 3, then disconnect active Request 1 -> Request 1 must cancel via sink.isCancelled()
    //    and Request 3 must immediately run and succeed with cached_tokens:80!
    const fd3 = try dial(port);
    defer _ = c.close(fd3);
    try writeAll(fd3, post_req);
    while (srv.queued_requests.load(.acquire) < 1) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 2_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }

    _ = c.close(fd1);

    var r3_all: std.ArrayList(u8) = .empty;
    defer r3_all.deinit(alloc);
    while (readOnce(fd3, &rbuf)) |n| {
        try r3_all.appendSlice(alloc, rbuf[0..n]);
    }
    try std.testing.expect(std.mem.indexOf(u8, r3_all.items, "\"content\":\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r3_all.items, "\"cached_tokens\":80") != null);
    try std.testing.expectEqual(@as(u32, 1), mock.cancelled_count.load(.acquire));
    // Request 2 was dropped from the queue so generate_fn was called only twice (Req 1 + Req 3)!
    try std.testing.expectEqual(@as(u32, 2), mock.call_count.load(.acquire));
}
